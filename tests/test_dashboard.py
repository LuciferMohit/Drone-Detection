"""Module 4: live recalibration, dashboard token auth, health telemetry."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from collections import namedtuple

import numpy as np
import pytest

from core.detector_engine import STATE_ALERT, STATE_CALIBRATING, STATE_CLEAR, DetectorEngine
from core.health import HealthMonitor, read_cpu_temp_c
from core.models import BandConfig
from core.rf_classifier import RFClassifier
from tests.simulators.rf_simulator import RFSimulator
from tests.simulators.wifi_simulator import WiFiSimulator
from ui.web_dashboard import COOKIE, TOKEN_ENV, WebDashboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDS = [BandConfig("2.4", 2400, 2485, fhss=True), BandConfig("5.8", 5725, 5875, fhss=True, vtx=True)]
T0 = 1_800_000_000.0


# --------------------------------------------------------------------------- #
# Recalibration
# --------------------------------------------------------------------------- #
def _feed(clf_or_engine, floor: float, t0: float, seconds: float, seed: int = 1, inject=()):
    sim = RFSimulator(BANDS, seed=seed, realtime=False, noise_floor_dbm=floor)
    for kind in inject:
        sim.inject(kind, duration_s=None, start=t0)
    process = getattr(clf_or_engine, "process_sweep", None) or clf_or_engine.process
    for f in sim.iter_frames(t0, seconds):
        process(f)
    return t0 + seconds


def _floor(clf, band="2.4"):
    return float(np.median(clf._per_band[band].baseline.median))


def test_reset_baseline_relearns_new_noise_floor():
    clf = RFClassifier(BANDS)
    t = _feed(clf, -98.0, T0, 9.0)
    assert clf.calibrated and -99.5 < _floor(clf) < -96.5
    frames = clf.frames_seen()

    clf.reset_baseline()
    assert not clf.calibrated
    assert clf.calibration_status() == {"2.4": 0.0, "5.8": 0.0}
    assert clf.frames_seen() == frames                    # counters survive
    assert clf.recalibrations == 1

    t = _feed(clf, -80.0, t, 4.0, seed=2)                 # not long enough yet
    assert not clf.calibrated and 0.3 < clf.calibration_status()["2.4"] < 0.99
    _feed(clf, -80.0, t, 5.0, seed=3)
    assert clf.calibrated
    assert -81.5 < _floor(clf) < -78.5, "baseline did not re-learn the new floor"
    assert -81.5 < _floor(clf, "5.8") < -78.5


def test_reset_baseline_is_thread_safe():
    clf = RFClassifier(BANDS)
    sim = RFSimulator(BANDS, seed=4, realtime=False)
    frames = list(sim.iter_frames(T0, 3.0))
    errors = []

    def worker():
        try:
            for _ in range(5):
                for f in frames:
                    clf.process(f)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    for _ in range(200):
        clf.reset_baseline()
    t.join()
    assert not errors


class _Sink:
    def __init__(self):
        self.calls = []

    def on_detection(self, ev): self.calls.append("detection")
    def on_possible(self, ev): self.calls.append("possible")
    def on_downgrade(self): self.calls.append("downgrade")
    def on_clear(self): self.calls.append("clear")


def test_engine_recalibrate_drops_rf_detections_and_shows_calibrating():
    eng = DetectorEngine(BANDS)
    sink = _Sink()
    eng.sinks.append(sink)
    lost = []
    eng.listeners.append(lambda kind, ev: kind == "lost" and lost.append(ev.key))
    eng.start()
    t = _feed(eng, -98.0, T0, 9.0)
    assert eng.state == STATE_CLEAR
    t = _feed(eng, -98.0, t, 4.0, seed=5, inject=("vtx",))
    assert eng.state == STATE_ALERT and any(k.startswith("RF:VTX") for k in eng.active)

    eng.recalibrate()
    assert eng.state == STATE_CALIBRATING
    assert not eng.active and any(k.startswith("RF:VTX") for k in lost)
    assert sink.calls[-1] == "clear"                       # alarm released
    assert eng.history[0]["event"] == "LOST"
    _feed(eng, -98.0, t, 9.0, seed=6)
    assert eng.state == STATE_CLEAR


def test_engine_recalibrate_keeps_wifi_alarm():
    eng = DetectorEngine(BANDS)
    eng.start()
    t = _feed(eng, -98.0, T0, 9.0)
    wifi = WiFiSimulator(seed=1, realtime=False, background=False)
    wifi.inject("tello", duration_s=None, start=t)
    for ts, pkt in wifi.step(t, t + 1.0):
        eng.process_wifi(pkt, ts)
    assert eng.state == STATE_ALERT
    eng.recalibrate()
    assert eng.state == STATE_ALERT                        # a Wi-Fi drone is still a drone
    assert all(ev.source == "Wi-Fi" for ev in eng.active.values())


# --------------------------------------------------------------------------- #
# Dashboard auth
# --------------------------------------------------------------------------- #
class FakeCtrl:
    def __init__(self, health=None):
        self.calls = []
        self.muted = False
        self.rec = False
        self._health = health or {"warnings": []}

    def status(self):
        return {"state": "CLEAR (SCANNING)", "detections": [], "health": self.health()}

    def health(self):
        return self._health() if callable(self._health) else self._health

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def toggle_mute(self):
        self.calls.append("mute")
        self.muted = not self.muted
        return self.muted

    def recalibrate(self):
        self.calls.append("recalibrate")
        return True

    def toggle_recording(self):
        self.calls.append("record")
        self.rec = not self.rec
        return self.rec


@pytest.fixture
def dash_factory(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    made = []

    def make(token=None, host="127.0.0.1", ctrl=None):
        ctrl = ctrl or FakeCtrl()
        d = WebDashboard(ctrl, host=host, port=0, auth_token=token)
        d.auth.fail_delay_s = 0.0
        d.start()
        made.append(d)
        return d, ctrl

    yield make
    for d in made:
        d.stop()


def req(d, method, path, headers=None, body=None):
    c = http.client.HTTPConnection("127.0.0.1", d.port, timeout=5)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    out = (r.status, dict(r.getheaders()), data)
    c.close()
    return out


MUTATING = ["/api/start", "/api/stop", "/api/recalibrate", "/api/mute", "/api/record"]


def test_unauthenticated_posts_are_rejected(dash_factory):
    d, ctrl = dash_factory(token="s3cret-token")
    for path in MUTATING:
        code, hdr, body = req(d, "POST", path)
        assert code == 401, path
        assert "Bearer" in hdr.get("WWW-Authenticate", "")
        assert json.loads(body)["error"] == "unauthorized"
    for bad in ("Bearer wrong", "Bearer ", "Basic s3cret-token", "s3cret-token"):
        assert req(d, "POST", "/api/stop", {"Authorization": bad})[0] == 401
    assert req(d, "POST", "/api/stop", {"Cookie": f"{COOKIE}=s3cret-token"})[0] == 401  # token is not a session
    assert ctrl.calls == []
    # Read-only views stay open; status says the controls are locked.
    code, _, body = req(d, "GET", "/api/status")
    assert code == 200 and json.loads(body)["auth"] == {"required": True, "ok": False}
    assert req(d, "GET", "/")[0] == 200


def test_bearer_token_accepted(dash_factory):
    d, ctrl = dash_factory(token="s3cret-token")
    h = {"Authorization": "Bearer s3cret-token"}
    for path in MUTATING:
        assert req(d, "POST", path, h)[0] == 200, path
    assert ctrl.calls == ["start", "stop", "recalibrate", "mute", "record"]
    _, _, body = req(d, "POST", "/api/record", h)
    assert json.loads(body) == {"ok": True, "recording": False}
    assert json.loads(req(d, "GET", "/api/status", h)[2])["auth"]["ok"] is True


def test_login_form_sets_strict_httponly_session_cookie(dash_factory):
    d, ctrl = dash_factory(token="s3cret-token")
    form = {"Content-Type": "application/x-www-form-urlencoded"}
    code, hdr, body = req(d, "POST", "/login", form, "token=wrong")
    assert code == 401 and b"Wrong token" in body and "Set-Cookie" not in hdr

    code, hdr, _ = req(d, "POST", "/login", form, "token=s3cret-token")
    assert code == 303 and hdr["Location"] == "/"
    cookie = hdr["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
    sid = cookie.split(";", 1)[0].split("=", 1)[1]
    assert sid and sid != "s3cret-token" and len(sid) >= 32

    jar = {"Cookie": f"{COOKIE}={sid}"}
    assert req(d, "POST", "/api/mute", jar)[0] == 200
    assert json.loads(req(d, "GET", "/api/status", jar)[2])["auth"] == {"required": True, "ok": True}

    code, hdr, _ = req(d, "POST", "/logout", jar)
    assert code == 303 and "Max-Age=0" in hdr["Set-Cookie"]
    assert req(d, "POST", "/api/mute", jar)[0] == 401          # session gone
    assert ctrl.calls == ["mute"]


def test_expired_session_rejected(dash_factory):
    d, _ = dash_factory(token="tok")
    sid = d.auth.new_session()
    assert req(d, "POST", "/api/stop", {"Cookie": f"{COOKIE}={sid}"})[0] == 200
    d.auth._sessions[sid] = time.time() - 1
    assert req(d, "POST", "/api/stop", {"Cookie": f"{COOKIE}={sid}"})[0] == 401


def test_auth_off_when_no_token(dash_factory):
    d, ctrl = dash_factory(token="")
    assert not d.auth.enabled and not d.exposed_without_auth          # loopback: fine
    assert req(d, "POST", "/api/stop")[0] == 200
    assert json.loads(req(d, "GET", "/api/status")[2])["auth"] == {"required": False, "ok": True}
    assert req(d, "GET", "/login")[0] == 303
    assert ctrl.calls == ["stop"]
    d2, _ = dash_factory(token="", host="0.0.0.0")
    assert d2.exposed_without_auth


def test_env_token_overrides_config(dash_factory, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "from-env")
    d, _ = dash_factory(token="from-config")
    assert req(d, "POST", "/api/stop", {"Authorization": "Bearer from-config"})[0] == 401
    assert req(d, "POST", "/api/stop", {"Authorization": "Bearer from-env"})[0] == 200
    d2, _ = dash_factory(token=None, host="0.0.0.0")
    assert d2.auth.enabled and not d2.exposed_without_auth


def test_unknown_paths(dash_factory):
    d, _ = dash_factory(token="tok")
    assert req(d, "GET", "/nope")[0] == 404
    assert req(d, "POST", "/api/nope", {"Authorization": "Bearer tok"})[0] == 404
    assert req(d, "POST", "/api/nope")[0] == 401                    # auth checked first


def test_page_has_field_controls_and_health_bar():
    from ui.web_dashboard import PAGE
    for needle in ("RECALIBRATE (8s)", "post('recalibrate')", "post('record')", "UNMUTE BUZZER",
                   'id="health"', "RF STALE", "/login"):
        assert needle in PAGE, needle


def _main_banner(env_extra, tmp_path):
    over = tmp_path / "o.yaml"
    over.write_text("dashboard: {host: 0.0.0.0, port: 0}\nlogging: {csv: false}\nstatus_interval_s: 0\n")
    env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
    env.update(env_extra)
    proc = subprocess.Popen([sys.executable, "main.py", "--overlay", str(over), "--no-wifi", "--no-sound",
                             "--hackrf-binary", "tests/fake_hackrf_sweep.py"], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.5)
    proc.send_signal(2)
    out, _ = proc.communicate(timeout=20)
    return out


def test_startup_warns_when_exposed_without_token(tmp_path):
    out = _main_banner({}, tmp_path)
    assert "NO access token" in out and "[app] stopped" in out
    out = _main_banner({TOKEN_ENV: "abc"}, tmp_path)
    assert "NO access token" not in out and "controls need the access token" in out


# --------------------------------------------------------------------------- #
# Health telemetry
# --------------------------------------------------------------------------- #
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_health_rf_stale_and_fps(tmp_path):
    clk = Clock()
    hm = HealthMonitor(str(tmp_path), clock=clk, thermal_path=str(tmp_path / "none"))
    s = hm.snapshot()
    assert s["rf_running"] is False and s["rf_stale"] is False and s["rf_fps"] is None

    hm.rf_started()
    clk.t += 11
    s = hm.snapshot()
    assert s["rf_stale"] and s["seconds_since_last_sweep"] is None
    assert any("RF STALE" in w for w in s["warnings"])

    for _ in range(50):                         # 10 sweeps/s for 5 s
        clk.t += 0.1
        hm.note_frame()
    s = hm.snapshot()
    assert not s["rf_stale"] and 9.0 <= s["rf_fps"] <= 11.0 and s["seconds_since_last_sweep"] == 0.0

    clk.t += 10.5
    s = hm.snapshot()
    assert s["rf_stale"] and s["seconds_since_last_sweep"] == 10.5 and s["rf_fps"] == 0.0
    assert "RF STALE: no HackRF sweep for 10.5 s" in s["warnings"]

    hm.rf_stopped()
    assert hm.snapshot()["rf_stale"] is False   # stopped on purpose is not stale


def test_health_cpu_temp(tmp_path):
    z = tmp_path / "temp"
    z.write_text("54321\n")
    assert read_cpu_temp_c(str(z)) == 54.3
    assert read_cpu_temp_c(str(tmp_path / "missing")) is None
    z2 = tmp_path / "bad"
    z2.write_text("garbage")
    assert read_cpu_temp_c(str(z2)) is None
    hm = HealthMonitor(str(tmp_path), thermal_path=str(z))
    s = hm.snapshot()
    assert s["cpu_temp_c"] == 54.3 and s["cpu_temp"] == "54.3 °C" and not s["warnings"]
    z.write_text("83500")
    assert any("CPU hot" in w for w in hm.snapshot()["warnings"])
    hm2 = HealthMonitor(str(tmp_path), thermal_path=str(tmp_path / "missing"))
    assert hm2.snapshot()["cpu_temp"] == "N/A"


def test_health_disk_space(tmp_path, monkeypatch):
    hm = HealthMonitor(str(tmp_path / "logs" / "not-created-yet"), thermal_path=str(tmp_path / "x"))
    s = hm.snapshot()
    assert s["disk_free_mb"] is not None and 0 <= s["disk_free_pct"] <= 100   # nearest existing parent
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr("core.health.shutil.disk_usage", lambda p: Usage(32_000 * 2**20, 31_700 * 2**20, 300 * 2**20))
    s = hm.snapshot()
    assert s["disk_free_mb"] == 300.0 and s["disk_low"] and "Low disk: 300 MB free" in s["warnings"]

    def boom(p):
        raise OSError("gone")

    monkeypatch.setattr("core.health.shutil.disk_usage", boom)
    s = hm.snapshot()
    assert s["disk_free_mb"] is None and not s["disk_low"]


def test_health_endpoint_reports_stale_rf(dash_factory, tmp_path):
    clk = Clock()
    z = tmp_path / "temp"
    z.write_text("61000")
    hm = HealthMonitor(str(tmp_path), clock=clk, thermal_path=str(z))
    d, _ = dash_factory(token="tok", ctrl=FakeCtrl(health=hm.snapshot))
    hm.rf_started()
    clk.t += 12
    code, _, body = req(d, "GET", "/api/health")              # read-only: no auth needed
    h = json.loads(body)
    assert code == 200 and h["rf_stale"] and h["cpu_temp_c"] == 61.0 and h["disk_free_mb"] > 0
    st = json.loads(req(d, "GET", "/api/status")[2])
    assert st["health"]["rf_stale"] is True


def test_app_status_includes_health_and_controls(tmp_path, monkeypatch):
    import main
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    cfg = main.deep_merge(cfg, {"alerts": {"sound": False}, "logging": {"csv": False, "directory": str(tmp_path)},
                                "rf": {"record_raw_dir": str(tmp_path / "rec")}, "wifi": {"enabled": False}})
    app = main.App(cfg)
    clk = Clock()
    app.health_monitor.clock = clk
    app.health_monitor.rf_started()
    clk.t += 15
    st = app.status()
    assert st["health"]["rf_stale"] and any("RF STALE" in e for e in st["errors"])
    assert app.recalibrate() is False                         # not running
    assert app.toggle_recording() is True and app.recorder.recording
    assert app.toggle_recording() is False and not app.recorder.recording
    app.shutdown()
