"""Module 6: friendly-drone whitelist (core/whitelist.py, engine friendly flag, dashboard API)."""

from __future__ import annotations

import csv
import http.client
import json
import os

import pytest

from alerts.csv_logger import CSVDetectionLogger
from core.detector_engine import (STATE_ALERT, STATE_CLEAR, STATE_FRIENDLY, STATE_POSSIBLE,
                                  DetectorEngine)
from core.models import BandConfig
from core.whitelist import Whitelist, WhitelistError, WhitelistFilter
from tests.simulators.rf_simulator import RFSimulator, VTXEmitter
from tests.simulators.wifi_simulator import WiFiSimulator
from ui.web_dashboard import TOKEN_ENV, WebDashboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDS = [BandConfig("2.4", 2400, 2485, fhss=True), BandConfig("5.8", 5725, 5875, fhss=True, vtx=True)]
T0 = 1_800_000_000.0
TELLO_MAC, TELLO_SSID = "60:60:1f:ab:cd:ef", "TELLO-TEST01"
RID_MAC, RID_SERIAL = "02:a1:b2:c3:d4:e5", "SIM-RID-0001"


class Sink:
    def __init__(self):
        self.calls: list[str] = []

    def on_detection(self, ev): self.calls.append(f"detection:{ev.key}")
    def on_possible(self, ev): self.calls.append(f"possible:{ev.key}")
    def on_downgrade(self): self.calls.append("downgrade")
    def on_clear(self): self.calls.append("clear")

    @property
    def alarms(self):
        return [c for c in self.calls if c.startswith("detection:")]


def wifi_engine(wl: Whitelist, tmp_path=None):
    eng = DetectorEngine(BANDS, rf_enabled=False)
    eng.filters.append(WhitelistFilter(wl))
    sink = Sink()
    eng.sinks.append(sink)
    logger = None
    if tmp_path is not None:
        logger = CSVDetectionLogger(str(tmp_path / "logs"))
        eng.listeners.append(logger)
    eng.start()
    return eng, sink, logger


def feed_wifi(eng, kinds, t0=T0, seconds=2.0):
    sim = WiFiSimulator(seed=1, realtime=False, background=False)
    for k in kinds:
        sim.inject(k, duration_s=3600, start=t0)
    for ts, pkt in sim.step(t0, t0 + seconds):
        eng.process_wifi(pkt, ts)
    return t0 + seconds


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
def test_store_normalises_validates_and_dedupes(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    assert len(wl) == 0 and wl.load_error is None              # missing file = empty
    assert wl.add("macs", "60-60-1F-AB-CD-EF") == ("60:60:1f:ab:cd:ef", True)
    assert wl.add("macs", "60:60:1f:ab:cd:ef")[1] is False     # duplicate
    wl.add("ssids", "MYQUAD-*")
    wl.add("remote_ids", "1581F5FKD229400N")
    m, _ = wl.add("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15, "label": "my quad"})
    assert m == {"band": "5.8", "center_mhz": 5800.0, "half_width_mhz": 15.0, "label": "my quad"}
    for kind, bad in [("macs", "nope"), ("ssids", ""), ("ssids", "*"), ("remote_ids", "x" * 41),
                      ("rf_masks", {"band": "5.8"}), ("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 0}),
                      ("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 200}), ("colors", "red")]:
        with pytest.raises(WhitelistError):
            wl.add(kind, bad)
    on_disk = json.loads((tmp_path / "wl.json").read_text())
    assert on_disk["macs"] == ["60:60:1f:ab:cd:ef"] and on_disk["ssids"] == ["MYQUAD-*"]
    assert Whitelist(tmp_path / "wl.json").entries() == wl.entries()   # reload
    assert wl.remove("macs", "60:60:1F:AB:CD:EF") and not wl.remove("macs", "60:60:1f:ab:cd:ef")
    assert wl.remove("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15})
    assert json.loads((tmp_path / "wl.json").read_text())["rf_masks"] == []
    assert not list(tmp_path.glob("*.tmp"))                    # atomic save leaves no temp file


def test_corrupt_file_is_ignored_and_backed_up(tmp_path, capsys):
    p = tmp_path / "wl.json"
    p.write_text("{ not json")
    wl = Whitelist(p)
    assert len(wl) == 0 and "ignored" in wl.load_error
    wl.add("macs", TELLO_MAC)                                  # first save keeps the broken file aside
    backups = list(tmp_path.glob("wl.json.corrupt-*"))
    assert len(backups) == 1 and backups[0].read_text() == "{ not json"
    assert json.loads(p.read_text())["macs"] == [TELLO_MAC] and wl.load_error is None


def test_repo_whitelist_file_is_valid_and_empty():
    wl = Whitelist(os.path.join(ROOT, "config", "whitelist.json"))
    assert wl.load_error is None and len(wl) == 0


# --------------------------------------------------------------------------- #
# Wi-Fi: MAC / SSID / Remote ID -> friendly, logged, no alarm
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind,value,inject,key", [
    ("macs", TELLO_MAC.upper(), "tello", f"WIFI:{TELLO_MAC}"),
    ("ssids", TELLO_SSID, "tello", f"WIFI:{TELLO_MAC}"),
    ("ssids", "TELLO-*", "tello", f"WIFI:{TELLO_MAC}"),
    ("remote_ids", RID_SERIAL, "remote_id", f"WIFI:{RID_MAC}"),
])
def test_whitelisted_wifi_drone_is_friendly_and_silent(tmp_path, kind, value, inject, key):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add(kind, value)
    eng, sink, logger = wifi_engine(wl, tmp_path)
    feed_wifi(eng, [inject])
    assert key in eng.active
    ev = eng.active[key]
    assert ev.details["friendly"] is True and ev.details["friendly_reason"]
    assert eng.state == STATE_FRIENDLY and eng.state.startswith("CLEAR")
    assert sink.alarms == [] and not any(c.startswith("possible") for c in sink.calls)
    snap = eng.snapshot(T0 + 2)
    assert snap["detections"][0]["details"]["friendly"] is True        # still shown
    assert eng.history[0]["event"] == "DETECTED" and eng.history[0]["details"]["friendly"]
    rows = list(csv.DictReader(open(logger._path())))
    assert rows and rows[0]["event"] == "DETECTED" and "'friendly': True" in rows[0]["details"]


def test_not_whitelisted_wifi_drone_still_alarms(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("ssids", "TELLO-OTHER")                             # exact: does not match TELLO-TEST01
    wl.add("macs", "60:60:1f:00:00:01")
    eng, sink, _ = wifi_engine(wl)
    feed_wifi(eng, ["tello"])
    assert eng.state == STATE_ALERT and sink.alarms == [f"detection:WIFI:{TELLO_MAC}"]


def test_friendly_plus_foreign_wifi_drone_alarms(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("macs", TELLO_MAC)
    eng, sink, _ = wifi_engine(wl)
    feed_wifi(eng, ["tello", "remote_id"])
    assert eng.active[f"WIFI:{TELLO_MAC}"].details.get("friendly")
    assert not eng.active[f"WIFI:{RID_MAC}"].details.get("friendly")
    assert eng.state == STATE_ALERT and sink.alarms == [f"detection:WIFI:{RID_MAC}"]


def test_reclassify_when_whitelist_changes_live(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    eng, sink, _ = wifi_engine(wl)
    t = feed_wifi(eng, ["tello"])
    assert eng.state == STATE_ALERT
    wl.add("macs", TELLO_MAC)
    assert eng.reclassify() == {"friendly": [f"WIFI:{TELLO_MAC}"], "threat": []}
    assert eng.state == STATE_FRIENDLY and sink.calls[-1] == "clear"     # alarm released
    feed_wifi(eng, ["tello"], t0=t)                                     # keeps coming: stays friendly
    assert eng.state == STATE_FRIENDLY and len(sink.alarms) == 1
    wl.remove("macs", TELLO_MAC)
    assert eng.reclassify() == {"friendly": [], "threat": [f"WIFI:{TELLO_MAC}"]}
    assert eng.state == STATE_ALERT and len(sink.alarms) == 2           # alarms again
    eng.tick(t + 2 + eng.wifi_hold_s + 1)
    assert eng.state == STATE_CLEAR


def test_friendly_hopper_never_amber(tmp_path):
    """A hopper is only friendly when its WHOLE span is inside a mask."""
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("rf_masks", {"band": "2.4", "center_mhz": 2442, "half_width_mhz": 45})   # whole band
    eng = DetectorEngine(BANDS)
    eng.filters.append(WhitelistFilter(wl))
    eng.start()
    sim = RFSimulator(BANDS, seed=3, realtime=False)
    for f in sim.iter_frames(T0, 9.0):
        eng.process_sweep(f)
    sim.inject("fhss", duration_s=3600, start=T0 + 9)
    for f in sim.iter_frames(T0 + 9, 3.0):
        eng.process_sweep(f)
    assert eng.active["RF:FHSS:2.4"].details["friendly"] and eng.state == STATE_FRIENDLY
    wl.remove("rf_masks", {"band": "2.4", "center_mhz": 2442, "half_width_mhz": 45})
    wl.add("rf_masks", {"band": "2.4", "center_mhz": 2440, "half_width_mhz": 10})    # narrow: no
    eng.reclassify()
    assert eng.state == STATE_POSSIBLE
    assert Whitelist.suggest(eng.active["RF:FHSS:2.4"]) is None                     # no one-click


# --------------------------------------------------------------------------- #
# RF: friendly VTX masked, foreign VTX on another channel still RED
# --------------------------------------------------------------------------- #
def _vtx_run(wl: Whitelist, centers: list[float]):
    eng = DetectorEngine(BANDS)
    eng.filters.append(WhitelistFilter(wl))
    sink = Sink()
    eng.sinks.append(sink)
    eng.start()
    sim = RFSimulator(BANDS, seed=8, realtime=False)
    for f in sim.iter_frames(T0, 9.0):
        eng.process_sweep(f)
    for c in centers:
        sim.add_emitter(VTXEmitter(band="5.8", start=T0 + 9, end=None, center_mhz=c))
    for f in sim.iter_frames(T0 + 9, 4.0):
        eng.process_sweep(f)
    return eng, sink


def test_rf_mask_suppresses_friendly_vtx(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15, "label": "own FPV"})
    eng, sink = _vtx_run(wl, [5800.0])
    vtx = [e for k, e in eng.active.items() if k.startswith("RF:VTX:5.8")]
    assert len(vtx) == 1 and vtx[0].details["friendly"] and "own FPV" in vtx[0].details["friendly_reason"]
    assert eng.state == STATE_FRIENDLY and sink.alarms == []


def test_rf_mask_friendly_vtx_plus_foreign_vtx_alarms(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("rf_masks", {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15, "label": "own FPV"})
    eng, sink = _vtx_run(wl, [5800.0, 5740.0])
    vtx = {k: e for k, e in eng.active.items() if k.startswith("RF:VTX:5.8")}
    assert len(vtx) == 2, list(vtx)
    friendly = [k for k, e in vtx.items() if e.details.get("friendly")]
    foreign = [k for k, e in vtx.items() if not e.details.get("friendly")]
    assert friendly == ["RF:VTX:5.8:5800"] and foreign == ["RF:VTX:5.8:5740"]
    assert eng.state == STATE_ALERT and sink.alarms == ["detection:RF:VTX:5.8:5740"]


def test_rf_mask_other_band_does_not_match(tmp_path):
    wl = Whitelist(tmp_path / "wl.json")
    wl.add("rf_masks", {"band": "2.4", "center_mhz": 5800, "half_width_mhz": 15})
    eng, sink = _vtx_run(wl, [5800.0])
    assert eng.state == STATE_ALERT and len(sink.alarms) == 1


# --------------------------------------------------------------------------- #
# Dashboard API on the real App
# --------------------------------------------------------------------------- #
@pytest.fixture
def live_app(tmp_path, monkeypatch):
    import main
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    cfg = main.deep_merge(cfg, {
        "alerts": {"sound": False}, "logging": {"csv": False, "directory": str(tmp_path)},
        "rf": {"enabled": False}, "wifi": {"enabled": True},
        "whitelist": {"path": str(tmp_path / "whitelist.json")},
    })
    app = main.App(cfg)
    app.engine.running = True                     # feed it directly; no real sensors
    dash = WebDashboard(app, port=0, auth_token="tok")
    dash.auth.fail_delay_s = 0
    dash.start()
    yield app, dash, tmp_path / "whitelist.json"
    dash.stop()
    app.alert.close()


def call(dash, method, path, body=None, auth=True):
    c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=5)
    h = {"Content-Type": "application/json"}
    if auth:
        h["Authorization"] = "Bearer tok"
    c.request(method, path, body=None if body is None else json.dumps(body), headers=h)
    r = c.getresponse()
    data = json.loads(r.read() or b"{}")
    c.close()
    return r.status, data


def test_api_whitelist_requires_auth(live_app):
    app, dash, path = live_app
    assert call(dash, "POST", "/api/whitelist", {"kind": "macs", "value": TELLO_MAC}, auth=False)[0] == 401
    assert call(dash, "DELETE", "/api/whitelist", {"kind": "macs", "value": TELLO_MAC}, auth=False)[0] == 401
    assert not path.exists()
    assert call(dash, "GET", "/api/whitelist", auth=False)[0] == 200     # read-only view


def test_api_one_click_whitelist_persists_reloads_and_removes(live_app):
    app, dash, path = live_app
    feed_wifi(app.engine, ["tello"])
    st = app.status()
    assert st["state"] == STATE_ALERT and st["detections"][0]["whitelistable"] is True

    code, out = call(dash, "POST", "/api/whitelist", {"key": f"WIFI:{TELLO_MAC}"})
    assert code == 200 and out["kind"] == "macs" and out["entry"] == TELLO_MAC and out["added"]
    assert out["reclassified"]["friendly"] == [f"WIFI:{TELLO_MAC}"]
    assert json.loads(path.read_text())["macs"] == [TELLO_MAC]           # persisted
    st = app.status()
    assert st["state"] == STATE_FRIENDLY and st["detections"][0]["details"]["friendly"]
    assert st["detections"][0]["whitelistable"] is False
    assert Whitelist(path).entries()["macs"] == [TELLO_MAC]               # reloads from disk

    code, out = call(dash, "GET", "/api/whitelist", auth=False)
    assert out["entries"]["macs"] == [TELLO_MAC]

    code, out = call(dash, "DELETE", "/api/whitelist", {"kind": "macs", "value": TELLO_MAC})
    assert code == 200 and out["reclassified"]["threat"] == [f"WIFI:{TELLO_MAC}"]
    assert json.loads(path.read_text())["macs"] == []
    assert app.status()["state"] == STATE_ALERT
    assert call(dash, "DELETE", "/api/whitelist", {"kind": "macs", "value": TELLO_MAC})[0] == 404


def test_api_explicit_entries_and_errors(live_app):
    app, dash, path = live_app
    mask = {"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15, "label": "own FPV"}
    code, out = call(dash, "POST", "/api/whitelist", {"kind": "rf_masks", "value": mask})
    assert code == 200 and out["entry"]["center_mhz"] == 5800.0
    assert call(dash, "POST", "/api/whitelist", {"kind": "ssids", "value": "MYQUAD-*"})[0] == 200
    assert call(dash, "POST", "/api/whitelist", {"kind": "macs", "value": "zz"})[0] == 400
    assert call(dash, "POST", "/api/whitelist", {"key": "WIFI:00:00:00:00:00:00"})[0] == 404
    c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=5)
    c.request("POST", "/api/whitelist", body="not json", headers={"Authorization": "Bearer tok"})
    assert c.getresponse().status == 400
    c.close()
    saved = json.loads(path.read_text())
    assert saved["rf_masks"][0]["label"] == "own FPV" and saved["ssids"] == ["MYQUAD-*"]
    # A fresh App on the same file sees the entries (survives a restart).
    import main
    app2 = main.App(app.cfg)
    assert app2.whitelist_entries()["entries"] == saved
    app2.alert.close()


def test_page_has_whitelist_controls():
    from ui.web_dashboard import PAGE
    for needle in ("FRIENDLY", "data-wl-add", "data-wl-del", "Friendly whitelist", "'DELETE'"):
        assert needle in PAGE, needle
