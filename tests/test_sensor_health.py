"""I14: dead/stale sensors must never show CLEAR - engine state, GPIO LEDs, hold timer."""

from __future__ import annotations

import os
import threading
import time

import pytest

from core.detector_engine import (HEALTH_DEGRADED, HEALTH_OFFLINE, HEALTH_OK, STATE_ALERT,
                                  STATE_CALIBRATING, STATE_CLEAR, STATE_OFFLINE, DetectorEngine)
from core.health import HealthMonitor
from core.models import BandConfig, DetectionEvent
from tests.simulators.wifi_simulator import WiFiSimulator

gpiozero = pytest.importorskip("gpiozero")
from gpiozero.pins.mock import MockFactory  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANDS = [BandConfig("2.4", 2400, 2485, fhss=True), BandConfig("5.8", 5725, 5875, fhss=True, vtx=True)]
PINS = {"green": 17, "amber": 27, "red": 22, "buzzer": 23, "relay": 24}
T0 = 1_800_000_000.0


class Sink:
    def __init__(self):
        self.calls = []

    def on_detection(self, ev): self.calls.append("detection")
    def on_possible(self, ev): self.calls.append("possible")
    def on_downgrade(self): self.calls.append("downgrade")
    def on_clear(self): self.calls.append("clear")
    def on_offline(self): self.calls.append("offline")
    def on_degraded(self, failed): self.calls.append(f"degraded:{','.join(failed)}")
    def on_recovered(self): self.calls.append("recovered")


def _blinking(led) -> bool:
    return getattr(led, "_blink_thread", None) is not None


def _gpio(factory):
    from alerts.gpio_alert import GPIOAlert
    return GPIOAlert(pins=PINS, relay_active_high=False, pin_factory=factory)


def _ev(key="RF:VTX:5.8:5800"):
    return DetectionEvent(key=key, source="RF", type="t", freq_label="f", rssi_dbm=-60.0,
                          first_seen=0.0, last_seen=0.0)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def test_engine_offline_degraded_and_recovery_states():
    eng = DetectorEngine(BANDS)
    sink = Sink()
    eng.sinks.append(sink)
    assert eng.set_sensor_health(rf_ok=False) == HEALTH_OK          # not running: ignored
    eng.start()
    assert eng.state == STATE_CALIBRATING
    assert eng.set_sensor_health(rf_ok=False) == HEALTH_OFFLINE     # RF-only, RF stale
    assert eng.state == STATE_OFFLINE and sink.calls == ["offline"]
    assert eng.set_sensor_health(rf_ok=False) == HEALTH_OFFLINE     # no repeat notification
    assert sink.calls == ["offline"]
    assert eng.set_sensor_health(rf_ok=True) == HEALTH_OK
    assert eng.state == STATE_CALIBRATING and sink.calls[-1] == "recovered"   # baseline unfinished
    assert eng.set_sensor_health(rf_ok=False, wifi_ok=True) == HEALTH_DEGRADED
    assert eng.state == "DEGRADED (RF STALE)" and sink.calls[-1] == "degraded:RF"
    assert eng.set_sensor_health(rf_ok=True, wifi_ok=False) == HEALTH_DEGRADED
    assert eng.state == "DEGRADED (WI-FI OFFLINE)" and sink.calls[-1] == "degraded:WI-FI"
    assert eng.set_sensor_health(rf_ok=False, wifi_ok=False) == HEALTH_OFFLINE
    assert eng.snapshot(T0)["sensor_health"] == {"status": "offline", "failed": ["RF STALE", "WI-FI OFFLINE"]}
    eng.stop()
    assert sink.calls[-1] == "recovered" and eng.sensor_health["status"] == HEALTH_OK
    assert "detection" not in sink.calls                              # faults never alarm


def test_rf_stale_wifi_alive_is_degraded_but_wifi_drone_still_red():
    eng = DetectorEngine(BANDS)
    sink = Sink()
    eng.sinks.append(sink)
    eng.start()
    eng.set_sensor_health(rf_ok=False, wifi_ok=True)
    assert eng.state == "DEGRADED (RF STALE)"
    sim = WiFiSimulator(seed=1, realtime=False, background=False)
    sim.inject("tello", duration_s=2.0, start=T0)
    for ts, pkt in sim.step(T0, T0 + 2.0):
        eng.process_wifi(pkt, ts)
    assert eng.state == STATE_ALERT and "detection" in sink.calls     # detection beats degraded
    eng.tick(T0 + 2.0 + eng.wifi_hold_s + 1)
    assert eng.state == "DEGRADED (RF STALE)"                         # never plain CLEAR


def test_all_sensors_offline_keeps_alarm_until_expiry_then_offline():
    eng = DetectorEngine(BANDS, rf_enabled=False)
    eng.start()
    sim = WiFiSimulator(seed=1, realtime=False, background=False)
    sim.inject("tello", duration_s=1.0, start=T0)
    for ts, pkt in sim.step(T0, T0 + 1.0):
        eng.process_wifi(pkt, ts)
    eng.set_sensor_health(wifi_ok=False)
    assert eng.state == STATE_ALERT                                   # last known drone still shown
    eng.tick(T0 + 1 + eng.wifi_hold_s + 1)
    assert eng.state == STATE_OFFLINE


# --------------------------------------------------------------------------- #
# GPIO LEDs
# --------------------------------------------------------------------------- #
def test_gpio_offline_and_degraded_patterns():
    f = MockFactory()
    g = _gpio(f)
    assert g.green.is_lit and not _blinking(g.amber)
    g.on_offline()
    assert not g.green.is_lit and _blinking(g.amber) and not g.red.is_lit
    assert f.pin(24).state is True and not g.relay.is_active                   # relay OFF (active-low)
    g.on_possible(_ev("RF:FHSS:2.4"))
    assert g.amber.is_lit and not _blinking(g.amber)                            # real hopper: steady amber
    g.on_clear()
    assert _blinking(g.amber) and not g.green.is_lit                            # still offline
    g.on_detection(_ev())
    assert g.red.is_lit and f.pin(24).state is False and not _blinking(g.amber)  # alarm wins
    g.on_clear()
    g.on_degraded(["RF"])
    assert g.green.is_lit and _blinking(g.amber) and f.pin(24).state is True
    g.on_recovered()
    assert g.green.is_lit and not _blinking(g.amber) and not g.amber.is_lit
    g.close()
    f.reset()


# --------------------------------------------------------------------------- #
# End to end: real App, fake hackrf_sweep paused with SIGSTOP, mock GPIO
# --------------------------------------------------------------------------- #
def _wait(pred, timeout, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


def test_rf_only_stall_goes_offline_turns_green_off_and_recovers(tmp_path, monkeypatch):
    import main
    from alerts import gpio_alert
    factory = MockFactory()
    made = []
    real = gpio_alert.gpio_alert_from_config
    monkeypatch.setattr(gpio_alert, "gpio_alert_from_config",
                        lambda g, pin_factory=None: made.append(real(g, pin_factory=factory)) or made[-1])
    monkeypatch.setenv("FAKE_HACKRF_RATE", "100")
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    for o in ("pi.yaml", "site_test.yaml"):
        cfg = main.deep_merge(cfg, main.load_config(os.path.join(ROOT, "config", o)))
    cfg = main.deep_merge(cfg, {
        "alerts": {"sound": False}, "logging": {"csv": False, "directory": str(tmp_path)},
        "rf": {"sweeps_per_band": 5, "baseline": {"calibration_seconds": 0.5},
               "hackrf": {"binary": os.path.join(ROOT, "tests", "fake_hackrf_sweep.py")},
               "record_raw_dir": str(tmp_path / "rec")},
        "health": {"rf_stale_after_s": 1.0},
        "whitelist": {"path": str(tmp_path / "wl.json")},
    })
    assert cfg["wifi"]["enabled"] is False                            # RF-only site mode
    app = main.App(cfg)
    g = made[0]
    try:
        app.start()

        def tick():
            app.check_sensor_health()
            app.engine.tick()
            return app.engine.state

        assert _wait(lambda: tick() == STATE_CLEAR, 15), app.engine.state
        assert g.green.is_lit and factory.pin(24).state is True

        # Stall the "HackRF": every hackrf_sweep stdout line passes through the
        # source's recorder hook first, so a closed gate there stops sweeps reaching
        # the detector exactly like a hung device.  (SIGSTOP on the subprocess is
        # racy: with 5 sweeps per band each hackrf_sweep process lives ~50 ms.)
        gate = threading.Event()
        gate.set()

        class Gate:
            def write_line(self, line):
                gate.wait()

        app.rf_source.recorder = Gate()
        gate.clear()
        try:
            assert _wait(lambda: tick() == STATE_OFFLINE, 5), app.engine.state
            assert not g.green.is_lit and _blinking(g.amber)
            assert factory.pin(24).state is True and not g.relay.is_active   # relay/2510 OFF
            st = app.status()
            assert st["state"] == STATE_OFFLINE and any("RF STALE" in e for e in st["errors"])
        finally:
            gate.set()

        assert _wait(lambda: tick() == STATE_CLEAR, 10), app.engine.state
        assert g.green.is_lit and not _blinking(g.amber)
    finally:
        app.shutdown()
        factory.reset()


def test_app_rf_stale_with_wifi_alive_is_degraded(tmp_path):
    import main
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    cfg = main.deep_merge(cfg, {"alerts": {"sound": False}, "logging": {"csv": False, "directory": str(tmp_path)},
                                "whitelist": {"path": str(tmp_path / "wl.json")},
                                "rf": {"record_raw_dir": str(tmp_path / "rec")}})
    app = main.App(cfg)
    clk = [1000.0]
    app.health_monitor.clock = lambda: clk[0]
    stop = threading.Event()
    rf_t = threading.Thread(target=stop.wait, name="rf", daemon=True)
    wf_t = threading.Thread(target=stop.wait, name="wifi-live", daemon=True)

    class FakeWifi:
        name = "wifi-live"

        def stop(self):
            pass

    class FakeRF:
        def stop(self):
            pass

    try:
        rf_t.start()
        wf_t.start()
        app.engine.start()
        app.rf_source = FakeRF()
        app.wifi_sources = [FakeWifi()]
        app._threads = [rf_t, wf_t]
        app.health_monitor.rf_started()
        app.health_monitor.note_frame("2.4")
        assert app.check_sensor_health() == HEALTH_OK
        clk[0] += 11                                                  # no sweep for 11 s
        assert app.check_sensor_health() == HEALTH_DEGRADED
        assert app.engine.state == "DEGRADED (RF STALE)"
        stop.set()                                                    # Wi-Fi thread dies too
        wf_t.join()
        rf_t.join()
        assert app.check_sensor_health() == HEALTH_OFFLINE
        assert app.engine.state == STATE_OFFLINE
    finally:
        stop.set()
        app.shutdown()


# --------------------------------------------------------------------------- #
# Hold timer vs band revisit
# --------------------------------------------------------------------------- #
def test_shipped_rf_hold_exceeds_band_revisit():
    import main
    for overlays in ([], ["pi.yaml"], ["pi.yaml", "site_test.yaml"]):
        cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
        for o in overlays:
            cfg = main.deep_merge(cfg, main.load_config(os.path.join(ROOT, "config", o)))
        est = main.estimated_band_revisit_s(cfg)
        hold = main.build_engine(cfg).rf_hold_s
        assert hold == 8.0
        # Revisit + up to one FHSS window (1.5 s) to re-detect must still fit in the hold.
        assert hold > est + cfg["rf"]["fhss"]["window_s"], (overlays, est)


def test_health_measures_band_revisit_and_warns():
    clk = [0.0]
    hm = HealthMonitor("/", clock=lambda: clk[0], rf_hold_s=3.0, thermal_path="/nonexistent")
    hm.rf_started()
    for burst in range(4):                     # 1 s on 2.4, 1 s on 5.8, alternating
        band = ("2.4", "5.8")[burst % 2]
        for _ in range(10):
            clk[0] += 0.1
            hm.note_frame(band)
    s = hm.snapshot()
    assert 1.0 <= s["band_revisit_s"] <= 1.2 and not any("revisit" in w for w in s["warnings"])
    for burst in range(4):                     # now 4 s per band: revisit > hold
        band = ("2.4", "5.8")[burst % 2]
        for _ in range(40):
            clk[0] += 0.1
            hm.note_frame(band)
    s = hm.snapshot()
    assert s["band_revisit_s"] >= 4.0 and any("revisit" in w for w in s["warnings"])
    clk[0] += 30                               # an outage is not a revisit gap
    hm.note_frame("2.4")
    assert hm.snapshot()["band_revisit_s"] < 10


# --------------------------------------------------------------------------- #
# Unattended recovery: a failed sensor is retried until it works again
# --------------------------------------------------------------------------- #
def _retry_app(tmp_path):
    import main
    cfg = main.load_config(os.path.join(ROOT, "config", "settings.yaml"))
    cfg = main.deep_merge(cfg, {"alerts": {"sound": False}, "health": {"sensor_retry_s": 0.05},
                                "logging": {"csv": False, "directory": str(tmp_path)},
                                "whitelist": {"path": str(tmp_path / "wl.json")},
                                "rf": {"enabled": False, "record_raw_dir": str(tmp_path / "rec")}})
    return main.App(cfg)


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_wifi_sensor_is_retried_until_it_recovers(tmp_path):
    from sources.base import WiFiSource
    app = _retry_app(tmp_path)
    built = []

    class Flaky(WiFiSource):
        name = "wifi-live"

        def __init__(self, fail):
            super().__init__()
            self.fail, self.ready = fail, False

        def packets(self):
            if self.fail:
                raise RuntimeError("Wi-Fi interface 'wlanmon' does not exist")
            self.ready = True
            while not self.stopped:
                time.sleep(0.02)
            return
            yield  # pragma: no cover - makes this a generator

    def make():
        src = Flaky(fail=len(built) < 3)        # adapter missing for the first three tries
        built.append(src)
        return [src]

    app._make_wifi = make
    try:
        app.start()
        app._started_at -= 60                    # skip the start-up grace period
        assert _wait(lambda: len(built) >= 2 and "wifi" in app._faults)
        assert "does not exist" in app.errors[0] and "retrying" in app.errors[0]
        assert app.check_sensor_health() == HEALTH_OFFLINE          # retrying = not sniffing
        assert _wait(lambda: built[-1].ready)
        assert len(built) == 4 and app.wifi_sources == [built[-1]]
        assert app.check_sensor_health() == HEALTH_OK
        assert app.errors == []                                     # fault cleared on recovery
        assert app.dead_sensor_threads() == []
        app.stop()
        assert all(not t.is_alive() for t in app._threads)          # a stop ends the retry loop
        n = len(built)
        time.sleep(0.2)
        assert len(built) == n
    finally:
        app.shutdown()


def test_dead_worker_is_reported_for_restart(tmp_path):
    app = _retry_app(tmp_path)
    try:
        app.engine.start()
        app._halt.clear()
        t = threading.Thread(target=lambda: None, name="wifi-live")
        t.start()
        t.join()
        app._threads = [t]
        assert app.dead_sensor_threads() == ["wifi-live"]
        app._halt.set()                                             # stopping on purpose
        assert app.dead_sensor_threads() == []
    finally:
        app.shutdown()


def test_broken_listener_does_not_stop_detection():
    eng = DetectorEngine(BANDS, rf_enabled=False)
    eng.listeners.append(lambda kind, ev: 1 / 0)
    eng.start()
    sim = WiFiSimulator(seed=1)
    sim.inject("tello", start=T0)
    for ts, pkt in sim.step(T0, T0 + 2.0):
        eng.process_wifi(pkt, ts)
    assert eng.state == STATE_ALERT
