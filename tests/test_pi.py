"""Raspberry Pi deployment: GPIO alert sink, config overlay, no simulation in the app."""

from __future__ import annotations

import ast
import os
import sys

import pytest
import yaml

from core.models import DetectionEvent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# GPIO sink on gpiozero's MockFactory (real gpiozero code, simulated pins)
# --------------------------------------------------------------------------- #
gpiozero = pytest.importorskip("gpiozero")
from gpiozero.pins.mock import MockFactory  # noqa: E402

PINS = {"green": 17, "amber": 27, "red": 22, "buzzer": 23, "relay": 24}
HIGH, LOW = True, False


@pytest.fixture
def factory():
    f = MockFactory()
    yield f
    f.reset()


def _ev(key="RF:VTX:5.8:5800"):
    return DetectionEvent(key=key, source="RF", type="t", freq_label="f", rssi_dbm=-60.0,
                          first_seen=0.0, last_seen=0.0)


def _sink(factory, **kw):
    from alerts.gpio_alert import GPIOAlert
    kw.setdefault("relay_active_high", False)
    return GPIOAlert(pins=PINS, pin_factory=factory, **kw)


def _lit(g):
    return {n for n in ("green", "amber", "red") if getattr(g, n).is_active}


def _relay_level(factory):
    return factory.pin(24).state


def test_active_low_relay_starts_off(factory):
    g = _sink(factory)
    assert g.available
    assert _relay_level(factory) == HIGH          # low-level trigger board: HIGH = released
    assert not g.relay.is_active and _lit(g) == {"green"}
    g.close()


def test_active_low_relay_levels_on_alarm_clear_downgrade_close(factory):
    g = _sink(factory)
    g.on_detection(_ev())
    assert _relay_level(factory) == LOW and _lit(g) == {"red"}      # LOW = relay ON = 2510 sounds
    g.on_clear()
    assert _relay_level(factory) == HIGH and _lit(g) == {"green"}
    g.on_possible(_ev("RF:FHSS:2.4"))
    assert _relay_level(factory) == HIGH and _lit(g) == {"amber"}   # hopper only: silent
    g.on_detection(_ev())
    assert _relay_level(factory) == LOW
    g.on_downgrade()
    assert _relay_level(factory) == HIGH and _lit(g) == {"amber"}
    g.on_detection(_ev())
    assert _relay_level(factory) == LOW
    g.close()                                                       # closing mid-alarm
    assert _relay_level(factory) == HIGH, "relay left ON after close()"
    assert not g.available
    g.close()                                                       # idempotent


def test_active_high_relay_polarity(factory):
    g = _sink(factory, relay_active_high=True)
    assert _relay_level(factory) == LOW
    g.on_detection(_ev())
    assert _relay_level(factory) == HIGH
    g.close()
    assert _relay_level(factory) == LOW


def test_mute_silences_relay_keeps_red_led(factory):
    g = _sink(factory)
    g.on_detection(_ev())
    g.mute()
    assert g.muted and _relay_level(factory) == HIGH and _lit(g) == {"red"}
    g.unmute()
    assert not g.muted and _relay_level(factory) == LOW and _lit(g) == {"red"}
    g.mute()
    g.on_clear()                                                    # mute re-arms on clear
    assert not g.muted and _relay_level(factory) == HIGH and _lit(g) == {"green"}
    g.on_detection(_ev())
    assert _relay_level(factory) == LOW, "next intrusion must sound again"
    g.mute()
    g.on_downgrade()                                                # still muted while amber
    g.on_detection(_ev())
    assert g.muted and _relay_level(factory) == HIGH and _lit(g) == {"red"}
    g.close()


def test_direct_buzzer_off_unless_enabled(factory):
    g = _sink(factory)
    assert g.buzzer is None
    assert factory.pin(23).function != "output", "GPIO23 must not be driven"
    g.on_detection(_ev())
    g.close()
    f2 = MockFactory()
    g2 = _sink(f2, enable_direct_buzzer=True, buzzer_active_high=True)
    assert g2.buzzer is not None and f2.pin(23).state == LOW
    g2.on_detection(_ev())
    import time
    time.sleep(0.05)                                                # inside the first 0.2 s beep
    assert f2.pin(23).state == HIGH, "direct buzzer did not beep on alarm"
    g2.mute()
    assert f2.pin(23).state == LOW
    g2.close()
    assert f2.pin(23).state == LOW
    f2.reset()


def test_slow_pulse_mode_and_minimum_period(factory, capsys):
    import time
    g = _sink(factory, relay_mode="slow_pulse", relay_pulse_s=0.2)  # too fast -> clamped
    assert g.relay_pulse_s == 1.0 and "too fast" in capsys.readouterr().out
    g.on_detection(_ev())
    time.sleep(0.1)
    assert _relay_level(factory) == LOW                             # first ON half-period
    g.on_clear()
    assert _relay_level(factory) == HIGH
    g.close()
    with pytest.raises(ValueError):
        _sink(MockFactory(), relay_mode="fast")


def test_pins_can_be_disconnected(factory):
    from alerts.gpio_alert import GPIOAlert
    g = GPIOAlert(pins={"red": 22}, pin_factory=factory)
    assert g.green is None and g.buzzer is None and g.relay is None
    g.on_detection(_ev())
    assert g.red.is_active
    g.close()


def test_gpio_without_gpiozero_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "gpiozero", None)              # import fails
    from alerts.gpio_alert import GPIOAlert
    g = GPIOAlert(pins=PINS)
    assert not g.available
    g.on_detection(_ev())
    g.mute()
    g.on_clear()
    g.close()


def test_multisink_mute_reflects_children(factory):
    from alerts.base import MultiSink
    g = _sink(factory)
    m = MultiSink([g])
    g.on_detection(_ev())
    m.set_muted(True)
    assert m.muted and _relay_level(factory) == HIGH
    g.on_clear()                                                    # child re-arms itself
    assert not m.muted
    g.close()


def test_gpio_sink_from_pi_config(factory):
    from alerts.gpio_alert import gpio_alert_from_config
    cfg = _cfg("pi.yaml")
    g = cfg["gpio"]
    assert g["enabled"] is True and g["relay_active_high"] is False
    assert g["enable_direct_buzzer"] is False and g["relay_mode"] == "steady"
    sink = gpio_alert_from_config(g, pin_factory=factory)
    assert sink.relay is not None and sink.buzzer is None and _relay_level(factory) == HIGH
    sink.close()


def test_app_shutdown_drives_relay_off(factory, monkeypatch):
    """main.App.shutdown() (reached on SIGINT/SIGTERM) must release the relay."""
    import main
    from alerts import gpio_alert
    made = []
    real = gpio_alert.gpio_alert_from_config
    monkeypatch.setattr(gpio_alert, "gpio_alert_from_config",
                        lambda g, pin_factory=None: made.append(real(g, pin_factory=factory)) or made[-1])
    cfg = _cfg("pi.yaml")
    cfg["alerts"]["sound"] = False
    cfg["logging"]["csv"] = False
    app = main.App(cfg)
    made[0].on_detection(_ev())
    assert _relay_level(factory) == LOW
    app.shutdown()
    assert _relay_level(factory) == HIGH


def test_selftest_script_mock_exits_cleanly():
    import subprocess
    script = os.path.join(ROOT, "scripts", "gpio_selftest.py")
    out = subprocess.run([sys.executable, script, "--overlay", os.path.join(ROOT, "config", "pi.yaml"),
                          "--pin-factory", "mock", "--test-direct-buzzer", "--led-s", "0.05",
                          "--relay-s", "0.05"], capture_output=True, text=True, timeout=60,
                         stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stdout + out.stderr
    for step in ("1. Green LED", "2. Amber LED", "3. Red LED", "4. Relay", "5. Direct buzzer"):
        assert step in out.stdout
    assert "relay_active_high = False" in out.stdout
    assert "4. Relay ON [pin reads LOW]" in out.stdout and "4. Relay OFF [pin reads HIGH]" in out.stdout
    assert "All GPIO outputs driven OFF" in out.stdout
    # Without --test-direct-buzzer the direct buzzer pin is left alone.
    out = subprocess.run([sys.executable, script, "--pin-factory", "mock", "--yes", "--led-s", "0",
                          "--relay-s", "0"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "5. Direct buzzer: skipped" in out.stdout


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_pi_overlay_merges_onto_settings():
    from main import build_bands, deep_merge, load_config
    base = load_config(os.path.join(ROOT, "config", "settings.yaml"))
    cfg = deep_merge(base, load_config(os.path.join(ROOT, "config", "pi.yaml")))
    assert cfg["gpio"]["enabled"] is True
    assert cfg["gpio"]["pins"]["red"] == 22                  # kept from settings.yaml
    assert cfg["dashboard"]["host"] == "0.0.0.0"
    assert cfg["wifi"]["enabled"] is False
    assert cfg["rf"]["hackrf"]["lna_gain"] == 32             # untouched nested values survive
    assert [b.name for b in build_bands(cfg)] == ["2.4", "5.8"]
    assert "mode" not in base and "simulator" not in base["rf"] and "hybrid" not in base["rf"]


# --------------------------------------------------------------------------- #
# No simulation in the application
# --------------------------------------------------------------------------- #
APP_FILES = ["main.py"] + [os.path.join(d, f) for d in ("core", "sources", "alerts", "ui")
                           for f in os.listdir(os.path.join(ROOT, d)) if f.endswith(".py")]


@pytest.mark.parametrize("rel", APP_FILES)
def test_app_never_imports_simulators(rel):
    tree = ast.parse(open(os.path.join(ROOT, rel)).read())
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    bad = [m for m in mods if "simulator" in m or "hybrid" in m or m.startswith("tests")]
    assert not bad, f"{rel} imports {bad}"


def test_dashboard_has_no_inject_controls():
    from ui.web_dashboard import PAGE
    assert "inject" not in PAGE.lower() and "simulated" not in PAGE.lower()
    assert not os.path.exists(os.path.join(ROOT, "sources", "rf_hybrid.py"))
    with open(os.path.join(ROOT, "config", "settings.yaml")) as fh:
        assert "simulator" not in yaml.safe_load(fh)["rf"]


# --------------------------------------------------------------------------- #
# Clean-site overlay (config/site_test.yaml) and sweeps per band
# --------------------------------------------------------------------------- #
def _cfg(*overlays):
    from main import deep_merge, load_config
    cfg = load_config(os.path.join(ROOT, "config", "settings.yaml"))
    for name in overlays:
        cfg = deep_merge(cfg, load_config(os.path.join(ROOT, "config", name)))
    return cfg


def test_sweeps_per_band_from_config():
    from main import hackrf_kwargs
    from sources.hackrf_live import HackRFLive
    assert hackrf_kwargs(_cfg())["sweeps_per_band"] == 60
    assert hackrf_kwargs(_cfg("pi.yaml"))["sweeps_per_band"] == 60
    kw = hackrf_kwargs(_cfg("pi.yaml", "site_test.yaml"))
    assert kw["sweeps_per_band"] == 80 and "sweeps_per_burst" not in kw
    cmd = HackRFLive([], **kw).command(__import__("core.models", fromlist=["BandConfig"]).BandConfig("2.4", 2400, 2485))
    assert cmd[cmd.index("-N") + 1] == "80"
    # Legacy key is used only when rf.sweeps_per_band is absent.
    legacy = _cfg()
    del legacy["rf"]["sweeps_per_band"]
    legacy["rf"]["hackrf"]["sweeps_per_burst"] = 25
    assert hackrf_kwargs(legacy)["sweeps_per_band"] == 25


def test_overlays_chain_in_order():
    cfg = _cfg("pi.yaml", "site_test.yaml")
    assert cfg["wifi"]["enabled"] is False
    assert cfg["gpio"]["enabled"] is True
    assert cfg["dashboard"]["host"] == "0.0.0.0"              # from pi.yaml
    assert cfg["engine"]["weak_key_prefixes"] == []            # from site_test.yaml
    assert cfg["engine"]["rf_hold_s"] == 8.0                   # untouched base value
    assert cfg["gpio"]["pins"]["red"] == 22
    # settings.yaml itself is unchanged: hoppers are weak there.
    assert _cfg()["engine"]["weak_key_prefixes"] == ["RF:FHSS:", "RF:CARRIER:", "RF:BURST:", "RF:SPARSE:", "RF:LINK:", "RF:WLINK:",
                                                     "WIFI:PROBE:"]


class _Rec:
    def __init__(self):
        self.red, self.amber = [], []

    def on_detection(self, ev):
        self.red.append(ev.key)

    def on_possible(self, ev):
        self.amber.append(ev.key)

    def on_downgrade(self):
        pass

    def on_clear(self):
        pass


def _run_fhss(cfg):
    """Drive an engine built from ``cfg`` with a simulated FHSS hopper (test-only)."""
    from main import build_engine
    from tests.simulators.rf_simulator import RFSimulator
    eng = build_engine(cfg)
    sink = _Rec()
    eng.sinks.append(sink)
    eng.start()
    sim = RFSimulator(eng.rf.bands.values(), sweep_rate_hz=10, seed=5, realtime=False)
    t0 = 1_750_000_000.0
    for f in sim.iter_frames(t0, 9.0):
        eng.process_sweep(f)
    sim.inject("fhss", duration_s=None, start=t0 + 9.0)
    for f in sim.iter_frames(t0 + 9.0, 4.0):
        eng.process_sweep(f)
    return eng, sink


def test_site_test_overlay_makes_fhss_red():
    from core.detector_engine import STATE_ALERT
    eng, sink = _run_fhss(_cfg("pi.yaml", "site_test.yaml"))
    assert "RF:FHSS:2.4" in sink.red and sink.amber == []
    assert eng.state == STATE_ALERT


def test_default_settings_keep_fhss_amber():
    from core.detector_engine import STATE_POSSIBLE
    eng, sink = _run_fhss(_cfg())
    assert "RF:FHSS:2.4" in sink.amber and sink.red == []
    assert eng.state == STATE_POSSIBLE
