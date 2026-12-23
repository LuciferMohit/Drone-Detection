"""ExpressLRS-type controller told from Bluetooth with the normal receiver (RF:RCLINK:2.4).

Bluetooth hops on whole MHz, ExpressLRS on 2400.4 + k MHz.  Field recordings of
20-22 Dec 2026: no report in 4.5 h without the controller, red 98-99 % of the time with it.
"""
from pathlib import Path

import numpy as np
import pytest

from main import build_bands, build_engine, deep_merge, load_config
from scripts import sensitivity
from sources.hackrf_csv import SweepParser, format_line, lone_spike

ROOT = Path(__file__).resolve().parent.parent
BIN = 5e6 / 11


def _cfg(*overlays):
    cfg = load_config(str(ROOT / "config" / "settings.yaml"))
    for o in overlays:
        cfg = deep_merge(cfg, load_config(str(ROOT / "config" / o)))
    return cfg


def _slice(rng, lo_mhz, tone_mhz=None):
    centres = lo_mhz + (np.arange(11) + 0.5) * BIN / 1e6
    p = np.power(10.0, -5.7) * rng.exponential(1.0, 11)
    if tone_mhz is not None:
        p += np.power(10.0, -2.5) * np.exp(-((centres - tone_mhz) / 0.36) ** 2)
    return 10 * np.log10(p)


def _keys(overlays, offset, width, seconds=30, fixed=None):
    """Hops at whole MHz + offset, blurred over ``width`` MHz; optionally a steady tone."""
    cfg = _cfg("pi.yaml", *overlays)
    band = next(b for b in build_bands(cfg) if b.name == "2.4")
    eng = build_engine(cfg, [band])
    eng.start()
    rng, parser = np.random.default_rng(3), SweepParser(band)
    red, seen = set(), set()
    for i in range(int((12 + seconds) * 16)):
        t = 1_000_000.0 + i / 16
        hop = None
        if t > 1_000_011.0:
            hop = 2402 + rng.integers(0, 78) + offset + rng.uniform(-width / 2, width / 2)
        for lo in range(2400, 2485, 5):
            tone = hop if hop is not None and lo <= hop < lo + 5 else None
            if fixed is not None and lo <= fixed < lo + 5 and t > 1_000_011.0:
                tone = fixed
            frame = parser.feed(format_line(t, lo * 10**6, (lo + 5) * 10**6, BIN, _slice(rng, lo, tone), 44))
            if frame is not None:
                eng.process_sweep(frame)
                for k, ev in eng.active.items():
                    seen.add(k)
                    if not eng.is_weak(ev):
                        red.add(k)
    return red, seen


def test_a_lone_spike_is_measured_between_the_bins():
    rng = np.random.default_rng(1)
    for mhz in (2411.6, 2412.0, 2412.4, 2413.1):
        got, margin = lone_spike(2_410_000_000, BIN, _slice(rng, 2410, mhz))
        assert abs(got - mhz) < 0.12 and margin > 16
    assert lone_spike(2_410_000_000, BIN, _slice(rng, 2410, 2410.1)) is None      # at the slice edge
    assert lone_spike(2_410_000_000, BIN, np.full(11, -60.0)) is None


@pytest.mark.parametrize("profile", [("site3.yaml",), ("site3.yaml", "crowded.yaml")])
def test_expresslrs_is_red_and_bluetooth_is_not(profile):
    assert "RF:RCLINK:2.4" in _keys(profile, 0.4, 0.8)[0]
    red, seen = _keys(profile, 0.0, 0.3)
    assert "RF:RCLINK:2.4" not in seen and not red


def test_a_steady_signal_between_channels_is_not_a_controller():
    assert "RF:RCLINK:2.4" not in _keys(("site3.yaml",), 0.0, 0.3, fixed=2442.5)[1]


def test_only_the_profiles_that_ask_for_it_check_for_it():
    assert "RF:RCLINK:2.4" not in _keys(("site.yaml",), 0.4, 0.8)[1]


def test_simulated_controller_among_wifi_and_bluetooth():
    r = sensitivity.run("snapshot", "elrs24", 20.0, seconds=34.0, overlays=["config/site3.yaml"])
    assert "RF:RCLINK:2.4" in r["keys"] and r["first_red_s"] is not None and r["first_red_s"] < 15
    r = sensitivity.run("snapshot", "flysky24", 20.0, seconds=34.0, overlays=["config/site3.yaml"])
    assert "RF:RCLINK:2.4" not in r["keys"]
