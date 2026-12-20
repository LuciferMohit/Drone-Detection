"""Bursty digital drone link detector (RF:BURST) - see rf.burst in config/settings.yaml.

Modelled on the 20 Dec 2026 field test: a 10-20 MHz digital link (the "Sanjay"
quad, ~5225 MHz) whose short bursts hackrf_sweep only catches in 1-3 MHz slices,
in 20-60 % of sweeps, always inside the same ~15 MHz window.
"""
from pathlib import Path

import numpy as np
import yaml

from core.detector_engine import DetectorEngine
from core.models import BandConfig, SweepFrame
from core.rf_classifier import RFClassifier

CFG = Path(__file__).resolve().parents[1] / "config"


def _rf_params():
    rf = yaml.safe_load((CFG / "settings.yaml").read_text())["rf"]
    return {k: rf[k] for k in ("baseline", "fhss", "vtx", "burst")}


def _run(band, burst_fn, seconds=20.0, rate=20.0, seed=1):
    """Calibrate on 8 s of noise, then feed sweeps where burst_fn(i, rng, freqs) adds bursts."""
    clf = RFClassifier([band], _rf_params())
    rng = np.random.default_rng(seed)
    f = band.bin_centers_mhz()
    dets = []
    n_cal = int(9 * rate)
    for i in range(n_cal + int(seconds * rate)):
        p = -70 + rng.normal(0, 1.0, band.num_bins)
        if i >= n_cal:
            burst_fn(i, rng, f, p)
        dets += [d for d in clf.process(SweepFrame(band, i / rate, p)) if d.kind == "BURST"]
    return dets


def _link(duty, lo=5218.0, hi=5232.0):
    def add(i, rng, f, p):
        if rng.random() < duty:                       # a 1-3 MHz slice of a burst, somewhere in the channel
            c = rng.uniform(lo, hi)
            p[np.abs(f - c) <= rng.choice([0.25, 0.75, 1.25])] = -40
    return add


def test_digital_link_on_one_channel_is_detected():
    band = BandConfig("5.1", 5150, 5250, burst=True)
    dets = _run(band, _link(0.35))
    assert dets, "a link bursting in 35 % of sweeps must be detected"
    d = dets[-1]
    assert 5215 <= d.center_mhz <= 5235 and d.details["duty_cycle"] >= 0.2
    ev = DetectorEngine._rf_to_event(d)
    assert ev.key.startswith("RF:BURST:5.1:") and "Digital" in ev.type


def test_rare_bursts_and_hoppers_are_not_a_link():
    band = BandConfig("5.1", 5150, 5250, burst=True)
    assert not _run(band, _link(0.08)), "bursts in < 20 % of sweeps stay quiet"

    def hopper(i, rng, f, p):                          # strong narrow hops all over the band, every sweep
        for c in rng.uniform(5152, 5248, 2):
            p[np.abs(f - c) <= 0.25] = -40
    assert not _run(band, hopper), "a hopper is spread over the band, not one channel"


def test_detector_is_off_unless_enabled_for_the_band():
    assert not _run(BandConfig("5.1", 5150, 5250, burst=False), _link(0.5))


def test_link_next_to_an_analog_carrier_is_not_reported_twice():
    band = BandConfig("5.8", 5645, 5945, vtx=True, burst=True)
    clf = RFClassifier([band], _rf_params())
    bc = clf._per_band["5.8"]
    bc._carrier_seen.append((1e12, 5843.0))           # a carrier the carrier detector just reported
    rng = np.random.default_rng(2)
    f = band.bin_centers_mhz()
    hits = []
    for i in range(400):
        p = -70 + rng.normal(0, 1.0, band.num_bins)
        if i > 200 and rng.random() < 0.5:
            p[np.abs(f - 5843) <= 0.75] = -40
        bc._carrier_seen[0] = (i / 20.0, 5843.0)
        hits += [d for d in clf.process(SweepFrame(band, i / 20.0, p)) if d.kind == "BURST"]
    assert not hits


def test_profiles_alarm_levels_for_digital_links():
    home = yaml.safe_load((CFG / "settings.yaml").read_text())
    assert "RF:BURST:" in home["engine"]["weak_key_prefixes"]          # home: amber
    site = yaml.safe_load((CFG / "site.yaml").read_text())
    assert not any("RF:BURST:".startswith(p) or p.startswith("RF:BURST")
                   for p in site["engine"]["weak_key_prefixes"])        # site: red
    g5 = yaml.safe_load((CFG / "site5g.yaml").read_text())
    assert all(b.get("burst") for b in g5["rf"]["bands"])               # both 5 GHz bands watched
    assert not any(p.startswith("RF:BURST") for p in g5["engine"]["weak_key_prefixes"])
    bands = {b["name"]: b for b in home["rf"]["bands"]}
    assert bands["5.8"].get("burst") and not bands["2.4"].get("burst")
