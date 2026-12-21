"""Sparse fixed-channel link (RF:SPARSE) - see rf.sparse in config/settings.yaml.

Modelled on the 20 Dec 2026 evening recording: narrow bursts at 5912.5 and
5938.5 MHz in 3-5 % of the 5.8 GHz sweeps while the rest of the band was quiet
(the Sanjay session).  Too rare for RF:BURST, too short-lived for RF:CARRIER.
"""
from pathlib import Path

import numpy as np
import yaml

from core.detector_engine import DetectorEngine
from core.models import BandConfig, SweepFrame
from core.rf_classifier import RFClassifier
from main import build_bands, deep_merge, load_config

CFG = Path(__file__).resolve().parents[1] / "config"


def _run(add, seconds=45.0, rate=15.0, seed=1, band=None, params=None):
    band = band or BandConfig("5.8", 5645, 5945, sparse=True)
    clf = RFClassifier([band], params or {})
    rng = np.random.default_rng(seed)
    f = band.bin_centers_mhz()
    dets = []
    n_cal = int(9 * rate)
    for i in range(n_cal + int(seconds * rate)):
        p = -70 + rng.normal(0, 1.0, band.num_bins)
        if i >= n_cal:
            add(i, rng, f, p)
        dets += [d for d in clf.process(SweepFrame(band, i / rate, p)) if d.kind == "SPARSE"]
    return dets


def _pair(duty):
    def add(i, rng, f, p):
        for c in (5912.5, 5938.5):
            if rng.random() < duty:
                p[np.abs(f - c) <= 1.0] = -45
    return add


def test_two_lines_in_four_percent_of_sweeps_are_detected():
    dets = _run(_pair(0.04))
    assert dets, "the 20 Dec Sanjay pattern must be detected"
    assert {round(d.center_mhz) for d in dets} <= {5912, 5913, 5938, 5939}
    assert dets[0].timestamp - 9.0 < 32, "first report within about one 30 s window"
    ev = DetectorEngine._rf_to_event(dets[0])
    assert ev.key in ("RF:SPARSE:5.8:5910", "RF:SPARSE:5.8:5915", "RF:SPARSE:5.8:5940") and "sparse" in ev.type


def test_quiet_band_rare_blips_wifi_and_carriers_are_not_sparse():
    assert not _run(lambda i, rng, f, p: None)
    assert not _run(_pair(0.004)), "a hit every ~17 s on a line is background (3 per 30 s seen on 20 Dec)"

    def wifi(i, rng, f, p):                              # 17 MHz bursts in 10 % of sweeps
        if rng.random() < 0.10:
            p[np.abs(f - 5745.0) <= 8.5] = -45
    assert not _run(wifi), "wide bursts fill many lines: the band is not quiet"

    def slices(i, rng, f, p):                            # 1-3 MHz slices of a 17 MHz channel, 10 % of sweeps
        if rng.random() < 0.10:
            p[np.abs(f - rng.uniform(5737, 5753)) <= rng.choice([0.5, 1.0, 1.5])] = -45
    for seed in (1, 2, 3):
        assert not _run(slices, seconds=90.0, seed=seed), "slices of a wide channel are not one fixed line"

    def hopper(i, rng, f, p):                            # a 5.8 GHz hopper: narrow, but never the same line
        if rng.random() < 0.5:
            p[np.abs(f - rng.uniform(5650, 5940)) <= 0.5] = -45
    assert not _run(hopper)

    def carrier(i, rng, f, p):                           # there in 80 % of sweeps: the carrier detector's job
        if rng.random() < 0.8:
            p[np.abs(f - 5843.0) <= 0.5] = -45
    assert not _run(carrier)


def test_sparse_is_off_unless_enabled_and_scales_with_the_sweep_rate():
    assert not _run(_pair(0.04), band=BandConfig("5.8", 5645, 5945))
    # Combined sweep mode looks more often: the same few blips per 30 s must stay quiet
    # (7 hits in 30 s would pass a fixed count of 6; at 25 sweeps/s they are < 1.25 %).
    def blips(i, rng, f, p):
        if i % 100 == 0:
            p[np.abs(f - 5800.0) <= 0.5] = -45
    assert not _run(blips, rate=25.0, seconds=60.0)


def test_sparse_alarm_levels_per_profile():
    home = load_config(str(CFG / "settings.yaml"))
    assert "RF:SPARSE:" in home["engine"]["weak_key_prefixes"]                   # home: amber
    bands = {b.name: b for b in build_bands(home)}
    assert bands["5.8"].sparse and not bands["2.4"].sparse
    for prof in ("site.yaml", "site5g.yaml"):
        cfg = deep_merge(home, yaml.safe_load((CFG / prof).read_text()))
        assert not any(p.startswith("RF:SPARSE") for p in cfg["engine"]["weak_key_prefixes"])   # site: red
        b = {x.name: x for x in build_bands(cfg)}
        assert b["5.8"].sparse and not getattr(b.get("5.1"), "sparse", False)    # 5.1 GHz: steady lines, not usable
