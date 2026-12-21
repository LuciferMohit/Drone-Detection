"""Integrate mode (long FFT + folding), the occupancy link detector and the hop raster.

The signal-level cases run the sample-accurate ``hackrf_sweep`` model in
tests/simulators/sweep_physics.py through the real pipeline (scripts/sensitivity.py).
"""
import os
import struct
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.models import BandConfig  # noqa: E402
from core.rf_classifier import noise_shape  # noqa: E402
from main import build_bands, load_config, deep_merge, receiver_mismatch  # noqa: E402
from scripts import sensitivity  # noqa: E402
from sources.hackrf_bin import BandFolder, RecordReader, fft_size_for, fold_aligned, folded_csv_line  # noqa: E402
from sources.hackrf_csv import SweepParser  # noqa: E402
from sources.hackrf_live import HackRFLive  # noqa: E402
from tests.simulators import sweep_physics as sp  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fake_hackrf_sweep.py")


def record(lo_hz, vals):
    body = np.asarray(vals, dtype="<f4").tobytes()
    return struct.pack("<IQQ", 16 + len(body), lo_hz, lo_hz + 5_000_000) + body


def test_fft_size_matches_hackrf_sweep():
    # 20e6 / w, rounded up until (n + 4) % 8 == 0 - values checked against hackrf_sweep.c
    assert [fft_size_for(w) for w in (500_000, 100_000, 40_000, 4445, 2470, 2445)] == [44, 204, 500, 4500, 8100, 8180]
    with pytest.raises(ValueError):
        fft_size_for(2444)


def test_record_reader_handles_split_and_joined_chunks():
    a, b = record(2_400_000_000, np.arange(2025)), record(2_410_000_000, np.ones(2025))
    r = RecordReader()
    got = list(r.records_of(a[:1000])) + list(r.records_of(a[1000:] + b[:7])) + list(r.records_of(b[7:]))
    assert [(lo, v.size) for lo, _, v in got] == [(2_400_000_000, 2025), (2_410_000_000, 2025)]
    assert got[0][2][5] == 5.0
    # several records in one chunk come back as one batch; a different length starts a new one
    batches = list(RecordReader().feed(a + b + record(2_420_000_000, np.zeros(1125))))
    assert [v.shape for _, _, v in batches] == [(2, 2025), (1, 1125)]
    with pytest.raises(ValueError):
        list(RecordReader().feed(struct.pack("<IQQ", 3, 0, 5)))


def test_folding_sums_power_into_the_500k_grid():
    band = BandConfig("2.4", 2400, 2420)
    fo = BandFolder(band)
    vals = np.full(2025, -85.0, dtype="<f4")           # 202.5 fine bins per 500 kHz
    grid, db = fo.fold(2_405_000_000, 2_410_000_000, vals)
    assert list(grid) == list(range(10, 20))
    assert np.allclose(db, -85.0 + 10 * np.log10(202.5), atol=0.02)
    vals[:202] = -65.0                                  # 20 dB hotter in the first 500 kHz only (202 fine bins)
    _, db = fo.fold(2_405_000_000, 2_410_000_000, vals)
    assert db[0] - db[1] == pytest.approx(20.0, abs=0.1)
    # the batch path used by the live source gives the same numbers
    assert np.allclose(fold_aligned(np.vstack([vals, vals]), 5_000_000, 500_000.0)[1], db, atol=1e-3)
    assert list(fo.grid_aligned(2_405_000_000, 10)) == list(grid) and fo.grid_aligned(2_405_100_000, 10) is None
    # a sweep ends when a segment repeats; the folded line replays through the CSV parser
    assert fo.feed(2_400_000_000, 2_405_000_000, vals, now=10.0) is None
    assert fo.feed(2_405_000_000, 2_410_000_000, vals, now=10.1) is None
    frame = fo.feed(2_400_000_000, 2_405_000_000, vals, now=10.2)
    assert frame is not None and frame.timestamp == 10.0 and np.isnan(frame.powers_dbm[20:]).all()
    line = folded_csv_line(10.0, 2_405_000_000, grid, db, band, 8100)
    p = SweepParser(band)
    p.feed(line)
    assert np.allclose(p.flush().powers_dbm[10:20], db, atol=0.01)
    assert float(line.split(",")[5]) == 8100


def test_live_source_integrate_mode_with_fake_hackrf():
    bands = [BandConfig("2.4", 2400, 2485), BandConfig("5.8", 5645, 5945)]

    class Rec:
        lines = []

        def write_line(self, line):
            self.lines.append(line)

    src = HackRFLive(bands, binary=FAKE, sweep_mode="combined", fft_bin_hz=2470)
    src.recorder = Rec()
    cmd = src.command(None)
    assert cmd[cmd.index("-w") + 1] == "2470" and "-B" in cmd and "stdbuf" not in cmd[0]
    got = {}
    for frame in src.frames():
        got.setdefault(frame.band.name, []).append(frame)
        if all(len(got.get(b.name, [])) >= 2 for b in bands):
            break
    src.stop()
    f = got["2.4"][0]
    assert f.powers_dbm.size == 170 and np.isfinite(f.powers_dbm).all()
    assert abs(float(np.median(f.powers_dbm)) + 72) < 6          # fine bins add back up to the fake's floor
    assert src.status()["fft_size"] == 8100 and len(Rec.lines) > 20
    assert float(Rec.lines[0].split(",")[4]) == 500000.0


def test_noise_shape_from_lower_quantiles():
    rng = np.random.default_rng(1)
    for k, mean_med, rel in ((1, 1.44, 1.0), (100, 1.003, 0.1)):
        db = 10 * np.log10(rng.gamma(k, 1.0 / k, 100_000))
        m, r = noise_shape(float(np.median(db) - np.percentile(db, 25)))
        assert m == pytest.approx(mean_med, rel=0.03) and r == pytest.approx(rel, rel=0.05)


def test_receiver_and_thresholds_must_match():
    base = load_config(os.path.join(ROOT, "config/settings.yaml"))
    integ = deep_merge(base, load_config(os.path.join(ROOT, "config/integrate.yaml")))
    assert receiver_mismatch(base) is None and receiver_mismatch(integ) is None
    assert "false alarms" in receiver_mismatch(integ, integrated=False)
    assert "less sensitively" in receiver_mismatch(base, integrated=True)
    assert all(b.link for b in build_bands(base))


def test_simulator_reproduces_snapshot_and_integrate_noise():
    for bin_hz, n, spread in ((500_000, 44, (4.8, 6.4)), (2470, 8100, (0.3, 0.6))):
        sim = sp.SweepSim([(5700, 5720)], bin_hz, [], seed=2)
        assert sim.n == n and sim.sweep_s == pytest.approx(2 * 3 * 8192 / 20e6)
        band = BandConfig("5.8", 5700, 5720)
        feeder = BandFolder(band) if n > 44 else SweepParser(band)
        rows = []
        for r in sim.records(1.0):
            f = (feeder.feed(r.hz_low, r.hz_low + 5_000_000, r.db.astype("<f4"), r.t) if n > 44
                 else feeder.feed(r.csv()))
            if f is not None:
                rows.append(f.powers_dbm)
        std = float(np.nanstd(np.array(rows), axis=0).mean())
        assert spread[0] < std < spread[1], (n, std)


def test_dji_type_link_on_2g4_is_found_and_bluetooth_wifi_is_not_red():
    # A 9 MHz OFDM link, 1 ms every 5 ms (DJI Mini 3 capture): invisible to the 20 Dec
    # detectors at any level, RED with the link detector.
    before = sensitivity.run("before", "dji24", 21.0, seconds=34.0)
    assert before["first_alarm_s"] is None
    snap = sensitivity.run("snapshot", "dji24", 21.0, seconds=34.0)
    assert snap["first_red_s"] is not None and "RF:LINK:2.4" in snap["keys"]
    integ = sensitivity.run("integrate", "dji24", 12.0, seconds=34.0)
    assert integ["first_red_s"] is not None and integ["first_red_s"] < 10
    # Three Wi-Fi networks, Bluetooth audio and BLE: amber at most.
    for mode in ("snapshot", "integrate"):
        bg = sensitivity.run(mode, "wifi24", seconds=40.0)
        assert bg["red_share"] == 0 and bg["first_red_s"] is None, bg


def test_expresslrs_raster_makes_it_red_but_bluetooth_stays_amber():
    r = sensitivity.run("integrate", "elrs24", 6.0, seconds=30.0)
    assert r["first_red_s"] is not None and "RF:RCLINK:2.4" in r["keys"]
    # ... also underneath Wi-Fi and Bluetooth, which alone never produce it.
    r = sensitivity.run("integrate", "elrs24", 9.0, seconds=34.0, background="wifi24")
    assert "RF:RCLINK:2.4" in r["keys"]
    bg = sensitivity.run("integrate", "btgap24", seconds=40.0)
    assert "RF:RCLINK:2.4" not in bg["keys"] and bg["red_share"] == 0


def test_integrate_mode_sees_weaker_5g8_links():
    # DJI O4-type link (9 MHz, 0.5 ms every 2.4 ms) at 0 dB: nothing before, RED integrated.
    assert sensitivity.run("before", "dji58", 0.0, seconds=34.0)["first_alarm_s"] is None
    assert sensitivity.run("integrate", "dji58", 0.0, seconds=34.0)["first_red_s"] is not None
    # No signal: nothing at all, in either receiver.
    for mode in ("snapshot", "integrate"):
        assert sensitivity.run(mode, "noise58", seconds=40.0)["keys"] == []


def test_sparse_bursts_and_very_strong_links_alarm_in_both_receivers():
    for mode in ("snapshot", "integrate"):
        r = sensitivity.run(mode, "sparse58", 25.0, seconds=60.0)
        assert r["first_red_s"] is not None and any(k.startswith("RF:SPARSE:5.8") for k in r["keys"]), (mode, r)
        # A drone right next to the unit: its skirts light the neighbouring spectrum; the block must stay narrow.
        r = sensitivity.run(mode, "dji24", 45.0, seconds=34.0)
        assert r["first_red_s"] is not None and "RF:LINK:2.4" in r["keys"], (mode, r)


def test_watchdog_waits_for_a_slow_first_fft(tmp_path):
    """hackrf_sweep plans its long FFT before printing anything (over 8 s on the Pi):
    the watchdog must not kill it during that time, only after data has flowed."""
    import threading
    import time
    slow = tmp_path / "slow_sweep.py"
    slow.write_text("#!/usr/bin/env python3\nimport os, sys, time\ntime.sleep(2.5)\n"
                    f"os.execv(sys.executable, [sys.executable, {FAKE!r}] + sys.argv[1:])\n")
    slow.chmod(0o755)
    bands = [BandConfig("2.4", 2400, 2485, fhss=True, vtx=False)]
    assert HackRFLive(bands, binary=FAKE).start_grace_s == 0            # snapshot mode: unchanged
    assert HackRFLive(bands, binary=FAKE, fft_bin_hz=2470).start_grace_s >= 120
    src = HackRFLive(bands, binary=str(slow), sweep_mode="combined", fft_bin_hz=2470, stall_s=1.0)
    got = []
    t = threading.Thread(target=lambda: [got.append(f) for f in src.frames() if len(got) < 3 or src.stop()], daemon=True)
    t.start()
    deadline = time.monotonic() + 12
    while len(got) < 3 and time.monotonic() < deadline:
        time.sleep(0.1)
    src.stop()
    t.join(timeout=5)
    assert len(got) >= 3 and src.stalls == 0
