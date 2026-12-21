#!/usr/bin/env python3
"""Can this computer keep up with integrate mode?  (no HackRF needed)

In integrate mode ``hackrf_sweep -w 2470 -B`` sends about 1630 records a second
(13 MB/s); each has to be folded onto the 500 kHz grid and every finished sweep
classified.  This feeds synthetic records through that exact code as fast as it
goes and compares the rate with what the HackRF delivers.

    .venv/bin/python scripts/bench_integrate.py                 # the site profile (2.4 + 5.8 GHz)
    .venv/bin/python scripts/bench_integrate.py --fft-bin-hz 4445
    .venv/bin/python scripts/bench_integrate.py --overlay config/pi.yaml --overlay config/site5g.yaml

It does not measure hackrf_sweep itself (its 8100-point FFT is light work next to
this); check that with ``top`` during the first live run.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from main import build_bands, build_engine, deep_merge, load_config  # noqa: E402
from sources.hackrf_bin import BandFolder, RecordReader, csv_stamp, fft_size_for, fold_aligned, folded_csv_line  # noqa: E402
from sources.hackrf_live import band_for_hz  # noqa: E402

RECORDS_PER_S = 2 * 20e6 / (3 * 8192)          # two 5 MHz records per tuning, 1.2288 ms per tuning


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("--fft-bin-hz", type=int, default=None, help="default: rf.hackrf.fft_bin_hz of the profile")
    ap.add_argument("--seconds", type=float, default=20.0, help="how much air time to process")
    a = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "config/settings.yaml"))
    for ov in a.overlay or ["config/site.yaml"]:
        cfg = deep_merge(cfg, load_config(ov if os.path.isabs(ov) else os.path.join(ROOT, ov)))
    cfg = deep_merge(cfg, load_config(os.path.join(ROOT, "config/integrate.yaml")))
    cfg = deep_merge(cfg, {"wifi": {"enabled": False}})
    bin_hz = a.fft_bin_hz or int(cfg["rf"]["hackrf"]["fft_bin_hz"])
    n = fft_size_for(bin_hz) // 4
    bands = build_bands(cfg)
    engine = build_engine(cfg, bands)
    engine.start()
    folders = {b.name: BandFolder(b) for b in bands}
    lows = [int(b.start_mhz) * 1_000_000 + s * 20_000_000 + off * 5_000_000
            for b in bands for s in range(max(1, -(-int(b.stop_mhz - b.start_mhz) // 20))) for off in (0, 2, 1, 3)]
    rng = np.random.default_rng(1)
    pool = [(-85.0 + 10 * np.log10(rng.exponential(1.0, n))).astype("<f4").tobytes() for _ in range(64)]
    sweep = b"".join(struct.pack("<IQQ", 16 + 4 * n, lo, lo + 5_000_000) + pool[i % 64] for i, lo in enumerate(lows))
    total = int(a.seconds * RECORDS_PER_S / len(lows))
    reader = RecordReader()
    t_air = 1_800_000_000.0
    frames = lines = 0
    t0 = time.perf_counter()
    chunk = 1 << 17                                    # the live source reads the pipe in pieces this big
    bin_w = bands[0].bin_width_hz
    for k in range(total):
        now = t_air + k * len(lows) / RECORDS_PER_S
        stamp = csv_stamp(now)
        for c in range(0, len(sweep), chunk):
            for lo_a, hi_a, vals in reader.feed(sweep[c: c + chunk]):
                db = fold_aligned(vals, int(hi_a[0] - lo_a[0]), bin_w)
                for i in range(lo_a.size):
                    lo = int(lo_a[i])
                    b = band_for_hz(bands, lo)
                    fo = folders[b.name]
                    folded = (fo.grid_aligned(lo, db.shape[1]), db[i])
                    lines += len(folded_csv_line(now, lo, folded[0], folded[1], b, n * 4, stamp)) > 0   # the recorder's work
                    frame = fo.feed(lo, int(hi_a[i]), vals[i], now, folded)
                    if frame is not None:
                        frames += 1
                        engine.process_sweep(frame)
    dt = time.perf_counter() - t0
    rate = reader.records / dt
    print(f"FFT {n * 4} points ({bin_hz} Hz bins), bands {[b.name for b in bands]}: "
          f"{reader.records} records, {frames} sweeps in {dt:.1f} s")
    print(f"this computer: {rate:,.0f} records/s   HackRF delivers: {RECORDS_PER_S:,.0f} records/s   "
          f"-> uses {100 * RECORDS_PER_S / rate:.0f} % of one CPU core")
    if rate < 1.5 * RECORDS_PER_S:
        print("NOT ENOUGH headroom: use a larger fft_bin_hz (4445 halves the work) or stay in snapshot mode")
        return 1
    print("OK: enough headroom" if rate > 2.5 * RECORDS_PER_S else "Tight: watch the CPU temperature and 'stalls' on the dashboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
