#!/usr/bin/env python3
"""Stand-in for ``hackrf_sweep`` (stdlib only) - same CLI flags, same CSV output,
and with ``-B`` the same binary records (integrate mode, e.g. ``-w 2470 -B``).

Used by the test suite and handy for trying ``--mode live`` / ``hybrid``
without a HackRF:  ``python main.py --mode hybrid --hackrf-binary tests/fake_hackrf_sweep.py``

Environment knobs:
    FAKE_HACKRF_FAIL=notfound   mimic an unplugged HackRF
    FAKE_HACKRF_FAIL=busy       mimic a HackRF held by another program
    FAKE_HACKRF_FLOOR=-72       noise floor in (uncalibrated) dB, like a real HackRF
    FAKE_HACKRF_RATE=40         sweeps per second
    FAKE_HACKRF_TONE=2466:0.3:-40   a bursty transmitter: centre MHz, share of sweeps
                                    it is caught in, level dB (several: separate with ;)
"""

import argparse
import array
import math
import os
import random
import struct
import sys
import time
from datetime import datetime

SEG = 5_000_000
STEP = 20_000_000


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-f", required=True, action="append")   # real hackrf_sweep: up to 10 ranges
    ap.add_argument("-w", type=int, default=1_000_000)
    ap.add_argument("-N", type=int, default=0)
    ap.add_argument("-l", type=int, default=16)
    ap.add_argument("-g", type=int, default=20)
    ap.add_argument("-a", type=int, default=0)
    ap.add_argument("-d")
    ap.add_argument("-p")
    ap.add_argument("-B", action="store_true")
    a, _ = ap.parse_known_args()

    fail = os.environ.get("FAKE_HACKRF_FAIL")
    if fail == "notfound":
        print("hackrf_open() failed: HACKRF_ERROR_NOT_FOUND (-5)", file=sys.stderr)
        return 1
    if fail == "busy":
        print("hackrf_open() failed: Resource busy (-1000)", file=sys.stderr)
        return 1

    ranges = []
    for spec in a.f:
        lo, hi = (int(x) for x in spec.split(":"))
        ranges.append((lo, max(1, math.ceil((hi - lo) / 20))))  # real hackrf_sweep rounds the top edge up
    lo, steps = ranges[0]
    floor = float(os.environ.get("FAKE_HACKRF_FLOOR", "-72")) - (0 if not a.a else 8)
    rate = float(os.environ.get("FAKE_HACKRF_RATE", "40"))
    bins = SEG // a.w
    if a.B:
        # Real tool: FFT size = 20e6 / w rounded up until (n + 4) % 8 == 0; a record holds n / 4 values.
        n_fft = 20_000_000 // a.w
        while (n_fft + 4) % 8:
            n_fft += 1
        bins = n_fft // 4
        fine = 10 * math.log10(bins / 10)          # so that 500 kHz of fine bins add up to ``floor``
        pool = [array.array("f", (floor - fine + random.gauss(0, 2.5) for _ in range(bins))) for _ in range(8)]
        out = sys.stdout.buffer
    tones = []
    for spec in filter(None, os.environ.get("FAKE_HACKRF_TONE", "").split(";")):
        c, duty, lvl = (float(x) for x in spec.split(":"))
        tones.append((c, duty, lvl))
    print(f"call hackrf_sample_rate_set(20.000 MHz)\nSweeping from {lo} MHz to {lo + steps * 20} MHz",
          file=sys.stderr, flush=True)
    n = 0
    while a.N == 0 or n < a.N:
        now = datetime.now()
        d, t = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S.%f")
        lit = [(c, lvl) for c, duty, lvl in tones if random.random() < duty]
        for s, (lo_r, step_r) in ((s, r) for r in ranges for s in range(r[1])):
            base = lo_r * 1_000_000 + s * STEP
            for off in (0, 2, 1, 3):
                f0 = base + off * SEG
                if a.B:
                    row = array.array("f", random.choice(pool))
                    for c, lvl in lit:
                        i0 = max(0, int((c - 1.0 - f0 / 1e6) * 1e6 / (SEG / bins)))
                        i1 = min(bins, int((c + 1.0 - f0 / 1e6) * 1e6 / (SEG / bins)))
                        for i in range(i0, i1):
                            row[i] = lvl - fine
                    out.write(struct.pack("<IQQ", 16 + 4 * bins, f0, f0 + SEG) + row.tobytes())
                    continue
                row = [random.gauss(floor, 2.5) for _ in range(bins)]
                for c, lvl in lit:
                    for i in range(bins):
                        if abs(f0 / 1e6 + (i + 0.5) * a.w / 1e6 - c) <= 1.0:
                            row[i] = lvl + random.gauss(0, 1.0)
                vals = ", ".join(f"{v:.2f}" for v in row)
                print(f"{d}, {t}, {f0}, {f0 + SEG}, {a.w:.2f}, 20, {vals}")
        sys.stdout.flush()
        n += 1
        time.sleep(1.0 / rate)
    print(f"Sweeping finished: {n} sweeps", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
