#!/usr/bin/env python3
"""Stand-in for ``hackrf_sweep`` (stdlib only) - same CLI flags, same CSV output.

Used by the test suite and handy for trying ``--mode live`` / ``hybrid``
without a HackRF:  ``python main.py --mode hybrid --hackrf-binary tests/fake_hackrf_sweep.py``

Environment knobs:
    FAKE_HACKRF_FAIL=notfound   mimic an unplugged HackRF
    FAKE_HACKRF_FAIL=busy       mimic a HackRF held by another program
    FAKE_HACKRF_FLOOR=-72       noise floor in (uncalibrated) dB, like a real HackRF
    FAKE_HACKRF_RATE=40         sweeps per second
"""

import argparse
import math
import os
import random
import sys
import time
from datetime import datetime

SEG = 5_000_000
STEP = 20_000_000


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-f", required=True)
    ap.add_argument("-w", type=int, default=1_000_000)
    ap.add_argument("-N", type=int, default=0)
    ap.add_argument("-l", type=int, default=16)
    ap.add_argument("-g", type=int, default=20)
    ap.add_argument("-a", type=int, default=0)
    ap.add_argument("-d")
    ap.add_argument("-p")
    a, _ = ap.parse_known_args()

    fail = os.environ.get("FAKE_HACKRF_FAIL")
    if fail == "notfound":
        print("hackrf_open() failed: HACKRF_ERROR_NOT_FOUND (-5)", file=sys.stderr)
        return 1
    if fail == "busy":
        print("hackrf_open() failed: Resource busy (-1000)", file=sys.stderr)
        return 1

    lo, hi = (int(x) for x in a.f.split(":"))
    steps = max(1, math.ceil((hi - lo) / 20))  # real hackrf_sweep rounds the top edge up
    floor = float(os.environ.get("FAKE_HACKRF_FLOOR", "-72")) - (0 if not a.a else 8)
    rate = float(os.environ.get("FAKE_HACKRF_RATE", "40"))
    bins = SEG // a.w
    print(f"call hackrf_sample_rate_set(20.000 MHz)\nSweeping from {lo} MHz to {lo + steps * 20} MHz",
          file=sys.stderr, flush=True)
    n = 0
    while a.N == 0 or n < a.N:
        now = datetime.now()
        d, t = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S.%f")
        for s in range(steps):
            base = lo * 1_000_000 + s * STEP
            for off in (0, 2, 1, 3):
                f0 = base + off * SEG
                vals = ", ".join(f"{random.gauss(floor, 2.5):.2f}" for _ in range(bins))
                print(f"{d}, {t}, {f0}, {f0 + SEG}, {a.w:.2f}, 20, {vals}")
        sys.stdout.flush()
        n += 1
        time.sleep(1.0 / rate)
    print(f"Sweeping finished: {n} sweeps", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
