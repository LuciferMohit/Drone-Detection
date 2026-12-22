#!/usr/bin/env python3
"""Hunt for ONE drone's radio link: search band by band, lock on, focus, confirm.

Made for finding where a drone we cannot detect yet (the "Sanjay" quad, Asteria,
ideaForge) transmits.  Missing other drones meanwhile does not matter: the HackRF
gives every second to the band being examined.  Stop the detector service first
(only one program can use the HackRF):

    sudo systemctl stop drone-detector
    .venv/bin/python scripts/hunt.py --plan sanjay        # 2.4 / 5.1 / 5.8 GHz
    .venv/bin/python scripts/hunt.py --plan wide          # 800-6000 MHz, for Asteria / ideaForge
    .venv/bin/python scripts/hunt.py --ranges 2400:2500,5700:5900 --dwell 15

The run is interactive and has four steps:

1. BACKGROUND - drone and its controller OFF.  Every segment of the plan is swept
   for ``--dwell`` seconds; how often each 0.5 MHz bin carries a strong burst is
   saved as the reference.
2. SEARCH - switch the drone (and controller) ON.  Segment by segment, the same
   measurement is repeated and compared with the reference.  A frequency range whose
   burst rate rises clearly (``--min-rise`` and a statistical z-score) is a HIT and
   the search stops there ("locks on").
3. FOCUS - a narrow sweep around the hit for ``--focus-s`` seconds: centre, width,
   share of sweeps, peak level and burst timing.  The narrow sweep is repeated with
   the tuning grid shifted by 10 MHz: a real transmitter stays at the same frequency,
   a receiver artefact (image) moves or vanishes.  ``--iq-s`` > 0 also records raw IQ
   with hackrf_transfer for later analysis (20 Msps, 40 MB per second!).
4. CONFIRM - switch the drone OFF again: the hit must disappear.  Only a hit that
   rises with the drone ON and falls with it OFF is reported as the drone.

Everything is written to ``--out`` (default hunt/<date-time>/): report.md, the
measurements (npz) and the raw sweeps of the focus step (csv.gz, replayable).
No network names or addresses are recorded - the HackRF only sees power.
Use ``--yes`` to skip the Enter prompts (timed runs: switch at the printed times).
"""

from __future__ import annotations

import argparse
import gzip
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import BandConfig  # noqa: E402
from sources.hackrf_csv import SweepParser  # noqa: E402

PLANS = {
    # The Sanjay quad's published link bands are 2401.5-2481.5 and 5725-5850 MHz; 5.1 GHz
    # and the rest of 5.8 GHz are included because unexplained links were seen there.
    "sanjay": [(2400, 2500), (5700, 5800), (5800, 5900), (5150, 5250), (5600, 5700), (5900, 6000)],
    # Everything the HackRF sweeps well: Asteria / ideaForge publish no frequencies.
    "wide": [(lo, lo + 100) for lo in range(800, 6000, 100)],
}
# Wide plan: the bands where drone links usually are come first.
_FIRST = [(2400, 2500), (5700, 5800), (5800, 5900), (5100, 5200), (5200, 5300), (900, 1000), (1400, 1500)]
PLANS["wide"] = _FIRST + [r for r in PLANS["wide"] if r not in _FIRST]


# --------------------------------------------------------------------------- #
# Sweeping
# --------------------------------------------------------------------------- #
@dataclass
class Capture:
    lo: float
    hi: float
    freqs: np.ndarray
    rows: list = field(default_factory=list)      # power per bin, one row per sweep
    times: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.rows)

    def array(self) -> np.ndarray:
        return np.vstack(self.rows) if self.rows else np.zeros((0, self.freqs.size))


class Sweeper:
    def __init__(self, binary: str, lna: int, vga: int, amp: int, bin_hz: int, raw_dir: Optional[str] = None):
        self.binary, self.lna, self.vga, self.amp, self.bin_hz = binary, lna, vga, amp, bin_hz
        self.raw_dir = raw_dir

    def command(self, lo: int, hi: int) -> list[str]:
        cmd = self.binary.split() + ["-f", f"{lo}:{hi}", "-w", str(self.bin_hz),
                                     "-l", str(self.lna), "-g", str(self.vga), "-a", str(self.amp)]
        return (["stdbuf", "-oL"] + cmd) if shutil.which("stdbuf") else cmd

    def capture(self, lo: int, hi: int, seconds: float, save_as: Optional[str] = None) -> Capture:
        band = BandConfig(f"{lo}-{hi}", lo, hi, bin_width_hz=self.bin_hz)
        parser = SweepParser(band)
        cap = Capture(lo, hi, band.bin_centers_mhz())
        raw = gzip.open(save_as, "wt") if save_as else None
        proc = subprocess.Popen(self.command(lo, hi), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1, start_new_session=True)
        t_end = time.monotonic() + seconds
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if raw is not None:
                    raw.write(line)
                fr = parser.feed(line)
                if fr is not None:
                    cap.rows.append(fr.powers_dbm.copy())
                    cap.times.append(fr.timestamp)
                if time.monotonic() >= t_end:
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if raw is not None:
                raw.close()
        if cap.n == 0:
            err = (proc.stderr.read() if proc.stderr else "")[-300:]
            raise RuntimeError(f"hackrf_sweep gave no data for {lo}-{hi} MHz: {err.strip() or 'no output'}"
                               " (is the detector service stopped?  sudo systemctl stop drone-detector)")
        return cap


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
@dataclass
class Stats:
    floor: np.ndarray        # per-bin median power
    occ: np.ndarray          # share of sweeps with a burst (power > floor + thr_db)
    peak: np.ndarray         # 99th percentile power
    n: int


def stats_of(cap: Capture, thr_db: float, floor: Optional[np.ndarray] = None) -> Stats:
    a = cap.array()
    with np.errstate(all="ignore"):
        med = np.nanmedian(a, axis=0) if floor is None else floor
        # Judge every bin against the QUIET level of its neighbourhood, so a transmitter
        # that is on in most sweeps still counts (its own median is raised).
        quiet = np.nanpercentile(med, 25) if np.any(np.isfinite(med)) else -100.0
        ref = np.minimum(med, quiet + 6.0)
        occ = np.nanmean(a > (ref + thr_db), axis=0)
        peak = np.nanpercentile(a, 99, axis=0)
    return Stats(med, np.nan_to_num(occ), peak, cap.n)


@dataclass
class Hit:
    lo: float
    hi: float
    center: float
    occ_off: float
    occ_on: float
    z: float
    peak_db: float

    def label(self) -> str:
        return (f"{self.lo:.1f}-{self.hi:.1f} MHz (centre {self.center:.1f}): bursts in "
                f"{self.occ_on:.1%} of sweeps ON vs {self.occ_off:.1%} OFF, z {self.z:.0f}, "
                f"peak {self.peak_db:.0f} dB")


def find_hits(freqs: np.ndarray, off: Stats, on: Stats, min_rise: float, min_z: float) -> list[Hit]:
    p = (off.occ * off.n + on.occ * on.n) / max(1, off.n + on.n)
    se = np.sqrt(np.maximum(p * (1 - p), 1e-6) * (1 / max(1, off.n) + 1 / max(1, on.n)))
    z = (on.occ - off.occ) / se
    good = (on.occ - off.occ >= min_rise) & (z >= min_z)
    idx = np.flatnonzero(good)
    hits: list[Hit] = []
    if idx.size == 0:
        return hits
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > 4:                       # bins within 2 MHz belong together
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    bw = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.5
    for s, e in runs:
        k = s + int(np.argmax(on.occ[s:e] - off.occ[s:e]))
        hits.append(Hit(float(freqs[s] - bw / 2), float(freqs[e - 1] + bw / 2), float(freqs[k]),
                        float(off.occ[s:e].max()), float(on.occ[s:e].max()), float(z[s:e].max()),
                        float(np.nanmax(on.peak[s:e]))))
    hits.sort(key=lambda h: h.z * (h.occ_on - h.occ_off), reverse=True)
    return hits


def describe_focus(cap: Capture, st: Stats, center: float, thr_db: float) -> dict:
    """Centre, width, duty and burst timing of the signal near ``center``."""
    f = cap.freqs
    near = np.abs(f - center) <= 15
    occ = np.where(near, st.occ, 0.0)
    k = int(np.argmax(occ))
    top = float(occ[k])
    lo = hi = k
    while lo > 0 and near[lo - 1] and occ[lo - 1] >= top * 0.25:
        lo -= 1
    while hi < f.size - 1 and near[hi + 1] and occ[hi + 1] >= top * 0.25:
        hi += 1
    w = occ[lo:hi + 1]
    centre = float(np.sum(f[lo:hi + 1] * w) / np.sum(w)) if np.sum(w) > 0 else float(f[k])
    a = cap.array()
    with np.errstate(all="ignore"):
        quiet = np.nanpercentile(st.floor, 25)
        ref = np.minimum(st.floor, quiet + 6.0)[lo:hi + 1]
        hit = np.any(a[:, lo:hi + 1] > ref + thr_db, axis=1) if a.size else np.zeros(0, bool)
    t = np.asarray(cap.times)
    gaps = np.diff(t[hit]) if hit.sum() > 2 else np.zeros(0)
    sweep_s = float(np.median(np.diff(t))) if t.size > 2 else float("nan")
    bw = float(f[1] - f[0]) if f.size > 1 else 0.5
    return {"centre_mhz": round(centre, 2), "peak_mhz": float(f[k]), "width_mhz": float(f[hi] - f[lo] + bw),
            "lo_mhz": float(f[lo] - bw / 2), "hi_mhz": float(f[hi] + bw / 2), "share_of_sweeps": round(top, 3),
            "any_burst_share": round(float(hit.mean()), 3) if hit.size else 0.0,
            "sweeps": cap.n, "sweep_period_s": round(sweep_s, 4),
            "burst_gap_median_s": round(float(np.median(gaps)), 3) if gaps.size else None,
            "peak_db": float(np.nanmax(st.peak[lo:hi + 1]))}


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
class Hunt:
    def __init__(self, args, sweeper: Sweeper, ask: Callable[[str], None], log: Callable[[str], None]):
        self.a, self.sw, self.ask, self.log = args, sweeper, ask, log
        self.report: list[str] = []

    def note(self, text: str = "") -> None:
        self.report.append(text)
        self.log(text)

    def _seg(self, lo: int, hi: int, seconds: float, save: Optional[str] = None) -> Capture:
        cap = self.sw.capture(lo, hi, seconds, save)
        rate = cap.n / max(1e-6, seconds)
        self.log(f"   {lo}-{hi} MHz: {cap.n} sweeps ({rate:.0f}/s)")
        return cap

    def run(self, plan: list[tuple[int, int]]) -> Optional[dict]:
        a = self.a
        self.note(f"# Hunt {datetime.now():%Y-%m-%d %H:%M:%S}")
        self.note(f"Plan: {', '.join(f'{lo}-{hi}' for lo, hi in plan)} MHz, dwell {a.dwell:.0f} s, "
                  f"burst threshold {a.thr_db:.0f} dB, min rise {a.min_rise:.0%}, z >= {a.min_z:.0f}")
        # 1. background
        self.ask("STEP 1 - BACKGROUND: switch the drone AND its controller OFF")
        self.note(f"\n## 1. Background (drone OFF) from {datetime.now():%H:%M:%S}")
        base: dict[tuple[int, int], Stats] = {}
        for lo, hi in plan:
            base[(lo, hi)] = stats_of(self._seg(lo, hi, a.dwell), a.thr_db)
        # 2. search
        self.ask("STEP 2 - SEARCH: switch the drone and controller ON (motors may stay off)")
        self.note(f"\n## 2. Search (drone ON) from {datetime.now():%H:%M:%S}")
        found: Optional[tuple[tuple[int, int], Hit]] = None
        for rnd in range(a.rounds):
            for lo, hi in plan:
                cap = self._seg(lo, hi, a.dwell)
                off = base[(lo, hi)]
                on = stats_of(cap, a.thr_db, floor=off.floor)
                hits = find_hits(cap.freqs, off, on, a.min_rise, a.min_z)
                if hits:
                    self.note(f"- {datetime.now():%H:%M:%S} HIT in {lo}-{hi} MHz: {hits[0].label()}")
                    for h in hits[1:3]:
                        self.note(f"  - also {h.label()}")
                    found = ((lo, hi), hits[0])
                    break
                self.log(f"     nothing new (max rise {np.max(on.occ - off.occ):+.1%})")
            if found:
                break
        if not found:
            self.note("\nNo segment changed when the drone was switched on.  Either it transmits "
                      "outside this plan (try --plan wide), its bursts are below the threshold "
                      "(try --thr-db 12, or move the antenna closer), or it was not transmitting.")
            return None
        (lo, hi), hit = found
        # 3. focus
        self.note(f"\n## 3. Focus on {hit.center:.1f} MHz from {datetime.now():%H:%M:%S} (drone ON)")
        f_lo = int(math.floor((hit.center - 20) / 10) * 10)
        cap_a = self._seg(f_lo, f_lo + 40, a.focus_s, os.path.join(a.out, "focus_a.csv.gz"))
        st_a = stats_of(cap_a, a.thr_db, floor=None)
        d_a = describe_focus(cap_a, st_a, hit.center, a.thr_db)
        cap_b = self._seg(f_lo + 10, f_lo + 50, a.focus_s / 2, os.path.join(a.out, "focus_b_shifted.csv.gz"))
        st_b = stats_of(cap_b, a.thr_db, floor=None)
        d_b = describe_focus(cap_b, st_b, hit.center, a.thr_db)
        tol = max(2.0, d_a["width_mhz"] / 3)
        moved = abs(d_a["centre_mhz"] - d_b["centre_mhz"]) > tol or d_b["share_of_sweeps"] < 0.3 * d_a["share_of_sweeps"]
        self.note(f"- signal: {d_a['lo_mhz']:.1f}-{d_a['hi_mhz']:.1f} MHz (width ~{d_a['width_mhz']:.1f} MHz), "
                  f"centre {d_a['centre_mhz']:.1f} MHz, bursts in {d_a['share_of_sweeps']:.1%} of sweeps, "
                  f"peak {d_a['peak_db']:.0f} dB, one sweep every {d_a['sweep_period_s'] * 1000:.0f} ms, "
                  f"median gap between caught bursts {d_a['burst_gap_median_s']} s")
        self.note(f"- shifted-grid check: centre {d_b['centre_mhz']:.1f} MHz, {d_b['share_of_sweeps']:.1%} of sweeps -> "
                  + ("**MOVED / VANISHED: probably a receiver image, not a real transmitter at this frequency**"
                     if moved else "same place: a real transmitter"))
        iq_file = None
        if a.iq_s > 0:
            iq_file = self.iq(d_a["centre_mhz"])
        # 4. confirm
        self.ask("STEP 4 - CONFIRM: switch the drone and controller OFF again")
        self.note(f"\n## 4. Confirm (drone OFF) from {datetime.now():%H:%M:%S}")
        cap_c = self._seg(f_lo, f_lo + 40, a.focus_s / 2)
        st_c = stats_of(cap_c, a.thr_db, floor=st_a.floor)
        d_c = describe_focus(cap_c, stats_of(cap_c, a.thr_db, floor=None), hit.center, a.thr_db)
        k = int(np.argmin(np.abs(cap_a.freqs - d_a["centre_mhz"])))
        sel = slice(max(0, k - 4), k + 5)
        on_share, off_share = float(st_a.occ[sel].max()), float(st_c.occ[sel].max())
        gone = off_share <= max(0.02, on_share * 0.3)
        self.note(f"- with the drone OFF: {off_share:.1%} of sweeps (ON: {on_share:.1%}) -> "
                  + ("**gone: this is the drone's signal**" if gone else
                     "**still there: NOT the drone (something else switched on at the same time)**"))
        verdict = ("DRONE SIGNAL" if gone and not moved else "IMAGE - check the real frequency" if gone and moved
                   else "NOT CONFIRMED")
        self.note(f"\n## Result: {verdict}")
        self.note(f"- centre {d_a['centre_mhz']:.1f} MHz, width ~{d_a['width_mhz']:.1f} MHz, "
                  f"bursts in {d_a['share_of_sweeps']:.1%} of sweeps")
        result = {"verdict": verdict, "hit": hit.__dict__, "focus": d_a, "shifted": d_b, "off": d_c,
                  "image_suspected": bool(moved), "gone_when_off": bool(gone), "iq_file": iq_file}
        np.savez_compressed(os.path.join(a.out, "focus.npz"), freqs=cap_a.freqs, occ_on=st_a.occ,
                            occ_off=st_c.occ, floor=st_a.floor, peak=st_a.peak)
        return result

    def iq(self, center_mhz: float) -> Optional[str]:
        a = self.a
        binary = shutil.which("hackrf_transfer")
        if not binary:
            self.note("- IQ capture skipped: hackrf_transfer not found")
            return None
        path = os.path.join(a.out, f"iq_{center_mhz:.1f}MHz_20Msps.cs8")
        n = int(a.iq_s * 20e6)
        cmd = [binary, "-r", path, "-f", str(int(center_mhz * 1e6)), "-s", "20000000", "-n", str(n),
               "-l", str(a.lna), "-g", str(a.vga), "-a", str(a.amp)]
        self.log(f"   recording {a.iq_s:.1f} s of IQ at {center_mhz:.1f} MHz ...")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.iq_s + 30)
        ok = r.returncode == 0 and os.path.exists(path)
        self.note(f"- IQ: {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB, 8-bit I/Q, 20 Msps)"
                  if ok else f"- IQ capture failed: {r.stderr.strip()[-200:]}")
        return path if ok else None


def parse_ranges(text: str) -> list[tuple[int, int]]:
    out = []
    for part in text.split(","):
        lo, hi = (int(float(x)) for x in part.split(":"))
        if not 1 <= lo < hi <= 6000:
            raise argparse.ArgumentTypeError(f"bad range {part}")
        out.append((lo, hi))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=sorted(PLANS), default="sanjay")
    ap.add_argument("--ranges", type=parse_ranges, help="instead of --plan: e.g. 2400:2500,5700:5900")
    ap.add_argument("--dwell", type=float, default=10.0, help="seconds per segment (background and search)")
    ap.add_argument("--rounds", type=int, default=2, help="search passes over the plan before giving up")
    ap.add_argument("--focus-s", type=float, default=60.0)
    ap.add_argument("--iq-s", type=float, default=0.0, help="raw IQ seconds at the hit (40 MB/s), 0 = off")
    ap.add_argument("--thr-db", type=float, default=15.0, help="burst = this much above the quiet floor")
    ap.add_argument("--min-rise", type=float, default=0.03, help="share-of-sweeps rise that counts as a hit")
    ap.add_argument("--min-z", type=float, default=5.0, help="statistical strength of a hit (5 = ~800 sweeps for a 4 %% link)")
    ap.add_argument("--lna", type=int, default=32)
    ap.add_argument("--vga", type=int, default=32)
    ap.add_argument("--amp", type=int, default=0)
    ap.add_argument("--bin-hz", type=int, default=500000)
    ap.add_argument("--binary", default="hackrf_sweep")
    ap.add_argument("--out", default=None, help="output folder (default hunt/<date-time>)")
    ap.add_argument("--yes", action="store_true", help="do not wait for Enter between steps")
    ap.add_argument("--wait-s", type=float, default=0.0, help="with --yes: pause this long at each switch")
    a = ap.parse_args(argv)
    a.out = a.out or os.path.join("hunt", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(a.out, exist_ok=True)
    if not shutil.which(a.binary.split()[0]):
        print(f"'{a.binary}' not found (sudo apt install hackrf)", file=sys.stderr)
        return 2
    plan = a.ranges or PLANS[a.plan]

    def ask(msg: str) -> None:
        print(f"\n\033[1;36m>>> {msg}\033[0m  [{datetime.now():%H:%M:%S}]", flush=True)
        if a.yes:
            time.sleep(a.wait_s)
        else:
            try:                                 # a key pressed during the long wait must not answer this prompt
                import termios
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
            except Exception:                    # noqa: BLE001 - not a terminal
                pass
            input("    press Enter when done ... ")

    hunt = Hunt(a, Sweeper(a.binary, a.lna, a.vga, a.amp, a.bin_hz), ask, lambda s: print(s, flush=True))
    try:
        result = hunt.run(plan)
    except KeyboardInterrupt:
        hunt.note("\n(stopped by the operator)")
        result = None
    except RuntimeError as exc:
        hunt.note(f"\nERROR: {exc}")
        result = None
    with open(os.path.join(a.out, "report.md"), "w") as fh:
        fh.write("\n".join(hunt.report) + "\n")
    print(f"\nreport: {os.path.join(a.out, 'report.md')}")
    return 0 if result and result["verdict"] == "DRONE SIGNAL" else 1


if __name__ == "__main__":
    sys.exit(main())
