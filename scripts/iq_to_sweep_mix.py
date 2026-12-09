#!/usr/bin/env python3
"""Mix a real drone recording into a REAL HackRF One background recording.

    .venv/bin/python scripts/iq_to_sweep_mix.py \\
        --baseline recordings/hackrf_baseline/raw_sweep_*.csv.gz \\
        --drone datasets_cache/spectra/rfuav_flysky_fs_i6x.npz --snr-db 12 -o mixed.csv.gz

Input 1 - the baseline: an unmodified ``hackrf_sweep`` capture from our own HackRF
(written by ``main.py --record-raw``).  Its timestamps, 8-bit noise floor, bin
layout (454.545 kHz bins, 11 per 5 MHz line) and band-switching gaps are kept
exactly; only the dB values change where the drone is added.

Input 2 - a drone: a ``datasets_cache/spectra/*.npz`` made by
``scripts/fetch_sample_datasets.py`` - single-shot 454.545 kHz FFT snapshots every
0.2 ms of real IQ (the same ~2.2 us measurement window hackrf_sweep uses per bin).

Mixing, per CSV line inside the injection window ``[--start-s, --end-s)``:

1. drone time  tau = line time - injection start (+ --phase-s), wrapped over the
   clip, where the line time is the sweep timestamp plus the line's position in
   the sweep (hackrf_sweep stamps a whole sweep with one time), so hop dwell and
   burst duty are sampled the way the HackRF would sample them;
2. drone excess = snapshot power minus the recording's own noise floor, kept only
   where it is > ``--keep-db`` (12 dB) above that floor, so the recording's noise is
   not added on top of our real noise.  (Single-shot FFT noise is Rayleigh: at 8 dB
   ~1.3% of noise-only bins survive, i.e. 2-4 fake "hops" per snapshot once scaled
   up; at 12 dB it is ~2e-5, measured 0 outside the real signal);
3. scaled so the drone's peak (99.9th percentile of its excess) sits ``--snr-db``
   above the REAL HackRF p90 of that band, then power-summed:
   ``10*log10(10^(base/10) + gain*excess)``.

``--center-mhz`` moves the recording's centre frequency (e.g. to place a
baseband clip in an ISM band).  A sidecar ``<out>.json`` records the injection
window, gain and per-sweep visibility statistics used by the benchmark.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from main import build_bands, deep_merge, load_config  # noqa: E402

TUNE_MHZ = 20.0


def _ts(date_s: str, time_s: str) -> float:
    s = f"{date_s.strip()} {time_s.strip()}"
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).timestamp()
        except ValueError:
            pass
    raise ValueError(f"bad timestamp {s!r}")


def _open(path: str, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if path.endswith(".gz") else open(path, mode, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Drone source
# --------------------------------------------------------------------------- #
@dataclass
class Tile:
    freqs: np.ndarray        # (F,) MHz, ascending
    excess: np.ndarray       # (T, F) linear excess power (recording units)
    dt: float


class DroneSource:
    """Time/frequency lookup of a recording's excess power."""

    def __init__(self, path: str, center_mhz: Optional[float] = None, keep_db: float = 12.0,
                 edge_trim_mhz: float = 3.0):
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.meta = {k: (z[k].item() if z[k].ndim == 0 else None) for k in z.files}
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.signal_type = str(z["signal_type"])
        self.band = str(z["band"])
        self.source = str(z["source"])
        dt = float(z["snap_dt"])
        keep = 10 ** (keep_db / 10)
        self.tiles: list[Tile] = []
        if str(z["kind"]) == "clip":
            freqs = z["freqs_mhz"].astype(float)
            shift = 0.0 if center_mhz is None else center_mhz - float(z["fc_hz"]) / 1e6
            P = z["snapshots"].astype(np.float64)
            inner = (freqs > freqs[0] + edge_trim_mhz) & (freqs < freqs[-1] - edge_trim_mhz)
            noise = float(np.median(P[:, inner]))
            ex = np.where(P > keep * noise, P - noise, 0.0)
            ex[:, ~inner] = 0.0
            self.tiles.append(Tile(freqs + shift, ex, dt))
            self.noise_note = f"median of the clip ({10 * math.log10(noise):.1f} dB rel)"
        else:  # "tiles": Zenodo HackRF sweep, one 20 MHz tile per centre
            centers = z["tile_centers_mhz"].astype(float)
            S = z["tile_snapshots"].astype(np.float64)          # (tiles, T, nfft)
            nfft = S.shape[2]
            # Zenodo captures are zero-padded after ~6.6 ms (short USB reads): drop the
            # all-zero snapshots, or they drag the noise median ~16 dB too low.
            valid = S.sum(axis=2) > 0                             # (tiles, T)
            n_ok = int(valid.sum(axis=1).min())
            S = np.stack([S[i][valid[i]][:n_ok] for i in range(S.shape[0])])
            sig_c = 5840.0 if center_mhz is None else center_mhz
            far = np.abs(centers - 5840.0) >= 80.0                # tiles without the VTX
            noise = float(np.median(S[far][:, :, nfft // 4:3 * nfft // 4]))
            shift = 0.0 if center_mhz is None else center_mhz - 5840.0
            half = nfft // 2
            for i, c in enumerate(centers):
                f = c + (np.arange(nfft) - half) * float(z["bin_hz"]) / 1e6
                P = S[i]
                ex = np.where(P > keep * noise, P - noise, 0.0)
                ex[:, half - 1:half + 2] = 0.0                    # HackRF DC spike
                ex[:, :3] = 0.0                                   # baseband filter roll-off
                ex[:, -3:] = 0.0
                self.tiles.append(Tile(f + shift, ex, dt))
            self.noise_note = f"median of tiles >= 80 MHz from {sig_c:.0f} MHz"
        nz = np.concatenate([t.excess[t.excess > 0] for t in self.tiles])
        if nz.size == 0:
            raise ValueError(f"{path}: no signal above the recording's noise floor")
        self.peak = float(np.percentile(nz, 99.9))
        self.lo = min(t.freqs[0] for t in self.tiles)
        self.hi = max(t.freqs[-1] for t in self.tiles)

    def excess_at(self, freqs: np.ndarray, tau: float) -> np.ndarray:
        out = np.zeros(freqs.shape)
        for t in self.tiles:
            m = (freqs >= t.freqs[0] - 0.25) & (freqs <= t.freqs[-1] + 0.25)
            if not m.any():
                continue
            k = int(tau / t.dt) % t.excess.shape[0]
            idx = np.clip(np.searchsorted(t.freqs, freqs[m]), 0, len(t.freqs) - 1)
            prev = np.clip(idx - 1, 0, len(t.freqs) - 1)
            near = np.where(np.abs(t.freqs[prev] - freqs[m]) < np.abs(t.freqs[idx] - freqs[m]), prev, idx)
            out[m] = np.maximum(out[m], t.excess[k, near])
        return out


# --------------------------------------------------------------------------- #
# Baseline
# --------------------------------------------------------------------------- #
def band_of(bands, hz_low: float):
    mhz = hz_low / 1e6
    for b in bands:
        top = b.start_mhz + math.ceil((b.stop_mhz - b.start_mhz) / TUNE_MHZ) * TUNE_MHZ
        if math.floor(b.start_mhz) <= mhz < top:
            return b
    return None


def read_baseline(path: str) -> list[list[str]]:
    rows = []
    with _open(path, "r") as fh:
        for ln in fh:
            p = [x.strip() for x in ln.rstrip("\n").split(",")]
            if len(p) >= 7:
                rows.append(p)
    return rows


def band_p90_db(rows: list[list[str]], bands) -> dict[str, float]:
    """Real HackRF p90 per band: median over bins of each bin's 90th percentile."""
    per: dict[str, dict[float, list[float]]] = {b.name: {} for b in bands}
    for p in rows:
        b = band_of(bands, float(p[2]))
        if b is None:
            continue
        lo, bw = float(p[2]), float(p[4])
        for i, v in enumerate(p[6:]):
            f = (lo + (i + 0.5) * bw) / 1e6
            if b.start_mhz <= f < b.stop_mhz:
                per[b.name].setdefault(round(f, 3), []).append(float(v))
    return {name: float(np.median([np.percentile(v, 90) for v in d.values()])) for name, d in per.items() if d}


def mix(baseline: str, drone: DroneSource, out: str, snr_db: float, start_s: float, end_s: float,
        phase_s: float, cfg: dict[str, Any]) -> dict[str, Any]:
    bands = build_bands(cfg)
    rows = read_baseline(baseline)
    p90 = band_p90_db(rows, bands)
    if drone.band not in p90:
        raise SystemExit(f"band {drone.band} not in the baseline / config")
    gain = 10 ** ((p90[drone.band] + snr_db) / 10) / drone.peak
    t_first = _ts(rows[0][0], rows[0][1])
    t_inj, t_end = t_first + start_s, t_first + end_s
    fhss = (cfg["rf"].get("fhss") or {})
    vtx = (cfg["rf"].get("vtx") or {})
    fhss_thr = p90[drone.band] + float(fhss.get("threshold_db", 12.0))

    # Group lines into sweeps (one hackrf_sweep timestamp per sweep and band).
    sweeps: list[tuple[str, list[int]]] = []
    cur_key = None
    for i, p in enumerate(rows):
        b = band_of(bands, float(p[2]))
        key = (p[0], p[1], b.name if b else None)
        if key != cur_key:
            sweeps.append((b.name if b else "", []))
            cur_key = key
        sweeps[-1][1].append(i)
    # Duration of a sweep ~ gap to the next sweep of the same band within a burst (capped).
    times = [_ts(rows[idx[0]][0], rows[idx[0]][1]) for _, idx in sweeps]
    vis = {"sweeps_in_window": 0, "fhss_visible_sweeps": 0, "fhss_run_widths": [], "vtx_block_sweeps": 0,
           "max_mixed_excess_db": -99.0}
    out_rows = rows
    for s, (bname, idx) in enumerate(sweeps):
        if bname != drone.band:
            continue
        t0 = times[s]
        if not (t_inj <= t0 < t_end):
            continue
        dur = 0.05
        if s + 1 < len(sweeps) and sweeps[s + 1][0] == bname:
            dur = min(max(times[s + 1] - t0, 1e-3), 0.1)
        vis["sweeps_in_window"] += 1
        sweep_f, sweep_d = [], []
        for j, li in enumerate(idx):
            p = rows[li]
            lo, bw = float(p[2]), float(p[4])
            vals = np.array([float(v) for v in p[6:]])
            freqs = (lo + (np.arange(vals.size) + 0.5) * bw) / 1e6
            tau = (t0 - t_inj) + phase_s + dur * j / max(1, len(idx))
            ex = drone.excess_at(freqs, tau) * gain
            if ex.any():
                mixed = 10 * np.log10(10 ** (vals / 10) + ex)
                out_rows[li] = p[:6] + [f"{v:.2f}" for v in mixed]
                drone_db = 10 * np.log10(np.maximum(ex, 1e-30))
                sweep_f.extend(freqs.tolist())
                sweep_d.extend(drone_db.tolist())
                vis["max_mixed_excess_db"] = max(vis["max_mixed_excess_db"], float(drone_db.max() - p90[drone.band]))
        if sweep_f:
            order = np.argsort(sweep_f)
            d = np.array(sweep_d)[order]
            hot = d > fhss_thr
            if hot.any():
                vis["fhss_visible_sweeps"] += 1
                runs, k = [], 0
                for h in hot:
                    if h:
                        k += 1
                    elif k:
                        runs.append(k); k = 0
                if k:
                    runs.append(k)
                vis["fhss_run_widths"].extend(runs)
            # VTX: >= min_width of contiguous bins 4 dB+ over p90 (before smoothing)
            block = d > p90[drone.band] + float(vtx.get("threshold_db", 4.0))
            best, k = 0, 0
            for h in block:
                k = k + 1 if h else 0
                best = max(best, k)
            if best * 0.4545 >= float(vtx.get("min_width_mhz", 10.0)):
                vis["vtx_block_sweeps"] += 1
    with _open(out, "w") as fh:
        for p in out_rows:
            fh.write(", ".join(p) + "\n")
    w = vis.pop("fhss_run_widths")
    n = max(1, vis["sweeps_in_window"])
    summary = {
        "baseline": os.path.abspath(baseline), "drone": drone.name, "source": drone.source,
        "signal_type": drone.signal_type, "band": drone.band, "snr_db": snr_db,
        "p90_db": p90, "gain": gain, "drone_peak_rel": drone.peak, "noise_ref": drone.noise_note,
        "t_first": t_first, "t_inj": t_inj, "t_end": t_end, "start_s": start_s, "end_s": end_s,
        "phase_s": phase_s,
        "visibility": {**vis,
                       "fhss_visible_frac": round(vis["fhss_visible_sweeps"] / n, 3),
                       "vtx_block_frac": round(vis["vtx_block_sweeps"] / n, 3),
                       "fhss_run_width_bins_median": float(np.median(w)) if w else None,
                       "fhss_run_width_bins_p90": float(np.percentile(w, 90)) if w else None,
                       "fhss_runs_wider_than_4_bins_frac": round(float(np.mean(np.array(w) > 4)), 3) if w else None},
    }
    with open(out + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Mix a drone recording into a real hackrf_sweep baseline.")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--drone", required=True, help="datasets_cache/spectra/*.npz")
    ap.add_argument("--snr-db", type=float, required=True, help="drone peak above the real band p90 (dB)")
    ap.add_argument("--start-s", type=float, default=20.0)
    ap.add_argument("--end-s", type=float, default=50.0)
    ap.add_argument("--phase-s", type=float, default=0.0, help="offset into the drone recording (s)")
    ap.add_argument("--center-mhz", type=float, help="move the recording's centre frequency")
    ap.add_argument("--keep-db", type=float, default=12.0, help="drone energy kept above its own noise (dB)")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for o in args.overlay:
        cfg = deep_merge(cfg, load_config(o))
    drone = DroneSource(args.drone, center_mhz=args.center_mhz, keep_db=args.keep_db)
    s = mix(args.baseline, drone, args.out, args.snr_db, args.start_s, args.end_s, args.phase_s, cfg)
    print(json.dumps({k: s[k] for k in ("drone", "band", "snr_db", "p90_db", "visibility")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
