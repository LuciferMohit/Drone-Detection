#!/usr/bin/env python3
"""SNR benchmark: real drone recordings mixed into a real HackRF background.

    .venv/bin/python scripts/benchmark_dataset.py \\
        --baseline recordings/hackrf_baseline/raw_sweep_*.csv.gz --overlay config/site_test.yaml

For every ``datasets_cache/spectra/*.npz`` and every ``--snr`` level, and for
``--trials`` different offsets into the drone recording, it runs
``iq_to_sweep_mix.py`` (drone injected from ``--start-s`` to ``--end-s``) and
then ``replay_sweep.replay`` with the given config/overlays - the same parser,
classifier and engine as the live detector.  A no-injection control replays the
untouched baseline.

A trial counts as DETECTED when the banner goes RED inside the injection window
with an RF detection in the drone's band.  RELIABLE at an SNR = every trial
detected, first RED within ``--max-latency-s`` and RED for >= ``--min-coverage``
of the window.  Prints a Markdown table (``--out`` also saves it + JSON).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from main import deep_merge, load_config  # noqa: E402

DEFAULT_SNRS = [6, 8, 10, 12, 16, 20]


def load_cfg(config: str, overlays: list[str]) -> dict[str, Any]:
    cfg = load_config(config)
    for o in overlays:
        cfg = deep_merge(cfg, load_config(o))
    cfg.pop("mode", None)
    return cfg


def red_intervals(transitions: list[dict[str, Any]], t_stop: float) -> list[tuple[float, float, list[str]]]:
    out, start, keys = [], None, []
    for t in transitions:
        if t["to"] == "RED" and start is None:
            start, keys = t["t"], t["active"]
        elif t["to"] != "RED" and start is not None:
            out.append((start, t["t"], keys))
            start = None
    if start is not None:
        out.append((start, t_stop, keys))
    return out


def score(report: dict[str, Any], t_inj: Optional[float], t_end: Optional[float], band: Optional[str],
          hold: float) -> dict[str, Any]:
    ends = [t["t"] for t in report["transitions"]] or [0.0]
    reds = red_intervals(report["transitions"], max(ends))
    if t_inj is None:
        return {"false_alarms": len(reds), "red_s": round(sum(b - a for a, b, _ in reds), 2)}
    win_end = t_end + hold
    inside = [(a, b, k) for a, b, k in reds if a < win_end and b > t_inj]
    outside = [(a, b, k) for a, b, k in reds if not (a < win_end and b > t_inj)]
    rf_keys = [k for _, _, ks in inside for k in ks if k.startswith("RF:") and f":{band}" in k]
    covered = sum(min(b, t_end) - max(a, t_inj) for a, b, _ in inside if min(b, t_end) > max(a, t_inj))
    first = min((a for a, _, _ in inside), default=None)
    det_keys = sorted({d["key"] for d in report["detections"]
                       if d["first_seen"] < win_end and d.get("last_seen", 0) >= t_inj})
    return {
        "detected": bool(inside) and bool(rf_keys),
        "latency_s": None if first is None else round(max(0.0, first - t_inj), 2),
        "coverage": round(covered / (t_end - t_inj), 3),
        "keys": det_keys,
        "false_alarms_outside": len(outside),
    }


def run_one(job: dict[str, Any]) -> dict[str, Any]:
    from iq_to_sweep_mix import DroneSource, mix
    from replay_sweep import replay
    cfg = job["cfg"]
    hold = float(cfg.get("engine", {}).get("rf_hold_s", 8.0))
    if job["drone"] is None:
        rep = replay(job["baseline"], cfg)
        return {"kind": "control", **score(rep, None, None, None, hold)}
    drone = DroneSource(job["drone"], center_mhz=job.get("center_mhz"))
    out = os.path.join(job["work"], f"{drone.name}_snr{job['snr']:g}_t{job['trial']}.csv.gz")
    s = mix(job["baseline"], drone, out, job["snr"], job["start_s"], job["end_s"], job["phase_s"], cfg)
    rep = replay(out, cfg)
    res = score(rep, s["t_inj"], s["t_end"], drone.band, hold)
    if not job.get("keep"):
        for p in (out, out + ".json"):
            if os.path.exists(p):
                os.remove(p)
    return {"kind": "trial", "drone": drone.name, "signal_type": drone.signal_type, "band": drone.band,
            "source": drone.source, "snr": job["snr"], "trial": job["trial"], **res,
            "visibility": s["visibility"]}


def failure_modes(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    notes = []
    vtx_duty = float((cfg["rf"].get("vtx") or {}).get("duty_cycle", 0.7))
    top = max(rows, key=lambda r: r["snr"])
    v = top["visibility"]
    if v.get("fhss_runs_wider_than_4_bins_frac") and v["fhss_runs_wider_than_4_bins_frac"] > 0.3:
        notes.append(f"{v['fhss_runs_wider_than_4_bins_frac']:.0%} of hot runs are >4 bins wide "
                     "(treated as Wi-Fi by the FHSS detector)")
    if top["signal_type"] in ("VTX", "DJI") and v["vtx_block_frac"] < vtx_duty:
        notes.append(f"wide block present in only {v['vtx_block_frac']:.0%} of sweeps at {top['snr']:g} dB "
                     f"(VTX needs > {vtx_duty:.0%} duty)")
    if v["fhss_visible_frac"] < 0.1 and top["signal_type"] == "FHSS":
        notes.append(f"hops above the 12 dB FHSS threshold in only {v['fhss_visible_frac']:.0%} of sweeps")
    misses = [r for r in rows if not r["detected"]]
    if misses and not notes:
        notes.append(f"missed at {sorted({r['snr'] for r in misses})} dB")
    return notes


def summarise(results: list[dict[str, Any]], cfg: dict[str, Any], max_latency: float,
              min_cov: float) -> tuple[str, list[dict[str, Any]]]:
    control = next(r for r in results if r["kind"] == "control")
    trials = [r for r in results if r["kind"] == "trial"]
    lines = ["| Recording | Band | Type | Control false alarms | Detected (trials) by SNR dB | "
             "Min reliable SNR | Latency @ min SNR | RED coverage @ min SNR | Detector keys | Failure modes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for name in sorted({r["drone"] for r in trials}):
        rows = [r for r in trials if r["drone"] == name]
        snrs = sorted({r["snr"] for r in rows})
        by = {s: [r for r in rows if r["snr"] == s] for s in snrs}
        det = {s: sum(r["detected"] for r in by[s]) for s in snrs}
        reliable = [s for s in snrs if all(r["detected"] and r["latency_s"] is not None
                                           and r["latency_s"] <= max_latency and r["coverage"] >= min_cov
                                           for r in by[s])]
        # "reliable" must also hold at every higher SNR
        min_rel = next((s for s in reliable if all(t in reliable for t in snrs if t >= s)), None)
        at = by[min_rel] if min_rel is not None else []
        lat = max((r["latency_s"] for r in at), default=None)
        cov = min((r["coverage"] for r in at), default=None)
        keys = sorted({k.split(":")[1] for r in rows for k in r["keys"]})
        fm = failure_modes(rows, cfg)
        fa = sum(r["false_alarms_outside"] for r in rows)
        r0 = rows[0]
        detstr = " ".join(f"{s:g}:{det[s]}/{len(by[s])}" for s in snrs)
        lines.append(f"| {name} | {r0['band']} | {r0['signal_type']} | {control['false_alarms']} "
                     f"(+{fa} outside window in mixed runs) | {detstr} | "
                     f"{'-' if min_rel is None else f'{min_rel:g} dB'} | {'-' if lat is None else f'{lat:.2f} s'} | "
                     f"{'-' if cov is None else f'{cov:.0%}'} | {', '.join(keys) or '-'} | {'; '.join(fm) or '-'} |")
        table.append({"drone": name, "band": r0["band"], "type": r0["signal_type"], "source": r0["source"],
                      "detected_by_snr": det, "trials_per_snr": len(by[snrs[0]]), "min_reliable_snr_db": min_rel,
                      "latency_s": lat, "coverage": cov, "keys": keys, "failure_modes": fm,
                      "control_false_alarms": control["false_alarms"], "false_alarms_outside_window": fa,
                      "visibility_by_snr": {s: by[s][0]["visibility"] for s in snrs}})
    return "\n".join(lines), table


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--drones", nargs="*", help="npz files (default: datasets_cache/spectra/*.npz)")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("--snr", type=float, nargs="*", default=DEFAULT_SNRS)
    ap.add_argument("--trials", type=int, default=3, help="different offsets into each recording")
    ap.add_argument("--start-s", type=float, default=20.0)
    ap.add_argument("--end-s", type=float, default=50.0)
    ap.add_argument("--max-latency-s", type=float, default=5.0)
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--work", default=os.path.join(ROOT, "datasets_cache", "mixed"))
    ap.add_argument("--keep", action="store_true", help="keep the mixed CSVs")
    ap.add_argument("--out", help="write <out>.md and <out>.json")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config, args.overlay)
    drones = args.drones or sorted(glob.glob(os.path.join(ROOT, "datasets_cache", "spectra", "*.npz")))
    if not drones:
        print("no drone spectra - run scripts/fetch_sample_datasets.py first", file=sys.stderr)
        return 1
    os.makedirs(args.work, exist_ok=True)
    jobs = [{"cfg": cfg, "baseline": args.baseline, "drone": None}]
    for d in drones:
        for snr in args.snr:
            for t in range(args.trials):
                jobs.append({"cfg": cfg, "baseline": args.baseline, "drone": d, "snr": snr, "trial": t,
                             "phase_s": 0.137 * t, "start_s": args.start_s, "end_s": args.end_s,
                             "work": args.work, "keep": args.keep})
    print(f"{len(jobs)} runs ({len(drones)} recordings x {len(args.snr)} SNRs x {args.trials} trials + control), "
          f"{args.jobs} parallel", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(run_one, jobs))
    md, table = summarise(results, cfg, args.max_latency_s, args.min_coverage)
    header = (f"Baseline: `{os.path.basename(args.baseline)}` · overlays: {', '.join(args.overlay) or 'none'} · "
              f"injection {args.start_s:g}-{args.end_s:g} s · reliable = all {args.trials} trials RED within "
              f"{args.max_latency_s:g} s and RED >= {args.min_coverage:.0%} of the window\n\n")
    print(header + md)
    if args.out:
        with open(args.out + ".md", "w") as fh:
            fh.write(header + md + "\n")
        with open(args.out + ".json", "w") as fh:
            json.dump({"settings": {k: v for k, v in vars(args).items()}, "summary": table, "runs": results},
                      fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
