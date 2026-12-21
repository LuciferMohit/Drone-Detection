#!/usr/bin/env python3
"""Replay a recorded ``hackrf_sweep`` capture through the real detection pipeline.

    .venv/bin/python scripts/replay_sweep.py recordings/raw_sweep_20261204_101500.csv.gz
    .venv/bin/python scripts/replay_sweep.py CAPTURE --overlay config/site_test.yaml
    .venv/bin/python scripts/replay_sweep.py CAPTURE --rate 20 --json

Lines go through exactly the code the live detector uses:
``sources/hackrf_csv.py`` (SweepParser) -> ``core/rf_classifier.py`` ->
``core/detector_engine.py``, at full speed.  Time comes from the timestamps in the
file, or with ``--rate HZ`` from a synthetic clock (one sweep every 1/HZ s).

Prints: calibration stats per band, every banner transition (CLEAR / AMBER /
RED), and per detection its type, frequency span, peak level and hit count.
Use it to tune thresholds in settings.yaml against real recordings.
Accepts plain ``.csv`` and ``.csv.gz`` (also a gzip cut short by a power loss).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import zlib
from datetime import datetime
from typing import Any, Iterator, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from core.detector_engine import STATE_ALERT, STATE_CALIBRATING, STATE_CLEAR, STATE_POSSIBLE  # noqa: E402
from core.models import BandConfig, SweepFrame  # noqa: E402
from main import build_bands, build_engine, deep_merge, load_config, receiver_mismatch  # noqa: E402
from sources.hackrf_csv import SweepParser  # noqa: E402

LEVEL = {STATE_ALERT: "RED", STATE_POSSIBLE: "AMBER", STATE_CLEAR: "CLEAR", STATE_CALIBRATING: "CALIBRATING"}
TUNE_STEP_MHZ = 20.0


def read_lines(path: str, info: dict[str, Any]) -> Iterator[str]:
    """Yield text lines; a truncated gzip (power cut mid-recording) ends quietly."""
    opener = gzip.open if path.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                yield line
    except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
        info["truncated"] = f"{type(exc).__name__}: {exc}"


def band_for(bands: list[BandConfig], hz_low: float) -> Optional[BandConfig]:
    mhz = hz_low / 1e6
    for b in bands:
        # hackrf_sweep rounds the top edge up to a whole 20 MHz tuning step.
        top = b.start_mhz + math.ceil((b.stop_mhz - b.start_mhz) / TUNE_STEP_MHZ) * TUNE_STEP_MHZ
        if math.floor(b.start_mhz) <= mhz < top:
            return b
    return None


def frames_from_lines(lines: Iterator[str], bands: list[BandConfig], stats: dict[str, Any]) -> Iterator[SweepFrame]:
    """Route lines to per-band parsers; a band change ends that band's burst (flush),
    the same as the live source does when it switches ``hackrf_sweep`` bands."""
    parsers = {b.name: SweepParser(b) for b in bands}
    current: Optional[str] = None
    for line in lines:
        parts = line.split(",", 3)
        if len(parts) < 4:
            if line.strip():
                stats["bad_lines"] += 1
            continue
        try:
            hz_low = float(parts[2])
        except ValueError:
            stats["bad_lines"] += 1
            continue
        stats["lines"] += 1
        band = band_for(bands, hz_low)
        if band is None:
            stats["out_of_band_lines"] += 1
            continue
        if current is not None and band.name != current:
            f = parsers[current].flush()
            if f is not None:
                yield f
        current = band.name
        f = parsers[band.name].feed(line)
        if f is not None:
            yield f
    if current is not None:
        f = parsers[current].flush()
        if f is not None:
            yield f
    stats["bad_lines"] += sum(p.bad_lines for p in parsers.values())


def _ts(t: Optional[float]) -> Optional[str]:
    return None if t is None else datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def replay(path: str, cfg: dict[str, Any], rate: Optional[float] = None) -> dict[str, Any]:
    bands = build_bands(cfg)
    cfg = deep_merge(cfg, {"wifi": {"enabled": False}})
    engine = build_engine(cfg, bands)
    engine.start()

    info: dict[str, Any] = {"lines": 0, "bad_lines": 0, "out_of_band_lines": 0, "truncated": None}
    events: list[dict[str, Any]] = []
    hits: dict[str, int] = {}

    def on_event(kind: str, ev) -> None:
        events.append({"t": ev.first_seen if kind == "detected" else ev.last_seen,
                       "event": kind.upper(), "key": ev.key})
        if kind == "lost":
            hits[ev.key] = hits.get(ev.key, 0) + int(ev.count)

    engine.listeners.append(on_event)

    frames_per_band = {b.name: 0 for b in bands}
    first_ts: dict[str, float] = {}
    calibrated_after: dict[str, Optional[float]] = {b.name: None for b in bands}
    detections: dict[str, dict[str, Any]] = {}
    transitions: list[dict[str, Any]] = []
    state = engine.state
    t0 = t_last = None
    n = 0
    coverage = []
    last_by_band = {}
    stale_after = float(cfg.get("health", {}).get("rf_stale_after_s", 10.0))

    def note_state(t: float) -> None:
        nonlocal state
        s = engine.state
        if s != state:
            transitions.append({"t": t, "offset_s": round(t - (t0 or t), 2), "from": LEVEL.get(state, state),
                                "to": LEVEL.get(s, s), "state": s,
                                "active": sorted(engine.active)})
            state = s

    for frame in frames_from_lines(read_lines(path, info), bands, info):
        if rate:
            frame.timestamp = (t0 if t0 is not None else 0.0) + n / rate
        n += 1
        t0 = frame.timestamp if t0 is None else t0
        t_last = frame.timestamp
        name = frame.band.name
        frames_per_band[name] += 1
        first_ts.setdefault(name, frame.timestamp)
        engine.process_sweep(frame)
        previous_expiry = min(last_by_band.values()) + stale_after if last_by_band else None
        last_by_band[name] = frame.timestamp
        if (engine.rf.calibrated and len(last_by_band) == len(bands)
                and frame.timestamp - min(last_by_band.values()) < stale_after):
            if coverage and previous_expiry is not None and frame.timestamp <= previous_expiry:
                coverage[-1][1] = frame.timestamp
            else:
                coverage.append([frame.timestamp, frame.timestamp])
        bc = engine.rf._per_band[name]
        if calibrated_after[name] is None and bc.baseline.calibrated:
            calibrated_after[name] = frame.timestamp - first_ts[name]
        for key, ev in engine.active.items():
            d = detections.setdefault(key, {"key": key, "source": ev.source, "type": ev.type,
                                            "indicator": ev.details.get("indicator"),
                                            "first_seen": ev.first_seen, "peak_rssi": None,
                                            "span_mhz": None, "freq": ev.freq_label, "hits": 0,
                                            "episodes": 0})
            if ev.rssi_dbm is not None and (d["peak_rssi"] is None or ev.rssi_dbm > d["peak_rssi"]):
                d["peak_rssi"] = round(float(ev.rssi_dbm), 1)
                d["peak_freq"] = ev.freq_label
            span = ev.details.get("span_mhz")
            if span:
                lo, hi = span
                d["span_mhz"] = [lo, hi] if d["span_mhz"] is None else [min(d["span_mhz"][0], lo), max(d["span_mhz"][1], hi)]
            d["last_seen"] = ev.last_seen
        note_state(frame.timestamp)

    # Let everything expire so the final LOST events and transition are reported.
    if t_last is not None:
        t_end = t_last + max(engine.rf_hold_s, engine.wifi_hold_s) + 1.0
        engine.tick(t_end)
        note_state(t_end)

    for e in events:
        d = detections.get(e["key"])
        if d is not None and e["event"] == "DETECTED":
            d["episodes"] += 1
    # Hit counts: summed over every episode of each key (all have ended after the final tick).
    for key, d in detections.items():
        d["hits"] = hits.get(key, d["hits"])

    calibration = {}
    for b in bands:
        bl = engine.rf._per_band[b.name].baseline
        calibration[b.name] = {
            "frames": frames_per_band[b.name],
            "calibrated": bl.calibrated,
            "calibrated_after_s": None if calibrated_after[b.name] is None else round(calibrated_after[b.name], 2),
            "floor_median_db": None if bl.median is None else round(float(np.median(bl.median)), 1),
            "p90_spread_db": None if bl.spread is None else round(float(np.median(bl.spread)), 2),
        }

    return {
        "file": os.path.abspath(path), "start_epoch": t0, "covered_intervals": coverage,
        "lines": info["lines"], "bad_lines": info["bad_lines"], "out_of_band_lines": info["out_of_band_lines"],
        "truncated": info["truncated"],
        "frames": sum(frames_per_band.values()),
        "start": _ts(t0), "end": _ts(t_last),
        "duration_s": None if t0 is None or t_last is None else round(t_last - t0, 2),
        "timing": f"synthetic {rate} sweeps/s" if rate else "file timestamps",
        "weak_key_prefixes": list(engine.weak_key_prefixes),
        "calibration": calibration,
        "transitions": transitions,
        "events": events,
        "detections": sorted(detections.values(), key=lambda d: d["first_seen"]),
        "final_state": engine.state,
    }


def print_report(r: dict[str, Any]) -> None:
    print(f"Replay of {r['file']}")
    print(f"  {r['lines']} lines, {r['frames']} sweeps, {r['duration_s']} s ({r['timing']})"
          f"  start {r['start']}  end {r['end']}")
    if r["bad_lines"] or r["out_of_band_lines"]:
        print(f"  skipped: {r['bad_lines']} malformed, {r['out_of_band_lines']} outside the configured bands")
    if r["truncated"]:
        print(f"  NOTE: file ends abruptly ({r['truncated']}) - replayed everything before the cut")
    weak = ", ".join(r["weak_key_prefixes"]) or "none (hoppers alone go RED)"
    print(f"  weak (amber-only) detections: {weak}")

    print("\nCalibration")
    for name, c in r["calibration"].items():
        state = f"after {c['calibrated_after_s']} s" if c["calibrated"] else "NOT calibrated (capture too short?)"
        print(f"  {name:>4} GHz: {c['frames']} sweeps, calibrated {state}, "
              f"floor {c['floor_median_db']} dB, p90 spread {c['p90_spread_db']} dB")

    print("\nBanner transitions")
    if not r["transitions"]:
        print("  (none)")
    for t in r["transitions"]:
        act = f"  [{', '.join(t['active'])}]" if t["active"] else ""
        print(f"  {_ts(t['t'])}  +{t['offset_s']:>8.2f}s  {t['from']:>11} -> {t['to']:<11}{act}")

    print("\nDetections")
    if not r["detections"]:
        print("  (none)")
    for d in r["detections"]:
        span = f" span {d['span_mhz'][0]:.1f}-{d['span_mhz'][1]:.1f} MHz" if d["span_mhz"] else ""
        print(f"  {d['key']:<22} {d['type']} ({d['indicator']})")
        print(f"      peak {d['peak_rssi']} dB @ {d.get('peak_freq', d['freq'])}{span}; "
              f"{d['hits']} hits in {d['episodes']} episode(s); "
              f"first {_ts(d['first_seen'])}, last {_ts(d.get('last_seen'))}")
    print(f"\nFinal state: {r['final_state']}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a raw hackrf_sweep recording through the detector.")
    ap.add_argument("capture", help="raw_sweep_*.csv or .csv.gz (or any hackrf_sweep CSV output)")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    ap.add_argument("--overlay", action="append", default=[], metavar="YAML",
                    help="settings merged on top of --config, in order (repeatable)")
    ap.add_argument("--rate", type=float, metavar="HZ",
                    help="ignore file timestamps; synthetic clock with HZ sweeps per second")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.capture):
        print(f"no such file: {args.capture}", file=sys.stderr)
        return 2
    if args.rate is not None and args.rate <= 0:
        print("--rate must be > 0", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    for path in args.overlay:
        cfg = deep_merge(cfg, load_config(path))
    cfg.pop("mode", None)

    # Column 6 of a line is the FFT size: 20-44 for a normal recording, thousands for
    # one made in integrate mode (sources/hackrf_bin.py writes the folded sweeps).
    for line in read_lines(args.capture, {}):
        parts = line.split(",", 6)
        if len(parts) >= 7:
            try:
                mismatch = receiver_mismatch(cfg, integrated=float(parts[5]) >= 200)
            except ValueError:
                continue
            if mismatch:
                print(f"[warning] {mismatch}", file=sys.stderr)
            break

    report = replay(args.capture, cfg, rate=args.rate)
    if args.json:
        print(json.dumps(report, indent=1, default=str))
    else:
        print_report(report)
    return 0 if report["frames"] else 1


if __name__ == "__main__":
    sys.exit(main())
