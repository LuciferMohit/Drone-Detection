"""Score annotated test windows within one uninterrupted sweep recording."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import deep_merge, load_config
from scripts.replay_sweep import replay


def score(report, labels):
    """Times are seconds from the recording start. Only new banner onsets count."""
    origin = report["start_epoch"]
    if origin is None or report["truncated"] or report["bad_lines"]:
        raise ValueError("Use a complete capture with valid sweep lines")
    covered = [(a-origin, b-origin) for a, b in report["covered_intervals"]]
    starts = {level: [t["t"]-origin for t in report["transitions"] if t["to"] == level]
              for level in ("RED", "AMBER")}
    flights = defaultdict(list)
    seconds = 0
    false_red = 0
    previous_end = 0
    sessions = []
    for row in sorted(labels, key=lambda r: float(r["start_s"])):
        a, b = float(row["start_s"]), float(row["end_s"])
        if not previous_end <= a < b <= report["duration_s"]:
            raise ValueError("Overlapping or out-of-range annotation")
        previous_end = b
        if row["kind"] not in ("flight", "background"):
            raise ValueError("kind must be flight or background")
        valid = any(lo <= a and b <= hi for lo, hi in covered)
        latencies = {level: next((round(t-a, 3) for t in times if a <= t < b), None)
                     for level, times in starts.items()}
        sessions.append({**row, "fully_monitored": valid, "new_onset_s": latencies})
        if row["kind"] == "background":
            # Count only overlaps with calibrated, fresh data, even in a partial run.
            seconds += sum(max(0, min(b, hi)-max(a, lo)) for lo, hi in covered)
            false_red += sum(a <= t < b and any(lo <= t <= hi for lo, hi in covered)
                             for t in starts["RED"])
        else:
            flights[(row["drone"], row["distance_m"])].append((valid, latencies))
    groups = []
    for (drone, distance), observations in flights.items():
        groups.append(dict(drone=drone, distance_m=distance, attempted=len(observations),
                           fully_monitored=sum(v for v, _ in observations),
                           red_within_5s=sum(v and d["RED"] is not None and d["RED"] <= 5
                                             for v, d in observations)))
    return dict(flight_groups=groups, monitored_background_s=round(seconds, 2),
                red_onsets_in_background=false_red,
                observed_red_per_24h=round(false_red*86400/seconds, 3) if seconds else None,
                windows=sessions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture")
    p.add_argument("annotations", type=Path)
    p.add_argument("--overlay", action="append", default=[])
    args = p.parse_args()
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "config/settings.yaml"))
    for overlay in args.overlay:
        cfg = deep_merge(cfg, load_config(overlay))
    with args.annotations.open(newline="") as fh:
        print(json.dumps(score(replay(args.capture, cfg), csv.DictReader(fh)), indent=2))
