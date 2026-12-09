"""Fit the deployed carrier decision stump on a labelled mixed sweep capture."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.carrier import CarrierFeatures
from core.rf_classifier import Baseline, BaselineParams
from main import build_bands, load_config
from replay_sweep import frames_from_lines, read_lines


def fit(mixed, center, config):
    label = json.loads(Path(str(mixed) + ".json").read_text())
    if label["signal_type"] != "VTX" or label["band"] != "5.8":
        raise ValueError("Expected a labelled 5.8 GHz analog VTX mixture")
    bands = build_bands(config)
    band = next(b for b in bands if b.name == "5.8")
    baseline = Baseline(band, BaselineParams(**config["rf"]["baseline"]))
    stats = dict(lines=0, bad_lines=0, out_of_band_lines=0)
    windows = [8, 16, 24, 32]
    trackers = {w: CarrierFeatures(w) for w in windows}
    positive = {w: [] for w in windows}
    negative = {w: [] for w in windows}
    channel = np.abs(band.bin_centers_mhz() - center) <= 4
    if not np.any(channel):
        raise ValueError("Carrier annotation is outside the configured band")
    for frame in frames_from_lines(read_lines(str(mixed), stats), bands, stats):
        if frame.band.name != band.name:
            continue
        if not baseline.calibrated:
            baseline.feed_calibration(frame)
            continue
        for w, tracker in trackers.items():
            scores = tracker.update(frame.powers_dbm - baseline.p90, frame.timestamp)
            if scores is None:
                continue
            if label["t_inj"] + 2 <= frame.timestamp < label["t_end"]:
                positive[w].append(scores[channel].max())
            elif frame.timestamp < label["t_inj"] or frame.timestamp >= label["t_end"] + 2:
                negative[w].append(scores.max())
    if stats["bad_lines"] or stats.get("truncated"):
        raise ValueError("Training input is truncated or malformed")
    # Fit a one-split classifier. Reserve 1 dB above the largest observed
    # negative. Select on labelled positive-window recall, then latency.
    results = []
    for w in windows:
        if not positive[w] or not negative[w]:
            raise ValueError("Both labelled signal and background windows are required")
        cut = float(np.ceil((max(negative[w]) + 1) * 4) / 4)
        recall = float(np.mean(np.asarray(positive[w]) >= cut))
        results.append(dict(window_sweeps=w, threshold_db=cut, recall=recall,
                            n_positive=len(positive[w]), n_negative=len(negative[w])))
    best = max(results, key=lambda r: (r["recall"], -r["window_sweeps"]))
    if not best["recall"]:
        raise ValueError("No candidate separated the training signal from background")
    return {k: best[k] for k in ("window_sweeps", "threshold_db")}, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--center-mhz", type=float, default=5840)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config/settings.yaml"))
    parser.add_argument("--out", required=True, type=Path, help="YAML model overlay")
    args = parser.parse_args()
    model, trials = fit(args.mixed, args.center_mhz, load_config(args.config))
    args.out.write_text(yaml.safe_dump({"rf": {"carrier": model}}, sort_keys=False))
    print(json.dumps(trials, indent=2))
