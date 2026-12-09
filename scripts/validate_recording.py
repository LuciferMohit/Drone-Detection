"""Replay a public signal mixed into a measured background and score a named RF indication."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iq_to_sweep_mix import DroneSource, mix
from main import deep_merge, load_config
from replay_sweep import replay


def evaluate(baseline, spectrum, snr, phase, config):
    drone = DroneSource(str(spectrum))
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "mixed.csv.gz")
        truth = mix(str(baseline), drone, path, snr, 20, 50, phase, config)
        report = replay(path, config)
    start, end = truth["t_inj"], truth["t_end"]
    # The video transmitter in both Zenodo recordings is annotated at 5840 MHz.
    # A hop in either RFUAV band is a nonspecific indication only.
    target = "RF:CARRIER:5.8:5840" if drone.signal_type == "VTX" else f"RF:FHSS:{drone.band}"
    hits = [e["t"] for e in report["events"]
            if e["event"] == "DETECTED" and e["key"] == target and start <= e["t"] < end]
    background = [e["t"] for e in report["events"]
                  if e["event"] == "DETECTED" and e["key"] == target and e["t"] < start]
    held = 0.0
    observed = None
    hold_s = float(config["engine"]["rf_hold_s"])
    for e in report["events"]:
        if e["key"] != target:
            continue
        if e["event"] == "DETECTED":
            observed = e["t"]
        elif e["event"] == "LOST" and observed is not None:
            if start <= observed < end:
                held += max(0, min(e["t"] + hold_s, end) - observed)
            observed = None
    reds = [t for t in report["transitions"] if t["to"] == "RED" and start <= t["t"] < end]
    return dict(recording=drone.source, spectrum=spectrum.name, baseline=baseline.name,
                snr_db=snr, phase_s=phase, target=target, before_injection=len(background),
                first_new_indication_s=round(min(hits)-start, 3) if hits else None,
                red_starts=len(reds), held_fraction=round(min(1, held / (end - start)), 3),
                timed_window_s=30, calibrated=all(
                    c["calibrated"] for c in report["calibration"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("spectrum", type=Path)
    p.add_argument("--snr", type=float, required=True)
    p.add_argument("--phase", type=float, default=0)
    p.add_argument("--overlay", action="append", default=[])
    args = p.parse_args()
    config = load_config(str(Path(__file__).resolve().parents[1] / "config/settings.yaml"))
    for overlay in args.overlay:
        config = deep_merge(config, load_config(overlay))
    print(json.dumps(evaluate(args.baseline, args.spectrum, args.snr, args.phase, config), indent=2))
