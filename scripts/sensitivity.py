#!/usr/bin/env python3
"""How weak a drone signal can the detector still alarm on?  (simulation)

Simulated radio signals go through a sample-level model of ``hackrf_sweep``
(tests/simulators/sweep_physics.py) and then through exactly the code the live
detector uses (parser / folder -> core/rf_classifier.py -> core/detector_engine.py).
Three set-ups are compared on the same signals:

    before     hackrf_sweep -w 500000 (44-point FFT, 2.2 us per look), detectors as of 20 Dec 2026
    snapshot   the same receiver + the link and sparse detectors (rf.link, rf.sparse)
    integrate  hackrf_sweep -w 2470 -B (8100-point FFT, 405 us per look) + config/integrate.yaml

    .venv/bin/python scripts/sensitivity.py                 # full table (a few minutes, all CPU cores)
    .venv/bin/python scripts/sensitivity.py --scenario dji58 --levels 0 6 12 --mode integrate
    .venv/bin/python scripts/sensitivity.py --false-alarms 300   # no-drone runs only

Signal models (levels are in-band SNR while the transmitter is on, dB):
    elrs24    ExpressLRS 2.4 GHz, 250 Hz LoRa: 0.8 MHz bursts 3.3 ms of every 4 ms, new channel
              every 4 packets, 80 channels on 2400.4 + k MHz (ExpressLRS FHSS.cpp)
    flysky24  FlySky AFHDS 2A: 0.5 MHz bursts 1.4 ms every 3.85 ms, 16 channels (RFUAV capture)
    dji24     DJI OcuSync-type link on 2.4 GHz: 9 MHz OFDM, 1 ms every 5 ms (RFUAV Mini 3 capture)
    dji58     DJI O4-type link on 5.8 GHz: 9 MHz OFDM, 0.5 ms every 2.4 ms (RFUAV Avata 2 capture)
    ofdm20    20 MHz video downlink on 5.8 GHz: 18 MHz OFDM, 8 ms of every 10 ms (assumed)
    fpv58     analog FPV video: FM carrier, level = carrier power over noise in 500 kHz
    sparse58  two 2.5 MHz channels 26 MHz apart, each sending a 3 ms burst every 75 ms (4 % of
              the time).  Frequencies and the 3-5 % are from the 20 Dec evening recording
              (Sanjay session); the burst length is assumed
No-drone backgrounds:
    noise     receiver noise only
    wifi24    three Wi-Fi networks (channels 1/6/11) + Bluetooth audio + BLE advertising
    btgap24   the same, with Bluetooth squeezed into the gaps between the Wi-Fi channels
    beacon24  a strong hotspot that only sends beacons, an 802.11b device (rounded 13 MHz
              spectrum) at 8 % and at 25 % air time, two overlapping networks (channels 1 + 3)
    wifi58    two 5 GHz Wi-Fi networks (20 and 80 MHz)

This is a model, not a field test: it has ideal noise and no multipath, spurs or
receiver overload.  It shows how the two receivers compare, not absolute range.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from core.detector_engine import STATE_ALERT, STATE_POSSIBLE  # noqa: E402
from main import build_bands, build_engine, deep_merge, load_config  # noqa: E402
from sources.hackrf_bin import BandFolder  # noqa: E402
from sources.hackrf_csv import SweepParser  # noqa: E402
from tests.simulators import sweep_physics as sp  # noqa: E402

T_ON = 14.0                      # the drone switches on here (calibration takes the first 8 s)
PROFILES = {
    "before": ["config/site.yaml", "config/combined.yaml"],       # snapshot receiver, LINK detector off
    "snapshot": ["config/site.yaml", "config/combined.yaml"],     # snapshot receiver + LINK detector
    "integrate": ["config/site.yaml", "config/integrate.yaml"],   # long-FFT receiver + LINK detector
}
DRONES = {"elrs24": "2.4", "flysky24": "2.4", "dji24": "2.4", "video24": "2.4", "hop24": "2.4", "dji58": "5.8", "ofdm20": "5.8", "fpv58": "5.8",
          "sparse58": "5.8"}
BACKGROUNDS = {"noise24": "2.4", "noise58": "5.8", "wifi24": "2.4", "btgap24": "2.4", "beacon24": "2.4",
               "wifi58": "5.8"}


def config_for(mode: str, extra: Optional[list[str]] = None) -> dict[str, Any]:
    cfg = load_config(os.path.join(ROOT, "config/settings.yaml"))
    for ov in PROFILES[mode] + list(extra or []):
        cfg = deep_merge(cfg, load_config(os.path.join(ROOT, ov)))
    if mode == "before":
        for b in cfg["rf"]["bands"]:
            b["link"] = b["sparse"] = False
    return deep_merge(cfg, {"wifi": {"enabled": False}})


def wifi24(rng: np.random.Generator, horizon: float) -> list[sp.Emitter]:
    out = []
    for ch_mhz, duty, lvl in ((2412.0, 0.10, 22.0), (2437.0, 0.30, 28.0), (2462.0, 0.06, 15.0)):
        out.append(sp.Emitter(sp.random_bursts(ch_mhz, duty, 0.6e-3, horizon, rng), 16.6, lvl,
                              span_mhz=(ch_mhz - 9, ch_mhz + 9)))
    return out


def bluetooth(rng: np.random.Generator, channels: np.ndarray, lvl: float = 20.0) -> list[sp.Emitter]:
    # Audio stream: a packet in most 3.75 ms (6-slot) frames, ~2.9 ms long; plus BLE advertising.
    em = [sp.Emitter(sp.hopper(channels, 3.75e-3, 2.9e-3, rng), 1.0, lvl, span_mhz=(2401, 2481))]
    for adv in (2402.0, 2426.0, 2480.0):
        em.append(sp.Emitter(sp.periodic(adv, 0.1, 0.004, phase_s=float(rng.random() * 0.1)), 1.0, lvl,
                             span_mhz=(adv - 2, adv + 2)))
    return em


def emitters(scenario: str, level: float, rng: np.random.Generator, horizon: float,
             background: Optional[str] = None) -> list[sp.Emitter]:
    em: list[sp.Emitter] = []
    for bg in filter(None, (background, scenario if scenario in BACKGROUNDS else None)):
        if bg == "wifi24":
            em += wifi24(rng, horizon) + bluetooth(rng, 2402.0 + np.arange(79))
        elif bg == "btgap24":
            gaps = np.array([f for f in 2402.0 + np.arange(79) if 2421 <= f <= 2428 or 2446 <= f <= 2453 or f >= 2471])
            em += wifi24(rng, horizon) + bluetooth(rng, gaps, 24.0)
        elif bg == "beacon24":
            em.append(sp.Emitter(sp.periodic(2462.0, 0.1024, 0.02), 22.0, 35.0, kind="dsss", span_mhz=(2450, 2474)))
            em.append(sp.Emitter(sp.random_bursts(2437.0, 0.08, 1.5e-3, horizon, rng), 22.0, 14.0, kind="dsss",
                                 span_mhz=(2425, 2449)))
            em.append(sp.Emitter(sp.random_bursts(2437.0, 0.25, 1.5e-3, horizon, rng), 22.0, 7.0, kind="dsss",
                                 span_mhz=(2425, 2449)))
            em.append(sp.Emitter(sp.random_bursts(2412.0, 0.12, 0.6e-3, horizon, rng), 16.6, 20.0, span_mhz=(2403, 2421)))
            em.append(sp.Emitter(sp.random_bursts(2422.0, 0.12, 0.6e-3, horizon, rng), 16.6, 17.0, span_mhz=(2413, 2431)))
        elif bg == "wifi58":
            em.append(sp.Emitter(sp.random_bursts(5745.0, 0.25, 0.8e-3, horizon, rng), 17.8, 18.0, span_mhz=(5735, 5755)))
            em.append(sp.Emitter(sp.random_bursts(5775.0, 0.10, 0.5e-3, horizon, rng), 76.0, 12.0, span_mhz=(5735, 5815)))
    if scenario == "elrs24":
        em.append(sp.Emitter(sp.hopper(2400.4 + np.arange(80), 16e-3, 3.3e-3, rng, start_s=T_ON, packet_s=4e-3),
                             0.8125, level, span_mhz=(2399, 2481)))
    elif scenario == "flysky24":
        ch = np.sort(rng.choice(2408.0 + 0.5 * np.arange(135), 16, replace=False))
        em.append(sp.Emitter(sp.hopper(ch, 3.85e-3, 1.4e-3, rng, start_s=T_ON), 0.5, level, span_mhz=(2407, 2476)))
    elif scenario == "dji24":
        em.append(sp.Emitter(sp.periodic(2449.5, 5e-3, 0.2, start_s=T_ON), 9.0, level, span_mhz=(2444, 2455)))
    elif scenario == "video24":
        # Wi-Fi-type video link (hunt 22 Dec 2026: 2445-2476 MHz, busy); burst timing assumed.
        em.append(sp.Emitter(sp.periodic(2461.0, 4e-3, 0.35, start_s=T_ON), 18.0, level, span_mhz=(2450, 2472)))
    elif scenario == "hop24":
        # 20 MHz link that keeps changing channel and so fills the band (field test 22 Dec 2026).
        em.append(sp.Emitter(sp.hopper(np.array([2412.0, 2432.0, 2452.0, 2472.0]), 4e-3, 3e-3, rng, start_s=T_ON),
                             18.0, level, span_mhz=(2401, 2483)))
    elif scenario == "dji58":
        em.append(sp.Emitter(sp.periodic(5760.5, 2.4e-3, 0.5 / 2.4, start_s=T_ON), 9.0, level, span_mhz=(5755, 5766)))
    elif scenario == "ofdm20":
        em.append(sp.Emitter(sp.periodic(5800.0, 10e-3, 0.8, start_s=T_ON), 18.0, level, span_mhz=(5790, 5810)))
    elif scenario == "sparse58":
        for f, ph in ((5938.5, 0.0), (5912.5, 0.03)):
            em.append(sp.Emitter(sp.periodic(f, 75e-3, 0.04, phase_s=ph, start_s=T_ON), 2.5, level,
                                 span_mhz=(f - 3, f + 3)))
    elif scenario == "fpv58":
        em.append(sp.Emitter(sp.periodic(5806.0, 1.0, 1.0, start_s=T_ON), 0.0, level, kind="fmvideo",
                             span_mhz=(5796, 5816)))
    return em


def run(mode: str, scenario: str, level: float = 0.0, seconds: float = 44.0, seed: int = 1,
        background: Optional[str] = None, overlays: Optional[list[str]] = None) -> dict[str, Any]:
    """One simulated run.  Returns when (after the drone switched on) the banner first
    went RED / AMBER, the share of the later time spent RED, and what was reported."""
    cfg = config_for(mode, overlays)
    bands = build_bands(cfg)
    name = DRONES.get(scenario) or BACKGROUNDS[scenario]
    band = next(b for b in bands if b.name == name)
    engine = build_engine(cfg, [band])
    engine.start()
    rng = np.random.default_rng(seed)
    steps = lambda b: max(1, -(-int(b.stop_mhz - b.start_mhz) // 20))  # noqa: E731
    idle = sum(2 * steps(b) for b in bands if b.name != name)
    integrate = bool(cfg["rf"]["hackrf"].get("fft_bin_hz"))
    sim = sp.SweepSim([(int(band.start_mhz), int(np.ceil(band.stop_mhz)))],
                      float(cfg["rf"]["hackrf"].get("fft_bin_hz") or cfg["rf"]["hackrf"]["bin_width_hz"]),
                      emitters(scenario, level, rng, seconds, background), seed=seed, idle_tunings=idle)
    feeder = BandFolder(band) if integrate else SweepParser(band)

    first: dict[str, Optional[float]] = {"RED": None, "AMBER": None}
    red_s = amber_s = 0.0
    keys: dict[str, int] = {}
    last_t = None
    for rec in sim.records(seconds):
        if integrate:
            frame = feeder.feed(rec.hz_low, rec.hz_low + 5_000_000, rec.db.astype("<f4"), rec.t)
        else:
            frame = feeder.feed(rec.csv())
        if frame is None:
            continue
        engine.process_sweep(frame)
        t = frame.timestamp - sim.t0
        state = engine.state
        dt = 0.0 if last_t is None else t - last_t
        last_t = t
        if state == STATE_ALERT:
            red_s += dt if t > T_ON else 0.0
            if first["RED"] is None:
                first["RED"] = round(t - T_ON, 1)
        elif state == STATE_POSSIBLE:
            amber_s += dt if t > T_ON else 0.0
        if state in (STATE_ALERT, STATE_POSSIBLE) and first["AMBER"] is None:
            first["AMBER"] = round(t - T_ON, 1)
        for k in engine.active:
            kk = ":".join(k.split(":")[:3])
            keys[kk] = keys.get(kk, 0) + 1
    span = max(1e-9, seconds - T_ON)
    return {"mode": mode, "scenario": scenario, "background": background, "level_db": level, "seed": seed,
            "first_red_s": first["RED"], "first_alarm_s": first["AMBER"], "red_share": round(red_s / span, 2),
            "amber_share": round(amber_s / span, 2), "keys": sorted(keys), "sweep_ms": round(sim.sweep_s * 1e3, 1)}


def _job(args: tuple) -> dict[str, Any]:
    return run(*args)


def table(rows: list[dict[str, Any]], levels: list[float]) -> str:
    out = []
    scen = sorted({(r["scenario"], r["background"]) for r in rows}, key=str)
    for mode in PROFILES:
        if not any(r["mode"] == mode for r in rows):
            continue
        out.append(f"\n{mode}: seconds until the RED alarm ('a' = amber only, '-' = nothing)")
        out.append("  scenario           " + "".join(f"{lv:>7.0f}" for lv in levels) + "   dB")
        for s, bg in scen:
            cells = []
            for lv in levels:
                rs = [r for r in rows if r["mode"] == mode and r["scenario"] == s and r["background"] == bg and r["level_db"] == lv]
                if not rs:
                    cells.append(f"{'':>7}")
                    continue
                reds = [r["first_red_s"] for r in rs if r["first_red_s"] is not None and r["first_red_s"] >= 0]
                if len(reds) == len(rs):
                    cells.append(f"{np.median(reds):>7.1f}")
                elif reds:
                    cells.append(f"{len(reds)}/{len(rs)}".rjust(7))
                else:
                    cells.append(f"{'a' if any(r['first_alarm_s'] is not None for r in rs) else '-':>7}")
            out.append(f"  {(s + ('+' + bg if bg else '')):<19}" + "".join(cells))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", nargs="*", default=list(DRONES))
    ap.add_argument("--mode", nargs="*", default=list(PROFILES))
    ap.add_argument("--levels", nargs="*", type=float, default=[-6, -3, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=44.0)
    ap.add_argument("--background", default=None, help="add a no-drone background (wifi24, btgap24, wifi58) under the drone")
    ap.add_argument("--false-alarms", type=float, default=0.0, metavar="SECONDS",
                    help="run only the no-drone backgrounds for this long")
    ap.add_argument("--overlay", action="append", default=[], help="extra config overlay(s) on top of the mode's profile")
    ap.add_argument("--json", help="write every run to this file")
    a = ap.parse_args()

    t0 = time.time()
    if a.false_alarms:
        jobs = [(m, s, 0.0, a.false_alarms, seed, None, a.overlay) for m in a.mode for s in BACKGROUNDS
                for seed in range(1, a.seeds + 1)]
    else:
        jobs = [(m, s, lv, a.seconds, seed, a.background, a.overlay) for m in a.mode for s in a.scenario
                for lv in a.levels for seed in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        rows = list(ex.map(_job, jobs))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    if a.false_alarms:
        print(f"no-drone runs of {a.false_alarms:.0f} s (RED must stay 0):")
        for r in rows:
            print(f"  {r['mode']:<10} {r['scenario']:<8} seed {r['seed']}: RED {r['red_share']:.0%}  AMBER {r['amber_share']:.0%}"
                  f"  first RED {r['first_red_s']}  {r['keys']}")
    else:
        print(table(rows, a.levels))
    print(f"\n{len(jobs)} runs in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
