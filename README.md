# Dual-Sensor Drone Detector — Phase 1 (Vicinity Detection)

Detects consumer, hobbyist and FPV drones entering the vicinity using two sensors:

| Sensor | Hardware | Detects |
|---|---|---|
| **RF spectrum** | HackRF One running `hackrf_sweep` | FHSS control links (ExpressLRS 2.4, DJI control), 5.8 GHz analog/digital video (VTX) |
| **Wi-Fi** | Laptop Intel `iwlwifi` card in monitor mode | Wi-Fi drones by OUI, SSID (Tello, DJI, Parrot…), ASTM F3411 Remote ID |

Alerts: big banner on a local web dashboard (`http://localhost:8080`), terminal messages, a two-tone laptop buzzer, and a daily CSV log in `logs/`.

## Setup (CachyOS / Arch)

```bash
sudo pacman -S hackrf iw python          # hackrf provides hackrf_sweep + hackrf_info
cd /home/aswath/Desktop/Drone_RF/drone_detector
python -m venv .venv
.venv/bin/pip install -r requirements.txt
hackrf_info                               # with the HackRF plugged in: "Found HackRF"
```

## Running — three modes

### 1. `sim` — everything simulated (no hardware, no root)
```bash
.venv/bin/python main.py
```
Open http://localhost:8080. After 8 s of calibration, use the red **Inject** buttons
(FHSS drone, 5.8 GHz VTX, Tello Wi-Fi, Remote ID) or **Wi-Fi noise** (must *not* alarm).

Scripted injections: `.venv/bin/python main.py --inject fhss@12 --inject tello@20`

### 2. `hybrid` — real HackRF noise floor + simulated drones (no root)
```bash
.venv/bin/python main.py --mode hybrid
```
Your real antenna, real local Wi-Fi/Bluetooth and real noise go through the detector;
injected drones are added on top, scaled to your measured floor. **Leave it running a few
minutes with nothing injected — it should stay CLEAR.** That is the false-alarm test for your site.

Want the live Wi-Fi sniffer too (needs root): `sudo .venv/bin/python main.py --mode hybrid --hybrid-wifi live`

No HackRF yet? `--hackrf-binary tests/fake_hackrf_sweep.py` runs a stand-in that speaks the same CLI and CSV.

### 3. `live` — real HackRF + real Wi-Fi sniffing (root)
```bash
sudo .venv/bin/python main.py --mode live
```
* **Your normal Wi-Fi disconnects while this runs.** `wlan0` is switched to monitor mode
  (NetworkManager is told to release it) and restored automatically on exit — Ctrl+C,
  the dashboard STOP button, or closing the terminal. Internet resumes by itself.
* The buzzer still plays through your desktop audio (it runs the player as your user).
* RF only (keeps your normal Wi-Fi; usually no root needed, since the `hackrf` package's udev rules
  give your desktop user access): `.venv/bin/python main.py --mode live --no-wifi`
* Wi-Fi only: `sudo .venv/bin/python main.py --mode live --no-rf`

If restore ever fails (e.g. power cut mid-run):
```bash
sudo ip link set wlan0 down && sudo iw dev wlan0 set type managed && sudo ip link set wlan0 up
sudo nmcli device set wlan0 managed yes
```

### Useful flags
| Flag | Effect |
|---|---|
| `--amp` | HackRF RF amp **on** (+~11 dB, ~3× range). Keep transmitters ≥ 50 cm from the antenna — HackRF is damaged above about −5 dBm input |
| `--no-sound` / `--no-dashboard` | quieter / headless |
| `--port 8081` / `--host 0.0.0.0` | dashboard address (`0.0.0.0` exposes it to your LAN) |
| `--iface wlan1` | different Wi-Fi adapter |
| `--seed 3` | repeatable simulation |

Everything else is in `config/settings.yaml` (bands, thresholds, gains, channels, hold times).

## What the banner means
| Banner | Meaning |
|---|---|
| `CALIBRATING` | first 8 s per band: learning the noise floor — keep drones away |
| `CLEAR (SCANNING)` | sensors working, nothing detected |
| `DRONE IN VICINITY!` | at least one active detection (RF held 5 s, Wi-Fi 20 s after last sighting) |
| `SENSORS OFFLINE` | no working sensor — the reason and fix are shown underneath |
| `STOPPED` | press START |

**MUTE BUZZER** silences until the vicinity clears; the next intrusion re-arms it.

## How detection works
**RF** (`core/rf_classifier.py`), per band, from `hackrf_sweep -w 500000 -l 32 -g 32 -a 0`,
one band per process (`-N` bursts, time-sliced 2.4 GHz → 5.8 GHz → …):
1. **Baseline** — 8 s of per-bin median + p90, then a slow EMA (α = 0.01) on non-spiking bins.
2. **FHSS** — narrow spikes (1–4 bins) > p90 + 12 dB landing on ≥ 6 centres > 3 MHz apart within 1.5 s.
   Wi-Fi bursts (≥ 4 MHz wide) mask their 20 MHz channel *in that sweep*; bins that spike in > 30 % of
   recent sweeps (fixed carriers, spurs) are ignored.
3. **VTX** (5.8 GHz) — excess over p90 averaged over 2.5 MHz, > 4 dB, forming a flat 10–40 MHz block that is
   present in > 70 % of the last 20 sweeps with steady power (σ ≤ 2.5 dB) and width (σ ≤ 2.5 MHz).

**Wi-Fi** (`core/wifi_classifier.py`): OUI on addr1/2/3 (RSSI only credited when the drone is the
transmitter), SSID prefix (`TELLO-`, `RMTT-`, `DJI-`, `Spark-`, `Mavic-`, `Phantom-`, `Parrot-`,
`ANAFI-`, `Skydio-`, `Autel-`, `FPV-`, `SYMA-`), ASTM F3411 vendor IE `FA 0B BC 0D` (Basic ID +
Location decoded). Channel hopper: 1/6/11 first, then 2.4 GHz, then 5 GHz; unsupported channels pruned.

## Deviations from the original spec (deliberate, measured in simulation)
| Spec | Now | Why |
|---|---|---|
| Wi-Fi channel mask held ~2 s | masked only within the same sweep (`wifi_mask_hold_s: 0`) | with channels 1/6/11 busy, a held mask blanked almost the whole 2.4 GHz band and real FHSS drones were missed |
| VTX: every bin > p90 + 10 dB | 2.5 MHz moving average > 4 dB | ~8 dB more sensitive (detects 7 dB over floor vs 15 dB) ≈ 2.5× range, still 0 false alarms on noise |
| VTX duty cycle > 40 % | > 70 % of 20 sweeps + power/width stability | bursty 5 GHz Wi-Fi exceeded 40 % within a minute (even at 15 % airtime). Now 0 false alarms at up to 80 % airtime |
| VTX "immediately" | ~15 sweeps of the 5.8 band | the cost of the above: ~1.5 s in simulation (10 sweeps/s); a real HackRF burst is faster |

## Known limitations (Phase 1)
* **TBS Crossfire / 900 MHz ELRS are not covered by default** — they use 868/915 MHz. An optional
  `0.9` band (850–890 MHz) exists in `settings.yaml` (`enabled: false`); it needs a 900 MHz antenna,
  and the GSM-900 uplink (890–915 MHz, frequency-hopping phones) can mimic a control link.
* **Bluetooth Classic** (earbuds, speakers) hops like a drone control link and can trigger the FHSS detector at close range.
* **DJI OcuSync / O3 / O4** downlinks change channel; VTX tracking may not lock — needs testing with a real DJI drone.
* **Remote ID over Bluetooth** and Wi-Fi NAN action frames are not decoded (Wi-Fi beacon Remote ID is).
* `hackrf_sweep` dB values are uncalibrated (relative); RSSI columns for RF are relative, not true dBm.

## Project layout
```
config/settings.yaml      all tunables
core/                     detection logic — no hardware imports
  models.py               SweepFrame, WiFiHit, RFDetection, DetectionEvent
  rf_classifier.py        baseline, FHSS, VTX
  wifi_classifier.py      OUI / SSID / ASTM Remote ID
  detector_engine.py      fuses both sensors, state machine, whitelist hook (DetectionFilter)
sources/                  everything that produces data
  base.py                 RFSource / WiFiSource interfaces
  hackrf_csv.py           hackrf_sweep CSV → SweepFrame (shared by sim, hybrid, live)
  rf_simulator.py         synthetic hackrf_sweep + drone / Wi-Fi emitters
  wifi_simulator.py       synthetic 802.11 beacons / probes / Remote ID
  hackrf_live.py          hackrf_sweep subprocess, band time-slicing, unplug/retry
  rf_hybrid.py            live sweeps + injected emitters
  wifi_live.py            monitor mode (auto + restore), iw channel hopper, Scapy sniffer
alerts/                   AlertSink interface, desktop buzzer, CSV logger
ui/web_dashboard.py       stdlib http.server dashboard
tests/                    pytest suite + fake_hackrf_sweep.py
```

## Tests
```bash
.venv/bin/python -m pytest
```
Covers the 4 spec scenarios (quiet floor, stationary Wi-Fi, FHSS ≤ 2 s, VTX + Tello), Wi-Fi parsing
(incl. a real Tello capture from Prototype 1), the `hackrf_sweep` subprocess path (via the fake binary),
monitor-mode switch/restore, channel pruning, and VTX Wi-Fi rejection.

## Later phases (hooks already in place)
* **Whitelist** — implement `DetectionFilter.allow()` and append to `engine.filters`.
* **Raspberry Pi 4B** — add an `AlertSink` for GPIO relay/siren/LEDs; use a USB adapter with
  external antenna (e.g. MT7612U) via `--iface`; run headless with `--no-dashboard` or `--host 0.0.0.0`.
* **systemd** — `main.py` already handles SIGTERM cleanly (restores Wi-Fi).
