# Dual-Sensor Drone Detector — Phase 1 (Vicinity Detection)

For this RF-only field-trial build, use the [Pi assembly and startup guide](START_HERE.md) and [measured replay results](validation/RESULTS.md).

Detects consumer, hobbyist and FPV drones entering the vicinity using two sensors:

| Sensor | Hardware | Detects |
|---|---|---|
| **RF spectrum** | HackRF One running `hackrf_sweep` | FHSS control links (ExpressLRS 2.4, DJI control), 5.8 GHz analog/digital video (VTX) |
| **Wi-Fi** | Laptop Intel `iwlwifi` card, or a USB adapter on the Pi, in monitor mode | Wi-Fi drones by OUI, SSID (Tello, DJI, Parrot…), ASTM F3411 Remote ID |

Alerts: big banner on a web dashboard (`http://localhost:8080`), terminal messages, a two-tone laptop buzzer
or Raspberry Pi GPIO LEDs/buzzer/siren relay, and a daily CSV log in `logs/`.

## Setup (CachyOS / Arch)

```bash
sudo pacman -S hackrf iw python          # hackrf provides hackrf_sweep + hackrf_info
cd /home/aswath/Desktop/Drone_RF/drone_detector
python -m venv .venv
.venv/bin/pip install -r requirements.txt
hackrf_info                               # with the HackRF plugged in: "Found HackRF"
```

## Running (real sensors only)

The detector always uses the real hardware. There is no simulated or injected signal in the
application; the signal simulators exist only in `tests/simulators/` to drive the test suite.

### HackRF only (no root, keeps your normal Wi-Fi)
```bash
.venv/bin/python main.py --no-wifi
```
The `hackrf` package's udev rules give your desktop user USB access, so no `sudo` is needed.
**Leave it running a few minutes with no drone around — it should stay CLEAR or, with Bluetooth
gadgets nearby, amber at most.** That is the false-alarm test for your site.

### HackRF + Wi-Fi monitor mode (root)
```bash
sudo .venv/bin/python main.py
```
* **Your normal Wi-Fi disconnects while this runs.** `wlan0` is switched to monitor mode
  (NetworkManager is told to release it) and restored automatically on exit — Ctrl+C,
  the dashboard STOP button, or closing the terminal. Internet resumes by itself.
* The buzzer still plays through your desktop audio (it runs the player as your user).
* Wi-Fi only: `sudo .venv/bin/python main.py --no-rf`

If restore ever fails (e.g. power cut mid-run):
```bash
sudo ip link set wlan0 down && sudo iw dev wlan0 set type managed && sudo ip link set wlan0 up
sudo nmcli device set wlan0 managed yes
```

### Raspberry Pi 4B
See **[docs/HARDWARE_PI.md](docs/HARDWARE_PI.md)** for the parts list, wiring and the one-command
install (`bash deploy/pi/setup.sh`). On the Pi the detector runs as a systemd service with
`--overlay config/pi.yaml` (GPIO LEDs/buzzer/relay on, dashboard on the LAN, Wi-Fi off until a
monitor-mode USB adapter is added).

### Clean-site field test (Bluetooth-free location)
`config/site_test.yaml` makes a frequency hopper alone raise the **red** alarm (`engine.weak_key_prefixes: []`),
runs RF only, enables GPIO and dwells 80 sweeps per band:
```bash
.venv/bin/python main.py --overlay config/pi.yaml --overlay config/site_test.yaml
```
Only use it where no Bluetooth or other 2.4 GHz gadget is in range — those will also go red.

### Field-site profiles, combined sweep and the hunt tool
```bash
sudo bash deploy/pi/use_profile.sh site            # 2.4 + 5.8 GHz, recording on (2.4 GHz hopper = amber)
sudo bash deploy/pi/use_profile.sh site5g          # 5.1 + 5.8 GHz, Wi-Fi adapter on 2.4 GHz
sudo bash deploy/pi/use_profile.sh clean           # open field: 2.4 + 5.8 GHz, quickest detection (config/site3.yaml, see below)
sudo bash deploy/pi/use_profile.sh crowded         # near phones / Wi-Fi: same, but signals must last longer (adds config/crowded.yaml)
sudo bash deploy/pi/use_profile.sh site combined   # same bands, ONE never-stopping hackrf_sweep (no blind time)
sudo bash deploy/pi/use_profile.sh home
```
`combined` (`config/combined.yaml`, `rf.sweep_mode: combined`) puts every band in every sweep instead
of dwelling on one band at a time; it is new and not yet field-tested.

`site3` (`config/site3.yaml`) exists because no two-band profile covers what the field tests found:
the Sanjay link near 5225 MHz (5.1 GHz), analog FPV on 5.8 GHz, and a drone with a busy Wi-Fi-type
link on 2.4 GHz (2445-2476 MHz, hunt of 22 Dec 2026). It also reports a wide block on 2.4 GHz as
**red** when it is lit in at least 10 % of sweeps (`rf.link.wide_low_min_rate`). Wi-Fi that carries
traffic near the unit looks the same and will sound the buzzer: use it only where the hotspot is
off. On the recordings of 20-21 Dec it fired twice: on the midday 10 MHz link and on an unexplained
busy signal at 2452-2472 MHz (20 Dec, 14:04-14:10). On the hunt recording of the drone itself it is
red 5-6 s after calibration. `site3` always uses the combined sweep (band by band, 2.4 GHz gets too
few sweeps for this rule). Single 2.4 GHz blocks and the whole-band signal are amber until they last
(`engine.persist`); `crowded` only replaces those waiting rules. The dashboard shows which of the two is
running. **5.1 GHz is switched off** since 22 Dec 2026 (`enabled: false` in the profile): the
Sanjay link cannot be seen until that word is removed.

To find where an unknown drone transmits (the HackRF is used by this script alone):
```bash
sudo systemctl stop drone-detector
.venv/bin/python scripts/hunt.py --plan sanjay     # or --plan wide (800-6000 MHz), --ranges 2400:2500,...
```
It records the background with the drone OFF, searches segment by segment with the drone ON,
locks onto the first frequency range that changes, measures it (and checks it is not a receiver
image by shifting the tuning grid), then asks for the drone OFF again to confirm.
Results go to `hunt/<date-time>/report.md`.

### Integrate mode (long FFT), the link detector and the channel raster
For every tuning the HackRF hands over a 410 µs block of samples, but `hackrf_sweep -w 500000`
analyses only its last 2.2 µs (a 44-point FFT) — 99.5 % of the received signal is thrown away.
**Integrate mode** (`config/integrate.yaml`) runs `hackrf_sweep -w 2470 -B` (8100-point FFT over
the block, binary output) and adds the fine bins back up to the 500 kHz grid
(`sources/hackrf_bin.py`): 184× more signal per look, bin noise ±5.6 dB → ±0.45 dB, thresholds a
few dB instead of 11–20 dB. It includes the combined sweep.
```bash
sudo bash deploy/pi/use_profile.sh site integrate      # or site5g integrate
```
Three detectors came with it (the first two also work in the normal snapshot mode):
* **Link detector** (`rf.link`, bands with `link: true`) — counts how often each frequency is part
  of a *wide* lit run and finds flat blocks with steep edges. A 5/10 MHz block that is strong enough
  to measure is a digital drone link, never Wi-Fi → `RF:LINK:` (red in the site profiles). Anything
  wider, or too weak to classify → `RF:WLINK:` (red on 5 GHz at the site; not reported on 2.4 GHz,
  where it is nearly always a hotspot — `rf.link.wide_from_mhz`). A DJI-type link on 2.4 GHz was
  invisible before this.
* **Sparse detector** (`rf.sparse`, 5.8 GHz) — narrow bursts that keep returning to one frequency
  in a few percent of sweeps while the band is otherwise quiet → `RF:SPARSE:` (red in the site
  profiles). On the 20 Dec recordings it catches all three evening episodes of the 5912.5 / 5938.5 MHz
  bursts (12–26 s after they start; one of three before), with no hit in the no-drone time.
* **Channel-changing link** (`rf.link.hop_window_s`, `clean` and `crowded` profiles) — a 2.4 GHz digital link that stays
  a few seconds on a channel and moves on never lasts long enough for the waiting rules. Blocks at three or more
  places away from Wi-Fi channels 1/6/11 within 20 s → `RF:HOPLINK:2.4` (red at once). Field, 23 Dec 2026, ideaForge flown
  towards the detector: buzzer 15 s after its first signal instead of 2 min.
* **Channel raster** (integrate mode only) — the centre of every hop is measured to ~0.05 MHz.
  Bluetooth sits on whole MHz; ExpressLRS sits on 2400.4 + k MHz. A hopper that agrees on a raster
  that is not whole MHz is reported as `RF:RCLINK:` — red, where a plain 2.4 GHz hopper is amber.
  The `clean` and `crowded` profiles find the same link **without** integrate mode (`rf.fhss.rc_window_s`):
  one hop is too blurred to tell, but over 10 s the hops of an ExpressLRS-type controller sit between
  Bluetooth's channels. Field recordings of 20–22 Dec 2026: silent in 4.5 h without that controller, red
  98–99 % of the time with it (one controller, close to the antenna; range not measured). The buzzer goes on for
  about 20 s after the controller is switched off.

Measured in simulation only (`scripts/sensitivity.py`, sample-level model of `hackrf_sweep`) — it is
**not yet run on the Pi**. First test, in this order:
```bash
.venv/bin/python scripts/bench_integrate.py --overlay config/pi.yaml --overlay config/site.yaml   # 1. CPU: must say OK
sudo bash deploy/pi/use_profile.sh site integrate    # 2. drones OFF for 10 minutes: the banner must not go red
                                                     #    (dashboard: watch "stalls" and CPU temperature)
# 3. one drone at a time, walking away until it is lost; note the distance. Repeat with "site" alone.
sudo bash deploy/pi/use_profile.sh site              # back to the normal receiver at any time
```
If step 1 or 2 shows the Pi cannot keep up, set `rf.hackrf.fft_bin_hz: 4445` (4500-point FFT).
Recordings made in integrate mode replay with `--overlay config/integrate.yaml`; the replay tool
warns when a recording and the thresholds do not match. `hackrf_sweep` 2024.02.1 or newer is
recommended (older builds can time out on a slow first FFT).

### Dashboard controls, access token and health bar
Buttons: START / STOP, **RECALIBRATE (8s)** (re-learn the RF noise floor after moving the antenna),
**MUTE / UNMUTE BUZZER**, **START / STOP RECORDING** (raw sweeps, see below). A health bar shows HackRF
sweeps/s and time since the last sweep (**RF STALE** after 10 s without one), CPU temperature and free disk
(warning under 500 MB). Set an access token to lock the buttons — viewing stays open:
```bash
DRONE_DETECTOR_TOKEN='pick-a-long-random-string' .venv/bin/python main.py --host 0.0.0.0
```
(or `dashboard.auth_token` in the config). Browsers log in at `/login` (session cookie, HttpOnly,
SameSite=Strict); scripts send `Authorization: Bearer <token>`, e.g.
`curl -X POST -H "Authorization: Bearer $DRONE_DETECTOR_TOKEN" http://<pi>:8080/api/recalibrate`.
The app warns at startup if the dashboard listens on the network without a token. On the Pi,
`deploy/pi/setup.sh` creates a random token in `/etc/drone-detector.env` (`sudo cat` it to log in).

### One fixed dashboard link, from anywhere
On the same Wi-Fi the Pi always answers at `http://<its hostname>.local:8080`. For one link that also
works from another place, and on whatever Wi-Fi, hotspot, tethering or Ethernet the Pi is using:
```bash
sudo bash deploy/pi/enable_remote_dashboard.sh          # once; prints a login link, then the dashboard link
bash deploy/pi/enable_remote_dashboard.sh --show        # print the dashboard link again
```
It uses [Tailscale](https://tailscale.com), a private network between your own devices: the link opens only
on phones and laptops that have the Tailscale app and are signed in to the same account. The Pi needs
internet access for it. Turn off key expiry for the Pi in the Tailscale admin page, or the link stops after
180 days. The free plan is for non-commercial use.

### Downloading recordings from the dashboard
**DOWNLOAD NEW RECORDINGS** saves one `.tar` with everything since the last download: raw sweep
recordings, the detection and mark logs, and hunt results. Recording goes on: the running file is
closed (so it is complete) and the next one starts at once. What was downloaded is remembered per
file in `recordings/.downloaded.json`, so it survives a restart and a wrong clock. A transfer that
breaks off is offered again in full. **LAST 30 MIN** sends only the files written in the last 30 minutes
(a new file starts every 10 minutes, so it holds up to 40) and does not count as a download;
**LAST ONE AGAIN** repeats the previous download and
**EVERYTHING** sends all that is still on the unit. With an access token set, log in first. The
`wifi_frames_*.pcap` files are left out, because they contain names and addresses of nearby devices.
Script: `curl -X POST -H "Authorization: Bearer $DRONE_DETECTOR_TOKEN" -d which=new -OJ http://<pi>:8080/api/recordings`.

### Friendly drones (whitelist)
Your own drones can be whitelisted so they don't set off the alarm: press **Whitelist** next to a detection
(Wi-Fi drones are added by Remote ID serial, MAC or SSID; a 5.8 GHz video link by an RF mask of ±15 MHz
around its centre), or edit `config/whitelist.json`:
```json
{"macs": ["60:60:1f:ab:cd:ef"], "ssids": ["TELLO-MYDRONE", "MYQUAD-*"], "remote_ids": ["1581F5FKD229400N"],
 "rf_masks": [{"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15, "label": "own FPV quad"}]}
```
A friendly drone still shows in the table (green **FRIENDLY** badge) and the CSV log, but never turns the
banner amber/red or sounds the buzzer/relay; the banner reads `CLEAR (FRIENDLY DRONE ONLY)`. Any other,
unwhitelisted drone at the same time alarms normally. Frequency hoppers can't be whitelisted with one click
(Bluetooth looks the same). API (needs the access token): `POST /api/whitelist` with `{"key": "<detection key>"}`
or `{"kind": "macs", "value": "..."}`, `DELETE /api/whitelist` with `{"kind", "value"}`; `GET /api/whitelist` lists it.

### Recording real signals and replaying them offline
Record the raw `hackrf_sweep` output of a field session (rotated files, oldest deleted above the cap):
```bash
.venv/bin/python main.py --no-wifi --record-raw recordings
```
(or `rf.record_raw_enabled: true` in the config). Files are `recordings/raw_sweep_YYYYMMDD_HHMMSS.csv.gz`,
max `rf.record_max_file_mb` (50) each and `rf.record_max_total_mb` (1024) in total. Replay one through the
exact same parser → classifier → engine, at full speed, to see what the detector would have done or to tune thresholds:
```bash
.venv/bin/python scripts/replay_sweep.py recordings/raw_sweep_20261204_101500.csv.gz
.venv/bin/python scripts/replay_sweep.py CAPTURE --overlay config/site_test.yaml --json
```
It prints calibration stats, every CLEAR/AMBER/RED transition, and each detection's span, peak level and hits.
Detection logs (`logs/detections_*.csv`) are pruned at daily rollover: older than `logging.max_days` (30) or over
`logging.max_total_mb` (256).

### Useful flags
| Flag | Effect |
|---|---|
| `--overlay FILE.yaml` | merge extra settings on top of `config/settings.yaml`; repeatable, applied in order (e.g. `--overlay config/pi.yaml --overlay config/site_test.yaml`) |
| `--amp` | HackRF RF amp **on** (+~11 dB, ~3× range). Keep transmitters ≥ 50 cm from the antenna — HackRF is damaged above about −5 dBm input |
| `--no-sound` / `--no-dashboard` | quieter / headless |
| `--port 8081` / `--host 0.0.0.0` | dashboard address (`0.0.0.0` exposes it to your LAN) |
| `--iface wlan1` | different Wi-Fi adapter |
| `--record-raw DIR` | record raw `hackrf_sweep` output to DIR (see above) |
| `--hackrf-binary tests/fake_hackrf_sweep.py` | development only: a stand-in that speaks the `hackrf_sweep` CLI and CSV (noise only, no drones) |

Everything else is in `config/settings.yaml` (bands, thresholds, gains, channels, hold times).

## What the banner means
| Banner | Meaning |
|---|---|
| `CALIBRATING` | first 8 s per band: learning the noise floor — keep drones away |
| `CLEAR (SCANNING)` | sensors working, nothing detected |
| `POSSIBLE DRONE (UNCONFIRMED)` | amber, no buzzer: only "weak" detections are active (`engine.weak_key_prefixes`): at home a frequency hopper, carrier, burst or digital-link block; at the site a 2.4 GHz hopper or a Wi-Fi-wide block on 2.4 GHz. Could be a drone, but Bluetooth and Wi-Fi look the same |
| `DRONE IN VICINITY!` | red + buzzer: at least one confirmed detection — 5.8 GHz VTX/downlink, drone Wi-Fi (OUI/SSID), Remote ID, and in the site profiles also analog video carriers, digital links and (integrate mode) an ExpressLRS-type hopper (RF held 8 s, Wi-Fi 20 s after last sighting) |
| `DEGRADED (RF STALE)` | one sensor has stopped delivering data (e.g. no HackRF sweep for 10 s); the other keeps scanning. Amber LED blinks |
| `SENSORS OFFLINE` | every enabled sensor is dead or stale (or none is enabled) — the unit is blind, never shown as CLEAR; the reason and fix are shown underneath. Green LED off, amber blinks |
| `STOPPED` | press START |

**MUTE BUZZER** silences until the vicinity clears; the next intrusion re-arms it.

## How detection works
**RF** (`core/rf_classifier.py`), per band, from `hackrf_sweep -w 500000 -l 32 -g 32 -a 0`,
one band per process (`-N rf.sweeps_per_band`, default 60, time-sliced 2.4 GHz → 5.8 GHz → …):
1. **Baseline** — 8 s of per-bin median + p90, then a slow EMA (α = 0.01) on non-spiking bins.
2. **FHSS** — narrow spikes (1–4 bins) > p90 + 12 dB landing on ≥ 6 centres > 3 MHz apart within 1.5 s.
   Wi-Fi bursts (≥ 4 MHz wide) mask their 20 MHz channel *in that sweep*; bins that spike in > 30 % of
   recent sweeps (fixed carriers, spurs) are ignored.
3. **VTX** (5.8 GHz) — excess over p90 averaged over 2.5 MHz, > 4 dB, forming a flat 10–40 MHz block that is
   present in > 70 % of the last 20 sweeps with steady power (σ ≤ 2.5 dB) and width (σ ≤ 2.5 MHz).

4. **Carrier** (5.8 GHz) — a persistent narrow peak that stands above both shoulders (analog FPV video).
5. **Burst** — strong bursts that keep landing in the same ~15 MHz window in ≥ 15 % of sweeps.
6. **Link** — occupancy counting: a flat block with steep edges; 5/10 MHz wide = drone link (see above).
7. **Sparse** (5.8 GHz) — ≥ 6 narrow bursts on one 1 MHz line in 30 s, the rest of the band quiet.
8. **Channel raster** (integrate mode) — hop centres that agree on a raster off whole MHz = RC link.

**Wi-Fi** (`core/wifi_classifier.py`): OUI on addr1/2/3 (RSSI only credited when the drone is the
transmitter), SSID prefix (`TELLO-`, `RMTT-`, `DJI-`, `Spark-`, `Mavic-`, `Phantom-`, `Parrot-`,
`ANAFI-`, `Skydio-`, `Autel-`, `FPV-`, `SYMA-`), ASTM F3411 vendor IE `FA 0B BC 0D` (Basic ID +
Location decoded). Channel hopper: 1/6/11 first, then 2.4 GHz, then 5 GHz; unsupported channels pruned.

## Deviations from the original spec (deliberate, measured with the test simulators)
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
* **Bluetooth** (phone ↔ smartwatch, earbuds, speakers) hops across 2402–2480 MHz exactly like a drone control link, so FHSS detections are
  treated as *unconfirmed* (amber, no buzzer). A drone with **only** a control link and no 5.8 GHz video, drone Wi-Fi or Remote ID
  therefore stays amber. To make FHSS alone sound the red alarm again set `engine.weak_key_prefixes: []` in `settings.yaml`.
* **DJI OcuSync / O3 / O4** downlinks are short bursts (about 20 % on air) that change channel; the link
  detector is built for them, but it has only been run on simulated DJI signals and on old recordings —
  it needs a test with a real DJI drone. A 20/40 MHz DJI link on 2.4 GHz is not told apart from Wi-Fi.
* **5 GHz Wi-Fi near the unit** looks like a digital drone link (red in the site profiles). Keep hotspots on 2.4 GHz.
* **Integrate mode is simulation-tested only**: real air has multipath, spurs and overload the model lacks.
* **Remote ID over Bluetooth** and Wi-Fi NAN action frames are not decoded (Wi-Fi beacon Remote ID is).
* `hackrf_sweep` dB values are uncalibrated (relative); RSSI columns for RF are relative, not true dBm.

## Project layout
```
config/settings.yaml      all tunables
config/pi.yaml            Raspberry Pi overlay (GPIO on, LAN dashboard, no speaker)
core/                     detection logic — no hardware imports
  models.py               SweepFrame, WiFiHit, RFDetection, DetectionEvent
  rf_classifier.py        baseline, FHSS (+ channel raster), VTX, carrier, burst, sparse, link
  wifi_classifier.py      OUI / SSID / ASTM Remote ID
  detector_engine.py      fuses both sensors, state machine, whitelist hook (DetectionFilter)
sources/                  everything that produces data
  base.py                 RFSource / WiFiSource interfaces
  hackrf_csv.py           hackrf_sweep CSV → SweepFrame
  hackrf_bin.py           integrate mode: hackrf_sweep -B records → fine bins folded onto the grid
  hackrf_live.py          hackrf_sweep subprocess, band time-slicing, unplug/retry
  raw_recorder.py         raw hackrf_sweep flight recorder (rotation + size cap)
  wifi_live.py            monitor mode (auto + restore), iw channel hopper, Scapy sniffer
alerts/                   AlertSink interface, desktop buzzer, Pi GPIO (gpio_alert.py), CSV logger
ui/web_dashboard.py       stdlib http.server dashboard
deploy/pi/                setup.sh + systemd unit for the Raspberry Pi
docs/HARDWARE_PI.md       Pi + HackRF parts list, wiring, bring-up checklist
scripts/replay_sweep.py   offline replay of a raw recording through the detector
scripts/sensitivity.py    how weak a signal still alarms: simulated signals through the real pipeline
scripts/bench_integrate.py  can this computer keep up with integrate mode? (no HackRF needed)
tests/                    pytest suite, fake_hackrf_sweep.py
  simulators/             test-only synthetic hackrf_sweep / 802.11 generators (never used by the app)
    sweep_physics.py      sample-level model of hackrf_sweep (IQ in, the tool's dB bins out)
```

## Tests
```bash
.venv/bin/python -m pytest
```
Covers the 4 spec scenarios (quiet floor, stationary Wi-Fi, FHSS ≤ 2 s, VTX + Tello), Wi-Fi parsing
(incl. a real Tello capture from Prototype 1), the `hackrf_sweep` subprocess path (via the fake binary),
monitor-mode switch/restore, channel pruning, VTX Wi-Fi rejection, the amber/red alert levels,
the Pi GPIO outputs (with a fake `gpiozero`) and a check that the app never imports the simulators.

## Later phases (hooks already in place)
* **Whitelist** — implement `DetectionFilter.allow()` and append to `engine.filters`.
* **Pi Wi-Fi sensor** — add a monitor-mode USB adapter (e.g. MT7612U) and enable it in `config/pi.yaml`.
* **IQ-based hopper classification** — tell Bluetooth from drone control links (see "Known limitations").
