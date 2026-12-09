# Raspberry Pi 4B + HackRF One — hardware guide

This is the field unit: a Pi 4B (4 GB, metal cooler) runs the detector headless, the HackRF One
(metal case) watches 2.4 GHz and 5.8 GHz, and the Pi's GPIO pins drive three status LEDs and a
5 V optocoupler relay that switches an Active Buzzer 2510. You open the dashboard from a phone or
laptop on the same network.

```
              2.4/5.8 GHz antenna (SMA)
                     │
              ┌──────┴──────┐   USB 2.0 extension, 0.5–1 m    ┌──────────────────────────┐
              │  HackRF One │ ──────────────────────────────▶ │ Raspberry Pi 4B          │
              │ (metal case)│   BLACK USB 2.0 port on the Pi  │ (metal cooler)           │
              └─────────────┘                                 │ GPIO17/27/22 ─▶ 3 LEDs   │
   5.1 V 3 A USB-C PSU ─────────────────────────────────────▶ │ GPIO24 ─▶ relay ─▶ 2510  │
                                                              │ Ethernet / 5 GHz Wi-Fi ─▶ dashboard
                                                              └──────────────────────────┘
```

## 1. Parts list

| Part | Notes |
|---|---|
| Raspberry Pi 4B 4 GB + metal cooler case | the sweep keeps one core busy; the Pi 4 throttles at 80 °C |
| **Official 5.1 V 3 A USB-C PSU** | the HackRF draws ~0.5 A; cheap phone chargers sag and the HackRF drops off USB |
| microSD 32 GB (A1/A2) | Raspberry Pi OS **Lite 64-bit** (Bookworm or newer) |
| HackRF One (metal case) + **USB 2.0 extension, 0.5–1 m** | the extension keeps the HackRF away from the Pi's own RF noise |
| Dual-band 2.4/5.8 GHz antenna, SMA male | use an antenna specified for both monitored bands; the ANT500 is rated 75 MHz to 1 GHz |
| 3 × 5 mm LEDs (green, amber, red) + 3 × **330 Ω** resistors | status lights |
| 1-channel **5 V optocoupler relay module** (low-level trigger) | GPIO24 drives its `IN`; its contacts switch the buzzer |
| **Active Buzzer 2510** | the alarm sounder — **behind the relay**, never on a GPIO pin |
| *(optional)* 9 V or 12 V battery / supply for the buzzer | louder, and keeps the buzzer current off the Pi's 5 V rail (if the 2510 is rated for it) |
| *(optional)* small 5 V active buzzer + NPN transistor (2N2222 / BC547) + 1 kΩ | only for a second, direct buzzer on GPIO23 (`enable_direct_buzzer: true`) |
| *(optional)* USB Wi-Fi adapter, monitor-mode capable (MT7612U: Alfa AWUS036ACM; MT7921AU: AWUS036AXML) | only for Wi-Fi drone detection — the Pi's built-in Wi-Fi **cannot** do monitor mode |
| *(optional)* powered USB hub (5 V ≥ 2.5 A) | needed if you add the Wi-Fi adapter: Pi 4 USB ports share **1.2 A total** |
| Female–female and female–male jumper wires, small breadboard or perfboard | |

## 2. HackRF connection — the rules that matter

1. **Antenna on before power.** Screw the antenna onto the HackRF's `ANTENNA` SMA port *before*
   plugging in USB. Never connect the other SMA ports (`CLKIN`, `CLKOUT`) to anything.
2. **Use a black USB 2.0 port on the Pi, not the blue USB 3.0 ports.** USB 3.0 leaks broadband
   noise right across 2.4 GHz and raises the HackRF's noise floor. The HackRF is a USB 2.0
   device anyway, so USB 3.0 gains nothing.
3. **Keep the HackRF 0.5–1 m from the Pi** (USB extension). The Pi's CPU, SD card, Wi-Fi and
   Bluetooth all radiate. Put the antenna as high and clear as you can.
4. **Turn off the Pi's onboard Bluetooth** and **USB autosuspend** —
   `bash deploy/pi/setup.sh --apply-boot-tweaks` adds `dtoverlay=disable-bt` to
   `/boot/firmware/config.txt` and `usbcore.autosuspend=-1` to `/boot/firmware/cmdline.txt`.
   The Pi's Bluetooth hops across 2402–2480 MHz just like the phone/watch link that triggered the
   amber state on the laptop, and an autosuspended USB port can drop the HackRF mid-sweep.
   For the dashboard prefer **Ethernet**, or connect the Pi to a **5 GHz** Wi-Fi network; on
   2.4 GHz the Pi's own Wi-Fi traffic sits right next to the antenna. With Ethernet you can also add
   `dtoverlay=disable-wifi` to `config.txt`.
5. **Amp stays off** (`amp: 0`, the default). With the amp on, a phone or controller closer than
   ~50 cm can overload the input (damage above about −5 dBm). Only use `--amp` for long-range
   tests with nothing transmitting nearby.
6. **Never transmit.** The detector only receives. When testing by hand use `hackrf_transfer -r`
   (receive), never `-t`.
7. **Power:** HackRF alone on the Pi 4 is fine with the official 3 A supply. HackRF *plus* a USB
   Wi-Fi adapter exceeds the 1.2 A USB budget → put the Wi-Fi adapter on a powered hub.
   If `dmesg` shows `under-voltage detected`, or the HackRF disconnects, it's power.

## 3. Wiring — wire by wire

Pin numbers: look at the Pi with the USB/Ethernet ports facing **down** and the 40-pin header on
the right. Pin 1 is top-left (3V3), pin 2 top-right (5 V); odd pins are the left column, even pins
the right. BCM numbers are what `config/settings.yaml → gpio.pins` uses.

```
                      3V3  (1)  (2)  5V      → relay VCC
                           (3)  (4)  5V      → (option A) relay COM
                           (5)  (6)  GND     → relay GND
                           (7)  (8)
                      GND  (9)  (10)
 green LED (330 Ω) ← GPIO17 (11)  (12)
 amber LED (330 Ω) ← GPIO27 (13)  (14) GND     → LED cathodes, (option A) 2510 −
   red LED (330 Ω) ← GPIO22 (15)  (16) GPIO23  → optional direct buzzer (off by default)
                      3V3 (17)  (18) GPIO24  → relay IN
                                …
```

### 3.1 Status LEDs (GPIO 17 / 27 / 22, each with a 330 Ω resistor)

| # | From | To | Note |
|---|---|---|---|
| 1 | Pi **pin 11** (GPIO17) | 330 Ω resistor → **green** LED anode (long leg) | lights when CLEAR |
| 2 | Pi **pin 13** (GPIO27) | 330 Ω resistor → **amber** LED anode | lights for POSSIBLE (unconfirmed) |
| 3 | Pi **pin 15** (GPIO22) | 330 Ω resistor → **red** LED anode | lights for DRONE IN VICINITY! |
| 4 | all three LED cathodes (short leg, flat side) | Pi **pin 14** (GND) | one common ground wire is fine |

330 Ω at 3.3 V gives ~4–5 mA per LED — bright enough and well inside the GPIO limit.

### 3.2 Relay control

Use this pin mapping only if the module documentation confirms the input is safe for a 3.3 V GPIO with the coil supply at 5 V, including at idle and during boot. A 5 V pull-up on IN requires a compatible level interface. If the board is unidentified, leave its control and power leads disconnected and commission the LEDs first. Follow the board documentation for any separate coil and logic power connections.

| # | Relay module pin | Pi pin | Note |
|---|---|---|---|
| 5 | `VCC` (or `DC+`) | **pin 2** (5 V) | powers the relay coil |
| 6 | `GND` (or `DC−`) | **pin 6** (GND) | |
| 7 | `IN` (or `S` / `IN1`) | **pin 18** (GPIO24) | `relay_active_high: false` (low-level trigger: IN LOW = relay ON) |
| — | `JD-VCC` jumper (if present) | follow board schematic | coil / logic supply arrangements vary |

### 3.3 Buzzer side (relay contacts → Active Buzzer 2510)

The relay contacts are just a switch: they do **not** power the buzzer. Always use **`COM` + `NO`**
(normally open), so the buzzer is silent whenever the Pi is off, booting or rebooting. Check the
2510's label/datasheet for its voltage range and mind its **+ / −** marking (active buzzers are
polarised).

**Option A — from the Pi's 5 V rail** (simplest; fine for a buzzer rated for 5 V that draws
well under 200 mA):

| # | From | To |
|---|---|---|
| 8A | Pi **pin 4** (5 V) | relay **`COM`** |
| 9A | relay **`NO`** | 2510 **+** |
| 10A | 2510 **−** | Pi **pin 14** (GND) |

**Option B — external 9 V / 12 V battery** (louder, keeps buzzer current off the Pi — only if the
2510 is rated for that voltage):

| # | From | To |
|---|---|---|
| 8B | battery **+** | relay **`COM`** |
| 9B | relay **`NO`** | 2510 **+** |
| 10B | 2510 **−** | battery **−** |

In option B the battery is **not** connected to the Pi at all — the optocoupler and relay keep the
two circuits isolated. Never connect the battery to a Pi pin.

### 3.4 Settings that must match this wiring (`config/pi.yaml`)

```yaml
gpio:
  enabled: true
  relay_active_high: false      # low-level trigger relay board
  relay_mode: steady            # or slow_pulse (relay_pulse_s >= 1.0)
  enable_direct_buzzer: false   # GPIO23 not driven; the 2510 is on the relay
```

The detector opens the relay pin already OFF (`initial_value=False`), and on shutdown — Ctrl+C,
`systemctl stop`, SIGTERM, even a crash — drives it OFF *before* releasing the pin, so the 2510
can't get stuck on. `slow_pulse` toggles the relay every `relay_pulse_s` (minimum 1 s; faster
values are raised to 1 s, because rapid switching wears out a mechanical relay).

**Optional direct buzzer (GPIO23)** — off by default so the pin is never driven into the 2510 by
mistake. Only with a *small* 5 V active buzzer switched by an NPN transistor:
```
 5V (pin 2) ──── buzzer + ;  buzzer − ──── NPN collector
 GPIO23 (pin 16) ── 1 kΩ ── NPN base
 GND (pin 14) ──── NPN emitter
```
(BC547 flat side facing you = C-B-E; 2N2222 TO-92 = E-B-C — check your datasheet.) Then set
`enable_direct_buzzer: true`.

### 3.5 What the outputs do

| State | Green | Amber | Red | Relay / 2510 | Direct buzzer (if enabled) |
|---|---|---|---|---|---|
| CLEAR / calibrating | on | – | – | off | – |
| POSSIBLE DRONE (hopper only, e.g. Bluetooth) | – | on | – | off | – |
| DRONE IN VICINITY! (VTX, drone Wi-Fi or Remote ID) | – | – | on | **on** (steady or slow pulse) | beeping |
| MUTE pressed on the dashboard | – | – | on | off | silent |
| DEGRADED (one sensor stale, e.g. RF with Wi-Fi alive) | on | **blinks** | – | off | – |
| SENSORS OFFLINE (e.g. no HackRF sweep for 10 s in RF-only mode) | **off** | **blinks** | – | off | – |
| detector stopped / Pi shutting down | – | – | – | off | – |

Mute lasts until the vicinity clears; the next intrusion sounds again. With
`config/site_test.yaml` a hopper alone also counts as DRONE IN VICINITY! (red + 2510).

### 3.6 GPIO self-test
```bash
sudo systemctl stop drone-detector          # the detector owns the pins while it runs
.venv/bin/python scripts/gpio_selftest.py --overlay config/pi.yaml
sudo systemctl start drone-detector
```
It first asks whether the 2510 is silent at rest (catches inverted polarity), then green, amber and
red for 1 s each, then the relay for 0.5 s — printing `relay_active_high` and asking whether it
clicked ON *during* that window. `--test-direct-buzzer` adds GPIO23. Everything is switched OFF in
a `finally:` block even on Ctrl+C. Exit code 3 = you reported a problem; it prints the setting to
change. On a laptop, `--pin-factory mock` runs the same steps on simulated pins.

## 4. Software install on the Pi

1. Flash **Raspberry Pi OS Lite (64-bit)** with Raspberry Pi Imager. In its settings: hostname
   (e.g. `dronepi`), your user + password, enable SSH, and Wi-Fi (5 GHz network) if no Ethernet.
2. Boot, then from your laptop: `ssh <user>@dronepi.local`
3. Copy the project and run the installer:
   ```bash
   git clone https://github.com/LuciferMohit/Drone-Detection.git
   cd Drone-Detection
   bash deploy/pi/setup.sh --apply-boot-tweaks
   sudo reboot
   ```
   The installer is safe to run again. It installs `hackrf`, `libhackrf-dev` and Debian's packaged
   numpy/scapy/gpiozero/lgpio, creates `.venv` with `--system-site-packages` (so gpiozero uses the
   OS `lgpio` pin factory and nothing compiles), adds you to `plugdev` + `gpio`, checks the HackRF
   udev rule (`1d50:6089`), writes a random dashboard token to `/etc/drone-detector.env`
   (`chmod 600`), applies the boot tweaks (backups: `*.drone-detector.bak`) and installs the
   `drone-detector` systemd service. Without `--apply-boot-tweaks` it asks before touching `/boot`.
4. Open `http://dronepi.local:8080` from your phone or laptop. Viewing needs no login; to use the
   buttons, log in with the token from `sudo cat /etc/drone-detector.env`.

**Switching to the clean-site test mode** (hoppers alone = red, raw recording on):
```bash
sudo systemctl edit --full drone-detector
#   comment out the first ExecStart= line, uncomment the site-test one
#   (… --overlay config/site_test.yaml --record-raw /var/lib/drone-detector/raw)
sudo systemctl restart drone-detector
```
Switch back the same way after the test.

## 5. Site Bring-Up Checklist (in order, every new site)

| # | Step | Command / action | Pass when |
|---|---|---|---|
| 1 | **Power, cooling and boot tweaks** | `vcgencmd get_throttled` · `vcgencmd measure_temp` · `cat /sys/module/usbcore/parameters/autosuspend` · `rfkill list bluetooth` | `throttled=0x0`; idle temp < 55 °C with the metal cooler; autosuspend `-1`; no Bluetooth device listed (or soft-blocked) |
| 2 | **HackRF on a USB 2.0 port** | `lsusb \| grep 1d50:6089` · `lsusb -t` | `Great Scott Gadgets HackRF One`; in the tree the HackRF sits on a `480M` port (the black USB 2.0 socket), not on the `5000M` USB 3.0 bus |
| 3 | **HackRF talks, without sudo** | `hackrf_info` | `Found HackRF`, serial number and firmware version print with no `Permission denied` |
| 4 | **USB throughput** (receive only) | `sudo systemctl stop drone-detector` then `hackrf_transfer -r /dev/null -f 2440000000 -s 20000000 -n 200000000` | runs ~10 s printing about **38–40 MiB/second** every second, no dropouts or `transfer` errors; lower or unstable = bad cable / USB 3.0 port / power |
| 5 | **Sweep runs** | `hackrf_sweep -f 2400:2485 -w 500000 -l 32 -g 32 -N 3` | CSV lines for 2400–2500 MHz, exits cleanly |
| 6 | **GPIO self-test** | `.venv/bin/python scripts/gpio_selftest.py --overlay config/pi.yaml` | 2510 silent at rest; each LED lights 1 s; relay clicks and the 2510 sounds **only** during the 0.5 s window; "no problems reported" (exit 0) |
| 7 | **Service + dashboard** | `sudo systemctl start drone-detector` · `systemctl status drone-detector` · open `http://dronepi.local:8080`, log in with the token | `active (running)`; health bar shows RF sweeps/s > 0, CPU temperature and free disk; banner `CALIBRATING` → `CLEAR (SCANNING)` within ~10 s. After placing the antenna in its final spot press **RECALIBRATE (8s)** |
| 8 | **30-minute soak / thermal** | leave it running, then `journalctl -u drone-detector --since "30 min ago" \| grep -iE "error\|offline\|stale"` · `vcgencmd measure_temp` · `vcgencmd get_throttled` | no RF STALE / offline / errors in the journal; RF sweeps/s steady on the health bar; temp < 70 °C (warning at 80 °C); still `throttled=0x0`; green, or amber only while known Bluetooth gadgets are near — **never red** |
| 9 | **Live drone test with recording** | switch to the site-test `ExecStart` (section 4) or press **START RECORDING**; fly an FPV quad (5.8 GHz video on) / ELRS / Wi-Fi drone 20–100 m away; note times and distances | red LED + 2510 within a few seconds of the drone powering up; clears ~5 s after it lands/powers off; the dashboard event log shows it |
| 10 | **Download the evidence** | from your laptop: `rsync -av <user>@dronepi.local:/var/lib/drone-detector/raw/ field-YYYYMMDD/raw/` and `rsync -av <user>@dronepi.local:Drone-Detection/logs/ field-YYYYMMDD/logs/` (recordings made with the dashboard button are in `Drone-Detection/recordings/`); then `.venv/bin/python scripts/replay_sweep.py field-YYYYMMDD/raw/raw_sweep_*.csv.gz` | files copied; replay shows the same transitions as the live run. Switch the service back to the normal `ExecStart` and delete old recordings from the Pi when done |

Logs at any time: `journalctl -u drone-detector -f`, daily CSVs in `logs/detections_YYYY-MM-DD.csv`.

## 6. Adding Wi-Fi detection later

1. Plug a monitor-mode USB adapter into a **powered hub** (see power above).
2. Check its name: `iw dev` (usually `wlan1`) and that it supports monitor mode:
   `iw phy | grep -A8 "Supported interface modes" | grep monitor`
3. In `config/pi.yaml`: `wifi.enabled: true`, `wifi.interface: wlan1`.
4. Monitor mode needs root: `sudo systemctl edit --full drone-detector`, set `User=root`, then
   `sudo systemctl restart drone-detector`.

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Dashboard red banner "RF sensor offline: … not found" | `sudo apt install hackrf` (rerun `setup.sh`) |
| `hackrf_info` works with sudo but not without | you haven't rebooted since `setup.sh` (group `plugdev`), or the udev rule is missing — rerun `setup.sh`, it checks `1d50:6089` |
| HackRF keeps disconnecting, `dmesg` under-voltage | use the official 3 A PSU; move other USB devices to a powered hub; check `usbcore.autosuspend=-1` is active (checklist step 1) |
| `hackrf_transfer` well below 38 MiB/s | HackRF on a blue USB 3.0 port, a long/poor extension cable, or a USB hub in between |
| Noise floor much higher than on the laptop | HackRF on a blue USB 3.0 port, or too close to the Pi — use USB 2.0 + extension |
| Steady amber with nothing around | a Bluetooth device nearby (phones, watches, earbuds, the Pi's own BT) — `--apply-boot-tweaks` |
| Health bar shows **RF STALE** | the HackRF stopped delivering sweeps: check `dmesg` for USB resets, the cable and power; `sudo systemctl restart drone-detector` |
| GPIO "cannot open GPIO pins" in the journal | user not in `gpio` group yet (reboot), or another program owns the pin (stop the service before the self-test) |
| Relay works backwards (2510 sounds at rest, stops on alarm) | flip `gpio.relay_active_high` in `config/pi.yaml`; confirm with `scripts/gpio_selftest.py` |
| Relay never releases although `relay_active_high: false` | some 5 V low-level boards don't fully switch off with a 3.3 V "high" on `IN`. If the board has a `JD-VCC` jumper: remove it, feed `VCC` (opto side) from **3.3 V (pin 1)** and `JD-VCC` (coil) from **5 V (pin 2)**. Without a `JD-VCC` jumper, don't move `VCC` to 3.3 V (the 5 V coil would be underpowered) — use a relay module rated for 3.3 V logic instead |
| Relay clicks but the 2510 is silent | buzzer on `NC` instead of `NO`, + / − reversed, or its supply (option A wire 8A / option B battery) missing — the relay only switches, it does not power the buzzer |
| Service restarts in a loop, then stops | `journalctl -u drone-detector -n 50` — usually a YAML typo in `config/pi.yaml`; systemd gives up after 10 restarts in 5 min |
