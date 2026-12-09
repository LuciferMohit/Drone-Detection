# Raspberry Pi field trial

The kit runs offline on a Raspberry Pi 4B with one HackRF One. It alternates between 2.4 and 5.8 GHz. Raspberry Pi OS, the application and its enabled service are sufficient for automatic startup. The USB Wi-Fi adapter is optional. Ethernet gives you dashboard access without adding a transmitter beside the antenna.

## Assemble with power disconnected

1. Shut down the Pi and remove USB-C power and any external buzzer supply. Use the header's pin-1 marking or the OS `pinout` command to identify **physical** pin numbers.
2. Connect each LED through its own 330 Ω resistor. Green uses physical pin **11** (BCM17), amber **13** (BCM27), and red **15** (BCM22). Connect each pin through its resistor to the LED anode (long leg). Connect all three cathodes (flat side) to physical pin **14** (GND).
3. Check the relay module's schematic or part number. The listed board is a 5 V coil, active-low module. For a board whose **IN is documented as 3.3 V GPIO-safe even when powered at 5 V**, connect 5 V VCC to physical pin **2**, GND to **6**, and IN to **18** (BCM24). Follow the board's documented coil/logic jumper configuration. A module can trigger at 3.3 V and still pull IN up to 5 V. Use a suitable interface if it does. With an unidentified module, leave the relay disconnected and use the LEDs and dashboard first. [Raspberry Pi GPIO specifications](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)
4. Read the operating voltage and polarity on the active buzzer. Use a supply within that rating. Connect supply positive to relay **COM**, **NO** (normally open) to buzzer positive, and buzzer negative back to supply negative. Leave NC unused. Keep the supply disconnected through the first relay test. The buzzer current flows through the contacts. BCM23 is unused.
5. Attach a receive antenna rated for **both 2.4 and 5.8 GHz** to the HackRF port marked **ANTENNA**. Then connect the HackRF with a USB data cable to a black USB 2.0 port on the Pi. A short extension helps separate the antenna from the computer. A telescoping antenna will let you check USB operation. If it is the ANT500, its specified range is 75 MHz–1 GHz. [HackRF ports](https://greatscottgadgets.com/hackrf/one/) · [ANT500 specifications](https://greatscottgadgets.com/ant500/)
6. Connect Ethernet if desired. Apply power using the Pi 4's 5.1 V, 3 A USB-C supply. Keep the test drone and controller switched off while the detector learns the background.

## Install this build once

If this exact build and its service are already loaded, skip to **First power-on check**. If the Pi has the older report build, copy the supplied archive to your normal user's home directory. Extract to a fresh directory so the old configuration and logs are preserved. Use a path without spaces. Run the setup as the normal Pi user. Internet is needed for missing OS packages during installation.

```bash
mkdir -p ~/rf-field-trial
tar -xzf ~/drone-detector-pi.tar.gz -C ~/rf-field-trial
cd ~/rf-field-trial/drone-detector
bash deploy/pi/setup.sh --no-boot-tweaks
sudo reboot
```

Setup points the drone-detector service at this copy and enables it on boot. It preserves an existing dashboard token. The command above keeps the Pi's existing Bluetooth and USB power configuration. The trained parameters are bundled in `config/settings.yaml`.

## First power-on check

From the installed project directory, stop the service briefly so it releases the HackRF and GPIO lines. Check USB, then exercise each LED and the relay with the buzzer supply still disconnected.

```bash
cd ~/rf-field-trial/drone-detector
sudo systemctl stop drone-detector
hackrf_info
.venv/bin/python scripts/gpio_selftest.py --overlay config/pi.yaml
```

Look for `Found HackRF`. Observe green, amber and red LEDs in order. Observe the relay indicator or check COM–NO continuity during the relay step. It should close during that step and open again afterward. If polarity or wiring is wrong, leave buzzer power off and correct the configuration or interface before continuing. With an unidentified relay, skip its physical check and leave the buzzer disconnected. To connect the verified buzzer circuit, power down first, then reconnect power and boot.

```bash
sudo systemctl enable --now drone-detector
systemctl is-active drone-detector
journalctl -u drone-detector -n 40 --no-pager
hostname -I
```

On a device on the same trusted LAN, open `http://PI-IP:8080`, replacing `PI-IP` with the Ethernet address. For control buttons use the token in `sudo cat /etc/drone-detector.env`. Confirm both RF frame counters advance and each band finishes calibration (about 9 seconds on the tested laptop). Check the dashboard state before relying on the LEDs. Power alone starts subsequent sessions. A monitor adapter, laptop and internet connection are unnecessary for detection.

| Indication | Interpretation |
|---|---|
| CLEAR with both bands updating | Scanning. No current RF indication above the configured criteria. |
| Steady amber, buzzer silent | A frequency hopper or persistent narrow carrier. Check the event type and frequency on the dashboard. |
| Red and relay energized | A strong configured signature, such as a sustained wideband downlink. Other transmitters can resemble it. Mute silences the buzzer. |
| RF STALE / SENSORS OFFLINE | Check USB data cable, power, service log and counters. Wait for current sweeps before judging a pass. |

For a supervised analog-FPV buzzer test, stop the service, then run from the project directory:

```bash
sudo systemctl stop drone-detector
.venv/bin/python main.py --overlay config/pi.yaml --overlay config/analog_buzzer.yaml --no-dashboard --record-raw recordings/analog-check
```

With the known test transmitter off, wait for both bands to calibrate. Switch the transmitter on, observe the relay and timestamp, then switch it off and wait for the RF hold timer (8 s). Ctrl+C ends the test. Run `sudo systemctl start drone-detector` to restore the normal profile. This supervised profile makes a persistent 5.8 GHz carrier audible and keeps frequency hoppers amber. Another narrow transmitter can also trigger it.

## Measure the unit at the site

- Start a raw recording with the dashboard's Record control. Record which antenna, gain, profile and transmitter you used. If site conditions or the antenna change, recalibrate with the test transmitter off.
- Use a second observer or synchronized clock to log transmitter-on, passes at known distances, and transmitter-off. The receiver also hears ground controllers. A controller-only trial helps distinguish that case.
- Include drone-off runs with normal Wi-Fi and Bluetooth traffic, and a longer unattended run. Count red alarms and silent amber indications separately. Retain the raw recordings before rotation. The default 1 GB cap holds only several hours; export sessions as you go.
- For each drone type and distance, report passes detected / attempted, time from onset to the first new indication, and the duration actually monitored. Log USB outages and missed passes. Score 20–30 repeated passes and at least 24 monitored drone-free hours before making a site reliability claim. One clean day gives an observed count, with substantial statistical uncertainty.
- Wi-Fi packet/Remote ID sensing requires a compatible adapter and configuration. Modern DJI digital links, quiet/autonomous aircraft, and signals outside the monitored bands can be missed. The software has no aircraft range measurement.

See [recording validation](validation/RESULTS.md) for the tested signals, public data and reproduction commands.

### Score a recorded flight

Run from the project directory. Create a CSV with header `kind,start_s,end_s,drone,distance_m`. Use seconds from the first timestamp of one raw sweep file. For example, `background,12,30,,` labels known drone-off time and `flight,40,65,Analog FPV,50` labels one observed 50 m pass. Replace the example times with your log. Keep intervals disjoint, leave time for previous indications to clear, and start a new recording for each short test session.

```bash
.venv/bin/python scripts/score_field.py recordings/SESSION.csv.gz flight-log.csv --overlay config/pi.yaml
```

Add the same analog-buzzer overlay if it was used in the trial. The result gives fresh amber and red onsets, red within 5 s by drone and distance, missed monitoring time, and observed false red onsets per monitored day. A red alarm already active when a pass starts gets no credit for that pass. Compare the reported event onsets to the observer's log and the event type on the dashboard. A simultaneous unrelated transmitter can still produce an onset.
