#!/usr/bin/env bash
# Raspberry Pi 4B setup for the drone detector (Raspberry Pi OS 64-bit, Bookworm or newer).
#
# Run ON THE PI as your normal user, from the project folder.  Safe to run again
# (every step checks before it changes anything):
#     bash deploy/pi/setup.sh                       # install; asks before touching /boot
#     bash deploy/pi/setup.sh --apply-boot-tweaks   # also apply the boot tweaks, no prompt
#     bash deploy/pi/setup.sh --no-boot-tweaks      # never touch /boot (no prompt)
#
# What it does:
#   1. apt: hackrf + libhackrf-dev, Python (venv, numpy, yaml, scapy, gpiozero, lgpio), iw
#   2. adds you (the service user) to the plugdev (HackRF USB) and gpio groups
#   3. checks a udev rule grants plugdev access to the HackRF One (USB 1d50:6089);
#      installs /etc/udev/rules.d/53-hackrf.rules if the packaged one is missing
#   4. creates .venv with --system-site-packages, so gpiozero uses the OS-packaged
#      lgpio pin factory and numpy/scapy come pre-built (nothing compiles on the Pi)
#   5. creates /etc/drone-detector.env (chmod 600) with a random DRONE_DETECTOR_TOKEN
#      for the dashboard controls, unless it already exists
#   6. installs + enables the drone-detector systemd service
#   7. boot tweaks (only with --apply-boot-tweaks, or if you answer yes):
#        /boot/firmware/config.txt  += dtoverlay=disable-bt
#            the Pi's own Bluetooth hops across 2402-2480 MHz right next to the antenna
#        /boot/firmware/cmdline.txt += usbcore.autosuspend=-1   (same single line)
#            Linux must never suspend the HackRF in the middle of a sweep
#      A one-time backup (*.drone-detector.bak) is kept next to each file.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_USER="${SUDO_USER:-$USER}"
BOOT_TWEAKS=ask
for a in "$@"; do
  case "$a" in
    --apply-boot-tweaks|--disable-onboard-bt) BOOT_TWEAKS=yes ;;   # old flag name still accepted
    --no-boot-tweaks) BOOT_TWEAKS=no ;;
    -h|--help) sed -n '2,27p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $a (see --help)" >&2; exit 2 ;;
  esac
done

if [[ "$RUN_USER" == "root" ]]; then
  echo "Run this as your normal user (it calls sudo itself)." >&2
  exit 1
fi

# --------------------------------------------------------------------------- #
echo "==> 1. Installing packages"
sudo apt-get update
sudo apt-get install -y hackrf libhackrf-dev iw \
  python3-venv python3-numpy python3-yaml python3-scapy python3-gpiozero python3-lgpio python3-pytest

# --------------------------------------------------------------------------- #
echo "==> 2. Granting $RUN_USER access to the HackRF (plugdev) and GPIO (gpio)"
for grp in plugdev gpio; do
  getent group "$grp" >/dev/null || sudo groupadd --system "$grp"
  if id -nG "$RUN_USER" | tr ' ' '\n' | grep -qx "$grp"; then
    echo "    already in $grp"
  else
    sudo usermod -aG "$grp" "$RUN_USER"
    echo "    added to $grp (takes effect after reboot / re-login)"
  fi
done

# --------------------------------------------------------------------------- #
echo "==> 3. Checking the HackRF One udev rule (1d50:6089)"
UDEV_RULE=/etc/udev/rules.d/53-hackrf.rules
if grep -rqsi 'idProduct}=="6089"' /lib/udev/rules.d /usr/lib/udev/rules.d /etc/udev/rules.d 2>/dev/null; then
  grep -rlsi 'idProduct}=="6089"' /lib/udev/rules.d /usr/lib/udev/rules.d /etc/udev/rules.d 2>/dev/null \
    | sed 's/^/    rule found: /'
else
  echo "    no rule for 1d50:6089 found - installing $UDEV_RULE"
  echo 'ATTR{idVendor}=="1d50", ATTR{idProduct}=="6089", SYMLINK+="hackrf-one-%k", MODE="660", GROUP="plugdev"' \
    | sudo tee "$UDEV_RULE" >/dev/null
  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=1d50 || true
fi

# --------------------------------------------------------------------------- #
echo "==> 4. Creating virtualenv (uses the apt packages, incl. the lgpio pin factory)"
cd "$APP_DIR"
python3 -m venv --system-site-packages .venv
.venv/bin/python -c "import numpy, yaml, scapy, gpiozero, lgpio; print('    python deps OK')"
mkdir -p logs recordings

# --------------------------------------------------------------------------- #
ENV_FILE=/etc/drone-detector.env
if sudo test -f "$ENV_FILE"; then
  echo "==> 5. $ENV_FILE already exists - keeping the existing token"
else
  echo "==> 5. Creating dashboard access token in $ENV_FILE"
  TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
  ( umask 077; printf 'DRONE_DETECTOR_TOKEN=%s\n' "$TOKEN" | sudo tee "$ENV_FILE" >/dev/null )
  unset TOKEN
fi
sudo chown root:root "$ENV_FILE"
sudo chmod 600 "$ENV_FILE"

# --------------------------------------------------------------------------- #
echo "==> 6. Installing systemd service"
sed -e "s#@APP_DIR@#$APP_DIR#g" -e "s#@USER@#$RUN_USER#g" deploy/pi/drone-detector.service \
  | sudo tee /etc/systemd/system/drone-detector.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable drone-detector.service

# --------------------------------------------------------------------------- #
BOOT_DIR=/boot/firmware
[[ -f $BOOT_DIR/config.txt ]] || BOOT_DIR=/boot          # pre-Bookworm layout
CONFIG_TXT=$BOOT_DIR/config.txt
CMDLINE_TXT=$BOOT_DIR/cmdline.txt

if [[ $BOOT_TWEAKS == ask ]]; then
  if [[ -t 0 ]]; then
    echo
    echo "    Boot tweaks for $BOOT_DIR (recommended for the detector):"
    echo "      $CONFIG_TXT  += dtoverlay=disable-bt       (Pi Bluetooth off: no 2.4 GHz self-interference)"
    echo "      $CMDLINE_TXT += usbcore.autosuspend=-1    (never suspend the HackRF)"
    read -r -p "    Apply them now? [y/N] " reply || reply=""
    [[ $reply =~ ^[Yy] ]] && BOOT_TWEAKS=yes || BOOT_TWEAKS=no
  else
    BOOT_TWEAKS=no
    echo "==> 7. Boot tweaks skipped (no terminal to ask; rerun with --apply-boot-tweaks)"
  fi
fi

BOOT_NOTE=""
backup_once() {
  [[ -f "$1.drone-detector.bak" ]] || sudo cp -p "$1" "$1.drone-detector.bak"
}
if [[ $BOOT_TWEAKS == yes ]]; then
  echo "==> 7. Applying boot tweaks in $BOOT_DIR"
  if [[ ! -f $CONFIG_TXT || ! -f $CMDLINE_TXT ]]; then
    echo "    $CONFIG_TXT or $CMDLINE_TXT not found - is this a Raspberry Pi? Skipping." >&2
  else
    if grep -Eq '^[[:space:]]*dtoverlay=disable-bt([[:space:]]|$)' "$CONFIG_TXT"; then
      echo "    dtoverlay=disable-bt already present"
    else
      backup_once "$CONFIG_TXT"
      # [all] so the line is not swallowed by a model filter such as [cm4]/[cm5] above it.
      printf '\n[all]\n# drone-detector: Pi Bluetooth off (it transmits in the 2.4 GHz band being monitored)\ndtoverlay=disable-bt\n' \
        | sudo tee -a "$CONFIG_TXT" >/dev/null
      echo "    added dtoverlay=disable-bt"
      BOOT_NOTE=" and boot tweaks"
    fi
    # cmdline.txt must stay ONE line: append to the end of line 1.
    if head -n1 "$CMDLINE_TXT" | tr ' ' '\n' | grep -qx 'usbcore.autosuspend=-1'; then
      echo "    usbcore.autosuspend=-1 already present"
    else
      backup_once "$CMDLINE_TXT"
      sudo sed -i '1 s/[[:space:]]*$/ usbcore.autosuspend=-1/' "$CMDLINE_TXT"
      if [[ $(wc -l < "$CMDLINE_TXT") -gt 1 ]] && [[ -n $(sed -n '2,$p' "$CMDLINE_TXT" | tr -d '[:space:]') ]]; then
        echo "    WARNING: $CMDLINE_TXT has more than one non-empty line - check it before rebooting" >&2
      fi
      echo "    added usbcore.autosuspend=-1"
      BOOT_NOTE=" and boot tweaks"
    fi
    sudo systemctl disable --now hciuart.service 2>/dev/null || true
  fi
elif [[ $BOOT_TWEAKS == no ]]; then
  echo "==> 7. Boot tweaks not applied (rerun with --apply-boot-tweaks to add them)"
fi

# --------------------------------------------------------------------------- #
echo "==> Checking for the HackRF"
if hackrf_info 2>/dev/null | grep -q "Found HackRF"; then
  hackrf_info | grep -E "Found HackRF|Serial number|Firmware Version" || true
else
  echo "    HackRF not found yet - plug it into a BLACK USB 2.0 port (see docs/HARDWARE_PI.md) and run: hackrf_info"
fi

cat <<EOF

Done.  Reboot once so the group changes${BOOT_NOTE} take effect:
    sudo reboot
After the reboot the detector starts by itself.  Then follow the Site Bring-Up
Checklist in docs/HARDWARE_PI.md.  Useful commands:
    systemctl status drone-detector       # is it running?
    journalctl -u drone-detector -f       # live log
    sudo systemctl restart drone-detector # after changing config/*.yaml
    sudo systemctl edit --full drone-detector   # switch to the site-test ExecStart line
Dashboard: http://$(hostname -I 2>/dev/null | awk '{print $1}'):8080
One fixed link that works from anywhere:  sudo bash deploy/pi/enable_remote_dashboard.sh
Access token for the control buttons:  sudo cat $ENV_FILE
EOF
