#!/usr/bin/env bash
# One-time setup so the detector uses a USB Wi-Fi adapter for drone sniffing
# while the Pi's built-in Wi-Fi keeps the network connection - at every boot,
# with no input.  Run once with sudo, then reboot:
#
#     sudo bash deploy/pi/enable_wifi_monitor.sh
#     sudo reboot
#
# What it does (all reversible: delete the three files listed below):
#   1. /etc/systemd/network/10-drone-wifimon.link
#        names the USB adapter "wlanmon" by its MAC, so it can never swap
#        names with the built-in wlan0 at boot
#   2. /etc/NetworkManager/conf.d/90-drone-wifimon.conf
#        NetworkManager never uses the USB adapter, so the network always
#        comes up on the built-in Wi-Fi
#   3. /etc/systemd/system/drone-detector.service.d/10-root-for-wifi.conf
#        runs the service as root (packet sniffing and monitor mode need it)
# Then set in config/pi.yaml:  wifi: {enabled: true, interface: wlanmon}
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

# Find exactly one USB wireless adapter (built-in Wi-Fi is not on USB).
usb_macs=()
for dev in /sys/class/net/*; do
  [[ -e $dev/phy80211 ]] || continue
  if readlink -f "$dev/device" | grep -q '/usb'; then
    usb_macs+=("$(cat "$dev/address")|$(basename "$dev")")
  fi
done
if [[ ${#usb_macs[@]} -ne 1 ]]; then
  echo "Expected exactly one USB Wi-Fi adapter, found ${#usb_macs[@]}: ${usb_macs[*]:-none}" >&2
  echo "Plug in only the monitor adapter and run again." >&2
  exit 1
fi
MAC=${usb_macs[0]%%|*}
NOW=${usb_macs[0]##*|}
echo "==> USB Wi-Fi adapter: $NOW ($MAC)"

echo "==> 1. Fixed name 'wlanmon' for it"
cat > /etc/systemd/network/10-drone-wifimon.link <<EOF
# drone-detector: the USB monitor adapter is always called wlanmon
[Match]
MACAddress=$MAC

[Link]
Name=wlanmon
EOF

echo "==> 2. NetworkManager leaves it alone (network stays on built-in Wi-Fi)"
mkdir -p /etc/NetworkManager/conf.d
cat > /etc/NetworkManager/conf.d/90-drone-wifimon.conf <<EOF
# drone-detector: the USB adapter is for monitor-mode sniffing only
[keyfile]
unmanaged-devices=mac:$MAC
EOF

echo "==> 3. Detector service runs as root (needed for Wi-Fi sniffing)"
mkdir -p /etc/systemd/system/drone-detector.service.d
cat > /etc/systemd/system/drone-detector.service.d/10-root-for-wifi.conf <<'EOF'
# drone-detector: monitor mode + raw 802.11 capture need root
[Service]
User=root
EOF

systemctl daemon-reload
systemctl enable drone-detector.service >/dev/null
echo
echo "Done. Make sure config/pi.yaml has:"
echo "    wifi:"
echo "      enabled: true"
echo "      interface: wlanmon"
echo "Then reboot:  sudo reboot"
echo "After boot the detector starts by itself with the HackRF (when plugged in) and Wi-Fi."
