#!/usr/bin/env bash
# Switch the detector service between its profiles and restart it:
#
#     sudo bash deploy/pi/use_profile.sh site     # field site: hoppers + analog FPV = RED, recording on
#     sudo bash deploy/pi/use_profile.sh home     # normal: hoppers = amber, recording off
#     bash deploy/pi/use_profile.sh               # show which profile is active
#
# It only writes (or removes) one systemd drop-in,
#   /etc/systemd/system/drone-detector.service.d/20-profile.conf
# so the installed service file and the root/Wi-Fi drop-in are left alone.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DROPIN_DIR=/etc/systemd/system/drone-detector.service.d
DROPIN=$DROPIN_DIR/20-profile.conf

if [[ $# -eq 0 ]]; then
  if [[ -f $DROPIN ]]; then echo "active profile: site"; else echo "active profile: home"; fi
  systemctl is-active drone-detector || true
  exit 0
fi
if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0 $*" >&2
  exit 1
fi

case "$1" in
  site)
    [[ -f $APP_DIR/config/site.yaml ]] || { echo "missing $APP_DIR/config/site.yaml" >&2; exit 1; }
    mkdir -p "$DROPIN_DIR"
    cat > "$DROPIN" <<CONF
# drone-detector: field-site profile (written by deploy/pi/use_profile.sh)
[Service]
ExecStart=
ExecStart=$APP_DIR/.venv/bin/python -u main.py --overlay config/pi.yaml --overlay config/site.yaml
CONF
    ;;
  home)
    rm -f "$DROPIN"
    ;;
  *)
    echo "usage: sudo bash $0 site|home" >&2
    exit 2
    ;;
esac

systemctl daemon-reload
systemctl restart drone-detector
sleep 3
echo "profile: $1"
systemctl is-active drone-detector
journalctl -u drone-detector -n 8 --no-pager || true
