#!/usr/bin/env bash
# Switch the detector service between its profiles and restart it:
#
#     sudo bash deploy/pi/use_profile.sh site     # field site: hoppers + analog FPV = RED, recording on
#     sudo bash deploy/pi/use_profile.sh site5g   # test: HackRF on 5.1 + 5.8 GHz only, Wi-Fi adapter on 2.4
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
  if [[ ! -f $DROPIN ]]; then echo "active profile: home"
  elif grep -q site5g.yaml "$DROPIN"; then echo "active profile: site5g"
  else echo "active profile: site"; fi
  systemctl is-active drone-detector || true
  exit 0
fi
if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0 $*" >&2
  exit 1
fi

case "$1" in
  site|site5g)
    PROFILE_YAML=config/$1.yaml
    [[ -f $APP_DIR/$PROFILE_YAML ]] || { echo "missing $APP_DIR/$PROFILE_YAML" >&2; exit 1; }
    mkdir -p "$DROPIN_DIR"
    cat > "$DROPIN" <<CONF
# drone-detector: field-site profile $1 (written by deploy/pi/use_profile.sh)
[Service]
ExecStart=
ExecStart=$APP_DIR/.venv/bin/python -u main.py --overlay config/pi.yaml --overlay $PROFILE_YAML
CONF
    ;;
  home)
    rm -f "$DROPIN"
    ;;
  *)
    echo "usage: sudo bash $0 site|site5g|home" >&2
    exit 2
    ;;
esac

systemctl daemon-reload
systemctl restart drone-detector
sleep 3
echo "profile: $1"
systemctl is-active drone-detector
journalctl -u drone-detector -n 8 --no-pager || true
