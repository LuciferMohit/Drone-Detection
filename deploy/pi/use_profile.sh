#!/usr/bin/env bash
# Switch the detector service between its profiles and restart it:
#
#     sudo bash deploy/pi/use_profile.sh site     # field site: hoppers + analog FPV = RED, recording on
#     sudo bash deploy/pi/use_profile.sh site5g   # test: HackRF on 5.1 + 5.8 GHz only, Wi-Fi adapter on 2.4
#     sudo bash deploy/pi/use_profile.sh clean    # open field: 2.4 + 5.8 GHz, quickest detection (= site3)
#     sudo bash deploy/pi/use_profile.sh crowded  # near phones / Wi-Fi: same bands, a signal must last longer before the buzzer
#     sudo bash deploy/pi/use_profile.sh home     # normal: hoppers = amber, recording off
#     sudo bash deploy/pi/use_profile.sh site combined   # any profile + one never-stopping sweep over all its bands
#     sudo bash deploy/pi/use_profile.sh site integrate  # any profile + combined sweep + long-FFT receiver (config/integrate.yaml)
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
  elif grep -q crowded.yaml "$DROPIN"; then echo "active profile: crowded"
  elif grep -q site3.yaml "$DROPIN"; then echo "active profile: clean (site3)"
  elif grep -q site5g.yaml "$DROPIN"; then echo "active profile: site5g"
  elif grep -q site.yaml "$DROPIN"; then echo "active profile: site"
  else echo "active profile: home"; fi
  [[ -f $DROPIN ]] && grep -q site3.yaml "$DROPIN" && ! grep -q integrate.yaml "$DROPIN" && echo "sweep mode: combined (built into clean / crowded)"
  [[ -f $DROPIN ]] && grep -q combined.yaml "$DROPIN" && echo "sweep mode: combined"
  [[ -f $DROPIN ]] && grep -q integrate.yaml "$DROPIN" && echo "sweep mode: combined, integrate (long FFT)"
  systemctl is-active drone-detector || true
  exit 0
fi
if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0 $*" >&2
  exit 1
fi

EXTRA=""
case "${2:-}" in
  "") ;;
  combined) EXTRA=" --overlay config/combined.yaml" ;;
  integrate) EXTRA=" --overlay config/integrate.yaml" ;;
  *) echo "usage: sudo bash $0 clean|crowded|site|site5g|home [combined|integrate]" >&2; exit 2 ;;
esac

NAME=$1
[[ $NAME == clean ]] && NAME=site3
case "$NAME" in
  site|site5g|site3|crowded|home)
    if [[ $NAME == home && -z $EXTRA ]]; then
      rm -f "$DROPIN"
    else
      OVERLAYS=" --overlay config/pi.yaml"
      [[ $NAME == crowded ]] && OVERLAYS+=" --overlay config/site3.yaml"      # crowded stacks on it
      [[ $NAME != home ]] && OVERLAYS+=" --overlay config/$NAME.yaml"
      [[ $NAME == home || -f $APP_DIR/config/$NAME.yaml ]] || { echo "missing $APP_DIR/config/$NAME.yaml" >&2; exit 1; }
      mkdir -p "$DROPIN_DIR"
      cat > "$DROPIN" <<CONF
# drone-detector: profile $1${2:+ ($2 sweep)} (written by deploy/pi/use_profile.sh)
[Service]
ExecStart=
ExecStart=$APP_DIR/.venv/bin/python -u main.py$OVERLAYS$EXTRA
CONF
    fi
    ;;
  *)
    echo "usage: sudo bash $0 clean|crowded|site|site5g|home [combined|integrate]" >&2
    exit 2
    ;;
esac

systemctl daemon-reload
systemctl restart drone-detector
sleep 3
echo "profile: $1${2:+ + $2 sweep}"
systemctl is-active drone-detector
journalctl -u drone-detector -n 8 --no-pager || true
