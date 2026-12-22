#!/usr/bin/env bash
# One fixed dashboard link that works from anywhere, on any Wi-Fi, hotspot,
# phone tethering or Ethernet the Pi is connected to.  Run once:
#
#     sudo bash deploy/pi/enable_remote_dashboard.sh
#     bash deploy/pi/enable_remote_dashboard.sh --show     # print the link again
#
# It installs Tailscale (a private network between your own devices) and signs this
# Pi in: open the login link it prints in any browser.  After that the Pi has one name
# and one address that never change, whatever network it is on.  The link opens only on
# devices signed in to the same Tailscale account; nothing is put on the public internet.
#
# Safe to run again.  The detector does not depend on it.  Undo:
#     sudo tailscale logout && sudo apt-get remove tailscale
set -euo pipefail

PORT=8080

field() {   # field state|name  -> from "tailscale status --json"
  tailscale status --json 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    d = {}
me = d.get("Self") or {}
print({"state": d.get("BackendState") or "", "name": (me.get("DNSName") or "").rstrip(".")}[sys.argv[1]])' "$1" || true
}

show_link() {
  local ip name code
  ip=$(tailscale ip -4 2>/dev/null | head -n1 || true)
  name=$(field name)
  echo
  echo "Dashboard link (never changes, works from anywhere):"
  [[ -n $name ]] && echo "    http://$name:$PORT"
  [[ -n $ip ]] && echo "    http://$ip:$PORT        (use this one if the name does not open)"
  echo "On the same Wi-Fi, without Tailscale:"
  echo "    http://$(hostname).local:$PORT"
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "http://${ip:-127.0.0.1}:$PORT/" || true)
  if [[ $code == 200 ]]; then
    echo "Check: the dashboard answers on this address."
  else
    echo "Check: the dashboard does NOT answer yet - is the detector running?  systemctl status drone-detector" >&2
  fi
}

case "${1:-}" in
  "") ;;
  --show)
    if ! command -v tailscale >/dev/null || [[ $(field state) != Running ]]; then
      echo "Not set up yet: sudo bash $0" >&2
      exit 1
    fi
    show_link
    exit 0 ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac

if [[ $EUID -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

if command -v tailscale >/dev/null; then
  echo "==> 1. Tailscale is already installed"
else
  echo "==> 1. Installing Tailscale from its own package source"
  . /etc/os-release
  base="https://pkgs.tailscale.com/stable/$ID/$VERSION_CODENAME"
  mkdir -p --mode=0755 /usr/share/keyrings
  curl -fsSL "$base.noarmor.gpg" -o /usr/share/keyrings/tailscale-archive-keyring.gpg
  curl -fsSL "$base.tailscale-keyring.list" -o /etc/apt/sources.list.d/tailscale.list
  apt-get update
  apt-get install -y tailscale
fi
systemctl enable --now tailscaled      # starts at every boot

if [[ $(field state) == Running ]]; then
  echo "==> 2. This Pi is already signed in"
else
  echo "==> 2. Sign this Pi in: open the link below in any browser and log in"
  # --accept-dns=false: the Pi keeps the name servers of whatever network it is on.
  tailscale up --accept-dns=false
fi

show_link
cat <<'EOM'

Two things left, once:
  - On each phone or laptop that should open the link: install the Tailscale app and
    sign in with the SAME account.
  - https://login.tailscale.com/admin/machines -> this Pi -> "..." -> Disable key expiry.
    Otherwise the link stops working after 180 days, until you sign the Pi in again.
EOM
