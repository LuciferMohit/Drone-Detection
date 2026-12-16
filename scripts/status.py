#!/usr/bin/env python3
"""Print the detector's live status in a terminal (e.g. a remote shell on the Pi).

    python3 scripts/status.py             # one snapshot
    python3 scripts/status.py --watch     # refresh every 2 s until Ctrl+C
    python3 scripts/status.py --url http://192.168.1.50:8080

Reads the dashboard's open ``/api/status`` endpoint, so it needs no token and
no root.  Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime


def fetch(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/api/status", timeout=5) as r:
        return json.load(r)


def render(s: dict) -> str:
    out = [f"{s.get('clock', '?')}   STATE: {s['state']}"
           f"{'   (buzzer muted)' if s.get('muted') else ''}"]
    h = s.get("health") or {}
    rf = " ".join(f"{k}GHz:{v}" for k, v in (s.get("rf_frames") or {}).items()) or "off"
    out.append(f"  RF sweeps {rf} | {h.get('rf_fps', '-')} sweeps/s | last sweep "
               f"{h.get('seconds_since_last_sweep', '-')} s ago | band revisit {h.get('band_revisit_s', '-')} s")
    for x in s.get("sensors") or []:
        if x.get("source") == "wifi-live":
            out.append(f"  Wi-Fi {x.get('interface')} ch {x.get('channel')} | {x.get('captured')} frames | "
                       f"{'sniffing' if x.get('ready') else 'NOT READY'} | last frame {x.get('quiet_s')} s ago"
                       f" | dropped {x.get('dropped')}")
    cal = s.get("calibration") or {}
    if any(v < 1 for v in cal.values()):
        out.append("  calibrating: " + " ".join(f"{k}:{int(v * 100)}%" for k, v in cal.items()))
    out.append(f"  CPU {h.get('cpu_temp', 'N/A')} | disk free {h.get('disk_free_mb', '-')} MB")
    rec = s.get("recording")
    if rec:
        out.append(f"  recording: {'ON  ' + str(rec.get('file')) if rec.get('recording') else 'off'} | "
                   f"{rec.get('total_mb')} / {rec.get('max_total_mb')} MB"
                   f"{' | Wi-Fi frames ' + str(rec['wifi_frames']) if rec.get('wifi_frames') is not None else ''}")
    for e in s.get("errors") or []:
        out.append(f"  ! {e}")
    dets = s.get("detections") or []
    out.append(f"  active detections: {len(dets)}")
    for d in dets:
        tag = "friendly" if (d.get("details") or {}).get("friendly") else (d.get("details") or {}).get("indicator", "")
        out.append(f"    [{d['source']}] {d['type']} @ {d['freq']} | {d.get('rssi_dbm')} dB | "
                   f"{d['age_s']} s ago | {d['count']} hits | {tag}")
    hist = (s.get("history") or [])[:8]
    if hist:
        out.append("  recent events:")
        for e in hist:
            out.append(f"    {datetime.fromtimestamp(e['t']):%H:%M:%S} {e['event']:<8} [{e['source']}] "
                       f"{e['type']} @ {e['freq']}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--watch", action="store_true", help="refresh every 2 s")
    args = ap.parse_args()
    while True:
        try:
            text = render(fetch(args.url))
        except Exception as exc:  # noqa: BLE001
            text = f"cannot reach the detector at {args.url}: {exc}\n  (is it running?  systemctl status drone-detector)"
            if not args.watch:
                print(text)
                return 1
        if args.watch:
            print("\033[2J\033[H" + text, flush=True)
            try:
                time.sleep(2)
            except KeyboardInterrupt:
                return 0
        else:
            print(text)
            return 0


if __name__ == "__main__":
    sys.exit(main())
