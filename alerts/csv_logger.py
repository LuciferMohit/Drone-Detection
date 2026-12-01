"""Daily CSV log of detections (``logs/detections_YYYY-MM-DD.csv``), as in Prototype 1.

One row when a detection starts (DETECTED) and one when it expires (LOST).
When running under sudo the files are chowned back to the desktop user.
"""

from __future__ import annotations

import csv
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from core.models import DetectionEvent

FIELDS = ["timestamp", "event", "source", "type", "freq", "rssi_dbm", "first_seen", "last_seen",
          "hits", "mac", "ssid", "vendor", "vectors", "band", "details"]


def _owner() -> tuple[int, int] | None:
    for var in ("SUDO_UID", "PKEXEC_UID"):
        if os.environ.get(var):
            uid = int(os.environ[var])
            gid = int(os.environ.get("SUDO_GID", uid))
            return uid, gid
    return None


class CSVDetectionLogger:
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self._lock = threading.Lock()

    def _path(self) -> Path:
        return self.dir / f"detections_{datetime.now():%Y-%m-%d}.csv"

    def __call__(self, kind: str, ev: DetectionEvent) -> None:
        d = ev.details
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "DETECTED" if kind == "detected" else "LOST",
            "source": ev.source, "type": ev.type, "freq": ev.freq_label,
            "rssi_dbm": "" if ev.rssi_dbm is None else round(float(ev.rssi_dbm), 1),
            "first_seen": datetime.fromtimestamp(ev.first_seen, timezone.utc).isoformat(),
            "last_seen": datetime.fromtimestamp(ev.last_seen, timezone.utc).isoformat(),
            "hits": ev.count, "mac": d.get("mac", ""), "ssid": d.get("ssid") or "",
            "vendor": d.get("vendor") or "", "vectors": "+".join(d.get("vectors", []) or []),
            "band": d.get("band", ""),
            "details": {k: v for k, v in d.items()
                        if k not in ("mac", "ssid", "vendor", "vectors", "band")},
        }
        with self._lock:
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                path = self._path()
                new = not path.exists() or path.stat().st_size == 0
                with path.open("a", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                owner = _owner()
                if new and owner:
                    for p in (self.dir, path):
                        try:
                            os.chown(p, *owner)
                        except OSError:
                            pass
            except OSError as exc:
                print(f"[log] cannot write detection log: {exc}", flush=True)
