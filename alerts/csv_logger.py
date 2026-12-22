"""Daily CSV log of detections (``logs/detections_YYYY-MM-DD.csv``), as in Prototype 1.

One row when a detection starts (DETECTED) and one when it expires (LOST).
When running under sudo the files are chowned back to the desktop user.

Retention: whenever a new day's file is started (and on the first write after
launch), files older than ``max_days`` are deleted, then the oldest are deleted
until all ``detections_*.csv`` fit in ``max_total_mb``.  Today's file is never
deleted.  ``None``/0 disables either limit.
"""

from __future__ import annotations

import csv
import os
import re
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from core.models import DetectionEvent

LOG_RE = re.compile(r"^detections_(\d{4})-(\d{2})-(\d{2})\.csv$")
MB = 1024 * 1024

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
    def __init__(self, directory: str, max_days: Optional[float] = 30,
                 max_total_mb: Optional[float] = 256):
        self.dir = Path(directory)
        self.max_days = max_days or None
        self.max_total_bytes = int(max_total_mb * MB) if max_total_mb else None
        self._lock = threading.Lock()
        self._pruned_for: Optional[Path] = None
        self.deleted: list[str] = []

    def _path(self) -> Path:
        return self.dir / f"detections_{datetime.now():%Y-%m-%d}.csv"

    def prune(self, keep: Path, today: Optional[date] = None) -> list[str]:
        """Apply retention to ``detections_*.csv`` in the log directory; ``keep`` is never deleted."""
        today = today or datetime.now().date()
        logs: list[tuple[date, Path]] = []
        for p in self.dir.glob("detections_*.csv"):
            m = LOG_RE.match(p.name)
            if not m:
                continue
            try:
                logs.append((date(int(m[1]), int(m[2]), int(m[3])), p))
            except ValueError:
                continue
        logs.sort()
        removed: list[str] = []

        def drop(p: Path) -> bool:
            try:
                p.unlink()
            except OSError:
                return False
            removed.append(p.name)
            return True

        if self.max_days:
            cutoff = today - timedelta(days=float(self.max_days))
            for d, p in list(logs):
                if d < cutoff and p != keep and drop(p):
                    logs.remove((d, p))
        if self.max_total_bytes:
            sizes = {p: p.stat().st_size for _, p in logs if p.exists()}
            total = sum(sizes.values())
            for _, p in logs:
                if total <= self.max_total_bytes:
                    break
                if p != keep and p in sizes and drop(p):
                    total -= sizes[p]
        if removed:
            self.deleted.extend(removed)
            print(f"[log] retention: deleted {', '.join(removed)}", flush=True)
        return removed

    def __call__(self, kind: str, ev: DetectionEvent) -> None:
        d = ev.details
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": kind.upper(),          # DETECTED, CONFIRMED (amber -> red) or LOST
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
                if path != self._pruned_for:      # daily rollover (or first write since launch)
                    self._pruned_for = path
                    self.prune(keep=path)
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
