"""Health telemetry for the field unit: RF sweep liveness, CPU temperature, free disk.

Read-only OS facts (``/sys`` thermal zone, ``shutil.disk_usage``) - no hardware
drivers are imported, so this stays inside ``core/``.  Everything degrades to
``None`` / "N/A" on machines that lack a source (e.g. no thermal zone).

    rf_fps                 sweeps/s over the last ``fps_window_s`` seconds
    seconds_since_last_sweep
    rf_stale               no sweep for > ``stale_after_s`` while the RF sensor runs
    cpu_temp_c             /sys/class/thermal/thermal_zone0/temp (millidegrees)
    disk_free_mb / pct     partition holding the log directory
    band_revisit_s         longest gap between two sweeps of the SAME band over the
                           last ``revisit_window_s`` (the HackRF dwells on one band at
                           a time); warns if it reaches ``rf_hold_s``, because then a
                           valid detection can expire while the other band is scanned
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

THERMAL_ZONE = "/sys/class/thermal/thermal_zone0/temp"


def read_cpu_temp_c(path: str = THERMAL_ZONE) -> Optional[float]:
    try:
        with open(path) as fh:
            raw = fh.read().strip()
        v = float(raw)
    except (OSError, ValueError):
        return None
    return round(v / 1000.0 if v > 1000 else v, 1)   # sysfs reports millidegrees


def disk_free(path: str) -> Optional[tuple[float, float]]:
    """``(free_mb, free_pct)`` of the partition holding ``path`` (or its nearest existing parent)."""
    p = os.path.abspath(path)
    while not os.path.exists(p) and os.path.dirname(p) != p:
        p = os.path.dirname(p)
    try:
        u = shutil.disk_usage(p)
    except OSError:
        return None
    return round(u.free / 1024 / 1024, 1), round(100.0 * u.free / u.total, 1) if u.total else 0.0


class HealthMonitor:
    def __init__(self, disk_path: str, stale_after_s: float = 10.0, min_free_mb: float = 500.0,
                 hot_c: float = 80.0, fps_window_s: float = 5.0, thermal_path: str = THERMAL_ZONE,
                 clock: Callable[[], float] = time.monotonic, rf_hold_s: Optional[float] = None,
                 revisit_window_s: float = 60.0):
        self.disk_path = disk_path
        self.stale_after_s = stale_after_s
        self.min_free_mb = min_free_mb
        self.hot_c = hot_c
        self.fps_window_s = fps_window_s
        self.thermal_path = thermal_path
        self.clock = clock
        self.rf_hold_s = rf_hold_s
        self.revisit_window_s = revisit_window_s
        self._band_last: dict[str, float] = {}
        self._gaps: deque[tuple[float, float]] = deque()      # (time, revisit gap)
        self._lock = threading.Lock()
        self._frames: deque[float] = deque()
        self._last_frame: Optional[float] = None
        self._rf_started: Optional[float] = None
        self.total_frames = 0

    # ---- inputs (called by the app) ----------------------------------- #
    def rf_started(self) -> None:
        with self._lock:
            self._rf_started = self.clock()
            self._frames.clear()
            self._last_frame = None
            self._band_last.clear()
            self._gaps.clear()

    def rf_stopped(self) -> None:
        with self._lock:
            self._rf_started = None

    def note_frame(self, band: Optional[str] = None) -> None:
        with self._lock:
            now = self.clock()
            if band is not None:
                prev = self._band_last.get(band)
                # A gap longer than the stale limit is an outage, not a band revisit.
                if prev is not None and now - prev <= self.stale_after_s:
                    self._gaps.append((now, now - prev))
                self._band_last[band] = now
            self._last_frame = now
            self._frames.append(now)
            self.total_frames += 1
            self._trim(now)

    def _trim(self, now: float) -> None:
        while self._frames and self._frames[0] < now - self.fps_window_s:
            self._frames.popleft()
        while self._gaps and self._gaps[0][0] < now - self.revisit_window_s:
            self._gaps.popleft()

    def rf_stale(self) -> bool:
        """Cheap liveness check for the engine (no disk / thermal reads)."""
        with self._lock:
            if self._rf_started is None:
                return False
            ref = self._last_frame if self._last_frame is not None else self._rf_started
            return self.clock() - ref > self.stale_after_s

    # ---- output ------------------------------------------------------- #
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self.clock()
            self._trim(now)
            running = self._rf_started is not None
            since = None if self._last_frame is None else round(now - self._last_frame, 1)
            if running:
                window = min(self.fps_window_s, max(1e-6, now - self._rf_started))
                fps = round(len(self._frames) / window, 1)
                # Stale if the last sweep is too old - or none has arrived since the sensor started.
                ref = self._last_frame if self._last_frame is not None else self._rf_started
                stale = now - ref > self.stale_after_s
            else:
                fps, stale = None, False
            revisit = round(max(g for _, g in self._gaps), 2) if self._gaps else None
        temp = read_cpu_temp_c(self.thermal_path)
        disk = disk_free(self.disk_path)
        warnings = []
        if stale:
            warnings.append(f"RF STALE: no HackRF sweep for {since if since is not None else 'more than ' + str(int(self.stale_after_s))} s")
        if disk is not None and disk[0] < self.min_free_mb:
            warnings.append(f"Low disk: {disk[0]:.0f} MB free")
        if revisit is not None and self.rf_hold_s is not None and revisit >= self.rf_hold_s:
            warnings.append(f"RF band revisit {revisit:.1f} s >= rf_hold_s {self.rf_hold_s:.1f} s: "
                            "detections may expire while the other band is scanned - "
                            "raise engine.rf_hold_s or lower rf.sweeps_per_band")
        if temp is not None and temp >= self.hot_c:
            warnings.append(f"CPU hot: {temp:.1f} °C (Pi throttles at 80 °C)")
        return {
            "rf_running": running,
            "rf_fps": fps,
            "seconds_since_last_sweep": since,
            "rf_stale": stale,
            "band_revisit_s": revisit,
            "cpu_temp_c": temp,
            "cpu_temp": "N/A" if temp is None else f"{temp:.1f} °C",
            "disk_path": self.disk_path,
            "disk_free_mb": None if disk is None else disk[0],
            "disk_free_pct": None if disk is None else disk[1],
            "disk_low": disk is not None and disk[0] < self.min_free_mb,
            "warnings": warnings,
        }
