"""Detector engine: fuses RF + Wi-Fi classifier output into vicinity alerts.

The engine is source-agnostic and clock-agnostic: every input carries its own
timestamp, so tests can drive it with simulated time while the live app drives
it with wall-clock time.  It is thread-safe (RF and Wi-Fi sources feed it from
separate threads).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Protocol

from core.models import BandConfig, DetectionEvent, RFDetection, SweepFrame, WiFiHit
from core.rf_classifier import RFClassifier
from core.wifi_classifier import WiFiClassifier

STATE_STOPPED = "STOPPED"
STATE_CALIBRATING = "CALIBRATING"
STATE_CLEAR = "CLEAR (SCANNING)"
STATE_ALERT = "DRONE IN VICINITY!"
STATE_OFFLINE = "SENSORS OFFLINE"


class AlertSinkLike(Protocol):
    def on_detection(self, event: DetectionEvent) -> None: ...
    def on_clear(self) -> None: ...


class DetectionFilter(Protocol):
    """Hook for future friendly-drone whitelisting (Phase 2).

    Return False to suppress an event (e.g. its MAC / Remote ID is enrolled in
    ``whitelist.json``).  Not implemented in Phase 1.
    """

    def allow(self, event: DetectionEvent) -> bool: ...


class DetectorEngine:
    def __init__(
        self,
        bands: list[BandConfig],
        rf_params: Optional[dict[str, Any]] = None,
        wifi_params: Optional[dict[str, Any]] = None,
        rf_hold_s: float = 5.0,
        wifi_hold_s: float = 20.0,
        rf_enabled: bool = True,
        wifi_enabled: bool = True,
    ):
        self.rf = RFClassifier(bands, rf_params)
        wifi_params = wifi_params or {}
        self.wifi = WiFiClassifier(
            extra_ouis=wifi_params.get("extra_ouis"),
            extra_ssid_prefixes=wifi_params.get("extra_ssid_prefixes"),
        )
        self.rf_hold_s = rf_hold_s
        self.wifi_hold_s = wifi_hold_s
        self.rf_enabled = rf_enabled
        self.wifi_enabled = wifi_enabled

        self.sinks: list[AlertSinkLike] = []
        self.filters: list[DetectionFilter] = []   # whitelist hook (Phase 2)
        self.listeners: list[Callable[[str, DetectionEvent], None]] = []

        self._lock = threading.RLock()
        self.active: dict[str, DetectionEvent] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=100)
        self.running = False
        self._alerting = False
        self._last_ts: float = 0.0
        self.wifi_packets = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        with self._lock:
            self.rf.reset()
            self.active.clear()
            self._alerting = False

    def start(self) -> None:
        with self._lock:
            self.reset()
            self.running = True

    def stop(self) -> None:
        with self._lock:
            self.running = False
            was = self._alerting
            self.active.clear()
            self._alerting = False
        if was:
            for s in self.sinks:
                s.on_clear()

    # ------------------------------------------------------------------ #
    # Inputs
    # ------------------------------------------------------------------ #
    def process_sweep(self, frame: SweepFrame) -> list[DetectionEvent]:
        with self._lock:
            dets = self.rf.process(frame)
            events = [self._upsert(self._rf_to_event(d)) for d in dets]
            self._tick_locked(frame.timestamp)
            return [e for e in events if e is not None]

    def process_wifi(self, pkt, ts: Optional[float] = None) -> Optional[DetectionEvent]:
        with self._lock:
            self.wifi_packets += 1
            hit = self.wifi.classify(pkt, ts)
            now = ts if ts is not None else float(getattr(pkt, "time", time.time()))
            ev = self._upsert(self._wifi_to_event(hit)) if hit else None
            self._tick_locked(now)
            return ev

    def tick(self, now: Optional[float] = None) -> None:
        with self._lock:
            self._tick_locked(time.time() if now is None else now)

    # ------------------------------------------------------------------ #
    # Conversions
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rf_to_event(d: RFDetection) -> DetectionEvent:
        if d.kind == "FHSS":
            lo, hi = d.details.get("span_mhz", [d.center_mhz, d.center_mhz])
            key = f"RF:FHSS:{d.band}"
            typ = "FHSS control link"
            label = f"{lo:.0f}-{hi:.0f} MHz ({d.details.get('distinct_hops')} hops)"
        else:
            # Bucket by 5 MHz so a single VTX keeps one key.
            key = f"RF:VTX:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = "5.8 GHz wideband VTX/downlink" if d.band.startswith("5") else "Wideband downlink"
            label = f"{d.center_mhz:.0f} MHz ({d.bandwidth_mhz:.0f} MHz wide)"
        return DetectionEvent(
            key=key, source="RF", type=typ, freq_label=label, rssi_dbm=d.peak_dbm,
            first_seen=d.timestamp, last_seen=d.timestamp,
            details={"band": d.band, **d.details},
        )

    @staticmethod
    def _wifi_to_event(h: WiFiHit) -> DetectionEvent:
        ident = h.ssid or (h.remote_id or {}).get("uas_id") or h.mac
        typ = f"{h.vendor or 'Wi-Fi drone'} · {ident} [{'+'.join(h.vectors)}]"
        details: dict[str, Any] = {"mac": h.mac, "vendor": h.vendor, "ssid": h.ssid,
                                   "frame": h.frame_type, "vectors": h.vectors,
                                   "context": h.context}
        if h.remote_id:
            details["remote_id"] = {k: v for k, v in h.remote_id.items() if k != "messages"}
        return DetectionEvent(
            key=f"WIFI:{h.mac}", source="Wi-Fi", type=typ,
            freq_label=f"ch {h.channel}" if h.channel else "?",
            rssi_dbm=h.rssi_dbm, first_seen=h.timestamp, last_seen=h.timestamp,
            details=details,
        )

    # ------------------------------------------------------------------ #
    # State machine
    # ------------------------------------------------------------------ #
    def _upsert(self, ev: DetectionEvent) -> Optional[DetectionEvent]:
        if not self.running:
            return None
        for f in self.filters:
            if not f.allow(ev):
                return None
        cur = self.active.get(ev.key)
        if cur is not None:
            cur.last_seen = max(cur.last_seen, ev.last_seen)
            cur.count += 1
            cur.rssi_dbm = ev.rssi_dbm if ev.rssi_dbm is not None else cur.rssi_dbm
            cur.freq_label = ev.freq_label
            cur.type = ev.type
            cur.details.update(ev.details)
            return cur
        self.active[ev.key] = ev
        self._alerting = True
        self.history.appendleft({"t": ev.first_seen, "event": "DETECTED", **ev.to_dict(ev.first_seen)})
        for s in self.sinks:
            try:
                s.on_detection(ev)
            except Exception as exc:  # noqa: BLE001 - a broken sink must not stop detection
                print(f"[engine] alert sink error: {exc}")
        for cb in self.listeners:
            cb("detected", ev)
        return ev

    def _tick_locked(self, now: float) -> None:
        self._last_ts = max(self._last_ts, now)
        now = self._last_ts
        expired = []
        for k, ev in self.active.items():
            hold = self.rf_hold_s if ev.source == "RF" else self.wifi_hold_s
            if now - ev.last_seen > hold:
                expired.append(k)
        for k in expired:
            ev = self.active.pop(k)
            self.history.appendleft({"t": now, "event": "LOST", **ev.to_dict(now)})
            for cb in self.listeners:
                cb("lost", ev)
        if self._alerting and not self.active:
            self._alerting = False
            for s in self.sinks:
                try:
                    s.on_clear()
                except Exception as exc:  # noqa: BLE001
                    print(f"[engine] alert sink error: {exc}")

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> str:
        with self._lock:
            if not self.running:
                return STATE_STOPPED
            if self.active:
                return STATE_ALERT
            if not self.rf_enabled and not self.wifi_enabled:
                return STATE_OFFLINE  # never claim "clear" with no working sensor
            if self.rf_enabled and not self.rf.calibrated:
                return STATE_CALIBRATING
            return STATE_CLEAR

    def snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        with self._lock:
            now = time.time() if now is None else now
            return {
                "state": self.state,
                "running": self.running,
                "detections": [e.to_dict(now) for e in sorted(
                    self.active.values(), key=lambda e: e.last_seen, reverse=True)],
                "calibration": self.rf.calibration_status() if self.rf_enabled else {},
                "rf_frames": self.rf.frames_seen() if self.rf_enabled else {},
                "wifi_packets": self.wifi_packets,
                "history": list(self.history)[:30],
            }
