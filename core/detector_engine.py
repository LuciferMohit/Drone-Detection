"""Detector engine: fuses RF + Wi-Fi classifier output into vicinity alerts.

Alert levels
------------
Not every detector is equally specific.  A narrowband frequency hopper in the
2.4 GHz band (``RF:FHSS:*``) is what an ExpressLRS / DJI control link looks
like to ``hackrf_sweep`` - but Bluetooth (phone <-> smartwatch, earbuds),
wireless keyboards/mice and cordless gear look identical at 500 kHz / ~10 Hz
sweep resolution.  Those detections are therefore *weak*: on their own they
raise the amber ``POSSIBLE DRONE`` state (logged, no buzzer).  So does a probe
request that only asks for a drone network name (``WIFI:PROBE:*``): it comes
from a phone that once joined such a drone, not from the drone.  The red
``DRONE IN VICINITY!`` alarm needs at least one *strong* detection: a 5.8 GHz
VTX/downlink, a drone Wi-Fi network (OUI/SSID) or a Remote ID broadcast.
Which keys count as weak is configurable (``weak_key_prefixes``).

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
STATE_POSSIBLE = "POSSIBLE DRONE (UNCONFIRMED)"
STATE_FRIENDLY = "CLEAR (FRIENDLY DRONE ONLY)"
STATE_OFFLINE = "SENSORS OFFLINE"
STATE_DEGRADED_PREFIX = "DEGRADED"        # e.g. "DEGRADED (RF STALE)"

# Sensor-health verdicts (set_sensor_health); sinks hear about changes via
# on_offline() / on_degraded(failed) / on_recovered().
HEALTH_OK, HEALTH_DEGRADED, HEALTH_OFFLINE = "ok", "degraded", "offline"
SENSOR_FAULT_LABEL = {"RF": "RF STALE", "WI-FI": "WI-FI OFFLINE"}

LEVEL_CLEAR, LEVEL_POSSIBLE, LEVEL_ALERT = 0, 1, 2

# Detection keys that can only raise the amber POSSIBLE state on their own.
DEFAULT_WEAK_KEY_PREFIXES: tuple[str, ...] = ("RF:FHSS:", "RF:CARRIER:", "RF:BURST:", "RF:SPARSE:", "RF:LINK:", "RF:WLINK:",
                                             "WIFI:PROBE:")


class AlertSinkLike(Protocol):
    def on_detection(self, event: DetectionEvent) -> None: ...      # confirmed: alarm
    def on_possible(self, event: DetectionEvent) -> None: ...       # weak only: no alarm
    def on_downgrade(self) -> None: ...                             # alarm -> possible
    def on_clear(self) -> None: ...
    # Optional sensor-health hooks (never sound the alarm):
    # on_offline() - every enabled sensor dead/stale; on_degraded(failed) - some;
    # on_recovered() - all enabled sensors delivering data again.


class DetectionFilter(Protocol):
    """Detection hook.

    ``allow()`` returning False drops an event entirely.  A filter may also
    define ``friendly_reason(event) -> Optional[str]``: a non-empty reason marks
    the event *friendly* (``details["friendly"]``) - it stays visible in the
    table, history and CSV log, but never raises the banner or the alarm.
    ``core/whitelist.py`` (``WhitelistFilter``) implements this.
    """

    def allow(self, event: DetectionEvent) -> bool: ...


class _PersistGroup:
    """Detections that stay amber until they were seen in ``min_seconds`` of the last
    ``window_s`` seconds (sightings below ``min_duty``, ``min_width_mhz`` or ``min_fill`` do not
    count); then they are red until lost.  With ``match_mhz`` only sightings within that distance count together, so several
    short signals on different channels do not add up to one that lasts.  A block that looks
    like ordinary Wi-Fi never counts: narrower than ``wifi_below_mhz`` and centred within
    ``wifi_within_mhz`` of one of ``wifi_centres_mhz``."""

    def __init__(self, cfg: dict[str, Any]):
        self.prefixes = tuple(cfg["key_prefixes"])
        self.except_keys = frozenset(cfg.get("except_keys") or ())
        self.window_s = float(cfg.get("window_s", 15.0))
        self.min_s = int(cfg.get("min_seconds", 12))
        self.least = {"duty_cycle": float(cfg.get("min_duty", 0.0)), "width_mhz": float(cfg.get("min_width_mhz", 0.0)),
                      "band_fill": float(cfg.get("min_fill", 0.0))}
        self.match_mhz = float(cfg["match_mhz"]) if cfg.get("match_mhz") else None
        self.wifi_centres = tuple(float(c) for c in cfg.get("wifi_centres_mhz") or ())
        self.wifi_within = float(cfg.get("wifi_within_mhz", 5.0))
        self.wifi_below = float(cfg.get("wifi_below_mhz", 35.0))
        self._seen: deque[tuple[int, float]] = deque()      # (whole second, centre) of each sighting
        self._ok: dict[str, float] = {}                     # confirmed key -> centre it was confirmed at

    def covers(self, key: str) -> bool:
        return key.startswith(self.prefixes) and key not in self.except_keys

    def reset(self) -> None:
        self._seen.clear()
        self._ok.clear()

    def _near(self, a: float, b: float) -> bool:
        return self.match_mhz is None or abs(a - b) <= self.match_mhz

    def _like_wifi(self, ev: DetectionEvent) -> bool:
        centre = float(ev.details.get("center_mhz") or 0.0)
        return (float(ev.details.get("width_mhz") or 0.0) < self.wifi_below
                and any(abs(centre - c) <= self.wifi_within for c in self.wifi_centres))

    def _origin(self, ev: DetectionEvent) -> Optional[float]:
        if ev.key in self._ok:
            return self._ok[ev.key]
        if self._like_wifi(ev):
            return None
        centre = float(ev.details.get("center_mhz") or 0.0)
        return next((c for c in self._ok.values() if self._near(c, centre)), None)

    def confirmed(self, ev: DetectionEvent) -> bool:
        return self._origin(ev) is not None

    def forget_lost(self, active: Any) -> None:
        for k in [k for k in self._ok if k not in active]:
            del self._ok[k]

    def seen(self, ev: DetectionEvent) -> bool:
        """Count a sighting; True when it is the one that confirms its signal."""
        origin = self._origin(ev)
        if origin is not None:
            self._ok[ev.key] = origin                       # the same signal under a neighbouring key
        if any(float(ev.details.get(k) or 0.0) < v for k, v in self.least.items() if v) or self._like_wifi(ev):
            return False
        t, centre = int(ev.last_seen), float(ev.details.get("center_mhz") or 0.0)
        if (t, centre) not in self._seen:
            self._seen.append((t, centre))
        while self._seen and self._seen[0][0] <= t - self.window_s:
            self._seen.popleft()
        if origin is not None or len({s for s, c in self._seen if self._near(c, centre)}) < self.min_s:
            return False
        self._ok[ev.key] = centre
        return True


class DetectorEngine:
    def __init__(
        self,
        bands: list[BandConfig],
        rf_params: Optional[dict[str, Any]] = None,
        wifi_params: Optional[dict[str, Any]] = None,
        rf_hold_s: float = 8.0,
        wifi_hold_s: float = 20.0,
        rf_enabled: bool = True,
        wifi_enabled: bool = True,
        weak_key_prefixes: Optional[tuple[str, ...] | list[str]] = None,
        persist: Optional[list[dict[str, Any]]] = None,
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
        self.weak_key_prefixes = tuple(DEFAULT_WEAK_KEY_PREFIXES if weak_key_prefixes is None
                                       else weak_key_prefixes)
        # Detections that must LAST before they sound the alarm (config engine.persist).
        self.persist = [_PersistGroup(g) for g in (persist or [])]

        self.sinks: list[AlertSinkLike] = []
        self.filters: list[DetectionFilter] = []   # whitelist hook (Phase 2)
        self.listeners: list[Callable[[str, DetectionEvent], None]] = []

        self._lock = threading.RLock()
        self.active: dict[str, DetectionEvent] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=100)
        self.running = False
        self._level = LEVEL_CLEAR
        self._health = HEALTH_OK
        self._failed: list[str] = []
        self._last_ts: float = 0.0
        self.wifi_packets = 0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        with self._lock:
            self.rf.reset()
            self.active.clear()
            self._persist_reset()
            self._level = LEVEL_CLEAR

    def start(self) -> None:
        with self._lock:
            self.reset()
            self.running = True

    def stop(self) -> None:
        with self._lock:
            self.running = False
            was = self._level
            self.active.clear()
            self._level = LEVEL_CLEAR
            was_health = self._health
            self._health, self._failed = HEALTH_OK, []
        if was != LEVEL_CLEAR:
            self._notify("on_clear")
        if was_health != HEALTH_OK:
            self._notify("on_recovered")

    # ------------------------------------------------------------------ #
    # Sensor health
    # ------------------------------------------------------------------ #
    def set_sensor_health(self, rf_ok: Optional[bool] = None, wifi_ok: Optional[bool] = None) -> str:
        """Report which enabled sensors are delivering data (``None`` = sensor not in use).

        All enabled sensors dead/stale -> ``SENSORS OFFLINE`` (never "clear");
        some -> ``DEGRADED (...)`` while the rest keep scanning.  Detections
        already active still alarm normally.  Sinks get on_offline /
        on_degraded / on_recovered on every change.  Returns the verdict.
        """
        status: dict[str, bool] = {}
        if rf_ok is not None:
            status["RF"] = bool(rf_ok)
        if wifi_ok is not None:
            status["WI-FI"] = bool(wifi_ok)
        with self._lock:
            failed = [k for k, ok in status.items() if not ok]
            if not self.running or not status or not failed:
                new = HEALTH_OK
            elif len(failed) == len(status):
                new = HEALTH_OFFLINE
            else:
                new = HEALTH_DEGRADED
            old, old_failed = self._health, self._failed
            self._health, self._failed = new, (failed if new != HEALTH_OK else [])
        if new != old or (new == HEALTH_DEGRADED and failed != old_failed):
            if new == HEALTH_OFFLINE:
                self._notify("on_offline")
            elif new == HEALTH_DEGRADED:
                self._notify("on_degraded", list(failed))
            else:
                self._notify("on_recovered")
        return new

    @property
    def sensor_health(self) -> dict[str, Any]:
        with self._lock:
            return {"status": self._health, "failed": [SENSOR_FAULT_LABEL.get(f, f) for f in self._failed]}

    def recalibrate(self, now: Optional[float] = None) -> None:
        """Re-learn the RF noise floor (e.g. after moving the antenna).

        RF detections are dropped (they were judged against the old baseline) and
        logged as LOST; Wi-Fi detections are kept, so a Wi-Fi drone keeps the
        alarm on.  With no other detection the state becomes CALIBRATING until
        every band has collected ``calibration_seconds`` of new sweeps.
        """
        with self._lock:
            now = self._last_ts if now is None else now
            self.rf.reset_baseline()
            self._persist_reset()
            for key in [k for k, ev in self.active.items() if ev.source == "RF"]:
                ev = self.active.pop(key)
                self.history.appendleft({"t": now, "event": "LOST", **ev.to_dict(now)})
                self._emit("lost", ev)
            self._settle_level()

    def _emit(self, kind: str, ev: DetectionEvent) -> None:
        for cb in self.listeners:
            try:
                cb(kind, ev)
            except Exception as exc:  # noqa: BLE001 - a broken logger must not stop detection
                print(f"[engine] listener error: {exc}")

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
            if d.details.get("raster_offset_mhz") is not None:
                # Its channels are not on whole MHz, so it is not Bluetooth: own key.
                key = f"RF:RCLINK:{d.band}"
                typ = "RC control link (ExpressLRS-type channel raster, not Bluetooth)"
                label += f", channels on x.{int(round(d.details['raster_offset_mhz'] * 100)):02d} MHz"
        elif d.kind == "RCLINK":
            lo, hi = d.details["span_mhz"]
            key = f"RF:RCLINK:{d.band}"
            typ = "RC control link (ExpressLRS type, not Bluetooth)"
            label = f"{lo:.0f}-{hi:.0f} MHz"
        elif d.kind == "HOPLINK":
            lo, hi = d.details["span_mhz"]
            key = f"RF:HOPLINK:{d.band}"
            typ = "Digital link that keeps changing channel (ideaForge type)"
            label = f"{lo:.0f}-{hi:.0f} MHz ({len(d.details['places_mhz'])} channels)"
        elif d.kind == "CARRIER":
            key = f"RF:CARRIER:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = "Persistent carrier (possible analog FPV)"
            label = f"{d.center_mhz:.1f} MHz"
        elif d.kind == "BURST":
            lo, hi = d.details.get("span_mhz", [d.center_mhz, d.center_mhz])
            key = f"RF:BURST:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = "Digital drone link (bursty, one channel)"
            label = f"{lo:.0f}-{hi:.0f} MHz ({d.details.get('duty_cycle', 0):.0%} of sweeps)"
        elif d.kind == "SPARSE":
            key = f"RF:SPARSE:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = "Digital link (sparse bursts on one fixed frequency)"
            label = (f"{d.center_mhz:.1f} MHz ({d.details.get('hits', 0)} bursts in "
                     f"{d.details.get('window_sweeps', 0)} sweeps)")
        elif d.kind == "LINK":
            wide = bool(d.details.get("wide"))
            key = f"RF:{'WLINK' if wide else 'LINK'}:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = ("Digital link, not classified (20/40 MHz drone link, Wi-Fi, or too weak to tell)" if wide
                   else "Digital drone link (5/10 MHz OFDM, not Wi-Fi)")
            label = (f"{d.center_mhz:.1f} MHz ({d.bandwidth_mhz:.1f} MHz wide, "
                     f"{d.details.get('duty_cycle', 0):.0%} of sweeps)")
            if d.details.get("band_full"):
                key = f"RF:WLINK:{d.band}:FULL"
                typ = "Whole band busy at once (interference, or a transmitter right at the antenna)"
                label = f"{d.band} GHz band ({d.details['band_full']:.0%} of sweeps)"
            elif d.details.get("band_fill"):
                span = d.details.get("span_mhz") or [d.center_mhz, d.center_mhz]
                key = f"RF:WLINK:{d.band}:BAND"
                typ = "Digital link that changes channel (busy across the whole band)"
                label = (f"{span[0]:.0f}-{span[1]:.0f} MHz ({d.details['band_fill']:.0%} of the band busy, "
                         f"{d.details.get('duty_cycle', 0):.0%} of sweeps)")
        else:
            # Bucket by 5 MHz so a single VTX keeps one key.
            key = f"RF:VTX:{d.band}:{int(round(d.center_mhz / 5.0) * 5)}"
            typ = "5.8 GHz wideband VTX/downlink" if d.band.startswith("5") else "Wideband downlink"
            label = f"{d.center_mhz:.0f} MHz ({d.bandwidth_mhz:.0f} MHz wide)"
        return DetectionEvent(
            key=key, source="RF", type=typ, freq_label=label, rssi_dbm=d.peak_dbm,
            first_seen=d.timestamp, last_seen=d.timestamp,
            details={"band": d.band, "center_mhz": round(float(d.center_mhz), 1), **d.details},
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
        # A probe request that merely *asks* for a drone network name comes from a
        # phone/tablet that once joined that drone - it does not prove the drone is
        # here.  It gets its own key so it can be weak (amber) by default.
        probe_only = h.frame_type == "ProbeReq" and h.vectors == ["SSID"]
        if probe_only:
            typ = f"Device searching for {h.ssid} (drone may be absent)"
        return DetectionEvent(
            key=f"WIFI:PROBE:{h.mac}" if probe_only else f"WIFI:{h.mac}", source="Wi-Fi", type=typ,
            freq_label=f"ch {h.channel}" if h.channel else "?",
            rssi_dbm=h.rssi_dbm, first_seen=h.timestamp, last_seen=h.timestamp,
            details=details,
        )

    # ------------------------------------------------------------------ #
    # State machine
    # ------------------------------------------------------------------ #
    def is_weak(self, ev: DetectionEvent) -> bool:
        if ev.key.startswith(self.weak_key_prefixes):
            return True
        groups = self._persist_groups(ev.key)
        return bool(groups) and not any(g.confirmed(ev) for g in groups)

    def _persist_groups(self, key: str) -> list["_PersistGroup"]:
        """The rules for this key; meeting ONE of them is enough."""
        return [g for g in self.persist if g.covers(key)]

    def _persist_reset(self) -> None:
        for g in self.persist:
            g.reset()

    def _persist_seen(self, ev: DetectionEvent) -> bool:
        """Count one sighting; True when it is the one that confirms its signal."""
        groups = self._persist_groups(ev.key)
        if not groups or self._friendly_reason(ev):
            return False
        return any([g.seen(ev) for g in groups])        # a list: every rule counts the sighting

    def _persist_confirm(self) -> None:
        """A signal has lasted: its active amber detections become red."""
        for ev in list(self.active.values()):
            if (self._persist_groups(ev.key) and not self.is_friendly(ev) and not self.is_weak(ev)
                    and ev.details.get("indicator") == "weak"):
                ev.details["indicator"] = "strong"
                self.history.appendleft({"t": self._last_ts or ev.last_seen, "event": "CONFIRMED",
                                         **ev.to_dict(ev.last_seen)})
                self._alarm_new_threat(ev)
                self._emit("confirmed", ev)
        self._level = max(self._level, self._level_of())

    @staticmethod
    def is_friendly(ev: DetectionEvent) -> bool:
        return bool(ev.details.get("friendly"))

    def _level_of(self) -> int:
        threats = [e for e in self.active.values() if not self.is_friendly(e)]
        if not threats:
            return LEVEL_CLEAR
        if any(not self.is_weak(e) for e in threats):
            return LEVEL_ALERT
        return LEVEL_POSSIBLE

    def _friendly_reason(self, ev: DetectionEvent) -> Optional[str]:
        for f in self.filters:
            fn = getattr(f, "friendly_reason", None)
            if fn is None:
                continue
            try:
                reason = fn(ev)
            except Exception as exc:  # noqa: BLE001 - a broken filter must not stop detection
                print(f"[engine] whitelist filter error: {exc}")
                continue
            if reason:
                return str(reason)
        return None

    def _set_friendly(self, ev: DetectionEvent, reason: Optional[str]) -> bool:
        """Apply a friendly verdict; True if the event turned from friendly into a threat."""
        was = self.is_friendly(ev)
        if reason:
            ev.details["friendly"] = True
            ev.details["friendly_reason"] = reason
        else:
            ev.details.pop("friendly", None)
            ev.details.pop("friendly_reason", None)
        return was and not reason

    def _alarm_new_threat(self, ev: DetectionEvent) -> None:
        self._notify("on_possible" if self.is_weak(ev) else "on_detection", ev)

    def _settle_level(self) -> None:
        level = self._level_of()
        if level < self._level:
            self._notify("on_clear" if level == LEVEL_CLEAR else "on_downgrade")
        self._level = level

    def reclassify(self) -> dict[str, list[str]]:
        """Re-check every active detection against the filters (call after the
        whitelist changes).  Newly friendly ones stop alarming at once; ones that
        are no longer whitelisted alarm like a fresh detection."""
        changed: dict[str, list[str]] = {"friendly": [], "threat": []}
        with self._lock:
            for ev in list(self.active.values()):
                was = self.is_friendly(ev)
                reason = self._friendly_reason(ev)
                if self._set_friendly(ev, reason):
                    changed["threat"].append(ev.key)
                    self._alarm_new_threat(ev)
                elif reason and not was:
                    changed["friendly"].append(ev.key)
            self._settle_level()
        return changed

    def _notify(self, method: str, *args) -> None:
        for s in self.sinks:
            fn = getattr(s, method, None)
            if fn is None:
                continue
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - a broken sink must not stop detection
                print(f"[engine] alert sink error: {exc}")

    def _upsert(self, ev: DetectionEvent) -> Optional[DetectionEvent]:
        if not self.running:
            return None
        for f in self.filters:
            if not f.allow(ev):
                return None
        lasted = self._persist_seen(ev)
        cur = self.active.get(ev.key)
        if cur is not None:
            cur.last_seen = max(cur.last_seen, ev.last_seen)
            cur.count += 1
            cur.rssi_dbm = ev.rssi_dbm if ev.rssi_dbm is not None else cur.rssi_dbm
            cur.freq_label = ev.freq_label
            cur.type = ev.type
            was = self.is_friendly(cur)
            cur.details.update(ev.details)
            # New details (e.g. a Remote ID that only appears in later frames) can
            # change the verdict either way.
            reason = self._friendly_reason(cur)
            if self._set_friendly(cur, reason):
                self._alarm_new_threat(cur)
            if bool(reason) != was:
                self._settle_level()
            if lasted:
                self._persist_confirm()
            return cur
        weak = self.is_weak(ev)
        ev.details["indicator"] = "weak" if weak else "strong"
        self._set_friendly(ev, self._friendly_reason(ev))
        self.active[ev.key] = ev
        self._level = self._level_of()
        self.history.appendleft({"t": ev.first_seen, "event": "DETECTED", **ev.to_dict(ev.first_seen)})
        if not self.is_friendly(ev):
            self._alarm_new_threat(ev)
        self._emit("detected", ev)
        if lasted:
            self._persist_confirm()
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
            self._emit("lost", ev)
        for g in self.persist:
            g.forget_lost(self.active)
        self._settle_level()

    # ------------------------------------------------------------------ #
    # Status
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> str:
        with self._lock:
            if not self.running:
                return STATE_STOPPED
            level = self._level_of()
            if level == LEVEL_ALERT:
                return STATE_ALERT
            if level == LEVEL_POSSIBLE:
                return STATE_POSSIBLE
            # Never claim "clear" without a working sensor.
            if self._health == HEALTH_OFFLINE or (not self.rf_enabled and not self.wifi_enabled):
                return STATE_OFFLINE
            if self._health == HEALTH_DEGRADED:
                labels = ", ".join(SENSOR_FAULT_LABEL.get(f, f) for f in self._failed)
                return f"{STATE_DEGRADED_PREFIX} ({labels})"
            if self.active:
                return STATE_FRIENDLY     # only whitelisted drones around: green, no alarm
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
                "sensor_health": self.sensor_health,
                "history": list(self.history)[:30],
            }
