"""Friendly-drone whitelist (``config/whitelist.json``) and its engine filter.

A whitelisted detection is not hidden: the engine marks it ``friendly`` - it
stays in the dashboard table (FRIENDLY badge) and the CSV log - but it never
raises the amber/red banner or the buzzer/relay.  Any *other*, unwhitelisted
drone active at the same time still alarms normally.

File format::

    {
      "macs":       ["60:60:1f:aa:bb:cc"],              exact MAC, case-insensitive
      "ssids":      ["TELLO-MYDRONE", "MYQUAD-*"],      exact SSID, or a prefix ending in *
      "remote_ids": ["1581F5FKD229400N"],               ASTM F3411 UAS ID (serial)
      "rf_masks":   [{"band": "5.8", "center_mhz": 5800, "half_width_mhz": 15,
                      "label": "my FPV quad"}]           RF detections centred in the mask
    }

Matching rules:

* Wi-Fi detections match on their MAC, SSID or Remote ID serial.
* RF detections match an ``rf_mask`` of the same band when their centre lies
  inside ``center_mhz +/- half_width_mhz`` - and, for a frequency hopper, only
  if its whole hop span lies inside the mask (a hopper covers the whole band,
  so masking one would blind the detector; the dashboard does not offer it).

Thread-safe; saved atomically (temp file + rename).  A corrupt file is reported
and treated as empty - the safe failure for a detector is "alarm more" - and is
backed up before anything new is written over it.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.models import DetectionEvent

KINDS = ("macs", "ssids", "remote_ids", "rf_masks")
MAC_RE = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$")
DEFAULT_HALF_WIDTH_MHZ = 15.0


class WhitelistError(ValueError):
    pass


def _norm_mac(v: Any) -> str:
    s = str(v).strip().lower().replace("-", ":")
    if not MAC_RE.match(s):
        raise WhitelistError(f"not a MAC address: {v!r} (expected aa:bb:cc:dd:ee:ff)")
    return s


def _norm_text(v: Any, what: str, max_len: int = 64) -> str:
    s = str(v).strip() if v is not None else ""
    if not s or len(s) > max_len:
        raise WhitelistError(f"{what} must be 1-{max_len} characters")
    if s == "*":
        raise WhitelistError(f"{what} '*' would whitelist everything")
    return s


def _norm_mask(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise WhitelistError("rf_mask must be an object {band, center_mhz, half_width_mhz, label}")
    try:
        band = str(v["band"]).strip()
        center = float(v["center_mhz"])
        half = float(v.get("half_width_mhz", DEFAULT_HALF_WIDTH_MHZ))
    except (KeyError, TypeError, ValueError) as exc:
        raise WhitelistError(f"bad rf_mask {v!r}: needs band, center_mhz (number), half_width_mhz") from exc
    if not band:
        raise WhitelistError("rf_mask band is empty")
    if not (0 < half <= 50):
        raise WhitelistError("rf_mask half_width_mhz must be > 0 and <= 50 MHz")
    label = str(v.get("label") or "").strip()[:64]
    return {"band": band, "center_mhz": round(center, 1), "half_width_mhz": round(half, 1), "label": label}


NORMALISERS = {
    "macs": _norm_mac,
    "ssids": lambda v: _norm_text(v, "SSID", 32),
    "remote_ids": lambda v: _norm_text(v, "Remote ID", 40),
    "rf_masks": _norm_mask,
}


def _same(kind: str, a: Any, b: Any) -> bool:
    if kind == "rf_masks":
        return (a["band"], a["center_mhz"], a["half_width_mhz"]) == (b["band"], b["center_mhz"], b["half_width_mhz"])
    return a == b


class Whitelist:
    def __init__(self, path: Optional[str | os.PathLike] = None):
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self._data: dict[str, list[Any]] = {k: [] for k in KINDS}
        self.load_error: Optional[str] = None
        if self.path is not None:
            self.load()

    # ---- persistence ------------------------------------------------------ #
    def load(self) -> None:
        with self._lock:
            self._data = {k: [] for k in KINDS}
            self.load_error = None
            if self.path is None or not self.path.exists():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8") or "{}")
                if not isinstance(raw, dict):
                    raise WhitelistError("top level must be an object")
                for kind in KINDS:
                    items = raw.get(kind, []) or []
                    if not isinstance(items, list):
                        raise WhitelistError(f"'{kind}' must be a list")
                    for item in items:
                        self._add_locked(kind, item)
            except (OSError, ValueError) as exc:   # JSONDecodeError and WhitelistError are ValueErrors
                self._data = {k: [] for k in KINDS}
                self.load_error = f"whitelist {self.path} ignored ({exc}) - no drone is treated as friendly"
                print(f"[whitelist] {self.load_error}", flush=True)

    def save(self) -> None:
        with self._lock:
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.load_error and self.path.exists():
                backup = self.path.with_name(f"{self.path.name}.corrupt-{time.strftime('%Y%m%d_%H%M%S')}")
                os.replace(self.path, backup)
                print(f"[whitelist] unreadable file kept as {backup}", flush=True)
                self.load_error = None
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)

    # ---- editing ---------------------------------------------------------- #
    def _add_locked(self, kind: str, value: Any) -> tuple[Any, bool]:
        if kind not in KINDS:
            raise WhitelistError(f"unknown whitelist kind {kind!r} (use one of {', '.join(KINDS)})")
        v = NORMALISERS[kind](value)
        if any(_same(kind, v, x) for x in self._data[kind]):
            return v, False
        self._data[kind].append(v)
        return v, True

    def add(self, kind: str, value: Any, save: bool = True) -> tuple[Any, bool]:
        """Add one entry (normalised).  Returns ``(entry, added)``; duplicates are not re-added."""
        with self._lock:
            v, added = self._add_locked(kind, value)
            if added and save:
                self.save()
            return v, added

    def remove(self, kind: str, value: Any, save: bool = True) -> bool:
        with self._lock:
            if kind not in KINDS:
                raise WhitelistError(f"unknown whitelist kind {kind!r}")
            try:
                v = NORMALISERS[kind](value)
            except WhitelistError:
                return False
            before = len(self._data[kind])
            self._data[kind] = [x for x in self._data[kind] if not _same(kind, v, x)]
            removed = len(self._data[kind]) != before
            if removed and save:
                self.save()
            return removed

    def entries(self) -> dict[str, list[Any]]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def __len__(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._data.values())

    # ---- matching --------------------------------------------------------- #
    def match(self, ev: DetectionEvent) -> Optional[str]:
        """Why ``ev`` is friendly (a short label), or None."""
        d = ev.details or {}
        with self._lock:
            if ev.source == "RF":
                band = str(d.get("band", ""))
                span = d.get("span_mhz")
                center = d.get("center_mhz")
                for m in self._data["rf_masks"]:
                    if m["band"] != band:
                        continue
                    lo, hi = m["center_mhz"] - m["half_width_mhz"], m["center_mhz"] + m["half_width_mhz"]
                    if span:                                   # hopper: entire span inside the mask
                        if lo <= float(span[0]) and float(span[1]) <= hi:
                            return f"RF mask {m['label'] or m['center_mhz']}"
                    elif center is not None and lo <= float(center) <= hi:
                        return f"RF mask {m['label'] or str(m['center_mhz']) + ' MHz'}"
                return None
            mac = str(d.get("mac") or "").lower()
            if mac and mac in self._data["macs"]:
                return f"MAC {mac}"
            ssid = d.get("ssid") or ""
            if ssid:
                for s in self._data["ssids"]:
                    if (s.endswith("*") and ssid.startswith(s[:-1])) or ssid == s:
                        return f"SSID {ssid}"
            rid = (d.get("remote_id") or {}).get("uas_id")
            if rid and rid in self._data["remote_ids"]:
                return f"Remote ID {rid}"
            return None

    @staticmethod
    def suggest(ev: DetectionEvent, half_width_mhz: float = DEFAULT_HALF_WIDTH_MHZ) -> Optional[tuple[str, Any]]:
        """The entry a one-click "Whitelist" should add for this detection, or None if it
        cannot be whitelisted safely (frequency hoppers: Bluetooth looks the same)."""
        d = ev.details or {}
        if ev.source == "RF":
            if ev.key.startswith("RF:VTX:") and d.get("center_mhz") is not None:
                return "rf_masks", {"band": str(d.get("band")), "center_mhz": round(float(d["center_mhz"])),
                                    "half_width_mhz": half_width_mhz,
                                    "label": f"friendly VTX {round(float(d['center_mhz']))} MHz"}
            return None
        rid = (d.get("remote_id") or {}).get("uas_id")
        if rid:
            return "remote_ids", rid
        if d.get("mac"):
            return "macs", d["mac"]
        if d.get("ssid"):
            return "ssids", d["ssid"]
        return None


class WhitelistFilter:
    """``DetectionFilter`` for the engine: never drops an event (``allow`` is
    always True) but labels whitelisted ones via ``friendly_reason``."""

    def __init__(self, whitelist: Whitelist):
        self.whitelist = whitelist

    def allow(self, event: DetectionEvent) -> bool:
        return True

    def friendly_reason(self, event: DetectionEvent) -> Optional[str]:
        return self.whitelist.match(event)
