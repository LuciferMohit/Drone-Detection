"""802.11 drone classifier.

Three independent vectors are evaluated on every management frame:

* **OUI**      - ``addr1/addr2/addr3`` prefix matches a known drone vendor.
* **SSID**     - SSID IE (``ID == 0``) of Beacons / Probe Responses / Probe
                 Requests matches a drone naming pattern (Tello, DJI, Parrot ...).
* **RemoteID** - ASTM F3411 Open Drone ID broadcast in a vendor-specific IE
                 (``ID == 221``) whose payload starts with ``FA 0B BC 0D``.

The classifier takes Scapy packets so the exact same code path runs for the
simulator (synthetic Scapy frames) and the live monitor-mode sniffer.
"""

from __future__ import annotations

import re
import struct
from typing import Any, Iterable, Optional

from scapy.layers.dot11 import (
    Dot11,
    Dot11Beacon,
    Dot11Elt,
    Dot11ProbeReq,
    Dot11ProbeResp,
    RadioTap,
)

from core.models import WiFiHit

# Spec list + additions verified in Prototype 1 (a real Tello was seen on 48:1c:b9).
DRONE_OUIS: dict[str, str] = {
    "60:60:1f": "DJI / Ryze",
    "34:d2:62": "DJI / Ryze",
    "48:1c:b9": "DJI / Ryze",
    "e4:7a:2c": "DJI / Ryze",
    "58:b8:58": "DJI / Ryze",
    "04:a8:5a": "DJI / Ryze",
    "0c:9a:e6": "DJI / Ryze",
    "4c:43:f6": "DJI / Ryze",
    "88:29:85": "DJI / Ryze",
    "8c:58:23": "DJI / Ryze",
    "90:03:b7": "Parrot",
    "00:12:1c": "Parrot",
    "00:26:7e": "Parrot",
    "a0:14:3d": "Parrot",
    "90:3a:e6": "Parrot",
    "38:1d:14": "Skydio",
    # Removed after checking the IEEE registry: 3c:22:fb is Apple (it made every
    # such MacBook a "Skydio" alarm) and ec:5b:73 is not Autel.  Autel drones are
    # still caught by their "Autel-" network name.
}

SSID_VENDORS: dict[str, str] = {
    "TELLO-": "Ryze Tello",
    "RMTT-": "Ryze Tello Mini",
    "DJI-": "DJI",
    "Spark-": "DJI Spark",
    "Mavic-": "DJI Mavic",
    "Phantom-": "DJI Phantom",
    "Parrot-": "Parrot",
    "ANAFI-": "Parrot ANAFI",
    "Skydio-": "Skydio",
    "Autel-": "Autel",
    "FPV-": "Generic FPV UAV",
    "SYMA-": "Syma",
    # ExpressLRS firmware default access-point names (seen with the FPV quad, 20 Dec 2026).
    "ExpressLRS RX": "ExpressLRS receiver (FPV drone in Wi-Fi mode)",
    "ExpressLRS": "ExpressLRS radio (FPV) in Wi-Fi mode",
}

SSID_PATTERN = re.compile("^(" + "|".join(re.escape(k) for k in SSID_VENDORS) + ")")

ASTM_RID_PREFIX = b"\xfa\x0b\xbc\x0d"   # OUI FA:0B:BC + OUI type 0x0D

_ODID_MSG_TYPES = {0: "BasicID", 1: "Location", 2: "Auth", 3: "SelfID",
                   4: "System", 5: "OperatorID", 0xF: "MessagePack"}
_ODID_UA_TYPES = {0: "None", 1: "Aeroplane", 2: "Multirotor", 3: "Gyroplane",
                  4: "VTOL", 5: "Ornithopter", 6: "Glider", 7: "Kite",
                  8: "Free balloon", 9: "Captive balloon", 10: "Airship",
                  11: "Parachute", 12: "Rocket", 13: "Tethered", 14: "Ground obstacle",
                  15: "Other"}
_ODID_ID_TYPES = {0: "None", 1: "Serial", 2: "CAA", 3: "UTM", 4: "SessionID"}

_MAX_ELTS = 256  # guard against malformed / looping IE chains


# --------------------------------------------------------------------------- #
# ASTM F3411 parsing
# --------------------------------------------------------------------------- #
def _parse_odid_message(msg: bytes) -> dict[str, Any]:
    if len(msg) < 25:
        return {"type": "Truncated"}
    mtype = msg[0] >> 4
    out: dict[str, Any] = {"type": _ODID_MSG_TYPES.get(mtype, f"Unknown({mtype})")}
    if mtype == 0:  # Basic ID
        out["id_type"] = _ODID_ID_TYPES.get(msg[1] >> 4, str(msg[1] >> 4))
        out["ua_type"] = _ODID_UA_TYPES.get(msg[1] & 0x0F, str(msg[1] & 0x0F))
        out["uas_id"] = msg[2:22].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    elif mtype == 1:  # Location / vector
        lat, lon = struct.unpack_from("<ii", msg, 5)
        geo_alt = struct.unpack_from("<H", msg, 15)[0]
        height = struct.unpack_from("<H", msg, 17)[0]
        speed_mult = 0.75 if (msg[1] & 0x01) else 0.25
        out.update({
            "lat": lat * 1e-7,
            "lon": lon * 1e-7,
            "alt_geo_m": round(geo_alt * 0.5 - 1000.0, 1),
            "height_m": round(height * 0.5 - 1000.0, 1),
            "speed_mps": round(msg[3] * speed_mult, 2),
            "direction_deg": msg[2] + (180 if (msg[1] & 0x02) else 0),
        })
    elif mtype == 3:  # Self ID
        out["description"] = msg[2:25].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    elif mtype == 5:  # Operator ID
        out["operator_id"] = msg[2:22].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    elif mtype == 4:  # System (operator location)
        lat, lon = struct.unpack_from("<ii", msg, 2)
        out.update({"operator_lat": lat * 1e-7, "operator_lon": lon * 1e-7})
    return out


def parse_astm_remote_id(info: bytes) -> Optional[dict[str, Any]]:
    """Parse a vendor-specific IE body.  Returns None if it is not ASTM RID."""
    if not info.startswith(ASTM_RID_PREFIX):
        return None
    result: dict[str, Any] = {"messages": []}
    body = info[len(ASTM_RID_PREFIX):]
    if not body:
        return result
    result["counter"] = body[0]
    data = body[1:]
    try:
        if data and (data[0] >> 4) == 0xF:  # message pack
            size, count = data[1], data[2]
            size = size or 25
            for i in range(min(count, 9)):
                chunk = data[3 + i * size: 3 + (i + 1) * size]
                if len(chunk) < 25:
                    break
                result["messages"].append(_parse_odid_message(chunk))
        elif len(data) >= 25:
            result["messages"].append(_parse_odid_message(data[:25]))
    except (struct.error, IndexError):
        result["error"] = "malformed"
    for m in result["messages"]:
        for k in ("uas_id", "lat", "lon", "alt_geo_m", "height_m", "ua_type", "operator_id"):
            if k in m and k not in result:
                result[k] = m[k]
    return result


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def iter_elts(pkt) -> Iterable[tuple[int, bytes]]:
    """Safely walk the Dot11Elt chain yielding ``(id, info_bytes)``."""
    elt = pkt.getlayer(Dot11Elt)
    n = 0
    while elt is not None and isinstance(elt, Dot11Elt) and n < _MAX_ELTS:
        n += 1
        try:
            raw = bytes(elt)
            if len(raw) >= 2:
                ln = raw[1]
                yield raw[0], raw[2:2 + ln]
        except Exception:  # noqa: BLE001 - malformed IE, stop walking
            return
        nxt = elt.payload
        elt = nxt.getlayer(Dot11Elt) if nxt is not None else None


def freq_to_channel(freq_mhz: Optional[int]) -> Optional[int]:
    if not freq_mhz:
        return None
    f = int(freq_mhz)
    if f == 2484:
        return 14
    if 2412 <= f <= 2472:
        return (f - 2407) // 5
    if 5000 <= f <= 5900:
        return (f - 5000) // 5
    if 5955 <= f <= 7115:
        return (f - 5950) // 5
    return None


def channel_to_freq(ch: int) -> int:
    if ch == 14:
        return 2484
    if 1 <= ch <= 13:
        return 2407 + 5 * ch
    return 5000 + 5 * ch


def _is_locally_administered(mac: str) -> bool:
    try:
        return bool(int(mac.split(":")[0], 16) & 0x02)
    except ValueError:
        return False


def normalize_mac(value) -> Optional[str]:
    """Lower-case unicast MAC, or None for broadcast/multicast/garbage."""
    if not isinstance(value, str):
        return None
    mac = value.lower()
    if not re.fullmatch(r"[0-9a-f]{2}(?::[0-9a-f]{2}){5}", mac):
        return None
    if int(mac[:2], 16) & 0x01:  # group bit: broadcast / multicast
        return None
    return mac


def ssid_vendor(ssid: str) -> Optional[str]:
    for prefix, vendor in SSID_VENDORS.items():
        if ssid.startswith(prefix):
            return vendor
    return None


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class WiFiClassifier:
    def __init__(self, extra_ouis: Optional[dict[str, str]] = None,
                 extra_ssid_prefixes: Optional[list[str]] = None):
        self.ouis = dict(DRONE_OUIS)
        for k, v in (extra_ouis or {}).items():
            self.ouis[k.lower()] = v
        self.ssid_re = SSID_PATTERN
        if extra_ssid_prefixes:
            alts = "|".join(re.escape(p) for p in extra_ssid_prefixes)
            self.ssid_re = re.compile(f"{SSID_PATTERN.pattern}|^({alts})")
        self.packets_seen = 0
        # Drone network name last seen per transmitter address, so a later frame that
        # only matches by vendor address keeps the drone's name in the log.
        self._names: dict[str, tuple[str, Optional[str]]] = {}

    def classify(self, pkt, ts: Optional[float] = None) -> Optional[WiFiHit]:
        """Return a ``WiFiHit`` if the frame matches any drone vector."""
        self.packets_seen += 1
        if not pkt.haslayer(Dot11):
            return None
        d = pkt[Dot11]
        ts = float(ts if ts is not None else getattr(pkt, "time", 0.0))

        vectors: list[str] = []
        vendor = None
        matched_mac = None
        context = None
        transmitter = normalize_mac(d.addr2)

        # Vector 1: OUI (transmitter first, then BSSID, then receiver)
        for ctx, raw in (("transmitter", d.addr2), ("BSSID", d.addr3), ("receiver", d.addr1)):
            addr = normalize_mac(raw)
            if not addr:
                continue
            v = self.ouis.get(addr[:8])
            if v and not _is_locally_administered(addr):
                vectors.append("OUI")
                vendor = v
                matched_mac = addr
                context = "transmitter" if addr == transmitter else ctx
                break

        # Vectors 2 & 3: information elements
        frame_type = ""
        ssid = None
        remote_id = None
        ds_channel = None
        is_mgmt = d.type == 0
        if pkt.haslayer(Dot11Beacon):
            frame_type = "Beacon"
        elif pkt.haslayer(Dot11ProbeResp):
            frame_type = "ProbeResp"
        elif pkt.haslayer(Dot11ProbeReq):
            frame_type = "ProbeReq"
        elif is_mgmt:
            frame_type = f"Mgmt({d.subtype})"
        else:
            frame_type = "Data" if d.type == 2 else "Ctrl"

        if is_mgmt:
            for eid, info in iter_elts(pkt):
                if eid == 0 and frame_type in ("Beacon", "ProbeResp", "ProbeReq") and ssid is None:
                    ssid = info.decode("utf-8", errors="replace").strip("\x00")
                elif eid == 3 and len(info) >= 1:
                    ds_channel = info[0]
                elif eid == 221 and remote_id is None:
                    remote_id = parse_astm_remote_id(info)

        if ssid and self.ssid_re.match(ssid):
            vectors.append("SSID")
            vendor = ssid_vendor(ssid) or vendor or "Drone (SSID)"
        if remote_id is not None:
            vectors.append("RemoteID")
            vendor = vendor or "Remote ID broadcast"

        if not vectors:
            return None
        if "SSID" in vectors or "RemoteID" in vectors:
            # IE-based vectors always describe the frame's transmitter.
            matched_mac = transmitter or matched_mac
            context = "transmitter"

        channel = None
        rssi = None
        if pkt.haslayer(RadioTap):
            rt = pkt[RadioTap]
            channel = freq_to_channel(getattr(rt, "ChannelFrequency", None))
            sig = getattr(rt, "dBm_AntSignal", None)
            # RSSI describes whoever *sent* the frame; don't attribute it to a
            # drone that only appears as the receiver / BSSID.
            if sig is not None and context == "transmitter":
                rssi = float(sig)
        if channel is None:
            channel = ds_channel

        mac = matched_mac or (d.addr2 or d.addr3 or "??").lower()
        if "SSID" in vectors and ssid and frame_type != "ProbeReq":
            if len(self._names) > 1024:
                self._names.clear()
            self._names[mac] = (ssid, vendor)
        elif ssid is None and mac in self._names:
            ssid, vendor = self._names[mac][0], self._names[mac][1] or vendor
        return WiFiHit(
            timestamp=ts, mac=mac, vectors=vectors, vendor=vendor, ssid=ssid or None,
            channel=channel, rssi_dbm=rssi, frame_type=frame_type, remote_id=remote_id,
            context=context or "transmitter",
        )
