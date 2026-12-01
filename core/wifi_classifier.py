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

DRONE_OUIS: dict[str, str] = {
    "60:60:1f": "DJI/Ryze",
    "34:d2:62": "DJI",
    "48:1c:b9": "DJI",
    "e4:7a:2c": "DJI",
    "58:b8:58": "DJI",
    "90:03:b7": "Parrot",
    "00:12:1c": "Parrot",
    "a0:14:3d": "Parrot",
    "ec:5b:73": "Autel",
}

SSID_PATTERN = re.compile(
    r"^(TELLO-|RMTT-|DJI-|Spark-|Mavic-|Phantom-|Parrot-|ANAFI-|Skydio-|Autel-|FPV-)"
)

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

        # Vector 1: OUI
        for addr in (d.addr2, d.addr3, d.addr1):
            if not addr:
                continue
            addr = addr.lower()
            v = self.ouis.get(addr[:8])
            if v and not _is_locally_administered(addr):
                vectors.append("OUI")
                vendor = v
                matched_mac = addr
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
        if remote_id is not None:
            vectors.append("RemoteID")

        if not vectors:
            return None

        channel = None
        rssi = None
        if pkt.haslayer(RadioTap):
            rt = pkt[RadioTap]
            channel = freq_to_channel(getattr(rt, "ChannelFrequency", None))
            sig = getattr(rt, "dBm_AntSignal", None)
            rssi = float(sig) if sig is not None else None
        if channel is None:
            channel = ds_channel

        mac = matched_mac or (d.addr2 or d.addr3 or "??").lower()
        return WiFiHit(
            timestamp=ts, mac=mac, vectors=vectors, vendor=vendor, ssid=ssid or None,
            channel=channel, rssi_dbm=rssi, frame_type=frame_type, remote_id=remote_id,
        )
