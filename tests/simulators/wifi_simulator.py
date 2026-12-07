"""Synthetic 802.11 frame generator (Scapy) for Wi-Fi drone scenarios.

Background traffic: beacons from ordinary home/office APs and probe requests
from phones (randomised, locally-administered MACs) - none of which may
trigger a detection.  Injectable intruders: Ryze Tello beacon, a DJI-OUI
device, and an ASTM F3411 Remote ID beacon.
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import numpy as np
from scapy.layers.dot11 import Dot11, Dot11Beacon, Dot11Elt, Dot11ProbeReq, RadioTap

from core.wifi_classifier import ASTM_RID_PREFIX, channel_to_freq
from sources.base import WiFiSource
from tests.simulators.rf_simulator import DEFAULT_DURATIONS

BROADCAST = "ff:ff:ff:ff:ff:ff"

# Benign APs: real non-drone vendor OUIs (Intel, TP-Link, Netgear, Ubiquiti, Apple, ASUS).
BENIGN_APS = [
    ("HomeNet-5G", "a4:c3:f0:11:22:33", 36),
    ("TP-Link_8F2A", "50:c7:bf:8f:2a:10", 1),
    ("NETGEAR42", "a0:40:a0:42:42:01", 6),
    ("Office-Guest", "78:8a:20:aa:bb:cc", 11),
    ("ASUS_RT", "04:d4:c4:01:02:03", 149),
    ("xfinitywifi", "3c:37:86:de:ad:01", 6),
    ("", "f0:9f:c2:00:11:22", 1),                     # hidden SSID
    ("Phantom_Of_The_Opera", "a4:c3:f0:99:88:77", 11),  # near-miss: no "Phantom-" prefix
]


def _radiotap(channel: int, rssi: int):
    freq = channel_to_freq(channel)
    flags = "2GHz+CCK" if freq < 3000 else "5GHz+OFDM"
    return RadioTap(present="Flags+Channel+dBm_AntSignal", Flags=0,
                    ChannelFrequency=freq, ChannelFlags=flags, dBm_AntSignal=rssi)


def build_beacon(ssid: str, mac: str, channel: int, rssi: int = -50, extra_ies: bytes = b""):
    pkt = (_radiotap(channel, rssi)
           / Dot11(type=0, subtype=8, addr1=BROADCAST, addr2=mac, addr3=mac)
           / Dot11Beacon(cap="ESS")
           / Dot11Elt(ID=0, info=ssid.encode())
           / Dot11Elt(ID=1, info=b"\x82\x84\x8b\x96\x0c\x12\x18\x24")
           / Dot11Elt(ID=3, info=bytes([channel])))
    if extra_ies:
        pkt = pkt / Dot11Elt(extra_ies)
    return pkt


def build_probe_req(mac: str, channel: int, ssid: str = "", rssi: int = -70):
    return (_radiotap(channel, rssi)
            / Dot11(type=0, subtype=4, addr1=BROADCAST, addr2=mac, addr3=BROADCAST)
            / Dot11ProbeReq()
            / Dot11Elt(ID=0, info=ssid.encode())
            / Dot11Elt(ID=1, info=b"\x02\x04\x0b\x16"))


def build_odid_message_pack(uas_id: str, lat: float, lon: float, alt_m: float,
                            height_m: float = 50.0) -> bytes:
    """ASTM F3411 message pack: Basic ID + Location (25 bytes each)."""
    basic = bytes([(0 << 4) | 2, (1 << 4) | 2]) + uas_id.encode()[:20].ljust(20, b"\x00") + b"\x00" * 3
    enc_alt = lambda a: int(round((a + 1000.0) / 0.5)) & 0xFFFF  # noqa: E731
    loc = bytes([(1 << 4) | 2, (2 << 4), 90, 20, 0])
    loc += struct.pack("<ii", int(lat * 1e7), int(lon * 1e7))
    loc += struct.pack("<HHH", enc_alt(alt_m), enc_alt(alt_m), enc_alt(height_m))
    loc += bytes([0x3B, 0x24]) + struct.pack("<H", 1200) + bytes([0x01, 0x00])
    assert len(basic) == 25 and len(loc) == 25, (len(basic), len(loc))
    return bytes([(0xF << 4) | 2, 25, 2]) + basic + loc


def build_remote_id_beacon(uas_id: str = "SIM-RID-0001", lat: float = 12.9716, lon: float = 77.5946,
                           alt_m: float = 920.0, mac: str = "02:a1:b2:c3:d4:e5", channel: int = 6,
                           counter: int = 0):
    body = ASTM_RID_PREFIX + bytes([counter & 0xFF]) + build_odid_message_pack(uas_id, lat, lon, alt_m)
    vendor_ie = bytes([221, len(body)]) + body
    return build_beacon("", mac, channel, rssi=-60, extra_ies=vendor_ie)


@dataclass
class _Intruder:
    kind: str
    pkt: Any
    period_s: float
    start: float
    end: Optional[float]
    next_t: float


class WiFiSimulator(WiFiSource):
    name = "wifi-sim"

    def __init__(self, seed: Optional[int] = None, realtime: bool = True, background: bool = True,
                 ap_beacon_rate_hz: float = 2.0, probe_rate_hz: float = 1.5):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.realtime = realtime
        self.background = background
        self.ap_period = 1.0 / ap_beacon_rate_hz
        self.probe_period = 1.0 / probe_rate_hz
        self._aps = [build_beacon(s, m, c, rssi=int(-45 - 30 * self.rng.random()))
                     for s, m, c in BENIGN_APS]
        self._lock = threading.Lock()
        self._intruders: list[_Intruder] = []
        self._noise_until = 0.0
        self._t_ap = None
        self._t_probe = None

    # ---- scenario control ---------------------------------------------- #
    def supports_injection(self) -> bool:
        return True

    def inject(self, kind: str, duration_s: Optional[float] = None, start: Optional[float] = None) -> bool:
        start = time.time() if start is None else start
        dur = DEFAULT_DURATIONS.get(kind, 20.0) if duration_s is None else duration_s
        end = None if dur is None else start + dur
        if kind == "tello":
            pkt = build_beacon("TELLO-TEST01", "60:60:1f:ab:cd:ef", 6, rssi=-48)
            period = 0.1024
        elif kind == "remote_id":
            pkt = build_remote_id_beacon()
            period = 0.5
        elif kind == "wifi_noise":
            with self._lock:
                self._noise_until = max(self._noise_until, end or float("inf"))
            return True
        else:
            return False
        with self._lock:
            self._intruders.append(_Intruder(kind, pkt, period, start, end, start))
        return True

    def _random_probe(self):
        mac = "%02x:%02x:%02x:%02x:%02x:%02x" % tuple(
            [(int(self.rng.integers(0, 256)) & 0xFC) | 0x02] + [int(x) for x in self.rng.integers(0, 256, 5)])
        ssid = str(self.rng.choice(["", "", "HomeNet-5G", "Starbucks WiFi", "AndroidAP"]))
        return build_probe_req(mac, int(self.rng.choice([1, 6, 11, 36])), ssid)

    # ---- generation ---------------------------------------------------- #
    def step(self, t0: float, t1: float) -> list[tuple[float, Any]]:
        """All packets with timestamps in ``[t0, t1)`` (simulated time)."""
        out: list[tuple[float, Any]] = []
        with self._lock:
            noise_boost = 4.0 if t0 < self._noise_until else 1.0
            intruders = list(self._intruders)
        if self.background or noise_boost > 1.0:
            if self._t_ap is None:
                self._t_ap = t0
                self._t_probe = t0
            ap_period = self.ap_period / noise_boost
            while self._t_ap < t1:
                ts = self._t_ap
                if ts >= t0:
                    out.append((ts, self._aps[int(self.rng.integers(0, len(self._aps)))]))
                self._t_ap += ap_period / len(self._aps)
            probe_period = self.probe_period / noise_boost
            while self._t_probe < t1:
                if self._t_probe >= t0:
                    out.append((self._t_probe, self._random_probe()))
                self._t_probe += probe_period
        for it in intruders:
            while it.next_t < t1:
                if it.next_t >= t0 and it.next_t >= it.start and (it.end is None or it.next_t < it.end):
                    out.append((it.next_t, it.pkt))
                it.next_t += it.period_s
        with self._lock:
            self._intruders = [i for i in self._intruders if i.end is None or i.end > t1]
        out.sort(key=lambda x: x[0])
        return out

    def packets(self) -> Iterator[tuple[float, Any]]:
        last = time.time()
        while not self.stopped:
            self._stop.wait(0.05)
            now = time.time()
            for ts, pkt in self.step(last, now):
                yield ts, pkt
            last = now

    def status(self) -> dict:
        now = time.time()
        with self._lock:
            return {"source": self.name,
                    "injected": [{"label": i.kind, "remaining_s": None if i.end is None else round(i.end - now, 1)}
                                 for i in self._intruders if i.start <= now],
                    "noise_boost": now < self._noise_until}
