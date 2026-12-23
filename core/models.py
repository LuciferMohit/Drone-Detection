"""Shared data models for the drone detection pipeline.

These dataclasses are the *only* contract between hardware/simulation sources
(``sources/``), the detection logic (``core/``), alert sinks (``alerts/``) and
the UI (``ui/``).  Nothing in ``core`` imports anything from ``sources``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class BandConfig:
    """A fixed frequency grid that every sweep of a band is mapped onto."""

    name: str                 # e.g. "2.4" or "5.8"
    start_mhz: float
    stop_mhz: float
    bin_width_hz: float = 500_000.0
    fhss: bool = True         # run the FHSS control-link detector on this band
    vtx: bool = False         # run the wideband VTX / downlink detector on this band
    burst: bool = False       # run the bursty digital-link detector on this band
    sparse: bool = False      # run the sparse fixed-channel detector on this band (5.8 GHz)
    link: bool = False        # run the time-averaged digital-link (OFDM block) detector on this band

    @property
    def bin_width_mhz(self) -> float:
        return self.bin_width_hz / 1e6

    @property
    def num_bins(self) -> int:
        return int(round((self.stop_mhz - self.start_mhz) / self.bin_width_mhz))

    def bin_centers_mhz(self) -> np.ndarray:
        bw = self.bin_width_mhz
        return self.start_mhz + (np.arange(self.num_bins) + 0.5) * bw


@dataclass
class SweepFrame:
    """One complete ``hackrf_sweep`` pass over a band, on the band's fixed grid.

    ``powers_dbm`` has length ``band.num_bins``; bins the sweep did not cover
    are ``NaN``.
    """

    band: BandConfig
    timestamp: float
    powers_dbm: np.ndarray
    sweep_index: int = 0
    # Lone narrow spikes, measured finer than the grid: (centre MHz, dB above the rest of its
    # 5 MHz slice).  Filled in by sources/hackrf_csv.py; used to tell an RC link from Bluetooth.
    spikes: list[tuple[float, float]] = field(default_factory=list)

    @property
    def freqs_mhz(self) -> np.ndarray:
        return self.band.bin_centers_mhz()


@dataclass
class WiFiHit:
    """A single 802.11 frame that matched at least one drone vector."""

    timestamp: float
    mac: str                          # transmitter / matched address
    vectors: list[str]                # subset of {"OUI", "SSID", "RemoteID"}
    vendor: Optional[str] = None      # OUI vendor label, if any
    ssid: Optional[str] = None
    channel: Optional[int] = None
    rssi_dbm: Optional[float] = None
    frame_type: str = ""              # "Beacon", "ProbeResp", "ProbeReq", ...
    remote_id: Optional[dict[str, Any]] = None
    context: str = "transmitter"      # how the drone MAC appeared: transmitter / BSSID / receiver


@dataclass
class RFDetection:
    """Raw output of the RF classifier for one sweep."""

    kind: str                         # "FHSS", "RCLINK", "VTX", "CARRIER", "BURST", "SPARSE", "LINK" or "HOPLINK"
    band: str
    center_mhz: float
    bandwidth_mhz: float
    peak_dbm: float
    timestamp: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionEvent:
    """An aggregated, de-duplicated detection tracked by the engine."""

    key: str
    source: str                       # "RF" or "Wi-Fi"
    type: str                         # human readable, e.g. "FHSS control link"
    freq_label: str                   # e.g. "2400-2480 MHz" or "ch 6"
    rssi_dbm: Optional[float]
    first_seen: float
    last_seen: float
    count: int = 1
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, now: Optional[float] = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        return {
            "key": self.key,
            "source": self.source,
            "type": self.type,
            "freq": self.freq_label,
            "rssi_dbm": None if self.rssi_dbm is None else round(float(self.rssi_dbm), 1),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "age_s": round(max(0.0, now - self.last_seen), 1),
            "count": self.count,
            "details": self.details,
        }
