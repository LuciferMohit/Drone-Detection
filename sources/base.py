"""Abstract sensor sources.

Every RF source yields ``SweepFrame`` objects; every Wi-Fi source yields
``(timestamp, scapy_packet)`` tuples.  ``core/`` never knows which concrete
source is feeding it - this is the seam used to port to a Raspberry Pi with a
USB Wi-Fi adapter later.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Iterator

from core.models import SweepFrame

INJECT_KINDS = ("fhss", "vtx", "tello", "wifi_noise", "remote_id")


class _Stoppable:
    def __init__(self) -> None:
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()


class RFSource(_Stoppable, ABC):
    """Produces complete band sweeps."""

    name = "rf"

    @abstractmethod
    def frames(self) -> Iterator[SweepFrame]:
        """Yield frames until ``stop()`` is called (or the source ends)."""

    def supports_injection(self) -> bool:
        return False

    def inject(self, kind: str, duration_s: float | None = None) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {}


class WiFiSource(_Stoppable, ABC):
    """Produces 802.11 frames as ``(timestamp, scapy_packet)``."""

    name = "wifi"

    @abstractmethod
    def packets(self) -> Iterator[tuple[float, Any]]:
        """Yield packets until ``stop()`` is called (or the source ends)."""

    def supports_injection(self) -> bool:
        return False

    def inject(self, kind: str, duration_s: float | None = None) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {}
