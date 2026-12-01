"""Abstract alert sink.

Phase 1 ships ``DesktopAlert`` (console + laptop speaker).  The Raspberry Pi
port will add e.g. ``GPIOAlert`` (relay -> siren, status LEDs) implementing
this same interface - the engine never needs to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.models import DetectionEvent


class AlertSink(ABC):
    muted: bool = False

    @abstractmethod
    def on_detection(self, event: DetectionEvent) -> None:
        """A new drone detection became active."""

    @abstractmethod
    def on_clear(self) -> None:
        """All detections have expired - vicinity is clear."""

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def close(self) -> None:
        pass


class MultiSink(AlertSink):
    """Fan out to several sinks (e.g. desktop + GPIO)."""

    def __init__(self, sinks: list[AlertSink]):
        self.sinks = sinks

    def on_detection(self, event: DetectionEvent) -> None:
        for s in self.sinks:
            s.on_detection(event)

    def on_clear(self) -> None:
        for s in self.sinks:
            s.on_clear()

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        for s in self.sinks:
            s.set_muted(muted)

    def close(self) -> None:
        for s in self.sinks:
            s.close()
