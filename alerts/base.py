"""Abstract alert sink.

``DesktopAlert`` (console + speaker) and ``GPIOAlert`` (Raspberry Pi LEDs,
buzzer, siren relay) implement this interface - the engine never changes.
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

    def on_possible(self, event: DetectionEvent) -> None:
        """A weak, unconfirmed detection (e.g. a 2.4 GHz hopper that may be
        Bluetooth) became active.  Must not sound the alarm."""

    def on_downgrade(self) -> None:
        """Every confirmed detection expired but weak ones remain: stop the
        alarm without declaring the vicinity clear."""

    def on_offline(self) -> None:
        """Every enabled sensor is dead or stale: the unit is blind.  Must not
        sound the alarm, but must stop showing "clear"."""

    def on_degraded(self, failed: list[str]) -> None:
        """Some sensors (``failed``, e.g. ["RF"]) are dead/stale; the rest still scan."""

    def on_recovered(self) -> None:
        """All enabled sensors are delivering data again."""

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def close(self) -> None:
        pass


class MultiSink(AlertSink):
    """Fan out to several sinks (e.g. desktop + GPIO)."""

    def __init__(self, sinks: list[AlertSink]):
        self.sinks = sinks

    @property
    def muted(self) -> bool:  # type: ignore[override]
        # Children re-arm themselves when the vicinity clears; reflect that.
        return any(getattr(s, "muted", False) for s in self.sinks)

    @muted.setter
    def muted(self, value: bool) -> None:
        pass

    def on_detection(self, event: DetectionEvent) -> None:
        for s in self.sinks:
            s.on_detection(event)

    def on_clear(self) -> None:
        for s in self.sinks:
            s.on_clear()

    def on_possible(self, event: DetectionEvent) -> None:
        for s in self.sinks:
            s.on_possible(event)

    def on_downgrade(self) -> None:
        for s in self.sinks:
            s.on_downgrade()

    def on_offline(self) -> None:
        for s in self.sinks:
            s.on_offline()

    def on_degraded(self, failed: list[str]) -> None:
        for s in self.sinks:
            s.on_degraded(failed)

    def on_recovered(self) -> None:
        for s in self.sinks:
            s.on_recovered()

    def set_muted(self, muted: bool) -> None:
        for s in self.sinks:
            s.set_muted(muted)

    def close(self) -> None:
        for s in self.sinks:
            s.close()
