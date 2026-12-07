"""Live 802.11 monitor-mode sniffer (Scapy) + ``iw`` dual-band channel hopper.

Monitor-mode handling is ported from Prototype 1 (drone_radar_gui.py):

* If the interface is already in monitor mode (ARPHRD type 803) it is used
  as-is and left untouched on exit.
* If it is managed (type 1) and ``auto_monitor`` is on, NetworkManager is told
  to release it, it is switched to monitor mode, and on exit (normal stop,
  Ctrl+C, SIGTERM, or interpreter exit) it is switched back to managed and
  handed back to NetworkManager - your normal Wi-Fi reconnects by itself.

Requires root (raw sockets + ``iw``/``ip``):  ``sudo .venv/bin/python main.py --iface <monitor-capable adapter>``
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from sources.base import WiFiSource

logging.getLogger("scapy.runtime").setLevel(logging.ERROR)

# 1/6/11 first: the non-overlapping 2.4 GHz channels where Tello & most APs live.
DEFAULT_24 = [1, 6, 11, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13]
DEFAULT_5 = [36, 40, 44, 48, 149, 153, 157, 161, 165]

ARPHRD_ETHER = 1
ARPHRD_IEEE80211_RADIOTAP = 803


class WiFiLiveError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)


def _check(cmd: list[str]) -> None:
    try:
        r = _run(cmd)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WiFiLiveError(f"{' '.join(cmd)} failed: {exc}") from exc
    if r.returncode != 0:
        raise WiFiLiveError(f"{' '.join(cmd)} failed: {(r.stderr or r.stdout).strip() or r.returncode}")


def interface_type(iface: str) -> int:
    path = Path("/sys/class/net") / iface
    if not path.exists():
        raise WiFiLiveError(f"Wi-Fi interface '{iface}' does not exist (see `iw dev`)")
    return int((path / "type").read_text().strip())


def order_channels(ch24: Optional[list[int]], ch5: Optional[list[int]]) -> list[int]:
    """Put 1/6/11 first (most drone + AP traffic), keep the rest in given order."""
    c24 = list(ch24 if ch24 is not None else DEFAULT_24)
    pri = [c for c in (1, 6, 11) if c in c24]
    c24 = pri + [c for c in c24 if c not in pri]
    return c24 + list(ch5 if ch5 is not None else DEFAULT_5)


class MonitorMode:
    """Switch an interface into monitor mode and guarantee it is restored."""

    def __init__(self, iface: str, runner: Callable[[list[str]], None] = _check):
        self.iface = iface
        self._run = runner
        self._restore_needed = False
        self._lock = threading.Lock()
        self.changed = False

    def activate(self, auto: bool) -> None:
        t = interface_type(self.iface)
        if t == ARPHRD_IEEE80211_RADIOTAP:
            return
        if t != ARPHRD_ETHER:
            raise WiFiLiveError(f"'{self.iface}' has interface type {t}; expected managed (1) or monitor (803)")
        if not auto:
            raise WiFiLiveError(
                f"'{self.iface}' is in managed mode. Enable wifi.auto_monitor in settings.yaml, "
                f"or put it in monitor mode manually (see README).")
        self._restore_needed = True
        atexit.register(self.restore)
        try:
            if shutil.which("nmcli"):
                self._run(["nmcli", "device", "set", self.iface, "managed", "no"])
            self._run(["ip", "link", "set", self.iface, "down"])
            self._run(["iw", "dev", self.iface, "set", "type", "monitor"])
            self._run(["ip", "link", "set", self.iface, "up"])
            if interface_type(self.iface) != ARPHRD_IEEE80211_RADIOTAP:
                raise WiFiLiveError(f"'{self.iface}' did not enter monitor mode")
            self.changed = True
            print(f"[wifi] {self.iface} switched to monitor mode (normal Wi-Fi paused)", flush=True)
        except Exception:
            self.restore()
            raise

    def restore(self) -> list[str]:
        with self._lock:
            if not self._restore_needed:
                return []
            errors = []
            cmds = [["ip", "link", "set", self.iface, "down"],
                    ["iw", "dev", self.iface, "set", "type", "managed"],
                    ["ip", "link", "set", self.iface, "up"]]
            if shutil.which("nmcli"):
                cmds.append(["nmcli", "device", "set", self.iface, "managed", "yes"])
            for c in cmds:
                try:
                    self._run(c)
                except WiFiLiveError as exc:
                    errors.append(str(exc))
            self._restore_needed = bool(errors)
            if not errors and self.changed:
                print(f"[wifi] {self.iface} restored to managed mode (normal Wi-Fi reconnecting)", flush=True)
            for e in errors:
                print(f"[wifi] restore warning: {e}", flush=True)
            return errors


class ChannelHopper(threading.Thread):
    """Cycle channels with ``iw dev <iface> set channel``; prune ones the card rejects."""

    def __init__(self, iface: str, channels: list[int], dwell_s: float, stop: threading.Event,
                 setter: Optional[Callable[[str, int], bool]] = None):
        super().__init__(name="wifi-hopper", daemon=True)
        self.iface = iface
        self.channels = list(channels)
        self.dwell_s = dwell_s
        self.stop_event = stop
        self.pruned: list[int] = []
        self.current: Optional[int] = None
        self._set = setter or self._iw_set

    @staticmethod
    def _iw_set(iface: str, ch: int) -> bool:
        try:
            return _run(["iw", "dev", iface, "set", "channel", str(ch)], timeout=5).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def step(self, idx: int) -> int:
        """Tune to ``channels[idx]``; returns the next index.  Prunes on failure."""
        if not self.channels:
            return 0
        idx %= len(self.channels)
        ch = self.channels[idx]
        if self._set(self.iface, ch):
            self.current = ch
            return (idx + 1) % len(self.channels)
        self.channels.remove(ch)
        self.pruned.append(ch)
        print(f"[wifi] channel {ch} not supported by {self.iface} - pruned", flush=True)
        return idx

    def run(self) -> None:
        idx = 0
        while not self.stop_event.is_set():
            if not self.channels:
                self.stop_event.wait(1.0)
                continue
            before = len(self.channels)
            idx = self.step(idx)
            if len(self.channels) == before:
                self.stop_event.wait(self.dwell_s)


class WiFiLive(WiFiSource):
    name = "wifi-live"

    def __init__(self, interface: str = "wlan0", channels_24: Optional[list[int]] = None,
                 channels_5: Optional[list[int]] = None, dwell_s: float = 0.25, auto_monitor: bool = True,
                 queue_size: int = 5000):
        super().__init__()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", interface):
            raise WiFiLiveError(f"invalid interface name {interface!r}")
        self.iface = interface
        self.channels = order_channels(channels_24, channels_5)
        self.dwell_s = dwell_s
        self.auto_monitor = auto_monitor
        self.monitor = MonitorMode(interface)
        self.hopper: Optional[ChannelHopper] = None
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self.dropped = 0
        self.captured = 0
        self.last_error: Optional[str] = None

    def _preflight(self) -> None:
        if os.geteuid() != 0:
            raise WiFiLiveError("live Wi-Fi capture needs root: sudo .venv/bin/python main.py --iface <monitor-capable adapter>")
        for tool in ("iw", "ip"):
            if not shutil.which(tool):
                raise WiFiLiveError(f"'{tool}' not found (sudo pacman -S iw iproute2)")

    def _on_packet(self, pkt: Any) -> None:
        self.captured += 1
        try:
            self._q.put_nowait((float(pkt.time), pkt))
        except queue.Full:
            self.dropped += 1

    def _sniff_loop(self) -> None:
        from scapy.all import sniff  # imported lazily: heavy, and only needed live
        while not self.stopped:
            try:
                sniff(iface=self.iface, prn=self._on_packet, store=0, timeout=1,
                      stop_filter=lambda _p: self.stopped)
            except Exception as exc:  # noqa: BLE001
                if not self.stopped:
                    self.last_error = f"capture failed: {exc}"
                    self._q.put(None)  # wake the consumer so it can report
                return

    def packets(self) -> Iterator[tuple[float, Any]]:
        self._preflight()
        self.monitor.activate(self.auto_monitor)
        try:
            self.hopper = ChannelHopper(self.iface, self.channels, self.dwell_s, self._stop)
            self.hopper.start()
            sniffer = threading.Thread(target=self._sniff_loop, name="wifi-sniff", daemon=True)
            sniffer.start()
            print(f"[wifi] sniffing on {self.iface}: {len(self.channels)} channels, "
                  f"{self.dwell_s:.2f}s dwell", flush=True)
            while not self.stopped:
                try:
                    item = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    raise WiFiLiveError(self.last_error or "capture stopped")
                yield item
        finally:
            self._stop.set()
            if self.hopper:
                self.hopper.join(timeout=3)
            self.monitor.restore()

    def stop(self) -> None:
        super().stop()

    def status(self) -> dict:
        return {"source": self.name, "interface": self.iface,
                "channel": self.hopper.current if self.hopper else None,
                "channels": len(self.hopper.channels) if self.hopper else len(self.channels),
                "pruned": self.hopper.pruned if self.hopper else [],
                "captured": self.captured, "dropped": self.dropped, "error": self.last_error}
