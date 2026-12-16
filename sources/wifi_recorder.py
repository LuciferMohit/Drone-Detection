"""Wi-Fi evidence recorder: management frames -> ``wifi_frames_*.pcap``.

The raw sweep recorder only keeps the HackRF side of a field session.  This is
its Wi-Fi counterpart: every 802.11 *management* frame (beacons, probe
requests/responses, action frames - where drone names, vendor MACs and Remote
ID live) plus any frame that produced a detection is written, with its
radiotap header, to a pcap that Wireshark or Scapy can open.  After a test
this shows what a drone that was NOT recognised actually broadcast, so its
name or vendor prefix can be added.  Data frames are left out: they carry
other people's traffic and are not needed.

Same safety rules as ``raw_recorder``: rotated at ``max_file_mb``, oldest
files deleted above ``max_total_mb``, flushed every ``flush_s``, and
``write`` never raises - recording must not take detection down.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

PREFIX = "wifi_frames_"
MB = 1024 * 1024
DLT_IEEE802_11_RADIO = 127


def wifi_files(directory: str | os.PathLike) -> list[Path]:
    d = Path(directory)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.name.startswith(PREFIX) and p.name.endswith(".pcap"))


class WiFiFrameRecorder:
    def __init__(self, directory: str | os.PathLike, max_file_mb: float = 20.0,
                 max_total_mb: float = 512.0, flush_s: float = 2.0):
        self.directory = Path(directory)
        self.max_file_bytes = int(max_file_mb * MB)
        self.max_total_bytes = int(max_total_mb * MB)
        self.flush_s = flush_s
        self._lock = threading.Lock()
        self._writer: Any = None
        self.current: Optional[Path] = None
        self._bytes = 0
        self._last_flush = 0.0
        self.frames = 0
        self.last_error: Optional[str] = None

    @property
    def recording(self) -> bool:
        return self._writer is not None

    def start(self) -> Optional[Path]:
        with self._lock:
            if self._writer is None:
                try:
                    self._open_new()
                except Exception as exc:  # noqa: BLE001 - scapy missing, disk full...
                    self.last_error = f"Wi-Fi frame recording unavailable: {exc}"
                    print(f"[record] {self.last_error}", flush=True)
            return self.current

    def stop(self) -> None:
        with self._lock:
            self._close()

    def write(self, pkt: Any, matched: bool = False) -> None:
        """Record ``pkt`` if it is a management frame (or ``matched`` a drone vector)."""
        if self._writer is None:
            return
        try:
            from scapy.layers.dot11 import Dot11
            if not matched and not (pkt.haslayer(Dot11) and pkt[Dot11].type == 0):
                return
            with self._lock:
                if self._writer is None:
                    return
                self._writer.write(pkt)
                self.frames += 1
                self._bytes += len(getattr(pkt, "original", b"") or b"") + 16
                now = time.monotonic()
                if now - self._last_flush >= self.flush_s:
                    self._writer.flush()
                    self._last_flush = now
                if self._bytes >= self.max_file_bytes:
                    self._close()
                    self._open_new()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"Wi-Fi frame recording stopped: {exc}"
            print(f"[record] {self.last_error}", flush=True)
            with self._lock:
                self._close()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"recording": self._writer is not None,
                    "file": self.current.name if self.current else None,
                    "frames": self.frames, "error": self.last_error}

    # ------------------------------------------------------------------ #
    def _open_new(self) -> None:
        from scapy.utils import PcapWriter
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.directory / f"{PREFIX}{stamp}.pcap"
        n = 1
        while path.exists():
            path = self.directory / f"{PREFIX}{stamp}_{n:02d}.pcap"
            n += 1
        self._writer = PcapWriter(str(path), linktype=DLT_IEEE802_11_RADIO, sync=False)
        self._writer.write_header(None)
        self.current = path
        self._bytes = 0
        self._last_flush = time.monotonic()
        self.last_error = None
        self._prune()

    def _close(self) -> None:
        w, self._writer = self._writer, None
        if w is not None:
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass

    def _prune(self) -> None:
        files = wifi_files(self.directory)
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= self.max_total_bytes:
                break
            if p == self.current:
                continue
            try:
                size = p.stat().st_size
                p.unlink()
                total -= size
            except OSError:
                pass
