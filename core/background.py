"""Slow writes (recordings, logs) on their own thread.

The HackRF reader thread must never wait for the disk: while it waits, hackrf_sweep's
output pipe fills up and the detector is blind.  Field, 22 Dec 2026: with a package being
installed on the Pi's USB pendrive, 213 of 639 seconds were lost that way, up to 24 s at
a time.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Optional


class BackgroundWriter:
    """``put`` never blocks; one daemon thread calls ``write(item)`` in order.  When the
    disk is stuck for so long that ``max_items`` wait, new items are dropped and counted."""

    def __init__(self, write: Callable[[Any], None], max_items: int = 200_000, poll_s: float = 0.1,
                 name: str = "writer"):
        self._write, self.max_items, self.poll_s, self.name = write, int(max_items), poll_s, name
        self._items: deque[Any] = deque()
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.Lock()
        self.dropped = 0

    def put(self, item: Any) -> None:
        if len(self._items) >= self.max_items:
            if self.dropped == 0:
                print(f"[{self.name}] the disk is too slow - some data is not being saved (detection goes on)", flush=True)
            self.dropped += 1
            return
        self._items.append(item)
        if self._thread is None:
            with self._start_lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
                    self._thread.start()

    def _run(self) -> None:
        while True:
            while self._items:
                try:
                    self._write(self._items[0])
                except Exception as exc:  # noqa: BLE001 - a failed write must not end the thread
                    print(f"[{self.name}] {type(exc).__name__}: {exc}", flush=True)
                self._items.popleft()       # only now: drain() waits for the write itself
            time.sleep(self.poll_s)

    def drain(self, timeout: float = 3.0) -> bool:
        """Wait until everything put so far is written; False if that took too long."""
        end = time.monotonic() + timeout
        while self._items:
            if time.monotonic() > end:
                return False
            time.sleep(0.01)
        return True


class BufferedLines:
    """What the HackRF source sees as its recorder: ``write_line`` returns at once."""

    def __init__(self, recorder: Any):
        self.recorder = recorder
        self.writer = BackgroundWriter(recorder.write_line, name="record")

    def write_line(self, line: str) -> None:
        if self.recorder.recording:
            self.writer.put(line)
