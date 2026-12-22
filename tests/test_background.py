"""The disk must never hold up the receiver (core/background.py)."""
from __future__ import annotations

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.background import BackgroundWriter, BufferedLines  # noqa: E402


class StuckDisk:
    recording = True

    def __init__(self):
        self.free, self.lines = threading.Event(), []

    def write_line(self, line):
        self.free.wait(10)
        self.lines.append(line)


def test_a_stuck_disk_does_not_hold_up_the_reader_and_nothing_is_lost():
    disk = StuckDisk()
    rec = BufferedLines(disk)
    t0 = time.monotonic()
    for i in range(5000):
        rec.write_line(str(i))
    assert time.monotonic() - t0 < 1.0 and disk.lines == []
    assert rec.writer.drain(0.05) is False
    disk.free.set()
    assert rec.writer.drain(5.0) and disk.lines == [str(i) for i in range(5000)]
    disk.recording = False
    rec.write_line("late")
    assert rec.writer.drain(1.0) and len(disk.lines) == 5000


def test_memory_is_bounded_and_a_failed_write_does_not_end_the_thread():
    gate, seen = threading.Event(), []

    def write(x):
        gate.wait(10)
        if x == 1:
            raise OSError("disk full")
        seen.append(x)

    w = BackgroundWriter(write, max_items=10)
    for i in range(50):
        w.put(i)
    assert w.dropped >= 39
    gate.set()
    assert w.drain(5.0) and seen[0] == 0 and 1 not in seen and 2 in seen
