"""Parser for ``hackrf_sweep`` CSV output (shared by live, hybrid and sim).

Each line looks like::

    2026-12-01, 11:13:00.123456, 2400000000, 2405000000, 500000.00, 20, -71.2, -70.9, ...

i.e. ``date, time, hz_low, hz_high, hz_bin_width, num_samples, dB...``.  A
complete sweep is a series of such lines; ``hackrf_sweep`` emits segments in
an interleaved (not strictly ascending) order, so a sweep boundary is detected
when a segment's ``hz_low`` repeats.  Bins are placed onto the band's fixed
grid; anything outside the band is dropped (``hackrf_sweep`` rounds the upper
edge up to a 20 MHz multiple) and uncovered bins stay ``NaN``.
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Iterable, Iterator, Optional

import numpy as np

from core.models import BandConfig, SweepFrame


def _parse_ts(date_s: str, time_s: str) -> Optional[float]:
    try:
        return datetime.strptime(f"{date_s.strip()} {time_s.strip()}",
                                 "%Y-%m-%d %H:%M:%S.%f").timestamp()
    except ValueError:
        try:
            return datetime.strptime(f"{date_s.strip()} {time_s.strip()}",
                                     "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            return None


def format_line(ts: float, hz_low: int, hz_high: int, bin_width: float, powers: Iterable[float],
                num_samples: int = 20) -> str:
    dt = datetime.fromtimestamp(ts)
    vals = ", ".join(f"{p:.2f}" for p in powers)
    return (f"{dt.strftime('%Y-%m-%d')}, {dt.strftime('%H:%M:%S.%f')}, {hz_low}, {hz_high}, "
            f"{bin_width:.2f}, {num_samples}, {vals}")


SPIKE_MIN_DB = 10.0


def lone_spike(hz_low: int, bin_w: float, vals: np.ndarray) -> Optional[tuple[float, float]]:
    """The strongest bin of one 5 MHz slice as (centre MHz, dB above the rest of the slice).

    The centre is interpolated between bins (to ~0.1 MHz for a clean tone), which the band's
    500 kHz grid cannot keep.  A spike in the two outermost bins of the slice cannot be measured.
    """
    k = int(np.argmax(vals))
    if k < 2 or k > vals.size - 3:
        return None
    a, b, c = (float(v) for v in vals[k - 1:k + 2])
    rest = np.concatenate((vals[:k - 2], vals[k + 3:]))
    margin = b - 10.0 * math.log10(float(np.mean(np.power(10.0, rest / 10.0))) + 1e-30)
    if not margin >= SPIKE_MIN_DB:                 # also drops NaN / -inf
        return None
    curve = a - 2.0 * b + c
    shift = 0.5 * (a - c) / curve if curve < 0 else 0.0
    return (hz_low + (k + 0.5 + shift) * bin_w) / 1e6, margin


class SweepParser:
    def __init__(self, band: BandConfig):
        self.band = band
        self._reset()
        self.sweep_index = 0
        self.bad_lines = 0

    def _reset(self) -> None:
        self._powers = np.full(self.band.num_bins, np.nan)
        self._seen_lows: set[int] = set()
        self._spikes: list[tuple[float, float]] = []
        self._ts: Optional[float] = None

    def _emit(self) -> Optional[SweepFrame]:
        if not self._seen_lows:
            return None
        frame = SweepFrame(band=self.band, timestamp=self._ts or time.time(),
                           powers_dbm=self._powers, sweep_index=self.sweep_index,
                           spikes=self._spikes)
        self.sweep_index += 1
        self._reset()
        return frame

    def feed(self, line: str) -> Optional[SweepFrame]:
        """Feed one CSV line; returns a completed frame when a sweep wraps."""
        parts = line.strip().split(",")
        if len(parts) < 7:
            if line.strip():
                self.bad_lines += 1
            return None
        try:
            hz_low = int(float(parts[2]))
            bin_w = float(parts[4])
            vals = np.array([float(x) for x in parts[6:]], dtype=float)
        except ValueError:
            self.bad_lines += 1
            return None

        done = None
        if hz_low in self._seen_lows:
            done = self._emit()
        if self._ts is None:
            self._ts = _parse_ts(parts[0], parts[1]) or time.time()
        self._seen_lows.add(hz_low)

        centers_mhz = (hz_low + (np.arange(vals.size) + 0.5) * bin_w) / 1e6
        idx = np.floor((centers_mhz - self.band.start_mhz) / self.band.bin_width_mhz).astype(int)
        ok = (idx >= 0) & (idx < self.band.num_bins)
        # hackrf_sweep may pick a bin width other than requested (e.g. 454.5 kHz
        # for -w 500000), so several input bins can land in one grid bin: keep
        # the strongest so a narrow hop is never overwritten by a noise bin.
        np.fmax.at(self._powers, idx[ok], vals[ok])
        if self.band.fhss and vals.size >= 9 and ok.any():
            spike = lone_spike(hz_low, bin_w, vals)
            if spike is not None:
                self._spikes.append(spike)
        return done

    def flush(self) -> Optional[SweepFrame]:
        return self._emit()

    def parse_lines(self, lines: Iterable[str]) -> Iterator[SweepFrame]:
        for ln in lines:
            f = self.feed(ln)
            if f is not None:
                yield f
        f = self.flush()
        if f is not None:
            yield f
