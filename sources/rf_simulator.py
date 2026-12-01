"""Synthetic ``hackrf_sweep`` generator with drone / distractor scenarios.

The simulator renders each sweep as real ``hackrf_sweep`` CSV text (same
segment layout, interleaved order and rounding of the upper band edge) and then
parses it with the same ``SweepParser`` the live source uses, so the whole
ingest path is exercised.

Emitters (all additive in the linear power domain) are reusable by
``rf_hybrid`` to overlay drones on the live HackRF noise floor.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from core.models import BandConfig, SweepFrame
from sources.base import RFSource
from sources.hackrf_csv import SweepParser, format_line

SEGMENT_HZ = 5_000_000
TUNE_STEP_HZ = 20_000_000


def dbm_to_mw(dbm):
    return np.power(10.0, np.asarray(dbm, dtype=float) / 10.0)


def mw_to_dbm(mw):
    return 10.0 * np.log10(np.maximum(mw, 1e-30))


# --------------------------------------------------------------------------- #
# Emitters
# --------------------------------------------------------------------------- #
@dataclass
class Emitter:
    band: str
    start: float = 0.0
    end: Optional[float] = None
    label: str = ""

    def active(self, t: float) -> bool:
        return t >= self.start and (self.end is None or t < self.end)

    def render(self, freqs: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
        """Return additive power in mW for each bin."""
        raise NotImplementedError


@dataclass
class FHSSEmitter(Emitter):
    """Narrowband frequency hopper (ELRS / Crossfire / DJI control style)."""

    lo_mhz: float = 2400.5
    hi_mhz: float = 2479.5
    channel_step_mhz: float = 1.0
    power_dbm: float = -62.0
    hops_per_sweep: tuple[int, int] = (1, 3)
    width_mhz: float = 0.8
    label: str = "FHSS drone"

    def render(self, freqs, t, rng):
        out = np.zeros_like(freqs)
        n_ch = int((self.hi_mhz - self.lo_mhz) / self.channel_step_mhz) + 1
        for _ in range(int(rng.integers(self.hops_per_sweep[0], self.hops_per_sweep[1] + 1))):
            f0 = self.lo_mhz + int(rng.integers(0, n_ch)) * self.channel_step_mhz
            p = self.power_dbm + rng.normal(0, 3.0)
            sigma = self.width_mhz / 2.355
            shape = np.exp(-0.5 * ((freqs - f0) / sigma) ** 2)
            out += dbm_to_mw(p) * shape
        return out


@dataclass
class VTXEmitter(Emitter):
    """Sustained flat-top block (analog FM / digital FPV video downlink)."""

    center_mhz: float = 5800.0
    width_mhz: float = 20.0
    power_dbm: float = -65.0
    duty: float = 0.95
    fade_db: float = 0.0          # slow random fading (moving drone), std-dev in dB
    label: str = "5.8 GHz VTX"
    _fade: float = 0.0

    def render(self, freqs, t, rng):
        if self.fade_db:
            self._fade = 0.9 * self._fade + rng.normal(0, self.fade_db * 0.436)  # AR(1), stationary std = fade_db
        if rng.random() > self.duty:
            return np.zeros_like(freqs)
        half = self.width_mhz / 2
        d = np.abs(freqs - self.center_mhz)
        # Flat top with a steep 1 MHz roll-off at the edges.
        shape = np.where(d <= half - 0.5, 1.0, np.exp(-((d - (half - 0.5)) / 0.4) ** 2))
        ripple = rng.normal(0, 0.8, size=freqs.shape)
        return dbm_to_mw(self.power_dbm + self._fade + ripple) * shape


@dataclass
class WiFiDistractorEmitter(Emitter):
    """Bursty 20 MHz OFDM Wi-Fi traffic on fixed channels.

    Mimics what ``hackrf_sweep`` really sees: a packet is often only caught in
    some of the 5 MHz segments of a channel, and occasionally only as a narrow
    sliver at a segment edge.
    """

    channels_mhz: tuple[float, ...] = (2412.0, 2437.0, 2462.0)
    burst_prob: float = 0.4
    segment_visibility: float = 0.75
    fragment_prob: float = 0.15
    power_dbm: float = -58.0
    label: str = "Wi-Fi traffic"

    def render(self, freqs, t, rng):
        out = np.zeros_like(freqs)
        for c in self.channels_mhz:
            if rng.random() > self.burst_prob:
                continue
            p = self.power_dbm + rng.normal(0, 3.0)
            d = np.abs(freqs - c)
            shape = np.where(d <= 9.0, 1.0, np.where(d <= 11.0, 10 ** (-2.0 * (d - 9.0)), 0.0))
            seg_ids = np.floor((freqs - (freqs[0] - 0.25)) / 5.0).astype(int)
            visible = np.zeros_like(freqs, dtype=bool)
            for s in np.unique(seg_ids[shape > 0]):
                if rng.random() < self.segment_visibility:
                    visible |= seg_ids == s
            ripple = rng.normal(0, 1.0, size=freqs.shape)
            out += np.where(visible, dbm_to_mw(p + ripple) * shape, 0.0)
            if rng.random() < self.fragment_prob:
                # Sliver: packet started/ended mid-FFT, only 1-2 bins light up.
                idx = np.flatnonzero(d <= 9.0)
                k = int(rng.choice(idx))
                out[k:k + int(rng.integers(1, 3))] += dbm_to_mw(p - 3.0)
        return out


def make_emitter(kind: str, start: float, duration: Optional[float]) -> Optional[Emitter]:
    end = None if duration is None else start + duration
    if kind == "fhss":
        return FHSSEmitter(band="2.4", start=start, end=end)
    if kind == "vtx":
        return VTXEmitter(band="5.8", start=start, end=end)
    if kind == "wifi_noise":
        return WiFiDistractorEmitter(band="2.4", start=start, end=end)
    return None


DEFAULT_DURATIONS = {"fhss": 20.0, "vtx": 20.0, "wifi_noise": 30.0, "tello": 20.0, "remote_id": 20.0}


class EmitterSet:
    """Thread-safe collection of scheduled emitters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._emitters: list[Emitter] = []

    def add(self, em: Emitter) -> None:
        with self._lock:
            self._emitters.append(em)

    def clear(self) -> None:
        with self._lock:
            self._emitters.clear()

    def render(self, band: str, freqs: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
        out = np.zeros_like(freqs, dtype=float)
        with self._lock:
            self._emitters = [e for e in self._emitters if e.end is None or e.end > t]
            ems = [e for e in self._emitters if e.band == band and e.active(t)]
        for e in ems:
            out += e.render(freqs, t, rng)
        return out

    def describe(self, t: float) -> list[dict]:
        with self._lock:
            return [{"label": e.label, "band": e.band,
                     "remaining_s": None if e.end is None else round(e.end - t, 1)}
                    for e in self._emitters if e.active(t)]


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
class RFSimulator(RFSource):
    name = "rf-sim"

    def __init__(self, bands: list[BandConfig], sweep_rate_hz: float = 10.0,
                 noise_floor_dbm: float = -98.0, noise_sigma_db: float = 2.5,
                 seed: Optional[int] = None, realtime: bool = True):
        super().__init__()
        self.bands = {b.name: b for b in bands}
        self.sweep_rate_hz = sweep_rate_hz
        self.noise_floor_dbm = noise_floor_dbm
        self.noise_sigma_db = noise_sigma_db
        self.rng = np.random.default_rng(seed)
        self.realtime = realtime
        self.emitters = EmitterSet()
        self._parsers = {name: SweepParser(b) for name, b in self.bands.items()}
        self._ext_freqs = {name: self._extended_freqs(b) for name, b in self.bands.items()}
        self._lines_sent = 0

    # ---- scenario control ---------------------------------------------- #
    def add_emitter(self, em: Emitter) -> None:
        self.emitters.add(em)

    def supports_injection(self) -> bool:
        return True

    def inject(self, kind: str, duration_s: Optional[float] = None, start: Optional[float] = None) -> bool:
        start = time.time() if start is None else start
        dur = DEFAULT_DURATIONS.get(kind, 20.0) if duration_s is None else duration_s
        em = make_emitter(kind, start, dur)
        if em is None:
            return False
        self.emitters.add(em)
        return True

    # ---- generation ---------------------------------------------------- #
    @staticmethod
    def _extended_freqs(band: BandConfig) -> np.ndarray:
        """Bin centres hackrf_sweep would actually report (upper edge rounded up)."""
        lo = int(band.start_mhz * 1e6)
        span = int(band.stop_mhz * 1e6) - lo
        steps = max(1, math.ceil(span / TUNE_STEP_HZ))
        n = int(steps * TUNE_STEP_HZ / band.bin_width_hz)
        return (lo + (np.arange(n) + 0.5) * band.bin_width_hz) / 1e6

    def generate_csv_lines(self, band_name: str, t: float) -> list[str]:
        band = self.bands[band_name]
        freqs = self._ext_freqs[band_name]
        noise_dbm = self.rng.normal(self.noise_floor_dbm, self.noise_sigma_db, size=freqs.shape)
        total = mw_to_dbm(dbm_to_mw(noise_dbm) + self.emitters.render(band_name, freqs, t, self.rng))
        bins_per_seg = int(SEGMENT_HZ / band.bin_width_hz)
        lo_hz = int(band.start_mhz * 1e6)
        lines = []
        n_steps = len(freqs) // (bins_per_seg * 4)
        for step in range(n_steps):
            base = lo_hz + step * TUNE_STEP_HZ
            # hackrf_sweep emits two quarter-band segments per retune, interleaved.
            for off in (0, 2, 1, 3):
                seg_lo = base + off * SEGMENT_HZ
                i0 = (seg_lo - lo_hz) // int(band.bin_width_hz)
                vals = total[i0:i0 + bins_per_seg]
                lines.append(format_line(t, seg_lo, seg_lo + SEGMENT_HZ, band.bin_width_hz, vals))
        return lines

    def generate_frame(self, band_name: str, t: float) -> SweepFrame:
        parser = self._parsers[band_name]
        frame = None
        for ln in self.generate_csv_lines(band_name, t):
            parser.feed(ln)
        frame = parser.flush()
        assert frame is not None
        frame.timestamp = t  # keep exact simulated time (CSV has µs resolution)
        return frame

    def iter_frames(self, t0: float, duration_s: float) -> Iterator[SweepFrame]:
        """Simulated-time frames (no sleeping) - used by tests."""
        dt = 1.0 / (self.sweep_rate_hz * len(self.bands))
        t = t0
        names = list(self.bands)
        i = 0
        while t < t0 + duration_s:
            yield self.generate_frame(names[i % len(names)], t)
            i += 1
            t += dt

    def frames(self) -> Iterator[SweepFrame]:
        names = list(self.bands)
        period = 1.0 / (self.sweep_rate_hz * len(names))
        i = 0
        next_t = time.time()
        while not self.stopped:
            yield self.generate_frame(names[i % len(names)], time.time())
            i += 1
            if self.realtime:
                next_t += period
                delay = next_t - time.time()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_t = time.time()

    def status(self) -> dict:
        return {"source": self.name, "injected": self.emitters.describe(time.time())}
