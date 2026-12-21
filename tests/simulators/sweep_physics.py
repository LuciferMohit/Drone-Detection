"""Signal-level model of ``hackrf_sweep``: IQ samples in, the tool's dB bins out.

The bin-level simulator (rf_simulator.py) cannot answer "how weak a signal can the
detector see", because that depends on how many samples ``hackrf_sweep`` analyses.
This module follows the real tool and firmware (greatscottgadgets/hackrf,
``hackrf_sweep.c`` ``rx_callback`` and ``usb_api_sweep.c``):

* 20 Msps; one tuning every 3 blocks of 8192 samples (2 thrown away while the
  synthesiser settles, 1 kept) = 1.2288 ms per tuning, two tunings per 20 MHz step;
* the LO sits at ``f + 7.5 MHz``; one Hann-windowed FFT of the LAST ``N`` samples of
  the kept block; power ``|X/N|^2``; bins ``[1+5N/8 ...]`` are written as
  ``[f, f+5 MHz]`` and ``[1+N/8 ...]`` as ``[f+10, f+15 MHz]``;
* ``N = 20e6 / bin_width`` rounded up until ``(N + 4) % 8 == 0``: 44 samples
  (2.2 us) for ``-w 500000``, 8100 samples (405 us) for ``-w 2470``.

Emitters, gated by an on/off schedule:

* ``ofdm``  - band-limited Gaussian noise: a good stand-in for OFDM and, at this
  resolution, for LoRa-chirp / GFSK bursts.  ``level_db`` = its power density over
  the receiver noise density while it is on (in-band SNR).
* ``dsss``  - 802.11b (1-11 Mbit/s, beacons): 11 Mchip/s, a rounded sinc^2 spectrum
  22 MHz between nulls.  ``level_db`` = in-band SNR at its centre.
* ``tone``  - a CW carrier.  ``level_db`` = its power over the noise power in 500 kHz.
* ``fmvideo`` - an analog FPV transmitter: a constant-envelope carrier frequency-
  modulated by a PAL-like line (sync tip, porch, a dull picture).  Like the real
  5840 MHz capture (Zenodo 19870020) most of its power sits within ~1 MHz, with the
  sync tips about 2 MHz below at about -10 dB.  ``level_db`` as for a tone.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterator, Optional

import numpy as np

FS = 20_000_000.0
BLOCK = 8192
T_BLOCK = BLOCK / FS
T_TUNE = 3 * T_BLOCK                 # firmware: throwaway_buffers = 2, then one kept block
LEVEL_OFFSET_DB = -42.0              # puts the 44-point noise floor near a real HackRF's (-62 dB)


def fft_size_for(bin_hz: float) -> int:
    n = int(FS // bin_hz)
    if not 4 <= n <= 8180:
        raise ValueError("hackrf_sweep accepts bin widths 2445 Hz - 5 MHz")
    while (n + 4) % 8:
        n += 1
    return n


# --------------------------------------------------------------------------- #
# Schedules: sample times (s) -> centre frequency in MHz, NaN while off
# --------------------------------------------------------------------------- #
def always(center_mhz: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda t: np.full(t.shape, center_mhz)


def periodic(center_mhz: float, period_s: float, duty: float, phase_s: float = 0.0,
             start_s: float = 0.0, stop_s: float = np.inf) -> Callable[[np.ndarray], np.ndarray]:
    """TDD-style link: on for ``duty`` of every ``period_s``."""
    def f(t: np.ndarray) -> np.ndarray:
        on = (((t + phase_s) % period_s) < duty * period_s) & (t >= start_s) & (t < stop_s)
        return np.where(on, center_mhz, np.nan)
    return f


def random_bursts(center_mhz: float, duty: float, mean_len_s: float, horizon_s: float,
                  rng: np.random.Generator, start_s: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    """CSMA-like traffic (Wi-Fi): bursts of random length at random times."""
    n = max(1, int(duty * horizon_s / mean_len_s))
    starts = np.sort(rng.uniform(start_s, horizon_s, n))
    ends = starts + rng.exponential(mean_len_s, n).clip(60e-6, 6e-3)

    def f(t: np.ndarray) -> np.ndarray:
        i = np.searchsorted(starts, t, side="right") - 1
        on = (i >= 0) & (t < ends[np.maximum(i, 0)])
        return np.where(on, center_mhz, np.nan)
    return f


def hopper(channels_mhz: np.ndarray, hop_s: float, on_s: float, rng: np.random.Generator,
           start_s: float = 0.0, stop_s: float = np.inf, packet_s: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    """Frequency hopper: a new pseudo-random channel every ``hop_s``.  It transmits for
    the first ``on_s`` of each slot, or - with ``packet_s`` - for the first ``on_s`` of
    every ``packet_s`` inside the slot (ELRS 250 Hz: 4 packets of 3.3 ms per 16 ms hop;
    Bluetooth: one packet per 625 us ... 3.75 ms slot)."""
    table = rng.permutation(np.asarray(channels_mhz, dtype=float))
    seq = table[rng.integers(0, table.size, 1 << 16)]

    def f(t: np.ndarray) -> np.ndarray:
        slot = np.floor(t / hop_s).astype(np.int64)
        ch = seq[slot % seq.size]
        inside = t - slot * hop_s
        if packet_s > 0:
            inside = inside % packet_s
        on = (inside < on_s) & (t >= start_s) & (t < stop_s)
        return np.where(on, ch, np.nan)
    return f


def _video_line(rng: np.random.Generator, n: int = 6400) -> tuple[np.ndarray, float]:
    """One 64 us PAL-like line as a modulating waveform in [-1, 1] and its running
    integral (for the FM phase), sampled every 10 ns."""
    tau = (np.arange(n) + 0.5) * LINE_S / n
    v = np.full(n, -0.4)                                   # blanking level (porches)
    v[tau < 4.7e-6] = -1.0                                 # sync tip
    act = (tau >= 10.4e-6) & (tau < 62.5e-6)
    k = int(act.sum())
    pic = np.convolve(rng.uniform(-0.4, -0.2, k // 40 + 2).repeat(40)[:k], np.ones(25) / 25, mode="same")
    v[act] = pic
    return np.concatenate(([0.0], np.cumsum(v) * LINE_S / n)), LINE_S / n


LINE_S = 64e-6


@dataclass
class Emitter:
    schedule: Callable[[np.ndarray], np.ndarray]
    bw_mhz: float = 10.0
    level_db: float = 10.0
    kind: str = "ofdm"                 # ofdm | dsss | tone | fmvideo
    span_mhz: Optional[tuple[float, float]] = None   # all frequencies it can occupy (speeds up the simulation)
    dev_mhz: float = 3.3               # fmvideo: peak deviation (sync tip 2 MHz below blanking)
    name: str = ""


# --------------------------------------------------------------------------- #
# The receiver
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    """One output record of hackrf_sweep: a 5 MHz segment."""
    t: float
    hz_low: int
    bin_hz: float
    db: np.ndarray

    def csv(self) -> str:
        dt = datetime.fromtimestamp(self.t)
        vals = ", ".join(f"{v:.2f}" for v in self.db)
        return (f"{dt:%Y-%m-%d}, {dt:%H:%M:%S.%f}, {self.hz_low}, {self.hz_low + 5_000_000}, "
                f"{self.bin_hz:.2f}, {self.db.size * 4}, {vals}")

    def binary(self) -> bytes:
        body = self.db.astype("<f4").tobytes()
        return struct.pack("<IQQ", 16 + len(body), self.hz_low, self.hz_low + 5_000_000) + body


@dataclass
class SweepSim:
    """``hackrf_sweep -f lo:hi [-f ...] -w bin_hz`` over simulated emitters."""
    ranges: list[tuple[int, int]]
    bin_hz: float = 500_000.0
    emitters: list[Emitter] = field(default_factory=list)
    seed: int = 1
    t0: float = 1_800_000_000.0
    idle_tunings: int = 0              # extra tunings per sweep spent on bands we do not simulate

    def __post_init__(self) -> None:
        self.n = fft_size_for(self.bin_hz)
        self.rng = np.random.default_rng(self.seed)
        self.window = 0.5 * (1.0 - np.cos(2 * np.pi * np.arange(self.n) / (self.n - 1)))
        self.freq = np.fft.fftfreq(self.n, 1 / FS)
        self.tunings = []
        for lo, hi in self.ranges:
            steps = max(1, -(-(hi - lo) // 20))
            for s in range(steps):
                self.tunings += [lo + 20 * s, lo + 20 * s + 5]
        self.sweep_s = (len(self.tunings) + self.idle_tunings) * T_TUNE
        self.k = 0                     # tunings done so far
        self._line = None

    def _iq(self, lo_hz: float, t: np.ndarray) -> np.ndarray:
        n = self.n
        x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)
        for em in self.emitters:
            if em.span_mhz is not None and (em.span_mhz[1] * 1e6 < lo_hz - FS / 2 or em.span_mhz[0] * 1e6 > lo_hz + FS / 2):
                continue
            c = em.schedule(t)
            live = ~np.isnan(c)
            if not live.any():
                continue
            for center in np.unique(c[live]):
                off = center * 1e6 - lo_hz
                if abs(off) > FS / 2 + max(em.bw_mhz, 2 * em.dev_mhz if em.kind == "fmvideo" else 0) * 5e5:
                    continue
                on = c == center
                if em.kind in ("ofdm", "dsss"):
                    half = 11e6 if em.kind == "dsss" else em.bw_mhz * 5e5
                    sel = np.abs(self.freq - off) <= half
                    if not sel.any():
                        continue
                    spec = np.zeros(n, dtype=complex)
                    m = int(sel.sum())
                    spec[sel] = ((self.rng.standard_normal(m) + 1j * self.rng.standard_normal(m))
                                 * np.sqrt(n * 10 ** (em.level_db / 10) / 2))
                    if em.kind == "dsss":
                        spec[sel] *= np.abs(np.sinc((self.freq[sel] - off) / 11e6))
                    sig = np.fft.ifft(spec)
                else:
                    amp = np.sqrt(10 ** (em.level_db / 10) * 0.5e6 / FS)
                    phase = 2 * np.pi * (off * (t - t[0]) + self.rng.random())
                    if em.kind == "fmvideo":
                        if self._line is None:
                            self._line = _video_line(np.random.default_rng(7))
                        cum, dt = self._line
                        line = np.floor(t / LINE_S)
                        tau = t - line * LINE_S
                        phase = phase + 2 * np.pi * em.dev_mhz * 1e6 * (
                            (line - line[0]) * cum[-1] + np.interp(tau, np.arange(cum.size) * dt, cum))
                    sig = amp * np.exp(1j * phase)
                x = x + np.where(on, sig, 0)
        return x

    def tuning(self) -> list[Record]:
        """Advance one tuning and return its two records.  Emitter schedules use time
        in seconds since the start of the simulation (not the wall-clock ``t0``, whose
        float precision is coarser than one sample)."""
        idx = self.k % len(self.tunings)
        sweep = self.k // len(self.tunings)
        t_end = sweep * self.sweep_s + (idx + 1) * T_TUNE
        f = self.tunings[idx]
        self.k += 1
        t = t_end - (self.n - np.arange(self.n)) / FS          # the last N samples of the kept block
        x = self._iq((f + 7.5) * 1e6, t)
        spec = np.fft.fft(x * self.window) / self.n
        with np.errstate(divide="ignore"):
            pwr = 10 * np.log10(spec.real ** 2 + spec.imag ** 2) + LEVEL_OFFSET_DB
        q, n = self.n // 4, self.n
        ts = self.t0 + sweep * self.sweep_s                    # hackrf_sweep stamps a sweep once
        bw = FS / n
        return [Record(ts, f * 1_000_000, bw, pwr[1 + 5 * n // 8: 1 + 5 * n // 8 + q]),
                Record(ts, (f + 10) * 1_000_000, bw, pwr[1 + n // 8: 1 + n // 8 + q])]

    def records(self, seconds: float) -> Iterator[Record]:
        total = int(seconds / self.sweep_s) * len(self.tunings)
        for _ in range(total):
            yield from self.tuning()
