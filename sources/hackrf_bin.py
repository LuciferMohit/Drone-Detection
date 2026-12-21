"""Integrate mode: read ``hackrf_sweep -B`` (binary) with a LONG FFT and fold the
fine bins back onto the band's 500 kHz grid.

Why.  For every tuning the HackRF delivers one block of 8192 samples (410 us at
20 Msps), but ``hackrf_sweep`` only transforms the LAST ``N`` samples of it, where
``N = 20e6 / bin_width`` (hackrf_sweep.c, ``rx_callback``).  With the usual
``-w 500000`` that is 44 samples = 2.2 us: 99.5 % of the received signal is thrown
away, every bin is one noisy snapshot (+-5.6 dB) and a burst looks ragged.  With
``-w 2470`` the FFT has 8100 points and covers 405 us; summing the ~202 fine bins
that fall into one 500 kHz bin gives the power received during the WHOLE block:

* 184 x more signal per look, noise spread 5.6 dB -> ~0.45 dB, so thresholds can
  drop from 12-20 dB to 2-3 dB (see config/integrate.yaml);
* an OFDM burst becomes a smooth block whose true width can be measured.

Binary record layout (native byte order, little-endian on the Pi and on x86):
``uint32 length (= 16 + 4 n)``, ``uint64 hz_low``, ``uint64 hz_high``, ``float32[n]``
dB values, ``n = N / 4`` (each record is one 5 MHz segment).  There is no timestamp
in binary mode, so sweeps are stamped on arrival.

Nothing here needs a HackRF: the reader works on any byte stream.
"""

from __future__ import annotations

import struct
import time
from typing import Iterator, Optional

import numpy as np

from core.models import BandConfig, SweepFrame

HEADER = struct.Struct("<IQQ")
SAMPLE_RATE = 20_000_000
MIN_BIN_HZ, MAX_BIN_HZ = 2445, 5_000_000
_LN10_10 = np.float32(np.log(10.0) / 10.0)


def fft_size_for(bin_hz: float) -> int:
    """The FFT length ``hackrf_sweep -w bin_hz`` uses (same arithmetic as the tool)."""
    if not MIN_BIN_HZ <= bin_hz <= MAX_BIN_HZ:
        raise ValueError(f"fft_bin_hz must be {MIN_BIN_HZ}-{MAX_BIN_HZ} Hz (hackrf_sweep limit), got {bin_hz}")
    n = int(SAMPLE_RATE // int(bin_hz))
    while (n + 4) % 8:
        n += 1
    return n


class RecordReader:
    """Incremental parser for the ``hackrf_sweep -B`` byte stream.

    ``feed`` yields BATCHES - ``(hz_low[k], hz_high[k], dB[k, n])`` for ``k`` complete
    records of equal length - so the folding below is one numpy call per chunk read
    from the pipe, not one per record (this is what keeps a Raspberry Pi ahead of
    the 1630 records a second).
    """

    MAX_VALUES = 8180 // 4 + 8

    def __init__(self) -> None:
        self._buf = bytearray()
        self.records = 0

    def feed(self, data: bytes) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        buf = self._buf
        buf += data
        pos = 0
        while len(buf) - pos >= HEADER.size:
            length, lo, hi = HEADER.unpack_from(buf, pos)
            n = (length - 16) // 4
            if length < 20 or (length - 16) % 4 or n > self.MAX_VALUES or hi <= lo:
                raise ValueError(f"not a hackrf_sweep binary record (length field {length})")
            size = 4 + length
            k = (len(buf) - pos) // size
            if k == 0:
                break
            dt = np.dtype([("len", "<u4"), ("lo", "<u8"), ("hi", "<u8"), ("v", "<f4", (n,))])
            arr = np.frombuffer(bytes(buf[pos: pos + k * size]), dtype=dt)
            same = arr["len"] == length
            if not same.all():                     # a record of another length follows: stop before it
                k = int(np.argmin(same))
                arr = arr[:k]
            pos += k * size
            self.records += k
            yield arr["lo"], arr["hi"], arr["v"]
        del buf[:pos]

    def records_of(self, data: bytes) -> Iterator[tuple[int, int, np.ndarray]]:
        """One ``(hz_low, hz_high, dB values)`` per record (tests, slow path)."""
        for lows, highs, vals in self.feed(data):
            for i in range(lows.size):
                yield int(lows[i]), int(highs[i]), vals[i]


_STARTS: dict[tuple[int, int, int], np.ndarray] = {}


def fold_aligned(vals: np.ndarray, seg_hz: int, bin_hz: float) -> np.ndarray:
    """Fold ``dB[k, n]`` fine-bin records that START ON A GRID EDGE into
    ``dB[k, seg_hz / bin_hz]``: the dB of the summed linear power per grid bin."""
    n = vals.shape[-1]
    key = (n, int(seg_hz), int(bin_hz))
    starts = _STARTS.get(key)
    if starts is None:
        idx = np.floor((np.arange(n) + 0.5) * (seg_hz / n) / bin_hz + 1e-9).astype(int)
        starts = _STARTS[key] = np.flatnonzero(np.diff(idx, prepend=-1))
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.add.reduceat(np.exp(vals * _LN10_10), starts, axis=-1).astype(float))


class BandFolder:
    """Folds fine-bin records of one band onto its grid and assembles sweeps.

    A grid bin's value is the dB of the SUM of the linear powers of the fine bins
    whose centres fall inside it, i.e. the power received in that 500 kHz during
    the block.  A sweep is complete when a segment's ``hz_low`` repeats.
    """

    def __init__(self, band: BandConfig):
        self.band = band
        self.sweep_index = 0
        self._maps: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._grids: dict[tuple[int, int], np.ndarray] = {}
        self._reset()

    def _reset(self) -> None:
        self._powers = np.full(self.band.num_bins, np.nan)
        self._seen: set[int] = set()
        self._ts: Optional[float] = None

    def _map(self, lo: int, hi: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        key = (lo, hi, n)
        m = self._maps.get(key)
        if m is None:
            centers = lo + (np.arange(n) + 0.5) * ((hi - lo) / n)
            idx = np.floor((centers / 1e6 - self.band.start_mhz) / self.band.bin_width_mhz + 1e-9).astype(int)
            starts = np.flatnonzero(np.diff(idx, prepend=idx[0] - 1))
            m = (starts, idx[starts])
            if len(self._maps) < 512:
                self._maps[key] = m
        return m

    def grid_aligned(self, lo: int, m: int) -> Optional[np.ndarray]:
        """Grid indices of a record that starts at ``lo`` Hz and folds to ``m`` bins, or
        ``None`` if it does not start on a grid edge (then use ``fold``)."""
        g = self._grids.get((lo, m))
        if g is None:
            exact = (lo / 1e6 - self.band.start_mhz) / self.band.bin_width_mhz
            if abs(exact - round(exact)) > 1e-6:
                return None
            g = np.arange(int(round(exact)), int(round(exact)) + m)
            if len(self._grids) < 512:
                self._grids[(lo, m)] = g
        return g

    def fold(self, lo: int, hi: int, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(grid indices, dB per grid bin)`` for one record (indices may lie outside the band)."""
        starts, grid = self._map(lo, hi, vals.size)
        lin = np.exp(vals * _LN10_10)
        with np.errstate(divide="ignore"):
            return grid, 10.0 * np.log10(np.add.reduceat(lin, starts).astype(float))

    def feed(self, lo: int, hi: int, vals: np.ndarray, now: Optional[float] = None,
             folded: Optional[tuple[np.ndarray, np.ndarray]] = None) -> Optional[SweepFrame]:
        done = None
        if lo in self._seen:
            done = self.flush()
        if self._ts is None:
            self._ts = time.time() if now is None else now
        self._seen.add(lo)
        grid, db = folded if folded is not None else self.fold(lo, hi, vals)
        ok = (grid >= 0) & (grid < self.band.num_bins)
        self._powers[grid[ok]] = db[ok]
        return done

    def flush(self) -> Optional[SweepFrame]:
        if not self._seen:
            return None
        frame = SweepFrame(band=self.band, timestamp=self._ts or time.time(),
                           powers_dbm=self._powers, sweep_index=self.sweep_index)
        self.sweep_index += 1
        self._reset()
        return frame


def folded_csv_line(ts: float, lo: int, grid: np.ndarray, db: np.ndarray, band: BandConfig, fft_size: int,
                    stamp: Optional[str] = None) -> str:
    """One folded record as a ``hackrf_sweep`` CSV line, so integrate-mode recordings
    replay with the normal tools.  The ``num_samples`` column carries the FFT size.
    ``stamp`` = ``csv_stamp(ts)``, to format the time once for many lines."""
    bw = band.bin_width_hz
    f0 = int(round((band.start_mhz + int(grid[0]) * band.bin_width_mhz) * 1e6))
    vals = ", ".join(["%.2f" % v for v in db.tolist()])
    return f"{stamp or csv_stamp(ts)}, {f0}, {f0 + int(round(bw * grid.size))}, {bw:.2f}, {fft_size}, {vals}"


def csv_stamp(ts: float) -> str:
    from datetime import datetime
    dt = datetime.fromtimestamp(ts)
    return f"{dt.strftime('%Y-%m-%d')}, {dt.strftime('%H:%M:%S.%f')}"
