"""RF spectrum classifier operating on ``SweepFrame`` objects.

Pipeline per band:

1. **Baseline calibration** - for the first ``calibration_seconds`` of a band's
   sweeps, collect raw power and compute a per-bin median and 90th percentile
   (p90).  After that the *shape* of the floor is frozen: only a band-wide
   offset (receiver gain / temperature drift, the median change over all quiet
   bins) is tracked with an exponential moving average (``ema_alpha``).  A
   signal that fades in slowly - a drone flying towards the antenna - occupies
   only part of the band, so it cannot be learned as background.  Optional
   per-bin tracking (``bin_ema_alpha``, default 0 = off) exists for fixed sites
   whose surroundings change; p90 follows as ``median + spread`` where
   ``spread`` was measured during calibration.

2. **FHSS control-link detector** - narrowband spikes (1-4 contiguous bins)
   above ``p90 + threshold_db`` are collected in a rolling time window.  If they
   land on ``>= min_distinct_hops`` centres separated by ``> min_separation_mhz``
   the band contains a frequency hopper (ELRS, Crossfire, DJI control, ...).
   Stationary Wi-Fi is suppressed by (a) masking any 20 MHz channel that
   recently showed a wideband burst and (b) ignoring bins that spike in a large
   fraction of recent sweeps (fixed carriers / spurs).

3. **Wideband VTX / digital downlink detector** - the per-bin excess over p90
   is smoothed with a moving average (integrating energy across the block,
   which is ~7 dB more sensitive than a per-bin test), then contiguous blocks
   10-40 MHz wide with a flat top are tracked across sweeps; a block whose
   duty cycle over the last ``window_sweeps`` exceeds ``duty_cycle`` is
   reported.
"""

from __future__ import annotations

import threading
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from core.carrier import CarrierFeatures
from core.models import BandConfig, RFDetection, SweepFrame


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class BaselineParams:
    calibration_seconds: float = 8.0
    min_calibration_sweeps: int = 5
    ema_alpha: float = 0.01             # band-wide drift tracking, per sweep
    bin_ema_alpha: float = 0.0          # per-bin tracking; > 0 lets a slow-rising signal be absorbed
    max_drift_db: float = 6.0           # the band-wide offset may never move further than this


@dataclass
class FHSSParams:
    threshold_db: float = 12.0
    min_bins: int = 1
    max_bins: int = 4
    window_s: float = 1.5
    min_distinct_hops: int = 6
    min_separation_mhz: float = 3.0
    wideband_min_bins: int = 8          # runs this wide (>= 4 MHz) look like Wi-Fi
    wifi_channel_width_mhz: float = 20.0
    wifi_mask_hold_s: float = 0.0       # 0 = mask only within the same sweep
    stationary_window_sweeps: int = 20
    stationary_ratio: float = 0.3
    # hackrf_sweep captures each 5 MHz slice in a ~2 us snapshot, in which a Wi-Fi
    # (OFDM) burst is ragged: single bins stick out and the burst breaks into
    # narrow pieces that never form one "wideband" run.  A real hop stands alone:
    # it must exceed the mean power of the rest of its own slice by this much.
    min_isolation_db: float = 12.0      # 0 = off
    isolation_window_mhz: float = 5.0   # = one hackrf_sweep capture slice


@dataclass
class VTXParams:
    # Applied to the excess over p90 *after* a moving average across
    # ``smooth_bins`` bins.  Averaging cuts the noise spread ~sqrt(N), so a
    # low threshold is safe: noise cannot hold a 10+ MHz contiguous block.
    threshold_db: float = 4.0
    smooth_bins: int = 5
    min_width_mhz: float = 10.0
    max_width_mhz: float = 40.0
    max_flatness_db: float = 6.0        # std-dev of power across the block top
    # Spec asked for > 40 %; simulation showed bursty 5 GHz Wi-Fi beats 40 %
    # within a minute, so a VTX must be present in > 70 % of the last 20 sweeps.
    duty_cycle: float = 0.7
    window_sweeps: int = 20
    min_sweeps: int = 8
    # Wi-Fi rejection: a VTX is a steady transmitter, so its block power and
    # width barely change sweep-to-sweep.  Bursty Wi-Fi (partially caught
    # packets, many stations) varies a lot in both.
    max_power_std_db: float = 2.5
    max_width_std_mhz: float = 2.5
    gap_bins: int = 1                   # merge runs separated by <= this many bins
    match_tolerance_mhz: float = 6.0


@dataclass
class BurstParams:
    """Bursty digital link (SIYI / Skydroid / Herelink style, DJI): a drone's
    10-20 MHz OFDM link sends short bursts on ONE channel.  hackrf_sweep catches
    only slices of them, so they never look like a steady block (VTX) or a
    persistent carrier.  What gives them away is repetition: strong bursts land
    in the same ~15 MHz window in a large share of sweeps.  Field test 20 Dec 2026
    (5.2 GHz flights): link windows 20-62 % of sweeps, every other 10 s window of
    the evening <= 18 %.
    """
    threshold_db: float = 20.0          # a burst bin must exceed the calibrated median by this
    slot_mhz: float = 5.0               # bursts are binned into slots ...
    cluster_slots: int = 3              # ... and scored over this many neighbouring slots (15 MHz)
    window_s: float = 10.0
    min_sweeps: int = 60                # sweeps of this band needed inside the window ...
    min_span_frac: float = 0.5          # ... spread over at least this share of window_s
    min_duty: float = 0.2               # share of window sweeps with a burst in the cluster
    min_share: float = 0.5              # the cluster must hold this share of all burst sweeps (not a hopper)
    carrier_guard_mhz: float = 12.0     # ignore clusters next to an analog carrier (same drone)
    carrier_guard_s: float = 15.0


def _params_from(cls, d: Optional[dict]):
    d = d or {}
    valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_runs(mask: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    """Return ``[(start, stop_exclusive), ...]`` of True runs in ``mask``.

    Runs separated by ``<= gap`` False bins are merged.
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev - 1 > gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    return runs


def count_distinct(centers: list[float], min_sep: float) -> int:
    """Greedy count of centres that are more than ``min_sep`` apart."""
    count = 0
    last = -np.inf
    for c in sorted(centers):
        if c - last > min_sep:
            count += 1
            last = c
    return count


# --------------------------------------------------------------------------- #
# Baseline
# --------------------------------------------------------------------------- #
class Baseline:
    """Per-bin noise floor model for one band."""

    def __init__(self, band: BandConfig, params: BaselineParams):
        self.band = band
        self.params = params
        self._buf: list[np.ndarray] = []
        self._t0: Optional[float] = None
        self.median: Optional[np.ndarray] = None
        self.p90: Optional[np.ndarray] = None
        self.spread: Optional[np.ndarray] = None
        self.calibrated_at: Optional[float] = None
        self.drift_db = 0.0               # band-wide offset applied since calibration

    @property
    def calibrated(self) -> bool:
        return self.median is not None

    def progress(self, now: Optional[float]) -> float:
        if self.calibrated:
            return 1.0
        if self._t0 is None or now is None:
            return 0.0
        return float(min(0.99, max(0.0, (now - self._t0) / self.params.calibration_seconds)))

    def feed_calibration(self, frame: SweepFrame) -> bool:
        """Feed a frame during calibration.  Returns True once calibrated."""
        if self._t0 is None:
            self._t0 = frame.timestamp
        self._buf.append(frame.powers_dbm.astype(float))
        elapsed = frame.timestamp - self._t0
        if elapsed >= self.params.calibration_seconds and len(self._buf) >= self.params.min_calibration_sweeps:
            stack = np.vstack(self._buf)
            if np.all(np.isnan(stack)):
                return False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
                med = np.nanmedian(stack, axis=0)
                p90 = np.nanpercentile(stack, 90, axis=0)
            fill_med = float(np.nanmedian(med))
            fill_p90 = float(np.nanmedian(p90))
            med = np.where(np.isnan(med), fill_med, med)
            p90 = np.where(np.isnan(p90), fill_p90, p90)
            self.median = med
            self.p90 = p90
            self.spread = np.maximum(p90 - med, 0.0)
            self.calibrated_at = frame.timestamp
            self._buf = []
            return True
        return False

    def update_ema(self, powers: np.ndarray, spiking: np.ndarray) -> None:
        """Track slow receiver drift without learning signals as background.

        The band-wide offset (median difference over all quiet bins) follows
        gain / temperature drift; a transmitter only raises its own bins, so it
        does not move that median.  The total offset is clamped to
        ``max_drift_db``.  Per-bin tracking only runs when ``bin_ema_alpha`` > 0.
        """
        assert self.median is not None and self.spread is not None
        ok = ~spiking & ~np.isnan(powers)
        n_ok = int(np.count_nonzero(ok))
        if n_ok >= max(8, powers.size // 4):
            step = self.params.ema_alpha * float(np.median(powers[ok] - self.median[ok]))
            lim = self.params.max_drift_db
            step = min(max(step, -lim - self.drift_db), lim - self.drift_db)
            self.median += step
            self.drift_db += step
        b = self.params.bin_ema_alpha
        if b > 0:
            self.median[ok] = (1.0 - b) * self.median[ok] + b * powers[ok]
        self.p90 = self.median + self.spread


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
@dataclass
class _VTXTrack:
    center_mhz: float
    width_mhz: float
    history: deque = field(default_factory=deque)   # (hit, power_dbm, width_mhz) per sweep
    last_power: float = -200.0
    matched_this_sweep: bool = False


class BandClassifier:
    """All RF detection state for a single band."""

    def __init__(self, band: BandConfig, baseline: BaselineParams, fhss: FHSSParams, vtx: VTXParams,
                 carrier: Optional[dict] = None, burst: Optional[BurstParams] = None):
        self.band = band
        self.fp = fhss
        self.vp = vtx
        self.bp = burst or BurstParams()
        # Burst-link state: (timestamp, slots hit) per sweep, and recent carriers (t, MHz).
        self._burst_hist: deque[tuple[float, frozenset]] = deque()
        self._carrier_seen: deque[tuple[float, float]] = deque()
        self._nslots = max(1, int(np.ceil((band.stop_mhz - band.start_mhz) / self.bp.slot_mhz)))
        self.baseline = Baseline(band, baseline)
        self.freqs = band.bin_centers_mhz()
        self.carrier_reference = None
        self.carrier = None
        # Carrier confirm: one carrier detection is passed on only if another one within
        # +-confirm_mhz was seen between confirm_gap_s and confirm_window_s earlier.  A
        # real video transmitter is seen again and again; the false blips of the 20 Dec
        # field test were 2-3 consecutive sweeps and never came back.  0 = off.
        self._carrier_hist: deque[tuple[float, float]] = deque()
        self.carrier_confirm_gap_s = 0.0
        self.carrier_confirm_window_s = 0.0
        self.carrier_confirm_mhz = 5.0
        if carrier and band.vtx and band.name == "5.8" and abs(band.bin_width_mhz - 0.5) < 1e-6:
            self.carrier = CarrierFeatures(int(carrier["window_sweeps"]))
            self.carrier_threshold = float(carrier["threshold_db"])
            self.carrier_confirm_gap_s = float(carrier.get("confirm_gap_s", 0.0) or 0.0)
            self.carrier_confirm_window_s = float(carrier.get("confirm_window_s", 0.0) or 0.0)
            self.carrier_confirm_mhz = float(carrier.get("confirm_mhz", 5.0) or 5.0)
        self.calibration_warning: Optional[str] = None
        self.frames_seen = 0
        # Last sweeps, for the dashboard spectrum view only (never used for detection).
        self._recent: deque[np.ndarray] = deque(maxlen=20)
        self.last_ts: Optional[float] = None
        # FHSS state
        self._hops: deque[tuple[float, float, float]] = deque()  # (t, center, peak)
        self._narrow_hist: deque[np.ndarray] = deque(maxlen=fhss.stationary_window_sweeps)
        self._wifi_masks: list[tuple[float, float, float]] = []  # (lo, hi, expires)
        self._slice: Optional[np.ndarray] = None     # capture-slice index per bin (lazy)
        # VTX state
        self._tracks: list[_VTXTrack] = []

    # ------------------------------------------------------------------ #
    def process(self, frame: SweepFrame) -> list[RFDetection]:
        self.frames_seen += 1
        p = frame.powers_dbm.astype(float)
        self._recent.append(p)
        self.last_ts = frame.timestamp
        if not self.baseline.calibrated:
            if self.baseline.feed_calibration(frame) and self.carrier is not None:
                self.calibration_warning = self._check_calibration()
            return []

        excess = p - self.baseline.p90
        with np.errstate(invalid="ignore"):
            fhss_mask = excess > self.fp.threshold_db
            vtx_mask = np.zeros_like(fhss_mask)
            if self.band.vtx:
                vtx_mask = self._smooth(excess) > self.vp.threshold_db

        out: list[RFDetection] = []
        if self.band.fhss:
            det = self._fhss(frame, p, fhss_mask)
            if det:
                out.append(det)
        if self.band.vtx:
            out.extend(self._vtx(frame, p, vtx_mask))

        if self.carrier is not None:
            # Keep a long-lived carrier from erasing its own calibration reference.
            # The reference keeps its calibrated shape; only the band-wide receiver
            # drift tracked by the baseline is followed (a carrier cannot move that).
            if self.carrier_reference is None:
                self.carrier_reference = self.baseline.p90 - self.baseline.drift_db
            scores = self.carrier.update(p - (self.carrier_reference + self.baseline.drift_db),
                                         frame.timestamp)
            if scores is not None:
                for start, stop in find_runs(scores >= self.carrier_threshold):
                    k = start + int(np.argmax(scores[start:stop]))
                    near = p[k - 1:k + 2]
                    if np.any(np.isfinite(near)) and self._carrier_confirmed(frame.timestamp, float(self.freqs[k])):
                        out.append(RFDetection(
                            kind="CARRIER", band=self.band.name, center_mhz=float(self.freqs[k]),
                            bandwidth_mhz=(stop - start) * self.band.bin_width_mhz,
                            peak_dbm=float(np.nanmax(near)), timestamp=frame.timestamp,
                            details={"carrier_score_db": round(float(scores[k]), 2)},
                        ))
                        self._carrier_seen.append((frame.timestamp, float(self.freqs[k])))
        burst_mask = np.zeros_like(fhss_mask)
        if self.band.burst:
            with np.errstate(invalid="ignore"):
                burst_mask = (p - self.baseline.median) > self.bp.threshold_db
            det = self._burst(frame, p, burst_mask)
            if det:
                out.append(det)
        self.baseline.update_ema(p, fhss_mask | vtx_mask | burst_mask)
        return out

    def _carrier_confirmed(self, now: float, mhz: float) -> bool:
        """Record a raw carrier hit; True if an earlier hit nearby confirms it."""
        gap, win = self.carrier_confirm_gap_s, self.carrier_confirm_window_s
        hist = self._carrier_hist
        if win <= 0:
            return True
        while hist and hist[0][0] < now - win:
            hist.popleft()
        ok = any(t <= now - gap and abs(f - mhz) <= self.carrier_confirm_mhz for t, f in hist)
        hist.append((now, mhz))
        return ok

    def _check_calibration(self, min_db: float = 15.0, max_width_mhz: float = 15.0) -> Optional[str]:
        """Warn when a strong narrow signal was on during calibration (e.g. FPV video
        already transmitting at start-up).  It became part of the learned floor, so the
        carrier detector cannot see it until the baseline is re-learned without it."""
        med = self.baseline.median
        if med is None or not np.any(np.isfinite(med)):
            return None
        floor = float(np.nanmedian(med))
        hot = med - floor > min_db
        found = []
        for s, e in find_runs(hot, gap=2):
            if (e - s) * self.band.bin_width_mhz <= max_width_mhz:
                k = s + int(np.nanargmax(med[s:e]))
                found.append(f"{self.freqs[k]:.0f} MHz (+{med[k] - floor:.0f} dB)")
        if not found:
            return None
        return (f"{self.band.name} GHz: strong signal during calibration at {', '.join(found[:3])} - "
                "it is now part of the background and will NOT be detected. "
                "Switch it off and press RECALIBRATE")

    def _burst(self, frame: SweepFrame, p: np.ndarray, mask: np.ndarray) -> Optional[RFDetection]:
        bp = self.bp
        now = frame.timestamp
        slots = frozenset(int((self.freqs[i] - self.band.start_mhz) // bp.slot_mhz) for i in np.flatnonzero(mask))
        hist = self._burst_hist
        hist.append((now, slots))
        while hist and hist[0][0] < now - bp.window_s:
            hist.popleft()
        while self._carrier_seen and self._carrier_seen[0][0] < now - bp.carrier_guard_s:
            self._carrier_seen.popleft()
        n = len(hist)
        if n < bp.min_sweeps or hist[-1][0] - hist[0][0] < bp.min_span_frac * bp.window_s:
            return None
        any_hit = sum(1 for _, s in hist if s)
        if any_hit == 0:
            return None
        half = bp.cluster_slots // 2
        best_c, best_cnt = -1, 0
        per_slot = np.zeros(self._nslots, dtype=int)
        for _, s in hist:
            for k in s:
                if 0 <= k < self._nslots:
                    per_slot[k] += 1
        for c in np.argsort(per_slot)[::-1][:4]:          # try the busiest slots as cluster centres
            if per_slot[c] == 0:
                break
            lo, hi = c - half, c + half
            cnt = sum(1 for _, s in hist if any(lo <= k <= hi for k in s))
            if cnt > best_cnt:
                best_c, best_cnt = int(c), cnt
        duty = best_cnt / n
        if duty < bp.min_duty or best_cnt / any_hit < bp.min_share:
            return None
        lo_mhz = self.band.start_mhz + (best_c - half) * bp.slot_mhz
        hi_mhz = self.band.start_mhz + (best_c + half + 1) * bp.slot_mhz
        center = (lo_mhz + hi_mhz) / 2
        if any(abs(f - center) <= bp.carrier_guard_mhz for _, f in self._carrier_seen):
            return None
        sel = (self.freqs >= lo_mhz) & (self.freqs < hi_mhz)
        cur = p[sel]
        peak = float(np.nanmax(cur)) if np.any(np.isfinite(cur)) else float("nan")
        return RFDetection(
            kind="BURST", band=self.band.name, center_mhz=center, bandwidth_mhz=hi_mhz - lo_mhz,
            peak_dbm=peak, timestamp=now,
            details={"duty_cycle": round(duty, 2), "span_mhz": [lo_mhz, hi_mhz],
                     "share": round(best_cnt / any_hit, 2), "window_sweeps": n},
        )

    def _smooth(self, excess: np.ndarray) -> np.ndarray:
        """Centred moving average of the excess; NaN bins count as 'no signal'."""
        n = max(1, int(self.vp.smooth_bins))
        x = np.where(np.isnan(excess), -self.vp.threshold_db * 2, excess)
        if n == 1:
            return x
        kernel = np.ones(n) / n
        return np.convolve(np.pad(x, n // 2, mode="edge"), kernel, mode="valid")[: x.size]

    def spectrum(self) -> dict[str, Any]:
        """Peak power per bin over the last ~20 sweeps and the learned floor (p90)."""
        def clean(a: Optional[np.ndarray]) -> Optional[list]:
            if a is None:
                return None
            return [None if not np.isfinite(v) else round(float(v), 1) for v in a]
        peak = None
        if self._recent:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN bins
                peak = np.nanmax(np.vstack(self._recent), axis=0)
        return {"band": self.band.name, "start_mhz": self.band.start_mhz, "stop_mhz": self.band.stop_mhz,
                "bin_mhz": self.band.bin_width_mhz, "sweeps": len(self._recent), "t": self.last_ts,
                "peak": clean(peak), "floor": clean(self.baseline.p90),
                "fhss_threshold_db": self.fp.threshold_db if self.band.fhss else None}

    # ------------------------------------------------------------------ #
    def _fhss(self, frame: SweepFrame, p: np.ndarray, mask: np.ndarray) -> Optional[RFDetection]:
        fp = self.fp
        t = frame.timestamp
        bw = self.band.bin_width_mhz

        # Expire old Wi-Fi channel masks.
        self._wifi_masks = [m for m in self._wifi_masks if m[2] > t]

        narrow_now = np.zeros_like(mask)
        candidates: list[tuple[int, int]] = []
        for s, e in find_runs(mask):
            width = e - s
            lo = self.freqs[s] - bw / 2
            hi = self.freqs[e - 1] + bw / 2
            if width >= fp.wideband_min_bins:
                # Wideband burst: mask every 20 MHz channel that could contain it.
                pad = max(0.0, fp.wifi_channel_width_mhz - (hi - lo))
                self._wifi_masks.append((lo - pad, hi + pad, t + fp.wifi_mask_hold_s))
            elif fp.min_bins <= width <= fp.max_bins:
                candidates.append((s, e))
                narrow_now[s:e] = True

        # Stationary-carrier suppression based on recent narrow-spike history.
        hist_len = len(self._narrow_hist)
        if hist_len:
            counts = np.sum(np.vstack(self._narrow_hist), axis=0).astype(float)
            # Dilate by one bin so slight frequency wobble is still "stationary".
            counts = np.maximum.reduce([counts, np.roll(counts, 1), np.roll(counts, -1)])
            ratio = counts / max(hist_len, fp.stationary_window_sweeps)
        else:
            ratio = np.zeros(len(mask))
        self._narrow_hist.append(narrow_now)

        lin = np.power(10.0, p / 10.0) if fp.min_isolation_db > 0 else None
        for s, e in candidates:
            seg = p[s:e]
            k = s + int(np.nanargmax(seg))
            center = float(self.freqs[k])
            if any(lo <= center <= hi for lo, hi, _ in self._wifi_masks):
                continue
            if lin is not None and self._isolation_db(p, lin, s, e, k) < fp.min_isolation_db:
                continue                     # a piece of a wider burst, not a lone hop
            if float(np.max(ratio[s:e])) > fp.stationary_ratio:
                continue
            self._hops.append((t, center, float(p[k])))

        while self._hops and self._hops[0][0] < t - fp.window_s:
            self._hops.popleft()

        if not self._hops:
            return None
        centers = [h[1] for h in self._hops]
        distinct = count_distinct(centers, fp.min_separation_mhz)
        if distinct < fp.min_distinct_hops:
            return None
        lo, hi = min(centers), max(centers)
        return RFDetection(
            kind="FHSS",
            band=self.band.name,
            center_mhz=(lo + hi) / 2,
            bandwidth_mhz=hi - lo,
            peak_dbm=max(h[2] for h in self._hops),
            timestamp=t,
            details={"distinct_hops": distinct, "hops_in_window": len(self._hops),
                     "span_mhz": [round(lo, 1), round(hi, 1)]},
        )

    def _isolation_db(self, p: np.ndarray, lin: np.ndarray, s: int, e: int, k: int) -> float:
        """How far the spike at bin ``k`` stands above the rest of its capture slice (dB)."""
        if self._slice is None:
            w = max(self.fp.isolation_window_mhz, self.band.bin_width_mhz)
            self._slice = np.floor((self.freqs - self.band.start_mhz) / w + 1e-9).astype(int)
        others = self._slice == self._slice[k]
        others[max(0, s - 1):e + 1] = False          # the spike itself and one guard bin each side
        others &= np.isfinite(p)
        if int(others.sum()) < 3:
            return float("inf")                      # nothing to compare against
        return float(p[k] - 10.0 * np.log10(float(lin[others].mean())))

    # ------------------------------------------------------------------ #
    def _vtx(self, frame: SweepFrame, p: np.ndarray, mask: np.ndarray) -> list[RFDetection]:
        vp = self.vp
        bw = self.band.bin_width_mhz
        blocks: list[tuple[float, float, float]] = []  # (center, width, mean power)
        smear = max(0, int(vp.smooth_bins) - 1) * bw  # moving average widens blocks slightly
        for s, e in find_runs(mask, gap=vp.gap_bins):
            width = (e - s) * bw
            if not (vp.min_width_mhz <= width <= vp.max_width_mhz + smear):
                continue
            seg = p[s:e]
            n = e - s
            inner = seg[int(n * 0.1): max(int(n * 0.9), int(n * 0.1) + 1)]
            inner = inner[~np.isnan(inner)]
            if inner.size < 3 or float(np.std(inner)) > vp.max_flatness_db:
                continue
            center = float((self.freqs[s] + self.freqs[e - 1]) / 2)
            blocks.append((center, width, float(np.mean(inner))))

        for tr in self._tracks:
            tr.matched_this_sweep = False
        for center, width, pw in blocks:
            best = None
            for tr in self._tracks:
                if not tr.matched_this_sweep and abs(tr.center_mhz - center) <= vp.match_tolerance_mhz:
                    best = tr
                    break
            if best is None:
                best = _VTXTrack(center, width, deque(maxlen=vp.window_sweeps))
                self._tracks.append(best)
            best.center_mhz = 0.7 * best.center_mhz + 0.3 * center
            best.width_mhz = width
            best.last_power = pw
            best.matched_this_sweep = True
        for tr in self._tracks:
            if tr.matched_this_sweep:
                tr.history.append((True, tr.last_power, tr.width_mhz))
            else:
                tr.history.append((False, 0.0, 0.0))
        self._tracks = [tr for tr in self._tracks if any(h[0] for h in tr.history)]

        out = []
        for tr in self._tracks:
            n = len(tr.history)
            if n < vp.min_sweeps:
                continue
            hits = [h for h in tr.history if h[0]]
            duty = len(hits) / max(n, vp.window_sweeps)
            if duty <= vp.duty_cycle or len(hits) < 3:
                continue
            p_std = float(np.std([h[1] for h in hits]))
            w_std = float(np.std([h[2] for h in hits]))
            if p_std <= vp.max_power_std_db and w_std <= vp.max_width_std_mhz:
                out.append(RFDetection(
                    kind="VTX",
                    band=self.band.name,
                    center_mhz=tr.center_mhz,
                    bandwidth_mhz=tr.width_mhz,
                    peak_dbm=tr.last_power,
                    timestamp=frame.timestamp,
                    details={"duty_cycle": round(duty, 2), "width_mhz": round(tr.width_mhz, 1),
                             "power_std_db": round(p_std, 2), "width_std_mhz": round(w_std, 2)},
                ))
        return out


class RFClassifier:
    """Dispatches frames to per-band classifiers."""

    def __init__(self, bands: list[BandConfig], params: Optional[dict[str, Any]] = None):
        params = params or {}
        self.carrier_model = params.get("carrier")
        self.baseline_params = _params_from(BaselineParams, params.get("baseline"))
        self.fhss_params = _params_from(FHSSParams, params.get("fhss"))
        self.vtx_params = _params_from(VTXParams, params.get("vtx"))
        self.burst_params = _params_from(BurstParams, params.get("burst"))
        self.bands = {b.name: b for b in bands}
        # Guards _per_band: the RF thread processes frames while the dashboard
        # thread may ask for a recalibration at any moment.
        self._lock = threading.RLock()
        self.recalibrations = 0
        self.reset()

    def _new_band(self, b: BandConfig) -> BandClassifier:
        return BandClassifier(b, self.baseline_params, self.fhss_params, self.vtx_params, self.carrier_model,
                              self.burst_params)

    def reset(self) -> None:
        with self._lock:
            self._per_band = {name: self._new_band(b) for name, b in self.bands.items()}
            self._last_ts: Optional[float] = None

    def reset_baseline(self) -> None:
        """Forget the learned noise floor (per-bin median / p90) and re-enter calibration.

        The FHSS hop history and VTX tracks are cleared too - they were measured
        against the old baseline.  Frame counters are kept.  Thread-safe.
        """
        with self._lock:
            fresh = {}
            for name, b in self.bands.items():
                bc = self._new_band(b)
                old = self._per_band.get(name)
                if old is not None:
                    bc.frames_seen = old.frames_seen
                fresh[name] = bc
            self._per_band = fresh
            self.recalibrations += 1

    def process(self, frame: SweepFrame) -> list[RFDetection]:
        with self._lock:
            self._last_ts = frame.timestamp
            bc = self._per_band.get(frame.band.name)
            if bc is None:
                return []
            return bc.process(frame)

    @property
    def calibrated(self) -> bool:
        return all(bc.baseline.calibrated for bc in self._per_band.values())

    def calibration_status(self, now: Optional[float] = None) -> dict[str, float]:
        now = self._last_ts if now is None else now
        return {name: round(bc.baseline.progress(now), 2) for name, bc in self._per_band.items()}

    def calibration_warnings(self) -> list[str]:
        with self._lock:
            return [bc.calibration_warning for bc in self._per_band.values() if bc.calibration_warning]

    def spectrum(self) -> list[dict[str, Any]]:
        with self._lock:
            return [bc.spectrum() for bc in self._per_band.values()]

    def frames_seen(self) -> dict[str, int]:
        return {name: bc.frames_seen for name, bc in self._per_band.items()}
