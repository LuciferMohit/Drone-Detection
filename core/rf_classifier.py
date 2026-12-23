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

4. **Digital link in the time-averaged spectrum (LINK)** - see ``LinkParams``.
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
    # Integrate mode: a wide signal is smooth, so the part of it that reaches a little
    # way into the next capture slice is a clean narrow run at that slice's edge - it
    # would count as a hop.  Drop narrow runs that touch a slice edge (a real hop that
    # happens to straddle an edge is lost; the others are plenty).
    reject_slice_edge: bool = False
    # Channel raster (integrate mode only - it needs clean spectra).  The centre of
    # every hop is measured to ~0.05 MHz.  Bluetooth (classic and LE), nRF24 mice and
    # keyboards sit on whole MHz; ExpressLRS 2.4 GHz sits on 2400.4 + k MHz.  A hopper
    # whose hops agree on a raster that is NOT whole MHz is reported as an RC link.
    raster: bool = False
    raster_min_offset_mhz: float = 0.25   # distance from a whole MHz to count as "off"
    raster_tolerance_mhz: float = 0.10    # hops of one link agree within this
    raster_min_hops: int = 12
    raster_min_share: float = 0.8         # share of the off-raster hops that agree
    # RC link check for the normal (snapshot) receiver, off unless a profile sets rc_window_s.
    # Bluetooth, mice and keyboards hop on whole MHz, ExpressLRS on 2400.4 + k MHz.  One hop is
    # too blurred to tell (a LoRa chirp is 0.8 MHz wide), a hundred are not: the share of hops
    # nearer to x.5 than to a whole MHz was 0.51-0.58 with an ExpressLRS-type controller on and
    # 0.11-0.31 without, over whole recordings (field recordings, 20-22 Dec 2026).
    rc_window_s: float = 0.0
    rc_min_margin_db: float = 16.0        # only clean spikes, this far above the rest of their slice
    rc_min_share: float = 0.40            # share of hops between channels ...
    rc_min_sigma: float = 4.5             # ... and how sure: standard deviations above 0.25
    rc_min_channels: int = 20             # on this many different 1 MHz channels
    rc_max_per_channel: int = 4           # more hops than this on one channel count as this many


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


@dataclass
class SparseParams:
    """Sparse fixed-channel link: strong narrow bursts that keep returning to the SAME
    frequency while the rest of the band stays quiet, in only a few percent of sweeps.
    Too rare for BURST (>= 15 % of sweeps) and too short-lived for CARRIER.

    Field test 20 Dec 2026, evening, 5.8 GHz: bursts at 5912.5 and 5938.5 MHz in 3-5 %
    of sweeps during the Sanjay session (up to 35 dB over the floor).  In the no-drone
    time of that day no 1 MHz line was hit more than 3 times in 30 s; the limit here is 6.
    Not for 5.1 GHz as it is (steady background lines there reach 15 hits) and not for
    2.4 GHz (Bluetooth returns to its channels all the time).
    """
    threshold_db: float = 15.0          # a hit: bin above the calibrated median by this
    max_burst_mhz: float = 4.0          # only bursts up to this width are hits (wider = Wi-Fi, video)
    line_mhz: float = 1.0               # a hit is counted on the line of the burst's centre, +-1 line
    window_s: float = 30.0
    min_hits: int = 6                   # sweeps with a hit on the line inside the window ...
    min_line_duty: float = 0.0125       # ... and this share of them: 6 of the 480 sweeps per 30 s of the field recordings,
                                        # so the margin stays the same when combined sweep mode looks more often
    max_line_duty: float = 0.5          # above this it is a carrier, not sparse
    max_other_per_sweep: float = 0.1    # bursts anywhere else per sweep (wide ones count per MHz): the band must be quiet
    local_mhz: float = 10.0             # of the narrow bursts within this distance of the line ...
    min_local_share: float = 0.6        # ... the line holds this share (a fixed channel, not slices of a wide one)
    min_sweeps: int = 75
    min_span_frac: float = 0.5


@dataclass
class LinkParams:
    """Digital drone link found from how OFTEN each frequency is occupied.

    DJI OcuSync / O4, SIYI, Herelink and similar links are OFDM blocks that are on
    only part of the time (RFUAV captures: DJI Mini 3 1 ms every 5 ms, Avata 2 / O4
    0.5 ms every 2.4 ms).  One sweep catches a piece of such a block or nothing.
    Counting, per bin, the share of sweeps in which it was part of a WIDE lit run
    (>= ``min_run_mhz`` at one instant) draws the whole block within seconds: a flat
    top with steep edges whose width can be measured to about 1 MHz.

    Counting occupancy instead of averaging power matters on real air: next to a
    strong transmitter a power average is decided by the few strongest captures.

    * 4 - ``narrow_max_mhz`` wide, strong enough to see its edges and flat right up to
      them: a 5 / 10 MHz link.  Wi-Fi is never that narrow (OFDM 16.6-17.8 MHz;
      802.11b is 13 MHz at -6 dB and rounded, not flat).  Reported as LINK.
    * anything else up to ``max_width_mhz``: a 20 / 40 MHz link - or Wi-Fi - or too
      weak to tell.  Reported with ``wide`` set, under its own alarm key.

    Not counted: Bluetooth, hoppers and noise (1-2 MHz at one instant, never a wide
    run).  Rejected: a block standing on occupied shoulders (two overlapping Wi-Fi
    channels) and anything seen too rarely to trust (``min_events``): a network that
    only sends beacons is caught in a few slices at random, which looks narrow.
    """
    window_s: float = 8.0
    eval_every_s: float = 1.0
    min_sweeps: int = 40
    # A 2.4 GHz link that keeps changing channel (ideaForge, 23 Dec 2026: 10-20 MHz blocks that
    # stay a few seconds at 2412, 2432, 2447, 2472, 2482 ... MHz, so no single block lasts).
    # Reported as HOPLINK when blocks were seen at hop_min_places places, hop_apart_mhz or more
    # apart, within hop_window_s.  Places on Wi-Fi channel 1, 6 or 11 do not count: several
    # networks together would look the same.  0 = off; a profile switches it on.
    hop_window_s: float = 0.0
    hop_min_places: int = 3
    hop_min_seconds: int = 6            # ... with a block in at least this many of the seconds
    hop_apart_mhz: float = 8.0
    hop_wifi_centres_mhz: tuple = (2412.0, 2437.0, 2462.0)
    hop_wifi_within_mhz: float = 5.0
    lit_db: float = 8.0                 # one sweep: a bin is lit above median + this
    min_run_mhz: float = 2.0            # a wide run: this many MHz lit together ...
    edge_run_mhz: float = 1.0           # ... or this many when it touches the edge of its capture slice
    min_rate: float = 0.05              # block top: share of sweeps in which it was lit
    min_events: int = 12                # ... and at least this many sweeps
    smooth_mhz: float = 2.0
    edge_ratio: float = 0.3             # the block ends where the rate falls to this share of its top
    gap_mhz: float = 1.5                # holes this wide inside a block are bridged (fading notches)
    min_width_mhz: float = 4.0
    narrow_max_mhz: float = 11.5
    max_width_mhz: float = 42.0
    shoulder_mhz: float = 3.0           # just outside each edge ...
    shoulder_ratio: float = 0.25        # ... the rate must be below this share of the top
    narrow_min_db: float = 14.0         # LINK (not "wide") needs this level when lit, so its edges are measurable
    edge_drop_db: float = 5.0           # ... and edges within this of the top (OFDM is flat, 802.11b is rounded)
    confirm_evals: int = 3              # consecutive evaluations before it is reported
    match_mhz: float = 2.5
    # A strong transmitter also lights its skirts (adjacent-channel leakage, 25-40 dB
    # down), up to the whole band.  Bins this far below the top of their run are not counted, so the block
    # keeps its true width at any signal strength.
    skirt_db: float = 18.0
    skirt_reach_mhz: float = 12.0
    # "Wide / not classified" blocks are reported only on bands that start at or above
    # this frequency: on 2.4 GHz such a block is Wi-Fi nearly every time, so reporting
    # it would keep the banner amber wherever there is a hotspot.  0 = report everywhere.
    wide_from_mhz: float = 3000.0
    # Exception for a quiet site: below wide_from_mhz a wide block is still reported when
    # it is lit in at least this share of sweeps (0 = never).  A drone's Wi-Fi-type
    # video link is busy all the time (hunt 22 Dec 2026: 2445-2476 MHz); a hotspot
    # that only beacons or is lightly used stays far below it.
    wide_low_min_rate: float = 0.0
    # A link that changes channel every few seconds fills the band instead of drawing one
    # block: its blocks overlap, have no quiet shoulders and are rejected one by one
    # (field test 22 Dec 2026: 20 MHz channels hopping over 2400-2500 MHz, each part of
    # the band lit in 15-45 % of sweeps; the alarm came and went).  When at least
    # band_fill_min of the band is lit in band_fill_rate of the sweeps, that is reported
    # as one "wide" link for the whole band.  One hotspot covers at most 40 of the
    # 85 MHz; several busy networks together can reach it.  0 = off.
    band_fill_min: float = 0.0
    band_fill_rate: float = 0.10
    # A 20/40 MHz link never lights the whole band in ONE sweep; interference or a receiver
    # overload does.  Field, 22 Dec 2026: >= 60 % of the band lit at once in under 3 % of the
    # sweeps with the ideaForge near, in over 70 % during an 8 s disturbance without a drone.
    # Such sweeps do not count towards a link.  When they are at least band_full_share of the
    # window they are reported as their own kind (key "...:FULL").
    band_full_min: float = 0.6
    band_full_share: float = 0.25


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


def noise_shape(median_minus_p25_db: float) -> tuple[float, float]:
    """``(mean / median, std / mean)`` of one bin's noise POWER, from how far its
    25th percentile lies below its median in dB.

    The lower half of the distribution is used because interference only adds
    power: Bluetooth or Wi-Fi bursts during calibration inflate a mean or a standard
    deviation, but hardly move the 25th percentile.  The power of a bin averaged
    over ``k`` independent looks is Gamma(k): k = 1 for a single-FFT snapshot
    (3.8 dB, -> 1.44, 1.0), k ~ 100 in integrate mode (0.3 dB, -> 1.004, 0.1).
    Quantiles by the Wilson-Hilferty approximation.
    """
    d = float(median_minus_p25_db)
    if not np.isfinite(d) or d <= 0:
        return 1.0, 0.05

    def spread(k: float) -> float:
        a = 1.0 - 1.0 / (9.0 * k)
        b = a - 0.6745 / (3.0 * np.sqrt(k))
        return 30.0 * np.log10(a / b) if b > 0 else np.inf

    lo, hi = 0.6, 5000.0
    if d >= spread(lo):
        k = lo
    elif d <= spread(hi):
        k = hi
    else:
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if spread(mid) > d else (lo, mid)
        k = np.sqrt(lo * hi)
    return float(1.0 / (1.0 - 1.0 / (9.0 * k)) ** 3), float(1.0 / np.sqrt(k))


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
        # Linear-power view of the noise, for detectors that average power over time:
        # mean / median of a quiet bin (1.44 for single-FFT snapshots, ~1.0 in
        # integrate mode) and std / mean of one sweep's bin (1.0 and ~0.1).
        self.mean_over_median = 1.0
        self.rel_std = 1.0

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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p25 = np.nanpercentile(stack, 25, axis=0)
            self.mean_over_median, self.rel_std = noise_shape(float(np.nanmedian(med - p25)))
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
                 carrier: Optional[dict] = None, burst: Optional[BurstParams] = None,
                 link: Optional[LinkParams] = None, sparse: Optional[SparseParams] = None):
        self.band = band
        self.fp = fhss
        self.vp = vtx
        self.bp = burst or BurstParams()
        self.lp = link or LinkParams()
        self.sp = sparse or SparseParams()
        # Sparse state: per sweep (t, burst-centre lines, the same +-1, lines under wide bursts); running counts.
        self._sp_nlines = max(1, int(np.ceil((band.stop_mhz - band.start_mhz) / self.sp.line_mhz)))
        self._sp_line = np.clip(((band.bin_centers_mhz() - band.start_mhz) // self.sp.line_mhz).astype(int),
                                0, self._sp_nlines - 1)
        self._sp_hist: deque[tuple[float, np.ndarray, np.ndarray, int]] = deque()
        self._sp_own = np.zeros(self._sp_nlines, dtype=int)   # sweeps with a narrow burst centred on the line
        self._sp_cnt = np.zeros(self._sp_nlines, dtype=int)   # ... on the line or a neighbour
        self._sp_total = 0                                     # narrow bursts + lines under wide bursts, in the window
        # Link state: per sweep (t, counted mask, level when counted, observed mask); running sums.
        self._link_hist: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray, bool]] = deque()
        self._link_cnt = np.zeros(band.num_bins)       # sweeps in which the bin was in a wide lit run
        self._link_obs = np.zeros(band.num_bins)       # sweeps in which the bin was observed
        self._link_db = np.zeros(band.num_bins)        # sum of its level (dB over the floor) in those sweeps
        self._link_next = 0.0
        self._link_tracks: list[dict[str, Any]] = []
        self._link_places: deque[tuple[float, float]] = deque()     # (t, centre) of the blocks reported
        self._fill_count = 0
        self._full_count = 0
        self.last_fill = 0.0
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
        self._hops: deque[tuple[float, float, float, float]] = deque()  # (t, center, peak, measured centre)
        self._narrow_hist: deque[np.ndarray] = deque(maxlen=fhss.stationary_window_sweeps)
        self._wifi_masks: list[tuple[float, float, float]] = []  # (lo, hi, expires)
        self._slice: Optional[np.ndarray] = None     # capture-slice index per bin (lazy)
        self._rc_hops: deque[tuple[float, float]] = deque()      # (t, measured centre)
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
            if self.fp.rc_window_s > 0:
                det = self._rc_link(frame)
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
        if self.band.sparse:
            det = self._sparse(frame, p)
            if det:
                out.append(det)
        if self.band.link:
            links = self._link(frame, p)
            out.extend(links)
            if links and self.lp.hop_window_s > 0 and self.band.start_mhz < self.lp.wide_from_mhz:
                det = self._hop_link(links)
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

    def _sparse(self, frame: SweepFrame, p: np.ndarray) -> Optional[RFDetection]:
        sp = self.sp
        now = frame.timestamp
        bw = self.band.bin_width_mhz
        with np.errstate(invalid="ignore"):
            hit = (p - self.baseline.median) > sp.threshold_db
        # One hit per NARROW burst, on the line of its centre.  Wide bursts (Wi-Fi, video)
        # are not hits; they only make the band "not quiet".
        centres, wide = [], 0
        for s, e in find_runs(hit):
            if (e - s) * bw <= sp.max_burst_mhz:
                centres.append(int(self._sp_line[(s + e - 1) // 2]))
            else:
                wide += int(round((e - s) * bw / sp.line_mhz))
        lines = np.unique(np.array(centres, dtype=int))
        near = np.unique(np.clip(np.concatenate((lines - 1, lines, lines + 1)), 0, self._sp_nlines - 1)) \
            if lines.size else lines
        hist = self._sp_hist
        hist.append((now, lines, near, wide))
        self._sp_own[lines] += 1
        self._sp_cnt[near] += 1
        self._sp_total += int(lines.size) + wide
        while hist[0][0] < now - sp.window_s:
            _, l0, n0, w0 = hist.popleft()
            self._sp_own[l0] -= 1
            self._sp_cnt[n0] -= 1
            self._sp_total -= int(l0.size) + w0
        n = len(hist)
        if not lines.size or n < sp.min_sweeps or now - hist[0][0] < sp.min_span_frac * sp.window_s:
            return None
        b = int(np.argmax(self._sp_cnt))
        hits = int(self._sp_cnt[b])
        if hits < sp.min_hits or not sp.min_line_duty <= hits / n <= sp.max_line_duty:
            return None
        if (self._sp_total - hits) / n > sp.max_other_per_sweep:
            return None
        # A fixed narrow channel, not slices of a wide one: its line holds most of the
        # narrow bursts seen within local_mhz of it.
        k = max(2, int(round(sp.local_mhz / sp.line_mhz)))
        local = int(self._sp_own[max(0, b - k): b + k + 1].sum())
        if hits < sp.min_local_share * local:
            return None
        center = self.band.start_mhz + (b + 0.5) * sp.line_mhz
        sel = np.abs(self.freqs - center) <= 1.5 * sp.line_mhz
        cur = p[sel]
        peak = float(np.nanmax(cur)) if np.any(np.isfinite(cur)) else float("nan")
        return RFDetection(
            kind="SPARSE", band=self.band.name, center_mhz=center, bandwidth_mhz=2 * sp.line_mhz,
            peak_dbm=peak, timestamp=now,
            details={"hits": hits, "window_sweeps": n, "duty_cycle": round(hits / n, 3),
                     "span_mhz": [center - 1.5 * sp.line_mhz, center + 1.5 * sp.line_mhz]},
        )

    # ------------------------------------------------------------------ #
    def _slices(self) -> np.ndarray:
        """Index of the hackrf_sweep capture slice (5 MHz, one instant) each bin belongs to."""
        if self._slice is None:
            w = max(self.fp.isolation_window_mhz, self.band.bin_width_mhz)
            self._slice = np.floor((self.freqs - self.band.start_mhz) / w + 1e-9).astype(int)
        return self._slice

    def _link(self, frame: SweepFrame, p: np.ndarray) -> list[RFDetection]:
        lp = self.lp
        now = frame.timestamp
        bw = self.band.bin_width_mhz
        ex = p - self.baseline.median
        obs = np.isfinite(ex)
        with np.errstate(invalid="ignore"):
            lit = ex > lp.lit_db
        wide = np.zeros(lit.shape, dtype=bool)
        sl = self._slices()
        n_run, n_edge = max(1, int(round(lp.min_run_mhz / bw))), max(1, int(round(lp.edge_run_mhz / bw)))
        for s, e in find_runs(lit):
            at_edge = s == 0 or e == lit.size or sl[s - 1] != sl[s] or sl[e] != sl[e - 1]
            if e - s >= n_run or (at_edge and e - s >= n_edge):
                seg = ex[s:e]
                wide[s:e] = seg >= float(np.max(seg)) - lp.skirt_db
        full = (lp.band_fill_min > 0
                and np.count_nonzero(lit) >= lp.band_full_min * max(1, np.count_nonzero(obs)))
        if full:
            wide[:] = False
        level = np.where(wide, ex, 0.0)
        self._link_hist.append((now, wide, level, obs, full))
        self._link_cnt += wide
        self._link_db += level
        self._link_obs += obs
        while self._link_hist and self._link_hist[0][0] < now - lp.window_s:
            _, w0, l0, o0, _ = self._link_hist.popleft()
            self._link_cnt -= w0
            self._link_db -= l0
            self._link_obs -= o0
        n = len(self._link_hist)
        if now < self._link_next or n < lp.min_sweeps:
            return []
        self._link_next = now + lp.eval_every_s

        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(self._link_obs >= lp.min_sweeps // 2, self._link_cnt / np.maximum(self._link_obs, 1), 0.0)
            lvl = np.where(self._link_cnt > 0, self._link_db / np.maximum(self._link_cnt, 1), np.nan)
        # The skirts of a very strong link also show up in the NEIGHBOURING capture slices,
        # as weak runs of their own.  A bin does not count while an established bin within
        # skirt_reach_mhz is more than skirt_db stronger.
        w = max(1, int(round(lp.skirt_reach_mhz / bw)))
        solid = (rate >= lp.min_rate) & (self._link_cnt >= lp.min_events / 2)
        ref = np.pad(np.where(solid, np.nan_to_num(lvl, nan=-np.inf), -np.inf), w, constant_values=-np.inf)
        ref = np.max(np.lib.stride_tricks.sliding_window_view(ref, 2 * w + 1), axis=1)
        rate = np.where(np.nan_to_num(lvl, nan=-np.inf) >= ref - lp.skirt_db, rate, 0.0)
        tracks, out = [], []
        if lp.band_fill_min > 0:
            share = sum(h[4] for h in self._link_hist) / n
            self._full_count = self._full_count + 1 if share >= lp.band_full_share else 0
            if self._full_count >= lp.confirm_evals:
                out.append(RFDetection(
                    kind="LINK", band=self.band.name,
                    center_mhz=float((self.band.start_mhz + self.band.stop_mhz) / 2),
                    bandwidth_mhz=float(self.band.stop_mhz - self.band.start_mhz),
                    peak_dbm=float(np.nanmax(p)) if np.any(np.isfinite(p)) else float("nan"), timestamp=now,
                    details={"width_mhz": round(float(self.band.stop_mhz - self.band.start_mhz), 1), "wide": True,
                             "band_full": round(share, 2), "duty_cycle": round(share, 2), "window_sweeps": n},
                ))
            busy = rate >= lp.band_fill_rate
            self.last_fill = fill = float(np.count_nonzero(busy)) / max(1, rate.size)
            self._fill_count = self._fill_count + 1 if fill >= lp.band_fill_min else 0
            if self._fill_count >= lp.confirm_evals:
                idx = np.flatnonzero(busy)
                f_lo, f_hi = float(self.freqs[idx[0]]), float(self.freqs[idx[-1]])
                cur = p[busy]
                out.append(RFDetection(
                    kind="LINK", band=self.band.name,
                    center_mhz=float((self.band.start_mhz + self.band.stop_mhz) / 2),
                    bandwidth_mhz=float(idx.size * bw),
                    peak_dbm=float(np.nanmax(cur)) if np.any(np.isfinite(cur)) else float("nan"),
                    timestamp=now,
                    details={"width_mhz": round(idx.size * bw, 1), "wide": True, "band_fill": round(fill, 2),
                             "duty_cycle": round(float(np.median(rate[busy])), 2), "window_sweeps": n,
                             "span_mhz": [round(f_lo, 1), round(f_hi, 1)]},
                ))
        for lo, hi, top in self._link_blocks(rate):
            width = (hi - lo + 1) * bw
            center = float((self.freqs[lo] + self.freqs[hi]) / 2)
            m = max(1, int(0.15 * (hi - lo + 1)))
            top_db = float(np.nanmedian(lvl[lo + m: hi + 1 - m]))
            k = max(1, int(round(1.0 / bw)))
            # Edge level: over the outer 1 MHz of the SOLID part of the block.  A bin that
            # only sometimes joins it (the first skirt bin of a very strong link) is not an edge.
            solid = np.flatnonzero(rate[lo: hi + 1] >= 0.6 * top) + lo
            lo2, hi2 = (int(solid[0]), int(solid[-1])) if solid.size >= 2 * k else (lo, hi)
            edges_db = min(float(np.nanmedian(lvl[lo2: lo2 + k])), float(np.nanmedian(lvl[hi2 + 1 - k: hi2 + 1])))
            narrow = (width <= lp.narrow_max_mhz and top_db >= lp.narrow_min_db
                      and edges_db >= top_db - lp.edge_drop_db)
            prev = next((t for t in self._link_tracks if abs(t["center"] - center) <= lp.match_mhz
                         and abs(t["width"] - width) <= 2 * lp.match_mhz), None)
            count = (prev["count"] if prev else 0) + 1
            narrow_count = (prev["narrow"] if prev else 0) + 1 if narrow else 0
            tracks.append({"center": center, "width": width, "count": count, "narrow": narrow_count})
            if narrow_count < lp.confirm_evals and self.band.start_mhz < lp.wide_from_mhz:
                if not (lp.wide_low_min_rate > 0 and top >= lp.wide_low_min_rate):
                    continue
            if count >= lp.confirm_evals:
                cur = p[lo: hi + 1]
                out.append(RFDetection(
                    kind="LINK", band=self.band.name, center_mhz=center, bandwidth_mhz=width,
                    peak_dbm=float(np.nanmax(cur)) if np.any(np.isfinite(cur)) else float("nan"),
                    timestamp=now,
                    details={"width_mhz": round(width, 1), "wide": narrow_count < lp.confirm_evals,
                             "duty_cycle": round(top, 2), "level_db": round(top_db, 1),
                             "edges_db": round(edges_db, 1), "window_sweeps": n,
                             "span_mhz": [round(center - width / 2, 1), round(center + width / 2, 1)]},
                ))
        self._link_tracks = tracks
        return out

    def _hop_link(self, links: list[RFDetection]) -> Optional[RFDetection]:
        """Blocks at several places within a short time: a link that changes channel."""
        lp, now, seen = self.lp, links[0].timestamp, self._link_places
        seen.extend((now, d.center_mhz) for d in links if "band_fill" not in d.details and "band_full" not in d.details)
        while seen and seen[0][0] <= now - lp.hop_window_s:
            seen.popleft()
        if len({int(t) for t, _ in seen}) < lp.hop_min_seconds:
            return None
        places: list[float] = []
        for mhz in sorted(m for _, m in seen):
            if min(abs(mhz - w) for w in lp.hop_wifi_centres_mhz) <= lp.hop_wifi_within_mhz:
                continue
            if not places or mhz - places[-1] >= lp.hop_apart_mhz:
                places.append(mhz)
        if len(places) < lp.hop_min_places:
            return None
        lo, hi = min(m for _, m in seen), max(m for _, m in seen)
        return RFDetection(kind="HOPLINK", band=self.band.name, center_mhz=(lo + hi) / 2, bandwidth_mhz=hi - lo,
                           peak_dbm=max(d.peak_dbm for d in links), timestamp=now,
                           details={"span_mhz": [round(lo, 1), round(hi, 1)], "places_mhz": [round(m) for m in places]})

    def _link_blocks(self, rate: np.ndarray) -> list[tuple[int, int, float]]:
        """Blocks in the occupancy ``rate`` with a flat top and quiet shoulders:
        ``[(first bin, last bin, top rate), ...]``."""
        lp = self.lp
        bw = self.band.bin_width_mhz
        x = rate
        k = max(1, int(round(lp.smooth_mhz / bw)))
        sm = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[: x.size]
        ns = max(2, int(round(lp.shoulder_mhz / bw)))
        gap = max(0, int(round(lp.gap_mhz / bw)))
        used = np.zeros(x.size, dtype=bool)
        blocks = []
        for c in np.argsort(sm)[::-1]:
            c = int(c)
            if sm[c] < lp.min_rate:
                break
            if used[c]:
                continue
            top = float(sm[c])
            lo = hi = c
            for _ in range(2):                     # second pass with the top measured over the block
                run = next(((s, e) for s, e in find_runs(x >= lp.edge_ratio * top, gap=gap) if s <= c < e), None)
                if run is None:
                    break
                lo, hi = run[0], run[1] - 1
                m = max(1, int(0.15 * (hi - lo + 1)))
                inner = x[lo + m: hi + 1 - m] if hi - lo + 1 > 2 * m + 2 else x[lo: hi + 1]
                top = float(np.median(inner))
            used[max(0, lo - ns): hi + ns + 1] = True
            width = (hi - lo + 1) * bw
            if run is None or top < lp.min_rate or not lp.min_width_mhz <= width <= lp.max_width_mhz:
                continue
            if top * float(np.median(self._link_obs[lo: hi + 1])) < lp.min_events:
                continue
            left = x[max(0, lo - ns): lo]
            right = x[hi + 1: hi + 1 + ns]
            sides = [sd for sd in (left, right) if sd.size >= 2]
            if not sides or any(float(np.mean(sd)) > lp.shoulder_ratio * top for sd in sides):
                continue
            blocks.append((lo, hi, top))
        return blocks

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
        sl = self._slices() if fp.reject_slice_edge else None
        for s, e in candidates:
            if sl is not None and (s == 0 or e == len(sl) or sl[s - 1] != sl[s] or sl[e] != sl[e - 1]):
                continue
            seg = p[s:e]
            k = s + int(np.nanargmax(seg))
            center = float(self.freqs[k])
            if any(lo <= center <= hi for lo, hi, _ in self._wifi_masks):
                continue
            if lin is not None and self._isolation_db(p, lin, s, e, k) < fp.min_isolation_db:
                continue                     # a piece of a wider burst, not a lone hop
            if float(np.max(ratio[s:e])) > fp.stationary_ratio:
                continue
            self._hops.append((t, center, float(p[k]), self._hop_centre(p, s, e) if fp.raster else center))

        while self._hops and self._hops[0][0] < t - fp.window_s:
            self._hops.popleft()

        if not self._hops:
            return None
        centers = [h[1] for h in self._hops]
        distinct = count_distinct(centers, fp.min_separation_mhz)
        if distinct < fp.min_distinct_hops:
            return None
        lo, hi = min(centers), max(centers)
        details = {"distinct_hops": distinct, "hops_in_window": len(self._hops),
                   "span_mhz": [round(lo, 1), round(hi, 1)]}
        if fp.raster:
            details.update(self._raster())
        return RFDetection(
            kind="FHSS",
            band=self.band.name,
            center_mhz=(lo + hi) / 2,
            bandwidth_mhz=hi - lo,
            peak_dbm=max(h[2] for h in self._hops),
            timestamp=t,
            details=details,
        )

    def _rc_link(self, frame: SweepFrame) -> Optional[RFDetection]:
        """A hopper whose channels do not sit on whole MHz, so not Bluetooth (see FHSSParams)."""
        fp, now, hops = self.fp, frame.timestamp, self._rc_hops
        hops.extend((now, mhz) for mhz, margin in frame.spikes
                    if margin >= fp.rc_min_margin_db and self.band.start_mhz <= mhz < self.band.stop_mhz)
        while hops and hops[0][0] < now - fp.rc_window_s:
            hops.popleft()
        if len(hops) < fp.rc_min_channels:
            return None
        mhz = np.array([h[1] for h in hops])
        channel = np.floor(mhz + 0.5).astype(int)
        between = np.abs(mhz - channel) > 0.25
        if np.unique(channel[between]).size < fp.rc_min_channels:
            return None
        # A steady signal on one frequency must not outvote the hops: cap what a channel adds.
        _, idx, count = np.unique(channel, return_inverse=True, return_counts=True)
        weight = np.minimum(1.0, fp.rc_max_per_channel / count[idx])
        n = float(weight.sum())
        share = float(weight[between].sum()) / n
        sigma = (share - 0.25) * np.sqrt(n / (0.25 * 0.75))
        if share < fp.rc_min_share or sigma < fp.rc_min_sigma:
            return None
        lo, hi = float(mhz[between].min()), float(mhz[between].max())
        ok = np.isfinite(frame.powers_dbm)
        return RFDetection(kind="RCLINK", band=self.band.name, center_mhz=(lo + hi) / 2, bandwidth_mhz=hi - lo,
                           peak_dbm=float(np.max(frame.powers_dbm[ok])) if ok.any() else float("nan"), timestamp=now,
                           details={"span_mhz": [round(lo, 1), round(hi, 1)], "hops_in_window": len(hops),
                                    "off_channel_share": round(share, 2), "sigma": round(float(sigma), 1)})

    def _hop_centre(self, p: np.ndarray, s: int, e: int) -> float:
        """Power-weighted centre of a hop (MHz), from its bins and one neighbour each
        side, after taking the noise floor off."""
        a, b = max(0, s - 1), min(p.size, e + 1)
        floor = np.power(10.0, self.baseline.median[a:b] / 10.0) * self.baseline.mean_over_median
        w = np.power(10.0, p[a:b] / 10.0) - floor
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        tot = float(w.sum())
        return float((w * self.freqs[a:b]).sum() / tot) if tot > 0 else float(self.freqs[(s + e - 1) // 2])

    def _raster(self) -> dict[str, Any]:
        """Do the hops in the window share a channel raster that is not whole MHz?"""
        fp = self.fp
        frac = np.array([h[3] % 1.0 for h in self._hops])
        dist = np.minimum(frac, 1.0 - frac)                       # distance from a whole MHz
        off = dist >= fp.raster_min_offset_mhz
        info: dict[str, Any] = {"on_whole_mhz": round(float(np.mean(~off)), 2)}
        if int(off.sum()) < fp.raster_min_hops:
            return info
        med = float(np.median(frac[off]))
        agree = off & (np.abs(frac - med) <= fp.raster_tolerance_mhz)
        centres = [h[1] for h, a in zip(self._hops, agree) if a]
        if (int(agree.sum()) >= fp.raster_min_hops and agree.sum() / off.sum() >= fp.raster_min_share
                and count_distinct(centres, fp.min_separation_mhz) >= fp.min_distinct_hops):
            info["raster_offset_mhz"] = round(med, 2)
            info["raster_hops"] = int(agree.sum())
        return info

    def _isolation_db(self, p: np.ndarray, lin: np.ndarray, s: int, e: int, k: int) -> float:
        """How far the spike at bin ``k`` stands above the rest of its capture slice (dB)."""
        sl = self._slices()
        others = sl == sl[k]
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
        self.link_params = _params_from(LinkParams, params.get("link"))
        self.sparse_params = _params_from(SparseParams, params.get("sparse"))
        self.bands = {b.name: b for b in bands}
        # Guards _per_band: the RF thread processes frames while the dashboard
        # thread may ask for a recalibration at any moment.
        self._lock = threading.RLock()
        self.recalibrations = 0
        self.reset()

    def _new_band(self, b: BandConfig) -> BandClassifier:
        return BandClassifier(b, self.baseline_params, self.fhss_params, self.vtx_params, self.carrier_model,
                              self.burst_params, self.link_params, self.sparse_params)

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
