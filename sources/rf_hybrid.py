"""Hybrid RF source: real HackRF noise floor + simulated drone bursts.

Every live sweep from ``HackRFLive`` gets the currently-injected simulator
emitters added in the linear power domain before it reaches the classifier.
This exercises the detector against your real antenna, real noise, real local
Wi-Fi/Bluetooth - while the "drone" is synthetic.

``hackrf_sweep`` dB values are not calibrated dBm, so emitter powers (defined
relative to the simulator's -98 dBm floor) are shifted by the difference
between the live per-band floor and -98 dBm.  A "-62 dBm" FHSS hop therefore
appears ~36 dB above *your* measured floor, just like in pure simulation.
"""

from __future__ import annotations

import time
from typing import Iterator, Optional

import numpy as np

from core.models import SweepFrame
from sources.base import RFSource
from sources.hackrf_live import HackRFLive
from sources.rf_simulator import DEFAULT_DURATIONS, EmitterSet, dbm_to_mw, make_emitter, mw_to_dbm


class HybridRFSource(RFSource):
    name = "hackrf+sim"

    def __init__(self, live: HackRFLive, seed: Optional[int] = None,
                 sim_floor_dbm: float = -98.0, relative_power: bool = True):
        super().__init__()
        self.live = live
        self.emitters = EmitterSet()
        self.rng = np.random.default_rng(seed)
        self.sim_floor_dbm = sim_floor_dbm
        self.relative_power = relative_power
        self.floor: dict[str, float] = {}  # running estimate of each band's live floor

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

    def overlay(self, frame: SweepFrame) -> SweepFrame:
        p = frame.powers_dbm
        valid = ~np.isnan(p)
        if valid.any():
            med = float(np.median(p[valid]))
            prev = self.floor.get(frame.band.name)
            self.floor[frame.band.name] = med if prev is None else 0.95 * prev + 0.05 * med
        add_mw = self.emitters.render(frame.band.name, frame.freqs_mhz, frame.timestamp, self.rng)
        if not np.any(add_mw):
            return frame
        if self.relative_power and frame.band.name in self.floor:
            add_mw = add_mw * 10 ** ((self.floor[frame.band.name] - self.sim_floor_dbm) / 10.0)
        out = np.where(valid, mw_to_dbm(dbm_to_mw(np.where(valid, p, -200.0)) + add_mw), np.nan)
        return SweepFrame(band=frame.band, timestamp=frame.timestamp, powers_dbm=out,
                          sweep_index=frame.sweep_index)

    def frames(self) -> Iterator[SweepFrame]:
        for frame in self.live.frames():
            if self.stopped:
                return
            yield self.overlay(frame)

    def stop(self) -> None:
        super().stop()
        self.live.stop()

    def status(self) -> dict:
        st = self.live.status()
        st.update({"source": self.name, "injected": self.emitters.describe(time.time()),
                   "live_floor_db": {k: round(v, 1) for k, v in self.floor.items()}})
        return st
