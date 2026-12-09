"""A small trained decision stump for persistent, narrow 5.8 GHz carriers."""
from collections import deque

import numpy as np


class CarrierFeatures:
    """Score local peaks by both excess above calibration and spectral prominence."""

    def __init__(self, window: int):
        if not 2 <= window <= 128:
            raise ValueError("carrier window must be 2..128 sweeps")
        self.history = deque(maxlen=window)
        self.last_time = None
        self.total = None

    def update(self, excess, timestamp):
        # A band revisit or USB disconnect starts a new persistence measurement.
        if self.last_time is None or not 0 < timestamp - self.last_time < 0.35:
            self.history.clear()
            self.total = np.zeros_like(excess, dtype=float)
        self.last_time = timestamp
        # Permit one bin of wobble. Both shoulders (2 MHz either side on
        # the Pi grid) must be observed and lower to reject wide plateaus.
        row = np.full(excess.shape, -10.0)
        if len(row) >= 9:
            peak = np.fmax.reduce((excess[3:-5], excess[4:-4], excess[5:-3]))
            shoulders = np.maximum(excess[:-8], excess[8:])
            value = np.minimum(peak, peak - shoulders)
            row[4:-4] = np.where(np.isfinite(value), np.clip(value, -10, 30), -10)
        if len(self.history) == self.history.maxlen:
            self.total -= self.history[0]
        self.history.append(row)
        self.total += row
        if len(self.history) == self.history.maxlen:
            return self.total / len(self.history)
        return None
