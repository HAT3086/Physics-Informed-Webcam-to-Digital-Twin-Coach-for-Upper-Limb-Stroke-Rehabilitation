"""Vectorized One-Euro Filter for low-latency kinematic smoothing."""

from __future__ import annotations

import math

import numpy as np


def _smoothing_alpha(dt: float, cutoff: np.ndarray | float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., CHI 2012) for NumPy arrays.

    Preserves crisp responsiveness during rapid motion while suppressing
    high-frequency webcam landmark jitter near rest.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0:
            raise ValueError("Cutoff frequencies must be strictly positive.")
        if beta < 0.0:
            raise ValueError("beta must be non-negative.")

        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        """Clear filter state so the next sample initializes fresh."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, x: np.ndarray, timestamp_sec: float) -> np.ndarray:
        """Filter an observation array at ``timestamp_sec``."""
        x_arr = np.asarray(x, dtype=np.float64)

        if self._x_prev is None or self._t_prev is None:
            clean = np.nan_to_num(x_arr, nan=0.0)
            self._x_prev = clean.copy()
            self._dx_prev = np.zeros_like(clean)
            self._t_prev = float(timestamp_sec)
            return self._x_prev.copy()

        # Replace non-finite entries with the previous clean estimate.
        valid_mask = np.isfinite(x_arr)
        x_clean = np.where(valid_mask, x_arr, self._x_prev)

        dt = float(timestamp_sec) - self._t_prev
        if dt <= 1e-9:
            return self._x_prev.copy()

        dx = (x_clean - self._x_prev) / dt
        alpha_d = _smoothing_alpha(dt, self.d_cutoff)
        edx = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(edx)
        alpha_x = _smoothing_alpha(dt, cutoff)
        x_hat = alpha_x * x_clean + (1.0 - alpha_x) * self._x_prev

        self._x_prev = x_hat.copy()
        self._dx_prev = edx.copy()
        self._t_prev = float(timestamp_sec)
        return x_hat
