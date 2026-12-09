"""Unit tests for the vectorized One-Euro kinematic filter."""

from __future__ import annotations

import numpy as np

from rehab_coach.vision.filtering import OneEuroFilter


def test_constant_signal_stays_constant() -> None:
    flt = OneEuroFilter(min_cutoff=1.2, beta=0.05, d_cutoff=1.0)
    target = np.array([[0.1, -0.2, 0.5], [0.3, 0.4, -0.1]], dtype=np.float64)

    for i in range(15):
        out = flt.filter(target, timestamp_sec=i / 30.0)
        assert np.allclose(out, target, atol=1e-12)


def test_noisy_sine_reduces_high_frequency_jitter() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 4.0, 240)
    # Realistic slow upper-limb rehab motion (~0.25 Hz, 0.30 m amplitude)
    clean = np.stack(
        [0.30 * np.sin(2.0 * np.pi * 0.25 * t), 0.30 * np.cos(2.0 * np.pi * 0.25 * t), np.zeros_like(t)],
        axis=1,
    )
    noisy = clean + rng.normal(0.0, 0.02, size=clean.shape)

    flt = OneEuroFilter(min_cutoff=1.5, beta=1.5, d_cutoff=1.0)
    filtered = np.stack([flt.filter(noisy[i], float(t[i])) for i in range(len(t))], axis=0)

    # Second differences measure high-frequency jitter; filtered should be much smoother.
    raw_jitter = np.mean(np.abs(np.diff(noisy, n=2, axis=0)))
    flt_jitter = np.mean(np.abs(np.diff(filtered, n=2, axis=0)))
    assert flt_jitter < raw_jitter * 0.4

    # Track true underlying low-frequency motion accurately after startup transient.
    rmse = np.sqrt(np.mean((filtered[15:] - clean[15:]) ** 2))
    assert rmse < 0.025


def test_duplicate_timestamp_and_nan_are_safe() -> None:
    flt = OneEuroFilter()
    x0 = np.array([1.0, 2.0, 3.0])
    out0 = flt.filter(x0, timestamp_sec=1.0)
    assert np.allclose(out0, x0)

    # Duplicate timestamp should not divide by zero or produce NaN.
    out_dup = flt.filter(np.array([2.0, 3.0, 4.0]), timestamp_sec=1.0)
    assert np.all(np.isfinite(out_dup))
    assert np.allclose(out_dup, x0)

    # NaN entries fall back cleanly without poisoning filter state.
    out_nan = flt.filter(np.array([np.nan, 2.5, np.inf]), timestamp_sec=1.05)
    assert np.all(np.isfinite(out_nan))


def test_reset_restores_initial_state() -> None:
    flt = OneEuroFilter()
    flt.filter(np.array([10.0, 10.0, 10.0]), timestamp_sec=0.0)
    flt.reset()
    fresh = np.array([-1.0, 0.5, 2.0])
    assert np.allclose(flt.filter(fresh, timestamp_sec=0.0), fresh)
