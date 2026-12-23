"""Unit tests for NeutralCalibrator gating and offset removal."""

from __future__ import annotations

import numpy as np
import pytest

from rehab_coach.vision.calibration import NeutralCalibrator
from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_HIP,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HIP,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    UpperBodyPoseFrame,
    compute_biomechanical_metrics,
)


def _pose_with_slouch(forward_deg: float, timestamp_sec: float, reliable: bool = True) -> UpperBodyPoseFrame:
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_LEFT_HIP] = [0.0, 0.12, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.12, 0.0]
    rad = np.radians(forward_deg)
    dx, dz = 0.50 * np.sin(rad), 0.50 * np.cos(rad)
    pts[IDX_LEFT_SHOULDER] = [dx, 0.20, dz]
    pts[IDX_RIGHT_SHOULDER] = [dx, -0.20, dz]
    return UpperBodyPoseFrame(
        timestamp_sec=timestamp_sec,
        world_xyz=pts,
        image_xy=np.zeros((9, 2), dtype=np.float64),
        visibility=np.ones(9, dtype=np.float64) if reliable else np.zeros(9, dtype=np.float64),
        is_reliable=reliable,
    )


def test_calibrator_waits_for_duration_and_min_frames() -> None:
    cal = NeutralCalibrator(duration_sec=1.0, min_frames=10)

    # Enough time elapsed, but only 3 reliable frames -> must stay uncalibrated.
    for i in range(3):
        done = cal.update(_pose_with_slouch(5.0, timestamp_sec=i * 0.6, reliable=True))
        assert not done
        assert not cal.is_calibrated

    # Feed remaining reliable frames -> completes once both thresholds satisfied.
    for i in range(7):
        done = cal.update(_pose_with_slouch(5.0, timestamp_sec=2.0 + i * 0.05, reliable=True))
    assert done
    assert cal.is_calibrated
    assert cal.baseline is not None
    assert cal.baseline.neutral_trunk_forward_deg == pytest.approx(5.0, abs=1e-5)


def test_calibrator_removes_resting_posture_offset() -> None:
    cal = NeutralCalibrator(duration_sec=0.5, min_frames=5)
    for i in range(10):
        cal.update(_pose_with_slouch(8.0, timestamp_sec=i * 0.1, reliable=True))

    assert cal.is_calibrated
    # User sits at resting 8 deg slouch -> calibrated forward lean should be ~0 deg.
    at_rest = compute_biomechanical_metrics(_pose_with_slouch(8.0, 1.0).world_xyz, baseline=cal.baseline)
    assert at_rest.trunk_forward_lean_deg == pytest.approx(0.0, abs=1e-5)

    # User leans 12 deg further forward (20 deg total) -> +12 deg delta.
    leaning = compute_biomechanical_metrics(_pose_with_slouch(20.0, 1.1).world_xyz, baseline=cal.baseline)
    assert leaning.trunk_forward_lean_deg == pytest.approx(12.0, abs=1e-5)


def test_calibrator_handles_offscreen_resting_arm_without_corrupting_lengths() -> None:
    cal = NeutralCalibrator(duration_sec=0.5, min_frames=5)
    for i in range(6):
        pts = np.zeros((9, 3), dtype=np.float64)
        pts[IDX_LEFT_HIP] = [0.0, 0.12, 0.0]
        pts[IDX_RIGHT_HIP] = [0.0, -0.12, 0.0]
        pts[IDX_LEFT_SHOULDER] = [0.0, 0.20, 0.50]
        pts[IDX_RIGHT_SHOULDER] = [0.0, -0.20, 0.50]
        pts[IDX_LEFT_ELBOW] = [0.0, 0.20, 0.20]
        pts[IDX_RIGHT_ELBOW] = [0.0, -0.20, 0.20]
        pts[IDX_RIGHT_WRIST] = [0.0, -0.20, -0.05]  # 0.25 m forearm
        pts[IDX_LEFT_WRIST] = [10.0, 0.20, 0.20]    # corrupted 10 m off-screen wrist

        vis = np.ones(9, dtype=np.float64)
        vis[IDX_LEFT_WRIST] = 0.0
        cal.update(
            UpperBodyPoseFrame(
                timestamp_sec=i * 0.1,
                world_xyz=pts,
                image_xy=np.zeros((9, 2), dtype=np.float64),
                visibility=vis,
                is_reliable=True,
            )
        )

    assert cal.is_calibrated and cal.baseline is not None
    assert cal.baseline.left_forearm_m == pytest.approx(cal.baseline.right_forearm_m, abs=1e-6)
    assert cal.baseline.left_forearm_m == pytest.approx(0.25, abs=1e-6)
