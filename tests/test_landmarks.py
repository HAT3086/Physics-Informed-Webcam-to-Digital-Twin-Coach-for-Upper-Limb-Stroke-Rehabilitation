"""Unit tests for canonical 3D transforms and upper-body biomechanical metrics."""

from __future__ import annotations

import numpy as np
import pytest

from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_HIP,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_NOSE,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HIP,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    compute_biomechanical_metrics,
    mp_world_to_canonical,
)


def _make_neutral_pose() -> np.ndarray:
    """Construct a synthetic neutral seated upper-body skeleton in canonical Z-up meters."""
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_NOSE] = [0.05, 0.0, 0.72]
    pts[IDX_LEFT_HIP] = [0.0, 0.12, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.12, 0.0]
    pts[IDX_LEFT_SHOULDER] = [0.0, 0.20, 0.50]
    pts[IDX_RIGHT_SHOULDER] = [0.0, -0.20, 0.50]
    # Arms hanging straight down
    pts[IDX_LEFT_ELBOW] = [0.0, 0.20, 0.20]
    pts[IDX_LEFT_WRIST] = [0.0, 0.20, -0.05]
    pts[IDX_RIGHT_ELBOW] = [0.0, -0.20, 0.20]
    pts[IDX_RIGHT_WRIST] = [0.0, -0.20, -0.05]
    return pts


def _rotate_z(vec: np.ndarray, angle_deg: float) -> np.ndarray:
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot @ vec


def test_mp_world_to_canonical_is_proper_rotation() -> None:
    basis_mp = np.eye(3, dtype=np.float64)
    canonical_basis = mp_world_to_canonical(basis_mp)
    # Orthogonal matrix: columns/rows form orthonormal basis, determinant +1.
    assert np.allclose(canonical_basis @ canonical_basis.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(canonical_basis), 1.0, atol=1e-12)

    pts_mp = np.array([[0.2, -0.5, -0.1], [-0.3, 0.1, 0.4]])
    pts_can = mp_world_to_canonical(pts_mp)
    assert np.isclose(
        np.linalg.norm(pts_mp[1] - pts_mp[0]),
        np.linalg.norm(pts_can[1] - pts_can[0]),
        atol=1e-12,
    )


def test_neutral_pose_and_elbow_flexion() -> None:
    pts = _make_neutral_pose()
    metrics = compute_biomechanical_metrics(pts)
    assert metrics.trunk_forward_lean_deg == pytest.approx(0.0, abs=1e-6)
    assert metrics.trunk_lateral_lean_deg == pytest.approx(0.0, abs=1e-6)
    assert metrics.trunk_rotation_deg == pytest.approx(0.0, abs=1e-6)
    assert metrics.left_elbow_flexion_deg == pytest.approx(0.0, abs=1e-6)
    assert metrics.right_elbow_flexion_deg == pytest.approx(0.0, abs=1e-6)
    assert metrics.left_shoulder_elevation_angle_deg == pytest.approx(0.0, abs=1e-6)

    # Bend left elbow 90 deg forward (+X) and raise right arm horizontally (+Y / -Y).
    pts[IDX_LEFT_WRIST] = pts[IDX_LEFT_ELBOW] + np.array([0.25, 0.0, 0.0])
    pts[IDX_RIGHT_ELBOW] = pts[IDX_RIGHT_SHOULDER] + np.array([0.0, -0.30, 0.0])
    pts[IDX_RIGHT_WRIST] = pts[IDX_RIGHT_ELBOW] + np.array([0.0, -0.25, 0.0])
    bent = compute_biomechanical_metrics(pts)
    assert bent.left_elbow_flexion_deg == pytest.approx(90.0, abs=1e-6)
    assert bent.right_shoulder_elevation_angle_deg == pytest.approx(90.0, abs=1e-6)


def test_forward_and_lateral_trunk_lean() -> None:
    pts_fwd = _make_neutral_pose()
    rad = np.radians(20.0)
    dx, dz = 0.50 * np.sin(rad), 0.50 * np.cos(rad)
    pts_fwd[IDX_LEFT_SHOULDER] = [dx, 0.20, dz]
    pts_fwd[IDX_RIGHT_SHOULDER] = [dx, -0.20, dz]
    m_fwd = compute_biomechanical_metrics(pts_fwd)
    assert m_fwd.trunk_forward_lean_deg == pytest.approx(20.0, abs=1e-5)
    assert m_fwd.trunk_lateral_lean_deg == pytest.approx(0.0, abs=1e-5)

    pts_lat = _make_neutral_pose()
    rad_lat = np.radians(15.0)
    dy_shift, dz_lat = 0.50 * np.sin(rad_lat), 0.50 * np.cos(rad_lat)
    pts_lat[IDX_LEFT_SHOULDER] = [0.0, 0.20 + dy_shift, dz_lat]
    pts_lat[IDX_RIGHT_SHOULDER] = [0.0, -0.20 + dy_shift, dz_lat]
    m_lat = compute_biomechanical_metrics(pts_lat)
    assert m_lat.trunk_lateral_lean_deg == pytest.approx(15.0, abs=1e-5)
    assert m_lat.trunk_forward_lean_deg == pytest.approx(0.0, abs=1e-5)


def test_axial_trunk_rotation_and_shoulder_hike() -> None:
    pts_rot = _make_neutral_pose()
    # Rotate shoulder girdle by -25 deg around Z
    pts_rot[IDX_LEFT_SHOULDER] = _rotate_z(pts_rot[IDX_LEFT_SHOULDER], -25.0)
    pts_rot[IDX_RIGHT_SHOULDER] = _rotate_z(pts_rot[IDX_RIGHT_SHOULDER], -25.0)
    m_rot = compute_biomechanical_metrics(pts_rot)
    assert abs(m_rot.trunk_rotation_deg) == pytest.approx(25.0, abs=1e-5)

    # Calibrate neutral pose, then hike right shoulder upward by +4 cm.
    from rehab_coach.vision.calibration import NeutralCalibrator
    from rehab_coach.vision.landmarks import UpperBodyPoseFrame

    neutral = _make_neutral_pose()
    cal = NeutralCalibrator(duration_sec=0.5, min_frames=5)
    for i in range(6):
        cal.update(
            UpperBodyPoseFrame(
                timestamp_sec=i * 0.1,
                world_xyz=neutral.copy(),
                image_xy=np.zeros((9, 2)),
                visibility=np.ones(9),
                is_reliable=True,
            )
        )
    assert cal.is_calibrated

    hiked = _make_neutral_pose()
    hiked[IDX_RIGHT_SHOULDER, 2] += 0.04
    m_hike = compute_biomechanical_metrics(hiked, baseline=cal.baseline)
    assert m_hike.right_shoulder_elevation_cm == pytest.approx(4.0, abs=1e-4)
    assert m_hike.left_shoulder_elevation_cm == pytest.approx(0.0, abs=1e-4)
