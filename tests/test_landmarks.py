"""Unit tests for canonical 3D transforms and upper-body biomechanical metrics."""

from __future__ import annotations

from types import SimpleNamespace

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
    UPPER_BODY_INDICES,
    compute_biomechanical_metrics,
    extract_upper_body_arrays,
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


def _mock_mp_result(
    image_xy_map: dict[str, tuple[float, float]] | None = None,
    world_xyz_map: dict[str, tuple[float, float, float]] | None = None,
    vis_map: dict[str, float] | None = None,
    pres_map: dict[str, float] | None = None,
) -> SimpleNamespace:
    img_lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    wld_lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]

    defaults_wld = {
        "nose": (0.0, -0.70, -0.05),
        "left_shoulder": (0.20, -0.50, 0.0),
        "right_shoulder": (-0.20, -0.50, 0.0),
        "left_elbow": (0.20, -0.20, 0.0),
        "right_elbow": (-0.20, -0.20, 0.0),
        "left_wrist": (0.20, 0.05, 0.0),
        "right_wrist": (-0.20, 0.05, 0.0),
        "left_hip": (0.12, 0.0, 0.0),
        "right_hip": (-0.12, 0.0, 0.0),
    }
    defaults_img = {
        "nose": (0.50, 0.20),
        "left_shoulder": (0.62, 0.35),
        "right_shoulder": (0.38, 0.35),
        "left_elbow": (0.65, 0.52),
        "right_elbow": (0.35, 0.52),
        "left_wrist": (0.65, 0.68),
        "right_wrist": (0.35, 0.68),
        "left_hip": (0.58, 0.72),
        "right_hip": (0.42, 0.72),
    }
    for name, idx in UPPER_BODY_INDICES.items():
        wx, wy, wz = (world_xyz_map or {}).get(name, defaults_wld[name])
        ix, iy = (image_xy_map or {}).get(name, defaults_img[name])
        v = (vis_map or {}).get(name, 0.95)
        p = (pres_map or {}).get(name, 0.95)
        img_lms[idx] = SimpleNamespace(x=ix, y=iy, z=0.0, visibility=v, presence=p)
        wld_lms[idx] = SimpleNamespace(x=wx, y=wy, z=wz, visibility=v, presence=p)
    return SimpleNamespace(pose_landmarks=[img_lms], pose_world_landmarks=[wld_lms])


def test_extract_upper_body_presence_out_of_frame_and_duplicate_wrist() -> None:
    # (a) Off-frame image_xy zeroes effective visibility despite high raw visibility/presence
    res_oof = _mock_mp_result(
        image_xy_map={"left_wrist": (0.5, 1.10), "left_hip": (0.5, 1.15), "right_hip": (0.5, 1.15)},
        vis_map={"left_wrist": 0.98},
        pres_map={"left_wrist": 0.98},
    )
    out_oof = extract_upper_body_arrays(res_oof)
    assert out_oof is not None
    _, _, vis_oof, is_rel_oof = out_oof
    assert vis_oof[IDX_LEFT_WRIST] == pytest.approx(0.0)
    # Shoulders are still clearly visible -> desk-seated calibration remains reliable
    assert is_rel_oof is True

    # (b) Low presence lowers effective visibility even with high raw visibility
    res_pres = _mock_mp_result(
        vis_map={"left_elbow": 0.95},
        pres_map={"left_elbow": 0.25},
    )
    out_pres = extract_upper_body_arrays(res_pres)
    assert out_pres is not None
    _, _, vis_pres, _ = out_pres
    assert vis_pres[IDX_LEFT_ELBOW] == pytest.approx(0.25)

    # (c) Midline duplicate wrist collapse zeroes weaker wrist & low-conf elbow
    res_dup = _mock_mp_result(
        image_xy_map={"left_wrist": (0.50, 0.25), "right_wrist": (0.51, 0.25)},
        world_xyz_map={"left_wrist": (0.01, -0.65, -0.10), "right_wrist": (-0.01, -0.65, -0.10)},
        vis_map={"left_elbow": 0.35, "left_wrist": 0.60, "right_elbow": 0.95, "right_wrist": 0.95},
        pres_map={"left_elbow": 0.35, "left_wrist": 0.60, "right_elbow": 0.95, "right_wrist": 0.95},
    )
    out_dup = extract_upper_body_arrays(res_dup)
    assert out_dup is not None
    _, _, vis_dup, _ = out_dup
    assert vis_dup[IDX_LEFT_WRIST] == pytest.approx(0.0)
    assert vis_dup[IDX_LEFT_ELBOW] == pytest.approx(0.0)
    assert vis_dup[IDX_RIGHT_WRIST] == pytest.approx(0.95)

    # (d) Genuinely clasped hands with both arms high confidence keep both wrists active
    res_clasp = _mock_mp_result(
        image_xy_map={"left_wrist": (0.50, 0.45), "right_wrist": (0.51, 0.45)},
        world_xyz_map={"left_wrist": (0.01, -0.45, -0.10), "right_wrist": (-0.01, -0.45, -0.10)},
        vis_map={"left_elbow": 0.90, "left_wrist": 0.88, "right_elbow": 0.92, "right_wrist": 0.90},
        pres_map={"left_elbow": 0.90, "left_wrist": 0.88, "right_elbow": 0.92, "right_wrist": 0.90},
    )
    out_clasp = extract_upper_body_arrays(res_clasp)
    assert out_clasp is not None
    _, _, vis_clasp, _ = out_clasp
    assert vis_clasp[IDX_LEFT_WRIST] >= 0.85
    assert vis_clasp[IDX_RIGHT_WRIST] >= 0.85


def test_hands_behind_head_in_frame_self_occlusion_rescued_and_not_suppressed() -> None:
    # Knitted hands behind head: both elbows clearly visible, wrists close inside frame,
    # low raw visibility (head occludes wrists), high presence, valid ~0.25m forearm length.
    res_behind = _mock_mp_result(
        image_xy_map={
            "left_elbow": (0.72, 0.30),
            "right_elbow": (0.28, 0.30),
            "left_wrist": (0.52, 0.22),
            "right_wrist": (0.48, 0.22),
        },
        world_xyz_map={
            "left_elbow": (0.30, -0.52, -0.02),
            "right_elbow": (-0.30, -0.52, -0.02),
            "left_wrist": (0.06, -0.62, 0.05),
            "right_wrist": (-0.06, -0.62, 0.05),
        },
        vis_map={"left_elbow": 0.95, "right_elbow": 0.95, "left_wrist": 0.12, "right_wrist": 0.12},
        pres_map={"left_elbow": 0.95, "right_elbow": 0.95, "left_wrist": 0.92, "right_wrist": 0.92},
    )
    out_behind = extract_upper_body_arrays(res_behind)
    assert out_behind is not None
    _, _, vis_behind, _ = out_behind
    assert vis_behind[IDX_LEFT_WRIST] >= 0.55
    assert vis_behind[IDX_RIGHT_WRIST] >= 0.55

    # Off-frame wrist must NOT be rescued even with high presence
    res_oof = _mock_mp_result(
        image_xy_map={"left_wrist": (0.65, 1.10)},
        vis_map={"left_elbow": 0.95, "left_wrist": 0.10},
        pres_map={"left_elbow": 0.95, "left_wrist": 0.95},
    )
    out_oof = extract_upper_body_arrays(res_oof)
    assert out_oof is not None
    _, _, vis_oof, _ = out_oof
    assert vis_oof[IDX_LEFT_WRIST] == pytest.approx(0.0)

    # Unrealistically stretched forearm (0.80m) must NOT be rescued
    res_long = _mock_mp_result(
        world_xyz_map={"left_elbow": (0.20, -0.20, 0.0), "left_wrist": (0.20, 0.60, 0.0)},
        vis_map={"left_elbow": 0.95, "left_wrist": 0.10},
        pres_map={"left_elbow": 0.95, "left_wrist": 0.95},
    )
    out_long = extract_upper_body_arrays(res_long)
    assert out_long is not None
    _, _, vis_long, _ = out_long
    assert vis_long[IDX_LEFT_WRIST] == pytest.approx(0.10)
