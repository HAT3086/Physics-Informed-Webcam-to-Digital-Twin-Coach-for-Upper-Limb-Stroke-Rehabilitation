"""Canonical 3D upper-body landmark extraction and kinematic metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from rehab_coach.vision.calibration import CalibrationBaseline

UPPER_BODY_INDICES: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

UPPER_BODY_NAMES: tuple[str, ...] = tuple(UPPER_BODY_INDICES.keys())
_MEDIAPIPE_IDS: tuple[int, ...] = tuple(UPPER_BODY_INDICES.values())
_NAME_TO_ROW: dict[str, int] = {name: i for i, name in enumerate(UPPER_BODY_NAMES)}

IDX_NOSE = _NAME_TO_ROW["nose"]
IDX_LEFT_SHOULDER = _NAME_TO_ROW["left_shoulder"]
IDX_RIGHT_SHOULDER = _NAME_TO_ROW["right_shoulder"]
IDX_LEFT_ELBOW = _NAME_TO_ROW["left_elbow"]
IDX_RIGHT_ELBOW = _NAME_TO_ROW["right_elbow"]
IDX_LEFT_WRIST = _NAME_TO_ROW["left_wrist"]
IDX_RIGHT_WRIST = _NAME_TO_ROW["right_wrist"]
IDX_LEFT_HIP = _NAME_TO_ROW["left_hip"]
IDX_RIGHT_HIP = _NAME_TO_ROW["right_hip"]

# Shoulders must be visible for reliable desk-seated trunk calibration;
# individual arm segments are gated independently via per-joint visibility.
_CORE_RELIABILITY_ROWS: tuple[int, ...] = (
    IDX_LEFT_SHOULDER,
    IDX_RIGHT_SHOULDER,
)

UPPER_BODY_EDGES: tuple[tuple[int, int], ...] = (
    (IDX_LEFT_SHOULDER, IDX_RIGHT_SHOULDER),
    (IDX_LEFT_SHOULDER, IDX_LEFT_ELBOW),
    (IDX_LEFT_ELBOW, IDX_LEFT_WRIST),
    (IDX_RIGHT_SHOULDER, IDX_RIGHT_ELBOW),
    (IDX_RIGHT_ELBOW, IDX_RIGHT_WRIST),
    (IDX_LEFT_SHOULDER, IDX_LEFT_HIP),
    (IDX_RIGHT_SHOULDER, IDX_RIGHT_HIP),
    (IDX_LEFT_HIP, IDX_RIGHT_HIP),
)


@dataclass(slots=True)
class UpperBodyPoseFrame:
    """Single frame of canonical upper-body 3D landmarks and 2D projections."""

    timestamp_sec: float
    world_xyz: np.ndarray  # shape (9, 3), right-handed MuJoCo Z-up meters, pelvis-centered
    image_xy: np.ndarray   # shape (9, 2), normalized [0, 1]
    visibility: np.ndarray  # shape (9,), [0, 1]
    is_reliable: bool


@dataclass(slots=True)
class BiomechanicalMetrics:
    """Upper-body posture and compensatory movement metrics."""

    trunk_forward_lean_deg: float
    trunk_lateral_lean_deg: float
    trunk_rotation_deg: float
    left_shoulder_elevation_cm: float
    right_shoulder_elevation_cm: float
    left_elbow_flexion_deg: float
    right_elbow_flexion_deg: float
    left_shoulder_elevation_angle_deg: float
    right_shoulder_elevation_angle_deg: float


@dataclass(slots=True)
class RawPostureGeometry:
    """Uncalibrated trunk/shoulder geometry shared by metrics and calibration."""

    trunk_forward_deg: float
    trunk_lateral_deg: float
    shoulder_yaw_deg: float
    left_shoulder_proj_m: float
    right_shoulder_proj_m: float
    torso_length_m: float
    left_upper_arm_m: float
    right_upper_arm_m: float
    left_forearm_m: float
    right_forearm_m: float
    shoulder_width_m: float
    u_trunk: np.ndarray


def mp_world_to_canonical(world_mp: np.ndarray) -> np.ndarray:
    """Transform MediaPipe world coordinates into canonical right-handed Z-up frame.

    MediaPipe world frame: +x image right, +y down, -z toward camera.
    Canonical MuJoCo Z-up frame:
      X = -z_mp (anterior / toward camera)
      Y = +x_mp (anatomical left / image right)
      Z = -y_mp (superior / up)
    This is an orthogonal proper rotation (det = +1).
    """
    arr = np.asarray(world_mp, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {arr.shape}")

    canonical = np.empty_like(arr)
    canonical[..., 0] = -arr[..., 2]
    canonical[..., 1] = arr[..., 0]
    canonical[..., 2] = -arr[..., 1]
    return canonical


def _landmark_score(
    image_lm: Any,
    world_lm: Any,
    attr: str,
    default: float = 1.0,
) -> float:
    val = getattr(image_lm, attr, None)
    if val is None:
        val = getattr(world_lm, attr, None)
    if val is None:
        return float(default)
    return float(np.clip(float(val), 0.0, 1.0))


def compute_in_frame_confidence(
    image_xy: np.ndarray,
    outer_margin: float = 0.04,
) -> np.ndarray:
    """Return 1.0 inside ``[0, 1]^2`` inclusive, ramping linearly to 0.0 at ``outer_margin`` outside."""
    pts = np.asarray(image_xy, dtype=np.float64)
    if outer_margin <= 0.0:
        in_bounds = np.all((pts >= 0.0) & (pts <= 1.0), axis=-1)
        return in_bounds.astype(np.float64)
    dx = np.maximum(0.0, np.maximum(-pts[..., 0], pts[..., 0] - 1.0))
    dy = np.maximum(0.0, np.maximum(-pts[..., 1], pts[..., 1] - 1.0))
    overflow = np.maximum(dx, dy)
    return np.clip(1.0 - overflow / float(outer_margin), 0.0, 1.0)


def rescue_in_frame_self_occluded_wrists(
    world_xyz: np.ndarray,
    image_xy: np.ndarray,
    raw_pres: np.ndarray,
    visibility: np.ndarray,
    in_frame: np.ndarray | None = None,
    min_elbow_vis: float = 0.60,
    min_wrist_presence: float = 0.65,
    min_in_frame: float = 0.90,
    min_forearm_m: float = 0.10,
    max_forearm_m: float = 0.45,
    rescue_scale: float = 0.68,
    max_rescue_vis: float = 0.65,
) -> np.ndarray:
    """Restore moderate confidence for in-frame wrists occluded behind the head/body."""
    out = np.asarray(visibility, dtype=np.float64).copy()
    frame_conf = compute_in_frame_confidence(image_xy) if in_frame is None else np.asarray(in_frame, dtype=np.float64)
    pres = np.asarray(raw_pres, dtype=np.float64)

    for el_idx, wr_idx in (
        (IDX_LEFT_ELBOW, IDX_LEFT_WRIST),
        (IDX_RIGHT_ELBOW, IDX_RIGHT_WRIST),
    ):
        forearm_len = float(np.linalg.norm(world_xyz[wr_idx] - world_xyz[el_idx]))
        if (
            out[el_idx] >= min_elbow_vis
            and frame_conf[wr_idx] >= min_in_frame
            and pres[wr_idx] >= min_wrist_presence
            and min_forearm_m <= forearm_len <= max_forearm_m
        ):
            rescued = min(max_rescue_vis, rescue_scale * float(pres[wr_idx]) * float(frame_conf[wr_idx]))
            out[wr_idx] = max(out[wr_idx], rescued)
    return out


def suppress_duplicate_midline_wrist(
    world_xyz: np.ndarray,
    image_xy: np.ndarray,
    visibility: np.ndarray,
    max_2d_dist: float = 0.075,
    max_3d_dist_m: float = 0.11,
    both_visible_threshold: float = 0.70,
    arm_conf_margin: float = 0.12,
) -> np.ndarray:
    """Zero out a lower-confidence wrist when BlazePose collapses both wrists together."""
    out = np.asarray(visibility, dtype=np.float64).copy()
    dist_2d = float(np.linalg.norm(image_xy[IDX_LEFT_WRIST] - image_xy[IDX_RIGHT_WRIST]))
    dist_3d = float(np.linalg.norm(world_xyz[IDX_LEFT_WRIST] - world_xyz[IDX_RIGHT_WRIST]))
    if dist_2d < max_2d_dist or dist_3d < max_3d_dist_m:
        l_min = float(min(out[IDX_LEFT_ELBOW], out[IDX_LEFT_WRIST]))
        r_min = float(min(out[IDX_RIGHT_ELBOW], out[IDX_RIGHT_WRIST]))
        both_elbows_visible = (
            out[IDX_LEFT_ELBOW] >= both_visible_threshold
            and out[IDX_RIGHT_ELBOW] >= both_visible_threshold
        )
        if (l_min >= both_visible_threshold and r_min >= both_visible_threshold) or both_elbows_visible:
            return out

        l_mean = 0.5 * float(out[IDX_LEFT_ELBOW] + out[IDX_LEFT_WRIST])
        r_mean = 0.5 * float(out[IDX_RIGHT_ELBOW] + out[IDX_RIGHT_WRIST])
        if r_mean >= l_mean + arm_conf_margin or (
            r_min >= l_min + arm_conf_margin and out[IDX_RIGHT_WRIST] >= out[IDX_LEFT_WRIST]
        ):
            out[IDX_LEFT_WRIST] = 0.0
            if out[IDX_LEFT_ELBOW] < 0.55:
                out[IDX_LEFT_ELBOW] = 0.0
        elif l_mean >= r_mean + arm_conf_margin or (
            l_min >= r_min + arm_conf_margin and out[IDX_LEFT_WRIST] >= out[IDX_RIGHT_WRIST]
        ):
            out[IDX_RIGHT_WRIST] = 0.0
            if out[IDX_RIGHT_ELBOW] < 0.55:
                out[IDX_RIGHT_ELBOW] = 0.0
    return out


def extract_upper_body_arrays(
    detection_result: Any,
    min_visibility: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool] | None:
    """Extract pelvis-centered canonical 3D pose, 2D image coords, visibility, and reliability."""
    world_lists = getattr(detection_result, "pose_world_landmarks", None)
    image_lists = getattr(detection_result, "pose_landmarks", None)
    if not world_lists or not image_lists:
        return None

    world_lms = world_lists[0]
    image_lms = image_lists[0]

    raw_world = np.array(
        [[world_lms[idx].x, world_lms[idx].y, world_lms[idx].z] for idx in _MEDIAPIPE_IDS],
        dtype=np.float64,
    )
    image_xy = np.array(
        [[image_lms[idx].x, image_lms[idx].y] for idx in _MEDIAPIPE_IDS],
        dtype=np.float64,
    )
    raw_vis = np.array(
        [_landmark_score(image_lms[idx], world_lms[idx], "visibility", 1.0) for idx in _MEDIAPIPE_IDS],
        dtype=np.float64,
    )
    raw_pres = np.array(
        [_landmark_score(image_lms[idx], world_lms[idx], "presence", 1.0) for idx in _MEDIAPIPE_IDS],
        dtype=np.float64,
    )

    world_xyz = mp_world_to_canonical(raw_world)
    pelvis_mid = 0.5 * (world_xyz[IDX_LEFT_HIP] + world_xyz[IDX_RIGHT_HIP])
    world_xyz = world_xyz - pelvis_mid

    in_frame = compute_in_frame_confidence(image_xy)
    visibility = np.clip(np.minimum(raw_vis, raw_pres) * in_frame, 0.0, 1.0)
    visibility = rescue_in_frame_self_occluded_wrists(
        world_xyz,
        image_xy,
        raw_pres,
        visibility,
        in_frame=in_frame,
    )
    visibility = suppress_duplicate_midline_wrist(world_xyz, image_xy, visibility)

    is_reliable = bool(np.all(visibility[list(_CORE_RELIABILITY_ROWS)] >= min_visibility))
    return world_xyz, image_xy, visibility, is_reliable


VALID_ACTIVE_ARMS: tuple[str, ...] = ("both", "left", "right")


def apply_active_arm_mask(
    visibility: np.ndarray | None,
    active_arm: str = "both",
) -> np.ndarray | None:
    """Zero out inactive arm elbow/wrist visibility while keeping shoulders active."""
    arm = str(active_arm).lower()
    if arm not in VALID_ACTIVE_ARMS:
        raise ValueError(f"Unsupported active_arm '{active_arm}'; expected one of {VALID_ACTIVE_ARMS}.")
    if arm == "both":
        return None if visibility is None else np.asarray(visibility, dtype=np.float64).copy()

    out = np.ones(9, dtype=np.float64) if visibility is None else np.asarray(visibility, dtype=np.float64).copy()
    if arm == "right":
        out[IDX_LEFT_ELBOW] = 0.0
        out[IDX_LEFT_WRIST] = 0.0
    else:
        out[IDX_RIGHT_ELBOW] = 0.0
        out[IDX_RIGHT_WRIST] = 0.0
    return out


def is_tracking_confident(
    visibility: np.ndarray | None,
    active_arm: str = "both",
    min_visibility: float = 0.45,
) -> bool:
    """Return True when both shoulders and the active arm meet minimum visibility."""
    arm = str(active_arm).lower()
    if arm not in VALID_ACTIVE_ARMS:
        raise ValueError(f"Unsupported active_arm '{active_arm}'; expected one of {VALID_ACTIVE_ARMS}.")
    if visibility is None:
        return True

    vis = np.asarray(visibility, dtype=np.float64)
    if vis[IDX_LEFT_SHOULDER] < min_visibility or vis[IDX_RIGHT_SHOULDER] < min_visibility:
        return False
    if arm == "left":
        return bool(max(vis[IDX_LEFT_ELBOW], vis[IDX_LEFT_WRIST]) >= min_visibility)
    if arm == "right":
        return bool(max(vis[IDX_RIGHT_ELBOW], vis[IDX_RIGHT_WRIST]) >= min_visibility)
    return bool(
        max(vis[IDX_LEFT_ELBOW], vis[IDX_LEFT_WRIST], vis[IDX_RIGHT_ELBOW], vis[IDX_RIGHT_WRIST])
        >= min_visibility
    )


def _wrap_angle_deg(angle_deg: float) -> float:
    return float(((angle_deg + 180.0) % 360.0) - 180.0)


def _vector_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def extract_raw_posture_geometry(world_xyz: np.ndarray) -> RawPostureGeometry:
    """Compute raw trunk angles, spine projections, and limb segment lengths."""
    pts = np.asarray(world_xyz, dtype=np.float64)
    l_sh = pts[IDX_LEFT_SHOULDER]
    r_sh = pts[IDX_RIGHT_SHOULDER]
    l_el = pts[IDX_LEFT_ELBOW]
    r_el = pts[IDX_RIGHT_ELBOW]
    l_wr = pts[IDX_LEFT_WRIST]
    r_wr = pts[IDX_RIGHT_WRIST]
    l_hip = pts[IDX_LEFT_HIP]
    r_hip = pts[IDX_RIGHT_HIP]

    pelvis_mid = 0.5 * (l_hip + r_hip)
    shoulder_mid = 0.5 * (l_sh + r_sh)
    trunk_vec = shoulder_mid - pelvis_mid
    torso_length_m = float(np.linalg.norm(trunk_vec))
    u_trunk = trunk_vec / max(torso_length_m, 1e-6)

    trunk_forward_deg = float(np.degrees(np.arctan2(trunk_vec[0], trunk_vec[2])))
    trunk_lateral_deg = float(np.degrees(np.arctan2(trunk_vec[1], trunk_vec[2])))

    shoulder_axis = l_sh - r_sh
    shoulder_yaw_deg = float(np.degrees(np.arctan2(shoulder_axis[0], shoulder_axis[1])))

    left_shoulder_proj_m = float(np.dot(l_sh - pelvis_mid, u_trunk))
    right_shoulder_proj_m = float(np.dot(r_sh - pelvis_mid, u_trunk))

    return RawPostureGeometry(
        trunk_forward_deg=trunk_forward_deg,
        trunk_lateral_deg=trunk_lateral_deg,
        shoulder_yaw_deg=shoulder_yaw_deg,
        left_shoulder_proj_m=left_shoulder_proj_m,
        right_shoulder_proj_m=right_shoulder_proj_m,
        torso_length_m=torso_length_m,
        left_upper_arm_m=float(np.linalg.norm(l_el - l_sh)),
        right_upper_arm_m=float(np.linalg.norm(r_el - r_sh)),
        left_forearm_m=float(np.linalg.norm(l_wr - l_el)),
        right_forearm_m=float(np.linalg.norm(r_wr - r_el)),
        shoulder_width_m=float(np.linalg.norm(shoulder_axis)),
        u_trunk=u_trunk,
    )


def compute_biomechanical_metrics(
    world_xyz: np.ndarray,
    baseline: CalibrationBaseline | None = None,
) -> BiomechanicalMetrics:
    """Compute clinically interpretable upper-body compensation & joint angles."""
    pts = np.asarray(world_xyz, dtype=np.float64)
    geom = extract_raw_posture_geometry(pts)

    if baseline is not None:
        forward_lean_deg = _wrap_angle_deg(geom.trunk_forward_deg - baseline.neutral_trunk_forward_deg)
        lateral_lean_deg = _wrap_angle_deg(geom.trunk_lateral_deg - baseline.neutral_trunk_lateral_deg)
        trunk_rotation_deg = _wrap_angle_deg(geom.shoulder_yaw_deg - baseline.neutral_shoulder_yaw_deg)
        left_hike_cm = (geom.left_shoulder_proj_m - baseline.neutral_left_shoulder_proj_m) * 100.0
        right_hike_cm = (geom.right_shoulder_proj_m - baseline.neutral_right_shoulder_proj_m) * 100.0
    else:
        forward_lean_deg = geom.trunk_forward_deg
        lateral_lean_deg = geom.trunk_lateral_deg
        trunk_rotation_deg = geom.shoulder_yaw_deg
        left_hike_cm = 0.0
        right_hike_cm = 0.0

    l_upper = pts[IDX_LEFT_ELBOW] - pts[IDX_LEFT_SHOULDER]
    l_fore = pts[IDX_LEFT_WRIST] - pts[IDX_LEFT_ELBOW]
    r_upper = pts[IDX_RIGHT_ELBOW] - pts[IDX_RIGHT_SHOULDER]
    r_fore = pts[IDX_RIGHT_WRIST] - pts[IDX_RIGHT_ELBOW]

    downward_trunk = -geom.u_trunk
    return BiomechanicalMetrics(
        trunk_forward_lean_deg=forward_lean_deg,
        trunk_lateral_lean_deg=lateral_lean_deg,
        trunk_rotation_deg=trunk_rotation_deg,
        left_shoulder_elevation_cm=left_hike_cm,
        right_shoulder_elevation_cm=right_hike_cm,
        left_elbow_flexion_deg=_vector_angle_deg(l_upper, l_fore),
        right_elbow_flexion_deg=_vector_angle_deg(r_upper, r_fore),
        left_shoulder_elevation_angle_deg=_vector_angle_deg(l_upper, downward_trunk),
        right_shoulder_elevation_angle_deg=_vector_angle_deg(r_upper, downward_trunk),
    )
