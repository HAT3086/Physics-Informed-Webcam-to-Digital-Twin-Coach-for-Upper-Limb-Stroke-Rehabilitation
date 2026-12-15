"""Parser and canonical Z-up coordinate mapper for the Toronto Rehab Stroke Pose Dataset."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rehab_coach.twin.model import Anthropometry
from rehab_coach.twin.twin import compute_baseline_alignment_rotation
from rehab_coach.vision.calibration import CalibrationBaseline
from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_HIP,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HIP,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    extract_raw_posture_geometry,
)

logger = logging.getLogger(__name__)

KINECT_NUM_JOINTS = 25
KINECT_SPINE_BASE = 0
KINECT_SPINE_MID = 1
KINECT_NECK = 2
KINECT_HEAD = 3
KINECT_SHOULDER_LEFT = 4
KINECT_ELBOW_LEFT = 5
KINECT_WRIST_LEFT = 6
KINECT_SHOULDER_RIGHT = 8
KINECT_ELBOW_RIGHT = 9
KINECT_WRIST_RIGHT = 10
KINECT_HIP_LEFT = 12
KINECT_HIP_RIGHT = 16
KINECT_SPINE_SHOULDER = 20

# Order matches rehab_coach.vision.landmarks.UPPER_BODY_NAMES:
# (nose/head, left_shoulder, right_shoulder, left_elbow, right_elbow,
#  left_wrist, right_wrist, left_hip, right_hip)
_UPPER_BODY_KINECT_INDICES: tuple[int, ...] = (
    KINECT_HEAD,
    KINECT_SHOULDER_LEFT,
    KINECT_SHOULDER_RIGHT,
    KINECT_ELBOW_LEFT,
    KINECT_ELBOW_RIGHT,
    KINECT_WRIST_LEFT,
    KINECT_WRIST_RIGHT,
    KINECT_HIP_LEFT,
    KINECT_HIP_RIGHT,
)

# Empirically verified from TRSPD Labels.csv across all 149 trials:
# raw integer codes are 1-indexed {1, 2, 3, 4}.
RAW_TRSPD_LABEL_TO_NAME: dict[int, str] = {
    1: "no_compensation",
    2: "shoulder_elevation",
    3: "trunk_rotation",
    4: "lean_forward",
}

TRSPD_CLASS_NAMES: tuple[str, ...] = (
    "no_compensation",
    "shoulder_elevation",
    "trunk_rotation",
    "lean_forward",
)

# TRSPD Joint_Positions.csv is normalized per frame so ||ShoulderLeft - ShoulderRight|| == 1.0,
# which inflates all segment lengths whenever Kinect shoulder depth foreshortens.
# Scaling each frame by its rigid 4-segment arm sum (2 * 0.29m + 2 * 0.25m = 1.08m)
# restores consistent adult meter scale without affecting lean, rotation, or shrug cues.
DEFAULT_SHOULDER_WIDTH_M = 0.38
DEFAULT_ARM_SUM_M = 1.08


@dataclass(slots=True, frozen=True)
class TRSPDTrialSpec:
    """Metadata locating one TRSPD trial on disk."""

    subject_id: str
    cohort: str  # "healthy" (H*) or "stroke" (P*)
    task_name: str
    active_side: str  # "left", "right", or "unknown"
    joints_path: Path
    labels_path: Path


@dataclass(slots=True)
class TRSPDTrial:
    """Loaded TRSPD trial in canonical MuJoCo Z-up coordinates with 0-indexed class labels."""

    spec: TRSPDTrialSpec
    timestamps: np.ndarray  # (T,) seconds
    world_xyz: np.ndarray   # (T, 9, 3) canonical Z-up meters, pelvis-centered
    labels: np.ndarray      # (T,) int64 in {0, 1, 2, 3}
    raw_labels: np.ndarray  # (T,) int64 in {1, 2, 3, 4}
    valid_mask: np.ndarray  # (T,) bool


def _infer_cohort(subject_id: str) -> str:
    if subject_id.upper().startswith("H"):
        return "healthy"
    if subject_id.upper().startswith("P"):
        return "stroke"
    return "unknown"


def _infer_active_side(task_name: str) -> str:
    tokens = task_name.split("_")
    for tok in reversed(tokens):
        if tok == "L":
            return "left"
        if tok == "R":
            return "right"
    return "unknown"


def _interpolate_invalid_frames(
    arr: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate dropped/invalid frames along axis 0 (edge-clamped)."""
    if np.all(valid_mask):
        return arr
    n_frames = arr.shape[0]
    if not np.any(valid_mask):
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    out = arr.copy()
    t_all = np.arange(n_frames, dtype=np.float64)
    t_valid = t_all[valid_mask]
    flat = out.reshape(n_frames, -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(t_all, t_valid, flat[valid_mask, col])
    return out


def kinect_to_canonical_upper_body(
    kinect_xyz: np.ndarray,
    target_shoulder_width_m: float | None = None,
    target_arm_sum_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Kinect v2 ``(T, 25, 3)`` skeletons into canonical pelvis-centered ``(T, 9, 3)``.

    Kinect Camera Space axes (verified empirically on TRSPD):
      +X_k = sensor's left (subject's right)
      +Y_k = up
      +Z_k = depth away from sensor
    Canonical MuJoCo Z-up axes (proper SO(3) rotation with det = +1):
      X_c = -Z_k (anterior / toward camera)
      Y_c = -X_k (anatomical left)
      Z_c = +Y_k (superior / up)
    """
    arr = np.asarray(kinect_xyz, dtype=np.float64)
    single_frame = False
    if arr.ndim == 2 and arr.shape == (KINECT_NUM_JOINTS, 3):
        arr = arr[None, :, :]
        single_frame = True
    elif arr.ndim != 3 or arr.shape[1:] != (KINECT_NUM_JOINTS, 3):
        raise ValueError(
            f"Expected shape (T, {KINECT_NUM_JOINTS}, 3) or ({KINECT_NUM_JOINTS}, 3), got {arr.shape}."
        )

    upper_k = arr[:, list(_UPPER_BODY_KINECT_INDICES), :]  # (T, 9, 3)

    finite_mask = np.all(np.isfinite(upper_k), axis=(1, 2))
    nonzero_mask = np.any(np.abs(upper_k) > 1e-8, axis=(1, 2))
    sh_vec = upper_k[:, IDX_LEFT_SHOULDER, :] - upper_k[:, IDX_RIGHT_SHOULDER, :]
    sh_widths = np.linalg.norm(sh_vec, axis=1)
    valid_mask = finite_mask & nonzero_mask & (sh_widths > 1e-4)

    upper_k = _interpolate_invalid_frames(upper_k, valid_mask)

    # Proper SO(3) rotation (det = +1)
    canonical = np.empty_like(upper_k)
    canonical[..., 0] = -upper_k[..., 2]
    canonical[..., 1] = -upper_k[..., 0]
    canonical[..., 2] = upper_k[..., 1]

    if target_arm_sum_m is not None:
        l_uarm = np.linalg.norm(
            canonical[:, IDX_LEFT_ELBOW, :] - canonical[:, IDX_LEFT_SHOULDER, :], axis=1
        )
        r_uarm = np.linalg.norm(
            canonical[:, IDX_RIGHT_ELBOW, :] - canonical[:, IDX_RIGHT_SHOULDER, :], axis=1
        )
        l_farm = np.linalg.norm(
            canonical[:, IDX_LEFT_WRIST, :] - canonical[:, IDX_LEFT_ELBOW, :], axis=1
        )
        r_farm = np.linalg.norm(
            canonical[:, IDX_RIGHT_WRIST, :] - canonical[:, IDX_RIGHT_ELBOW, :], axis=1
        )
        arm_sum = np.maximum(l_uarm + r_uarm + l_farm + r_farm, 1e-4)
        canonical *= (float(target_arm_sum_m) / arm_sum)[:, None, None]
    elif target_shoulder_width_m is not None:
        ref_widths = np.linalg.norm(
            canonical[:, IDX_LEFT_SHOULDER, :] - canonical[:, IDX_RIGHT_SHOULDER, :],
            axis=1,
        )
        med_width = float(np.median(ref_widths))
        if med_width > 1e-6:
            canonical *= float(target_shoulder_width_m) / med_width

    pelvis_mid = 0.5 * (canonical[:, IDX_LEFT_HIP, :] + canonical[:, IDX_RIGHT_HIP, :])
    canonical = canonical - pelvis_mid[:, None, :]

    if single_frame:
        return canonical[0], valid_mask
    return canonical, valid_mask


def discover_trspd_trials(data_root: str | Path) -> list[TRSPDTrialSpec]:
    """Discover all TRSPD subject/task directories under ``data_root`` or ``data_root/data_new``."""
    root = Path(data_root)
    candidate = root / "data_new"
    scan_root = candidate if candidate.is_dir() else root
    if not scan_root.is_dir():
        raise FileNotFoundError(f"TRSPD data directory does not exist: {scan_root}")

    specs: list[TRSPDTrialSpec] = []
    for sub_dir in sorted(p for p in scan_root.iterdir() if p.is_dir()):
        subject_id = sub_dir.name
        cohort = _infer_cohort(subject_id)
        for task_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            joints_path = task_dir / "Joint_Positions.csv"
            labels_path = task_dir / "Labels.csv"
            if joints_path.is_file() and labels_path.is_file():
                specs.append(
                    TRSPDTrialSpec(
                        subject_id=subject_id,
                        cohort=cohort,
                        task_name=task_dir.name,
                        active_side=_infer_active_side(task_dir.name),
                        joints_path=joints_path,
                        labels_path=labels_path,
                    )
                )
    return specs


def load_trspd_trial(
    spec: TRSPDTrialSpec,
    fps: float = 30.0,
    target_shoulder_width_m: float | None = None,
    target_arm_sum_m: float | None = DEFAULT_ARM_SUM_M,
) -> TRSPDTrial:
    """Load and parse one TRSPD trial into canonical Z-up metric coordinates and 0-indexed labels."""
    raw_pos = np.loadtxt(spec.joints_path, delimiter=",", dtype=np.float64)
    if raw_pos.ndim != 2 or raw_pos.shape[1] != 3:
        raise ValueError(f"Expected (N*25, 3) coordinates in {spec.joints_path}, got {raw_pos.shape}.")
    if raw_pos.shape[0] % KINECT_NUM_JOINTS != 0:
        raise ValueError(
            f"Row count {raw_pos.shape[0]} in {spec.joints_path} is not divisible by {KINECT_NUM_JOINTS}."
        )

    kinect_xyz = raw_pos.reshape(-1, KINECT_NUM_JOINTS, 3)
    raw_labels = np.loadtxt(spec.labels_path, delimiter=",", dtype=np.int64).reshape(-1)

    n_pos = kinect_xyz.shape[0]
    n_lbl = raw_labels.shape[0]
    if n_pos != n_lbl:
        diff = abs(n_pos - n_lbl)
        if diff > 5:
            raise ValueError(
                f"Frame count mismatch in {spec.subject_id}/{spec.task_name}: "
                f"{n_pos} poses vs {n_lbl} labels."
            )
        logger.warning(
            "Truncating minor frame mismatch in %s/%s (%d poses vs %d labels).",
            spec.subject_id,
            spec.task_name,
            n_pos,
            n_lbl,
        )
        n_keep = min(n_pos, n_lbl)
        kinect_xyz = kinect_xyz[:n_keep]
        raw_labels = raw_labels[:n_keep]

    invalid_codes = set(np.unique(raw_labels).tolist()) - set(RAW_TRSPD_LABEL_TO_NAME.keys())
    if invalid_codes:
        raise ValueError(
            f"Unexpected label codes {sorted(invalid_codes)} in {spec.labels_path}."
        )

    labels = raw_labels - 1  # Map 1..4 -> 0..3 matching TRSPD_CLASS_NAMES
    world_xyz, valid_mask = kinect_to_canonical_upper_body(
        kinect_xyz,
        target_shoulder_width_m=target_shoulder_width_m,
        target_arm_sum_m=target_arm_sum_m,
    )
    timestamps = np.arange(world_xyz.shape[0], dtype=np.float64) / float(fps)

    return TRSPDTrial(
        spec=spec,
        timestamps=timestamps,
        world_xyz=world_xyz,
        labels=labels,
        raw_labels=raw_labels,
        valid_mask=valid_mask,
    )


def _circular_median_deg(angles_deg: list[float]) -> float:
    rad = np.radians(np.asarray(angles_deg, dtype=np.float64))
    return float(np.degrees(np.arctan2(np.median(np.sin(rad)), np.median(np.cos(rad)))))


def estimate_subject_calibration(
    trials: list[TRSPDTrial],
    body_mass_kg: float = 75.0,
) -> tuple[CalibrationBaseline, Anthropometry, np.ndarray]:
    """Unsupervised per-subject calibration from all subject frames (zero label usage).

    Computes median limb dimensions and resting camera-tripod tilt/yaw alignment
    across a subject's trials without ever inspecting ground-truth labels.
    """
    if not trials:
        raise ValueError("Cannot estimate subject calibration from an empty trial list.")

    geoms = [
        extract_raw_posture_geometry(frame)
        for trial in trials
        for frame in trial.world_xyz
    ]
    baseline = CalibrationBaseline(
        neutral_trunk_forward_deg=_circular_median_deg([g.trunk_forward_deg for g in geoms]),
        neutral_trunk_lateral_deg=_circular_median_deg([g.trunk_lateral_deg for g in geoms]),
        neutral_shoulder_yaw_deg=_circular_median_deg([g.shoulder_yaw_deg for g in geoms]),
        neutral_left_shoulder_proj_m=float(np.median([g.left_shoulder_proj_m for g in geoms])),
        neutral_right_shoulder_proj_m=float(np.median([g.right_shoulder_proj_m for g in geoms])),
        torso_length_m=float(np.median([g.torso_length_m for g in geoms])),
        left_upper_arm_m=float(np.median([g.left_upper_arm_m for g in geoms])),
        right_upper_arm_m=float(np.median([g.right_upper_arm_m for g in geoms])),
        left_forearm_m=float(np.median([g.left_forearm_m for g in geoms])),
        right_forearm_m=float(np.median([g.right_forearm_m for g in geoms])),
        shoulder_width_m=float(np.median([g.shoulder_width_m for g in geoms])),
    )
    anthro = Anthropometry.from_calibration_baseline(baseline, body_mass_kg=body_mass_kg)
    align_rot = compute_baseline_alignment_rotation(baseline)
    return baseline, anthro, align_rot
