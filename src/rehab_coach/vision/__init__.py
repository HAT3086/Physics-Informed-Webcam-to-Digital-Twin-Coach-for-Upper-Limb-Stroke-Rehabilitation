"""Vision perception, smoothing, calibration, and visualization modules."""

from rehab_coach.vision.calibration import CalibrationBaseline, NeutralCalibrator
from rehab_coach.vision.filtering import OneEuroFilter
from rehab_coach.vision.landmarks import (
    UPPER_BODY_EDGES,
    UPPER_BODY_INDICES,
    UPPER_BODY_NAMES,
    VALID_ACTIVE_ARMS,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
    apply_active_arm_mask,
    compute_biomechanical_metrics,
    compute_in_frame_confidence,
    is_tracking_confident,
    mp_world_to_canonical,
    rescue_in_frame_self_occluded_wrists,
    suppress_duplicate_midline_wrist,
)
from rehab_coach.vision.pose_estimator import (
    MediaPipePoseEstimator,
    ensure_pose_landmarker_model,
)
from rehab_coach.vision.stabilizer import PoseLandmarkStabilizer
from rehab_coach.vision.visualizer import draw_pose_hud

__all__ = [
    "BiomechanicalMetrics",
    "CalibrationBaseline",
    "MediaPipePoseEstimator",
    "NeutralCalibrator",
    "OneEuroFilter",
    "PoseLandmarkStabilizer",
    "UPPER_BODY_EDGES",
    "UPPER_BODY_INDICES",
    "UPPER_BODY_NAMES",
    "UpperBodyPoseFrame",
    "VALID_ACTIVE_ARMS",
    "apply_active_arm_mask",
    "compute_biomechanical_metrics",
    "compute_in_frame_confidence",
    "draw_pose_hud",
    "ensure_pose_landmarker_model",
    "is_tracking_confident",
    "mp_world_to_canonical",
    "rescue_in_frame_self_occluded_wrists",
    "suppress_duplicate_midline_wrist",
]
