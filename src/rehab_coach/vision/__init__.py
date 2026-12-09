"""Vision perception, smoothing, calibration, and visualization modules."""

from rehab_coach.vision.calibration import CalibrationBaseline, NeutralCalibrator
from rehab_coach.vision.filtering import OneEuroFilter
from rehab_coach.vision.landmarks import (
    UPPER_BODY_EDGES,
    UPPER_BODY_INDICES,
    UPPER_BODY_NAMES,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
    compute_biomechanical_metrics,
    mp_world_to_canonical,
)
from rehab_coach.vision.pose_estimator import (
    MediaPipePoseEstimator,
    ensure_pose_landmarker_model,
)
from rehab_coach.vision.visualizer import draw_pose_hud

__all__ = [
    "BiomechanicalMetrics",
    "CalibrationBaseline",
    "MediaPipePoseEstimator",
    "NeutralCalibrator",
    "OneEuroFilter",
    "UPPER_BODY_EDGES",
    "UPPER_BODY_INDICES",
    "UPPER_BODY_NAMES",
    "UpperBodyPoseFrame",
    "compute_biomechanical_metrics",
    "draw_pose_hud",
    "ensure_pose_landmarker_model",
    "mp_world_to_canonical",
]
