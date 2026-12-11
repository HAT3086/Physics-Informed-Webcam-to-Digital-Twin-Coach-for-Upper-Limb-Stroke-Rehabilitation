"""MuJoCo biomechanical digital twin, differential IK, and inverse dynamics."""

from rehab_coach.twin.dynamics import (
    InverseDynamicsResult,
    OnlineInverseDynamicsEstimator,
    compute_batch_inverse_dynamics,
    compute_region_overloads,
)
from rehab_coach.twin.ik import DifferentialIKSolver, IKResult
from rehab_coach.twin.model import (
    JOINT_NAMES,
    LOAD_INDICATOR_GEOMS,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
    Anthropometry,
    apply_anthropometry_inplace,
    build_upper_body_mjcf,
    load_upper_body_model,
)
from rehab_coach.twin.twin import (
    BiomechanicalTwin,
    compute_baseline_alignment_rotation,
    overload_to_rgba,
)

__all__ = [
    "Anthropometry",
    "BiomechanicalTwin",
    "DifferentialIKSolver",
    "IKResult",
    "InverseDynamicsResult",
    "JOINT_NAMES",
    "LOAD_INDICATOR_GEOMS",
    "OnlineInverseDynamicsEstimator",
    "TRACKED_LANDMARK_INDICES",
    "TRACKED_SITE_NAMES",
    "apply_anthropometry_inplace",
    "build_upper_body_mjcf",
    "compute_baseline_alignment_rotation",
    "compute_batch_inverse_dynamics",
    "compute_region_overloads",
    "load_upper_body_model",
    "overload_to_rgba",
]
