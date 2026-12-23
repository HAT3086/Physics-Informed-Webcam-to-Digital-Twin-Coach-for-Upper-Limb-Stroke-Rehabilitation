"""Real-time closed-loop coaching, capture, inference, profiling, and HUD modules."""

from rehab_coach.app.capture import ThreadedCameraCapture
from rehab_coach.app.coaching import CoachingEngine, CoachingState
from rehab_coach.app.hud import draw_coach_hud
from rehab_coach.app.inference import (
    PredictionResult,
    SlidingWindowClassifier,
    normalize_arm_sum,
    resolve_device,
)
from rehab_coach.app.profiler import StageProfiler

__all__ = [
    "CoachingEngine",
    "CoachingState",
    "PredictionResult",
    "SlidingWindowClassifier",
    "StageProfiler",
    "ThreadedCameraCapture",
    "draw_coach_hud",
    "normalize_arm_sum",
    "resolve_device",
]
