"""Neutral seated posture calibration for normalizing user anatomy and resting pose."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rehab_coach.vision.landmarks import (
    RawPostureGeometry,
    UpperBodyPoseFrame,
    extract_raw_posture_geometry,
)


@dataclass(slots=True)
class CalibrationBaseline:
    """User-specific resting posture and anthropometric segment lengths."""

    neutral_trunk_forward_deg: float
    neutral_trunk_lateral_deg: float
    neutral_shoulder_yaw_deg: float
    neutral_left_shoulder_proj_m: float
    neutral_right_shoulder_proj_m: float
    torso_length_m: float
    left_upper_arm_m: float
    right_upper_arm_m: float
    left_forearm_m: float
    right_forearm_m: float
    shoulder_width_m: float


def _circular_median_deg(angles_deg: list[float]) -> float:
    rad = np.radians(np.asarray(angles_deg, dtype=np.float64))
    return float(np.degrees(np.arctan2(np.median(np.sin(rad)), np.median(np.cos(rad)))))


class NeutralCalibrator:
    """Collects reliable frames during a resting window and computes median baselines."""

    def __init__(self, duration_sec: float = 2.0, min_frames: int = 20) -> None:
        if duration_sec <= 0.0:
            raise ValueError("duration_sec must be positive.")
        if min_frames <= 0:
            raise ValueError("min_frames must be positive.")

        self.duration_sec = float(duration_sec)
        self.min_frames = int(min_frames)

        self._start_time_sec: float | None = None
        self._samples: list[RawPostureGeometry] = []
        self._baseline: CalibrationBaseline | None = None

    @property
    def baseline(self) -> CalibrationBaseline | None:
        """Return computed baseline if calibration is complete, else None."""
        return self._baseline

    @property
    def is_calibrated(self) -> bool:
        """Return True once neutral calibration has completed."""
        return self._baseline is not None

    def reset(self) -> None:
        """Clear collected samples and baseline."""
        self._start_time_sec = None
        self._samples.clear()
        self._baseline = None

    def start(self, timestamp_sec: float) -> None:
        """Begin a fresh calibration window at ``timestamp_sec``."""
        self.reset()
        self._start_time_sec = float(timestamp_sec)

    def progress(self, timestamp_sec: float) -> float:
        """Return calibration progress in [0.0, 1.0]."""
        if self._baseline is not None:
            return 1.0
        if self._start_time_sec is None:
            return 0.0
        elapsed = max(0.0, float(timestamp_sec) - self._start_time_sec)
        time_frac = min(1.0, elapsed / self.duration_sec)
        frame_frac = min(1.0, len(self._samples) / self.min_frames)
        return float(min(time_frac, frame_frac))

    def update(self, frame: UpperBodyPoseFrame) -> bool:
        """Ingest one pose frame; return True once baseline is finalized."""
        if self._baseline is not None:
            return True

        if self._start_time_sec is None:
            self._start_time_sec = frame.timestamp_sec

        if frame.is_reliable:
            self._samples.append(extract_raw_posture_geometry(frame.world_xyz))

        elapsed = frame.timestamp_sec - self._start_time_sec
        if elapsed >= self.duration_sec and len(self._samples) >= self.min_frames:
            self._baseline = self._finalize_baseline()
            return True
        return False

    def _finalize_baseline(self) -> CalibrationBaseline:
        return CalibrationBaseline(
            neutral_trunk_forward_deg=_circular_median_deg(
                [s.trunk_forward_deg for s in self._samples]
            ),
            neutral_trunk_lateral_deg=_circular_median_deg(
                [s.trunk_lateral_deg for s in self._samples]
            ),
            neutral_shoulder_yaw_deg=_circular_median_deg(
                [s.shoulder_yaw_deg for s in self._samples]
            ),
            neutral_left_shoulder_proj_m=float(
                np.median([s.left_shoulder_proj_m for s in self._samples])
            ),
            neutral_right_shoulder_proj_m=float(
                np.median([s.right_shoulder_proj_m for s in self._samples])
            ),
            torso_length_m=float(np.median([s.torso_length_m for s in self._samples])),
            left_upper_arm_m=float(np.median([s.left_upper_arm_m for s in self._samples])),
            right_upper_arm_m=float(np.median([s.right_upper_arm_m for s in self._samples])),
            left_forearm_m=float(np.median([s.left_forearm_m for s in self._samples])),
            right_forearm_m=float(np.median([s.right_forearm_m for s in self._samples])),
            shoulder_width_m=float(np.median([s.shoulder_width_m for s in self._samples])),
        )
