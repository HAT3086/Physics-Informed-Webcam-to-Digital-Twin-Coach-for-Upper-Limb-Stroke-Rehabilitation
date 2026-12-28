"""MediaPipe Pose Landmarker wrapper with One-Euro filtering."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from rehab_coach.config import FilterConfig, PoseConfig
from rehab_coach.vision.filtering import OneEuroFilter
from rehab_coach.vision.landmarks import UpperBodyPoseFrame, extract_upper_body_arrays
from rehab_coach.vision.stabilizer import PoseLandmarkStabilizer

_MODEL_URL_TEMPLATE = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
)
_VALID_VARIANTS = {"lite", "full", "heavy"}


def ensure_pose_landmarker_model(model_path: str | Path, variant: str = "full") -> Path:
    """Download the MediaPipe Pose Landmarker .task bundle if it is not already cached."""
    if variant not in _VALID_VARIANTS:
        raise ValueError(f"Unsupported pose model variant '{variant}'; expected one of {_VALID_VARIANTS}.")

    target = Path(model_path)
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    url = _MODEL_URL_TEMPLATE.format(variant=variant)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(target)
    return target


class MediaPipePoseEstimator:
    """Real-time 3D upper-body pose estimator backed by MediaPipe Pose Landmarker."""

    def __init__(
        self,
        pose_cfg: PoseConfig | None = None,
        filter_cfg: FilterConfig | None = None,
    ) -> None:
        self.pose_cfg = pose_cfg or PoseConfig()
        self.filter_cfg = filter_cfg or FilterConfig()

        model_path = ensure_pose_landmarker_model(
            self.pose_cfg.model_path,
            variant=self.pose_cfg.model_variant,
        )
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.pose_cfg.min_pose_detection_confidence,
            min_pose_presence_confidence=self.pose_cfg.min_pose_presence_confidence,
            min_tracking_confidence=self.pose_cfg.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._stabilizer = PoseLandmarkStabilizer()
        self._world_filter = OneEuroFilter(
            min_cutoff=self.filter_cfg.min_cutoff,
            beta=self.filter_cfg.beta,
            d_cutoff=self.filter_cfg.d_cutoff,
        )
        self._image_filter = OneEuroFilter(
            min_cutoff=self.filter_cfg.min_cutoff,
            beta=self.filter_cfg.beta,
            d_cutoff=self.filter_cfg.d_cutoff,
        )
        self._last_timestamp_ms: int = -1

    def reset_filters(self) -> None:
        """Reset temporal landmark stabilizer and One-Euro filters."""
        self._stabilizer.reset()
        self._world_filter.reset()
        self._image_filter.reset()

    def process_bgr(self, frame_bgr: np.ndarray, timestamp_sec: float) -> UpperBodyPoseFrame | None:
        """Run 3D pose estimation and One-Euro smoothing on one BGR frame."""
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        ts_ms = int(round(timestamp_sec * 1000.0))
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        extracted = extract_upper_body_arrays(
            result,
            min_visibility=self.pose_cfg.min_joint_visibility,
        )
        if extracted is None:
            return None

        world_xyz, image_xy, visibility, is_reliable = extracted
        smooth_ts = ts_ms / 1000.0
        world_xyz, image_xy, visibility = self._stabilizer.update(
            world_xyz, image_xy, visibility, smooth_ts
        )
        world_xyz = self._world_filter.filter(world_xyz, smooth_ts)
        image_xy = self._image_filter.filter(image_xy, smooth_ts)

        return UpperBodyPoseFrame(
            timestamp_sec=smooth_ts,
            world_xyz=world_xyz,
            image_xy=image_xy,
            visibility=visibility,
            is_reliable=is_reliable,
        )

    def close(self) -> None:
        """Release underlying MediaPipe native resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> MediaPipePoseEstimator:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
