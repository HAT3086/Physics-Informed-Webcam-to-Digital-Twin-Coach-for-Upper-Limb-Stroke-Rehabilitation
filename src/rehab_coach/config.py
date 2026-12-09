"""Configuration dataclasses and YAML loader for Rehab Coach."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class CameraConfig:
    device_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    flip_horizontal: bool = True


@dataclass(slots=True)
class PoseConfig:
    model_variant: str = "full"
    model_path: str = "models/pose_landmarker_full.task"
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_joint_visibility: float = 0.5


@dataclass(slots=True)
class FilterConfig:
    min_cutoff: float = 1.2
    beta: float = 0.05
    d_cutoff: float = 1.0


@dataclass(slots=True)
class CalibrationConfig:
    duration_sec: float = 2.0
    min_frames: int = 20


@dataclass(slots=True)
class ThresholdConfig:
    trunk_forward_lean_deg: float = 15.0
    trunk_lateral_lean_deg: float = 12.0
    trunk_rotation_deg: float = 15.0
    shoulder_elevation_cm: float = 3.0


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig
    pose: PoseConfig
    filter: FilterConfig
    calibration: CalibrationConfig
    thresholds: ThresholdConfig


def _build_section(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    return cls(**(raw or {}))


def load_config(path: str | Path) -> AppConfig:
    """Load application configuration from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return AppConfig(
        camera=_build_section(CameraConfig, data.get("camera")),
        pose=_build_section(PoseConfig, data.get("pose")),
        filter=_build_section(FilterConfig, data.get("filter")),
        calibration=_build_section(CalibrationConfig, data.get("calibration")),
        thresholds=_build_section(ThresholdConfig, data.get("thresholds")),
    )
