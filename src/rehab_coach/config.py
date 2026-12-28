"""Configuration dataclasses and YAML loader for Rehab Coach."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    beta: float = 0.8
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
class TorqueRefConfig:
    lumbar: float = 35.0
    shoulder: float = 26.0
    elbow: float = 12.0


@dataclass(slots=True)
class TwinConfig:
    body_mass_kg: float = 75.0
    ik_max_iters: int = 15
    ik_damping: float = 0.03
    ik_step_size: float = 0.7
    ik_posture_weight: float = 0.02
    ik_shoulder_rot_weight: float = 0.08
    ik_temporal_weight: float = 0.015
    ik_min_visibility: float = 0.45
    ik_full_visibility: float = 0.75
    ik_occluded_decay: float = 0.85
    ik_wrist_occluded_decay: float = 0.985
    ik_branch_escape_cooldown: int = 6
    qpos_min_cutoff: float = 3.5
    qpos_beta: float = 0.8
    qvel_min_cutoff: float = 3.0
    qvel_beta: float = 0.2
    max_qacc_rad_s2: float = 25.0
    overload_color_ema: float = 0.25
    torque_ref_nm: TorqueRefConfig = field(default_factory=TorqueRefConfig)


@dataclass(slots=True)
class TrainConfig:
    window_size: int = 45
    train_stride: int = 3
    eval_stride: int = 1
    batch_size: int = 512
    epochs: int = 25
    lr: float = 0.002
    weight_decay: float = 0.01
    dropout: float = 0.2
    hidden_dim: int = 64
    label_smoothing: float = 0.05
    class_weight_power: float = 0.5
    seed: int = 42


@dataclass(slots=True)
class CoachConfig:
    checkpoint_path: str = "models/rehab_classifier_best.pth"
    device: str = "cpu"
    prob_ema_alpha: float = 0.25
    alert_prob_threshold: float = 0.45
    clear_prob_threshold: float = 0.30
    min_alert_frames: int = 6
    overload_warn_threshold: float = 0.90
    target_arm_sum_m: float = 1.08
    active_arm: str = "both"
    min_tracking_visibility: float = 0.45
    low_conf_clear_frames: int = 3
    kinematic_gate_ratio: float = 0.50


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig
    pose: PoseConfig
    filter: FilterConfig
    calibration: CalibrationConfig
    thresholds: ThresholdConfig
    twin: TwinConfig = field(default_factory=TwinConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    coach: CoachConfig = field(default_factory=CoachConfig)


def _build_section(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    return cls(**(raw or {}))


def _build_twin_config(raw: dict[str, Any] | None) -> TwinConfig:
    data = dict(raw or {})
    torque_ref = _build_section(TorqueRefConfig, data.pop("torque_ref_nm", None))
    return TwinConfig(**data, torque_ref_nm=torque_ref)


def validate_config(cfg: AppConfig) -> AppConfig:
    """Validate cross-field invariants on loaded application configuration."""
    if cfg.coach.active_arm not in ("both", "left", "right"):
        raise ValueError(
            f"coach.active_arm must be 'both', 'left', or 'right'; got '{cfg.coach.active_arm}'."
        )
    if not (0.0 <= cfg.coach.clear_prob_threshold <= cfg.coach.alert_prob_threshold <= 1.0):
        raise ValueError(
            "Expected 0.0 <= coach.clear_prob_threshold <= coach.alert_prob_threshold <= 1.0."
        )
    if cfg.coach.kinematic_gate_ratio < 0.0:
        raise ValueError("coach.kinematic_gate_ratio must be >= 0.0.")
    if not (0.0 <= cfg.twin.ik_min_visibility < cfg.twin.ik_full_visibility <= 1.0):
        raise ValueError(
            "Expected 0.0 <= twin.ik_min_visibility < twin.ik_full_visibility <= 1.0."
        )
    if not (0.0 <= cfg.twin.ik_occluded_decay < 1.0):
        raise ValueError("Expected 0.0 <= twin.ik_occluded_decay < 1.0.")
    if not (0.0 <= cfg.twin.ik_wrist_occluded_decay < 1.0):
        raise ValueError("Expected 0.0 <= twin.ik_wrist_occluded_decay < 1.0.")
    ref = cfg.twin.torque_ref_nm
    if ref.lumbar <= 0.0 or ref.shoulder <= 0.0 or ref.elbow <= 0.0:
        raise ValueError("All twin.torque_ref_nm values must be strictly positive.")
    return cfg


def load_config(path: str | Path) -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    cfg = AppConfig(
        camera=_build_section(CameraConfig, data.get("camera")),
        pose=_build_section(PoseConfig, data.get("pose")),
        filter=_build_section(FilterConfig, data.get("filter")),
        calibration=_build_section(CalibrationConfig, data.get("calibration")),
        thresholds=_build_section(ThresholdConfig, data.get("thresholds")),
        twin=_build_twin_config(data.get("twin")),
        train=_build_section(TrainConfig, data.get("train")),
        coach=_build_section(CoachConfig, data.get("coach")),
    )
    return validate_config(cfg)
