"""High-level MuJoCo biomechanical twin facade with overload color mapping."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rehab_coach.config import TwinConfig
from rehab_coach.twin.dynamics import (
    InverseDynamicsResult,
    OnlineInverseDynamicsEstimator,
)
from rehab_coach.twin.ik import DifferentialIKSolver, IKResult
from rehab_coach.twin.model import (
    LOAD_INDICATOR_GEOMS,
    Anthropometry,
    apply_anthropometry_inplace,
    load_upper_body_model,
)
from rehab_coach.vision.landmarks import apply_active_arm_mask

if TYPE_CHECKING:
    from rehab_coach.vision.calibration import CalibrationBaseline

_RGBA_GREEN = np.array([0.20, 0.85, 0.35, 1.0], dtype=np.float32)
_RGBA_AMBER = np.array([0.98, 0.72, 0.12, 1.0], dtype=np.float32)
_RGBA_RED = np.array([0.95, 0.22, 0.22, 1.0], dtype=np.float32)


def overload_to_rgba(overload: float) -> np.ndarray:
    """Map normalized joint overload in [0, inf) to a green->amber->red RGBA color."""
    val = float(np.clip(overload, 0.0, 1.5))
    if val <= 0.65:
        t = val / 0.65
        return ((1.0 - t) * _RGBA_GREEN + t * _RGBA_AMBER).astype(np.float32)
    t = min(1.0, (val - 0.65) / 0.35)
    return ((1.0 - t) * _RGBA_AMBER + t * _RGBA_RED).astype(np.float32)


def compute_baseline_alignment_rotation(baseline: CalibrationBaseline) -> np.ndarray:
    """Compute SO(3) rotation aligning user's resting posture to vertical canonical Z-up."""
    fwd = float(np.clip(baseline.neutral_trunk_forward_deg, -60.0, 60.0))
    lat = float(np.clip(baseline.neutral_trunk_lateral_deg, -60.0, 60.0))
    yaw = float(baseline.neutral_shoulder_yaw_deg)

    vz = np.array([np.tan(np.radians(fwd)), np.tan(np.radians(lat)), 1.0], dtype=np.float64)
    ez = vz / max(float(np.linalg.norm(vz)), 1e-8)

    s = np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw)), 0.0], dtype=np.float64)
    vy = s - float(np.dot(s, ez)) * ez
    ny = float(np.linalg.norm(vy))
    if ny < 1e-6:
        vy = np.array([0.0, 1.0, 0.0], dtype=np.float64) - ez[1] * ez
        ny = float(np.linalg.norm(vy))
    ey = vy / max(ny, 1e-8)
    ex = np.cross(ey, ez)
    ex /= max(float(np.linalg.norm(ex)), 1e-8)
    return np.vstack([ex, ey, ez])


class BiomechanicalTwin:
    """Couples Differential IK, MuJoCo inverse dynamics, and joint-load visualization."""

    def __init__(
        self,
        cfg: TwinConfig | None = None,
        anthro: Anthropometry | None = None,
    ) -> None:
        self.cfg = cfg or TwinConfig()
        self._align_rot = np.eye(3, dtype=np.float64)
        self._overload_ema: dict[str, float] = {r: 0.0 for r in LOAD_INDICATOR_GEOMS}
        self._init_components(anthro or Anthropometry(body_mass_kg=self.cfg.body_mass_kg))

    def _init_components(self, anthro: Anthropometry) -> None:
        self.anthro = anthro
        self.model, self.data = load_upper_body_model(anthro)
        self.ik_solver = DifferentialIKSolver(
            self.model,
            max_iters=self.cfg.ik_max_iters,
            damping=self.cfg.ik_damping,
            step_size=self.cfg.ik_step_size,
            posture_weight=self.cfg.ik_posture_weight,
            shoulder_rot_weight=self.cfg.ik_shoulder_rot_weight,
            temporal_weight=self.cfg.ik_temporal_weight,
            min_visibility=self.cfg.ik_min_visibility,
            full_visibility=self.cfg.ik_full_visibility,
            occluded_decay=self.cfg.ik_occluded_decay,
            wrist_occluded_decay=self.cfg.ik_wrist_occluded_decay,
            branch_escape_cooldown=self.cfg.ik_branch_escape_cooldown,
        )
        self.id_estimator = OnlineInverseDynamicsEstimator(
            self.model,
            qpos_min_cutoff=self.cfg.qpos_min_cutoff,
            qpos_beta=self.cfg.qpos_beta,
            qvel_min_cutoff=self.cfg.qvel_min_cutoff,
            qvel_beta=self.cfg.qvel_beta,
            max_qacc_rad_s2=self.cfg.max_qacc_rad_s2,
            torque_ref=self.cfg.torque_ref_nm,
        )
        self._load_geom_ids: dict[str, int] = {
            region: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            for region, gname in LOAD_INDICATOR_GEOMS.items()
        }

    def rebuild_for_baseline(self, baseline: CalibrationBaseline) -> None:
        """Update twin anthropometry in-place and set SO(3) resting alignment."""
        self.anthro = Anthropometry.from_calibration_baseline(
            baseline, body_mass_kg=self.cfg.body_mass_kg
        )
        apply_anthropometry_inplace(self.model, self.data, self.anthro)
        mujoco.mj_forward(self.model, self.ik_solver._data)
        mujoco.mj_forward(self.model, self.id_estimator._data)
        self._align_rot = compute_baseline_alignment_rotation(baseline)
        self.reset()

    def clear_alignment(self) -> None:
        """Reset baseline posture alignment rotation to identity."""
        self._align_rot = np.eye(3, dtype=np.float64)

    def align_world_xyz(self, world_xyz: np.ndarray) -> np.ndarray:
        """Rotate pelvis-centered canonical landmarks into the calibrated upright frame."""
        return np.asarray(world_xyz, dtype=np.float64) @ self._align_rot.T

    def reset(self) -> None:
        """Reset solver/filter state and return the twin to neutral pose."""
        self.ik_solver.reset()
        self.id_estimator.reset()
        self.data.qpos[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        neutral_rgba = overload_to_rgba(0.0)
        for region, gid in self._load_geom_ids.items():
            self._overload_ema[region] = 0.0
            if gid >= 0:
                self.model.geom_rgba[gid] = neutral_rgba

    def step(
        self,
        world_xyz: np.ndarray,
        timestamp_sec: float,
        visibility: np.ndarray | None = None,
        active_arm: str = "both",
    ) -> tuple[IKResult, InverseDynamicsResult]:
        """Retarget canonical 3D landmarks, estimate joint loads, and color indicator geoms."""
        aligned_xyz = self.align_world_xyz(world_xyz)
        masked_vis = apply_active_arm_mask(visibility, active_arm=active_arm)
        ik_res = self.ik_solver.solve(aligned_xyz, visibility=masked_vis)
        id_res = self.id_estimator.update(ik_res.qpos, timestamp_sec)

        self.data.qpos[:] = id_res.qpos
        mujoco.mj_forward(self.model, self.data)
        alpha = float(np.clip(self.cfg.overload_color_ema, 0.05, 1.0))
        for region, gid in self._load_geom_ids.items():
            if gid >= 0 and region in id_res.overload_by_region:
                raw_load = id_res.overload_by_region[region]
                ema_load = (1.0 - alpha) * self._overload_ema.get(region, 0.0) + alpha * raw_load
                self._overload_ema[region] = ema_load
                self.model.geom_rgba[gid] = overload_to_rgba(ema_load)

        return ik_res, id_res
