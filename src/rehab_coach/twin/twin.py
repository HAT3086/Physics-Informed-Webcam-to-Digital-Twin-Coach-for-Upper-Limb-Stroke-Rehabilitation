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
    load_upper_body_model,
)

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


class BiomechanicalTwin:
    """Couples Differential IK, MuJoCo inverse dynamics, and joint-load visualization."""

    def __init__(
        self,
        cfg: TwinConfig | None = None,
        anthro: Anthropometry | None = None,
    ) -> None:
        self.cfg = cfg or TwinConfig()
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
        """Recompile the MuJoCo twin using calibrated user segment lengths."""
        anthro = Anthropometry.from_calibration_baseline(
            baseline, body_mass_kg=self.cfg.body_mass_kg
        )
        self._init_components(anthro)

    def reset(self) -> None:
        """Reset solver/filter state and return the twin to neutral pose."""
        self.ik_solver.reset()
        self.id_estimator.reset()
        self.data.qpos[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        neutral_rgba = overload_to_rgba(0.0)
        for gid in self._load_geom_ids.values():
            if gid >= 0:
                self.model.geom_rgba[gid] = neutral_rgba

    def step(
        self,
        world_xyz: np.ndarray,
        timestamp_sec: float,
        visibility: np.ndarray | None = None,
    ) -> tuple[IKResult, InverseDynamicsResult]:
        """Retarget canonical 3D landmarks, estimate joint loads, and color indicator geoms."""
        ik_res = self.ik_solver.solve(world_xyz, visibility=visibility)
        id_res = self.id_estimator.update(ik_res.qpos, timestamp_sec)

        self.data.qpos[:] = id_res.qpos
        mujoco.mj_forward(self.model, self.data)
        for region, gid in self._load_geom_ids.items():
            if gid >= 0 and region in id_res.overload_by_region:
                self.model.geom_rgba[gid] = overload_to_rgba(id_res.overload_by_region[region])

        return ik_res, id_res
