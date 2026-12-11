"""Damped Least-Squares Jacobian Differential IK solver for upper-body retargeting."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from rehab_coach.twin.model import (
    JOINT_NAMES,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
)

_BASE_SITE_WEIGHTS = np.array([1.5, 1.5, 1.0, 1.0, 1.2, 1.2], dtype=np.float64)


@dataclass(slots=True)
class IKResult:
    """Result of one differential IK solve."""

    qpos: np.ndarray
    site_errors_m: np.ndarray
    mean_error_m: float
    iterations: int


class DifferentialIKSolver:
    """Tracks 3D upper-body landmarks using damped least-squares Jacobian IK."""

    def __init__(
        self,
        model: mujoco.MjModel,
        max_iters: int = 15,
        damping: float = 0.03,
        step_size: float = 0.7,
        posture_weight: float = 0.02,
        shoulder_rot_weight: float = 0.08,
    ) -> None:
        self.model = model
        self.max_iters = int(max_iters)
        self.damping = float(damping)
        self.step_size = float(step_size)

        self._data = mujoco.MjData(model)
        self._nq = model.nq
        self._nv = model.nv
        if self._nq != len(JOINT_NAMES) or self._nv != len(JOINT_NAMES):
            raise ValueError(
                f"Expected {len(JOINT_NAMES)} DOFs, got nq={self._nq}, nv={self._nv}."
            )

        self._site_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            for name in TRACKED_SITE_NAMES
        ]
        if any(sid < 0 for sid in self._site_ids):
            raise ValueError("Missing one or more tracked sites in MuJoCo model.")

        self._jnt_min = model.jnt_range[:, 0].copy()
        self._jnt_max = model.jnt_range[:, 1].copy()

        # Regularize toward neutral pose, with extra damping on humeral axial twist
        # to avoid drift when the elbow is straight.
        posture_weights = np.full(self._nv, float(posture_weight), dtype=np.float64)
        for jname in ("left_shoulder_rotation", "right_shoulder_rotation"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                posture_weights[model.jnt_dofadr[jid]] = float(shoulder_rot_weight)
        self._posture_w2 = posture_weights ** 2

        self._q_prev = np.zeros(self._nq, dtype=np.float64)
        self._jacp = np.zeros((3, self._nv), dtype=np.float64)

    def reset(self) -> None:
        """Reset warm-start joint configuration to neutral zero."""
        self._q_prev.fill(0.0)

    def solve(
        self,
        target_world_xyz: np.ndarray,
        visibility: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        """Solve for joint angles matching canonical ``(9, 3)`` upper-body landmarks."""
        pts = np.asarray(target_world_xyz, dtype=np.float64)
        if pts.shape != (9, 3):
            raise ValueError(f"Expected target_world_xyz shape (9, 3), got {pts.shape}.")

        targets = pts[list(TRACKED_LANDMARK_INDICES)]
        site_weights = _BASE_SITE_WEIGHTS.copy()
        if visibility is not None:
            vis_arr = np.asarray(visibility, dtype=np.float64)
            vis_tracked = vis_arr[list(TRACKED_LANDMARK_INDICES)]
            vis_scale = np.where(vis_tracked < 0.3, 0.1, np.clip(vis_tracked, 0.1, 1.0))
            site_weights *= vis_scale

        q = (
            np.clip(np.asarray(q_init, dtype=np.float64), self._jnt_min, self._jnt_max)
            if q_init is not None
            else self._q_prev.copy()
        )

        n_sites = len(self._site_ids)
        jac_stack = np.zeros((3 * n_sites, self._nv), dtype=np.float64)
        err_stack = np.zeros(3 * n_sites, dtype=np.float64)
        raw_errs = np.zeros((n_sites, 3), dtype=np.float64)
        damping_diag = (self.damping ** 2) * np.eye(self._nv, dtype=np.float64)

        iters_used = 0
        for it in range(self.max_iters):
            iters_used = it + 1
            self._data.qpos[:] = q
            mujoco.mj_fwdPosition(self.model, self._data)

            for k, sid in enumerate(self._site_ids):
                raw_err = targets[k] - self._data.site_xpos[sid]
                raw_errs[k] = raw_err
                w = site_weights[k]
                err_stack[3 * k : 3 * k + 3] = w * raw_err
                mujoco.mj_jacSite(self.model, self._data, self._jacp, None, sid)
                jac_stack[3 * k : 3 * k + 3, :] = w * self._jacp

            if float(np.max(np.abs(raw_errs))) < 1e-4:
                break

            lhs = jac_stack.T @ jac_stack + damping_diag
            lhs[np.diag_indices(self._nv)] += self._posture_w2
            rhs = jac_stack.T @ err_stack - self._posture_w2 * q
            dq = np.linalg.solve(lhs, rhs)

            q = np.clip(q + self.step_size * dq, self._jnt_min, self._jnt_max)
            if float(np.linalg.norm(dq)) < 1e-4:
                break

        # Recompute final exact site errors after final step
        self._data.qpos[:] = q
        mujoco.mj_fwdPosition(self.model, self._data)
        site_errors = np.array(
            [
                float(np.linalg.norm(targets[k] - self._data.site_xpos[sid]))
                for k, sid in enumerate(self._site_ids)
            ],
            dtype=np.float64,
        )

        self._q_prev = q.copy()
        return IKResult(
            qpos=q,
            site_errors_m=site_errors,
            mean_error_m=float(np.mean(site_errors)),
            iterations=iters_used,
        )
