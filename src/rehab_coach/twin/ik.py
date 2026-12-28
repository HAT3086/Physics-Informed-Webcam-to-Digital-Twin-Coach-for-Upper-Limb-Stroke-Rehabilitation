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


def _clamp_angle_circular(angle: float, lo: float, hi: float) -> float:
    """Wrap angle to [-pi, pi] and clamp to [lo, hi] via shortest circular distance."""
    wrapped = float(((angle + np.pi) % (2.0 * np.pi)) - np.pi)
    if lo <= wrapped <= hi:
        return wrapped
    dist_lo = abs(float(((wrapped - lo + np.pi) % (2.0 * np.pi)) - np.pi))
    dist_hi = abs(float(((wrapped - hi + np.pi) % (2.0 * np.pi)) - np.pi))
    return float(lo if dist_lo <= dist_hi else hi)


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
        temporal_weight: float = 0.015,
        min_visibility: float = 0.45,
        full_visibility: float = 0.75,
        occluded_decay: float = 0.85,
        wrist_occluded_decay: float = 0.985,
        branch_escape_cooldown: int = 6,
    ) -> None:
        if not (0.0 <= min_visibility < full_visibility <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= min_visibility < full_visibility <= 1.0, "
                f"got min_visibility={min_visibility}, full_visibility={full_visibility}."
            )
        if not (0.0 <= occluded_decay < 1.0):
            raise ValueError(
                f"Expected 0.0 <= occluded_decay < 1.0, got occluded_decay={occluded_decay}."
            )
        if not (0.0 <= wrist_occluded_decay < 1.0):
            raise ValueError(
                f"Expected 0.0 <= wrist_occluded_decay < 1.0, "
                f"got wrist_occluded_decay={wrist_occluded_decay}."
            )
        if branch_escape_cooldown < 0:
            raise ValueError(
                f"Expected branch_escape_cooldown >= 0, got {branch_escape_cooldown}."
            )

        self.model = model
        self.max_iters = int(max_iters)
        self.damping = float(damping)
        self.step_size = float(step_size)
        self.min_visibility = float(min_visibility)
        self.full_visibility = float(full_visibility)
        self.occluded_decay = float(occluded_decay)
        self.wrist_occluded_decay = float(wrist_occluded_decay)
        self.branch_escape_cooldown = int(branch_escape_cooldown)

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
        self._temporal_w2 = float(temporal_weight) ** 2
        if self.occluded_decay > 0.0:
            self._occluded_temp_w2 = self._posture_w2 * (
                self.occluded_decay / (1.0 - self.occluded_decay)
            )
        else:
            self._occluded_temp_w2 = np.zeros_like(self._posture_w2)
        if self.wrist_occluded_decay > 0.0:
            self._wrist_occluded_temp_w2 = self._posture_w2 * (
                self.wrist_occluded_decay / (1.0 - self.wrist_occluded_decay)
            )
        else:
            self._wrist_occluded_temp_w2 = np.zeros_like(self._posture_w2)

        self._arm_specs: list[tuple[float, int, int, int, int, list[int]]] = []
        for side, sign_y, k_sh, k_el, k_wr in (
            ("left", 1.0, 0, 2, 4),
            ("right", -1.0, 1, 3, 5),
        ):
            clav_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_clavicle")
            dofs = [
                int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
                for jn in (
                    f"{side}_shoulder_flexion",
                    f"{side}_shoulder_abduction",
                    f"{side}_shoulder_rotation",
                    f"{side}_elbow_flexion",
                )
            ]
            self._arm_specs.append((sign_y, clav_bid, k_sh, k_el, k_wr, dofs))

        n_sites = len(self._site_ids)
        self._q_prev = np.zeros(self._nq, dtype=np.float64)
        self._has_prev = False
        self._escape_cooldown = [0, 0]
        self._jacp = np.zeros((3, self._nv), dtype=np.float64)
        self._jac_stack = np.zeros((3 * n_sites, self._nv), dtype=np.float64)
        self._err_stack = np.zeros(3 * n_sites, dtype=np.float64)
        self._raw_errs = np.zeros((n_sites, 3), dtype=np.float64)
        self._damping_diag = (self.damping ** 2) * np.eye(self._nv, dtype=np.float64)

    def reset(self) -> None:
        """Reset warm-start joint configuration to neutral zero."""
        self._q_prev.fill(0.0)
        self._has_prev = False
        self._escape_cooldown = [0, 0]

    def _analytic_arm_seed(
        self,
        q_base: np.ndarray,
        targets: np.ndarray,
        site_weights: np.ndarray,
        spec: tuple[float, int, int, int, int, list[int]],
    ) -> np.ndarray:
        """Compute an unconstrained Y-X-Z shoulder branch seed (|abd| <= 90 deg) for one arm."""
        sign_y, clav_bid, k_sh, k_el, k_wr, dofs = spec
        q_cand = q_base.copy()
        self._data.qpos[:] = q_base
        mujoco.mj_fwdPosition(self.model, self._data)
        rot_clav = self._data.xmat[clav_bid].reshape(3, 3)
        p_sh = self._data.site_xpos[self._site_ids[k_sh]]
        v_el = targets[k_el] - p_sh
        n_el = float(np.linalg.norm(v_el))
        if n_el < 1e-6:
            return q_cand

        u_el = v_el / n_el
        u_local = rot_clav.T @ u_el
        abd = float(np.arcsin(np.clip(sign_y * u_local[1], -1.0, 1.0)))
        flx = float(np.arctan2(u_local[0], -u_local[2]))
        q_cand[dofs[0]] = _clamp_angle_circular(flx, float(self._jnt_min[dofs[0]]), float(self._jnt_max[dofs[0]]))
        q_cand[dofs[1]] = float(np.clip(abd, self._jnt_min[dofs[1]], self._jnt_max[dofs[1]]))

        if site_weights[k_wr] > 0.0:
            v_wr = targets[k_wr] - targets[k_el]
            n_wr = float(np.linalg.norm(v_wr))
            if n_wr >= 1e-6:
                cos_elb = float(np.clip(np.dot(u_el, v_wr / n_wr), -1.0, 1.0))
                q_cand[dofs[3]] = float(
                    np.clip(np.arccos(cos_elb), self._jnt_min[dofs[3]], self._jnt_max[dofs[3]])
                )
                best_rot = float(q_cand[dofs[2]])
                best_werr = float("inf")
                wr_sid = self._site_ids[k_wr]
                for rdeg in (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0):
                    cand_rot = float(
                        np.clip(np.radians(rdeg), self._jnt_min[dofs[2]], self._jnt_max[dofs[2]])
                    )
                    q_cand[dofs[2]] = cand_rot
                    self._data.qpos[:] = q_cand
                    mujoco.mj_fwdPosition(self.model, self._data)
                    werr = float(np.linalg.norm(targets[k_wr] - self._data.site_xpos[wr_sid]))
                    if werr < best_werr:
                        best_werr = werr
                        best_rot = cand_rot
                q_cand[dofs[2]] = best_rot
        return q_cand

    def _run_gauss_newton(
        self,
        targets: np.ndarray,
        site_weights: np.ndarray,
        q_start: np.ndarray,
        use_temporal: bool,
        wrist_only_dofs: set[int],
        free_dofs: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Run damped least-squares Gauss-Newton iterations from ``q_start``."""
        q = q_start.copy()
        all_sites_active = bool(np.all(site_weights > 0.0))
        diag_idx = np.diag_indices(self._nv)

        iters_used = 0
        for it in range(self.max_iters):
            iters_used = it + 1
            self._data.qpos[:] = q
            mujoco.mj_fwdPosition(self.model, self._data)

            for k, sid in enumerate(self._site_ids):
                raw_err = targets[k] - self._data.site_xpos[sid]
                self._raw_errs[k] = raw_err
                w = site_weights[k]
                if w <= 0.0:
                    self._err_stack[3 * k : 3 * k + 3] = 0.0
                    self._jac_stack[3 * k : 3 * k + 3, :] = 0.0
                    continue
                self._err_stack[3 * k : 3 * k + 3] = w * raw_err
                mujoco.mj_jacSite(self.model, self._data, self._jacp, None, sid)
                self._jac_stack[3 * k : 3 * k + 3, :] = w * self._jacp

            if all_sites_active and float(np.max(np.abs(self._raw_errs))) < 1e-4:
                break

            lhs = self._jac_stack.T @ self._jac_stack + self._damping_diag
            if use_temporal:
                col_active = np.einsum("ij,ij->j", self._jac_stack, self._jac_stack) > 1e-12
                temp_w2_vec = np.where(col_active, self._temporal_w2, self._occluded_temp_w2)
                for dof in wrist_only_dofs:
                    if not col_active[dof]:
                        temp_w2_vec[dof] = self._wrist_occluded_temp_w2[dof]
                if free_dofs:
                    for dof in free_dofs:
                        temp_w2_vec[dof] = 0.0
                lhs[diag_idx] += self._posture_w2 + temp_w2_vec
                rhs = (
                    self._jac_stack.T @ self._err_stack
                    - self._posture_w2 * q
                    - temp_w2_vec * (q - self._q_prev)
                )
            else:
                lhs[diag_idx] += self._posture_w2
                rhs = self._jac_stack.T @ self._err_stack - self._posture_w2 * q
            dq = np.linalg.solve(lhs, rhs)

            q = np.clip(q + self.step_size * dq, self._jnt_min, self._jnt_max)
            if float(np.linalg.norm(dq)) < 1e-4:
                break

        self._data.qpos[:] = q
        mujoco.mj_fwdPosition(self.model, self._data)
        site_errors = np.array(
            [
                float(np.linalg.norm(targets[k] - self._data.site_xpos[sid]))
                for k, sid in enumerate(self._site_ids)
            ],
            dtype=np.float64,
        )
        return q, site_errors, iters_used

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

        targets = pts[list(TRACKED_LANDMARK_INDICES)].copy()
        site_weights = _BASE_SITE_WEIGHTS.copy()
        finite_mask = np.all(np.isfinite(targets), axis=1)
        if not np.all(finite_mask):
            targets[~finite_mask] = 0.0
            site_weights[~finite_mask] = 0.0
        if visibility is not None:
            vis_arr = np.asarray(visibility, dtype=np.float64)
            vis_tracked = np.where(
                np.isfinite(vis_arr[list(TRACKED_LANDMARK_INDICES)]),
                vis_arr[list(TRACKED_LANDMARK_INDICES)],
                0.0,
            )
            span = max(self.full_visibility - self.min_visibility, 1e-6)
            vis_scale = np.clip((vis_tracked - self.min_visibility) / span, 0.0, 1.0)
            site_weights *= vis_scale

        q0 = (
            np.clip(np.asarray(q_init, dtype=np.float64), self._jnt_min, self._jnt_max)
            if q_init is not None
            else self._q_prev.copy()
        )
        use_temporal = self._has_prev and q_init is None and self._temporal_w2 > 0.0

        wrist_only_dofs: set[int] = set()
        for _, _, _, k_el, k_wr, dofs in self._arm_specs:
            if site_weights[k_el] > 0.0 and site_weights[k_wr] <= 0.0:
                wrist_only_dofs.add(dofs[2])
                wrist_only_dofs.add(dofs[3])

        q, site_errors, iters_used = self._run_gauss_newton(
            targets, site_weights, q0, use_temporal, wrist_only_dofs
        )

        # Escape Euler branch traps (e.g., abd > 90 deg) when an active arm stalls
        for arm_idx in range(len(self._escape_cooldown)):
            if self._escape_cooldown[arm_idx] > 0:
                self._escape_cooldown[arm_idx] -= 1

        for arm_idx, spec in enumerate(self._arm_specs):
            if self._escape_cooldown[arm_idx] > 0:
                continue
            _, _, _, k_el, k_wr, dofs = spec
            el_bad = site_weights[k_el] > 0.0 and site_errors[k_el] > 0.055
            wr_bad = site_weights[k_wr] > 0.0 and site_errors[k_wr] > 0.12
            if el_bad or wr_bad:
                cur_cost = (site_weights[k_el] * site_errors[k_el]) ** 2 + (
                    site_weights[k_wr] * site_errors[k_wr]
                ) ** 2
                q_seed = self._analytic_arm_seed(q, targets, site_weights, spec)
                free_dofs = dofs if site_weights[k_wr] > 0.0 else dofs[:2]
                q_alt, errs_alt, iters_alt = self._run_gauss_newton(
                    targets,
                    site_weights,
                    q_seed,
                    use_temporal,
                    wrist_only_dofs,
                    free_dofs=free_dofs,
                )
                alt_cost = (site_weights[k_el] * errs_alt[k_el]) ** 2 + (
                    site_weights[k_wr] * errs_alt[k_wr]
                ) ** 2
                if alt_cost < 0.55 * cur_cost:
                    q = q_alt
                    site_errors = errs_alt
                    iters_used += iters_alt
                    self._escape_cooldown[arm_idx] = self.branch_escape_cooldown

        if not np.all(finite_mask):
            site_errors[~finite_mask] = 0.0
        active = site_weights > 0.0
        mean_error_m = float(np.mean(site_errors[active])) if np.any(active) else 0.0

        self._q_prev = q.copy()
        self._has_prev = True
        return IKResult(
            qpos=q,
            site_errors_m=site_errors,
            mean_error_m=mean_error_m,
            iterations=iters_used,
        )
