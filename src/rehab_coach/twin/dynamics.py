"""Inverse dynamics joint torque and regional overload estimation via MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.signal import savgol_filter

from rehab_coach.config import TorqueRefConfig
from rehab_coach.twin.model import JOINT_NAMES
from rehab_coach.vision.filtering import OneEuroFilter

_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}
_REGION_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "lumbar": ("lumbar", ("lumbar_flexion", "lumbar_lateral_bend", "lumbar_rotation")),
    "left_shoulder": (
        "shoulder",
        (
            "left_clavicle_elevation",
            "left_shoulder_flexion",
            "left_shoulder_abduction",
            "left_shoulder_rotation",
        ),
    ),
    "right_shoulder": (
        "shoulder",
        (
            "right_clavicle_elevation",
            "right_shoulder_flexion",
            "right_shoulder_abduction",
            "right_shoulder_rotation",
        ),
    ),
    "left_elbow": ("elbow", ("left_elbow_flexion",)),
    "right_elbow": ("elbow", ("right_elbow_flexion",)),
}


@dataclass(slots=True)
class InverseDynamicsResult:
    """Instantaneous kinematic state, joint torques (N*m), and normalized overload."""

    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    qfrc_inverse: np.ndarray
    torque_by_joint: dict[str, float]
    overload_by_region: dict[str, float]
    max_overload: float


def compute_region_overloads(
    qfrc_inverse: np.ndarray,
    torque_ref: TorqueRefConfig | None = None,
) -> dict[str, float]:
    """Normalize generalized joint torques by anatomical reference capacities."""
    ref = torque_ref or TorqueRefConfig()
    ref_map = {
        "lumbar": max(ref.lumbar, 1e-6),
        "shoulder": max(ref.shoulder, 1e-6),
        "elbow": max(ref.elbow, 1e-6),
    }

    overloads: dict[str, float] = {}
    for region, (ref_key, joint_names) in _REGION_GROUPS.items():
        idxs = [_JOINT_INDEX[j] for j in joint_names]
        mag = float(np.linalg.norm(qfrc_inverse[idxs]))
        overloads[region] = mag / ref_map[ref_key]
    return overloads


def _build_result(
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
    qfrc_inverse: np.ndarray,
    torque_ref: TorqueRefConfig,
) -> InverseDynamicsResult:
    torque_by_joint = {
        name: float(qfrc_inverse[i]) for i, name in enumerate(JOINT_NAMES)
    }
    overloads = compute_region_overloads(qfrc_inverse, torque_ref)
    return InverseDynamicsResult(
        qpos=qpos.copy(),
        qvel=qvel.copy(),
        qacc=qacc.copy(),
        qfrc_inverse=qfrc_inverse.copy(),
        torque_by_joint=torque_by_joint,
        overload_by_region=overloads,
        max_overload=max(overloads.values()),
    )


class OnlineInverseDynamicsEstimator:
    """Causal real-time estimator for smoothed qvel, qacc, and ``mj_inverse`` torques."""

    def __init__(
        self,
        model: mujoco.MjModel,
        qpos_min_cutoff: float = 3.5,
        qpos_beta: float = 0.8,
        qvel_min_cutoff: float = 3.0,
        qvel_beta: float = 0.2,
        max_qacc_rad_s2: float = 25.0,
        max_dt_sec: float = 0.5,
        torque_ref: TorqueRefConfig | None = None,
    ) -> None:
        self.model = model
        self._data = mujoco.MjData(model)
        self.max_qacc_rad_s2 = float(max_qacc_rad_s2)
        self.max_dt_sec = float(max_dt_sec)
        self.torque_ref = torque_ref or TorqueRefConfig()

        self._qpos_filter = OneEuroFilter(min_cutoff=qpos_min_cutoff, beta=qpos_beta, d_cutoff=1.0)
        self._qvel_filter = OneEuroFilter(min_cutoff=qvel_min_cutoff, beta=qvel_beta, d_cutoff=1.0)
        self._prev_qpos: np.ndarray | None = None
        self._prev_qvel: np.ndarray | None = None
        self._prev_t: float | None = None

    def reset(self) -> None:
        """Reset online differentiation and smoothing filters."""
        self._qpos_filter.reset()
        self._qvel_filter.reset()
        self._prev_qpos = None
        self._prev_qvel = None
        self._prev_t = None

    def compute_static(self, qpos: np.ndarray) -> InverseDynamicsResult:
        """Evaluate quasi-static inverse dynamics (``qvel=0, qacc=0``)."""
        q = np.asarray(qpos, dtype=np.float64)
        zeros = np.zeros(self.model.nv, dtype=np.float64)
        self._data.qpos[:] = q
        self._data.qvel[:] = zeros
        self._data.qacc[:] = zeros
        mujoco.mj_inverse(self.model, self._data)
        return _build_result(q, zeros, zeros, self._data.qfrc_inverse, self.torque_ref)

    def update(self, qpos: np.ndarray, timestamp_sec: float) -> InverseDynamicsResult:
        """Smooth joint trajectory causally and evaluate ``mujoco.mj_inverse``."""
        t = float(timestamp_sec)
        q_arr = np.asarray(qpos, dtype=np.float64)

        if (
            self._prev_t is None
            or self._prev_qpos is None
            or self._prev_qvel is None
            or (t - self._prev_t) > self.max_dt_sec
        ):
            self.reset()
            q_smooth = self._qpos_filter.filter(q_arr, t)
            qvel_smooth = np.zeros(self.model.nv, dtype=np.float64)
            qacc = np.zeros(self.model.nv, dtype=np.float64)
            self._qvel_filter.filter(qvel_smooth, t)
        else:
            q_smooth = self._qpos_filter.filter(q_arr, t)
            dt = t - self._prev_t
            if dt <= 1e-6:
                qvel_smooth = self._prev_qvel.copy()
                qacc = np.zeros(self.model.nv, dtype=np.float64)
            else:
                qvel_raw = (q_smooth - self._prev_qpos) / dt
                qvel_smooth = self._qvel_filter.filter(qvel_raw, t)
                qacc_raw = (qvel_smooth - self._prev_qvel) / dt
                qacc = np.clip(qacc_raw, -self.max_qacc_rad_s2, self.max_qacc_rad_s2)

        self._prev_qpos = q_smooth.copy()
        self._prev_qvel = qvel_smooth.copy()
        self._prev_t = t

        self._data.qpos[:] = q_smooth
        self._data.qvel[:] = qvel_smooth
        self._data.qacc[:] = qacc
        mujoco.mj_inverse(self.model, self._data)
        return _build_result(q_smooth, qvel_smooth, qacc, self._data.qfrc_inverse, self.torque_ref)


def compute_batch_inverse_dynamics(
    model: mujoco.MjModel,
    qpos_seq: np.ndarray,
    timestamps: np.ndarray,
    torque_ref: TorqueRefConfig | None = None,
    savgol_window: int = 11,
    savgol_polyorder: int = 3,
    max_qacc_rad_s2: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed ``(qvel, qacc, qfrc_inverse)`` over an offline trajectory."""
    del torque_ref  # kept in signature for API symmetry
    qpos_arr = np.asarray(qpos_seq, dtype=np.float64)
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    if qpos_arr.ndim != 2 or qpos_arr.shape[1] != model.nq:
        raise ValueError(f"Expected qpos_seq shape (T, {model.nq}), got {qpos_arr.shape}.")
    if ts_arr.shape != (qpos_arr.shape[0],):
        raise ValueError(f"Expected timestamps shape ({qpos_arr.shape[0]},), got {ts_arr.shape}.")

    n_frames = qpos_arr.shape[0]
    if n_frames <= 1:
        zeros = np.zeros_like(qpos_arr)
        qfrc = np.zeros_like(qpos_arr)
        if n_frames == 1:
            data = mujoco.MjData(model)
            data.qpos[:] = qpos_arr[0]
            data.qvel[:] = 0.0
            data.qacc[:] = 0.0
            mujoco.mj_inverse(model, data)
            qfrc[0] = data.qfrc_inverse
        return zeros, zeros, qfrc

    dts = np.diff(ts_arr)
    dt_med = float(np.median(dts))
    if dt_med <= 1e-6:
        raise ValueError("Timestamps must be strictly increasing.")

    win = int(savgol_window)
    if win % 2 == 0:
        win += 1

    if n_frames >= win and win > savgol_polyorder:
        qvel_seq = savgol_filter(
            qpos_arr, window_length=win, polyorder=savgol_polyorder, deriv=1, delta=dt_med, axis=0
        )
        qacc_seq = savgol_filter(
            qpos_arr, window_length=win, polyorder=savgol_polyorder, deriv=2, delta=dt_med, axis=0
        )
    else:
        qvel_seq = np.gradient(qpos_arr, ts_arr, axis=0)
        qacc_seq = np.gradient(qvel_seq, ts_arr, axis=0)

    qacc_seq = np.clip(qacc_seq, -max_qacc_rad_s2, max_qacc_rad_s2)

    data = mujoco.MjData(model)
    qfrc_seq = np.zeros_like(qpos_arr)
    for idx in range(n_frames):
        data.qpos[:] = qpos_arr[idx]
        data.qvel[:] = qvel_seq[idx]
        data.qacc[:] = qacc_seq[idx]
        mujoco.mj_inverse(model, data)
        qfrc_seq[idx] = data.qfrc_inverse

    return qvel_seq, qacc_seq, qfrc_seq
