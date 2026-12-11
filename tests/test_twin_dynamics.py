"""Unit tests for MuJoCo inverse dynamics joint torques and overload heatmaps."""

from __future__ import annotations

import mujoco
import numpy as np

from rehab_coach.config import ThresholdConfig
from rehab_coach.twin.dynamics import (
    OnlineInverseDynamicsEstimator,
    compute_batch_inverse_dynamics,
)
from rehab_coach.twin.model import (
    JOINT_NAMES,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
    load_upper_body_model,
)
from rehab_coach.twin.twin import BiomechanicalTwin, overload_to_rgba
from rehab_coach.vision.landmarks import (
    IDX_LEFT_HIP,
    IDX_NOSE,
    IDX_RIGHT_HIP,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
)
from rehab_coach.vision.visualizer import draw_pose_hud

_JNT = {name: i for i, name in enumerate(JOINT_NAMES)}


def _fk_to_landmarks(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> np.ndarray:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    pts[IDX_NOSE] = [0.05, 0.0, 0.70]
    for k, sname in enumerate(TRACKED_SITE_NAMES):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        pts[TRACKED_LANDMARK_INDICES[k]] = data.site_xpos[sid]
    return pts


def test_neutral_pose_near_zero_lumbar_torques() -> None:
    model, _ = load_upper_body_model()
    est = OnlineInverseDynamicsEstimator(model)
    res = est.compute_static(np.zeros(model.nq, dtype=np.float64))

    assert abs(res.torque_by_joint["lumbar_flexion"]) < 1e-3
    assert abs(res.torque_by_joint["lumbar_lateral_bend"]) < 1e-3
    assert abs(res.torque_by_joint["lumbar_rotation"]) < 1e-3


def test_forward_lean_increases_lumbar_flexion_torque() -> None:
    model, _ = load_upper_body_model()
    est = OnlineInverseDynamicsEstimator(model)

    torques = []
    for deg in (0.0, 15.0, 30.0):
        q = np.zeros(model.nq, dtype=np.float64)
        q[_JNT["lumbar_flexion"]] = np.radians(deg)
        res = est.compute_static(q)
        torques.append(abs(res.torque_by_joint["lumbar_flexion"]))

    assert torques[0] < torques[1] < torques[2]
    assert torques[2] > 10.0


def test_lateral_lean_and_axial_rotation_increase_lumbar_torques() -> None:
    model, _ = load_upper_body_model()
    est = OnlineInverseDynamicsEstimator(model)

    lat_torques = []
    for deg in (0.0, 10.0, 25.0):
        q = np.zeros(model.nq, dtype=np.float64)
        q[_JNT["lumbar_lateral_bend"]] = np.radians(deg)
        lat_torques.append(abs(est.compute_static(q).torque_by_joint["lumbar_lateral_bend"]))
    assert lat_torques[0] < lat_torques[1] < lat_torques[2]

    rot_torques = []
    for deg in (0.0, 10.0, 25.0):
        q = np.zeros(model.nq, dtype=np.float64)
        q[_JNT["lumbar_rotation"]] = np.radians(deg)
        rot_torques.append(abs(est.compute_static(q).torque_by_joint["lumbar_rotation"]))
    assert rot_torques[0] < rot_torques[1] < rot_torques[2]


def test_shoulder_hike_and_abduction_increase_shoulder_torques() -> None:
    model, _ = load_upper_body_model()
    est = OnlineInverseDynamicsEstimator(model)

    clav_torques = []
    for deg in (0.0, 10.0, 20.0):
        q = np.zeros(model.nq, dtype=np.float64)
        q[_JNT["right_clavicle_elevation"]] = np.radians(deg)
        clav_torques.append(abs(est.compute_static(q).torque_by_joint["right_clavicle_elevation"]))
    assert clav_torques[0] < clav_torques[1] < clav_torques[2]

    q_rest = np.zeros(model.nq, dtype=np.float64)
    q_abd = np.zeros(model.nq, dtype=np.float64)
    q_abd[_JNT["right_shoulder_abduction"]] = np.radians(90.0)
    t_rest = abs(est.compute_static(q_rest).torque_by_joint["right_shoulder_abduction"])
    t_abd = abs(est.compute_static(q_abd).torque_by_joint["right_shoulder_abduction"])
    assert t_abd > t_rest + 5.0


def test_online_batch_and_twin_step_outputs() -> None:
    model, data = load_upper_body_model()
    n_frames = 45
    timestamps = np.arange(n_frames, dtype=np.float64) / 30.0
    qpos_seq = np.zeros((n_frames, model.nq), dtype=np.float64)
    qpos_seq[:, _JNT["lumbar_flexion"]] = np.radians(22.0) * np.sin(np.pi * timestamps / timestamps[-1])

    qvel, qacc, qfrc = compute_batch_inverse_dynamics(model, qpos_seq, timestamps)
    assert qvel.shape == qpos_seq.shape
    assert qacc.shape == qpos_seq.shape
    assert qfrc.shape == qpos_seq.shape
    assert np.all(np.isfinite(qfrc))
    assert np.max(np.abs(qfrc[:, _JNT["lumbar_flexion"]])) > 10.0

    # End-to-end BiomechanicalTwin step
    twin = BiomechanicalTwin()
    for i in range(n_frames):
        pts = _fk_to_landmarks(model, data, qpos_seq[i])
        ik_res, id_res = twin.step(pts, float(timestamps[i]))
        assert np.all(np.isfinite(id_res.qfrc_inverse))
        assert ik_res.mean_error_m < 0.01

    # Color ramp checks: low=green dominant, high=red dominant
    c_low = overload_to_rgba(0.0)
    c_mid = overload_to_rgba(0.65)
    c_high = overload_to_rgba(1.2)
    assert c_low[1] > c_low[0]
    assert c_mid[0] > 0.8 and c_mid[1] > 0.5
    assert c_high[0] > c_high[1]


def test_dropout_gap_resets_velocity_without_spike() -> None:
    model, _ = load_upper_body_model()
    est = OnlineInverseDynamicsEstimator(model, max_dt_sec=0.5)

    q0 = np.zeros(model.nq, dtype=np.float64)
    q1 = np.zeros(model.nq, dtype=np.float64)
    q1[_JNT["right_shoulder_abduction"]] = np.radians(50.0)

    est.update(q0, 0.0)
    est.update(q0, 0.033)
    # Tracking gap > max_dt_sec (1.2s) with sudden pose jump -> zero velocity/acc spike
    res_reenter = est.update(q1, 1.25)
    assert np.allclose(res_reenter.qvel, 0.0, atol=1e-12)
    assert np.allclose(res_reenter.qacc, 0.0, atol=1e-12)


def test_draw_pose_hud_mirror_and_twin_overloads() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pose_frame = UpperBodyPoseFrame(
        timestamp_sec=0.5,
        world_xyz=np.zeros((9, 3), dtype=np.float64),
        image_xy=np.full((9, 2), 0.5, dtype=np.float64),
        visibility=np.ones(9, dtype=np.float64),
        is_reliable=True,
    )
    metrics = BiomechanicalMetrics(
        trunk_forward_lean_deg=5.0,
        trunk_lateral_lean_deg=-2.0,
        trunk_rotation_deg=3.0,
        left_shoulder_elevation_cm=0.5,
        right_shoulder_elevation_cm=1.2,
        left_elbow_flexion_deg=20.0,
        right_elbow_flexion_deg=35.0,
        left_shoulder_elevation_angle_deg=15.0,
        right_shoulder_elevation_angle_deg=45.0,
    )
    out = draw_pose_hud(
        frame_bgr=frame,
        pose_frame=pose_frame,
        metrics=metrics,
        thresholds=ThresholdConfig(),
        fps=30.0,
        latency_ms=15.0,
        calibration_progress=1.0,
        is_calibrated=True,
        mirror=True,
        twin_overloads={"lumbar": 0.4, "left_shoulder": 0.2, "right_shoulder": 0.7},
        show_record_hint=False,
    )
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
