"""Unit tests for the MuJoCo upper-body MJCF model and Differential IK solver."""

from __future__ import annotations

import mujoco
import numpy as np

from rehab_coach.twin.ik import DifferentialIKSolver
from rehab_coach.twin.model import (
    JOINT_NAMES,
    LOAD_INDICATOR_GEOMS,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
    Anthropometry,
    load_upper_body_model,
)
from rehab_coach.twin.twin import (
    BiomechanicalTwin,
    compute_baseline_alignment_rotation,
)
from rehab_coach.vision.calibration import CalibrationBaseline, NeutralCalibrator
from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_HIP,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_NOSE,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HIP,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    UpperBodyPoseFrame,
)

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


def test_model_metadata_and_sites_match() -> None:
    model, _ = load_upper_body_model()
    assert model.nq == len(JOINT_NAMES) == 13
    assert model.nv == len(JOINT_NAMES) == 13

    for idx, name in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert jid == idx

    for sname in TRACKED_SITE_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname) >= 0

    for gname in LOAD_INDICATOR_GEOMS.values():
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname) >= 0


def test_fk_ik_roundtrip_multi_joint() -> None:
    model, data = load_upper_body_model()
    q_gt = np.zeros(model.nq, dtype=np.float64)
    q_gt[_JNT["lumbar_flexion"]] = np.radians(20.0)
    q_gt[_JNT["right_clavicle_elevation"]] = np.radians(15.0)
    q_gt[_JNT["right_shoulder_abduction"]] = np.radians(70.0)
    q_gt[_JNT["right_elbow_flexion"]] = np.radians(45.0)

    targets = _fk_to_landmarks(model, data, q_gt)
    solver = DifferentialIKSolver(model, max_iters=40, damping=0.02, step_size=0.8)
    res = solver.solve(targets)

    assert res.mean_error_m < 0.005
    assert np.max(res.site_errors_m) < 0.01
    assert np.isclose(res.qpos[_JNT["lumbar_flexion"]], q_gt[_JNT["lumbar_flexion"]], atol=0.06)
    assert np.isclose(
        res.qpos[_JNT["right_shoulder_abduction"]], q_gt[_JNT["right_shoulder_abduction"]], atol=0.08
    )
    assert np.isclose(res.qpos[_JNT["right_elbow_flexion"]], q_gt[_JNT["right_elbow_flexion"]], atol=0.08)


def test_visibility_gating_downweights_corrupted_wrist() -> None:
    model, data = load_upper_body_model()
    q_gt = np.zeros(model.nq, dtype=np.float64)
    q_gt[_JNT["right_shoulder_abduction"]] = np.radians(45.0)
    q_gt[_JNT["right_elbow_flexion"]] = np.radians(40.0)

    targets = _fk_to_landmarks(model, data, q_gt)
    corrupted = targets.copy()
    corrupted[IDX_RIGHT_WRIST] += np.array([0.45, -0.40, 0.35])

    vis_full = np.ones(9, dtype=np.float64)
    vis_low = np.ones(9, dtype=np.float64)
    vis_low[IDX_RIGHT_WRIST] = 0.05

    solver_unmasked = DifferentialIKSolver(model, max_iters=30)
    res_unmasked = solver_unmasked.solve(corrupted, visibility=vis_full)

    solver_masked = DifferentialIKSolver(model, max_iters=30)
    res_masked = solver_masked.solve(corrupted, visibility=vis_low)

    # Low visibility on corrupted wrist prevents dragging torso/shoulders as far off-pose
    torso_err_unmasked = abs(res_unmasked.qpos[_JNT["lumbar_flexion"]]) + abs(
        res_unmasked.qpos[_JNT["lumbar_lateral_bend"]]
    )
    torso_err_masked = abs(res_masked.qpos[_JNT["lumbar_flexion"]]) + abs(
        res_masked.qpos[_JNT["lumbar_lateral_bend"]]
    )
    assert torso_err_masked < torso_err_unmasked


def test_anthropometry_from_calibration_baseline() -> None:
    baseline = CalibrationBaseline(
        neutral_trunk_forward_deg=0.0,
        neutral_trunk_lateral_deg=0.0,
        neutral_shoulder_yaw_deg=0.0,
        neutral_left_shoulder_proj_m=0.52,
        neutral_right_shoulder_proj_m=0.52,
        torso_length_m=0.54,
        left_upper_arm_m=0.32,
        right_upper_arm_m=0.31,
        left_forearm_m=0.26,
        right_forearm_m=0.25,
        shoulder_width_m=0.42,
    )
    anthro = Anthropometry.from_calibration_baseline(baseline, body_mass_kg=70.0)
    model, _ = load_upper_body_model(anthro)
    assert model.nq == len(JOINT_NAMES)

    # Extreme noisy baseline values are safely clamped and still compile
    noisy_baseline = CalibrationBaseline(
        neutral_trunk_forward_deg=0.0,
        neutral_trunk_lateral_deg=0.0,
        neutral_shoulder_yaw_deg=0.0,
        neutral_left_shoulder_proj_m=0.1,
        neutral_right_shoulder_proj_m=0.1,
        torso_length_m=0.02,
        left_upper_arm_m=2.0,
        right_upper_arm_m=-0.5,
        left_forearm_m=0.01,
        right_forearm_m=3.0,
        shoulder_width_m=0.01,
    )
    clamped = Anthropometry.from_calibration_baseline(noisy_baseline)
    assert 0.35 <= clamped.torso_length_m <= 0.70
    assert 0.18 <= clamped.right_upper_arm_m <= 0.45
    model2, _ = load_upper_body_model(clamped)
    assert model2.nq == len(JOINT_NAMES)


def test_inplace_rebuild_preserves_model_identity_and_matches_fresh_compile() -> None:
    twin = BiomechanicalTwin()
    old_model = twin.model
    old_data = twin.data

    baseline = CalibrationBaseline(
        neutral_trunk_forward_deg=0.0,
        neutral_trunk_lateral_deg=0.0,
        neutral_shoulder_yaw_deg=0.0,
        neutral_left_shoulder_proj_m=0.56,
        neutral_right_shoulder_proj_m=0.56,
        torso_length_m=0.56,
        left_upper_arm_m=0.33,
        right_upper_arm_m=0.33,
        left_forearm_m=0.27,
        right_forearm_m=0.27,
        shoulder_width_m=0.42,
    )
    twin.rebuild_for_baseline(baseline)
    assert twin.model is old_model
    assert twin.data is old_data

    fresh_model, fresh_data = load_upper_body_model(
        Anthropometry.from_calibration_baseline(baseline, body_mass_kg=twin.cfg.body_mass_kg)
    )
    q_test = np.linspace(-0.15, 0.30, twin.model.nq)
    twin.data.qpos[:] = q_test
    fresh_data.qpos[:] = q_test
    mujoco.mj_inverse(twin.model, twin.data)
    mujoco.mj_inverse(fresh_model, fresh_data)

    assert np.allclose(twin.data.site_xpos, fresh_data.site_xpos, atol=1e-12)
    assert np.allclose(twin.data.qfrc_inverse, fresh_data.qfrc_inverse, atol=1e-12)


def test_baseline_alignment_removes_camera_tilt_and_yaw() -> None:
    model, data = load_upper_body_model()
    q_tilted = np.zeros(model.nq, dtype=np.float64)
    q_tilted[_JNT["lumbar_flexion"]] = np.radians(15.0)
    q_tilted[_JNT["lumbar_rotation"]] = np.radians(20.0)
    tilted_pts = _fk_to_landmarks(model, data, q_tilted)

    cal = NeutralCalibrator(duration_sec=0.3, min_frames=4)
    for i in range(6):
        cal.update(
            UpperBodyPoseFrame(
                timestamp_sec=i * 0.1,
                world_xyz=tilted_pts.copy(),
                image_xy=np.zeros((9, 2), dtype=np.float64),
                visibility=np.ones(9, dtype=np.float64),
                is_reliable=True,
            )
        )
    assert cal.is_calibrated and cal.baseline is not None

    rot = compute_baseline_alignment_rotation(cal.baseline)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-10)

    twin = BiomechanicalTwin()
    twin.rebuild_for_baseline(cal.baseline)
    _, id_res = twin.step(tilted_pts, 1.0)
    assert abs(id_res.torque_by_joint["lumbar_flexion"]) < 1.0
    assert abs(id_res.torque_by_joint["lumbar_lateral_bend"]) < 1.0
    assert abs(id_res.torque_by_joint["lumbar_rotation"]) < 1.0


def test_occluded_resting_arm_stays_neutral_during_single_hand_nose_touch() -> None:
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_NOSE] = [0.05, 0.0, 0.70]
    pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    pts[IDX_LEFT_SHOULDER] = [0.0, 0.19, 0.48]
    pts[IDX_RIGHT_SHOULDER] = [0.0, -0.19, 0.48]
    # Hallucinated upward left arm near nose
    pts[IDX_LEFT_ELBOW] = [0.18, 0.16, 0.40]
    pts[IDX_LEFT_WRIST] = [0.12, 0.02, 0.64]
    # Right arm genuinely raised to touch nose
    pts[IDX_RIGHT_ELBOW] = [0.22, -0.22, 0.38]
    pts[IDX_RIGHT_WRIST] = [0.12, -0.02, 0.66]

    for occ_vis in (0.05, 0.40):
        vis = np.ones(9, dtype=np.float64)
        vis[IDX_LEFT_ELBOW] = occ_vis
        vis[IDX_LEFT_WRIST] = occ_vis

        twin = BiomechanicalTwin()
        for t in range(1, 16):
            ik_res, _ = twin.step(pts, t / 30.0, visibility=vis)

        for jname in (
            "left_shoulder_flexion",
            "left_shoulder_abduction",
            "left_shoulder_rotation",
            "left_elbow_flexion",
        ):
            assert abs(np.degrees(ik_res.qpos[_JNT[jname]])) < 1.0, (
                f"Expected {jname} near 0 deg for occ_vis={occ_vis}, "
                f"got {np.degrees(ik_res.qpos[_JNT[jname]]):.2f} deg"
            )
        assert np.degrees(ik_res.qpos[_JNT["right_shoulder_flexion"]]) > 40.0
        assert np.degrees(ik_res.qpos[_JNT["right_elbow_flexion"]]) > 80.0


def test_arm_relaxes_smoothly_to_neutral_when_occluded() -> None:
    model, data = load_upper_body_model()
    q_raised = np.zeros(model.nq, dtype=np.float64)
    q_raised[_JNT["left_shoulder_flexion"]] = np.radians(70.0)
    q_raised[_JNT["left_elbow_flexion"]] = np.radians(90.0)
    raised_pts = _fk_to_landmarks(model, data, q_raised)

    twin = BiomechanicalTwin()
    vis_full = np.ones(9, dtype=np.float64)
    for t in range(1, 11):
        ik_res, _ = twin.step(raised_pts, t / 30.0, visibility=vis_full)
    assert np.degrees(ik_res.qpos[_JNT["left_shoulder_flexion"]]) > 55.0
    assert np.degrees(ik_res.qpos[_JNT["left_elbow_flexion"]]) > 70.0

    # Drop left elbow/wrist visibility to 0.0 while keeping raised hallucinated target
    vis_occ = np.ones(9, dtype=np.float64)
    vis_occ[IDX_LEFT_ELBOW] = 0.0
    vis_occ[IDX_LEFT_WRIST] = 0.0

    sh_hist = [float(np.degrees(ik_res.qpos[_JNT["left_shoulder_flexion"]]))]
    el_hist = [float(np.degrees(ik_res.qpos[_JNT["left_elbow_flexion"]]))]
    for t in range(11, 41):
        ik_res, _ = twin.step(raised_pts, t / 30.0, visibility=vis_occ)
        sh_hist.append(float(np.degrees(ik_res.qpos[_JNT["left_shoulder_flexion"]])))
        el_hist.append(float(np.degrees(ik_res.qpos[_JNT["left_elbow_flexion"]])))

    # Smooth monotonic decay toward neutral (< 2 deg after 30 frames, step < 20 deg)
    assert all(b <= a + 1e-4 for a, b in zip(sh_hist, sh_hist[1:]))
    assert all(b <= a + 1e-4 for a, b in zip(el_hist, el_hist[1:]))
    assert max(abs(b - a) for a, b in zip(sh_hist, sh_hist[1:])) < 20.0
    assert max(abs(b - a) for a, b in zip(el_hist, el_hist[1:])) < 20.0
    assert abs(sh_hist[-1]) < 2.0
    assert abs(el_hist[-1]) < 2.0


def test_hands_behind_head_flapping_tracks_horizontal_flap_without_raising_forearm() -> None:
    sh_l = np.array([0.0, 0.19, 0.48], dtype=np.float64)
    head_back = np.array([-0.06, 0.03, 0.63], dtype=np.float64)

    def _make_pose(el_l: np.ndarray, wr_l: np.ndarray) -> np.ndarray:
        pts = np.zeros((9, 3), dtype=np.float64)
        pts[IDX_NOSE] = [0.06, 0.0, 0.70]
        pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
        pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
        pts[IDX_LEFT_SHOULDER] = sh_l
        pts[IDX_RIGHT_SHOULDER] = [sh_l[0], -sh_l[1], sh_l[2]]
        pts[IDX_LEFT_ELBOW] = el_l
        pts[IDX_RIGHT_ELBOW] = [el_l[0], -el_l[1], el_l[2]]
        pts[IDX_LEFT_WRIST] = wr_l
        pts[IDX_RIGHT_WRIST] = [wr_l[0], -wr_l[1], wr_l[2]]
        return pts

    frames: list[tuple[str, np.ndarray]] = []
    # Phase 1: raise both arms via the side up behind the head
    for k in range(20):
        t = k / 19.0
        er, pr = np.radians(-90.0 + 100.0 * t), np.radians(85.0)
        u1 = np.array([np.cos(er) * np.cos(pr), np.cos(er) * np.sin(pr), np.sin(er)])
        el_l = sh_l + 0.30 * u1
        wr_tgt = (1.0 - t) * (el_l + np.array([0.0, 0.0, -0.25])) + t * head_back
        v2 = wr_tgt - el_l
        wr_l = el_l + 0.25 * (v2 / max(float(np.linalg.norm(v2)), 1e-6))
        frames.append(("raise", _make_pose(el_l, wr_l)))

    # Phase 2: flap elbows forward and back (85 -> 5 -> 85 -> 5 deg)
    flap_phis = list(range(85, 0, -5)) + list(range(5, 90, 5)) + list(range(85, 0, -5))
    for phi in flap_phis:
        er, pr = np.radians(10.0), np.radians(phi)
        u1 = np.array([np.cos(er) * np.cos(pr), np.cos(er) * np.sin(pr), np.sin(er)])
        el_l = sh_l + 0.30 * u1
        v2 = head_back - el_l
        wr_l = el_l + 0.25 * (v2 / float(np.linalg.norm(v2)))
        frames.append(("flap", _make_pose(el_l, wr_l)))

    for wr_vis_flap, max_el_err_m, min_elb_deg in ((0.60, 0.035, 110.0), (0.20, 0.025, 60.0)):
        twin = BiomechanicalTwin()
        el_sid = mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_SITE, "site_left_elbow")
        el_errs: list[float] = []
        abds: list[float] = []
        elbs: list[float] = []
        for i, (phase, pts) in enumerate(frames):
            vis = np.ones(9, dtype=np.float64)
            if phase == "flap":
                vis[IDX_LEFT_WRIST] = wr_vis_flap
                vis[IDX_RIGHT_WRIST] = wr_vis_flap
            ik_res, _ = twin.step(pts, (i + 1) / 30.0, visibility=vis)
            if phase == "flap":
                el_errs.append(float(np.linalg.norm(twin.data.site_xpos[el_sid] - pts[IDX_LEFT_ELBOW])))
                abds.append(float(np.degrees(ik_res.qpos[_JNT["left_shoulder_abduction"]])))
                elbs.append(float(np.degrees(ik_res.qpos[_JNT["left_elbow_flexion"]])))

        assert float(np.mean(el_errs)) < max_el_err_m
        assert max(abds) < 95.0
        assert min(elbs) > min_elb_deg
