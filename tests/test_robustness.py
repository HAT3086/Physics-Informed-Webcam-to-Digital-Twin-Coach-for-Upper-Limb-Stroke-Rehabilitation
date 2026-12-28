"""Unit and integration tests for Week-6 arm-crossing stability, active-arm, and robustness."""

from __future__ import annotations

import numpy as np
import pytest

from rehab_coach.app.coaching import CoachingEngine
from rehab_coach.app.inference import PredictionResult
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.eval.robustness import (
    evaluate_camera_angle_sensitivity,
    evaluate_occlusion_and_swap_stress,
    evaluate_scale_sensitivity,
)
from rehab_coach.twin.dynamics import InverseDynamicsResult
from rehab_coach.twin.model import JOINT_NAMES
from rehab_coach.twin.twin import BiomechanicalTwin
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
    apply_active_arm_mask,
    is_tracking_confident,
)
from rehab_coach.vision.stabilizer import PoseLandmarkStabilizer

_JNT = {name: i for i, name in enumerate(JOINT_NAMES)}


def _make_crossed_pose() -> np.ndarray:
    sh_l = np.array([0.0, 0.19, 0.48], dtype=np.float64)
    sh_r = np.array([0.0, -0.19, 0.48], dtype=np.float64)
    d_el = np.array([0.55, -0.35, -0.76], dtype=np.float64)
    d_el /= np.linalg.norm(d_el)
    d_wr = np.array([0.15, -0.92, 0.36], dtype=np.float64)
    d_wr /= np.linalg.norm(d_wr)
    el_l = sh_l + 0.30 * d_el
    wr_l = el_l + 0.25 * d_wr
    el_r = np.array([el_l[0], -el_l[1], el_l[2]])
    wr_r = np.array([wr_l[0], -wr_l[1], wr_l[2]])

    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_NOSE] = [0.06, 0.0, 0.70]
    pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    pts[IDX_LEFT_SHOULDER] = sh_l
    pts[IDX_RIGHT_SHOULDER] = sh_r
    pts[IDX_LEFT_ELBOW] = el_l
    pts[IDX_RIGHT_ELBOW] = el_r
    pts[IDX_LEFT_WRIST] = wr_l
    pts[IDX_RIGHT_WRIST] = wr_r
    return pts


def _make_pred(probs: list[float]) -> PredictionResult:
    arr = np.asarray(probs, dtype=np.float32)
    idx = int(np.argmax(arr))
    return PredictionResult(TRSPD_CLASS_NAMES, arr, idx, TRSPD_CLASS_NAMES[idx], float(arr[idx]), 1.0)


def test_stabilizer_corrects_wrist_swap_during_arm_crossing() -> None:
    clean = _make_crossed_pose()
    swapped = clean.copy()
    swapped[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = swapped[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]
    img = np.full((9, 2), 0.5, dtype=np.float64)
    vis = np.ones(9, dtype=np.float64)

    stab = PoseLandmarkStabilizer()
    w0, _, _ = stab.update(clean, img, vis, 0.0)
    assert np.allclose(w0, clean)

    for step in range(1, 4):
        w_out, _, _ = stab.update(swapped, img, vis, step / 30.0)
        assert np.allclose(w_out[IDX_LEFT_WRIST], clean[IDX_LEFT_WRIST], atol=1e-6)
        assert np.allclose(w_out[IDX_RIGHT_WRIST], clean[IDX_RIGHT_WRIST], atol=1e-6)
    assert stab.swaps_corrected == 3


def test_stabilizer_damps_outlier_then_recovers_after_streak() -> None:
    base = _make_crossed_pose()
    jumped = base.copy()
    jumped[IDX_RIGHT_WRIST] += np.array([0.40, -0.35, 0.25])
    img = np.full((9, 2), 0.5, dtype=np.float64)
    vis = np.ones(9, dtype=np.float64)

    stab = PoseLandmarkStabilizer(max_outlier_streak=4)
    stab.update(base, img, vis, 0.0)

    # First 3 jumped frames are damped and visibility attenuated
    for step in range(1, 4):
        w_out, _, v_out = stab.update(jumped, img, vis, step / 30.0)
        dist = float(np.linalg.norm(w_out[IDX_RIGHT_WRIST] - base[IDX_RIGHT_WRIST]))
        assert dist < 0.10
        assert v_out[IDX_RIGHT_WRIST] < 0.5
    assert stab.outliers_damped == 3

    # 4th consecutive frame accepts the genuine new position
    w_rec, _, v_rec = stab.update(jumped, img, vis, 4 / 30.0)
    assert np.allclose(w_rec[IDX_RIGHT_WRIST], jumped[IDX_RIGHT_WRIST], atol=1e-6)
    assert v_rec[IDX_RIGHT_WRIST] == pytest.approx(1.0)


def test_stabilizer_resets_on_tracking_gap() -> None:
    base = _make_crossed_pose()
    far = base.copy()
    far[IDX_LEFT_WRIST] += np.array([0.5, 0.4, 0.3])
    img = np.full((9, 2), 0.5, dtype=np.float64)
    vis = np.ones(9, dtype=np.float64)

    stab = PoseLandmarkStabilizer(max_gap_sec=0.35)
    stab.update(base, img, vis, 0.0)
    # After 0.6s gap, accept new pose immediately without damping
    w_out, _, v_out = stab.update(far, img, vis, 0.6)
    assert np.allclose(w_out[IDX_LEFT_WRIST], far[IDX_LEFT_WRIST], atol=1e-6)
    assert v_out[IDX_LEFT_WRIST] == pytest.approx(1.0)
    assert stab.outliers_damped == 0


def test_crossed_arms_twin_stability_with_swap_and_wider_adduction() -> None:
    clean = _make_crossed_pose()
    swapped = clean.copy()
    swapped[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = swapped[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]
    img = np.full((9, 2), 0.5, dtype=np.float64)
    vis = np.ones(9, dtype=np.float64)

    twin = BiomechanicalTwin()
    stab = PoseLandmarkStabilizer()
    q_hist: list[np.ndarray] = []
    for i in range(25):
        raw = swapped if 12 <= i <= 14 else clean
        w_s, _, v_s = stab.update(raw, img, vis, (i + 1) / 30.0)
        ik_res, _ = twin.step(w_s, (i + 1) / 30.0, visibility=v_s)
        q_hist.append(ik_res.qpos.copy())

    # Wider adduction allows smooth cross-body fit with no jump during swap
    max_step_deg = max(
        float(np.max(np.abs(np.degrees(q_hist[i] - q_hist[i - 1]))))
        for i in range(10, len(q_hist))
    )
    assert max_step_deg < 2.0
    assert ik_res.mean_error_m < 0.03


def test_active_arm_mask_and_tracking_confidence() -> None:
    vis = np.ones(9, dtype=np.float64)
    masked_r = apply_active_arm_mask(vis, "right")
    assert masked_r is not None
    assert masked_r[IDX_LEFT_ELBOW] == 0.0 and masked_r[IDX_LEFT_WRIST] == 0.0
    assert masked_r[IDX_LEFT_SHOULDER] == 1.0 and masked_r[IDX_RIGHT_WRIST] == 1.0

    masked_l = apply_active_arm_mask(vis, "left")
    assert masked_l is not None
    assert masked_l[IDX_RIGHT_ELBOW] == 0.0 and masked_l[IDX_RIGHT_WRIST] == 0.0
    assert masked_l[IDX_RIGHT_SHOULDER] == 1.0 and masked_l[IDX_LEFT_WRIST] == 1.0

    assert apply_active_arm_mask(None, "both") is None
    with pytest.raises(ValueError):
        apply_active_arm_mask(vis, "middle")

    # Tracking confidence checks shoulders + active arm only
    vis_l_lost = np.ones(9, dtype=np.float64)
    vis_l_lost[IDX_LEFT_ELBOW] = 0.0
    vis_l_lost[IDX_LEFT_WRIST] = 0.0
    assert is_tracking_confident(vis_l_lost, active_arm="right", min_visibility=0.45) is True
    assert is_tracking_confident(vis_l_lost, active_arm="left", min_visibility=0.45) is False

    vis_sh_lost = np.ones(9, dtype=np.float64)
    vis_sh_lost[IDX_RIGHT_SHOULDER] = 0.2
    assert is_tracking_confident(vis_sh_lost, active_arm="both", min_visibility=0.45) is False


def test_coaching_confidence_gating_and_active_arm_load_filter() -> None:
    coach = CoachingEngine(
        prob_ema_alpha=1.0,
        alert_prob_threshold=0.45,
        clear_prob_threshold=0.30,
        min_alert_frames=3,
        low_conf_clear_frames=3,
        active_arm="right",
        overload_warn_threshold=0.90,
    )
    good = _make_pred([0.9, 0.05, 0.03, 0.02])
    bad = _make_pred([0.05, 0.05, 0.05, 0.85])

    for _ in range(4):
        coach.update(good, is_calibrated=True, tracking_confident=True)

    # Low-confidence dropout pauses without firing alerts or ruining good_form_ratio
    for _ in range(5):
        st_p = coach.update(bad, is_calibrated=True, tracking_confident=False)
        assert st_p.active_alert == "paused"
        assert st_p.severity == "warn"
    summary = coach.session_summary()
    assert summary["paused_frames"] == 5
    assert summary["good_form_ratio"] == pytest.approx(1.0)
    assert sum(summary["alert_counts"].values()) == 0

    # Active alert clears after low_conf_clear_frames of low confidence
    for _ in range(3):
        coach.update(bad, is_calibrated=True, tracking_confident=True)
    for _ in range(3):
        coach.update(good, is_calibrated=True, tracking_confident=False)
    st_after = coach.update(good, is_calibrated=True, tracking_confident=True)
    assert st_after.active_alert == "none"

    # Inactive left arm overload is ignored when active_arm="right"
    id_left_heavy = InverseDynamicsResult(
        qpos=np.zeros(13),
        qvel=np.zeros(13),
        qacc=np.zeros(13),
        qfrc_inverse=np.zeros(13),
        torque_by_joint={n: 0.0 for n in JOINT_NAMES},
        overload_by_region={
            "lumbar": 0.2,
            "left_shoulder": 1.5,
            "right_shoulder": 0.2,
            "left_elbow": 1.3,
            "right_elbow": 0.1,
        },
        max_overload=1.5,
    )
    st_iso = coach.update(good, id_res=id_left_heavy, is_calibrated=True, tracking_confident=True)
    assert st_iso.active_alert == "none"


def test_robustness_evaluators_invariants() -> None:
    cam = evaluate_camera_angle_sensitivity(angles_deg=(-30.0, 0.0, 30.0))
    assert cam["max_rest_lumbar_torque_nm"] < 1.0
    assert cam["max_rest_fwd_lean_err_deg"] < 0.5

    scl = evaluate_scale_sensitivity(scales=(0.75, 1.0, 1.30), checkpoint_path=None)
    assert scl["max_angle_diff_deg"] < 1e-3

    occ = evaluate_occlusion_and_swap_stress()
    assert occ["single_hand_nose_touch_resting_max_deg"] < 1.0
    assert occ["behind_head_flapping"]["rescued_0.60"]["mean_elbow_err_mm"] < 35.0
    assert occ["behind_head_flapping"]["occluded_0.20"]["min_elbow_flex_deg"] > 60.0
    assert occ["crossed_arms_swap"]["stabilizer_on"]["swaps_corrected"] == 3
    assert occ["crossed_arms_swap"]["stabilizer_on"]["outliers_damped"] >= 1
    assert (
        occ["crossed_arms_swap"]["stabilizer_on"]["peak_joint_step_deg"]
        < occ["crossed_arms_swap"]["stabilizer_off"]["peak_joint_step_deg"]
    )
    assert occ["active_arm_isolation_inactive_max_deg"] < 1.0
    assert occ["active_arm_ignores_inactive_load"] is True
    assert occ["dropout_gating"]["false_alerts_fired"] == 0
    assert occ["dropout_gating"]["good_form_ratio_preserved"] == pytest.approx(1.0)
