"""Quantitative sensitivity, occlusion/swap stress, and TRSPD live-parity evaluations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from rehab_coach.app.coaching import CoachingEngine
from rehab_coach.app.inference import PredictionResult, SlidingWindowClassifier
from rehab_coach.config import ThresholdConfig
from rehab_coach.data.features import load_trial_bundle
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import CausalWindowDataset
from rehab_coach.models.trainer import predict_probs
from rehab_coach.twin.dynamics import InverseDynamicsResult
from rehab_coach.twin.model import (
    JOINT_NAMES,
    TRACKED_LANDMARK_INDICES,
    TRACKED_SITE_NAMES,
    load_upper_body_model,
)
from rehab_coach.twin.twin import BiomechanicalTwin
from rehab_coach.vision.calibration import NeutralCalibrator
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
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
    compute_biomechanical_metrics,
    is_tracking_confident,
)
from rehab_coach.vision.stabilizer import PoseLandmarkStabilizer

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


def _rot_y(deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_pose_frame(pts: np.ndarray, t: float, vis: np.ndarray | None = None) -> UpperBodyPoseFrame:
    v = np.ones(9, dtype=np.float64) if vis is None else np.asarray(vis, dtype=np.float64)
    return UpperBodyPoseFrame(
        timestamp_sec=float(t),
        world_xyz=np.asarray(pts, dtype=np.float64),
        image_xy=np.full((9, 2), 0.5, dtype=np.float64),
        visibility=v,
        is_reliable=True,
    )


def evaluate_camera_angle_sensitivity(
    angles_deg: tuple[float, ...] = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0),
) -> dict[str, Any]:
    """Evaluate resting residual lumbar torque and lean consistency under pitch/yaw tilt."""
    model, data = load_upper_body_model()
    q_rest = np.zeros(model.nq, dtype=np.float64)
    q_lean = np.zeros(model.nq, dtype=np.float64)
    q_lean[_JNT["lumbar_flexion"]] = np.radians(20.0)

    pts_rest_0 = _fk_to_landmarks(model, data, q_rest)
    pts_lean_0 = _fk_to_landmarks(model, data, q_lean)

    rows: list[dict[str, float]] = []
    for axis in ("pitch", "yaw"):
        for deg in angles_deg:
            rot = _rot_y(deg) if axis == "pitch" else _rot_z(deg)
            rest_pts = pts_rest_0 @ rot.T
            lean_pts = pts_lean_0 @ rot.T

            cal = NeutralCalibrator(duration_sec=0.3, min_frames=4)
            for i in range(6):
                cal.update(_make_pose_frame(rest_pts, i * 0.1))
            assert cal.baseline is not None

            twin = BiomechanicalTwin()
            twin.rebuild_for_baseline(cal.baseline)
            _, id_rest = twin.step(rest_pts, 1.0)
            _, id_lean = twin.step(lean_pts, 1.5)
            m_rest = compute_biomechanical_metrics(rest_pts, baseline=cal.baseline)
            m_lean = compute_biomechanical_metrics(lean_pts, baseline=cal.baseline)

            res_lumbar = float(
                np.linalg.norm(
                    [
                        id_rest.torque_by_joint["lumbar_flexion"],
                        id_rest.torque_by_joint["lumbar_lateral_bend"],
                        id_rest.torque_by_joint["lumbar_rotation"],
                    ]
                )
            )
            lean_lumbar = float(abs(id_lean.torque_by_joint["lumbar_flexion"]))
            rows.append(
                {
                    "axis": axis,
                    "angle_deg": float(deg),
                    "rest_lumbar_torque_nm": res_lumbar,
                    "rest_fwd_lean_err_deg": float(abs(m_rest.trunk_forward_lean_deg)),
                    "lean20_fwd_err_deg": float(abs(m_lean.trunk_forward_lean_deg - 20.0)),
                    "lean20_lumbar_torque_nm": lean_lumbar,
                }
            )

    max_rest_nm = max(r["rest_lumbar_torque_nm"] for r in rows)
    max_lean_err_deg = max(r["rest_fwd_lean_err_deg"] for r in rows)
    return {
        "rows": rows,
        "max_rest_lumbar_torque_nm": float(max_rest_nm),
        "max_rest_fwd_lean_err_deg": float(max_lean_err_deg),
    }


def evaluate_scale_sensitivity(
    scales: tuple[float, ...] = (0.70, 0.85, 1.0, 1.15, 1.35),
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate camera-distance / body-scale invariance for angles and live classifier."""
    model, data = load_upper_body_model()
    q_pose = np.zeros(model.nq, dtype=np.float64)
    q_pose[_JNT["lumbar_flexion"]] = np.radians(18.0)
    q_pose[_JNT["right_shoulder_abduction"]] = np.radians(70.0)
    q_pose[_JNT["right_elbow_flexion"]] = np.radians(55.0)
    base_pts = _fk_to_landmarks(model, data, q_pose)
    base_m = compute_biomechanical_metrics(base_pts)

    use_clf = checkpoint_path is not None and checkpoint_path.is_file()
    base_probs: np.ndarray | None = None
    if use_clf:
        assert checkpoint_path is not None
        clf_base = SlidingWindowClassifier.from_checkpoint(checkpoint_path, device="cpu")
        base_probs = clf_base.update(base_pts).raw_probs

    rows: list[dict[str, float]] = []
    for scale in scales:
        s_pts = base_pts * float(scale)
        sm = compute_biomechanical_metrics(s_pts)
        angle_diff = max(
            abs(sm.trunk_forward_lean_deg - base_m.trunk_forward_lean_deg),
            abs(sm.trunk_lateral_lean_deg - base_m.trunk_lateral_lean_deg),
            abs(sm.trunk_rotation_deg - base_m.trunk_rotation_deg),
            abs(sm.right_shoulder_elevation_angle_deg - base_m.right_shoulder_elevation_angle_deg),
            abs(sm.right_elbow_flexion_deg - base_m.right_elbow_flexion_deg),
        )
        prob_diff = 0.0
        if use_clf and base_probs is not None:
            assert checkpoint_path is not None
            clf_s = SlidingWindowClassifier.from_checkpoint(checkpoint_path, device="cpu")
            s_probs = clf_s.update(s_pts).raw_probs
            prob_diff = float(np.max(np.abs(s_probs - base_probs)))
        rows.append(
            {
                "scale": float(scale),
                "max_angle_diff_deg": float(angle_diff),
                "max_prob_diff": float(prob_diff),
            }
        )

    return {
        "rows": rows,
        "classifier_checked": bool(use_clf),
        "max_angle_diff_deg": float(max(r["max_angle_diff_deg"] for r in rows)),
        "max_prob_diff": float(max(r["max_prob_diff"] for r in rows)),
    }


def _crossed_arms_sequence(n_frames: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    pts_clean = np.zeros((9, 3), dtype=np.float64)
    pts_clean[IDX_NOSE] = [0.06, 0.0, 0.70]
    pts_clean[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    pts_clean[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    pts_clean[IDX_LEFT_SHOULDER] = sh_l
    pts_clean[IDX_RIGHT_SHOULDER] = sh_r
    pts_clean[IDX_LEFT_ELBOW] = el_l
    pts_clean[IDX_RIGHT_ELBOW] = el_r
    pts_clean[IDX_LEFT_WRIST] = wr_l
    pts_clean[IDX_RIGHT_WRIST] = wr_r

    pts_swap = pts_clean.copy()
    pts_swap[[IDX_LEFT_WRIST, IDX_RIGHT_WRIST]] = pts_swap[[IDX_RIGHT_WRIST, IDX_LEFT_WRIST]]

    seq = np.stack([pts_swap if 14 <= i <= 16 else pts_clean for i in range(n_frames)], axis=0)
    # Also inject a 1-frame teleport outlier on the right wrist at frame 22
    seq[22, IDX_RIGHT_WRIST] += np.array([0.35, -0.30, 0.28])
    img_seq = np.full((n_frames, 9, 2), 0.5, dtype=np.float64)
    vis_seq = np.ones((n_frames, 9), dtype=np.float64)
    return seq, img_seq, vis_seq


def evaluate_occlusion_and_swap_stress() -> dict[str, Any]:
    """Run quantitative Week-5/6 occlusion, wrist-swap, active-arm, and dropout stress tests."""
    # 1. Single-hand nose touch with occluded hallucinated resting arm
    nose_pts = np.zeros((9, 3), dtype=np.float64)
    nose_pts[IDX_NOSE] = [0.05, 0.0, 0.70]
    nose_pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    nose_pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    nose_pts[IDX_LEFT_SHOULDER] = [0.0, 0.19, 0.48]
    nose_pts[IDX_RIGHT_SHOULDER] = [0.0, -0.19, 0.48]
    nose_pts[IDX_LEFT_ELBOW] = [0.18, 0.16, 0.40]
    nose_pts[IDX_LEFT_WRIST] = [0.12, 0.02, 0.64]
    nose_pts[IDX_RIGHT_ELBOW] = [0.22, -0.22, 0.38]
    nose_pts[IDX_RIGHT_WRIST] = [0.12, -0.02, 0.66]
    nose_vis = np.ones(9, dtype=np.float64)
    nose_vis[IDX_LEFT_ELBOW] = 0.20
    nose_vis[IDX_LEFT_WRIST] = 0.20
    twin_nose = BiomechanicalTwin()
    for i in range(15):
        ik_n, _ = twin_nose.step(nose_pts, (i + 1) / 30.0, visibility=nose_vis)
    resting_arm_max_deg = max(
        abs(float(np.degrees(ik_n.qpos[_JNT[j]])))
        for j in (
            "left_shoulder_flexion",
            "left_shoulder_abduction",
            "left_shoulder_rotation",
            "left_elbow_flexion",
        )
    )

    # 2. Hands behind head flapping (vis_wr=0.60 rescued & vis_wr=0.20 occluded)
    sh_l = np.array([0.0, 0.19, 0.48], dtype=np.float64)
    head_back = np.array([-0.06, 0.03, 0.63], dtype=np.float64)
    bh_frames: list[tuple[str, np.ndarray]] = []
    for k in range(20):
        t = k / 19.0
        er, pr = np.radians(-90.0 + 100.0 * t), np.radians(85.0)
        el_l = sh_l + 0.30 * np.array([np.cos(er) * np.cos(pr), np.cos(er) * np.sin(pr), np.sin(er)])
        wr_tgt = (1.0 - t) * (el_l + np.array([0.0, 0.0, -0.25])) + t * head_back
        v2 = wr_tgt - el_l
        wr_l = el_l + 0.25 * (v2 / max(float(np.linalg.norm(v2)), 1e-6))
        p = np.zeros((9, 3), dtype=np.float64)
        p[IDX_NOSE] = [0.06, 0.0, 0.70]
        p[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
        p[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
        p[IDX_LEFT_SHOULDER] = sh_l
        p[IDX_RIGHT_SHOULDER] = [sh_l[0], -sh_l[1], sh_l[2]]
        p[IDX_LEFT_ELBOW] = el_l
        p[IDX_RIGHT_ELBOW] = [el_l[0], -el_l[1], el_l[2]]
        p[IDX_LEFT_WRIST] = wr_l
        p[IDX_RIGHT_WRIST] = [wr_l[0], -wr_l[1], wr_l[2]]
        bh_frames.append(("raise", p))
    for phi in list(range(85, 0, -5)) + list(range(5, 90, 5)) + list(range(85, 0, -5)):
        er, pr = np.radians(10.0), np.radians(phi)
        el_l = sh_l + 0.30 * np.array([np.cos(er) * np.cos(pr), np.cos(er) * np.sin(pr), np.sin(er)])
        v2 = head_back - el_l
        wr_l = el_l + 0.25 * (v2 / float(np.linalg.norm(v2)))
        p = np.zeros((9, 3), dtype=np.float64)
        p[IDX_NOSE] = [0.06, 0.0, 0.70]
        p[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
        p[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
        p[IDX_LEFT_SHOULDER] = sh_l
        p[IDX_RIGHT_SHOULDER] = [sh_l[0], -sh_l[1], sh_l[2]]
        p[IDX_LEFT_ELBOW] = el_l
        p[IDX_RIGHT_ELBOW] = [el_l[0], -el_l[1], el_l[2]]
        p[IDX_LEFT_WRIST] = wr_l
        p[IDX_RIGHT_WRIST] = [wr_l[0], -wr_l[1], wr_l[2]]
        bh_frames.append(("flap", p))

    bh_results: dict[str, dict[str, float]] = {}
    for label, wr_vis in (("rescued_0.60", 0.60), ("occluded_0.20", 0.20)):
        t_bh = BiomechanicalTwin()
        el_sid = mujoco.mj_name2id(t_bh.model, mujoco.mjtObj.mjOBJ_SITE, "site_left_elbow")
        el_errs_mm: list[float] = []
        elbs_deg: list[float] = []
        abds_deg: list[float] = []
        for idx, (phase, p) in enumerate(bh_frames):
            v = np.ones(9, dtype=np.float64)
            if phase == "flap":
                v[IDX_LEFT_WRIST] = wr_vis
                v[IDX_RIGHT_WRIST] = wr_vis
            ik_b, _ = t_bh.step(p, (idx + 1) / 30.0, visibility=v)
            if phase == "flap":
                el_errs_mm.append(float(np.linalg.norm(t_bh.data.site_xpos[el_sid] - p[IDX_LEFT_ELBOW])) * 1000.0)
                elbs_deg.append(float(np.degrees(ik_b.qpos[_JNT["left_elbow_flexion"]])))
                abds_deg.append(float(np.degrees(ik_b.qpos[_JNT["left_shoulder_abduction"]])))
        bh_results[label] = {
            "mean_elbow_err_mm": float(np.mean(el_errs_mm)),
            "min_elbow_flex_deg": float(np.min(elbs_deg)),
            "max_shoulder_abd_deg": float(np.max(abds_deg)),
        }

    # 3. Crossed arms + 3-frame L/R wrist swap + 1-frame teleport outlier (stabilizer OFF vs ON)
    seq, img_seq, vis_seq = _crossed_arms_sequence(n_frames=30)
    swap_comparison: dict[str, dict[str, float | int]] = {}
    for mode in ("stabilizer_off", "stabilizer_on"):
        twin_c = BiomechanicalTwin()
        stab = PoseLandmarkStabilizer()
        q_hist: list[np.ndarray] = []
        max_ov = 0.0
        for i in range(len(seq)):
            w_i, im_i, v_i = seq[i], img_seq[i], vis_seq[i]
            if mode == "stabilizer_on":
                w_i, im_i, v_i = stab.update(w_i, im_i, v_i, (i + 1) / 30.0)
            ik_c, id_c = twin_c.step(w_i, (i + 1) / 30.0, visibility=v_i)
            q_hist.append(ik_c.qpos.copy())
            if i >= 10:
                max_ov = max(max_ov, float(id_c.max_overload))
        diffs = [float(np.max(np.abs(np.degrees(q_hist[i] - q_hist[i - 1])))) for i in range(10, len(q_hist))]
        swap_comparison[mode] = {
            "peak_joint_step_deg": float(max(diffs)),
            "peak_overload": float(max_ov),
            "swaps_corrected": stab.swaps_corrected if mode == "stabilizer_on" else 0,
            "outliers_damped": stab.outliers_damped if mode == "stabilizer_on" else 0,
        }

    # 4. Active-arm isolation (active_arm="right" ignores noisy left arm)
    twin_iso = BiomechanicalTwin()
    noisy_left = nose_pts.copy()
    noisy_left[IDX_LEFT_ELBOW] = [0.25, 0.28, 0.65]
    noisy_left[IDX_LEFT_WRIST] = [0.20, 0.15, 0.85]
    for i in range(15):
        ik_iso, id_iso = twin_iso.step(noisy_left, (i + 1) / 30.0, visibility=np.ones(9), active_arm="right")
    inactive_left_max_deg = max(
        abs(float(np.degrees(ik_iso.qpos[_JNT[j]])))
        for j in (
            "left_shoulder_flexion",
            "left_shoulder_abduction",
            "left_shoulder_rotation",
            "left_elbow_flexion",
        )
    )

    # 5. Confidence-gated coaching dropout stress
    coach = CoachingEngine(prob_ema_alpha=1.0, min_alert_frames=3, low_conf_clear_frames=3)
    good_pred = PredictionResult(TRSPD_CLASS_NAMES, np.array([0.9, 0.05, 0.03, 0.02], dtype=np.float32), 0, "no_compensation", 0.9, 1.0)
    bad_pred = PredictionResult(TRSPD_CLASS_NAMES, np.array([0.05, 0.05, 0.05, 0.85], dtype=np.float32), 3, "lean_forward", 0.85, 1.0)
    for _ in range(5):
        coach.update(good_pred, is_calibrated=True, tracking_confident=True)
    low_vis = np.ones(9, dtype=np.float64)
    low_vis[IDX_LEFT_ELBOW] = 0.1
    low_vis[IDX_LEFT_WRIST] = 0.1
    low_vis[IDX_RIGHT_ELBOW] = 0.1
    low_vis[IDX_RIGHT_WRIST] = 0.1
    conf_ok = is_tracking_confident(low_vis, active_arm="both", min_visibility=0.45)
    for _ in range(15):
        st_drop = coach.update(bad_pred, is_calibrated=True, tracking_confident=conf_ok)
    drop_summary = coach.session_summary()

    # Check inactive arm overload ignored by CoachingEngine
    fake_id = InverseDynamicsResult(
        qpos=np.zeros(13),
        qvel=np.zeros(13),
        qacc=np.zeros(13),
        qfrc_inverse=np.zeros(13),
        torque_by_joint={n: 0.0 for n in JOINT_NAMES},
        overload_by_region={
            "lumbar": 0.2,
            "left_shoulder": 1.4,
            "right_shoulder": 0.2,
            "left_elbow": 1.2,
            "right_elbow": 0.1,
        },
        max_overload=1.4,
    )
    coach_r = CoachingEngine(active_arm="right", overload_warn_threshold=0.90)
    st_r = coach_r.update(good_pred, id_res=fake_id, is_calibrated=True, tracking_confident=True)

    # 6. OOD physics-consistent alert gating (upright 0 deg lean + lean_forward=0.90)
    upright_m = BiomechanicalMetrics(
        trunk_forward_lean_deg=0.0,
        trunk_lateral_lean_deg=0.0,
        trunk_rotation_deg=0.0,
        left_shoulder_elevation_cm=0.0,
        right_shoulder_elevation_cm=0.0,
        left_elbow_flexion_deg=155.0,
        right_elbow_flexion_deg=155.0,
        left_shoulder_elevation_angle_deg=95.0,
        right_shoulder_elevation_angle_deg=95.0,
    )
    ood_pred = PredictionResult(
        TRSPD_CLASS_NAMES,
        np.array([0.05, 0.02, 0.03, 0.90], dtype=np.float32),
        3,
        "lean_forward",
        0.90,
        1.0,
    )
    coach_ood = CoachingEngine(
        prob_ema_alpha=1.0,
        min_alert_frames=3,
        thresholds=ThresholdConfig(),
        kinematic_gate_ratio=0.50,
    )
    for _ in range(15):
        coach_ood.update(ood_pred, metrics=upright_m, is_calibrated=True, tracking_confident=True)
    ood_sum = coach_ood.session_summary()

    return {
        "single_hand_nose_touch_resting_max_deg": float(resting_arm_max_deg),
        "behind_head_flapping": bh_results,
        "crossed_arms_swap": swap_comparison,
        "active_arm_isolation_inactive_max_deg": float(inactive_left_max_deg),
        "active_arm_ignores_inactive_load": bool(st_r.active_alert == "none"),
        "dropout_gating": {
            "paused_frames": int(drop_summary["paused_frames"]),
            "false_alerts_fired": int(sum(drop_summary["alert_counts"].values())),
            "good_form_ratio_preserved": float(drop_summary["good_form_ratio"]),
            "last_state": st_drop.active_alert,
        },
        "ood_physics_gating": {
            "false_alerts_fired": int(sum(ood_sum["alert_counts"].values())),
            "vetoed_ood_frames": int(ood_sum["vetoed_ood_frames"]),
        },
    }


def evaluate_trspd_live_parity(
    checkpoint_path: Path,
    trspd_dir: Path,
    ablation_json_path: Path | None = None,
    max_trials: int = 6,
) -> dict[str, Any]:
    """Check online-vs-offline inference parity and latency on real TRSPD trials."""
    if not checkpoint_path.is_file() or not (trspd_dir / "manifest.json").is_file():
        return {"available": False}

    manifest = json.loads((trspd_dir / "manifest.json").read_text(encoding="utf-8"))
    trials_meta = manifest.get("trials", [])
    # Select balanced sample spanning healthy/stroke and left/right active sides
    chosen: list[dict[str, Any]] = []
    seen_buckets: set[tuple[str, str]] = set()
    for row in trials_meta:
        key = (str(row.get("cohort", "")), str(row.get("active_side", "")))
        if key not in seen_buckets:
            chosen.append(row)
            seen_buckets.add(key)
    for row in trials_meta:
        if len(chosen) >= max_trials:
            break
        if row not in chosen:
            chosen.append(row)
    chosen = chosen[:max_trials]

    live_clf = SlidingWindowClassifier.from_checkpoint(checkpoint_path, device="cpu")
    trial_reports: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    max_diff_all = 0.0

    for row in chosen:
        bundle_path = trspd_dir / str(row["file"])
        if not bundle_path.is_file():
            continue
        bundle = load_trial_bundle(bundle_path)
        offline_ds = CausalWindowDataset(
            [bundle],
            feature_set=live_clf.feature_set,
            standardizer=live_clf.standardizer,
            window_size=live_clf.window_size,
            stride=1,
        )
        offline_probs = predict_probs(live_clf.model, offline_ds, batch_size=128, device=torch.device("cpu"))

        live_clf.reset()
        online_probs = np.zeros_like(offline_probs)
        for t in range(len(bundle.labels)):
            id_res = InverseDynamicsResult(
                qpos=bundle.qpos[t].astype(np.float64),
                qvel=bundle.qvel[t].astype(np.float64),
                qacc=bundle.qacc[t].astype(np.float64),
                qfrc_inverse=bundle.qfrc_inverse[t].astype(np.float64),
                torque_by_joint={n: float(bundle.qfrc_inverse[t, i]) for i, n in enumerate(JOINT_NAMES)},
                overload_by_region={},
                max_overload=0.0,
            )
            t0 = time.perf_counter()
            res = live_clf.update(bundle.world_xyz[t], id_res=id_res)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            online_probs[t] = res.raw_probs

        max_diff = float(np.max(np.abs(online_probs - offline_probs)))
        max_diff_all = max(max_diff_all, max_diff)
        trial_reports.append(
            {
                "subject_id": bundle.subject_id,
                "cohort": bundle.cohort,
                "active_side": bundle.active_side,
                "frames": int(len(bundle.labels)),
                "max_prob_diff": max_diff,
            }
        )

    oof_reference: dict[str, Any] | None = None
    if ablation_json_path is not None and ablation_json_path.is_file():
        ablation = json.loads(ablation_json_path.read_text(encoding="utf-8"))
        best_f1 = max(
            ablation.get("runs", []),
            key=lambda r: float(r.get("oof_all", {}).get("macro_f1", 0.0)),
            default=None,
        )
        if best_f1 is not None:
            oof_reference = {
                "model": best_f1.get("model_type"),
                "features": best_f1.get("feature_set"),
                "oof_macro_f1": float(best_f1.get("oof_all", {}).get("macro_f1", 0.0)),
                "oof_macro_auroc": float(best_f1.get("oof_all", {}).get("macro_auroc", 0.0)),
                "stroke_any_comp_auroc": float(best_f1.get("oof_stroke", {}).get("any_comp_auroc", 0.0)),
            }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    return {
        "available": True,
        "checkpoint": str(checkpoint_path),
        "trials_checked": len(trial_reports),
        "total_frames": int(sum(t["frames"] for t in trial_reports)),
        "max_prob_diff": float(max_diff_all),
        "cpu_infer_mean_ms": float(np.mean(lat_arr)),
        "cpu_infer_p95_ms": float(np.percentile(lat_arr, 95)),
        "trials": trial_reports,
        "week4_oof_reference": oof_reference,
    }


def format_robustness_markdown(report: dict[str, Any]) -> str:
    """Render robustness evaluation JSON payload as a clean Markdown report."""
    cam = report["camera_angle"]
    scl = report["scale"]
    occ = report["occlusion_and_swap"]
    swap_off = occ["crossed_arms_swap"]["stabilizer_off"]
    swap_on = occ["crossed_arms_swap"]["stabilizer_on"]
    bh_r = occ["behind_head_flapping"]["rescued_0.60"]
    bh_o = occ["behind_head_flapping"]["occluded_0.20"]
    drop = occ["dropout_gating"]
    ood = occ.get("ood_physics_gating", {})
    trspd = report.get("trspd_parity", {})

    lines = [
        "# Week 6 Robustness & Sensitivity Report",
        "",
        "## Summary",
        "",
        "| Check | Metric | Value |",
        "| :--- | :--- | :---: |",
        f"| Camera tilt (pitch/yaw ±30°) | Max resting lumbar torque | {cam['max_rest_lumbar_torque_nm']:.3f} Nm |",
        f"| Camera tilt (pitch/yaw ±30°) | Max resting fwd-lean error | {cam['max_rest_fwd_lean_err_deg']:.3f}° |",
        f"| Scale invariance (0.70×–1.35×) | Max joint-angle delta | {scl['max_angle_diff_deg']:.4f}° |",
        f"| Scale invariance (0.70×–1.35×) | Max classifier prob delta | {scl['max_prob_diff']:.6f} |",
        f"| Single-hand nose touch (occ.) | Resting arm max angle | {occ['single_hand_nose_touch_resting_max_deg']:.2f}° |",
        f"| Behind-head flap (`vis=0.60`) | Mean elbow err / min elbow flex | {bh_r['mean_elbow_err_mm']:.1f} mm / {bh_r['min_elbow_flex_deg']:.1f}° |",
        f"| Behind-head flap (`vis=0.20`) | Mean elbow err / min elbow flex | {bh_o['mean_elbow_err_mm']:.1f} mm / {bh_o['min_elbow_flex_deg']:.1f}° |",
        f"| Crossed arms + swap (OFF → ON) | Peak joint step | {swap_off['peak_joint_step_deg']:.1f}° → **{swap_on['peak_joint_step_deg']:.1f}°** |",
        f"| Crossed arms + swap (OFF → ON) | Peak overload ratio | {swap_off['peak_overload']:.2f}× → **{swap_on['peak_overload']:.2f}×** |",
        f"| Stabilizer actions | Swaps corrected / outliers damped | {swap_on['swaps_corrected']} / {swap_on['outliers_damped']} |",
        f"| Active-arm isolation (`right`) | Inactive left max angle | {occ['active_arm_isolation_inactive_max_deg']:.2f}° |",
        f"| Active-arm load filtering | Ignores inactive overload | {occ['active_arm_ignores_inactive_load']} |",
        f"| Low-confidence dropout (15 frames) | Paused / false alerts / good ratio | {drop['paused_frames']} / {drop['false_alerts_fired']} / {drop['good_form_ratio_preserved'] * 100:.0f}% |",
        f"| OOD behind-head lean veto | False alerts / vetoed frames | {ood.get('false_alerts_fired', 0)} / {ood.get('vetoed_ood_frames', 0)} |",
    ]
    if trspd.get("available"):
        lines.extend(
            [
                "",
                "## TRSPD Live Parity (Online vs Offline Causal Dataset)",
                "",
                f"- **Trials checked:** {trspd['trials_checked']} ({trspd['total_frames']} frames)",
                f"- **Max probability difference:** `{trspd['max_prob_diff']:.2e}`",
                f"- **CPU inference latency:** mean `{trspd['cpu_infer_mean_ms']:.2f} ms`, p95 `{trspd['cpu_infer_p95_ms']:.2f} ms`",
            ]
        )
        oof = trspd.get("week4_oof_reference")
        if oof:
            lines.append(
                f"- **Week-4 held-out OOF reference** (`{oof['model']} + {oof['features']}`): "
                f"Macro-F1 `{oof['oof_macro_f1']:.4f}`, Macro-AUROC `{oof['oof_macro_auroc']:.4f}`, "
                f"Stroke Any-Comp AUROC `{oof['stroke_any_comp_auroc']:.4f}`"
            )
    lines.append("")
    return "\n".join(lines)
