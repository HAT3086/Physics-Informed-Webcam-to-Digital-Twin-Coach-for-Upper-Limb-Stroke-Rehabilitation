"""Unit tests for Week-5 sliding-window inference, coaching hysteresis, profiler, and HUD."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rehab_coach.app.coaching import CoachingEngine
from rehab_coach.app.hud import draw_coach_hud
from rehab_coach.app.inference import (
    PredictionResult,
    SlidingWindowClassifier,
    normalize_arm_sum,
)
from rehab_coach.app.profiler import StageProfiler
from rehab_coach.config import ThresholdConfig
from rehab_coach.data.features import TrialFeatureBundle
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import (
    FEATURE_SETS,
    CausalWindowDataset,
    FeatureStandardizer,
    feature_dim,
)
from rehab_coach.models.trainer import build_model, predict_probs
from rehab_coach.twin.dynamics import InverseDynamicsResult
from rehab_coach.twin.model import JOINT_NAMES
from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
)


def _make_normalized_bundle(n_frames: int = 24, seed: int = 7) -> TrialFeatureBundle:
    rng = np.random.default_rng(seed)
    world_xyz = np.zeros((n_frames, 9, 3), dtype=np.float32)
    for t in range(n_frames):
        pts = np.zeros((9, 3), dtype=np.float64)
        pts[IDX_LEFT_SHOULDER] = [0.0, 0.20, 0.50]
        pts[IDX_RIGHT_SHOULDER] = [0.0, -0.20, 0.50]
        pts[IDX_LEFT_ELBOW] = [0.05, 0.22, 0.22]
        pts[IDX_RIGHT_ELBOW] = [0.05, -0.22, 0.22]
        pts[IDX_LEFT_WRIST] = [0.15, 0.22, 0.05]
        pts[IDX_RIGHT_WRIST] = [0.15, -0.22, 0.05]
        pts += rng.normal(0.0, 0.015, size=pts.shape)
        world_xyz[t] = normalize_arm_sum(pts, target_arm_sum_m=1.08).astype(np.float32)

    return TrialFeatureBundle(
        subject_id="H01",
        cohort="healthy",
        task_name="syn",
        active_side="right",
        timestamps=np.arange(n_frames, dtype=np.float64) / 30.0,
        labels=np.zeros(n_frames, dtype=np.int64),
        world_xyz=world_xyz,
        biomech_metrics=np.zeros((n_frames, 9), dtype=np.float32),
        qpos=rng.normal(0.0, 0.15, size=(n_frames, 13)).astype(np.float32),
        qvel=rng.normal(0.0, 0.20, size=(n_frames, 13)).astype(np.float32),
        qacc=np.zeros((n_frames, 13), dtype=np.float32),
        qfrc_inverse=rng.normal(0.0, 8.0, size=(n_frames, 13)).astype(np.float32),
        region_overloads=np.zeros((n_frames, 5), dtype=np.float32),
        ik_error_m=np.zeros(n_frames, dtype=np.float32),
    )


def _fake_id_res(bundle: TrialFeatureBundle, t: int, max_overload: float = 0.2) -> InverseDynamicsResult:
    qfrc = bundle.qfrc_inverse[t].astype(np.float64)
    return InverseDynamicsResult(
        qpos=bundle.qpos[t].astype(np.float64),
        qvel=bundle.qvel[t].astype(np.float64),
        qacc=bundle.qacc[t].astype(np.float64),
        qfrc_inverse=qfrc,
        torque_by_joint={n: float(qfrc[i]) for i, n in enumerate(JOINT_NAMES)},
        overload_by_region={
            "lumbar": max_overload,
            "left_shoulder": 0.1,
            "right_shoulder": 0.1,
            "left_elbow": 0.05,
            "right_elbow": 0.05,
        },
        max_overload=max_overload,
    )


def _make_pred(probs: list[float]) -> PredictionResult:
    arr = np.asarray(probs, dtype=np.float32)
    idx = int(np.argmax(arr))
    return PredictionResult(
        class_names=TRSPD_CLASS_NAMES,
        raw_probs=arr,
        predicted_idx=idx,
        predicted_label=TRSPD_CLASS_NAMES[idx],
        confidence=float(arr[idx]),
        buffer_fill_ratio=1.0,
    )


def _make_metrics(l_hike_cm: float = 0.0, r_hike_cm: float = 0.0) -> BiomechanicalMetrics:
    return BiomechanicalMetrics(
        trunk_forward_lean_deg=0.0,
        trunk_lateral_lean_deg=0.0,
        trunk_rotation_deg=0.0,
        left_shoulder_elevation_cm=l_hike_cm,
        right_shoulder_elevation_cm=r_hike_cm,
        left_elbow_flexion_deg=15.0,
        right_elbow_flexion_deg=15.0,
        left_shoulder_elevation_angle_deg=20.0,
        right_shoulder_elevation_angle_deg=20.0,
    )


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_sliding_window_classifier_matches_causal_dataset(feature_set: str) -> None:
    torch.manual_seed(42)
    bundle = _make_normalized_bundle(n_frames=20)
    scaler = FeatureStandardizer.fit([bundle], feature_set)
    window_size = 8

    model = build_model("transformer", in_dim=feature_dim(feature_set), num_classes=4, hidden_dim=32, dropout=0.0).eval()
    offline_ds = CausalWindowDataset([bundle], feature_set, scaler, window_size=window_size, stride=1)
    offline_probs = predict_probs(model, offline_ds, batch_size=16, device=torch.device("cpu"))

    live = SlidingWindowClassifier(
        model=model,
        standardizer=scaler,
        feature_set=feature_set,
        window_size=window_size,
        device="cpu",
        target_arm_sum_m=1.08,
    )
    online_probs = []
    for t in range(len(bundle.labels)):
        res = live.update(bundle.world_xyz[t], id_res=_fake_id_res(bundle, t))
        online_probs.append(res.raw_probs)
    online_arr = np.stack(online_probs, axis=0)

    assert np.allclose(online_arr, offline_probs, atol=1e-5)


def test_normalize_arm_sum_scale_invariance() -> None:
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_LEFT_SHOULDER] = [0.0, 0.20, 0.50]
    pts[IDX_RIGHT_SHOULDER] = [0.0, -0.20, 0.50]
    pts[IDX_LEFT_ELBOW] = [0.0, 0.20, 0.20]
    pts[IDX_RIGHT_ELBOW] = [0.0, -0.20, 0.20]
    pts[IDX_LEFT_WRIST] = [0.10, 0.20, 0.00]
    pts[IDX_RIGHT_WRIST] = [0.10, -0.20, 0.00]

    a = normalize_arm_sum(pts, 1.08)
    b = normalize_arm_sum(pts * 1.4, 1.08)
    assert np.allclose(a, b, atol=1e-6)


def test_coaching_engine_hysteresis_and_cues() -> None:
    coach = CoachingEngine(
        prob_ema_alpha=1.0,  # disable EMA lag to test hysteresis thresholds directly
        alert_prob_threshold=0.45,
        clear_prob_threshold=0.30,
        min_alert_frames=4,
        overload_warn_threshold=0.90,
    )

    # Short 2-frame spike must NOT trigger an alert
    for _ in range(2):
        st = coach.update(_make_pred([0.1, 0.0, 0.0, 0.9]), is_calibrated=True)
        assert st.active_alert == "none" and st.severity == "ok"

    # Reset back to neutral clears streak
    coach.update(_make_pred([0.9, 0.0, 0.0, 0.1]), is_calibrated=True)

    # Sustained lean_forward (4 frames) triggers alert once
    for _ in range(4):
        st = coach.update(_make_pred([0.1, 0.0, 0.0, 0.8]), is_calibrated=True)
    assert st.active_alert == "lean_forward"
    assert st.severity == "alert"
    assert "upright" in st.cue_text.lower()
    assert st.alert_counts["lean_forward"] == 1

    # Hysteresis dead-band (0.38 between 0.30 and 0.45) keeps alert active
    st_hold = coach.update(_make_pred([0.62, 0.0, 0.0, 0.38]), is_calibrated=True)
    assert st_hold.active_alert == "lean_forward"

    # Dropping below clear threshold (0.20 < 0.30) clears alert
    st_clear = coach.update(_make_pred([0.80, 0.0, 0.0, 0.20]), is_calibrated=True)
    assert st_clear.active_alert == "none" and st_clear.severity == "ok"

    # Shoulder elevation identifies left vs right side
    for _ in range(4):
        st_l = coach.update(_make_pred([0.1, 0.8, 0.05, 0.05]), metrics=_make_metrics(l_hike_cm=3.5, r_hike_cm=0.2))
    assert st_l.active_alert == "shoulder_elevation"
    assert "left" in st_l.cue_text.lower()

    st_r = coach.update(_make_pred([0.1, 0.8, 0.05, 0.05]), metrics=_make_metrics(l_hike_cm=0.1, r_hike_cm=4.0))
    assert "right" in st_r.cue_text.lower()


def test_stage_profiler_and_draw_coach_hud() -> None:
    prof = StageProfiler()
    for val in (10.0, 20.0, 30.0):
        prof.record("pose", val)
        prof.tick_frame()
    summary = prof.summary()
    assert summary["total_frames"] == 3
    assert summary["stages"]["pose"]["mean_ms"] == pytest.approx(20.0)
    assert "pose" in prof.format_report()

    pose_frame = UpperBodyPoseFrame(
        timestamp_sec=0.5,
        world_xyz=np.zeros((9, 3), dtype=np.float64),
        image_xy=np.full((9, 2), 0.5, dtype=np.float64),
        visibility=np.ones(9, dtype=np.float64),
        is_reliable=True,
    )
    pred = _make_pred([0.75, 0.10, 0.10, 0.05])
    coach = CoachingEngine()
    state = coach.update(pred, metrics=_make_metrics(), is_calibrated=True)

    for h, w in ((720, 1280), (480, 640)):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        out = draw_coach_hud(
            frame_bgr=frame,
            pose_frame=pose_frame,
            metrics=_make_metrics(),
            thresholds=ThresholdConfig(),
            coaching_state=state,
            prediction=pred,
            twin_overloads={"lumbar": 0.4, "left_shoulder": 0.2, "right_shoulder": 0.7, "left_elbow": 0.1, "right_elbow": 0.2},
            fps=30.0,
            stage_ms={"pose": 17.5, "twin": 0.4, "infer": 0.5},
            calibration_progress=1.0,
            is_calibrated=True,
            mirror=True,
        )
        assert out.shape == frame.shape
        assert out.dtype == np.uint8
