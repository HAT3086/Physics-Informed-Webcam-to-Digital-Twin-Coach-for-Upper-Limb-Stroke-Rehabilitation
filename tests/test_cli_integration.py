"""End-to-end CLI integration, config validation, NaN resilience, and OOD gating tests."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from rehab_coach.app.capture import ThreadedCameraCapture
from rehab_coach.app.coaching import CoachingEngine, CoachingState
from rehab_coach.app.hud import draw_coach_hud
from rehab_coach.app.inference import PredictionResult
from rehab_coach.config import ThresholdConfig, load_config
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.twin.ik import DifferentialIKSolver
from rehab_coach.twin.model import load_upper_body_model
from rehab_coach.twin.twin import BiomechanicalTwin
from rehab_coach.vision.calibration import CalibrationBaseline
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
    UPPER_BODY_NAMES,
    BiomechanicalMetrics,
    UpperBodyPoseFrame,
)
from rehab_coach.vision.stabilizer import PoseLandmarkStabilizer

_ROOT = Path(__file__).resolve().parents[1]
_CKPT = _ROOT / "models" / "rehab_classifier_best.pth"


def _make_pred(probs: list[float]) -> PredictionResult:
    arr = np.asarray(probs, dtype=np.float32)
    idx = int(np.argmax(arr))
    return PredictionResult(TRSPD_CLASS_NAMES, arr, idx, TRSPD_CLASS_NAMES[idx], float(arr[idx]), 1.0)


def _make_metrics(
    fwd_deg: float = 0.0,
    rot_deg: float = 0.0,
    l_hike_cm: float = 0.0,
    r_hike_cm: float = 0.0,
) -> BiomechanicalMetrics:
    return BiomechanicalMetrics(
        trunk_forward_lean_deg=fwd_deg,
        trunk_lateral_lean_deg=0.0,
        trunk_rotation_deg=rot_deg,
        left_shoulder_elevation_cm=l_hike_cm,
        right_shoulder_elevation_cm=r_hike_cm,
        left_elbow_flexion_deg=25.0,
        right_elbow_flexion_deg=25.0,
        left_shoulder_elevation_angle_deg=35.0,
        right_shoulder_elevation_angle_deg=35.0,
    )


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_config_validation_rejects_bad_configs(tmp_path: Path) -> None:
    cfg = load_config(_ROOT / "configs" / "default.yaml")
    assert cfg.twin.torque_ref_nm.shoulder == pytest.approx(26.0)
    assert cfg.coach.kinematic_gate_ratio == pytest.approx(0.50)

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_cases = [
        {"coach": {"active_arm": "middle"}},
        {"coach": {"clear_prob_threshold": 0.6, "alert_prob_threshold": 0.4}},
        {"coach": {"kinematic_gate_ratio": -0.1}},
        {"twin": {"ik_min_visibility": 0.8, "ik_full_visibility": 0.7}},
        {"twin": {"ik_occluded_decay": 1.0}},
        {"twin": {"ik_wrist_occluded_decay": 1.2}},
        {"twin": {"torque_ref_nm": {"lumbar": 0.0, "shoulder": 26.0, "elbow": 12.0}}},
    ]
    for idx, payload in enumerate(bad_cases):
        bad_path = _write_yaml(tmp_path / f"bad_{idx}.yaml", payload)
        with pytest.raises(ValueError):
            load_config(bad_path)


def test_coaching_physics_consistent_ood_gating() -> None:
    coach = CoachingEngine(
        prob_ema_alpha=1.0,
        alert_prob_threshold=0.45,
        clear_prob_threshold=0.30,
        min_alert_frames=3,
        thresholds=ThresholdConfig(),
        kinematic_gate_ratio=0.50,
    )
    lean_pred = _make_pred([0.05, 0.02, 0.03, 0.90])
    hike_pred = _make_pred([0.05, 0.88, 0.04, 0.03])

    # Upright 0 deg torso + 90% lean_forward OOD spike -> vetoed every frame
    for _ in range(10):
        st = coach.update(lean_pred, metrics=_make_metrics(fwd_deg=0.0), is_calibrated=True)
        assert st.active_alert == "none"
    assert coach.session_summary()["vetoed_ood_frames"] == 10
    assert coach.session_summary()["alert_counts"]["lean_forward"] == 0

    # Genuine 12 deg forward lean (>= 0.5 * 15 = 7.5 deg) -> fires alert
    for _ in range(3):
        st = coach.update(lean_pred, metrics=_make_metrics(fwd_deg=12.0), is_calibrated=True)
    assert st.active_alert == "lean_forward"

    # Returning upright (0 deg) clears alert immediately despite high softmax
    st_clr = coach.update(lean_pred, metrics=_make_metrics(fwd_deg=0.0), is_calibrated=True)
    assert st_clr.active_alert == "none"

    # Active-arm "right" shoulder hike gating ignores left-only shrug
    coach.set_active_arm("right")
    for _ in range(4):
        st_l = coach.update(
            hike_pred,
            metrics=_make_metrics(l_hike_cm=3.5, r_hike_cm=0.2),
            is_calibrated=True,
        )
        assert st_l.active_alert == "none"

    for _ in range(3):
        st_r = coach.update(
            hike_pred,
            metrics=_make_metrics(l_hike_cm=0.0, r_hike_cm=2.2),
            is_calibrated=True,
        )
    assert st_r.active_alert == "shoulder_elevation"
    assert "right" in st_r.cue_text.lower()


def test_nan_and_inf_sensor_resilience() -> None:
    pts = np.zeros((9, 3), dtype=np.float64)
    pts[IDX_NOSE] = [0.05, 0.0, 0.70]
    pts[IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    pts[IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    pts[IDX_LEFT_SHOULDER] = [0.0, 0.19, 0.48]
    pts[IDX_RIGHT_SHOULDER] = [0.0, -0.19, 0.48]
    pts[IDX_LEFT_ELBOW] = [0.0, 0.19, 0.18]
    pts[IDX_LEFT_WRIST] = [0.0, 0.19, -0.07]
    pts[IDX_RIGHT_ELBOW] = [0.0, -0.19, 0.18]
    pts[IDX_RIGHT_WRIST] = [0.0, -0.19, -0.07]

    bad_pts = pts.copy()
    bad_pts[IDX_LEFT_WRIST] = [np.nan, 0.2, np.inf]
    bad_pts[IDX_RIGHT_ELBOW] = [-np.inf, -0.2, np.nan]
    img = np.full((9, 2), 0.5, dtype=np.float64)
    img[IDX_LEFT_WRIST] = [np.nan, 0.5]
    vis = np.ones(9, dtype=np.float64)
    vis[IDX_LEFT_WRIST] = np.nan

    stab = PoseLandmarkStabilizer()
    stab.update(pts, np.full((9, 2), 0.5), np.ones(9), 0.0)
    w_s, img_s, vis_s = stab.update(bad_pts, img, vis, 0.033)
    assert np.all(np.isfinite(w_s))
    assert np.all(np.isfinite(img_s))
    assert np.all(np.isfinite(vis_s))
    assert vis_s[IDX_LEFT_WRIST] == 0.0
    assert vis_s[IDX_RIGHT_ELBOW] == 0.0

    model, _ = load_upper_body_model()
    solver = DifferentialIKSolver(model)
    ik_direct = solver.solve(bad_pts, visibility=vis)
    assert np.all(np.isfinite(ik_direct.qpos))
    assert np.all(np.isfinite(ik_direct.site_errors_m))
    assert np.isfinite(ik_direct.mean_error_m)

    twin = BiomechanicalTwin()
    ik_res, id_res = twin.step(bad_pts, 0.033, visibility=vis)
    assert np.all(np.isfinite(ik_res.qpos))
    assert np.all(np.isfinite(id_res.qfrc_inverse))
    assert all(np.isfinite(v) for v in id_res.overload_by_region.values())


def test_threaded_camera_capture_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    import cv2

    class _FakeCap:
        def __init__(self, _dev: int) -> None:
            self._open = True
            self._count = 0

        def isOpened(self) -> bool:
            return self._open

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.002)
            self._count += 1
            if self._count > 8:
                return False, None
            return True, np.full((64, 64, 3), self._count, dtype=np.uint8)

        def release(self) -> None:
            self._open = False

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    with ThreadedCameraCapture(device_id=0, width=64, height=64, fps=30) as cap:
        ok, frame, ts = cap.read(timeout_sec=1.0)
        assert ok and frame is not None and frame.shape == (64, 64, 3) and ts >= 0.0
        time.sleep(0.03)
        assert cap.dropped_frames >= 0


def test_hud_renders_all_active_arms_and_paused_state() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pose_frame = UpperBodyPoseFrame(
        timestamp_sec=0.5,
        world_xyz=np.zeros((9, 3), dtype=np.float64),
        image_xy=np.full((9, 2), 0.5, dtype=np.float64),
        visibility=np.ones(9, dtype=np.float64),
        is_reliable=True,
    )
    pred = _make_pred([0.7, 0.1, 0.1, 0.1])
    paused_state = CoachingState(
        smoothed_probs=pred.raw_probs.copy(),
        active_alert="paused",
        severity="warn",
        cue_text="Tracking paused - keep shoulders & active arm in view",
        good_form_ratio=0.95,
        alert_counts={"shoulder_elevation": 0, "trunk_rotation": 0, "lean_forward": 0, "joint_load": 0},
    )
    for arm in ("both", "left", "right"):
        out = draw_coach_hud(
            frame_bgr=frame,
            pose_frame=pose_frame,
            metrics=_make_metrics(),
            thresholds=ThresholdConfig(),
            coaching_state=paused_state,
            prediction=pred,
            twin_overloads={"lumbar": 0.3, "left_shoulder": 0.8, "right_shoulder": 0.4, "left_elbow": 0.2, "right_elbow": 0.1},
            fps=30.0,
            stage_ms={"pose": 15.0, "twin": 0.7, "infer": 0.6},
            calibration_progress=1.0,
            is_calibrated=True,
            active_arm=arm,
        )
        assert out.shape == frame.shape
        assert out.dtype == np.uint8
        assert int(out.sum()) > 0


def _save_dummy_npz(path: Path, n_frames: int = 30) -> Path:
    timestamps = np.arange(n_frames, dtype=np.float64) / 30.0
    world_xyz = np.zeros((n_frames, 9, 3), dtype=np.float64)
    world_xyz[:, IDX_NOSE] = [0.05, 0.0, 0.70]
    world_xyz[:, IDX_LEFT_HIP] = [0.0, 0.11, 0.0]
    world_xyz[:, IDX_RIGHT_HIP] = [0.0, -0.11, 0.0]
    world_xyz[:, IDX_LEFT_SHOULDER] = [0.0, 0.19, 0.48]
    world_xyz[:, IDX_RIGHT_SHOULDER] = [0.0, -0.19, 0.48]
    world_xyz[:, IDX_LEFT_ELBOW] = [0.0, 0.19, 0.18]
    world_xyz[:, IDX_LEFT_WRIST] = [0.0, 0.19, -0.07]
    world_xyz[:, IDX_RIGHT_ELBOW] = [0.0, -0.19, 0.18]
    world_xyz[:, IDX_RIGHT_WRIST] = [0.0, -0.19, -0.07]
    visibility = np.ones((n_frames, 9), dtype=np.float64)
    baseline = CalibrationBaseline(
        neutral_trunk_forward_deg=0.0,
        neutral_trunk_lateral_deg=0.0,
        neutral_shoulder_yaw_deg=0.0,
        neutral_left_shoulder_proj_m=0.48,
        neutral_right_shoulder_proj_m=0.48,
        torso_length_m=0.48,
        left_upper_arm_m=0.30,
        right_upper_arm_m=0.30,
        left_forearm_m=0.25,
        right_forearm_m=0.25,
        shoulder_width_m=0.38,
    )
    np.savez_compressed(
        path,
        timestamps=timestamps,
        world_xyz=world_xyz,
        visibility=visibility,
        metrics=np.zeros((n_frames, 9), dtype=np.float64),
        joint_names=np.asarray(UPPER_BODY_NAMES),
        baseline_json=json.dumps(asdict(baseline)),
    )
    return path


def test_cli_end_to_end_synthetic_replay_and_eval(tmp_path: Path) -> None:
    npz_path = _save_dummy_npz(tmp_path / "session.npz", n_frames=30)

    r_twin_syn = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "run_twin_demo.py"), "--mode", "synthetic", "--no-display", "--max-frames", "30"],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_twin_syn.returncode == 0, r_twin_syn.stderr

    r_twin_rep = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "run_twin_demo.py"), "--mode", "replay", "--input", str(npz_path), "--no-display"],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_twin_rep.returncode == 0, r_twin_rep.stderr

    rob_json = tmp_path / "rob.json"
    rob_md = tmp_path / "rob.md"
    r_eval = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "eval_robustness.py"),
            "--output-json",
            str(rob_json),
            "--output-md",
            str(rob_md),
            "--max-trials",
            "2",
        ],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_eval.returncode == 0, r_eval.stderr
    assert rob_json.is_file() and rob_md.is_file()
    rob_data = json.loads(rob_json.read_text(encoding="utf-8"))
    assert {"camera_angle", "scale", "occlusion_and_swap", "trspd_parity"} <= set(rob_data.keys())

    if not _CKPT.is_file():
        pytest.skip("Trained classifier checkpoint not present locally.")

    prof_path = tmp_path / "profile.json"
    r_coach_syn = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "run_coach.py"),
            "--mode",
            "synthetic",
            "--active-arm",
            "right",
            "--no-display",
            "--save-profile",
            str(prof_path),
        ],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_coach_syn.returncode == 0, r_coach_syn.stderr
    prof_data = json.loads(prof_path.read_text(encoding="utf-8"))
    assert "profiler" in prof_data and "coaching" in prof_data

    r_coach_rep = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "run_coach.py"),
            "--mode",
            "replay",
            "--input",
            str(npz_path),
            "--no-display",
        ],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_coach_rep.returncode == 0, r_coach_rep.stderr
