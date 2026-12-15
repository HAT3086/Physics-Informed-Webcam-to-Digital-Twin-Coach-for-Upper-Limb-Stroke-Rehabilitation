"""Unit tests for TRSPD ingestion, Kinect mapping, subject-disjoint splits, and physics features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rehab_coach.data.features import (
    extract_trial_features,
    load_feature_dataset,
    save_feature_dataset,
)
from rehab_coach.data.splits import (
    make_loso_folds,
    make_stratified_subject_kfolds,
    save_splits_manifest,
    verify_no_subject_leakage,
)
from rehab_coach.data.trspd import (
    KINECT_ELBOW_LEFT,
    KINECT_ELBOW_RIGHT,
    KINECT_HEAD,
    KINECT_HIP_LEFT,
    KINECT_HIP_RIGHT,
    KINECT_NUM_JOINTS,
    KINECT_SHOULDER_LEFT,
    KINECT_SHOULDER_RIGHT,
    KINECT_SPINE_BASE,
    KINECT_SPINE_SHOULDER,
    KINECT_WRIST_LEFT,
    KINECT_WRIST_RIGHT,
    TRSPD_CLASS_NAMES,
    discover_trspd_trials,
    estimate_subject_calibration,
    kinect_to_canonical_upper_body,
    load_trspd_trial,
)
from rehab_coach.twin.model import JOINT_NAMES
from rehab_coach.vision.landmarks import (
    IDX_LEFT_HIP,
    IDX_LEFT_SHOULDER,
    IDX_NOSE,
    IDX_RIGHT_HIP,
    IDX_RIGHT_SHOULDER,
)

_JNT = {name: i for i, name in enumerate(JOINT_NAMES)}


def _make_kinect_frame(lean_forward_rad: float = 0.0) -> np.ndarray:
    """Create one synthetic Kinect v2 (25, 3) skeleton (normalized sh_w=1.0)."""
    pts = np.zeros((KINECT_NUM_JOINTS, 3), dtype=np.float64)
    # Kinect axes: +X_k=subject right, +Y_k=up, +Z_k=away from camera
    pts[KINECT_SPINE_BASE] = [0.0, 0.0, 2.0]
    pts[KINECT_HIP_LEFT] = [-0.22, 0.0, 2.0]
    pts[KINECT_HIP_RIGHT] = [0.22, 0.0, 2.0]

    torso_h = 1.15
    dz = -torso_h * np.sin(lean_forward_rad)
    dy = torso_h * np.cos(lean_forward_rad)

    pts[KINECT_SPINE_SHOULDER] = [0.0, dy, 2.0 + dz]
    pts[KINECT_HEAD] = [0.0, dy + 0.45, 2.0 + dz]
    pts[KINECT_SHOULDER_LEFT] = [-0.50, dy, 2.0 + dz]
    pts[KINECT_SHOULDER_RIGHT] = [0.50, dy, 2.0 + dz]
    pts[KINECT_ELBOW_LEFT] = [-0.55, dy - 0.65, 2.0 + dz]
    pts[KINECT_ELBOW_RIGHT] = [0.55, dy - 0.65, 2.0 + dz]
    pts[KINECT_WRIST_LEFT] = [-0.55, dy - 1.25, 2.0 + dz - 0.15]
    pts[KINECT_WRIST_RIGHT] = [0.55, dy - 1.25, 2.0 + dz - 0.15]
    return pts


def test_kinect_to_canonical_so3_and_anatomical_axes() -> None:
    k_frames = np.stack([_make_kinect_frame(0.0) for _ in range(5)], axis=0)
    can, valid = kinect_to_canonical_upper_body(k_frames, target_shoulder_width_m=None)

    assert can.shape == (5, 9, 3)
    assert np.all(valid)

    # Pelvis midpoint centered at origin
    pelvis_mid = 0.5 * (can[0, IDX_LEFT_HIP] + can[0, IDX_RIGHT_HIP])
    assert np.allclose(pelvis_mid, 0.0, atol=1e-12)

    # Head +Z, Left shoulder +Y, Right shoulder -Y
    assert can[0, IDX_NOSE, 2] > 1.0
    assert can[0, IDX_LEFT_SHOULDER, 1] > 0.4
    assert can[0, IDX_RIGHT_SHOULDER, 1] < -0.4

    # Preserves pairwise Euclidean distance (SO(3))
    d_kinect = np.linalg.norm(k_frames[0, KINECT_HEAD] - k_frames[0, KINECT_SHOULDER_LEFT])
    d_can = np.linalg.norm(can[0, IDX_NOSE] - can[0, IDX_LEFT_SHOULDER])
    assert np.isclose(d_kinect, d_can, atol=1e-12)

    # Scaling to 0.38 m restores metric shoulder width
    can_m, _ = kinect_to_canonical_upper_body(k_frames, target_shoulder_width_m=0.38)
    sh_w = np.linalg.norm(can_m[0, IDX_LEFT_SHOULDER] - can_m[0, IDX_RIGHT_SHOULDER])
    assert np.isclose(sh_w, 0.38, atol=1e-12)

    # Scaling by rigid 4-segment arm sum removes per-frame shoulder-width scale artifacts
    inflated = k_frames.copy()
    inflated[2] *= 2.5
    can_arm, _ = kinect_to_canonical_upper_body(inflated, target_arm_sum_m=1.08)
    assert np.allclose(can_arm[2], can_arm[0], atol=1e-12)

    # Dropped / NaN frames are interpolated cleanly
    corrupted = k_frames.copy()
    corrupted[2] = 0.0
    corrupted[3] = np.nan
    repaired, valid2 = kinect_to_canonical_upper_body(corrupted, target_shoulder_width_m=0.38)
    assert not valid2[2] and not valid2[3]
    assert np.all(np.isfinite(repaired))
    assert np.allclose(repaired[2], repaired[0], atol=1e-6)


def test_discover_and_load_trspd_trial(tmp_path: Path) -> None:
    data_new = tmp_path / "data_new"
    for sub, task, raw_lbls in (
        ("H01", "Rch_Fwr_Bck_L", [1, 1, 2, 2, 1]),
        ("P01", "Rch_Fwr_Bck_LnFwr_R", [1, 4, 4, 4, 1]),
    ):
        tdir = data_new / sub / task
        tdir.mkdir(parents=True)
        seq = np.stack([_make_kinect_frame(0.0) for _ in raw_lbls], axis=0).reshape(-1, 3)
        np.savetxt(tdir / "Joint_Positions.csv", seq, delimiter=",", fmt="%.6f")
        np.savetxt(tdir / "Labels.csv", np.asarray(raw_lbls, dtype=np.int64), delimiter=",", fmt="%d")

    specs = discover_trspd_trials(tmp_path)
    assert len(specs) == 2
    assert specs[0].subject_id == "H01" and specs[0].cohort == "healthy" and specs[0].active_side == "left"
    assert specs[1].subject_id == "P01" and specs[1].cohort == "stroke" and specs[1].active_side == "right"

    trial = load_trspd_trial(specs[1], fps=30.0)
    assert trial.world_xyz.shape == (5, 9, 3)
    assert np.array_equal(trial.labels, np.array([0, 3, 3, 3, 0]))
    assert TRSPD_CLASS_NAMES[3] == "lean_forward"
    assert np.isclose(trial.timestamps[-1], 4.0 / 30.0)


def test_subject_disjoint_kfolds_and_loso(tmp_path: Path) -> None:
    cohorts = {f"H{i:02d}": "healthy" for i in range(1, 11)}
    cohorts.update({f"P{i:02d}": "stroke" for i in range(1, 10)})

    folds_a = make_stratified_subject_kfolds(cohorts, n_splits=5, seed=42)
    folds_b = make_stratified_subject_kfolds(cohorts, n_splits=5, seed=42)
    verify_no_subject_leakage(folds_a)
    assert folds_a == folds_b
    for fold in folds_a:
        assert any(s.startswith("H") for s in fold.val_subjects)
        assert any(s.startswith("P") for s in fold.val_subjects)

    loso = make_loso_folds(list(cohorts.keys()))
    assert len(loso) == 19
    verify_no_subject_leakage(loso)

    manifest_path = tmp_path / "splits.json"
    manifest = save_splits_manifest(manifest_path, cohorts, n_splits=5, seed=42)
    assert manifest_path.is_file()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(loaded["loso_stroke"]) == 9
    assert len(loaded["loso_healthy"]) == 10
    assert len(manifest["group_kfold_5"]) == 5


def test_extract_trial_features_and_roundtrip(tmp_path: Path) -> None:
    data_new = tmp_path / "raw" / "data_new"
    n_frames = 25
    trials_spec = [
        ("Rch_Fwr_Bck_R", 0.0, 1),
        ("Rch_Fwr_Bck_LnFwr_R", np.radians(25.0), 4),
    ]
    for task, lean_rad, raw_code in trials_spec:
        tdir = data_new / "H01" / task
        tdir.mkdir(parents=True)
        seq = np.stack([_make_kinect_frame(lean_rad) for _ in range(n_frames)], axis=0).reshape(-1, 3)
        np.savetxt(tdir / "Joint_Positions.csv", seq, delimiter=",", fmt="%.6f")
        np.savetxt(tdir / "Labels.csv", np.full(n_frames, raw_code, dtype=np.int64), delimiter=",", fmt="%d")

    specs = discover_trspd_trials(tmp_path / "raw")
    trials = [load_trspd_trial(s) for s in specs]
    # Calibrate on upright trial only to mimic clean baseline
    baseline, anthro, align_rot = estimate_subject_calibration([trials[0]])

    bundles = [
        extract_trial_features(t, anthro=anthro, baseline=baseline, align_rot=align_rot)
        for t in trials
    ]
    for b in bundles:
        assert b.world_xyz.shape == (n_frames, 9, 3)
        assert b.biomech_metrics.shape == (n_frames, 9)
        assert b.qpos.shape == (n_frames, 13)
        assert b.qvel.shape == (n_frames, 13)
        assert b.qacc.shape == (n_frames, 13)
        assert b.qfrc_inverse.shape == (n_frames, 13)
        assert b.region_overloads.shape == (n_frames, 5)
        assert np.all(np.isfinite(b.qfrc_inverse))
        assert float(np.mean(b.ik_error_m)) < 0.02

    # Leaned trial should exhibit substantially higher |lumbar_flexion| torque than upright trial
    upright_lumb = float(np.mean(np.abs(bundles[0].qfrc_inverse[:, _JNT["lumbar_flexion"]])))
    leaned_lumb = float(np.mean(np.abs(bundles[1].qfrc_inverse[:, _JNT["lumbar_flexion"]])))
    assert leaned_lumb > upright_lumb + 15.0

    # Roundtrip persistence
    out_dir = tmp_path / "processed"
    manifest = save_feature_dataset(bundles, out_dir, n_splits=2)
    assert manifest["num_trials"] == 2
    assert manifest["total_frames"] == 2 * n_frames

    loaded_manifest, loaded_bundles = load_feature_dataset(out_dir)
    assert loaded_manifest["total_frames"] == 2 * n_frames
    assert len(loaded_bundles) == 2
    assert np.allclose(loaded_bundles[1].qfrc_inverse, bundles[1].qfrc_inverse, atol=1e-5)
