"""Offline MuJoCo IK and inverse-dynamics feature extraction for TRSPD trials."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rehab_coach.config import TwinConfig
from rehab_coach.data.splits import save_splits_manifest
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES, TRSPDTrial
from rehab_coach.twin.dynamics import (
    compute_batch_inverse_dynamics,
    compute_region_overloads,
)
from rehab_coach.twin.ik import DifferentialIKSolver
from rehab_coach.twin.model import JOINT_NAMES, Anthropometry, load_upper_body_model
from rehab_coach.vision.calibration import CalibrationBaseline
from rehab_coach.vision.landmarks import BiomechanicalMetrics, compute_biomechanical_metrics

BIOMECH_METRIC_NAMES: tuple[str, ...] = (
    "trunk_forward_lean_deg",
    "trunk_lateral_lean_deg",
    "trunk_rotation_deg",
    "left_shoulder_elevation_cm",
    "right_shoulder_elevation_cm",
    "left_elbow_flexion_deg",
    "right_elbow_flexion_deg",
    "left_shoulder_elevation_angle_deg",
    "right_shoulder_elevation_angle_deg",
)

REGION_OVERLOAD_NAMES: tuple[str, ...] = (
    "lumbar",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
)


@dataclass(slots=True)
class TrialFeatureBundle:
    """Extracted kinematic and MuJoCo inverse-dynamics features for one trial."""

    subject_id: str
    cohort: str
    task_name: str
    active_side: str
    timestamps: np.ndarray       # (T,)
    labels: np.ndarray           # (T,)
    world_xyz: np.ndarray        # (T, 9, 3) aligned canonical Z-up meters
    biomech_metrics: np.ndarray  # (T, 9)
    qpos: np.ndarray             # (T, 13)
    qvel: np.ndarray             # (T, 13)
    qacc: np.ndarray             # (T, 13)
    qfrc_inverse: np.ndarray     # (T, 13)
    region_overloads: np.ndarray # (T, 5)
    ik_error_m: np.ndarray       # (T,)


def _metrics_row(m: BiomechanicalMetrics) -> list[float]:
    return [float(getattr(m, field)) for field in BIOMECH_METRIC_NAMES]


def extract_trial_features(
    trial: TRSPDTrial,
    anthro: Anthropometry,
    twin_cfg: TwinConfig | None = None,
    baseline: CalibrationBaseline | None = None,
    align_rot: np.ndarray | None = None,
) -> TrialFeatureBundle:
    """Run MuJoCo Differential IK and batch ``mj_inverse`` over one TRSPD trial."""
    cfg = twin_cfg or TwinConfig()
    model, _ = load_upper_body_model(anthro)
    solver = DifferentialIKSolver(
        model,
        max_iters=cfg.ik_max_iters,
        damping=cfg.ik_damping,
        step_size=cfg.ik_step_size,
        posture_weight=cfg.ik_posture_weight,
        shoulder_rot_weight=cfg.ik_shoulder_rot_weight,
        temporal_weight=cfg.ik_temporal_weight,
    )

    rot = np.eye(3, dtype=np.float64) if align_rot is None else np.asarray(align_rot, dtype=np.float64)
    aligned_xyz = np.einsum("tjk,lk->tjl", trial.world_xyz, rot)

    n_frames = trial.world_xyz.shape[0]
    n_dof = len(JOINT_NAMES)
    qpos_seq = np.zeros((n_frames, n_dof), dtype=np.float64)
    ik_error_m = np.zeros(n_frames, dtype=np.float64)
    biomech = np.zeros((n_frames, len(BIOMECH_METRIC_NAMES)), dtype=np.float64)

    for idx in range(n_frames):
        # Allow extra iterations on frame 0 so warm-start begins converged
        solver.max_iters = max(cfg.ik_max_iters, 40) if idx == 0 else cfg.ik_max_iters
        ik_res = solver.solve(aligned_xyz[idx])
        qpos_seq[idx] = ik_res.qpos
        ik_error_m[idx] = ik_res.mean_error_m
        biomech[idx] = _metrics_row(
            compute_biomechanical_metrics(trial.world_xyz[idx], baseline=baseline)
        )

    qvel_seq, qacc_seq, qfrc_seq = compute_batch_inverse_dynamics(
        model,
        qpos_seq,
        trial.timestamps,
        torque_ref=cfg.torque_ref_nm,
        savgol_window=11,
        savgol_polyorder=3,
        max_qacc_rad_s2=cfg.max_qacc_rad_s2,
    )

    overloads = np.zeros((n_frames, len(REGION_OVERLOAD_NAMES)), dtype=np.float64)
    for idx in range(n_frames):
        ov_dict = compute_region_overloads(qfrc_seq[idx], torque_ref=cfg.torque_ref_nm)
        overloads[idx] = [ov_dict[name] for name in REGION_OVERLOAD_NAMES]

    return TrialFeatureBundle(
        subject_id=trial.spec.subject_id,
        cohort=trial.spec.cohort,
        task_name=trial.spec.task_name,
        active_side=trial.spec.active_side,
        timestamps=trial.timestamps.astype(np.float64),
        labels=trial.labels.astype(np.int64),
        world_xyz=aligned_xyz.astype(np.float32),
        biomech_metrics=biomech.astype(np.float32),
        qpos=qpos_seq.astype(np.float32),
        qvel=qvel_seq.astype(np.float32),
        qacc=qacc_seq.astype(np.float32),
        qfrc_inverse=qfrc_seq.astype(np.float32),
        region_overloads=overloads.astype(np.float32),
        ik_error_m=ik_error_m.astype(np.float32),
    )


def save_trial_bundle(bundle: TrialFeatureBundle, path: str | Path) -> Path:
    """Save one ``TrialFeatureBundle`` to compressed ``.npz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        subject_id=bundle.subject_id,
        cohort=bundle.cohort,
        task_name=bundle.task_name,
        active_side=bundle.active_side,
        timestamps=bundle.timestamps,
        labels=bundle.labels,
        world_xyz=bundle.world_xyz,
        biomech_metrics=bundle.biomech_metrics,
        qpos=bundle.qpos,
        qvel=bundle.qvel,
        qacc=bundle.qacc,
        qfrc_inverse=bundle.qfrc_inverse,
        region_overloads=bundle.region_overloads,
        ik_error_m=bundle.ik_error_m,
    )
    return out_path


def load_trial_bundle(path: str | Path) -> TrialFeatureBundle:
    """Load one ``TrialFeatureBundle`` from ``.npz``."""
    with np.load(path, allow_pickle=False) as z:
        return TrialFeatureBundle(
            subject_id=str(z["subject_id"]),
            cohort=str(z["cohort"]),
            task_name=str(z["task_name"]),
            active_side=str(z["active_side"]),
            timestamps=z["timestamps"],
            labels=z["labels"],
            world_xyz=z["world_xyz"],
            biomech_metrics=z["biomech_metrics"],
            qpos=z["qpos"],
            qvel=z["qvel"],
            qacc=z["qacc"],
            qfrc_inverse=z["qfrc_inverse"],
            region_overloads=z["region_overloads"],
            ik_error_m=z["ik_error_m"],
        )


def save_feature_dataset(
    bundles: list[TrialFeatureBundle],
    out_dir: str | Path,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Persist extracted trial bundles, manifest.json, and subject-disjoint splits.json."""
    root = Path(out_dir)
    trials_dir = root / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    trial_entries: list[dict[str, Any]] = []
    subject_cohorts: dict[str, str] = {}
    class_counts = {name: 0 for name in TRSPD_CLASS_NAMES}
    all_ik_errors: list[np.ndarray] = []

    for bundle in sorted(bundles, key=lambda b: (b.subject_id, b.task_name)):
        fname = f"{bundle.subject_id}__{bundle.task_name}.npz"
        save_trial_bundle(bundle, trials_dir / fname)
        subject_cohorts[bundle.subject_id] = bundle.cohort
        all_ik_errors.append(bundle.ik_error_m)

        u, c = np.unique(bundle.labels, return_counts=True)
        trial_counts = {TRSPD_CLASS_NAMES[int(k)]: int(v) for k, v in zip(u, c)}
        for k, v in trial_counts.items():
            class_counts[k] += v

        trial_entries.append(
            {
                "subject_id": bundle.subject_id,
                "cohort": bundle.cohort,
                "task_name": bundle.task_name,
                "active_side": bundle.active_side,
                "num_frames": int(bundle.labels.shape[0]),
                "mean_ik_error_mm": float(np.mean(bundle.ik_error_m) * 1000.0),
                "class_counts": trial_counts,
                "file": f"trials/{fname}",
            }
        )

    ik_cat = np.concatenate(all_ik_errors) if all_ik_errors else np.zeros(1, dtype=np.float32)
    manifest: dict[str, Any] = {
        "dataset": "TRSPD",
        "num_subjects": len(subject_cohorts),
        "num_trials": len(bundles),
        "total_frames": int(sum(class_counts.values())),
        "class_names": list(TRSPD_CLASS_NAMES),
        "joint_names": list(JOINT_NAMES),
        "biomech_metric_names": list(BIOMECH_METRIC_NAMES),
        "region_overload_names": list(REGION_OVERLOAD_NAMES),
        "class_counts": class_counts,
        "global_mean_ik_error_mm": float(np.mean(ik_cat) * 1000.0),
        "global_p95_ik_error_mm": float(np.percentile(ik_cat, 95) * 1000.0),
        "trials": trial_entries,
    }
    with (root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if len(subject_cohorts) >= n_splits:
        save_splits_manifest(root / "splits.json", subject_cohorts, n_splits=n_splits, seed=seed)

    return manifest


def load_feature_dataset(out_dir: str | Path) -> tuple[dict[str, Any], list[TrialFeatureBundle]]:
    """Load dataset manifest and all persisted ``TrialFeatureBundle`` objects."""
    root = Path(out_dir)
    with (root / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    bundles = [load_trial_bundle(root / entry["file"]) for entry in manifest["trials"]]
    return manifest, bundles
