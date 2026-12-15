"""Extract offline MuJoCo IK + inverse-dynamics physics features across TRSPD."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rehab_coach.config import TwinConfig, load_config
from rehab_coach.data.features import (
    TrialFeatureBundle,
    extract_trial_features,
    save_feature_dataset,
)
from rehab_coach.data.trspd import (
    TRSPD_CLASS_NAMES,
    TRSPDTrialSpec,
    discover_trspd_trials,
    estimate_subject_calibration,
    load_trspd_trial,
)
from rehab_coach.twin.model import JOINT_NAMES

_JNT = {name: i for i, name in enumerate(JOINT_NAMES)}


def _process_subject(
    subject_id: str,
    specs: list[TRSPDTrialSpec],
    twin_cfg: TwinConfig,
) -> list[TrialFeatureBundle]:
    trials = [load_trspd_trial(spec) for spec in specs]
    baseline, anthro, align_rot = estimate_subject_calibration(
        trials, body_mass_kg=twin_cfg.body_mass_kg
    )
    del subject_id
    return [
        extract_trial_features(
            trial=trial,
            anthro=anthro,
            twin_cfg=twin_cfg,
            baseline=baseline,
            align_rot=align_rot,
        )
        for trial in trials
    ]


def _print_audit_report(bundles: list[TrialFeatureBundle], elapsed_s: float) -> None:
    subjects = sorted({b.subject_id for b in bundles})
    n_healthy = sum(1 for s in subjects if s.startswith("H"))
    n_stroke = sum(1 for s in subjects if s.startswith("P"))
    total_frames = sum(int(b.labels.shape[0]) for b in bundles)

    ik_all = np.concatenate([b.ik_error_m for b in bundles]) * 1000.0
    print(
        f"\nExtracted {len(bundles)} trials across {len(subjects)} subjects "
        f"({n_healthy} healthy, {n_stroke} stroke), {total_frames} frames in {elapsed_s:.2f}s"
    )
    print(f"Global IK site error: mean={ik_all.mean():.2f} mm, p95={np.percentile(ik_all, 95):.2f} mm")

    labels_all = np.concatenate([b.labels for b in bundles])
    cohorts_all = np.concatenate([np.full(len(b.labels), b.cohort) for b in bundles])
    qfrc_all = np.concatenate([b.qfrc_inverse for b in bundles], axis=0)

    print("\nClass distribution (healthy vs stroke):")
    for cid, cname in enumerate(TRSPD_CLASS_NAMES):
        mask = labels_all == cid
        h_cnt = int(np.sum(mask & (cohorts_all == "healthy")))
        p_cnt = int(np.sum(mask & (cohorts_all == "stroke")))
        tot = int(np.sum(mask))
        pct = 100.0 * tot / max(total_frames, 1)
        print(f"  [{cid}] {cname:20s}: {tot:6d} ({pct:5.1f}%) | healthy={h_cnt:5d}, stroke={p_cnt:5d}")

    print("\nPhysics sanity check — mean / p95 torque magnitude (N*m) by class:")
    lumb_flex = np.abs(qfrc_all[:, _JNT["lumbar_flexion"]])
    lumb_rot = np.abs(qfrc_all[:, _JNT["lumbar_rotation"]])
    clav_max = np.maximum(
        np.abs(qfrc_all[:, _JNT["left_clavicle_elevation"]]),
        np.abs(qfrc_all[:, _JNT["right_clavicle_elevation"]]),
    )
    for cid, cname in enumerate(TRSPD_CLASS_NAMES):
        mask = labels_all == cid
        if not np.any(mask):
            continue
        print(
            f"  [{cid}] {cname:20s}: "
            f"|lumbar_flex|={lumb_flex[mask].mean():5.1f}/{np.percentile(lumb_flex[mask], 95):5.1f}, "
            f"|lumbar_rot|={lumb_rot[mask].mean():4.1f}/{np.percentile(lumb_rot[mask], 95):4.1f}, "
            f"max|clav_elev|={clav_max[mask].mean():4.1f}/{np.percentile(clav_max[mask], 95):4.1f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MuJoCo IK + inverse-dynamics feature extraction on TRSPD."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/trspd"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/trspd"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel subject worker processes.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional cap on number of subjects (for quick smoke runs).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    specs = discover_trspd_trials(args.raw_dir)
    if not specs:
        raise FileNotFoundError(f"No TRSPD trials found under {args.raw_dir}")

    by_subject: dict[str, list[TRSPDTrialSpec]] = {}
    for spec in specs:
        by_subject.setdefault(spec.subject_id, []).append(spec)

    subjects = sorted(by_subject.keys())
    if args.max_subjects is not None:
        subjects = subjects[: args.max_subjects]

    t0 = time.perf_counter()
    bundles: list[TrialFeatureBundle] = []

    if args.workers <= 1 or len(subjects) == 1:
        for sub in subjects:
            bundles.extend(_process_subject(sub, by_subject[sub], cfg.twin))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(subjects))) as pool:
            futures = {
                pool.submit(_process_subject, sub, by_subject[sub], cfg.twin): sub
                for sub in subjects
            }
            for fut in as_completed(futures):
                bundles.extend(fut.result())

    save_feature_dataset(bundles, args.out_dir)
    elapsed_s = time.perf_counter() - t0
    _print_audit_report(bundles, elapsed_s)
    print(f"\nSaved processed dataset to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
