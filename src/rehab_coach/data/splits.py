"""Subject-disjoint cross-validation split generators and leakage verification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True, frozen=True)
class CVFold:
    """One subject-disjoint train/validation split."""

    fold_id: int
    train_subjects: list[str]
    val_subjects: list[str]


def make_stratified_subject_kfolds(
    subject_cohorts: dict[str, str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[CVFold]:
    """Partition subjects into ``n_splits`` stratified folds with zero subject overlap."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if len(subject_cohorts) < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} folds from only {len(subject_cohorts)} subjects."
        )

    rng = np.random.default_rng(seed)
    by_cohort: dict[str, list[str]] = {}
    for sub_id in sorted(subject_cohorts.keys()):
        by_cohort.setdefault(subject_cohorts[sub_id], []).append(sub_id)

    fold_buckets: list[list[str]] = [[] for _ in range(n_splits)]
    offset = 0
    for cohort in sorted(by_cohort.keys()):
        subs = list(by_cohort[cohort])
        rng.shuffle(subs)
        for idx, sub_id in enumerate(subs):
            fold_buckets[(offset + idx) % n_splits].append(sub_id)
        offset = (offset + len(subs)) % n_splits

    all_subjects = sorted(subject_cohorts.keys())
    folds: list[CVFold] = []
    for fid in range(n_splits):
        val_subs = sorted(fold_buckets[fid])
        val_set = set(val_subs)
        train_subs = [s for s in all_subjects if s not in val_set]
        folds.append(CVFold(fold_id=fid, train_subjects=train_subs, val_subjects=val_subs))

    verify_no_subject_leakage(folds)
    return folds


def make_loso_folds(subject_ids: list[str]) -> list[CVFold]:
    """Build Leave-One-Subject-Out (LOSO) folds over ``subject_ids``."""
    ordered = sorted(set(subject_ids))
    if len(ordered) < 2:
        raise ValueError("Need at least 2 unique subjects for LOSO.")

    folds = [
        CVFold(
            fold_id=idx,
            train_subjects=[s for s in ordered if s != val_sub],
            val_subjects=[val_sub],
        )
        for idx, val_sub in enumerate(ordered)
    ]
    verify_no_subject_leakage(folds)
    return folds


def verify_no_subject_leakage(folds: list[CVFold]) -> None:
    """Verify strict train/val subject disjointness and complete validation coverage."""
    if not folds:
        raise ValueError("Fold list is empty.")

    all_val: list[str] = []
    expected_union = set(folds[0].train_subjects) | set(folds[0].val_subjects)
    for fold in folds:
        train_set = set(fold.train_subjects)
        val_set = set(fold.val_subjects)
        overlap = train_set & val_set
        if overlap:
            raise AssertionError(f"Fold {fold.fold_id} has subject leakage: {sorted(overlap)}")
        if not val_set:
            raise AssertionError(f"Fold {fold.fold_id} has an empty validation set.")
        if (train_set | val_set) != expected_union:
            raise AssertionError(f"Fold {fold.fold_id} does not cover the full subject set.")
        all_val.extend(fold.val_subjects)

    if len(all_val) != len(expected_union) or set(all_val) != expected_union:
        raise AssertionError("Validation splits do not partition subjects cleanly once each.")


def save_splits_manifest(
    path: str | Path,
    subject_cohorts: dict[str, str],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate and persist GroupKFold + LOSO split manifests to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_subs = sorted(subject_cohorts.keys())
    stroke_subs = [s for s in all_subs if subject_cohorts[s] == "stroke"]
    healthy_subs = [s for s in all_subs if subject_cohorts[s] == "healthy"]

    manifest: dict[str, Any] = {
        "seed": seed,
        "subjects": {s: subject_cohorts[s] for s in all_subs},
        f"group_kfold_{n_splits}": [
            asdict(f) for f in make_stratified_subject_kfolds(subject_cohorts, n_splits=n_splits, seed=seed)
        ],
        "loso_all": [asdict(f) for f in make_loso_folds(all_subs)],
    }
    if len(stroke_subs) >= 2:
        manifest["loso_stroke"] = [asdict(f) for f in make_loso_folds(stroke_subs)]
    if len(healthy_subs) >= 2:
        manifest["loso_healthy"] = [asdict(f) for f in make_loso_folds(healthy_subs)]

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
