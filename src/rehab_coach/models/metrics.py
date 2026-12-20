"""Exact zero-dependency clinical evaluation metrics (NumPy + SciPy)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import rankdata

from rehab_coach.data.trspd import TRSPD_CLASS_NAMES


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
) -> np.ndarray:
    """Compute ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    return cm


def binary_roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Wilcoxon-Mann-Whitney ROC-AUC with average ranks for ties."""
    y_bin = np.asarray(y_true_bin, dtype=np.int64).reshape(-1)
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    pos_mask = y_bin == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_bin.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
) -> dict[str, Any]:
    """Compute multi-class and binary compensation-screening evaluation metrics."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    num_classes = len(class_names)
    if pr.shape != (yt.size, num_classes):
        raise ValueError(f"Expected probs shape ({yt.size}, {num_classes}), got {pr.shape}.")

    yp = np.argmax(pr, axis=1)
    cm = confusion_matrix(yt, yp, num_classes=num_classes)
    accuracy = _safe_div(float(np.trace(cm)), float(yt.size))

    per_class: dict[str, dict[str, float | int]] = {}
    f1s_present: list[float] = []
    f1_weighted_sum = 0.0
    aurocs_present: list[float] = []

    for c, name in enumerate(class_names):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * prec * rec, prec + rec)
        auroc = binary_roc_auc((yt == c).astype(np.int64), pr[:, c])

        per_class[name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
            "ovr_auroc": auroc,
        }
        if support > 0:
            f1s_present.append(f1)
            f1_weighted_sum += f1 * support
        if np.isfinite(auroc):
            aurocs_present.append(auroc)

    macro_f1 = float(np.mean(f1s_present)) if f1s_present else 0.0
    weighted_f1 = _safe_div(f1_weighted_sum, float(yt.size))
    macro_auroc = float(np.mean(aurocs_present)) if aurocs_present else float("nan")

    # Binary screening metric: any compensatory movement (class > 0) vs no_compensation (0)
    y_any = (yt > 0).astype(np.int64)
    p_any = np.clip(1.0 - pr[:, 0], 0.0, 1.0)
    y_any_pred = (yp > 0).astype(np.int64)
    tp_any = float(np.sum((y_any == 1) & (y_any_pred == 1)))
    fp_any = float(np.sum((y_any == 0) & (y_any_pred == 1)))
    fn_any = float(np.sum((y_any == 1) & (y_any_pred == 0)))
    any_prec = _safe_div(tp_any, tp_any + fp_any)
    any_rec = _safe_div(tp_any, tp_any + fn_any)
    any_comp_f1 = _safe_div(2.0 * any_prec * any_rec, any_prec + any_rec)
    any_comp_auroc = binary_roc_auc(y_any, p_any)

    return {
        "num_samples": int(yt.size),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_auroc": macro_auroc,
        "any_comp_f1": any_comp_f1,
        "any_comp_auroc": any_comp_auroc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
