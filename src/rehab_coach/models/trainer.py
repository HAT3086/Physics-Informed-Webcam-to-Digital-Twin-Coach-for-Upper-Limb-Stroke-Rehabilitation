"""Training loop, subject-disjoint cross-validation, latency benchmarking, and checkpointing."""

from __future__ import annotations

import contextlib
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from rehab_coach.config import TrainConfig
from rehab_coach.data.features import TrialFeatureBundle
from rehab_coach.data.splits import CVFold, verify_no_subject_leakage
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import (
    CausalWindowDataset,
    FeatureStandardizer,
    compute_class_weights,
    feature_dim,
)
from rehab_coach.models.metrics import evaluate_predictions
from rehab_coach.models.tcn import TemporalConvNet
from rehab_coach.models.transformer import TemporalTransformer

MODEL_TYPES: tuple[str, ...] = ("tcn", "transformer")


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    model_type: str,
    in_dim: int,
    num_classes: int = 4,
    hidden_dim: int = 64,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate a TCN or lightweight Temporal Transformer."""
    if model_type == "tcn":
        return TemporalConvNet(
            in_dim=in_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_blocks=4,
            kernel_size=3,
            dropout=dropout,
        )
    if model_type == "transformer":
        return TemporalTransformer(
            in_dim=in_dim,
            num_classes=num_classes,
            d_model=hidden_dim,
            nhead=4,
            num_layers=2,
            dim_feedforward=2 * hidden_dim,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model_type '{model_type}'; expected one of {MODEL_TYPES}.")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@dataclass(slots=True)
class FoldResult:
    fold_id: int
    train_subjects: list[str]
    val_subjects: list[str]
    val_probs: np.ndarray
    val_labels: np.ndarray
    val_cohorts: np.ndarray
    metrics: dict[str, Any]
    train_time_s: float
    final_train_loss: float
    model: nn.Module
    standardizer: FeatureStandardizer


@dataclass(slots=True)
class CVResult:
    model_type: str
    feature_set: str
    in_dim: int
    num_params: int
    fold_results: list[FoldResult]
    oof_all: dict[str, Any]
    oof_healthy: dict[str, Any]
    oof_stroke: dict[str, Any]
    fold_macro_f1_mean: float
    fold_macro_f1_std: float
    fold_macro_auroc_mean: float
    fold_macro_auroc_std: float
    fold_any_comp_auroc_mean: float
    fold_any_comp_auroc_std: float
    gpu_latency_ms: dict[str, float] | None
    cpu_latency_ms: dict[str, float]
    total_train_time_s: float


@torch.inference_mode()
def predict_probs(
    model: nn.Module,
    dataset: CausalWindowDataset,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference and return ``(N, num_classes)`` softmax probabilities."""
    model.eval()
    eval_bs = max(batch_size, 1024)
    batcher = dataset.to_batcher(device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    chunks: list[np.ndarray] = []
    for xb, _ in batcher.iter_batches(batch_size=eval_bs, shuffle=False):
        with amp_ctx:
            logits = model(xb)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        chunks.append(probs)
    if not chunks:
        return np.zeros((0, len(TRSPD_CLASS_NAMES)), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def fit_model(
    train_bundles: list[TrialFeatureBundle],
    model_type: str,
    feature_set: str,
    cfg: TrainConfig,
    device: torch.device,
    num_classes: int = 4,
    seed: int | None = None,
) -> tuple[nn.Module, FeatureStandardizer, float, float]:
    """Fit a standardizer and train one model strictly on ``train_bundles``."""
    seed_everything(cfg.seed if seed is None else seed)
    standardizer = FeatureStandardizer.fit(train_bundles, feature_set)
    train_ds = CausalWindowDataset(
        train_bundles,
        feature_set=feature_set,
        standardizer=standardizer,
        window_size=cfg.window_size,
        stride=cfg.train_stride,
    )
    train_batcher = train_ds.to_batcher(device)

    in_dim = feature_dim(feature_set)
    model = build_model(
        model_type=model_type,
        in_dim=in_dim,
        num_classes=num_classes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)

    class_weights = compute_class_weights(
        train_ds.labels_array,
        num_classes=num_classes,
        power=cfg.class_weight_power,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    t0 = time.perf_counter()
    final_loss = 0.0
    for _epoch in range(cfg.epochs):
        model.train()
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        n_items = 0
        for xb, yb in train_batcher.iter_batches(batch_size=cfg.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bs = int(yb.size(0))
            running_loss += loss.detach().float() * bs
            n_items += bs
        scheduler.step()
        final_loss = float(running_loss.item()) / max(n_items, 1)

    train_time_s = time.perf_counter() - t0
    return model, standardizer, train_time_s, final_loss


def train_single_fold(
    train_bundles: list[TrialFeatureBundle],
    val_bundles: list[TrialFeatureBundle],
    model_type: str,
    feature_set: str,
    cfg: TrainConfig,
    device: torch.device,
    fold_id: int = 0,
    class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
    seed: int | None = None,
) -> FoldResult:
    """Train on ``train_bundles`` and evaluate the final cosine-annealed model on ``val_bundles``."""
    model, standardizer, train_time_s, final_loss = fit_model(
        train_bundles=train_bundles,
        model_type=model_type,
        feature_set=feature_set,
        cfg=cfg,
        device=device,
        num_classes=len(class_names),
        seed=seed,
    )

    val_ds = CausalWindowDataset(
        val_bundles,
        feature_set=feature_set,
        standardizer=standardizer,
        window_size=cfg.window_size,
        stride=cfg.eval_stride,
    )
    val_probs = predict_probs(model, val_ds, batch_size=max(cfg.batch_size * 2, 256), device=device)
    val_labels = val_ds.labels_array
    val_cohorts = np.asarray(val_ds.cohorts)
    metrics = evaluate_predictions(val_labels, val_probs, class_names=class_names)

    return FoldResult(
        fold_id=fold_id,
        train_subjects=sorted({b.subject_id for b in train_bundles}),
        val_subjects=sorted({b.subject_id for b in val_bundles}),
        val_probs=val_probs,
        val_labels=val_labels,
        val_cohorts=val_cohorts,
        metrics=metrics,
        train_time_s=train_time_s,
        final_train_loss=final_loss,
        model=model,
        standardizer=standardizer,
    )


@torch.inference_mode()
def benchmark_inference_latency(
    model: nn.Module,
    window_size: int,
    in_dim: int,
    device: torch.device,
    n_warmup: int = 30,
    n_iters: int = 200,
) -> dict[str, float]:
    """Measure single-window ``(1, W, D)`` forward-pass latency in milliseconds."""
    model_eval = model.to(device).eval()
    dummy = torch.randn(1, window_size, in_dim, device=device, dtype=torch.float32)

    for _ in range(n_warmup):
        _ = model_eval(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = model_eval(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    standardizer: FeatureStandardizer,
    model_type: str,
    feature_set: str,
    window_size: int,
    hidden_dim: int,
    dropout: float,
    class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights, feature scaler, and architecture metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": model_type,
        "feature_set": feature_set,
        "in_dim": int(feature_dim(feature_set)),
        "window_size": int(window_size),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "standardizer_mean": standardizer.mean.tolist(),
        "standardizer_std": standardizer.std.tolist(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, FeatureStandardizer, dict[str, Any]]:
    """Restore trained model, ``FeatureStandardizer``, and metadata safely."""
    dev = torch.device(device)
    payload = torch.load(path, map_location=dev, weights_only=True)
    model = build_model(
        model_type=str(payload["model_type"]),
        in_dim=int(payload["in_dim"]),
        num_classes=int(payload["num_classes"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    standardizer = FeatureStandardizer(
        mean=np.asarray(payload["standardizer_mean"], dtype=np.float32),
        std=np.asarray(payload["standardizer_std"], dtype=np.float32),
    )
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, standardizer, meta


def _safe_mean_std(vals: list[float]) -> tuple[float, float]:
    finite = [v for v in vals if np.isfinite(v)]
    if not finite:
        return float("nan"), float("nan")
    return float(np.mean(finite)), float(np.std(finite))


def run_cross_validation(
    bundles: list[TrialFeatureBundle],
    folds: list[CVFold],
    model_type: str,
    feature_set: str,
    cfg: TrainConfig,
    device: torch.device,
    class_names: tuple[str, ...] = TRSPD_CLASS_NAMES,
) -> CVResult:
    """Run subject-disjoint cross-validation and pool out-of-fold metrics by cohort."""
    verify_no_subject_leakage(folds)

    fold_results: list[FoldResult] = []
    for fold in folds:
        train_set = set(fold.train_subjects)
        val_set = set(fold.val_subjects)
        train_b = [b for b in bundles if b.subject_id in train_set]
        val_b = [b for b in bundles if b.subject_id in val_set]

        res = train_single_fold(
            train_bundles=train_b,
            val_bundles=val_b,
            model_type=model_type,
            feature_set=feature_set,
            cfg=cfg,
            device=device,
            fold_id=fold.fold_id,
            class_names=class_names,
            seed=cfg.seed + fold.fold_id,
        )
        fold_results.append(res)

    all_probs = np.concatenate([f.val_probs for f in fold_results], axis=0)
    all_labels = np.concatenate([f.val_labels for f in fold_results], axis=0)
    all_cohorts = np.concatenate([f.val_cohorts for f in fold_results], axis=0)

    oof_all = evaluate_predictions(all_labels, all_probs, class_names=class_names)
    healthy_mask = all_cohorts == "healthy"
    stroke_mask = all_cohorts == "stroke"
    oof_healthy = (
        evaluate_predictions(all_labels[healthy_mask], all_probs[healthy_mask], class_names=class_names)
        if np.any(healthy_mask)
        else {}
    )
    oof_stroke = (
        evaluate_predictions(all_labels[stroke_mask], all_probs[stroke_mask], class_names=class_names)
        if np.any(stroke_mask)
        else {}
    )

    f1_mean, f1_std = _safe_mean_std([f.metrics["macro_f1"] for f in fold_results])
    auc_mean, auc_std = _safe_mean_std([f.metrics["macro_auroc"] for f in fold_results])
    any_mean, any_std = _safe_mean_std([f.metrics["any_comp_auroc"] for f in fold_results])

    sample_model = fold_results[-1].model
    in_dim = feature_dim(feature_set)
    n_params = count_parameters(sample_model)
    gpu_lat = (
        benchmark_inference_latency(sample_model, cfg.window_size, in_dim, torch.device("cuda"))
        if torch.cuda.is_available()
        else None
    )
    cpu_lat = benchmark_inference_latency(sample_model, cfg.window_size, in_dim, torch.device("cpu"))

    return CVResult(
        model_type=model_type,
        feature_set=feature_set,
        in_dim=in_dim,
        num_params=n_params,
        fold_results=fold_results,
        oof_all=oof_all,
        oof_healthy=oof_healthy,
        oof_stroke=oof_stroke,
        fold_macro_f1_mean=f1_mean,
        fold_macro_f1_std=f1_std,
        fold_macro_auroc_mean=auc_mean,
        fold_macro_auroc_std=auc_std,
        fold_any_comp_auroc_mean=any_mean,
        fold_any_comp_auroc_std=any_std,
        gpu_latency_ms=gpu_lat,
        cpu_latency_ms=cpu_lat,
        total_train_time_s=float(sum(f.train_time_s for f in fold_results)),
    )
