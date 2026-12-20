"""Train and evaluate a single TCN or Transformer configuration on TRSPD."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rehab_coach.config import load_config
from rehab_coach.data.features import load_feature_dataset
from rehab_coach.data.splits import CVFold
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import FEATURE_SETS
from rehab_coach.models.trainer import (
    MODEL_TYPES,
    fit_model,
    run_cross_validation,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single temporal compensation classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/trspd"))
    parser.add_argument("--model", choices=MODEL_TYPES, required=True)
    parser.add_argument("--features", choices=FEATURE_SETS, required=True)
    parser.add_argument(
        "--split",
        choices=("group_kfold_5", "loso_all"),
        default="group_kfold_5",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument("--export-checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app_cfg = load_config(args.config)
    train_cfg = app_cfg.train if args.epochs is None else replace(app_cfg.train, epochs=args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, bundles = load_feature_dataset(args.processed_dir)
    with (args.processed_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits_data = json.load(f)
    folds = [CVFold(**entry) for entry in splits_data[args.split]]

    print(
        f"Training model={args.model} features={args.features} split={args.split} "
        f"epochs={train_cfg.epochs} device={device}"
    )
    res = run_cross_validation(
        bundles=bundles,
        folds=folds,
        model_type=args.model,
        feature_set=args.features,
        cfg=train_cfg,
        device=device,
    )

    print(
        f"\nOOF All (N={res.oof_all['num_samples']}): "
        f"Macro-F1={res.oof_all['macro_f1']:.4f} "
        f"(fold {res.fold_macro_f1_mean:.4f}±{res.fold_macro_f1_std:.4f}) | "
        f"Macro-AUROC={res.oof_all['macro_auroc']:.4f} | "
        f"Any-Comp AUROC={res.oof_all['any_comp_auroc']:.4f}"
    )
    if res.oof_stroke:
        print(
            f"OOF Stroke (N={res.oof_stroke['num_samples']}): "
            f"Macro-F1={res.oof_stroke['macro_f1']:.4f} | "
            f"Any-Comp AUROC={res.oof_stroke['any_comp_auroc']:.4f}"
        )
    print(f"Params: {res.num_params:,} | Train time: {res.total_train_time_s:.1f}s")
    if res.gpu_latency_ms is not None:
        print(
            f"GPU latency (B=1): mean={res.gpu_latency_ms['mean_ms']:.3f} ms, "
            f"p95={res.gpu_latency_ms['p95_ms']:.3f} ms"
        )
    print(
        f"CPU latency (B=1): mean={res.cpu_latency_ms['mean_ms']:.3f} ms, "
        f"p95={res.cpu_latency_ms['p95_ms']:.3f} ms"
    )

    if args.export_checkpoint is not None:
        full_model, full_scaler, _, _ = fit_model(
            train_bundles=bundles,
            model_type=args.model,
            feature_set=args.features,
            cfg=train_cfg,
            device=device,
            num_classes=len(TRSPD_CLASS_NAMES),
        )
        save_checkpoint(
            path=args.export_checkpoint,
            model=full_model,
            standardizer=full_scaler,
            model_type=args.model,
            feature_set=args.features,
            window_size=train_cfg.window_size,
            hidden_dim=train_cfg.hidden_dim,
            dropout=train_cfg.dropout,
            metadata={"oof_macro_f1": res.oof_all["macro_f1"], "split": args.split},
        )
        print(f"Exported full-dataset checkpoint to {args.export_checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
