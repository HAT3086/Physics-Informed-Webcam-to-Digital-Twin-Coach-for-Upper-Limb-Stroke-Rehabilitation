"""Run the full 2-model x 3-feature-set physics-informed ablation benchmark on TRSPD."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from rehab_coach.config import load_config
from rehab_coach.data.features import load_feature_dataset
from rehab_coach.data.splits import CVFold
from rehab_coach.data.trspd import TRSPD_CLASS_NAMES
from rehab_coach.models.dataset import FEATURE_SETS
from rehab_coach.models.trainer import (
    MODEL_TYPES,
    CVResult,
    fit_model,
    run_cross_validation,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 2x3 physics-informed ablation on TRSPD.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/trspd"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument(
        "--split",
        choices=("group_kfold_5", "loso_all"),
        default="group_kfold_5",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument(
        "--export-best",
        type=Path,
        default=Path("models/rehab_classifier_best.pth"),
        help="Path to export the best full-dataset checkpoint for Week-5 live inference.",
    )
    return parser.parse_args()


def _serialize_cv(res: CVResult) -> dict[str, Any]:
    return {
        "model_type": res.model_type,
        "feature_set": res.feature_set,
        "in_dim": res.in_dim,
        "num_params": res.num_params,
        "fold_macro_f1_mean": res.fold_macro_f1_mean,
        "fold_macro_f1_std": res.fold_macro_f1_std,
        "fold_macro_auroc_mean": res.fold_macro_auroc_mean,
        "fold_macro_auroc_std": res.fold_macro_auroc_std,
        "fold_any_comp_auroc_mean": res.fold_any_comp_auroc_mean,
        "fold_any_comp_auroc_std": res.fold_any_comp_auroc_std,
        "oof_all": res.oof_all,
        "oof_healthy": res.oof_healthy,
        "oof_stroke": res.oof_stroke,
        "gpu_latency_ms": res.gpu_latency_ms,
        "cpu_latency_ms": res.cpu_latency_ms,
        "total_train_time_s": res.total_train_time_s,
        "folds": [
            {
                "fold_id": f.fold_id,
                "val_subjects": f.val_subjects,
                "macro_f1": f.metrics["macro_f1"],
                "macro_auroc": f.metrics["macro_auroc"],
                "any_comp_auroc": f.metrics["any_comp_auroc"],
                "final_train_loss": f.final_train_loss,
                "train_time_s": f.train_time_s,
            }
            for f in res.fold_results
        ],
    }


def _fmt_cm_md(title: str, cm: list[list[int]]) -> list[str]:
    header = "| True \\ Pred | " + " | ".join(TRSPD_CLASS_NAMES) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in TRSPD_CLASS_NAMES) + " |"
    lines = [f"### {title}", "", header, sep]
    for r_idx, row in enumerate(cm):
        lines.append(f"| **{TRSPD_CLASS_NAMES[r_idx]}** | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    return lines


def _build_markdown_summary(
    results: list[CVResult],
    split_name: str,
    epochs: int,
    device: torch.device,
) -> str:
    lines = [
        "# Week 4 Ablation Summary — TRSPD Compensation Detection",
        "",
        f"- **Split:** `{split_name}` (subject-disjoint, zero leakage)",
        f"- **Epochs:** `{epochs}` · **Device:** `{device}`",
        "",
        "## Main 2 × 3 Ablation Table",
        "",
        "| Model | Feature Set | Dim | Params | OOF Macro-F1 | Fold Macro-F1 (Mean±Std) | OOF Macro-AUROC | Stroke Any-Comp AUROC | GPU Lat (ms) | CPU Lat (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        gpu_s = f"{r.gpu_latency_ms['mean_ms']:.2f}" if r.gpu_latency_ms else "—"
        stroke_auc = r.oof_stroke.get("any_comp_auroc", float("nan"))
        lines.append(
            f"| `{r.model_type}` | `{r.feature_set}` | {r.in_dim} | {r.num_params:,} | "
            f"{r.oof_all['macro_f1']:.4f} | {r.fold_macro_f1_mean:.4f} ± {r.fold_macro_f1_std:.4f} | "
            f"{r.oof_all['macro_auroc']:.4f} | {stroke_auc:.4f} | "
            f"{gpu_s} | {r.cpu_latency_ms['mean_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class F1 Breakdown (All-Subjects OOF)",
            "",
            "| Model | Feature Set | " + " | ".join(TRSPD_CLASS_NAMES) + " |",
            "| :--- | :--- | " + " | ".join(":---:" for _ in TRSPD_CLASS_NAMES) + " |",
        ]
    )
    for r in results:
        pc = r.oof_all["per_class"]
        vals = " | ".join(f"{pc[c]['f1']:.4f}" for c in TRSPD_CLASS_NAMES)
        lines.append(f"| `{r.model_type}` | `{r.feature_set}` | {vals} |")

    lines.append("")
    for m_type in MODEL_TYPES:
        subset = [r for r in results if r.model_type == m_type]
        if subset:
            best_m = max(subset, key=lambda r: r.oof_all["macro_f1"])
            lines.extend(
                _fmt_cm_md(
                    f"Best {m_type.upper()} Confusion Matrix (`{best_m.feature_set}`)",
                    best_m.oof_all["confusion_matrix"],
                )
            )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    app_cfg = load_config(args.config)
    train_cfg = app_cfg.train if args.epochs is None else replace(app_cfg.train, epochs=args.epochs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, bundles = load_feature_dataset(args.processed_dir)
    with (args.processed_dir / "splits.json").open("r", encoding="utf-8") as f:
        splits_data = json.load(f)
    folds = [CVFold(**entry) for entry in splits_data[args.split]]

    results: list[CVResult] = []
    print(f"Running 2x3 ablation on {args.split} ({len(folds)} folds, {train_cfg.epochs} epochs, {device})")
    for model_type in MODEL_TYPES:
        for feature_set in FEATURE_SETS:
            print(f"\n>>> [{model_type}] + [{feature_set}] ...")
            res = run_cross_validation(
                bundles=bundles,
                folds=folds,
                model_type=model_type,
                feature_set=feature_set,
                cfg=train_cfg,
                device=device,
            )
            results.append(res)
            gpu_s = f"{res.gpu_latency_ms['mean_ms']:.2f}ms" if res.gpu_latency_ms else "n/a"
            print(
                f"    OOF Macro-F1={res.oof_all['macro_f1']:.4f} "
                f"({res.fold_macro_f1_mean:.4f}±{res.fold_macro_f1_std:.4f}) | "
                f"Macro-AUROC={res.oof_all['macro_auroc']:.4f} | "
                f"Stroke Any-Comp AUROC={res.oof_stroke.get('any_comp_auroc', float('nan')):.4f} | "
                f"GPU={gpu_s}, CPU={res.cpu_latency_ms['mean_ms']:.2f}ms | "
                f"time={res.total_train_time_s:.1f}s"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "week4_ablation_results.json"
    md_path = args.out_dir / "week4_ablation_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "epochs": train_cfg.epochs,
                "window_size": train_cfg.window_size,
                "device": str(device),
                "runs": [_serialize_cv(r) for r in results],
            },
            f,
            indent=2,
        )

    md_text = _build_markdown_summary(results, args.split, train_cfg.epochs, device)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\nSaved ablation results to {json_path} and {md_path}")

    best = max(results, key=lambda r: r.oof_all["macro_f1"])
    print(
        f"\nBest configuration: {best.model_type} + {best.feature_set} "
        f"(OOF Macro-F1={best.oof_all['macro_f1']:.4f}, Macro-AUROC={best.oof_all['macro_auroc']:.4f})"
    )

    if args.export_best is not None:
        full_model, full_scaler, t_full, _ = fit_model(
            train_bundles=bundles,
            model_type=best.model_type,
            feature_set=best.feature_set,
            cfg=train_cfg,
            device=device,
            num_classes=len(TRSPD_CLASS_NAMES),
        )
        save_checkpoint(
            path=args.export_best,
            model=full_model,
            standardizer=full_scaler,
            model_type=best.model_type,
            feature_set=best.feature_set,
            window_size=train_cfg.window_size,
            hidden_dim=train_cfg.hidden_dim,
            dropout=train_cfg.dropout,
            metadata={
                "split": args.split,
                "oof_macro_f1": best.oof_all["macro_f1"],
                "oof_macro_auroc": best.oof_all["macro_auroc"],
                "stroke_any_comp_auroc": best.oof_stroke.get("any_comp_auroc"),
            },
        )
        print(f"Exported best full-dataset checkpoint to {args.export_best} ({t_full:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
