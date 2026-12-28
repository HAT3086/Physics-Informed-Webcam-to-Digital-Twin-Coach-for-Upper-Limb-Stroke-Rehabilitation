"""Reproducible Week-6 robustness, sensitivity, and TRSPD live-parity evaluation CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rehab_coach.eval.robustness import (
    evaluate_camera_angle_sensitivity,
    evaluate_occlusion_and_swap_stress,
    evaluate_scale_sensitivity,
    evaluate_trspd_live_parity,
    format_robustness_markdown,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Week-6 robustness & sensitivity evaluation.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/rehab_classifier_best.pth"),
        help="Path to Week-4 classifier checkpoint.",
    )
    parser.add_argument(
        "--trspd-dir",
        type=Path,
        default=Path("data/processed/trspd"),
        help="Directory containing processed TRSPD feature bundles and manifest.json.",
    )
    parser.add_argument(
        "--ablation-json",
        type=Path,
        default=Path("outputs/experiments/week4_ablation_results.json"),
        help="Optional Week-4 OOF ablation JSON reference.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/evaluations/week6_robustness_report.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("outputs/evaluations/week6_robustness_report.md"),
    )
    parser.add_argument("--max-trials", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ckpt = args.checkpoint if args.checkpoint.is_file() else None

    report = {
        "camera_angle": evaluate_camera_angle_sensitivity(),
        "scale": evaluate_scale_sensitivity(checkpoint_path=ckpt),
        "occlusion_and_swap": evaluate_occlusion_and_swap_stress(),
        "trspd_parity": evaluate_trspd_live_parity(
            checkpoint_path=args.checkpoint,
            trspd_dir=args.trspd_dir,
            ablation_json_path=args.ablation_json,
            max_trials=args.max_trials,
        ),
    }

    md = format_robustness_markdown(report)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output_md.write_text(md, encoding="utf-8")

    print(md)
    print(f"Saved JSON report to {args.output_json}")
    print(f"Saved Markdown report to {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
