"""PyTorch temporal compensation classifiers, datasets, metrics, and training utilities."""

from rehab_coach.models.dataset import (
    FEATURE_SETS,
    CausalWindowDataset,
    FeatureStandardizer,
    compute_class_weights,
    extract_feature_matrix,
    feature_dim,
)
from rehab_coach.models.metrics import (
    binary_roc_auc,
    confusion_matrix,
    evaluate_predictions,
)
from rehab_coach.models.tcn import TemporalConvNet
from rehab_coach.models.trainer import (
    MODEL_TYPES,
    CVResult,
    FoldResult,
    benchmark_inference_latency,
    build_model,
    count_parameters,
    fit_model,
    load_checkpoint,
    predict_probs,
    run_cross_validation,
    save_checkpoint,
    seed_everything,
    train_single_fold,
)
from rehab_coach.models.transformer import TemporalTransformer

__all__ = [
    "CVResult",
    "CausalWindowDataset",
    "FEATURE_SETS",
    "FeatureStandardizer",
    "FoldResult",
    "MODEL_TYPES",
    "TemporalConvNet",
    "TemporalTransformer",
    "benchmark_inference_latency",
    "binary_roc_auc",
    "build_model",
    "compute_class_weights",
    "confusion_matrix",
    "count_parameters",
    "evaluate_predictions",
    "extract_feature_matrix",
    "feature_dim",
    "fit_model",
    "load_checkpoint",
    "predict_probs",
    "run_cross_validation",
    "save_checkpoint",
    "seed_everything",
    "train_single_fold",
]
