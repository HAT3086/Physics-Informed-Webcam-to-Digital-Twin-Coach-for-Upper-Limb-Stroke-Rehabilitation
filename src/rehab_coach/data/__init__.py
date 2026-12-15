"""Dataset loading, subject-disjoint splits, and MuJoCo physics feature extraction."""

from rehab_coach.data.features import (
    BIOMECH_METRIC_NAMES,
    REGION_OVERLOAD_NAMES,
    TrialFeatureBundle,
    extract_trial_features,
    load_feature_dataset,
    load_trial_bundle,
    save_feature_dataset,
    save_trial_bundle,
)
from rehab_coach.data.splits import (
    CVFold,
    make_loso_folds,
    make_stratified_subject_kfolds,
    save_splits_manifest,
    verify_no_subject_leakage,
)
from rehab_coach.data.trspd import (
    DEFAULT_ARM_SUM_M,
    DEFAULT_SHOULDER_WIDTH_M,
    KINECT_NUM_JOINTS,
    RAW_TRSPD_LABEL_TO_NAME,
    TRSPD_CLASS_NAMES,
    TRSPDTrial,
    TRSPDTrialSpec,
    discover_trspd_trials,
    estimate_subject_calibration,
    kinect_to_canonical_upper_body,
    load_trspd_trial,
)

__all__ = [
    "BIOMECH_METRIC_NAMES",
    "CVFold",
    "DEFAULT_ARM_SUM_M",
    "DEFAULT_SHOULDER_WIDTH_M",
    "KINECT_NUM_JOINTS",
    "RAW_TRSPD_LABEL_TO_NAME",
    "REGION_OVERLOAD_NAMES",
    "TRSPD_CLASS_NAMES",
    "TRSPDTrial",
    "TRSPDTrialSpec",
    "TrialFeatureBundle",
    "discover_trspd_trials",
    "estimate_subject_calibration",
    "extract_trial_features",
    "kinect_to_canonical_upper_body",
    "load_feature_dataset",
    "load_trial_bundle",
    "load_trspd_trial",
    "make_loso_folds",
    "make_stratified_subject_kfolds",
    "save_feature_dataset",
    "save_splits_manifest",
    "save_trial_bundle",
    "verify_no_subject_leakage",
]
