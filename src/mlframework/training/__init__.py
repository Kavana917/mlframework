"""k-NN training pipeline for per-movement demographic regression."""

from mlframework.training.artifacts import load_artifacts, save_artifacts
from mlframework.training.feature_weights import (
    CLINICAL_PRIOR_WEIGHTS,
    apply_feature_weights,
    compute_feature_weights,
    transform_for_knn,
)
from mlframework.training.features import (
    ACTIVITY_ORDER,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_feature_matrix,
    build_target_matrix,
    encode_patient_dict,
)
from mlframework.training.knn_trainer import (
    MOVEMENT_IDS,
    MOVEMENT_K_NEIGHBORS,
    PILOT_MOVEMENT,
    n_neighbors_for_movement,
    train_one_movement,
)
from mlframework.training.validation import (
    assert_predictions_in_bounds,
    check_mae_vs_noise_baseline,
    synthetic_edge_case_patients,
    verify_movement,
)

__all__ = [
    "ACTIVITY_ORDER",
    "CLINICAL_PRIOR_WEIGHTS",
    "FEATURE_COLUMNS",
    "TARGET_COLUMNS",
    "compute_feature_weights",
    "apply_feature_weights",
    "transform_for_knn",
    "MOVEMENT_IDS",
    "MOVEMENT_K_NEIGHBORS",
    "PILOT_MOVEMENT",
    "n_neighbors_for_movement",
    "build_feature_matrix",
    "build_target_matrix",
    "encode_patient_dict",
    "train_one_movement",
    "save_artifacts",
    "load_artifacts",
    "assert_predictions_in_bounds",
    "check_mae_vs_noise_baseline",
    "synthetic_edge_case_patients",
    "verify_movement",
]
