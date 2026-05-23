from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from mlframework.training.artifacts import artifact_paths, save_artifacts
from mlframework.training.features import (
    TARGET_COLUMNS,
    build_feature_matrix,
    build_target_matrix,
    encode_patient_dict,
    feature_column_names,
)
from mlframework.training.feature_weights import (
    apply_feature_weights,
    compute_feature_weights,
    transform_for_knn,
    weights_dict_for_metadata,
)
from mlframework.training.validation import (
    assert_predictions_in_bounds,
    noise_baseline_rom,
    synthetic_edge_case_patients,
)

MOVEMENT_IDS = (
    "abduction",
    "adduction",
    "flexion",
    "extension",
    "internal_rotation",
    "external_rotation",
)

PILOT_MOVEMENT = "flexion"
TRAIN_TEST_SEED = 42
DEFAULT_K = 7

# Per-movement k from holdout sweep (scripts/sweep_knn_k.py)
MOVEMENT_K_NEIGHBORS: dict[str, int] = {
    "abduction": 3,
    "adduction": 9,
    "flexion": 7,
    "extension": 9,
    "internal_rotation": 9,
    "external_rotation": 9,
}


def n_neighbors_for_movement(movement_id: str) -> int:
    if movement_id not in MOVEMENT_K_NEIGHBORS:
        raise ValueError(f"Unknown movement_id: {movement_id}")
    return MOVEMENT_K_NEIGHBORS[movement_id]


def train_one_movement(
    movement_id: str,
    project_root: Path,
    *,
    n_neighbors: int | None = None,
    test_size: float = 0.2,
    random_state: int = TRAIN_TEST_SEED,
) -> dict[str, Any]:
    """Train distance-weighted k-NN for one movement; save scaler + model artifacts."""
    if movement_id not in MOVEMENT_IDS:
        raise ValueError(f"Unknown movement_id: {movement_id}")

    k = n_neighbors if n_neighbors is not None else n_neighbors_for_movement(movement_id)

    from mlframework.training.weight_tuning import config_for_movement

    tuning_cfg = config_for_movement(project_root, movement_id)
    feature_set = tuning_cfg.feature_set if tuning_cfg else "base"

    index_path = project_root / "datasets" / movement_id / "index.csv"
    df = pd.read_csv(index_path)
    X = build_feature_matrix(df, feature_set=feature_set)
    y = build_target_matrix(df)

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        df,
        test_size=test_size,
        random_state=random_state,
    )

    weight_bundle = compute_feature_weights(
        df_train, weight_config=tuning_cfg, feature_set=feature_set
    )
    feature_weights = weight_bundle["feature_weights"]

    scaler = StandardScaler()
    X_train_knn = apply_feature_weights(
        scaler.fit_transform(X_train), feature_weights
    )
    X_test_knn = apply_feature_weights(
        scaler.transform(X_test), feature_weights
    )

    model = KNeighborsRegressor(
        n_neighbors=k,
        weights="distance",
        metric="minkowski",
    )
    model.fit(X_train_knn, y_train)
    y_pred = model.predict(X_test_knn)

    mae_rom = float(mean_absolute_error(y_test[:, 0], y_pred[:, 0]))
    mae_speed = float(mean_absolute_error(y_test[:, 1], y_pred[:, 1]))
    mae_stability = float(mean_absolute_error(y_test[:, 2], y_pred[:, 2]))
    noise_baseline = noise_baseline_rom(df_test)
    rom_target_std_test = float(df_test["rom_target_deg"].astype(float).std())

    assert_predictions_in_bounds(movement_id, y_pred)

    edge_X = np.vstack(
        [
            encode_patient_dict(**p, feature_set=feature_set)
            for p in synthetic_edge_case_patients()
        ]
    )
    edge_knn = transform_for_knn(edge_X, scaler, feature_weights)
    edge_pred = model.predict(edge_knn)
    assert_predictions_in_bounds(movement_id, edge_pred)

    metadata: dict[str, Any] = {
        "movement_id": movement_id,
        "feature_columns": feature_column_names(feature_set),
        "target_columns": TARGET_COLUMNS,
        "n_neighbors": k,
        "weights": "distance",
        "train_test_seed": random_state,
        "test_size": test_size,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "mae_rom_target": mae_rom,
        "mae_speed": mae_speed,
        "mae_stability": mae_stability,
        "noise_baseline_rom": noise_baseline,
        "rom_target_std_test": rom_target_std_test,
        "sklearn_version": sklearn.__version__,
        **weights_dict_for_metadata(weight_bundle),
    }
    if tuning_cfg is not None:
        from dataclasses import asdict

        metadata["weight_tuning_config"] = asdict(tuning_cfg)

    paths = artifact_paths(project_root, movement_id)
    save_artifacts(paths["dir"], scaler, model, metadata)

    return metadata
