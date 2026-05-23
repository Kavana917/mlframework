from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from mlframework.training.artifacts import artifact_paths, load_artifacts
from mlframework.training.feature_weights import transform_for_knn
from mlframework.training.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_feature_matrix,
    encode_patient_dict,
)

ROM_MAX_DEG: dict[str, float] = {
    "abduction": 175.0,
    "adduction": 52.0,
    "flexion": 90.0,
    "extension": 52.0,
    "internal_rotation": 90.0,
    "external_rotation": 85.0,
}

MAE_NOISE_MULTIPLIER = 4.0
ROM_TARGET_STD_FRACTION = 0.7


def rom_max_for_movement(movement_id: str) -> float:
    if movement_id not in ROM_MAX_DEG:
        raise ValueError(f"Unknown movement_id: {movement_id}")
    return ROM_MAX_DEG[movement_id]


def assert_predictions_in_bounds(movement_id: str, y_pred: np.ndarray) -> None:
    """Ensure predictions respect Rajagopal / movement-specific limits."""
    y_pred = np.asarray(y_pred, dtype=float)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(1, -1)
    if y_pred.shape[1] != 3:
        raise ValueError(f"Expected 3 outputs, got shape {y_pred.shape}")

    rom_max = rom_max_for_movement(movement_id)
    rom = y_pred[:, 0]
    speed = y_pred[:, 1]
    stability = y_pred[:, 2]

    if np.any(rom < 0):
        raise ValueError(f"{movement_id}: rom_target_deg predictions must be >= 0")
    if np.any(rom > rom_max):
        bad = rom[rom > rom_max]
        raise ValueError(
            f"{movement_id}: rom_target_deg exceeds max {rom_max} (max pred {bad.max():.2f})"
        )
    if np.any(speed <= 0):
        raise ValueError(f"{movement_id}: SPEED predictions must be > 0")
    if np.any(stability <= 0):
        raise ValueError(f"{movement_id}: STABILITY predictions must be > 0")
    if not np.all(np.isfinite(y_pred)):
        raise ValueError(f"{movement_id}: predictions contain non-finite values")


def synthetic_edge_case_patients() -> list[dict]:
    """Young/active vs old/sedentary extremes for bounds smoke tests."""
    return [
        {
            "age": 22.0,
            "sex": "M",
            "height_cm": 185.0,
            "weight_kg": 72.0,
            "bmi": 21.0,
            "activity_level": "active",
        },
        {
            "age": 78.0,
            "sex": "F",
            "height_cm": 150.0,
            "weight_kg": 95.0,
            "bmi": 42.0,
            "activity_level": "sedentary",
        },
        {
            "age": 45.0,
            "sex": "F",
            "height_cm": 165.0,
            "weight_kg": 68.0,
            "bmi": 25.0,
            "activity_level": "moderate",
        },
    ]


def noise_baseline_rom(df: pd.DataFrame) -> float:
    """Median |ROM - rom_target_deg| on holdout (synthetic noise floor)."""
    gap = np.abs(df["ROM"].astype(float) - df["rom_target_deg"].astype(float))
    return float(np.median(gap))


def mae_rom_threshold(
    noise_baseline: float,
    rom_target_std_test: float,
    *,
    multiplier: float = MAE_NOISE_MULTIPLIER,
    std_fraction: float = ROM_TARGET_STD_FRACTION,
) -> float:
    """Holdout MAE gate: simulation noise floor vs demographic ROM sampling spread."""
    return max(multiplier * noise_baseline, std_fraction * rom_target_std_test)


def check_mae_vs_noise_baseline(
    mae_rom_target: float,
    noise_baseline: float,
    rom_target_std_test: float,
    multiplier: float = MAE_NOISE_MULTIPLIER,
) -> None:
    threshold = mae_rom_threshold(
        noise_baseline, rom_target_std_test, multiplier=multiplier
    )
    if mae_rom_target > threshold:
        raise ValueError(
            f"mae_rom_target={mae_rom_target:.4f} exceeds gate {threshold:.4f} "
            f"(noise baseline={noise_baseline:.4f}, "
            f"rom_target_std_test={rom_target_std_test:.4f})"
        )


def verify_movement(
    movement_id: str,
    project_root: Path,
    *,
    check_mae_gate: bool = True,
) -> dict:
    """
    Post-training verification: artifacts, MAE gate, bounds, load/predict smoke.
    Raises on failure.
    """
    paths = artifact_paths(project_root, movement_id)
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")

    scaler, model, metrics = load_artifacts(paths["dir"])
    if metrics.get("movement_id") != movement_id:
        raise ValueError(
            f"metrics movement_id={metrics.get('movement_id')} != {movement_id}"
        )

    if check_mae_gate:
        rom_std = float(
            metrics.get(
                "rom_target_std_test",
                metrics.get("noise_baseline_rom", 1.0),
            )
        )
        check_mae_vs_noise_baseline(
            float(metrics["mae_rom_target"]),
            float(metrics["noise_baseline_rom"]),
            rom_std,
        )

    feature_set = str(metrics.get("feature_set", "base"))

    index_path = project_root / "datasets" / movement_id / "index.csv"
    df = pd.read_csv(index_path)
    X = build_feature_matrix(df, feature_set=feature_set)

    edge_X = np.vstack(
        [
            encode_patient_dict(**p, feature_set=feature_set)
            for p in synthetic_edge_case_patients()
        ]
    )
    X_smoke = np.vstack([X[:5], edge_X])
    fw = metrics.get("feature_weights_vector")
    if fw is not None:
        X_knn = transform_for_knn(X_smoke, scaler, np.array(fw, dtype=float))
    else:
        X_knn = scaler.transform(X_smoke)
    y_pred = model.predict(X_knn)
    assert_predictions_in_bounds(movement_id, y_pred)

    if metrics.get("n_test", 0) > 0:
        mae_saved = float(metrics["mae_rom_target"])
        if mae_saved < 0:
            raise ValueError("Invalid saved mae_rom_target")

    return {
        "movement_id": movement_id,
        "artifacts_ok": True,
        "smoke_predictions_shape": list(y_pred.shape),
        "mae_rom_target": metrics.get("mae_rom_target"),
        "noise_baseline_rom": metrics.get("noise_baseline_rom"),
    }
