from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


def trained_models_dir(project_root: Path) -> Path:
    return project_root / "trained_models"


def artifact_paths(project_root: Path, movement_id: str) -> dict[str, Path]:
    out_dir = trained_models_dir(project_root) / movement_id
    return {
        "dir": out_dir,
        "scaler": out_dir / "scaler.pkl",
        "model": out_dir / "knn_model.pkl",
        "metrics": out_dir / "training_metrics.json",
    }


def save_artifacts(
    out_dir: Path,
    scaler: StandardScaler,
    model: KNeighborsRegressor,
    metadata: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(model, out_dir / "knn_model.pkl")
    with (out_dir / "training_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_artifacts(
    movement_dir: Path,
) -> tuple[StandardScaler, KNeighborsRegressor, dict[str, Any]]:
    scaler = joblib.load(movement_dir / "scaler.pkl")
    model = joblib.load(movement_dir / "knn_model.pkl")
    with (movement_dir / "training_metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    return scaler, model, metrics
