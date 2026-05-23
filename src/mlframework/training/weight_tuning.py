from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from mlframework.training.feature_weights import (
    PRIOR_VECTOR,
    _normalize_weights,
    apply_feature_weights,
    compute_data_weights,
)
from mlframework.training.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_feature_matrix,
    build_target_matrix,
    feature_column_names,
)
TRAIN_TEST_SEED = 42

MOVEMENT_K_NEIGHBORS: dict[str, int] = {
    "abduction": 3,
    "adduction": 9,
    "flexion": 7,
    "extension": 9,
    "internal_rotation": 9,
    "external_rotation": 9,
}


def n_neighbors_for_movement(movement_id: str) -> int:
    return MOVEMENT_K_NEIGHBORS[movement_id]

MOVEMENT_IDS = (
    "abduction",
    "adduction",
    "flexion",
    "extension",
    "internal_rotation",
    "external_rotation",
)

# Feature index groups for multipliers (base columns only)
IDX_AGE = 0
IDX_SEX = 1
IDX_HEIGHT = 2
IDX_WEIGHT = 3
IDX_BMI = 4
IDX_ACTIVITY = 5


@dataclass(frozen=True)
class WeightTuningConfig:
    feature_set: str  # "base" | "full"
    prior_blend: float
    target_mix_rom: float
    target_mix_speed: float
    target_mix_stab: float
    mult_age: float
    mult_bmi: float
    mult_activity: float
    mult_anthro: float

    def target_mix(self) -> tuple[float, float, float]:
        t = (self.target_mix_rom, self.target_mix_speed, self.target_mix_stab)
        s = sum(t)
        if s <= 0:
            return (1.0, 0.0, 0.0)
        return (t[0] / s, t[1] / s, t[2] / s)


def compute_data_weights_target_mix(
    X: np.ndarray, y: np.ndarray, target_mix: tuple[float, float, float]
) -> np.ndarray:
    n_features = X.shape[1]
    scores = np.zeros(n_features, dtype=float)
    for i in range(n_features):
        xi = X[:, i]
        acc = 0.0
        for j, tw in enumerate(target_mix):
            if tw <= 0:
                continue
            yj = y[:, j]
            if np.std(xi) < 1e-12 or np.std(yj) < 1e-12:
                continue
            r = np.corrcoef(xi, yj)[0, 1]
            if np.isfinite(r):
                acc += tw * abs(float(r))
        scores[i] = acc
    total = scores.sum()
    if total < 1e-12:
        return compute_data_weights(X, y)
    return scores / total


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(w, dtype=float), 1e-12)
    return w / w.sum()


def build_weight_vector(
    df_train: pd.DataFrame,
    config: WeightTuningConfig,
    *,
    n_features: int,
) -> np.ndarray:
    X = build_feature_matrix(df_train, feature_set=config.feature_set)
    y = df_train[TARGET_COLUMNS].astype(float).to_numpy()
    w_data = compute_data_weights_target_mix(X, y, config.target_mix())
    n_base = len(FEATURE_COLUMNS)
    if n_features > n_base:
        w_prior = _normalize_weights(
            np.concatenate([PRIOR_VECTOR, np.array([0.35, 0.35])])
        )
    else:
        w_prior = _normalize(PRIOR_VECTOR.copy())
    w = _normalize(
        config.prior_blend * w_prior + (1.0 - config.prior_blend) * w_data
    )
    w = w * _feature_multipliers(config, n_features)
    return _normalize(w)


def _feature_multipliers(config: WeightTuningConfig, n_features: int) -> np.ndarray:
    m = np.ones(n_features, dtype=float)
    if n_features >= 6:
        m[IDX_AGE] = config.mult_age
        m[IDX_BMI] = config.mult_bmi
        m[IDX_ACTIVITY] = config.mult_activity
        m[IDX_SEX] = config.mult_anthro
        m[IDX_HEIGHT] = config.mult_anthro
        m[IDX_WEIGHT] = config.mult_anthro
    if n_features > 6:
        m[6:] = 1.25
    return m


def tune_movement_weights(
    movement_id: str,
    project_root: Path,
    *,
    random_state: int = TRAIN_TEST_SEED,
    test_size: float = 0.2,
    rom_goal_max: float = 3.0,
) -> tuple[WeightTuningConfig, dict[str, Any]]:
    """Grid-search weight hyperparameters; minimize holdout ROM MAE."""
    k = n_neighbors_for_movement(movement_id)
    df = pd.read_csv(project_root / "datasets" / movement_id / "index.csv")

    best_rom = float("inf")
    best_cfg: WeightTuningConfig | None = None
    best_metrics: dict[str, float] = {}

    for feature_set in ("full",):
        X = build_feature_matrix(df, feature_set=feature_set)
        y = build_target_matrix(df)
        X_train, X_test, y_train, y_test, df_train, _ = train_test_split(
            X, y, df, test_size=test_size, random_state=random_state
        )

        blends = (0.0, 0.25, 0.5, 0.75, 1.0)
        target_mixes = (
            (1.0, 0.0, 0.0),
            (0.9, 0.05, 0.05),
            (0.8, 0.1, 0.1),
        )
        mult_anthro = (0.1, 0.25, 0.4)
        mult_core = (1.0, 1.3, 1.6)

        for blend, tm, ma, mb, mc, mant in product(
            blends, target_mixes, mult_core, mult_core, mult_core, mult_anthro
        ):
            cfg = WeightTuningConfig(
                feature_set=feature_set,
                prior_blend=blend,
                target_mix_rom=tm[0],
                target_mix_speed=tm[1],
                target_mix_stab=tm[2],
                mult_age=ma,
                mult_bmi=mb,
                mult_activity=mc,
                mult_anthro=mant,
            )
            fw = build_weight_vector(df_train, cfg, n_features=X_train.shape[1])
            scaler = StandardScaler()
            X_tr = apply_feature_weights(scaler.fit_transform(X_train), fw)
            X_te = apply_feature_weights(scaler.transform(X_test), fw)
            model = KNeighborsRegressor(n_neighbors=k, weights="distance")
            model.fit(X_tr, y_train)
            pred = model.predict(X_te)
            mae_rom = float(mean_absolute_error(y_test[:, 0], pred[:, 0]))
            if mae_rom < best_rom:
                best_rom = mae_rom
                best_cfg = cfg
                best_metrics = {
                    "mae_rom_target": mae_rom,
                    "mae_speed": float(
                        mean_absolute_error(y_test[:, 1], pred[:, 1])
                    ),
                    "mae_stability": float(
                        mean_absolute_error(y_test[:, 2], pred[:, 2])
                    ),
                }

    if best_cfg is None:
        raise RuntimeError(f"No tuning result for {movement_id}")

    # Phase 2: refine around best (ROM-only mixes, suppress anthropometrics)
    X = build_feature_matrix(df, feature_set=best_cfg.feature_set)
    y = build_target_matrix(df)
    X_train, X_test, y_train, y_test, df_train, _ = train_test_split(
        X, y, df, test_size=test_size, random_state=random_state
    )
    refine_blends = (
        max(0.0, best_cfg.prior_blend - 0.25),
        best_cfg.prior_blend,
        min(1.0, best_cfg.prior_blend + 0.25),
    )
    refine_core = (
        max(1.0, best_cfg.mult_age - 0.3),
        best_cfg.mult_age,
        best_cfg.mult_age + 0.3,
    )
    for blend in refine_blends:
        for ma in refine_core:
            for mb in refine_core:
                for mc in refine_core:
                    for mant in (0.05, 0.15, best_cfg.mult_anthro):
                        for tm in ((1.0, 0.0, 0.0), (0.95, 0.025, 0.025)):
                            cfg = WeightTuningConfig(
                                feature_set=best_cfg.feature_set,
                                prior_blend=blend,
                                target_mix_rom=tm[0],
                                target_mix_speed=tm[1],
                                target_mix_stab=tm[2],
                                mult_age=ma,
                                mult_bmi=mb,
                                mult_activity=mc,
                                mult_anthro=mant,
                            )
                            fw = build_weight_vector(
                                df_train, cfg, n_features=X_train.shape[1]
                            )
                            scaler = StandardScaler()
                            X_tr = apply_feature_weights(
                                scaler.fit_transform(X_train), fw
                            )
                            X_te = apply_feature_weights(
                                scaler.transform(X_test), fw
                            )
                            model = KNeighborsRegressor(
                                n_neighbors=k, weights="distance"
                            )
                            model.fit(X_tr, y_train)
                            pred = model.predict(X_te)
                            mae_rom = float(
                                mean_absolute_error(y_test[:, 0], pred[:, 0])
                            )
                            if mae_rom < best_rom:
                                best_rom = mae_rom
                                best_cfg = cfg
                                best_metrics = {
                                    "mae_rom_target": mae_rom,
                                    "mae_speed": float(
                                        mean_absolute_error(
                                            y_test[:, 1], pred[:, 1]
                                        )
                                    ),
                                    "mae_stability": float(
                                        mean_absolute_error(
                                            y_test[:, 2], pred[:, 2]
                                        )
                                    ),
                                }

    return best_cfg, {
        "movement_id": movement_id,
        "n_neighbors": k,
        "tuning_holdout": best_metrics,
        "rom_goal_deg": rom_goal_max,
        "rom_goal_met": best_metrics["mae_rom_target"] <= rom_goal_max,
        **asdict(best_cfg),
    }


def tuning_config_path(project_root: Path) -> Path:
    return project_root / "trained_models" / "weight_tuning_config.json"


def save_tuning_config(project_root: Path, all_results: dict[str, Any]) -> None:
    path = tuning_config_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)


def load_tuning_config(project_root: Path) -> dict[str, Any] | None:
    path = tuning_config_path(project_root)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def config_for_movement(
    project_root: Path, movement_id: str
) -> WeightTuningConfig | None:
    data = load_tuning_config(project_root)
    if not data or movement_id not in data.get("movements", {}):
        return None
    m = data["movements"][movement_id]
    return WeightTuningConfig(
        feature_set=m["feature_set"],
        prior_blend=float(m["prior_blend"]),
        target_mix_rom=float(m["target_mix_rom"]),
        target_mix_speed=float(m["target_mix_speed"]),
        target_mix_stab=float(m["target_mix_stab"]),
        mult_age=float(m["mult_age"]),
        mult_bmi=float(m["mult_bmi"]),
        mult_activity=float(m["mult_activity"]),
        mult_anthro=float(m["mult_anthro"]),
    )
