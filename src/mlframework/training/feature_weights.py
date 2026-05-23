from __future__ import annotations

import numpy as np
import pandas as pd

from mlframework.training.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_feature_matrix,
)

# Clinical prior (sum = 1), order matches FEATURE_COLUMNS
CLINICAL_PRIOR_WEIGHTS: dict[str, float] = {
    "age": 0.30,
    "sex_encoded": 0.05,
    "height_cm": 0.10,
    "weight_kg": 0.05,
    "bmi": 0.25,
    "activity_encoded": 0.25,
}

PRIOR_VECTOR = np.array([CLINICAL_PRIOR_WEIGHTS[c] for c in FEATURE_COLUMNS], dtype=float)
PRIOR_BLEND = 0.5


def _normalize_weights(w: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    w = np.maximum(np.asarray(w, dtype=float), 0.0)
    s = w.sum()
    if s < eps:
        return np.ones(len(w), dtype=float) / len(w)
    return w / s


def compute_data_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean |Pearson r| per feature vs each target on training rows only."""
    n_features = X.shape[1]
    scores = np.zeros(n_features, dtype=float)
    for i in range(n_features):
        corrs: list[float] = []
        xi = X[:, i]
        for j in range(y.shape[1]):
            yj = y[:, j]
            if np.std(xi) < 1e-12 or np.std(yj) < 1e-12:
                continue
            r = np.corrcoef(xi, yj)[0, 1]
            if np.isfinite(r):
                corrs.append(abs(float(r)))
        scores[i] = float(np.mean(corrs)) if corrs else 0.0
    return _normalize_weights(scores)


def compute_feature_weights(
    df_train: pd.DataFrame,
    *,
    prior: np.ndarray | None = None,
    blend: float = PRIOR_BLEND,
    feature_set: str = "base",
    weight_config: object | None = None,
) -> dict[str, np.ndarray]:
    """
    Blend clinical prior with correlation-based weights (train split only).
    Returns normalized w and sqrt(w) for distance geometry.
    """
    if weight_config is not None:
        from mlframework.training.weight_tuning import (
            WeightTuningConfig,
            build_weight_vector,
        )

        cfg: WeightTuningConfig = weight_config
        X = build_feature_matrix(df_train, feature_set=cfg.feature_set)
        y = df_train[TARGET_COLUMNS].astype(float).to_numpy()
        w = build_weight_vector(df_train, cfg, n_features=X.shape[1])
        return {
            "feature_weights": w,
            "feature_weights_sqrt": np.sqrt(w),
            "feature_weights_prior": _normalize_weights(PRIOR_VECTOR),
            "feature_weights_data": compute_data_weights(X, y),
            "prior_blend": cfg.prior_blend,
            "feature_set": cfg.feature_set,
            "weight_tuning": True,
        }

    from mlframework.training.features import feature_column_names

    X = build_feature_matrix(df_train, feature_set=feature_set)
    y = df_train[TARGET_COLUMNS].astype(float).to_numpy()
    w_data = compute_data_weights(X, y)
    cols = feature_column_names(feature_set)
    if len(cols) > len(FEATURE_COLUMNS):
        w_prior = _normalize_weights(
            np.concatenate([PRIOR_VECTOR, np.array([0.35, 0.35])])
        )
    else:
        w_prior = _normalize_weights(prior if prior is not None else PRIOR_VECTOR)
    w = _normalize_weights(blend * w_prior + (1.0 - blend) * w_data)
    return {
        "feature_weights": w,
        "feature_weights_sqrt": np.sqrt(w),
        "feature_weights_prior": w_prior,
        "feature_weights_data": w_data,
        "prior_blend": blend,
        "feature_set": feature_set,
    }


def apply_feature_weights(X_scaled: np.ndarray, feature_weights: np.ndarray) -> np.ndarray:
    """Apply sqrt(weights) column-wise for weighted Euclidean k-NN."""
    w_sqrt = np.sqrt(np.asarray(feature_weights, dtype=float))
    return X_scaled * w_sqrt


def transform_for_knn(
    X: np.ndarray,
    scaler,
    feature_weights: np.ndarray,
) -> np.ndarray:
    """Standardize then apply clinical feature weights."""
    return apply_feature_weights(scaler.transform(X), feature_weights)


def weights_dict_for_metadata(
    weight_bundle: dict[str, np.ndarray],
) -> dict[str, float | list[float]]:
    """JSON-serializable weight fields for training_metrics.json."""
    w = weight_bundle["feature_weights"]
    from mlframework.training.features import feature_column_names

    feature_set = str(weight_bundle.get("feature_set", "base"))
    cols = feature_column_names(feature_set)
    meta: dict[str, float | list[float] | str | bool] = {
        "clinical_weighting": True,
        "prior_blend": float(weight_bundle["prior_blend"]),
        "feature_set": feature_set,
        "feature_weights": {c: float(w[i]) for i, c in enumerate(cols)},
        "feature_weights_vector": [float(x) for x in w],
    }
    if weight_bundle.get("weight_tuning"):
        meta["weight_tuning"] = True
    return meta
