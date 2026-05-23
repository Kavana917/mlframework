"""Fast CI smoke: train k-NN on flexion subset and verify bounds."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.features import (  # noqa: E402
    build_feature_matrix,
    build_target_matrix,
    encode_patient_dict,
)
from mlframework.training.validation import (  # noqa: E402
    assert_predictions_in_bounds,
    synthetic_edge_case_patients,
)


def test_flexion_subset_train_and_bounds():
    index_path = ROOT / "datasets" / "flexion" / "index.csv"
    if not index_path.exists():
        return

    df = pd.read_csv(index_path).head(50)
    X = build_feature_matrix(df)
    y = build_target_matrix(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = KNeighborsRegressor(n_neighbors=7, weights="distance")
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    assert_predictions_in_bounds("flexion", y_pred)
    mae = mean_absolute_error(y_test[:, 0], y_pred[:, 0])
    assert mae < 50.0

    edge = np.vstack(
        [encode_patient_dict(**p) for p in synthetic_edge_case_patients()]
    )
    edge_pred = model.predict(scaler.transform(edge))
    assert_predictions_in_bounds("flexion", edge_pred)
