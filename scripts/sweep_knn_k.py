"""Sweep k-NN n_neighbors and report holdout MAE per movement."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.features import build_feature_matrix, build_target_matrix  # noqa: E402
from mlframework.training.knn_trainer import MOVEMENT_IDS, TRAIN_TEST_SEED  # noqa: E402

DEFAULT_K_VALUES = [3, 5, 7, 9, 11]


def evaluate_k(
    movement_id: str,
    n_neighbors: int,
    *,
    test_size: float = 0.2,
    random_state: int = TRAIN_TEST_SEED,
) -> dict[str, float]:
    df = pd.read_csv(ROOT / "datasets" / movement_id / "index.csv")
    X = build_feature_matrix(df)
    y = build_target_matrix(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = KNeighborsRegressor(
        n_neighbors=n_neighbors,
        weights="distance",
        metric="minkowski",
    )
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    return {
        "mae_rom_target": float(mean_absolute_error(y_test[:, 0], y_pred[:, 0])),
        "mae_speed": float(mean_absolute_error(y_test[:, 1], y_pred[:, 1])),
        "mae_stability": float(mean_absolute_error(y_test[:, 2], y_pred[:, 2])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for movement_id in MOVEMENT_IDS:
        for k in args.k_values:
            m = evaluate_k(movement_id, k)
            rows.append(
                {
                    "movement": movement_id,
                    "k": k,
                    **m,
                }
            )

    df = pd.DataFrame(rows)
    print("\n=== Holdout MAE by movement and k (weights=distance) ===\n")

    pivot_rom = df.pivot(index="movement", columns="k", values="mae_rom_target")
    pivot_rom = pivot_rom.reindex(MOVEMENT_IDS)
    print("MAE rom_target_deg (degrees):")
    print(pivot_rom.round(3).to_string())
    print()

    pivot_speed = df.pivot(index="movement", columns="k", values="mae_speed")
    pivot_speed = pivot_speed.reindex(MOVEMENT_IDS)
    print("MAE SPEED (deg/s):")
    print(pivot_speed.round(2).to_string())
    print()

    pivot_stab = df.pivot(index="movement", columns="k", values="mae_stability")
    pivot_stab = pivot_stab.reindex(MOVEMENT_IDS)
    print("MAE STABILITY (degrees):")
    print(pivot_stab.round(3).to_string())
    print()

    print("Best k per movement (lowest rom_target MAE):")
    for movement_id in MOVEMENT_IDS:
        sub = df[df["movement"] == movement_id]
        best = sub.loc[sub["mae_rom_target"].idxmin()]
        print(
            f"  {movement_id}: k={int(best['k'])} "
            f"(rom={best['mae_rom_target']:.3f}, "
            f"speed={best['mae_speed']:.2f}, "
            f"stability={best['mae_stability']:.3f})"
        )


if __name__ == "__main__":
    main()
