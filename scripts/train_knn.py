"""Train per-movement distance-weighted k-NN regressors on synthetic datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.knn_trainer import (  # noqa: E402
    MOVEMENT_IDS,
    MOVEMENT_K_NEIGHBORS,
    PILOT_MOVEMENT,
    n_neighbors_for_movement,
    train_one_movement,
)
from mlframework.training.validation import verify_movement  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train k-NN models per movement.")
    parser.add_argument(
        "--movement",
        type=str,
        default=None,
        choices=MOVEMENT_IDS,
        help=f"Train one movement (default pilot: {PILOT_MOVEMENT})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train all six movements in fixed order",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override n_neighbors (default: per-movement from sweep)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run verify_knn checks after each train",
    )
    args = parser.parse_args()

    if args.all:
        movements = list(MOVEMENT_IDS)
    elif args.movement:
        movements = [args.movement]
    else:
        movements = [PILOT_MOVEMENT]

    for movement_id in movements:
        k = args.k if args.k is not None else n_neighbors_for_movement(movement_id)
        print(f"\n=== Training {movement_id} (k={k}) ===")
        metrics = train_one_movement(
            movement_id,
            ROOT,
            n_neighbors=k,
        )
        print(
            f"  MAE rom_target_deg: {metrics['mae_rom_target']:.4f} "
            f"(noise baseline: {metrics['noise_baseline_rom']:.4f})"
        )
        print(f"  MAE SPEED: {metrics['mae_speed']:.4f}")
        print(f"  MAE STABILITY: {metrics['mae_stability']:.4f}")
        print(f"  Artifacts: trained_models/{movement_id}/")

        if args.verify:
            print(f"  Verifying {movement_id}...")
            verify_movement(movement_id, ROOT)
            print(f"  Verify OK: {movement_id}")

    print("\nDone.")


if __name__ == "__main__":
    main()
