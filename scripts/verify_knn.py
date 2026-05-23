"""Verify trained k-NN artifacts: MAE gate, bounds, load/predict smoke."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.artifacts import artifact_paths  # noqa: E402
from mlframework.training.knn_trainer import MOVEMENT_IDS, PILOT_MOVEMENT  # noqa: E402
from mlframework.training.validation import verify_movement  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify k-NN trained artifacts.")
    parser.add_argument(
        "--movement",
        type=str,
        default=None,
        choices=MOVEMENT_IDS,
        help=f"Verify one movement (default pilot: {PILOT_MOVEMENT})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Verify every movement that has trained_models/<id>/ artifacts",
    )
    parser.add_argument(
        "--skip-mae-gate",
        action="store_true",
        help="Skip MAE vs noise baseline check",
    )
    args = parser.parse_args()

    if args.all:
        movements = [
            m
            for m in MOVEMENT_IDS
            if artifact_paths(ROOT, m)["metrics"].exists()
        ]
        if not movements:
            print("No trained artifacts found.", file=sys.stderr)
            sys.exit(1)
    elif args.movement:
        movements = [args.movement]
    else:
        movements = [PILOT_MOVEMENT]

    failed: list[str] = []
    for movement_id in movements:
        print(f"\n=== Verifying {movement_id} ===")
        try:
            result = verify_movement(
                movement_id,
                ROOT,
                check_mae_gate=not args.skip_mae_gate,
            )
            print(
                f"  OK — MAE rom={result['mae_rom_target']:.4f}, "
                f"noise baseline={result['noise_baseline_rom']:.4f}, "
                f"smoke shape={result['smoke_predictions_shape']}"
            )
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            failed.append(movement_id)

    if failed:
        print(f"\nVerify failed for: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)

    print("\nAll verifications passed.")


if __name__ == "__main__":
    main()
