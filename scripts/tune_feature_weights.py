"""Grid-search clinical feature weights per movement (minimize ROM MAE)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.knn_trainer import MOVEMENT_IDS  # noqa: E402
from mlframework.training.weight_tuning import (  # noqa: E402
    save_tuning_config,
    tune_movement_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movement", choices=MOVEMENT_IDS, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--rom-goal",
        type=float,
        default=3.0,
        help="Target max holdout ROM MAE (degrees); reported if met",
    )
    args = parser.parse_args()

    if args.all:
        movements = list(MOVEMENT_IDS)
    elif args.movement:
        movements = [args.movement]
    else:
        movements = list(MOVEMENT_IDS)

    results: dict = {"rom_goal_deg": args.rom_goal, "movements": {}}
    for movement_id in movements:
        print(f"\n=== Tuning weights: {movement_id} ===")
        cfg, info = tune_movement_weights(
            movement_id, ROOT, rom_goal_max=args.rom_goal
        )
        results["movements"][movement_id] = info
        h = info["tuning_holdout"]
        met = "YES" if info["rom_goal_met"] else "no"
        print(
            f"  best ROM MAE={h['mae_rom_target']:.4f} "
            f"(goal {args.rom_goal}°: {met})"
        )
        print(
            f"  SPEED={h['mae_speed']:.2f} STAB={h['mae_stability']:.4f} "
            f"feature_set={cfg.feature_set} blend={cfg.prior_blend}"
        )

    save_tuning_config(ROOT, results)
    print(f"\nSaved {ROOT / 'trained_models' / 'weight_tuning_config.json'}")


if __name__ == "__main__":
    main()
