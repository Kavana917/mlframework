"""Print MAE summary from trained_models/*/training_metrics.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.training.knn_trainer import MOVEMENT_IDS  # noqa: E402


def main() -> None:
    print("\n=== k-NN holdout MAE (tuned weights + profile features) ===\n")
    header = f"{'Movement':<20} {'k':>3}  {'ROM':>8}  {'SPEED':>8}  {'STAB':>8}  Goal1-3"
    print(header)
    print("-" * len(header))
    for movement_id in MOVEMENT_IDS:
        path = ROOT / "trained_models" / movement_id / "training_metrics.json"
        if not path.exists():
            print(f"{movement_id:<20}  (no metrics)")
            continue
        with path.open(encoding="utf-8") as f:
            m = json.load(f)
        rom = float(m["mae_rom_target"])
        goal = "yes" if 1.0 <= rom <= 3.0 else "no"
        print(
            f"{movement_id:<20} {m.get('n_neighbors', '?'):>3}  "
            f"{rom:>8.4f}  {m['mae_speed']:>8.2f}  "
            f"{m['mae_stability']:>8.4f}  {goal:>7}"
        )
        if m.get("feature_weights"):
            w = m["feature_weights"]
            parts = [f"{k}={w[k]:.2f}" for k in w]
            print(f"  weights: {', '.join(parts)}")
    print()


if __name__ == "__main__":
    main()
