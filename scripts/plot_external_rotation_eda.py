"""Plot external rotation index EDA (wrapper around plot_movement_eda)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_movement_eda import run_eda  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot external rotation index EDA")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("datasets/external_rotation/index.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datasets/external_rotation/eda"),
    )
    parser.add_argument("--expected-samples", type=int, default=1000)
    args = parser.parse_args()
    run_eda(args.index.resolve(), args.out.resolve(), "External Rotation", args.expected_samples)


if __name__ == "__main__":
    main()
