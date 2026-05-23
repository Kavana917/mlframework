"""Print sample-file progress for dataset regeneration (run in a second terminal)."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MOVEMENTS = (
    "abduction",
    "adduction",
    "flexion",
    "extension",
    "internal_rotation",
    "external_rotation",
)


def count_samples(movement: str) -> int:
    samples_dir = ROOT / "datasets" / movement / "samples"
    if not samples_dir.is_dir():
        return 0
    return sum(1 for _ in samples_dir.glob("sample_*.json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh every 30s until Ctrl+C",
    )
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()

    def _print_status() -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n--- Regeneration status @ {ts} (target {args.target} samples/movement) ---")
        for movement in MOVEMENTS:
            n = count_samples(movement)
            pct = 100.0 * n / args.target if args.target else 0
            bar_len = 20
            filled = int(bar_len * min(n, args.target) / max(args.target, 1))
            bar = "#" * filled + "-" * (bar_len - filled)
            index_ok = (ROOT / "datasets" / movement / "index.csv").is_file()
            idx_note = "index.csv yes" if index_ok and n >= args.target else "index pending"
            print(f"  {movement:20} [{bar}] {n:4}/{args.target} ({pct:5.1f}%)  {idx_note}")
        print(flush=True)

    if args.watch:
        print("Watching sample counts (Ctrl+C to stop)...", flush=True)
        try:
            while True:
                _print_status()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped watching.")
    else:
        _print_status()


if __name__ == "__main__":
    main()
