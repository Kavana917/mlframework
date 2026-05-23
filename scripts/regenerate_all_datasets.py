"""Regenerate all six movement datasets (deterministic rom_target_deg, seed 42)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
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


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def clear_movement_dataset(movement: str) -> int:
    """Remove samples, index, manifest, and eda for one movement. Returns files removed."""
    base = ROOT / "datasets" / movement
    removed = 0
    if not base.is_dir():
        base.mkdir(parents=True, exist_ok=True)

    samples_dir = base / "samples"
    if samples_dir.is_dir():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    for name in ("index.csv", "manifest.json"):
        path = base / name
        if path.is_file():
            path.unlink()
            removed += 1

    eda_dir = base / "eda"
    if eda_dir.is_dir():
        shutil.rmtree(eda_dir)

    return removed


def clear_all_datasets(movements: tuple[str, ...]) -> None:
    _log("Clearing old dataset artifacts...")
    for i, movement in enumerate(movements, start=1):
        clear_movement_dataset(movement)
        _log(f"  Cleared {movement} ({i}/{len(movements)}) — samples/ index.csv manifest.json eda/")
    _log("Clear complete. Starting fresh generation.\n")


def _run_movement(
    movement: str,
    samples: int,
    seed: int,
    index: int,
    total: int,
) -> int:
    script = ROOT / "scripts" / f"run_{movement}.py"
    if not script.exists():
        _log(f"ERROR: missing {script}")
        return 1

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        str(script),
        "--samples",
        str(samples),
        "--seed",
        str(seed),
    ]

    _log(f"Movement {index}/{total}: {movement} — starting ({samples} samples, seed {seed})")
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"  [{movement}] {line.rstrip()}", flush=True)

    proc.wait()
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        _log(f"Movement {movement} FAILED (exit {proc.returncode}) after {elapsed / 60:.1f} min")
        return proc.returncode

    _log(f"Movement {movement} done in {elapsed / 60:.1f} min")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate synthetic datasets for all shoulder movements."
    )
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--movement",
        choices=MOVEMENTS,
        default=None,
        help="Regenerate one movement only",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        default=True,
        help="Delete existing samples/index/manifest before generate (default: on)",
    )
    parser.add_argument(
        "--no-clear",
        action="store_false",
        dest="clear",
        help="Append/overwrite without deleting old files first",
    )
    args = parser.parse_args()

    movements = [args.movement] if args.movement else list(MOVEMENTS)
    total = len(movements)

    _log(
        f"Dataset regeneration: {total} movement(s), "
        f"{args.samples} samples each, seed {args.seed}"
    )
    if args.clear:
        clear_all_datasets(tuple(movements))
    _log("Live progress: [timestamp] lines + [movement] [N/1000] every ~20%.")
    _log("Optional 2nd terminal: python scripts/regeneration_status.py --watch\n")
    overall_start = time.perf_counter()

    for i, movement in enumerate(movements, start=1):
        code = _run_movement(movement, args.samples, args.seed, i, total)
        if code != 0:
            sys.exit(code)

    _log(f"All done in {(time.perf_counter() - overall_start) / 60:.1f} min total")


if __name__ == "__main__":
    main()
