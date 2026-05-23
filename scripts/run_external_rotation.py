"""Generate Dataset F: shoulder external rotation synthetic trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import opensim as osim  # noqa: E402

osim.Logger.setLevelString("Error")
osim.Logger.removeFileSink()

from mlframework.config_loader import load_yaml  # noqa: E402
from mlframework.demographics import sample_demographics  # noqa: E402
from mlframework.metrics import compute_metrics  # noqa: E402
from mlframework.movements.external_rotation import compute_external_rotation_rom  # noqa: E402
from mlframework.opensim_runner import load_model, run_prescribed_simulation  # noqa: E402
from mlframework.profile import derive_profile_params  # noqa: E402
from mlframework.trajectory import trajectory_total_steps  # noqa: E402

DATASET_DIR = ROOT / "datasets" / "external_rotation"
SAMPLES_DIR = DATASET_DIR / "samples"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_sample(
    sample_id: int,
    demo_dict: dict,
    profile_dict: dict,
    rom_target_deg: float,
    metrics: dict[str, float],
    rows: list[dict],
    movement_id: str,
) -> dict:
    stem = f"sample_{sample_id:05d}"
    csv_path = SAMPLES_DIR / f"{stem}_trajectory.csv"
    json_path = SAMPLES_DIR / f"{stem}.json"
    write_csv(csv_path, rows)

    record = {
        "sample_id": sample_id,
        "movement": movement_id,
        **demo_dict,
        "profile": profile_dict,
        "rom_target_deg": rom_target_deg,
        "metrics": metrics,
        "trajectory_csv": str(csv_path.relative_to(DATASET_DIR)),
        "n_steps": len(rows),
    }
    with json_path.open("w") as f:
        json.dump(record, f, indent=2)
    return record


def flatten_index_row(record: dict) -> dict:
    m = record["metrics"]
    return {
        "sample_id": record["sample_id"],
        "movement": record["movement"],
        "age": record["age"],
        "sex": record["sex"],
        "height_cm": record["height_cm"],
        "weight_kg": record["weight_kg"],
        "activity_level": record["activity_level"],
        "bmi": record["profile"]["bmi"],
        "strength_decay": record["profile"]["strength_decay"],
        "sarcopenia_years": record["profile"].get("sarcopenia_years", 0),
        "noise_amplitude_rad": record["profile"]["noise_amplitude_rad"],
        "jerk_filter_passes": record["profile"]["jerk_filter_passes"],
        "dynamic_velocity_factor": record["profile"]["dynamic_velocity_factor"],
        "rom_target_deg": record["rom_target_deg"],
        "ROM": m["ROM"],
        "SPEED": m["SPEED"],
        "STABILITY": m["STABILITY"],
        "stability_sd_start": m.get("stability_sd_start"),
        "stability_sd_peak": m.get("stability_sd_peak"),
        "stability_sd_end": m.get("stability_sd_end"),
        "trajectory_csv": record["trajectory_csv"],
    }


def write_index(index_path: Path, records: list[dict]) -> None:
    if not records:
        return
    rows = [flatten_index_row(r) for r in records]
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_external_rotation_signs(
    rows: list[dict],
    hardware_angle_key: str,
    primary_coord: str,
    sample_id: int,
) -> None:
    """Ensure theta_yaw and arm_rot_r are both negative and agree at hold_peak."""
    coord_deg_key = f"{primary_coord}_deg"
    peak_rows = [r for r in rows if r.get("phase") == "hold_peak"]
    if not peak_rows:
        raise SystemExit(f"Sign check sample_{sample_id}: no hold_peak rows")

    yaw_vals = [float(r[hardware_angle_key]) for r in peak_rows]
    rot_vals = [float(r[coord_deg_key]) for r in peak_rows]
    yaw_mid = yaw_vals[len(yaw_vals) // 2]
    rot_mid = rot_vals[len(rot_vals) // 2]

    def _sign(x: float) -> int:
        if x > 0:
            return 1
        if x < 0:
            return -1
        return 0

    if yaw_mid >= 0 or rot_mid >= 0:
        raise SystemExit(
            f"Sign check sample_{sample_id} hold_peak FAILED: "
            f"{hardware_angle_key}={yaw_mid:.2f} {coord_deg_key}={rot_mid:.2f} "
            f"(expected both negative). Try coord_sign: -1 in movements.yaml external_rotation."
        )
    if _sign(yaw_mid) != _sign(rot_mid):
        raise SystemExit(
            f"Sign check sample_{sample_id} hold_peak FAILED: sign mismatch "
            f"{hardware_angle_key}={yaw_mid:.2f} vs {coord_deg_key}={rot_mid:.2f}. "
            f"Flip coord_sign in movements.yaml external_rotation."
        )
    print(
        f"  Sign check sample_{sample_id:05d} hold_peak: "
        f"{hardware_angle_key}={yaw_mid:.1f} {coord_deg_key}={rot_mid:.1f} OK"
    )


def generate(num_samples: int, seed: int | None) -> None:
    rng = random.Random(seed)
    cfg = load_yaml("movements.yaml")["external_rotation"]
    traj_cfg = cfg["trajectory"]
    hold_steps = int(traj_cfg["hold_steps"])
    dynamic_steps = int(traj_cfg["dynamic_steps"])
    dt = float(traj_cfg["dt"])
    n_steps = trajectory_total_steps(hold_steps, dynamic_steps)
    primary = cfg["primary_coord"]
    locked = {k: float(v) for k, v in cfg["locked_coords"].items()}
    tracked = list(cfg["tracked_bodies"])
    coord_sign = int(cfg.get("coord_sign", 1))
    hardware_angle_key = str(cfg.get("hardware_angle_key", "theta_yaw_deg"))
    angle_sign = int(cfg.get("angle_sign", -1))

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = DATASET_DIR / "index.csv"

    manifest_samples: list[dict] = []
    index_records: list[dict] = []
    print(f"Generating {num_samples} external rotation samples -> {DATASET_DIR.resolve()}")
    print(f"  trajectory: {n_steps} steps (hold={hold_steps}, dynamic={dynamic_steps})")
    print(f"  hardware: {hardware_angle_key} (Rajagopal arm_rot_r capped at +/-90 deg)")

    sign_checked = False

    for i in range(num_samples):
        demo = sample_demographics(rng)
        profile = derive_profile_params(demo)
        rom_deg = compute_external_rotation_rom(demo, profile, rng)
        model = load_model(demo.weight_kg, demo.height_cm)
        rows = run_prescribed_simulation(
            model,
            primary_coord=primary,
            rom_deg=rom_deg,
            locked_coords=locked,
            tracked_bodies=tracked,
            hold_steps=hold_steps,
            dynamic_steps=dynamic_steps,
            base_dt=dt,
            dynamic_velocity_factor=profile.dynamic_velocity_factor,
            noise_amplitude_rad=profile.noise_amplitude_rad,
            jerk_filter_passes=profile.jerk_filter_passes,
            coord_sign=coord_sign,
            angle_sign=angle_sign,
            hardware_angle_key=hardware_angle_key,
            rng=rng,
        )
        metrics = compute_metrics(rows, angle_key=hardware_angle_key)

        if not sign_checked:
            validate_external_rotation_signs(rows, hardware_angle_key, primary, i)
            sign_checked = True

        record = save_sample(
            i,
            demo.to_dict(),
            profile.to_dict(),
            rom_deg,
            metrics,
            rows,
            cfg["id"],
        )
        index_records.append(record)
        manifest_samples.append({"sample_id": i, "json": f"samples/sample_{i:05d}.json"})

        if (i + 1) % max(1, num_samples // 5) == 0 or i == num_samples - 1:
            print(
                f"  [{i + 1}/{num_samples}] ROM={metrics['ROM']:.1f} "
                f"SPEED={metrics['SPEED']:.1f} deg/s "
                f"STABILITY={metrics['STABILITY']:.3f} "
                f"bmi={profile.bmi} age={demo.age:.0f}"
            )

    write_index(index_path, index_records)

    manifest_path = DATASET_DIR / "manifest.json"
    with manifest_path.open("w") as f:
        json.dump(
            {
                "movement": cfg["id"],
                "name": cfg["name"],
                "num_samples": num_samples,
                "seed": seed,
                "primary_coord": primary,
                "hardware_angle_key": hardware_angle_key,
                "angle_sign": angle_sign,
                "coord_sign": coord_sign,
                "model_note": "Rajagopal arm_rot_r clamped to +/-90 deg",
                "n_steps": n_steps,
                "hold_steps": hold_steps,
                "dynamic_steps": dynamic_steps,
                "strength_decay_model": {
                    "plateau_until_age": 40,
                    "rom": "healthy_rom * strength_decay (1.0 for age <= 40)",
                    "speed": "phase-specific dt: dynamic_up/down use base_dt/velocity_factor",
                    "stability": "SD at hold_peak from unfiltered hold noise",
                },
                "trajectory_processing": {
                    "noise": "all phases",
                    "jerk_filter": "dynamic_up and dynamic_down only",
                },
                "metric_definitions": {
                    "ROM": f"peak |{hardware_angle_key}| from neutral",
                    "SPEED": f"max |d({hardware_angle_key})/dt| in deg/s on interior dynamic ramp steps",
                    "STABILITY": f"SD({hardware_angle_key}) at hold_peak",
                },
                "samples": manifest_samples,
            },
            f,
            indent=2,
        )
    print(f"Done. Index: {index_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="External rotation dataset generator")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.samples, args.seed)


if __name__ == "__main__":
    main()
