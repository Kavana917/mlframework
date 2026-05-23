from __future__ import annotations

from mlframework.config_loader import load_yaml
from mlframework.demographics import Demographics
from mlframework.profile import ProfileParams


def compute_movement_rom(
    movement_id: str,
    demo: Demographics,
    profile: ProfileParams,
    rng=None,
) -> float:
    """Expected ROM for demographics + profile (deterministic; rng unused)."""
    del rng  # kept for API compatibility with run_*.py callers
    cfg = load_yaml("movements.yaml")[movement_id]
    lo, hi = cfg["healthy_rom_deg"]
    rom = (float(lo) + float(hi)) / 2.0
    rom *= profile.strength_decay

    clinical = cfg["clinical"]
    if profile.bmi >= clinical["bmi_threshold"]:
        rom *= 1.0 - clinical["bmi_reduction_fraction"]
        rom = min(rom, clinical["bmi_cap_max_deg"])

    bump = cfg.get("athlete_bump")
    if bump and demo.activity_level == bump["activity"] and profile.bmi < bump["bmi_max"]:
        rom = min(bump["rom_max_deg"], rom * 1.05)

    return round(rom, 2)


def compute_abduction_rom(
    demo: Demographics,
    profile: ProfileParams,
    rng=None,
) -> float:
    return compute_movement_rom("abduction", demo, profile, rng)
