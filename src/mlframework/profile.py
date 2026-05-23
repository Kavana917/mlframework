from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from mlframework.config_loader import load_yaml
from mlframework.demographics import Demographics


@dataclass(frozen=True)
class ProfileParams:
    bmi: float
    strength_decay: float
    sarcopenia_years: float
    noise_amplitude_rad: float
    jerk_filter_passes: int
    dynamic_velocity_factor: float

    def to_dict(self) -> dict:
        return asdict(self)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def compute_strength_decay(age: float, sd_cfg: dict) -> float:
    """1.0 for ages <= plateau; linear decline afterward (ROM / force capacity)."""
    plateau = float(sd_cfg["plateau_until_age"])
    if age <= plateau:
        return float(sd_cfg["max_factor"])
    lost_years = age - plateau
    factor = 1.0 - float(sd_cfg["slope_per_year_after_plateau"]) * lost_years
    return _clamp(
        factor,
        float(sd_cfg["min_factor"]),
        float(sd_cfg["max_factor"]),
    )


def _sarcopenia_years(age: float, plateau_until_age: float) -> float:
    return max(0.0, age - plateau_until_age)


def compute_dynamic_velocity_factor(
    strength_decay: float,
    activity_factor: float,
    se_cfg: dict,
) -> float:
    """Activity conditioning scaled by sarcopenia (preserves young-athlete vs geriatric spread)."""
    floor = float(se_cfg["velocity_strength_floor"])
    weight = float(se_cfg["velocity_strength_weight"])
    age_scale = floor + weight * strength_decay
    return max(0.05, activity_factor * age_scale)


def _apply_sarcopenia_to_simulation(
    age: float,
    strength_decay: float,
    sarcopenia_years: float,
    activity_noise_rad: float,
    activity_jerk_passes: int,
    activity_velocity_factor: float,
    se_cfg: dict,
) -> tuple[float, int, float]:
    velocity = compute_dynamic_velocity_factor(
        strength_decay, activity_velocity_factor, se_cfg
    )

    noise = activity_noise_rad + float(se_cfg["noise_rad_per_year_after_plateau"]) * sarcopenia_years
    noise = _clamp(noise, 0.0, float(se_cfg["max_noise_amplitude_rad"]))

    jerk_passes = activity_jerk_passes
    if age >= float(se_cfg["reduce_jerk_passes_after_age"]) and jerk_passes > int(
        se_cfg["min_jerk_filter_passes"]
    ):
        jerk_passes = max(int(se_cfg["min_jerk_filter_passes"]), jerk_passes - 1)

    return noise, jerk_passes, velocity


def derive_profile_params(demo: Demographics) -> ProfileParams:
    cfg = load_yaml("profiles.yaml")
    height_m = demo.height_cm / 100.0
    bmi = demo.weight_kg / (height_m * height_m)

    sd_cfg = cfg["strength_decay"]
    se_cfg = cfg["sarcopenia_effects"]
    plateau = float(sd_cfg["plateau_until_age"])

    strength_decay = compute_strength_decay(demo.age, sd_cfg)
    sarcopenia_years = _sarcopenia_years(demo.age, plateau)

    act = cfg["activity"][demo.activity_level]
    noise, jerk_passes, velocity = _apply_sarcopenia_to_simulation(
        demo.age,
        strength_decay,
        sarcopenia_years,
        float(act["noise_amplitude_rad"]),
        int(act["jerk_filter_passes"]),
        float(act["dynamic_velocity_factor"]),
        se_cfg,
    )

    return ProfileParams(
        bmi=round(bmi, 2),
        strength_decay=round(strength_decay, 4),
        sarcopenia_years=round(sarcopenia_years, 2),
        noise_amplitude_rad=round(noise, 5),
        jerk_filter_passes=jerk_passes,
        dynamic_velocity_factor=round(velocity, 4),
    )


def apply_hold_tremor_scale(profile: ProfileParams, scale: float) -> ProfileParams:
    """Scale hold-phase noise (extension: steadier posterior-chain holds vs flexion)."""
    if scale == 1.0:
        return profile
    return replace(
        profile,
        noise_amplitude_rad=round(profile.noise_amplitude_rad * scale, 5),
    )
