from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from mlframework.config_loader import load_yaml


@dataclass(frozen=True)
class Demographics:
    age: float
    sex: str
    height_cm: float
    weight_kg: float
    activity_level: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _sample_truncated_normal(
    rng: random.Random,
    mean: float,
    std: float,
    lo: float,
    hi: float,
) -> float:
    for _ in range(64):
        value = rng.gauss(mean, std)
        if lo <= value <= hi:
            return value
    return _clamp(mean, lo, hi)


def _sample_bmi(rng: random.Random, strata: list[dict]) -> float:
    weights = [float(s["weight"]) for s in strata]
    chosen = rng.choices(strata, weights=weights, k=1)[0]
    return rng.uniform(float(chosen["min"]), float(chosen["max"]))


def _weight_kg_from_bmi(height_cm: float, bmi: float) -> float:
    height_m = height_cm / 100.0
    return bmi * height_m * height_m


def sample_demographics(rng: random.Random | None = None) -> Demographics:
    """Sample sex -> height (Gaussian by sex) -> target BMI stratum -> weight from BMI."""
    r = rng or random
    cfg = load_yaml("profiles.yaml")["demographics"]

    a_lo, a_hi = cfg["age"]
    sex = r.choice(list(cfg["sex"]))
    height_cfg = cfg["height_cm"][sex]
    height_cm = _sample_truncated_normal(
        r,
        mean=float(height_cfg["mean"]),
        std=float(height_cfg["std"]),
        lo=float(height_cfg["min"]),
        hi=float(height_cfg["max"]),
    )

    bmi = _sample_bmi(r, cfg["bmi_strata"])
    weight_kg = _weight_kg_from_bmi(height_cm, bmi)

    return Demographics(
        age=r.uniform(a_lo, a_hi),
        sex=sex,
        height_cm=round(height_cm, 2),
        weight_kg=round(weight_kg, 2),
        activity_level=r.choice(list(cfg["activity_levels"])),
    )
