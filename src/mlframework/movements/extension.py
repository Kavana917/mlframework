from __future__ import annotations

import random

from mlframework.demographics import Demographics
from mlframework.movements.abduction import compute_movement_rom
from mlframework.profile import ProfileParams


def compute_extension_rom(
    demo: Demographics,
    profile: ProfileParams,
    rng: random.Random | None = None,
) -> float:
    return compute_movement_rom("extension", demo, profile, rng)
