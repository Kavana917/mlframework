from __future__ import annotations

import random

from mlframework.demographics import Demographics
from mlframework.movements.abduction import compute_movement_rom
from mlframework.profile import ProfileParams


def compute_internal_rotation_rom(
    demo: Demographics,
    profile: ProfileParams,
    rng: random.Random | None = None,
) -> float:
    return compute_movement_rom("internal_rotation", demo, profile, rng)
