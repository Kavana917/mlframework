"""ROM target is deterministic for fixed demographics + profile."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlframework.demographics import Demographics  # noqa: E402
from mlframework.movements.abduction import compute_movement_rom  # noqa: E402
from mlframework.profile import ProfileParams, derive_profile_params  # noqa: E402


def test_rom_target_is_deterministic():
    demo = Demographics(
        age=55.0,
        sex="F",
        height_cm=165.0,
        weight_kg=70.0,
        activity_level="moderate",
    )
    profile = derive_profile_params(demo)
    a = compute_movement_rom("flexion", demo, profile)
    b = compute_movement_rom("flexion", demo, profile)
    assert a == b
