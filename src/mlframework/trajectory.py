from __future__ import annotations

import math
import random

import numpy as np
from scipy.signal import savgol_filter

HOLD_START = "hold_start"
HOLD_PEAK = "hold_peak"
HOLD_END = "hold_end"
DYNAMIC_UP = "dynamic_up"
DYNAMIC_DOWN = "dynamic_down"

HOLD_PHASES = frozenset({HOLD_START, HOLD_PEAK, HOLD_END})
DYNAMIC_PHASES = frozenset({DYNAMIC_UP, DYNAMIC_DOWN})


def build_shoulder_arc_trajectory_deg(
    rom_deg: float,
    hold_steps: int,
    dynamic_steps: int,
    angle_sign: int = 1,
) -> list[tuple[float, str]]:
    """Three-hold protocol: neutral hold -> ramp -> peak hold -> ramp -> neutral hold.

    angle_sign=1: 0 -> +ROM (abduction, positive theta_roll_deg).
    angle_sign=-1: 0 -> -ROM (adduction, negative theta_roll_deg).
    """
    sign = 1 if angle_sign >= 0 else -1
    peak = rom_deg * sign
    segments: list[tuple[float, str]] = []

    for _ in range(hold_steps):
        segments.append((0.0, HOLD_START))

    for i in range(1, dynamic_steps + 1):
        t = i / dynamic_steps
        segments.append((peak * t, DYNAMIC_UP))

    for _ in range(hold_steps):
        segments.append((peak, HOLD_PEAK))

    for i in range(1, dynamic_steps + 1):
        t = i / dynamic_steps
        segments.append((peak * (1.0 - t), DYNAMIC_DOWN))

    for _ in range(hold_steps):
        segments.append((0.0, HOLD_END))

    return segments


def build_abduction_trajectory_deg(
    rom_deg: float,
    hold_steps: int,
    dynamic_steps: int,
) -> list[tuple[float, str]]:
    """Abduction arc: 0 -> +ROM -> 0."""
    return build_shoulder_arc_trajectory_deg(
        rom_deg, hold_steps, dynamic_steps, angle_sign=1
    )


def trajectory_total_steps(hold_steps: int, dynamic_steps: int) -> int:
    """hold_start + dynamic_up + hold_peak + dynamic_down + hold_end."""
    return 3 * hold_steps + 2 * dynamic_steps


def add_noise(angles_deg: list[float], amplitude_rad: float, rng: random.Random) -> list[float]:
    if amplitude_rad <= 0:
        return list(angles_deg)
    return [a + math.degrees(rng.gauss(0.0, amplitude_rad)) for a in angles_deg]


def apply_jerk_filter(angles_deg: list[float], passes: int) -> list[float]:
    """Savitzky-Golay smooth a contiguous angle segment (dynamic ramps only in production)."""
    if passes <= 0 or len(angles_deg) < 5:
        return list(angles_deg)
    y = np.array(angles_deg, dtype=float)
    window = min(len(y) - 1 if len(y) % 2 == 0 else len(y), 11)
    if window % 2 == 0:
        window -= 1
    window = max(5, window)
    poly = min(3, window - 2)
    for _ in range(passes):
        y = savgol_filter(y, window_length=window, polyorder=poly)
    return y.tolist()


def _filter_dynamic_segments_only(
    angles_deg: list[float],
    phases: list[str],
    jerk_filter_passes: int,
) -> list[float]:
    """Smooth dynamic_up/down only; leave hold phases as noisy (for hold_peak STABILITY)."""
    if jerk_filter_passes <= 0:
        return list(angles_deg)

    out = list(angles_deg)
    n = len(phases)
    i = 0
    while i < n:
        if phases[i] not in DYNAMIC_PHASES:
            i += 1
            continue
        j = i
        while j < n and phases[j] in DYNAMIC_PHASES:
            j += 1
        smoothed = apply_jerk_filter(out[i:j], jerk_filter_passes)
        out[i:j] = smoothed
        i = j
    return out


def process_trajectory(
    trajectory: list[tuple[float, str]],
    noise_amplitude_rad: float,
    jerk_filter_passes: int,
    rng: random.Random,
) -> list[tuple[float, str]]:
    phases = [p for _, p in trajectory]
    angles = [a for a, _ in trajectory]
    noisy = add_noise(angles, noise_amplitude_rad, rng)
    filtered = _filter_dynamic_segments_only(noisy, phases, jerk_filter_passes)
    return list(zip(filtered, phases))
