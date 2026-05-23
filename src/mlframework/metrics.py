from __future__ import annotations

import math
import statistics

DYNAMIC_PHASES = frozenset({"dynamic_up", "dynamic_down"})
HOLD_PHASES = frozenset({"hold_start", "hold_peak", "hold_end"})


def compute_rom(theta_roll_deg: list[float]) -> float:
    """ROM = peak |theta_roll| from neutral (works for + abduction and - adduction)."""
    if not theta_roll_deg:
        return 0.0
    return max(abs(t) for t in theta_roll_deg)


def compute_peak_angular_speed_deg_s(
    times: list[float],
    theta_roll_deg: list[float],
    phases: list[str],
) -> float:
    """Speed = max |omega_gyro| in deg/s over dynamic phases only."""
    peak = 0.0
    for i in range(1, len(times)):
        if phases[i] not in DYNAMIC_PHASES or phases[i - 1] not in DYNAMIC_PHASES:
            continue
        dt = times[i] - times[i - 1]
        if dt <= 0:
            continue
        omega = (theta_roll_deg[i] - theta_roll_deg[i - 1]) / dt
        peak = max(peak, abs(omega))
    return peak


def compute_hold_stability_sd(theta_samples: list[float]) -> float:
    """Stability (SD) = std dev of angular displacement during a static hold."""
    if len(theta_samples) < 2:
        return 0.0
    return float(statistics.stdev(theta_samples))


def compute_metrics(
    rows: list[dict],
    phase_key: str = "phase",
    angle_key: str = "theta_roll_deg",
) -> dict[str, float]:
    times = [float(r["time"]) for r in rows]
    theta = [float(r[angle_key]) for r in rows]
    phases = [str(r[phase_key]) for r in rows]

    rom = compute_rom(theta)
    speed = compute_peak_angular_speed_deg_s(times, theta, phases)

    hold_samples: dict[str, list[float]] = {
        "hold_start": [],
        "hold_peak": [],
        "hold_end": [],
    }
    for angle, phase in zip(theta, phases):
        if phase in hold_samples:
            hold_samples[phase].append(angle)

    sd_start = compute_hold_stability_sd(hold_samples["hold_start"])
    sd_peak = compute_hold_stability_sd(hold_samples["hold_peak"])
    sd_end = compute_hold_stability_sd(hold_samples["hold_end"])

    return {
        "ROM": round(rom, 3),
        "SPEED": round(speed, 4),
        "STABILITY": round(sd_peak, 4),
        "stability_sd_start": round(sd_start, 4),
        "stability_sd_peak": round(sd_peak, 4),
        "stability_sd_end": round(sd_end, 4),
    }
