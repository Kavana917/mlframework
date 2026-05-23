from __future__ import annotations

import math
import os
from pathlib import Path

import opensim as osim

from mlframework.config_loader import ROOT
from mlframework.scaling import scale_model_mass
from mlframework.trajectory import (
    DYNAMIC_PHASES,
    build_shoulder_arc_trajectory_deg,
    process_trajectory,
)

MODEL_PATH = ROOT / "models" / "Rajagopal" / "Rajagopal2016.osim"


def load_model(weight_kg: float, height_cm: float) -> osim.Model:
    model_dir = MODEL_PATH.parent.resolve()
    prev = os.getcwd()
    try:
        os.chdir(model_dir)
        model = osim.Model(str(MODEL_PATH.name))
    finally:
        os.chdir(prev)
    model.initSystem()
    return scale_model_mass(model, weight_kg, height_cm)


def capture_body_in_ground(body: osim.Body, state: osim.State) -> tuple[list[float], list[float]]:
    pos = body.getPositionInGround(state)
    transform = body.getTransformInGround(state)
    R = transform.R()
    position = [pos[i] for i in range(3)]
    rotation = [R.get(row, col) for row in range(3) for col in range(3)]
    return position, rotation


def step_dt_seconds(
    phase: str,
    base_dt: float,
    dynamic_velocity_factor: float,
) -> float:
    """Hold phases use base_dt; dynamic phases scale inversely with velocity factor."""
    if phase in DYNAMIC_PHASES:
        return base_dt / max(dynamic_velocity_factor, 0.05)
    return base_dt


def prescribe_movement(
    model: osim.Model,
    primary_coord: str,
    trajectory: list[tuple[float, str]],
    locked_coords: dict[str, float],
    tracked_bodies: list[str],
    base_dt: float,
    dynamic_velocity_factor: float,
    coord_sign: int,
    hardware_angle_key: str = "theta_roll_deg",
) -> list[dict]:
    state = model.initializeState()
    coord_set = model.getCoordinateSet()

    for name, value in locked_coords.items():
        if name == primary_coord:
            continue
        c = coord_set.get(name)
        c.setValue(state, value)
        c.setSpeedValue(state, 0.0)

    primary = coord_set.get(primary_coord)
    rows: list[dict] = []
    time = 0.0

    for step, (hardware_angle_deg, phase) in enumerate(trajectory):
        coord_deg = (
            hardware_angle_deg / coord_sign if coord_sign != 0 else hardware_angle_deg
        )
        primary.setValue(state, math.radians(coord_deg))
        primary.setSpeedValue(state, 0.0)
        for name, value in locked_coords.items():
            if name == primary_coord:
                continue
            c = coord_set.get(name)
            c.setValue(state, value)
            c.setSpeedValue(state, 0.0)

        model.realizePosition(state)
        row: dict = {
            "time": time,
            "step": step,
            "phase": phase,
            hardware_angle_key: hardware_angle_deg,
            primary_coord: math.radians(coord_deg),
            f"{primary_coord}_deg": coord_deg,
        }
        for body_name in tracked_bodies:
            body = model.getBodySet().get(body_name)
            position, rotation = capture_body_in_ground(body, state)
            row[f"{body_name}_pos_x"] = position[0]
            row[f"{body_name}_pos_y"] = position[1]
            row[f"{body_name}_pos_z"] = position[2]
            for i, r in enumerate(rotation):
                row[f"{body_name}_R{i}"] = r
        rows.append(row)

        if step + 1 < len(trajectory):
            time += step_dt_seconds(phase, base_dt, dynamic_velocity_factor)

    return rows


def run_prescribed_simulation(
    model: osim.Model,
    primary_coord: str,
    rom_deg: float,
    locked_coords: dict[str, float],
    tracked_bodies: list[str],
    hold_steps: int,
    dynamic_steps: int,
    base_dt: float,
    dynamic_velocity_factor: float,
    noise_amplitude_rad: float,
    jerk_filter_passes: int,
    coord_sign: int,
    rng,
    angle_sign: int = 1,
    hardware_angle_key: str = "theta_roll_deg",
) -> list[dict]:
    raw = build_shoulder_arc_trajectory_deg(
        rom_deg, hold_steps, dynamic_steps, angle_sign=angle_sign
    )
    trajectory = process_trajectory(raw, noise_amplitude_rad, jerk_filter_passes, rng)
    return prescribe_movement(
        model,
        primary_coord,
        trajectory,
        locked_coords,
        tracked_bodies,
        base_dt,
        dynamic_velocity_factor,
        coord_sign,
        hardware_angle_key=hardware_angle_key,
    )
