---
name: Internal rotation dataset EDA
overview: "Add shoulder internal rotation as Dataset E on `arm_rot_r` with hardware angles in `theta_yaw_deg`, positive arc (`angle_sign: +1`), ROM within Rajagopal ±90° limits, sign validation at smoke test, then 1000 samples and 10 EDA figures under `datasets/internal_rotation/eda/`."
todos:
  - id: ir-config
    content: Add internal_rotation block to config/movements.yaml
    status: completed
  - id: ir-module-runner
    content: Add movements/internal_rotation.py and run_internal_rotation.py with sign validation
    status: completed
  - id: ir-eda-readme
    content: Extend plot_movement_eda, add plot_internal_rotation_eda.py, update README
    status: completed
  - id: ir-generate
    content: Smoke test signs; generate 1000 samples + 10 EDA PNGs
    status: completed
isProject: false
---

# Internal rotation dataset and EDA

## Context

Four movements are live with a shared pipeline (`[trajectory.py](src/mlframework/trajectory.py)`, `[profile.py](src/mlframework/profile.py)`, `[opensim_runner.py](src/mlframework/opensim_runner.py)`, per-movement runners, `[plot_movement_eda.py](scripts/plot_movement_eda.py)`).


| Dataset               | DOF          | Hardware            | Arc              |
| --------------------- | ------------ | ------------------- | ---------------- |
| Abduction / Adduction | `arm_add_r`  | `theta_roll_deg`    | +1 / -1          |
| Flexion / Extension   | `arm_flex_r` | `theta_pitch_deg`   | +1 / -1          |
| **Internal rotation** | `arm_rot_r`  | `**theta_yaw_deg`** | **+1** (planned) |


```mermaid
flowchart LR
  demo[sample_demographics] --> profile[derive_profile_params]
  profile --> rom[compute_internal_rotation_rom]
  rom --> traj[build_shoulder_arc angle_sign=1]
  traj --> opensim[prescribe arm_rot_r]
  opensim --> signCheck[smoke theta_yaw vs arm_rot_r]
  signCheck --> metrics[compute_metrics theta_yaw_deg]
  metrics --> index[datasets/internal_rotation/index.csv]
  index --> eda[plot_internal_rotation_eda]
```



**No library refactor required** — `hardware_angle_key`, `coord_sign`, `angle_sign`, and peak-|θ| ROM already exist from flexion/extension work.

## Model constraint

In `[Rajagopal2016.osim](models/Rajagopal/Rajagopal2016.osim)`, `arm_rot_r` is **clamped to ±90°** (rotation about local Y at the glenohumeral joint). Sample ROM magnitudes must stay within ~90° (same cap strategy as flexion).

## Design choices


| Parameter            | Internal rotation (proposed)                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------------- |
| `primary_coord`      | `arm_rot_r`                                                                                                   |
| `hardware_angle_key` | `theta_yaw_deg`                                                                                               |
| `locked_coords`      | `arm_add_r: 0`, `arm_flex_r: 0` (neutral, isolated rotation)                                                  |
| `coord_sign`         | `1` (validate at smoke test)                                                                                  |
| `angle_sign`         | `1` (0 → +ROM on `theta_yaw_deg`)                                                                             |
| `hold_tremor_scale`  | omitted (1.0) — full profile noise; holds expected ~~1.4–2.0° σ, between extension (~~1.0) and flexion (~1.7) |


**Clinical ROM (magnitude):** glenohumeral internal rotation is large but model-limited. Proposed targets (parallel to flexion scale, below 90° clamp):

- `healthy_rom_deg: [50, 85]`
- `clinical.bmi_cap_max_deg: 80`
- `athlete_bump.rom_max_deg: 90`

**Hardware convention:** positive `theta_yaw_deg` = internal rotation (external rotation would be a future dataset with `angle_sign: -1` on the same DOF).

## 1. Config: `internal_rotation` in `[config/movements.yaml](config/movements.yaml)`

Add after `extension`:

```yaml
internal_rotation:
  id: internal_rotation
  name: Internal Rotation
  primary_kinematic_axis: axial_yaw
  healthy_rom_deg: [50, 85]
  clinical:
    bmi_threshold: 30
    bmi_cap_max_deg: 80
    bmi_reduction_fraction: 0.2
  athlete_bump:
    activity: active
    bmi_max: 25
    rom_max_deg: 90
  trajectory:
    dt: 0.02
    hold_steps: 10
    dynamic_steps: 15
  primary_coord: arm_rot_r
  hardware_angle_key: theta_yaw_deg
  locked_coords:
    arm_add_r: 0.0
    arm_flex_r: 0.0
  tracked_bodies: [humerus_r, radius_r]
  coord_sign: 1
  angle_sign: 1
```

## 2. Movement module

New `[src/mlframework/movements/internal_rotation.py](src/mlframework/movements/internal_rotation.py)`:

```python
def compute_internal_rotation_rom(demo, profile, rng=None):
    return compute_movement_rom("internal_rotation", demo, profile, rng)
```

Export in `[src/mlframework/movements/__init__.py](src/mlframework/movements/__init__.py)`.

## 3. Scripts

### `[scripts/run_internal_rotation.py](scripts/run_internal_rotation.py)`

Clone `[scripts/run_extension.py](scripts/run_extension.py)` / `[scripts/run_flexion.py](scripts/run_flexion.py)` with:

- `DATASET_DIR = datasets/internal_rotation`
- `compute_internal_rotation_rom`, `angle_sign=1`, `coord_sign=1`, `hardware_angle_key=theta_yaw_deg`
- **No** `apply_hold_tremor_scale` unless EDA shows σ far from target
- **Sign validation** (reuse pattern from `[scripts/run_extension.py](scripts/run_extension.py)` `validate_extension_signs` → generalize or duplicate as `validate_rotation_signs` expecting **both positive** at `hold_peak`):


| Check           | Pass      | Remedy                    |
| --------------- | --------- | ------------------------- |
| `theta_yaw_deg` | `> 0`     | —                         |
| `arm_rot_r_deg` | `> 0`     | —                         |
| Sign agreement  | same sign | flip `coord_sign` to `-1` |


Print: `Sign check sample_00000 hold_peak: theta_yaw_deg=72.1 arm_rot_r_deg=72.1 OK`

### EDA

- Extend `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)`: add `"internal_rotation"` to `--movement` choices (label: "Internal Rotation")
- Add `[scripts/plot_internal_rotation_eda.py](scripts/plot_internal_rotation_eda.py)` thin wrapper → `datasets/internal_rotation/eda`

## 4. Documentation

Update `[README.md](README.md)`:

- Dataset E — Internal rotation
- Hardware table row: `theta_yaw_deg` positive = internal rotation
- Note `arm_rot_r` ±90° Rajagopal limit
- Commands for generate + EDA

## 5. Validation and execution

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python scripts/run_internal_rotation.py --samples 3 --seed 42
python scripts/run_internal_rotation.py --samples 1000 --seed 42
python scripts/plot_internal_rotation_eda.py
```

**Smoke-test checklist:**

1. Signs: `theta_yaw_deg` and `arm_rot_r_deg` both **positive** at `hold_peak`
2. ROM ~50–85°
3. STABILITY uses unscaled hold noise (expect sedentary > active, correlates with `noise_amplitude_rad`)

**Expected EDA (1000 samples):**


| Metric        | Expectation                                                                 |
| ------------- | --------------------------------------------------------------------------- |
| ROM           | ~45–88°; r with age/BMI negative                                            |
| SPEED         | r ≈ +0.9 with `dynamic_velocity_factor`                                     |
| STABILITY     | ~~1.2–2.0° typical; higher than extension (~~1.0), comparable to flexion    |
| vs other axes | Distinct `theta_yaw_deg` channel; ML can separate from roll/pitch movements |


## Out of scope

- External rotation dataset (mirror with `angle_sign: -1`)
- Unified `run_movement.py` CLI
- Re-generating existing four datasets

## File summary


| Action   | Files                                                                                                                                  |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Add      | `internal_rotation` in `movements.yaml`, `movements/internal_rotation.py`, `run_internal_rotation.py`, `plot_internal_rotation_eda.py` |
| Extend   | `movements/__init__.py`, `plot_movement_eda.py`, `README.md`                                                                           |
| Generate | `datasets/internal_rotation/` (1000 samples + 10 EDA PNGs)                                                                             |


