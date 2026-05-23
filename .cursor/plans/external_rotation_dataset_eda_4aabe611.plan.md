---
name: External rotation dataset EDA
overview: "Add shoulder external rotation as Dataset F on `arm_rot_r` with negative `theta_yaw_deg` arcs (`angle_sign: -1`), mirroring internal rotation with extension-style sign checks, then generate 1000 samples and 10 EDA figures under `datasets/external_rotation/eda/`."
todos:
  - id: er-config
    content: Add external_rotation block to config/movements.yaml
    status: completed
  - id: er-module-runner
    content: Add movements/external_rotation.py and run_external_rotation.py with sign validation
    status: completed
  - id: er-eda-readme
    content: Extend plot_movement_eda, add plot_external_rotation_eda.py, update README
    status: completed
  - id: er-generate
    content: Smoke test signs; generate 1000 samples + 10 EDA PNGs
    status: completed
isProject: false
---

# External rotation dataset and EDA

## Context

Five movements are live on the same pipeline (`[trajectory.py](src/mlframework/trajectory.py)`, `[opensim_runner.py](src/mlframework/opensim_runner.py)`, `[profile.py](src/mlframework/profile.py)`, per-movement runners, `[plot_movement_eda.py](scripts/plot_movement_eda.py)`).


| Dataset               | DOF         | Hardware        | Arc (`angle_sign`) |
| --------------------- | ----------- | --------------- | ------------------ |
| Internal rotation     | `arm_rot_r` | `theta_yaw_deg` | +1                 |
| **External rotation** | `arm_rot_r` | `theta_yaw_deg` | **-1**             |


This completes the axial pair (internal / external), analogous to adduction / extension on roll and pitch.

```mermaid
flowchart LR
  demo[sample_demographics] --> profile[derive_profile_params]
  profile --> rom[compute_external_rotation_rom]
  rom --> traj[build_shoulder_arc angle_sign=-1]
  traj --> opensim[prescribe arm_rot_r]
  opensim --> signCheck[smoke theta_yaw vs arm_rot_r negative]
  signCheck --> metrics[compute_metrics theta_yaw_deg]
  metrics --> index[datasets/external_rotation/index.csv]
  index --> eda[plot_external_rotation_eda]
```



**No OpenSim refactor required** — reuse existing `hardware_angle_key`, `coord_sign`, `angle_sign`, and peak-|θ| ROM from internal rotation work.

## Model constraint

`[arm_rot_r](models/Rajagopal/Rajagopal2016.osim)` remains **clamped to ±90°**. Sample ROM as positive magnitude in YAML, applied as negative angles via `angle_sign: -1` (same pattern as [extension](config/movements.yaml)).

## Design choices


| Parameter            | Internal rotation (existing)    | External rotation (proposed)     |
| -------------------- | ------------------------------- | -------------------------------- |
| `primary_coord`      | `arm_rot_r`                     | `arm_rot_r`                      |
| `hardware_angle_key` | `theta_yaw_deg`                 | `theta_yaw_deg`                  |
| `locked_coords`      | `arm_add_r: 0`, `arm_flex_r: 0` | same                             |
| `coord_sign`         | `1`                             | `1` (smoke-test validate)        |
| `angle_sign`         | `1`                             | `**-1`**                         |
| `hold_tremor_scale`  | omitted (full profile noise)    | omitted (comparable ~1.4–2.0° σ) |


**Clinical ROM (magnitude):** external rotation is large but model-limited; use values close to internal rotation with a slightly lower athlete cap:

- `healthy_rom_deg: [45, 80]`
- `clinical.bmi_cap_max_deg: 75`
- `athlete_bump.rom_max_deg: 85`

**Hardware convention:** negative `theta_yaw_deg` = external rotation (positive = internal rotation).

## 1. Config: `external_rotation` in `[config/movements.yaml](config/movements.yaml)`

Add after `internal_rotation`:

```yaml
external_rotation:
  id: external_rotation
  name: External Rotation
  primary_kinematic_axis: axial_yaw
  healthy_rom_deg: [45, 80]
  clinical:
    bmi_threshold: 30
    bmi_cap_max_deg: 75
    bmi_reduction_fraction: 0.2
  athlete_bump:
    activity: active
    bmi_max: 25
    rom_max_deg: 85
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
  angle_sign: -1
```

## 2. Movement module

New `[src/mlframework/movements/external_rotation.py](src/mlframework/movements/external_rotation.py)`:

```python
def compute_external_rotation_rom(demo, profile, rng=None):
    return compute_movement_rom("external_rotation", demo, profile, rng)
```

Export in `[src/mlframework/movements/__init__.py](src/mlframework/movements/__init__.py)`.

## 3. Scripts

### `[scripts/run_external_rotation.py](scripts/run_external_rotation.py)`

Clone `[scripts/run_extension.py](scripts/run_extension.py)` / `[scripts/run_internal_rotation.py](scripts/run_internal_rotation.py)` with:

- `DATASET_DIR = datasets/external_rotation`
- `compute_external_rotation_rom`, `angle_sign=-1`, `coord_sign=1`, `hardware_angle_key=theta_yaw_deg`
- **No** `apply_hold_tremor_scale` (full profile noise, like internal rotation)
- **Sign validation** on sample 0 (mirror `[validate_extension_signs](scripts/run_extension.py)` logic, renamed `validate_external_rotation_signs`):


| Check           | Pass      | Remedy                    |
| --------------- | --------- | ------------------------- |
| `theta_yaw_deg` | `< 0`     | —                         |
| `arm_rot_r_deg` | `< 0`     | —                         |
| Sign agreement  | same sign | flip `coord_sign` to `-1` |


Print: `Sign check sample_00000 hold_peak: theta_yaw_deg=-62.3 arm_rot_r_deg=-62.3 OK`

Abort before bulk run if `theta_yaw` is negative but `arm_rot_r_deg` is positive.

### EDA

- Extend `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)`: add `"external_rotation"` to `--movement` choices and `label_map` → `"External Rotation"`
- Add `[scripts/plot_external_rotation_eda.py](scripts/plot_external_rotation_eda.py)` thin wrapper

## 4. Documentation

Update `[README.md](README.md)`:

- Dataset F — External rotation (`datasets/external_rotation/`)
- Hardware table: `theta_yaw_deg` negative = external, positive = internal
- Generation + EDA commands

## 5. Validation and execution

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python scripts/run_external_rotation.py --samples 3 --seed 42
python scripts/run_external_rotation.py --samples 1000 --seed 42
python scripts/plot_external_rotation_eda.py
```

**Smoke-test checklist:**

1. Signs: both `theta_yaw_deg` and `arm_rot_r_deg` **negative** at `hold_peak`
2. ROM magnitude ~45–80°
3. STABILITY: unscaled noise; mean σ comparable to internal rotation (~1.6–1.7)

**Expected EDA (1000 samples):**


| Metric      | Expectation                                                    |
| ----------- | -------------------------------------------------------------- |
| ROM         | ~40–78°; age/BMI negative correlation                          |
| SPEED       | Strong link to `dynamic_velocity_factor` (r ~ +0.9)            |
| STABILITY   | ~1.2–2.0°; correlates with `noise_amplitude_rad`               |
| vs internal | Same DOF/channel, opposite sign; ML can separate yaw direction |


## Out of scope

- Unified `run_movement.py` CLI
- Re-generating existing five datasets
- Shared sign-validation utility refactor (optional later; duplicate ~40 lines per runner is acceptable)

## File summary


| Action   | Files                                                                                                                                  |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Add      | `external_rotation` in `movements.yaml`, `movements/external_rotation.py`, `run_external_rotation.py`, `plot_external_rotation_eda.py` |
| Extend   | `movements/__init__.py`, `plot_movement_eda.py`, `README.md`                                                                           |
| Generate | `datasets/external_rotation/` (1000 samples + 10 EDA PNGs)                                                                             |


