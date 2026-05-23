---
name: Flexion dataset and EDA
overview: Add shoulder flexion as Dataset C by mirroring the abduction/adduction pipeline on `arm_flex_r`, with sagittal hardware angles in `theta_pitch_deg`, ROM capped to the Rajagopal model limit (~90°), then generate 1000 samples and the same 10 EDA figures under `datasets/flexion/eda/`.
todos:
  - id: flexion-config
    content: Add flexion block to movements.yaml (arm_flex_r, theta_pitch_deg, ROM 65-88)
    status: completed
  - id: hardware-angle-refactor
    content: Generalize opensim_runner + run_abduction/adduction for hardware_angle_key
    status: completed
  - id: flexion-module-runner
    content: Add movements/flexion.py and scripts/run_flexion.py
    status: completed
  - id: flexion-eda-readme
    content: Extend plot_movement_eda, add plot_flexion_eda.py, update README
    status: completed
  - id: flexion-generate
    content: Smoke test coord_sign; generate 1000 samples + 10 EDA PNGs
    status: completed
isProject: false
---

# Flexion dataset and EDA

## Context

Abduction and adduction share:

- Same 60-step protocol (`[src/mlframework/trajectory.py](src/mlframework/trajectory.py)`)
- Same profile model (`[config/profiles.yaml](config/profiles.yaml)`)
- Same metrics (ROM / SPEED / STABILITY)
- Movement-specific blocks in `[config/movements.yaml](config/movements.yaml)`
- Per-movement runners: `[scripts/run_abduction.py](scripts/run_abduction.py)`, `[scripts/run_adduction.py](scripts/run_adduction.py)`
- Shared EDA: `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)`

Flexion differs on **joint axis** and **hardware channel**:


|                | Abduction / Adduction     | Flexion (planned)                   |
| -------------- | ------------------------- | ----------------------------------- |
| OpenSim DOF    | `arm_add_r`               | `arm_flex_r`                        |
| Locked         | `arm_flex_r`, `arm_rot_r` | `arm_add_r`, `arm_rot_r`            |
| Hardware angle | `theta_roll_deg`          | `**theta_pitch_deg`** (your choice) |
| Arc direction  | `angle_sign` +1 / -1      | `**+1`** (0 → +ROM, like abduction) |
| Kinematic axis | coronal roll              | sagittal pitch                      |


```mermaid
flowchart LR
  demo[sample_demographics] --> profile[derive_profile_params]
  profile --> rom[compute_flexion_rom]
  rom --> traj[build_shoulder_arc angle_sign=1]
  traj --> opensim[prescribe arm_flex_r]
  opensim --> metrics[compute_metrics theta_pitch_deg]
  metrics --> index[datasets/flexion/index.csv]
  index --> eda[plot_flexion_eda]
```



## Critical model constraint (must design around)

In `[models/Rajagopal/Rajagopal2016.osim](models/Rajagopal/Rajagopal2016.osim)`, `arm_flex_r` is **clamped to ±90°** (`range` ≈ ±1.5708 rad). Full clinical flexion (~150–180°) is **not** achievable in this model.

**Plan:** set flexion `healthy_rom_deg` to `**[65, 88]`** (not abduction-scale 150°), with BMI cap **85°** and athlete bump max **90°**. Document in README that Rajagopal flexion ROM is model-limited. Prescribed targets above 90° would be clipped at simulation time if not capped in ROM sampling.

## 1. Config: `flexion` in `[config/movements.yaml](config/movements.yaml)`

Add block parallel to abduction:

```yaml
flexion:
  id: flexion
  name: Flexion
  primary_kinematic_axis: sagittal_pitch
  healthy_rom_deg: [65, 88]
  clinical:
    bmi_threshold: 30
    bmi_cap_max_deg: 85
    bmi_reduction_fraction: 0.2
  athlete_bump:
    activity: active
    bmi_max: 25
    rom_max_deg: 90
  trajectory:
    dt: 0.02
    hold_steps: 10
    dynamic_steps: 15
  primary_coord: arm_flex_r
  hardware_angle_key: theta_pitch_deg
  locked_coords:
    arm_add_r: 0.0
    arm_rot_r: 0.0
  tracked_bodies: [humerus_r, radius_r]
  coord_sign: 1          # verify in 3-sample smoke test; likely +1 (pitch+ = flex+)
  angle_sign: 1
```

**Sign verification:** run 3-sample smoke test; at `hold_peak`, expect `arm_flex_r_deg > 0` and `theta_pitch_deg > 0`. Flip `coord_sign` to `-1` if inverted.

## 2. Generalize OpenSim runner and metrics (required for `theta_pitch_deg`)

Today `[prescribe_movement](src/mlframework/opensim_runner.py)` hardcodes the CSV column `theta_roll_deg` and variable names in the loop. Refactor minimally:

- Add parameter `hardware_angle_key: str = "theta_roll_deg"`.
- Store prescribed hardware angle under that key in each row (still compute `coord_deg` via `coord_sign`).
- `run_prescribed_simulation(..., hardware_angle_key=...)` passed from movement config.

`[compute_metrics](src/mlframework/metrics.py)` already accepts `angle_key`; runners pass `cfg["hardware_angle_key"]`.

**Backward compatibility:** abduction/adduction YAML gain `hardware_angle_key: theta_roll_deg` (optional default in code if missing).

## 3. Movement module

New `[src/mlframework/movements/flexion.py](src/mlframework/movements/flexion.py)`:

```python
def compute_flexion_rom(...) -> float:
    return compute_movement_rom("flexion", demo, profile, rng)
```

Export in `[src/mlframework/movements/__init__.py](src/mlframework/movements/__init__.py)`.

No change to `[compute_movement_rom](src/mlframework/movements/abduction.py)` logic beyond reading the new YAML block.

## 4. Scripts

### `[scripts/run_flexion.py](scripts/run_flexion.py)`

Clone structure of `[scripts/run_adduction.py](scripts/run_adduction.py)`:

- `DATASET_DIR = datasets/flexion`
- Load `movements.yaml["flexion"]`
- `compute_flexion_rom`, `angle_sign=1`, `coord_sign` from config
- `run_prescribed_simulation(..., hardware_angle_key="theta_pitch_deg")`
- `compute_metrics(rows, angle_key="theta_pitch_deg")`
- Manifest documents pitch axis and 90° model cap

### EDA

- Extend `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)`: `choices=("abduction", "adduction", "flexion")`
- Add `[scripts/plot_flexion_eda.py](scripts/plot_flexion_eda.py)` thin wrapper (same pattern as `[scripts/plot_adduction_eda.py](scripts/plot_adduction_eda.py)`)

No change to plot functions beyond movement label in titles.

### Optional cleanup (low priority)

- Add `hardware_angle_key` to existing abduction/adduction YAML for explicitness.
- Update `[scripts/validate_speed_spread.py](scripts/validate_speed_spread.py)` with a flexion case (no OpenSim) if useful for CI.

**Out of scope:** merging three `run_*.py` into one `run_movement.py` CLI (can do later; not required for flexion delivery).

## 5. Documentation

Update `[README.md](README.md)`:

- Dataset C — Flexion (`datasets/flexion/`)
- Hardware: `theta_pitch_deg` positive = flexion; roll still used for abd/add
- Rajagopal `arm_flex_r` ±90° limit
- Generation + EDA commands

## 6. Execution and validation (after implementation)

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python scripts/run_flexion.py --samples 3 --seed 42    # sign + ROM smoke test
python scripts/run_flexion.py --samples 1000 --seed 42
python scripts/plot_flexion_eda.py
```

**Expected checks:**


| Metric    | Expectation                                                       |
| --------- | ----------------------------------------------------------------- |
| ROM       | ~25–90° band; correlates with age/BMI like other movements        |
| SPEED     | Strong link to `dynamic_velocity_factor` (interior dynamic steps) |
| STABILITY | Higher for sedentary / noisy profiles                             |
| CSV       | Column `theta_pitch_deg` present; `arm_flex_r_deg` at peak ≈ ROM  |


**Regression:** re-run `plot_abduction_eda.py` on existing abduction index (unchanged ROM if `hardware_angle_key` default preserved).

## File touch summary


| Action     | Files                                                                                      |
| ---------- | ------------------------------------------------------------------------------------------ |
| Add config | `config/movements.yaml`                                                                    |
| Refactor   | `opensim_runner.py`, `metrics.py` (call-site only), `run_abduction.py`, `run_adduction.py` |
| Add        | `movements/flexion.py`, `run_flexion.py`, `plot_flexion_eda.py`                            |
| Extend     | `movements/__init__.py`, `plot_movement_eda.py`, `README.md`                               |
| Generate   | `datasets/flexion/` (1000 samples + `eda/*.png`)                                           |


