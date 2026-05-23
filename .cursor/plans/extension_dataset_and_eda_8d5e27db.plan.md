---
name: Extension dataset and EDA
overview: Add shoulder extension as Dataset D on arm_flex_r with negative theta_pitch_deg arcs, movement-specific steadier hold tremor (sigma ~0.6-1.8), explicit coord_sign validation, then 1000 samples and EDA under datasets/extension/eda/.
todos:
  - id: extension-config
    content: Add extension block to movements.yaml (ROM, coord_sign, hold_tremor_scale)
    status: completed
  - id: extension-noise-scale
    content: Apply hold_tremor_scale in profile/runner for extension STABILITY baseline
    status: completed
  - id: extension-module-runner
    content: Add movements/extension.py and scripts/run_extension.py with sign smoke checks
    status: completed
  - id: extension-eda-readme
    content: Extend plot_movement_eda, add plot_extension_eda.py, update README
    status: completed
  - id: extension-generate
    content: Smoke test signs + STABILITY band; generate 1000 samples + 10 EDA PNGs
    status: completed
isProject: false
---

# Extension dataset and EDA

## Context

Three movements are live with the same pipeline:


| Dataset   | DOF          | Hardware column   | Arc (`angle_sign`) |
| --------- | ------------ | ----------------- | ------------------ |
| Abduction | `arm_add_r`  | `theta_roll_deg`  | +1                 |
| Adduction | `arm_add_r`  | `theta_roll_deg`  | -1                 |
| Flexion   | `arm_flex_r` | `theta_pitch_deg` | +1                 |


**Extension** is the sagittal counterpart to adduction: same joint and hardware channel as flexion, opposite arc direction. Phase-aware filtering (jerk on dynamics only) already preserves raw `hold_peak` tremor for STABILITY on abd/add/flex.

```mermaid
flowchart LR
  demo[sample_demographics] --> profile[derive_profile_params]
  profile --> noiseScale[hold_tremor_scale extension only]
  noiseScale --> rom[compute_extension_rom]
  rom --> traj[build_shoulder_arc angle_sign=-1]
  traj --> opensim[prescribe arm_flex_r]
  opensim --> signCheck[smoke test pitch vs arm_flex sign]
  signCheck --> metrics[compute_metrics theta_pitch_deg]
  metrics --> index[datasets/extension/index.csv]
  index --> eda[plot_extension_eda]
```



No OpenSim refactor is required — `[opensim_runner.py](src/mlframework/opensim_runner.py)` already supports `hardware_angle_key`, `coord_sign`, and `angle_sign`. `[compute_rom](src/mlframework/metrics.py)` uses peak `|θ|` so negative extension arcs report ROM correctly.

## Design choices


| Parameter            | Flexion (existing)                 | Extension (proposed)              |
| -------------------- | ---------------------------------- | --------------------------------- |
| `primary_coord`      | `arm_flex_r`                       | `arm_flex_r`                      |
| `hardware_angle_key` | `theta_pitch_deg`                  | `theta_pitch_deg`                 |
| `locked_coords`      | `arm_add_r`, `arm_rot_r` @ 0       | same                              |
| `coord_sign`         | `1`                                | `1` (validate at smoke test)      |
| `angle_sign`         | `1` (0 → +ROM)                     | `**-1**` (0 → -ROM)               |
| Hardware convention  | positive pitch = flexion           | **negative pitch = extension**    |
| Hold tremor          | full profile `noise_amplitude_rad` | scaled by `**hold_tremor_scale`** |


**Rajagopal limit:** `arm_flex_r` clamped to **±90°** (`[Rajagopal2016.osim](models/Rajagopal/Rajagopal2016.osim)`). Extension ROM sampled as positive magnitude, applied negative via `angle_sign: -1`.

**Clinical ROM (magnitude):** smaller than flexion — `healthy_rom_deg: [25, 50]`, BMI cap 45°, athlete max 52°.

## 1. STABILITY baseline — steadier extension holds (user requirement)

**Biomechanic rationale:** Backward extension uses shorter posterior-chain arcs without the large anti-gravity moment of forward flexion; raw hold tremor should present as **tighter, steadier** SD than flexion while still varying by age/activity.

**Current path:** `[derive_profile_params](src/mlframework/profile.py)` maps activity + sarcopenia → `noise_amplitude_rad` (global). Flexion 1000-sample EDA: mean STABILITY ~**1.65–1.70** (BMI bands). Target extension hold_peak σ ≈ **0.6–1.8**.

**Implementation:** movement-level multiplier in `[config/movements.yaml](config/movements.yaml)`, applied **after** full profile derivation (smooth age/activity mapping preserved, amplitude reduced):

```yaml
extension:
  ...
  hold_tremor_scale: 0.58   # scales noise_amplitude_rad only for extension
```

Add helper in `[src/mlframework/profile.py](src/mlframework/profile.py)`:

```python
def apply_hold_tremor_scale(profile: ProfileParams, scale: float) -> ProfileParams:
    """Return copy with noise_amplitude_rad *= scale (extension posterior-chain steadiness)."""
```

`[scripts/run_extension.py](scripts/run_extension.py)` calls:

```python
profile = derive_profile_params(demo)
scale = float(cfg.get("hold_tremor_scale", 1.0))
if scale != 1.0:
    profile = apply_hold_tremor_scale(profile, scale)
```

- **Do not** lower global `[profiles.yaml](config/profiles.yaml)` activity noise (would break flexion/abduction).
- **Do not** add extension-specific jerk filtering on holds (would re-smooth STABILITY).
- Tune `hold_tremor_scale` (start **0.55–0.60**) so 3-sample smoke + 1000-sample EDA land in σ ≈ 0.6–1.8 sedentary-to-active spread.
- Manifest + README note: extension STABILITY intentionally lower than flexion for ML discrimination of forward vs backward sagittal signatures.

## 2. Config: `extension` in `[config/movements.yaml](config/movements.yaml)`

```yaml
extension:
  id: extension
  name: Extension
  primary_kinematic_axis: sagittal_pitch
  healthy_rom_deg: [25, 50]
  clinical:
    bmi_threshold: 30
    bmi_cap_max_deg: 45
    bmi_reduction_fraction: 0.2
  athlete_bump:
    activity: active
    bmi_max: 25
    rom_max_deg: 52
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
  coord_sign: 1
  angle_sign: -1
  hold_tremor_scale: 0.58
```

## 3. Coordinate sign safeguard (user requirement)

**YAML mapping (correct):**

- `angle_sign: -1` → trajectory `0° → -ROM → 0°` on `theta_pitch_deg`
- `coord_sign: 1` → `arm_flex_r_deg = theta_pitch_deg / 1` → both negative at peak

**Explicit smoke-test validation** (in `[scripts/run_extension.py](scripts/run_extension.py)` after first sample, or small `scripts/validate_extension_signs.py`):

At `hold_peak` rows for sample 0:


| Check             | Pass condition                                  | Remedy if fail                    |
| ----------------- | ----------------------------------------------- | --------------------------------- |
| `theta_pitch_deg` | `< 0`                                           | —                                 |
| `arm_flex_r_deg`  | `< 0`                                           | —                                 |
| Sign agreement    | `sign(theta_pitch_deg) == sign(arm_flex_r_deg)` | flip `coord_sign` to `-1` in YAML |
| ROM               | `ROM ≈                                          | theta_pitch_deg                   |


Print on smoke run:

```
Sign check sample_0 hold_peak: theta_pitch=-38.2 arm_flex_r=-38.2 OK
```

If `theta_pitch_deg < 0` but `arm_flex_r_deg > 0`, abort with clear error before 1000-sample run.

## 4. Movement module

New `[src/mlframework/movements/extension.py](src/mlframework/movements/extension.py)`:

```python
def compute_extension_rom(demo, profile, rng=None):
    return compute_movement_rom("extension", demo, profile, rng)
```

Export in `[src/mlframework/movements/__init__.py](src/mlframework/movements/__init__.py)`.

## 5. Scripts

### `[scripts/run_extension.py](scripts/run_extension.py)`

Clone `[scripts/run_adduction.py](scripts/run_adduction.py)` with:

- `DATASET_DIR = datasets/extension`
- `hold_tremor_scale` applied to profile before simulation
- `angle_sign=-1`, `coord_sign` from config, `hardware_angle_key=theta_pitch_deg`
- Post-sample-0 sign validation (table above)
- Manifest fields: `hold_tremor_scale`, sign convention, STABILITY target band

### EDA

- Extend `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)`: add `"extension"` to `--movement` choices
- Add `[scripts/plot_extension_eda.py](scripts/plot_extension_eda.py)` thin wrapper

## 6. Documentation

Update `[README.md](README.md)`:

- Dataset D — Extension
- `theta_pitch_deg` negative = extension; `coord_sign: 1` / `angle_sign: -1`
- Extension holds steadier than flexion (`hold_tremor_scale`, target σ ~0.6–1.8)
- Rajagopal ±90° flexion/extension cap

## 7. Validation and execution

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python scripts/run_extension.py --samples 3 --seed 42
python scripts/run_extension.py --samples 1000 --seed 42
python scripts/plot_extension_eda.py
```

**Smoke-test checklist (3 samples):**

1. Sign: `theta_pitch_deg` and `arm_flex_r_deg` both negative at `hold_peak`, same sign
2. ROM magnitude ~25–50°
3. STABILITY at `hold_peak` in **~0.6–1.8** band (sedentary upper, active lower) — adjust `hold_tremor_scale` if needed

**Expected EDA (1000 samples):**


| Metric     | Expectation                                                               |
| ---------- | ------------------------------------------------------------------------- |
| ROM        | ~20–52°; correlates with age/BMI                                          |
| SPEED      | Strong link to `dynamic_velocity_factor` (same mechanics as flexion)      |
| STABILITY  | **0.6–1.8 typical**; sedentary > active; **mean below flexion (~1.7)**    |
| vs flexion | Lower ROM, lower STABILITY σ, distinguishable sagittal backward signature |


## Out of scope

- Unified `run_movement.py` CLI
- Changing Rajagopal coordinate ranges
- Re-generating flexion/abduction/abduction datasets

## File summary


| Action   | Files                                                                                                  |
| -------- | ------------------------------------------------------------------------------------------------------ |
| Add      | `extension` in `movements.yaml`, `movements/extension.py`, `run_extension.py`, `plot_extension_eda.py` |
| Extend   | `profile.py` (`apply_hold_tremor_scale`), `movements/__init__.py`, `plot_movement_eda.py`, `README.md` |
| Generate | `datasets/extension/` (1000 samples + `eda/*.png`)                                                     |


