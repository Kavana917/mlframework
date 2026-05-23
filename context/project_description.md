# Shoulder ML Framework — Project Description

This document is the authoritative, detailed description of what was implemented in **mlframework** (Phase 1): a synthetic shoulder-motion dataset generator built on the OpenSim Rajagopal full-body model, with demographics-driven patient profiles, six standard shoulder movements, hardware-aligned trajectories, and ML-ready metrics plus exploratory data analysis (EDA).

For quick start commands, see the repository root [`README.md`](../README.md).

---

## 1. Purpose and scope

### 1.1 Goal

Generate **labeled synthetic training data** for shoulder movement classification and regression. Each sample represents one simulated repetition of a single movement performed by a virtual patient with randomized anthropometrics and activity level. Outputs are designed to mirror **wearable / IMU hardware conventions** (signed roll, pitch, yaw angles) while being grounded in **OpenSim joint coordinates** and body kinematics.

### 1.2 Phase 1 deliverables (implemented)

| Dataset | ID | Movement | OpenSim DOF | Hardware angle column |
|---------|-----|----------|-------------|------------------------|
| A | `abduction` | Abduction | `arm_add_r` | `theta_roll_deg` (+) |
| B | `adduction` | Adduction | `arm_add_r` | `theta_roll_deg` (−) |
| C | `flexion` | Flexion | `arm_flex_r` | `theta_pitch_deg` (+) |
| D | `extension` | Extension | `arm_flex_r` | `theta_pitch_deg` (−) |
| E | `internal_rotation` | Internal rotation | `arm_rot_r` | `theta_yaw_deg` (+) |
| F | `external_rotation` | External rotation | `arm_rot_r` | `theta_yaw_deg` (−) |

Each dataset target size: **1000 samples** (default seed **42**), with **10 EDA PNG figures** under `datasets/<movement>/eda/`.

### 1.3 Out of scope (not implemented)

- Unified `run_movement.py` CLI (one script per movement instead).
- Re-generation of all datasets when a single movement config changes (manual per-script runs).
- Shared sign-validation utility across runners (~40 lines duplicated per movement with opposite-sign checks).
- Inverse dynamics, muscle activation, or contact simulation.
- Left shoulder / bilateral data.

---

## 2. High-level architecture

```mermaid
flowchart TB
  subgraph config [Configuration]
    profiles[profiles.yaml]
    movements[movements.yaml]
  end

  subgraph gen [Per-sample generation loop]
    demo[sample_demographics]
    prof[derive_profile_params]
    rom[compute_*_rom]
    traj[build_shoulder_arc + process_trajectory]
    sim[OpenSim prescribe_movement]
    sign[Sign validation sample 0]
    met[compute_metrics]
  end

  subgraph out [Outputs]
    csv[sample_XXXXX_trajectory.csv]
    json[sample_XXXXX.json]
    idx[index.csv]
    man[manifest.json]
    eda[eda/*.png]
  end

  profiles --> prof
  movements --> rom
  demo --> prof --> rom --> traj --> sim --> sign --> met
  met --> json
  sim --> csv
  met --> idx
  idx --> eda
```

**Pipeline modules** (`src/mlframework/`):

| Module | Role |
|--------|------|
| `config_loader.py` | Load YAML from `config/` relative to project root |
| `demographics.py` | Sample age, sex, height, BMI stratum → weight |
| `profile.py` | Map demographics → simulation parameters (noise, speed, sarcopenia) |
| `movements/abduction.py` | `compute_movement_rom()` + per-movement ROM wrappers |
| `movements/*.py` | Thin wrappers calling `compute_movement_rom("<id>", ...)` |
| `trajectory.py` | Arc protocol, Gaussian noise, Savitzky–Golay on dynamics only |
| `opensim_runner.py` | Scale model, prescribe coordinates, capture bodies |
| `scaling.py` | Mass scaling from height/weight |
| `metrics.py` | ROM, SPEED, STABILITY from trajectory rows |

**Entry scripts** (`scripts/`): `run_<movement>.py`, `plot_<movement>_eda.py`, shared `plot_movement_eda.py`, `setup_models.py`.

---

## 3. OpenSim model and simulation

### 3.1 Model

- **File:** `models/Rajagopal/Rajagopal2016.osim` (Rajagopal et al. full-body model).
- **Setup:** `python scripts/setup_models.py` downloads/places the model.
- **Scaling:** `scale_model_mass()` adjusts mass properties from sampled `height_cm` and `weight_kg`.
- **Working directory:** Model is loaded with `os.chdir` to the model parent directory so relative mesh paths resolve.

### 3.2 Prescribed kinematics (not forward dynamics)

The simulator does **not** integrate equations of motion over muscle forces. For each trajectory step:

1. Set **primary coordinate** from hardware angle via `coord_sign`.
2. Lock non-primary shoulder coordinates to YAML `locked_coords` (typically 0).
3. `model.realizePosition(state)` and record body poses.

This yields deterministic, repeatable joint and body trajectories suitable for dataset generation at scale.

### 3.3 Rajagopal joint limits (important for ROM sampling)

| Coordinate | Typical limit | Impact |
|------------|---------------|--------|
| `arm_add_r` | Wide coronal range | Abduction ROM ~150–175° sampled |
| `arm_flex_r` | **±90°** | Flexion ROM capped ~65–88°; extension ~25–50° |
| `arm_rot_r` | **±90°** | Internal ~50–85°; external ~45–80° sampled as magnitude, applied negative for external |

ROM is always sampled as a **positive magnitude** in YAML; **direction** is applied via `angle_sign` (±1) on the trajectory builder.

### 3.4 Hardware ↔ OpenSim sign conventions

**Coronal (roll / adduction–abduction):**

- Rajagopal: `arm_add_r` **positive = adduction**, negative = abduction.
- Hardware: `theta_roll_deg` **positive = abduction**, negative = adduction.
- Bridge: `coord_sign: -1` → `arm_add_r_deg = -theta_roll_deg`.

**Sagittal (pitch / flexion–extension):**

- `arm_flex_r` and `theta_pitch_deg` use `coord_sign: +1` (same sign).
- Flexion: `angle_sign: +1` (0 → +ROM).
- Extension: `angle_sign: -1` (0 → −ROM).

**Axial (yaw / internal–external rotation):**

- `arm_rot_r` and `theta_yaw_deg` use `coord_sign: +1`.
- Internal rotation: `angle_sign: +1` (positive peak at `hold_peak`).
- External rotation: `angle_sign: -1` (negative peak at `hold_peak`).

### 3.5 Sign validation (smoke test on sample 0)

Before bulk generation, each `run_*.py` validates **sample 0** at `hold_peak`:

| Movement | Expected `hardware_angle` | Expected `primary_coord_deg` | On failure |
|----------|---------------------------|------------------------------|------------|
| Extension | &lt; 0 | &lt; 0 | Abort; try `coord_sign: -1` |
| External rotation | &lt; 0 | &lt; 0 | Abort; try `coord_sign: -1` |
| Internal rotation | &gt; 0 | &gt; 0 | Abort; try `coord_sign: -1` |

Example pass line:

```text
Sign check sample_00000 hold_peak: theta_yaw_deg=-41.8 arm_rot_r_deg=-41.8 OK
```

### 3.6 Tracked bodies

All movements record **right humerus and radius** ground positions and 3×3 rotation matrices:

- `humerus_r_pos_x/y/z`, `humerus_r_R0` … `R8`
- `radius_r_pos_x/y/z`, `radius_r_R0` … `R8`

---

## 4. Trajectory protocol

### 4.1 Phase structure (60 steps default)

Configured per movement in `movements.yaml`:

- `hold_steps: 10`
- `dynamic_steps: 15`
- `dt: 0.02` s (base timestep for hold phases)

**Total steps:** `3 × hold_steps + 2 × dynamic_steps` = **60**.

| Phase | Steps | Target angle |
|-------|-------|----------------|
| `hold_start` | 10 | 0° (neutral + noise) |
| `dynamic_up` | 15 | Linear ramp 0 → peak |
| `hold_peak` | 10 | Peak ROM (± per `angle_sign`) |
| `dynamic_down` | 15 | Linear ramp peak → 0 |
| `hold_end` | 10 | 0° (neutral + noise) |

Built by `build_shoulder_arc_trajectory_deg(rom_deg, hold_steps, dynamic_steps, angle_sign)`.

### 4.2 Noise and filtering

1. **Gaussian tremor** on **all** phases: `add_noise(..., noise_amplitude_rad, rng)` — amplitude in radians, applied in degrees.
2. **Savitzky–Golay** smoothing via `apply_jerk_filter` on **`dynamic_up` and `dynamic_down` segments only** (`_filter_dynamic_segments_only`).
3. **Hold phases are not jerk-filtered** so `hold_peak` retains tremor for a meaningful **STABILITY** metric.

### 4.3 Phase-specific timing (SPEED diversity)

`step_dt_seconds()` in `opensim_runner.py`:

- **Hold phases:** `dt = base_dt` (0.02 s).
- **Dynamic phases:** `dt = base_dt / dynamic_velocity_factor` (faster ramps when factor is high).

This ties simulated angular velocity to profile **activity** and **age/sarcopenia**, avoiding a bug where everyone clustered at ~320–410°/s regardless of demographics.

### 4.4 Extension-specific hold tremor

Extension applies `hold_tremor_scale: 0.58` in YAML; `run_extension.py` calls `apply_hold_tremor_scale(profile, scale)` to reduce hold noise vs flexion. Target STABILITY ~0.6–1.8° σ vs flexion ~1.4–2.0°.

Internal and external rotation use **full** profile noise (no scale), comparable STABILITY ~1.6–1.7° mean at 1000 samples.

---

## 5. Demographics and patient profiles

### 5.1 Demographics sampling (`demographics.py`, `profiles.yaml`)

Order of sampling:

1. **Age:** uniform in [18, 80].
2. **Sex:** M or F.
3. **Height:** sex-specific truncated Gaussian (cm).
4. **BMI stratum:** weighted choice — normal 38%, overweight 32%, obese 30%.
5. **Weight:** `weight_kg = BMI × (height_m)²` (consistent anthropometrics).

Activity level: `sedentary`, `moderate`, or `active`.

### 5.2 Profile parameters (`profile.py`)

`derive_profile_params(demo)` returns `ProfileParams`:

| Field | Meaning |
|-------|---------|
| `bmi` | Computed from height/weight |
| `strength_decay` | 1.0 if age ≤ 40; linear decline after (ROM multiplier) |
| `sarcopenia_years` | `max(0, age - 40)` |
| `noise_amplitude_rad` | Activity base + age-linked tremor |
| `jerk_filter_passes` | Activity base; −1 pass if age ≥ 58 |
| `dynamic_velocity_factor` | Activity × age-scaled blend (drives ramp speed) |

**Strength decay** (`profiles.yaml`): plateau until age 40, then `0.01` per year, clamped to [0.55, 1.0].

**Activity table** (sedentary / moderate / active): controls noise (0.04 / 0.02 / 0.008 rad), jerk passes (3 / 2 / 1), and velocity factor (0.38 / 1.0 / 2.15).

---

## 6. Range of motion (ROM) sampling

`compute_movement_rom(movement_id, demo, profile, rng)` in `movements/abduction.py`:

1. Start at midpoint `(lo + hi) / 2` of `healthy_rom_deg` from `movements.yaml` (deterministic expected ROM for the profile band; no per-sample uniform draw).
2. Multiply by `profile.strength_decay` (age-related capacity).

Datasets used for k-NN training should be regenerated with `scripts/regenerate_all_datasets.py` whenever this ROM logic changes, so `index.csv` `rom_target_deg` labels match inference.
3. If `bmi >= bmi_threshold` (30): reduce by `bmi_reduction_fraction` (20%) and cap at `bmi_cap_max_deg`.
4. **Athlete bump:** if `activity == active` and `bmi < bmi_max`, allow up to `rom_max_deg` with slight boost (`min(rom_max, rom × 1.05)`).

Per-movement ROM bands (healthy sampling, before decay):

| Movement | `healthy_rom_deg` | BMI cap | Athlete max |
|----------|-------------------|---------|-------------|
| Abduction | [150, 175] | 150 | 175 |
| Adduction | [30, 50] | 45 | 52 |
| Flexion | [65, 88] | 85 | 90 |
| Extension | [25, 50] | 45 | 52 |
| Internal rotation | [50, 85] | 80 | 90 |
| External rotation | [45, 80] | 75 | 85 |

---

## 7. Metrics (ML labels)

Computed in `metrics.py` from each trajectory CSV using the movement’s `hardware_angle_key`.

### 7.1 ROM (Range of Motion)

```text
ROM = max_t |θ_hardware(t)|
```

Uses peak absolute hardware angle so **negative arcs** (adduction, extension, external rotation) report positive ROM magnitude.

### 7.2 SPEED

```text
SPEED = max |dθ/dt|  (deg/s)
```

Only on steps where **both** step `i` and `i-1` are in `dynamic_up` or `dynamic_down`. This **excludes** hold→ramp edges that previously inflated or distorted speed statistics.

Strong empirical correlation with `dynamic_velocity_factor` (r often ~0.9+).

### 7.3 STABILITY

```text
STABILITY = SD(θ_hardware) during hold_peak
```

Also stored per hold: `stability_sd_start`, `stability_sd_peak`, `stability_sd_end`. Primary label uses **peak hold** only.

Correlates with `noise_amplitude_rad` (higher noise → higher SD).

---

## 8. Per-movement configuration summary

Full definitions: [`config/movements.yaml`](../config/movements.yaml).

| Movement | `primary_coord` | `hardware_angle_key` | `coord_sign` | `angle_sign` | Extra |
|----------|-----------------|----------------------|--------------|--------------|-------|
| Abduction | `arm_add_r` | `theta_roll_deg` | −1 | +1 (default) | `abduction_sign: -1` legacy alias |
| Adduction | `arm_add_r` | `theta_roll_deg` | −1 | −1 | Locks flex/rot 0 |
| Flexion | `arm_flex_r` | `theta_pitch_deg` | +1 | +1 | |
| Extension | `arm_flex_r` | `theta_pitch_deg` | +1 | −1 | `hold_tremor_scale: 0.58` |
| Internal rotation | `arm_rot_r` | `theta_yaw_deg` | +1 | +1 | Locks add/flex 0 |
| External rotation | `arm_rot_r` | `theta_yaw_deg` | +1 | −1 | Locks add/flex 0 |

**Movement pairs** (same DOF, opposite sign): abduction/adduction, flexion/extension, internal/external rotation — enables ML models to learn direction on shared channels.

---

## 9. Dataset outputs

### 9.1 Directory layout

```text
datasets/<movement_id>/
  samples/
    sample_00000.json
    sample_00000_trajectory.csv
    ...
  index.csv          # flat table, one row per sample
  manifest.json      # run metadata + metric definitions
  eda/
    01_distributions.png
    ...
    10_anthropometrics_correlation_bars.png
```

### 9.2 Trajectory CSV columns

Every row includes at minimum:

- `time`, `step`, `phase`
- `hardware_angle_key` (e.g. `theta_yaw_deg`)
- `primary_coord` (radians), `primary_coord_deg`
- Tracked body positions and rotation matrix elements

### 9.3 Per-sample JSON

Contains:

- Demographics: `age`, `sex`, `height_cm`, `weight_kg`, `activity_level`
- `profile`: full `ProfileParams` dict
- `rom_target_deg`: sampled target before simulation noise/clamp
- `metrics`: ROM, SPEED, STABILITY (+ hold SD breakdown)
- `trajectory_csv`: relative path
- `n_steps`: typically 60

### 9.4 Index CSV columns

Flattened for EDA and ML: demographics, profile drivers (`bmi`, `strength_decay`, `sarcopenia_years`, `noise_amplitude_rad`, `jerk_filter_passes`, `dynamic_velocity_factor`), `rom_target_deg`, `ROM`, `SPEED`, `STABILITY`, stability sub-metrics, `trajectory_csv`.

### 9.5 Manifest JSON

Documents movement id, seed, coordinate conventions, `angle_sign` / `coord_sign`, step counts, strength-decay narrative, trajectory processing rules, and metric definitions for reproducibility.

---

## 10. Exploratory data analysis (EDA)

### 10.1 Shared engine

[`scripts/plot_movement_eda.py`](../scripts/plot_movement_eda.py) implements `run_eda(index_path, out_dir, movement_label, expected_samples)`.

Thin wrappers: `plot_abduction_eda.py`, …, `plot_external_rotation_eda.py`.

CLI alternative:

```powershell
python scripts/plot_movement_eda.py --movement external_rotation
```

### 10.2 Ten figures per movement

| File | Content |
|------|---------|
| `01_distributions.png` | Histograms of ROM, SPEED, STABILITY |
| `02_age_vs_metrics.png` | Scatter: age vs three metrics |
| `03_activity_boxplots.png` | ROM/SPEED/STABILITY by activity |
| `04_bmi_vs_metrics.png` | BMI vs metrics |
| `05_profile_drivers.png` | Profile parameters vs metrics |
| `06_correlation_heatmap.png` | Correlation matrix subset |
| `07_age_by_activity_facets.png` | Faceted age trends |
| `08_height_weight_vs_metrics.png` | Anthropometrics vs metrics |
| `09_bmi_stratified_boxplots.png` | BMI &lt;30 vs ≥30 |
| `10_anthropometrics_correlation_bars.png` | Height/weight/BMI correlation bars |

Console summary prints top correlations and BMI-stratified means.

### 10.3 External rotation EDA (1000 samples, seed 42) — reference

Observed after full generation:

- **ROM:** ~25–85° (mean ~54°); strong `rom_target_deg` correlation (r ≈ 0.99); age/BMI negative.
- **SPEED:** r ≈ +0.93 with `dynamic_velocity_factor`.
- **STABILITY:** mean ~1.68°; r ≈ +0.88 with `noise_amplitude_rad`.
- **Sign check:** `theta_yaw_deg` and `arm_rot_r_deg` both negative at `hold_peak` on sample 0.

---

## 11. How to run

### 11.1 Environment

```powershell
cd c:\Users\Dell\Downloads\mlframework
python -m pip install -r requirements.txt
python scripts/setup_models.py
$env:PYTHONPATH="src"
```

**Dependencies:** `opensim>=4.6`, `numpy`, `scipy`, `pyyaml`, `pandas`, `matplotlib`.

### 11.2 Generate one movement

```powershell
python -u scripts/run_external_rotation.py --samples 1000 --seed 42
```

Smoke test (3 samples) before long runs:

```powershell
python scripts/run_external_rotation.py --samples 3 --seed 42
```

**Note:** Short smoke runs **overwrite** `index.csv` on the same dataset path; re-run 1000 samples after validation.

### 11.3 Plot EDA

```powershell
python scripts/plot_external_rotation_eda.py
```

Generation of 1000 OpenSim samples takes on the order of **20–25 minutes** per movement on typical hardware.

---

## 12. Design decisions and bug fixes (history)

These behaviors were intentional fixes during implementation:

1. **SPEED clustering:** Per-activity `dynamic_velocity_factor` plus sarcopenia scaling; dynamic phases use shorter `dt` when factor is high.
2. **SPEED edge artifact:** Metric uses only interior dynamic→dynamic steps (both adjacent phases in `DYNAMIC_PHASES`).
3. **STABILITY vs activity:** Jerk filter excluded from holds so sedentary vs active differ in hold tremor, not only in smoothed ramps.
4. **Demographics consistency:** Weight derived from sampled BMI and height, not independent draws.
5. **Peak-|θ| ROM:** Single metric definition works for positive and negative movement arcs.
6. **Extension holds:** `hold_tremor_scale` separates extension STABILITY distribution from flexion on the same DOF.
7. **Axial pair:** Internal (+) and external (−) on `theta_yaw_deg` share channel but opposite sign for classification features.

---

## 13. Source file map

```text
mlframework/
├── config/
│   ├── movements.yaml      # All six movements
│   └── profiles.yaml       # Demographics + activity + sarcopenia
├── context/
│   └── project_description.md   # This file
├── datasets/
│   ├── abduction/
│   ├── adduction/
│   ├── flexion/
│   ├── extension/
│   ├── internal_rotation/
│   └── external_rotation/
├── models/Rajagopal/
│   └── Rajagopal2016.osim
├── scripts/
│   ├── run_*.py            # Six generators
│   ├── plot_movement_eda.py
│   ├── plot_*_eda.py       # Six wrappers
│   └── setup_models.py
├── src/mlframework/
│   ├── demographics.py
│   ├── profile.py
│   ├── trajectory.py
│   ├── opensim_runner.py
│   ├── metrics.py
│   ├── scaling.py
│   ├── config_loader.py
│   └── movements/
│       ├── abduction.py    # compute_movement_rom + wrappers
│       ├── adduction.py
│       ├── flexion.py
│       ├── extension.py
│       ├── internal_rotation.py
│       └── external_rotation.py
└── README.md
```

---

## 14. Using this data for ML

**Suggested inputs:**

- Time series: `theta_*_deg` columns (+ optional body kinematics).
- Tabular: `index.csv` profile and demographics + ROM/SPEED/STABILITY labels.

**Suggested tasks:**

- Movement classification (6 classes, or 3 axis pairs).
- Regression: predict ROM, SPEED, or STABILITY from demographics/profile.
- Direction/sign detection on shared hardware channels (roll, pitch, yaw).

**Train/val split:** Use `--seed` for reproducibility; consider held-out seeds or subject-level splits if combining movements (sample IDs are independent per dataset, not across movements).

---

## 15. Version note

This description reflects the repository state after **Dataset F (external rotation)** was added, completing six shoulder movements on a shared pipeline. Update this file when new movements, metrics, or pipeline changes are introduced.
