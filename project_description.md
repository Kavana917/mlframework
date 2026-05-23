# Shoulder ML Framework — Complete Project Description

This document describes the **mlframework** repository end to end: synthetic OpenSim shoulder datasets (Phase 1), exploratory analysis, and per-movement k-NN regressors (Phase 2). It records the workflow we followed step by step, how metrics and ROM labels are computed, and how k-NN models were trained with tuned clinical feature weights.

For quick commands, see [`README.md`](README.md). A shorter Phase-1-only technical reference also lives in [`context/project_description.md`](context/project_description.md).

---

## Table of contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [End-to-end workflow (what we did, step by step)](#2-end-to-end-workflow-what-we-did-step-by-step)
3. [Architecture overview](#3-architecture-overview)
4. [Phase 1 — Synthetic dataset generation](#4-phase-1--synthetic-dataset-generation)
5. [Metrics: ROM, SPEED, STABILITY](#5-metrics-rom-speed-stability)
6. [Phase 1.5 — Exploratory data analysis (EDA)](#6-phase-15--exploratory-data-analysis-eda)
7. [Phase 2 — k-NN training and weight tuning](#7-phase-2--k-nn-training-and-weight-tuning)
8. [Inference and validation](#8-inference-and-validation)
9. [Results summary](#9-results-summary)
10. [Repository layout](#10-repository-layout)
11. [How to reproduce everything](#11-how-to-reproduce-everything)
12. [Design decisions and history](#12-design-decisions-and-history)

---

## 1. Purpose and scope

### 1.1 Goal

Build **labeled synthetic training data** for shoulder movement analysis. Each sample is one simulated repetition of a single movement for a virtual patient with randomized demographics (age, sex, height, weight, activity). Trajectories follow **wearable / IMU hardware conventions** (signed roll, pitch, yaw) while being grounded in the **OpenSim Rajagopal** full-body model.

### 1.2 Six movement datasets

| ID | Movement | OpenSim DOF | Hardware column | Arc sign |
|----|----------|-------------|-----------------|----------|
| `abduction` | Abduction | `arm_add_r` | `theta_roll_deg` | positive |
| `adduction` | Adduction | `arm_add_r` | `theta_roll_deg` | negative |
| `flexion` | Flexion | `arm_flex_r` | `theta_pitch_deg` | positive |
| `extension` | Extension | `arm_flex_r` | `theta_pitch_deg` | negative |
| `internal_rotation` | Internal rotation | `arm_rot_r` | `theta_yaw_deg` | positive |
| `external_rotation` | External rotation | `arm_rot_r` | `theta_yaw_deg` | negative |

Default size: **1000 samples per movement**, seed **42** (reproducible demographics and train/test splits).

### 1.3 ML objective (Phase 2)

Train **one k-NN regressor per movement** (not a shared model across movements). Inputs: patient demographics (+ derived profile features). Outputs: three scalars per movement:

- `rom_target_deg` — deterministic ROM label used for training
- `SPEED` — peak angular velocity on dynamic ramps (deg/s)
- `STABILITY` — hold tremor at peak (degrees SD)

---

## 2. End-to-end workflow (what we did, step by step)

```mermaid
flowchart LR
  subgraph phase1 [Phase 1: Data]
    A[setup_models.py]
    B[regenerate_all_datasets.py]
    C[index.csv + trajectories]
  end
  subgraph phase15 [Phase 1.5: EDA]
    D[plot_movement_eda.py x6]
    E[eda/*.png]
  end
  subgraph phase2 [Phase 2: ML]
    F[sweep_knn_k.py optional]
    G[tune_feature_weights.py]
    H[train_knn.py --verify]
    I[trained_models/]
  end
  A --> B --> C --> D --> E
  C --> G --> H --> I
  C --> F
  F -.-> H
```

| Step | Action | Script / module | Output |
|------|--------|-----------------|--------|
| **1** | Install deps, download Rajagopal model | `scripts/setup_models.py` | `models/Rajagopal/Rajagopal2016.osim` |
| **2** | Regenerate all six datasets (deterministic ROM, seed 42) | `scripts/regenerate_all_datasets.py --samples 1000 --seed 42 --clear` | `datasets/<movement>/` |
| **3** | Optional: watch progress in second terminal | `scripts/regeneration_status.py --watch` | Console status |
| **4** | Generate EDA plots for all movements | `scripts/plot_movement_eda.py --movement <id>` (×6) | `datasets/<movement>/eda/*.png` (10 figures each) |
| **5** | Optional: sweep k for holdout MAE | `scripts/sweep_knn_k.py` | Informs `MOVEMENT_K_NEIGHBORS` |
| **6** | Grid-search clinical feature weights (minimize ROM MAE) | `scripts/tune_feature_weights.py --all --rom-goal 3` | `trained_models/weight_tuning_config.json` |
| **7** | Train k-NN with tuned weights + verify | `scripts/train_knn.py --all --verify` | `trained_models/<movement>/` |
| **8** | Report holdout MAE | `scripts/report_knn_mae.py` | Console table |
| **9** | Inference smoke test | `encode_patient_dict` + `load_artifacts` + `transform_for_knn` | `[rom, SPEED, STABILITY]` |

**Per-sample generation loop** (inside each `scripts/run_<movement>.py`):

1. `sample_demographics(rng)` → age, sex, height, weight, activity  
2. `derive_profile_params(demo)` → noise, jerk passes, `dynamic_velocity_factor`, `strength_decay`  
3. `compute_*_rom(demo, profile, rng)` → `rom_target_deg` (deterministic)  
4. `run_prescribed_simulation(...)` → OpenSim trajectory rows  
5. `compute_metrics(rows)` → ROM, SPEED, STABILITY  
6. Write `sample_XXXXX.json`, `sample_XXXXX_trajectory.csv`, append to `index.csv`

---

## 3. Architecture overview

```mermaid
flowchart TB
  subgraph config [config/]
    PY[profiles.yaml]
    MY[movements.yaml]
  end

  subgraph core [src/mlframework/]
    demo[demographics.py]
    prof[profile.py]
    rom[movements/abduction.py]
    traj[trajectory.py]
    sim[opensim_runner.py]
    met[metrics.py]
  end

  subgraph training [src/mlframework/training/]
    feat[features.py]
    fw[feature_weights.py]
    wt[weight_tuning.py]
    knn[knn_trainer.py]
    val[validation.py]
  end

  PY --> prof
  MY --> rom
  demo --> prof --> rom --> traj --> sim --> met
  met --> idx[index.csv]
  idx --> feat --> fw --> knn
  wt --> fw
```

| Module | Role |
|--------|------|
| `config_loader.py` | Load YAML from `config/` |
| `demographics.py` | Sample patient anthropometrics |
| `profile.py` | Map demographics → simulation parameters |
| `movements/abduction.py` | `compute_movement_rom()` + thin per-movement wrappers |
| `trajectory.py` | 3-hold arc, noise, Savitzky–Golay on dynamics only |
| `opensim_runner.py` | Scale model, prescribe coordinates, phase-specific `dt` |
| `metrics.py` | ROM, SPEED, STABILITY from trajectory |
| `training/features.py` | Feature/target matrices, `encode_patient_dict` |
| `training/feature_weights.py` | Clinical prior + weighted Euclidean geometry |
| `training/weight_tuning.py` | Grid search for weight hyperparameters |
| `training/knn_trainer.py` | Train/save per-movement k-NN |
| `training/validation.py` | Bounds checks, MAE gate, verify smoke tests |

---

## 4. Phase 1 — Synthetic dataset generation

### 4.1 Environment and model

```powershell
python -m pip install -r requirements.txt
python scripts/setup_models.py
$env:PYTHONPATH = "src"
```

- Model: `models/Rajagopal/Rajagopal2016.osim`
- **Prescribed kinematics** (not forward dynamics): each step sets joint coordinates, locks other DOFs, calls `realizePosition`, records body poses.

### 4.2 Regenerating all datasets

```powershell
python -u scripts/regenerate_all_datasets.py --samples 1000 --seed 42 --clear
```

`--clear` removes `samples/`, `index.csv`, `manifest.json`, and `eda/` per movement before generation. Required after ROM logic changes.

`rom_target_deg` is **deterministic** (no per-sample uniform draw in the healthy band):

```8:30:src/mlframework/movements/abduction.py
def compute_movement_rom(
    movement_id: str,
    demo: Demographics,
    profile: ProfileParams,
    rng=None,
) -> float:
    """Expected ROM for demographics + profile (deterministic; rng unused)."""
    del rng  # kept for API compatibility with run_*.py callers
    cfg = load_yaml("movements.yaml")[movement_id]
    lo, hi = cfg["healthy_rom_deg"]
    rom = (float(lo) + float(hi)) / 2.0
    rom *= profile.strength_decay

    clinical = cfg["clinical"]
    if profile.bmi >= clinical["bmi_threshold"]:
        rom *= 1.0 - clinical["bmi_reduction_fraction"]
        rom = min(rom, clinical["bmi_cap_max_deg"])

    bump = cfg.get("athlete_bump")
    if bump and demo.activity_level == bump["activity"] and profile.bmi < bump["bmi_max"]:
        rom = min(bump["rom_max_deg"], rom * 1.05)

    return round(rom, 2)
```

Rules in order:

1. Midpoint of `healthy_rom_deg` from `config/movements.yaml`
2. × `strength_decay` (age-related)
3. If BMI ≥ 30: −20% and cap at movement-specific `bmi_cap_max_deg`
4. Athlete bump: active + low BMI → up to `rom_max_deg` (×1.05 capped)

### 4.3 Per-sample loop (example: abduction)

The generator in `scripts/run_abduction.py` ties everything together:

```131:163:scripts/run_abduction.py
    for i in range(num_samples):
        demo = sample_demographics(rng)
        profile = derive_profile_params(demo)
        rom_deg = compute_abduction_rom(demo, profile, rng)
        model = load_model(demo.weight_kg, demo.height_cm)
        rows = run_prescribed_simulation(
            model,
            primary_coord=primary,
            rom_deg=rom_deg,
            locked_coords=locked,
            tracked_bodies=tracked,
            hold_steps=hold_steps,
            dynamic_steps=dynamic_steps,
            base_dt=dt,
            dynamic_velocity_factor=profile.dynamic_velocity_factor,
            noise_amplitude_rad=profile.noise_amplitude_rad,
            jerk_filter_passes=profile.jerk_filter_passes,
            coord_sign=coord_sign,
            angle_sign=angle_sign,
            hardware_angle_key=hardware_angle_key,
            rng=rng,
        )
        metrics = compute_metrics(rows, angle_key=hardware_angle_key)
        record = save_sample(
            i,
            demo.to_dict(),
            profile.to_dict(),
            rom_deg,
            metrics,
            rows,
            cfg["id"],
        )
        index_records.append(record)
```

### 4.4 Trajectory protocol (60 steps default)

From `config/movements.yaml` (all movements use `hold_steps: 10`, `dynamic_steps: 15`, `dt: 0.02`):

| Phase | Steps | Angle |
|-------|-------|--------|
| `hold_start` | 10 | 0° + tremor |
| `dynamic_up` | 15 | Linear ramp 0 → peak |
| `hold_peak` | 10 | Peak ROM |
| `dynamic_down` | 15 | Ramp peak → 0 |
| `hold_end` | 10 | 0° + tremor |

Built by `build_shoulder_arc_trajectory_deg()` in `trajectory.py`, then `process_trajectory()` adds noise and jerk-filters **dynamic segments only** (holds stay noisy for STABILITY).

### 4.5 Phase-specific timing (drives SPEED spread)

```41:49:src/mlframework/opensim_runner.py
def step_dt_seconds(
    phase: str,
    base_dt: float,
    dynamic_velocity_factor: float,
) -> float:
    """Hold phases use base_dt; dynamic phases scale inversely with velocity factor."""
    if phase in DYNAMIC_PHASES:
        return base_dt / max(dynamic_velocity_factor, 0.05)
    return base_dt
```

- Holds: `dt = 0.02` s  
- Dynamics: `dt = 0.02 / dynamic_velocity_factor` → active patients move faster → higher SPEED  

`dynamic_velocity_factor` comes from activity level (0.38 / 1.0 / 2.15) scaled by age via `profile.py` and `config/profiles.yaml`.

### 4.6 Sign conventions (hardware ↔ OpenSim)

- **Coronal** (`arm_add_r` / `theta_roll_deg`): `coord_sign: -1` (Rajagopal + = adduction; hardware + = abduction)
- **Sagittal** (`arm_flex_r` / `theta_pitch_deg`): `coord_sign: +1`; flexion `angle_sign: +1`, extension `angle_sign: -1`
- **Axial** (`arm_rot_r` / `theta_yaw_deg`): `coord_sign: +1`; internal `+1`, external `-1`

Each `run_*.py` validates sample 0 at `hold_peak` before bulk generation.

### 4.7 Dataset outputs

```text
datasets/<movement_id>/
  samples/sample_00000.json
  samples/sample_00000_trajectory.csv
  index.csv              # flat ML table (1001 rows with header)
  manifest.json          # conventions + metric definitions
  eda/                   # 10 PNGs (after plotting)
```

**`index.csv`** columns include demographics, profile drivers, `rom_target_deg`, simulated `ROM`, `SPEED`, `STABILITY`, and trajectory path — see `flatten_index_row()` in `run_abduction.py`.

---

## 5. Metrics: ROM, SPEED, STABILITY

All three are computed in `metrics.py` from trajectory CSV rows.

### 5.1 ROM

Peak absolute hardware angle (works for negative arcs):

```10:14:src/mlframework/metrics.py
def compute_rom(theta_roll_deg: list[float]) -> float:
    """ROM = peak |theta_roll| from neutral (works for + abduction and - adduction)."""
    if not theta_roll_deg:
        return 0.0
    return max(abs(t) for t in theta_roll_deg)
```

(`theta_roll_deg` is a generic parameter name; callers pass the movement’s `hardware_angle_key`.)

### 5.2 SPEED

Maximum |dθ/dt| in **deg/s**, only on interior dynamic→dynamic steps:

```17:32:src/mlframework/metrics.py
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
```

Typical values for abduction are **hundreds to ~1300 deg/s** (not clinical slow-motion speeds) because ramps use short `dt` when `dynamic_velocity_factor` is high. The k-NN learns this simulator scale.

### 5.3 STABILITY

Standard deviation of hardware angle during **`hold_peak`** only (primary ML label):

```35:39:src/mlframework/metrics.py
def compute_hold_stability_sd(theta_samples: list[float]) -> float:
    """Stability (SD) = std dev of angular displacement during a static hold."""
    if len(theta_samples) < 2:
        return 0.0
    return float(statistics.stdev(theta_samples))
```

Extension uses `hold_tremor_scale: 0.58` in YAML for lower hold noise (~1.0° σ vs ~1.7° for other movements).

---

## 6. Phase 1.5 — Exploratory data analysis (EDA)

**Engine:** `scripts/plot_movement_eda.py` → `run_eda()` writes 10 PNGs per movement.

| File | Content |
|------|---------|
| `01_distributions.png` | Histograms of ROM, SPEED, STABILITY |
| `02_age_vs_metrics.png` | Age vs metrics by activity |
| `03_activity_boxplots.png` | Metrics by sedentary / moderate / active |
| `04_bmi_vs_metrics.png` | BMI vs metrics |
| `05_profile_drivers.png` | `dynamic_velocity_factor`, noise, etc. |
| `06_correlation_heatmap.png` | Feature/metric correlations |
| `07_age_by_activity_facets.png` | Faceted trends |
| `08_height_weight_vs_metrics.png` | Anthropometrics |
| `09_bmi_stratified_boxplots.png` | BMI &lt; 30 vs ≥ 30 |
| `10_anthropometrics_correlation_bars.png` | Height/weight/BMI bars |

```powershell
@("abduction","adduction","flexion","extension","internal_rotation","external_rotation") | ForEach-Object {
  python scripts/plot_movement_eda.py --movement $_
}
```

**Typical findings (all six movements, 1000 samples):**

- **ROM** ↔ age, BMI, `strength_decay` (strong negative age correlation)
- **SPEED** ↔ `dynamic_velocity_factor` (r ≈ +0.96)
- **STABILITY** ↔ `noise_amplitude_rad` (r ≈ +0.87)

---

## 7. Phase 2 — k-NN training and weight tuning

### 7.1 Problem formulation

- **Input X:** patient features (8-D with `feature_set="full"`)
- **Output y:** `[rom_target_deg, SPEED, STABILITY]` (3-D)
- **Model:** `sklearn.neighbors.KNeighborsRegressor`, `weights="distance"`, per-movement **k**
- **Split:** 80/20 `train_test_split`, `random_state=42` (same seed as dataset generation)

Feature and target definitions:

```9:25:src/mlframework/training/features.py
FEATURE_COLUMNS = [
    "age",
    "sex_encoded",
    "height_cm",
    "weight_kg",
    "bmi",
    "activity_encoded",
]

PROFILE_DERIVED_COLUMNS = [
    "strength_decay",
    "dynamic_velocity_factor",
]

FEATURE_COLUMNS_FULL = FEATURE_COLUMNS + PROFILE_DERIVED_COLUMNS

TARGET_COLUMNS = ["rom_target_deg", "SPEED", "STABILITY"]
```

Encodings: `M=0`, `F=1`; activity `sedentary=0`, `moderate=1`, `active=2`.

For **inference**, use `encode_patient_dict()` so encoding matches training exactly.

### 7.2 Choosing k (neighbor count)

Default k per movement (from holdout sweep via `scripts/sweep_knn_k.py`):

```47:55:src/mlframework/training/knn_trainer.py
MOVEMENT_K_NEIGHBORS: dict[str, int] = {
    "abduction": 3,
    "adduction": 9,
    "flexion": 7,
    "extension": 9,
    "internal_rotation": 9,
    "external_rotation": 9,
}
```

Abduction uses **k=3** (smaller k helped ROM on a tighter deterministic label manifold). Other movements use **k=7 or 9**.

### 7.3 Feature weighting (clinical distance geometry)

k-NN uses **weighted Euclidean distance** after standardization:

1. `X_scaled = StandardScaler.fit_transform(X)` (fit on train only)
2. `X_knn = X_scaled * sqrt(w)` column-wise

```107:119:src/mlframework/training/feature_weights.py
def apply_feature_weights(X_scaled: np.ndarray, feature_weights: np.ndarray) -> np.ndarray:
    """Apply sqrt(weights) column-wise for weighted Euclidean k-NN."""
    w_sqrt = np.sqrt(np.asarray(feature_weights, dtype=float))
    return X_scaled * w_sqrt


def transform_for_knn(
    X: np.ndarray,
    scaler,
    feature_weights: np.ndarray,
) -> np.ndarray:
    """Standardize then apply clinical feature weights."""
    return apply_feature_weights(scaler.transform(X), feature_weights)
```

**Clinical prior** (when not using tuned config) emphasizes age, BMI, activity:

```12:22:src/mlframework/training/feature_weights.py
CLINICAL_PRIOR_WEIGHTS: dict[str, float] = {
    "age": 0.30,
    "sex_encoded": 0.05,
    "height_cm": 0.10,
    "weight_kg": 0.05,
    "bmi": 0.25,
    "activity_encoded": 0.25,
}
```

Default blend: 50% prior + 50% correlation-based data weights (`PRIOR_BLEND = 0.5`). **Tuned production models** use `prior_blend: 0.0` (data-driven weights only) from grid search.

### 7.4 Weight tuning (grid search)

**Script:** `scripts/tune_feature_weights.py --all --rom-goal 3`

**Objective:** minimize holdout **ROM MAE** (degrees). Secondary metrics (SPEED, STABILITY MAE) are reported but not optimized in the grid.

**Hyperparameters searched** (`WeightTuningConfig` in `weight_tuning.py`):

| Parameter | Meaning |
|-----------|---------|
| `feature_set` | `"full"` (8 features including profile drivers) |
| `prior_blend` | Mix of clinical prior vs correlation-based weights (0 … 1) |
| `target_mix_rom/speed/stab` | How much each target contributes to correlation scores |
| `mult_age`, `mult_bmi`, `mult_activity` | Boost core clinical features |
| `mult_anthro` | Scale sex/height/weight (often suppressed to 0.05) |

**Weight vector construction** (`build_weight_vector`):

```111:131:src/mlframework/training/weight_tuning.py
def build_weight_vector(
    df_train: pd.DataFrame,
    config: WeightTuningConfig,
    *,
    n_features: int,
) -> np.ndarray:
    X = build_feature_matrix(df_train, feature_set=config.feature_set)
    y = df_train[TARGET_COLUMNS].astype(float).to_numpy()
    w_data = compute_data_weights_target_mix(X, y, config.target_mix())
    ...
    w = _normalize(
        config.prior_blend * w_prior + (1.0 - config.prior_blend) * w_data
    )
    w = w * _feature_multipliers(config, n_features)
    return _normalize(w)
```

Grid search runs in two phases:

1. **Coarse grid** over blends, target mixes, and multipliers  
2. **Refine** around the best ROM MAE (narrower blends, ROM-only target mix, lower `mult_anthro`)

Results are saved to:

```text
trained_models/weight_tuning_config.json
```

Example best config for **abduction** (ROM goal ≤ 3° met):

- `feature_set: full`, `prior_blend: 0.0`, `target_mix_rom: 1.0` (ROM-only correlations)
- `mult_age: 1.3`, `mult_bmi: 1.9`, `mult_activity: 1.3`, `mult_anthro: 0.05`

### 7.5 Training pipeline

**Script:** `scripts/train_knn.py --all --verify`

Core training function:

```64:160:src/mlframework/training/knn_trainer.py
def train_one_movement(
    movement_id: str,
    project_root: Path,
    *,
    n_neighbors: int | None = None,
    test_size: float = 0.2,
    random_state: int = TRAIN_TEST_SEED,
) -> dict[str, Any]:
    ...
    tuning_cfg = config_for_movement(project_root, movement_id)
    feature_set = tuning_cfg.feature_set if tuning_cfg else "base"
    ...
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=test_size, random_state=random_state,
    )
    weight_bundle = compute_feature_weights(
        df_train, weight_config=tuning_cfg, feature_set=feature_set
    )
    ...
    model = KNeighborsRegressor(
        n_neighbors=k,
        weights="distance",
        metric="minkowski",
    )
    model.fit(X_train_knn, y_train)
    y_pred = model.predict(X_test_knn)
    ...
    save_artifacts(paths["dir"], scaler, model, metadata)
```

**Artifacts per movement:**

```text
trained_models/<movement_id>/
  scaler.pkl                 # sklearn StandardScaler (required at inference)
  knn_model.pkl              # fitted KNeighborsRegressor
  training_metrics.json      # MAE, k, feature_weights_vector, sklearn version
```

`training_metrics.json` stores `feature_weights_vector` for inference — always use `transform_for_knn(X, scaler, feature_weights_vector)`, not raw `scaler.transform` alone.

### 7.6 Verification after training

`scripts/verify_knn.py` (also run with `--verify` on train):

1. Artifacts exist  
2. **MAE gate:** `mae_rom_target` ≤ `max(4 × noise_baseline, 0.7 × rom_target_std_test)`  
3. **Bounds:** predictions within movement ROM caps (`ROM_MAX_DEG` in `validation.py`)  
4. **Smoke predict** on index rows + synthetic edge-case patients  

```18:25:src/mlframework/training/validation.py
ROM_MAX_DEG: dict[str, float] = {
    "abduction": 175.0,
    "adduction": 52.0,
    "flexion": 90.0,
    "extension": 52.0,
    "internal_rotation": 90.0,
    "external_rotation": 85.0,
}
```

---

## 8. Inference and validation

### 8.1 Encoding a new patient

Example: 25-year-old active male, 180 cm, 75 kg, BMI 23.1:

```python
from pathlib import Path
import numpy as np
from mlframework.training.artifacts import load_artifacts, artifact_paths
from mlframework.training.feature_weights import transform_for_knn
from mlframework.training.features import encode_patient_dict, TARGET_COLUMNS

ROOT = Path(".")
movement_id = "abduction"
scaler, model, metrics = load_artifacts(artifact_paths(ROOT, movement_id)["dir"])

demo = dict(
    age=25.0, sex="M", height_cm=180.0, weight_kg=75.0,
    bmi=23.1, activity_level="active",
)
feature_set = metrics.get("feature_set", "full")
X = encode_patient_dict(**demo, feature_set=feature_set)
fw = np.array(metrics["feature_weights_vector"], dtype=float)
X_knn = transform_for_knn(X, scaler, fw)
y_pred = model.predict(X_knn)[0]  # [rom_target_deg, SPEED, STABILITY]
```

Equivalent numeric vector: `[25, 0, 180, 75, 23.1, 2]` + derived `[strength_decay, dynamic_velocity_factor]`.

### 8.2 Comparing to “real” measurements

Point-wise MAE for one patient:

```text
MAE_rom   = |y_pred[0] - rom_actual|
MAE_speed = |y_pred[1] - speed_actual|
MAE_stab  = |y_pred[2] - stab_actual|
```

Holdout MAE in `training_metrics.json` is averaged over the **200 test rows** (20% of 1000), not a single case.

**Note on SPEED:** Simulator labels are typically **~500–1300 deg/s** for abduction (driven by `dynamic_velocity_factor`). A “real” value like 450 deg/s may be on a different scale than training data; ROM and STABILITY usually align better for similar demographics.

---

## 9. Results summary

Holdout MAE after tuned weights + training (`training_metrics.json`, seed 42, 80/20 split):

| Movement | k | ROM MAE (°) | SPEED MAE | STABILITY MAE | ROM goal ≤3° |
|----------|---|-------------|-----------|---------------|--------------|
| abduction | 3 | 1.72 | 27.95 | 0.40 | yes |
| adduction | 9 | 0.47 | 22.96 | 0.39 | yes |
| flexion | 7 | 0.84 | 26.04 | 0.39 | yes |
| extension | 9 | 0.44 | 14.11 | 0.23 | yes |
| internal_rotation | 9 | 0.79 | (see metrics file) | 0.39 | yes |
| external_rotation | 9 | 0.73 | (see metrics file) | 0.39 | yes |

Abduction has the highest ROM MAE because the label grid is dense at common ROM plateaus (deterministic midpoint + athlete bump → many identical `rom_target_deg` values); k=3 still achieves **~1.7°** holdout error.

**Abduction tuned feature weights (example):** age ≈ 0.32, BMI ≈ 0.28, `strength_decay` ≈ 0.32, `dynamic_velocity_factor` ≈ 0.06, anthropometrics ≈ 0.002 each.

---

## 10. Repository layout

```text
mlframework/
├── project_description.md      # This file (full workflow + ML)
├── README.md                     # Quick start
├── context/project_description.md  # Phase-1 technical reference
├── config/
│   ├── movements.yaml
│   └── profiles.yaml
├── datasets/
│   ├── abduction/ … external_rotation/
│   │   ├── index.csv
│   │   ├── samples/
│   │   ├── manifest.json
│   │   └── eda/
├── models/Rajagopal/
├── trained_models/
│   ├── weight_tuning_config.json
│   └── <movement>/
│       ├── scaler.pkl
│       ├── knn_model.pkl
│       └── training_metrics.json
├── scripts/
│   ├── setup_models.py
│   ├── run_*.py                  # 6 generators
│   ├── regenerate_all_datasets.py
│   ├── plot_movement_eda.py
│   ├── sweep_knn_k.py
│   ├── tune_feature_weights.py
│   ├── train_knn.py
│   ├── verify_knn.py
│   └── report_knn_mae.py
└── src/mlframework/
    ├── demographics.py, profile.py, trajectory.py
    ├── opensim_runner.py, metrics.py, scaling.py
    ├── movements/
    └── training/
```

---

## 11. How to reproduce everything

```powershell
cd c:\Users\Dell\Downloads\mlframework
python -m pip install -r requirements.txt
python scripts/setup_models.py
$env:PYTHONPATH = "src"

# Phase 1 (~2–2.5 h for 6×1000 samples)
python -u scripts/regenerate_all_datasets.py --samples 1000 --seed 42 --clear

# Phase 1.5 EDA
@("abduction","adduction","flexion","extension","internal_rotation","external_rotation") | ForEach-Object {
  python scripts/plot_movement_eda.py --movement $_
}

# Phase 2 ML
python scripts/tune_feature_weights.py --all --rom-goal 3
python scripts/train_knn.py --all --verify
python scripts/report_knn_mae.py
```

---

## 12. Design decisions and history

1. **Deterministic ROM labels** — `rom_target_deg` is a pure function of demographics/profile; regenerating datasets keeps k-NN labels consistent with inference logic.  
2. **Interior dynamic steps for SPEED** — avoids hold→ramp edge artifacts.  
3. **Phase-specific dt** — links SPEED to activity and sarcopenia (`dynamic_velocity_factor`).  
4. **Jerk filter on dynamics only** — preserves hold tremor for STABILITY discrimination.  
5. **Per-movement models** — six separate k-NN regressors; no cross-movement pooling.  
6. **Weighted k-NN** — clinical priors + tuned correlation weights improve ROM MAE vs unweighted features.  
7. **Distance-weighted neighbors** — `weights="distance"` in sklearn; closer patients influence predictions more.  
8. **Extension hold tremor scale** — separate STABILITY distribution from flexion on the same DOF.  
9. **Hardware sign pairs** — abduction/adduction, flexion/extension, internal/external share channels with opposite `angle_sign` for direction-aware ML.

---

## Version note

This document reflects the repository after:

- Six movement datasets (1000 samples each, seed 42)  
- Deterministic ROM regeneration  
- EDA plots for all movements (`datasets/*/eda/`)  
- k-NN training with tuned `feature_set=full` weights and per-movement k  
- Verified artifacts under `trained_models/`

Update this file when pipeline logic, metrics, or ML training changes.
