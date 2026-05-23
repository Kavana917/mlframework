# Shoulder ML Framework (OpenSim Synthetic Data)

Phase 1 generates synthetic shoulder datasets using the Rajagopal full-body model and patient profile variations (height, weight, age, sex, activity level):

- **Dataset A — Abduction** (`datasets/abduction/`)
- **Dataset B — Adduction** (`datasets/adduction/`)
- **Dataset C — Flexion** (`datasets/flexion/`)
- **Dataset D — Extension** (`datasets/extension/`)
- **Dataset E — Internal rotation** (`datasets/internal_rotation/`)
- **Dataset F — External rotation** (`datasets/external_rotation/`)

## Setup

```powershell
cd c:\Users\Dell\Downloads\mlframework
python -m pip install -r requirements.txt
python scripts/setup_models.py
```

## Generate datasets

`rom_target_deg` is **deterministic**: midpoint of the healthy ROM band × strength decay / BMI / athlete rules (`compute_movement_rom`). Regenerate **all six** movements together when that logic changes.

```powershell
$env:PYTHONPATH="src"
python -u scripts/regenerate_all_datasets.py --samples 1000 --seed 42 --clear
```

`--clear` wipes `samples/`, `index.csv`, `manifest.json`, and `eda/` per movement before generating (required after ROM logic changes).

Progress in the main terminal: timestamps + `[movement] [200/1000]` lines every ~20%. In a **second** terminal:

```powershell
python scripts/regeneration_status.py --watch
```

One movement at a time (always **`--seed 42`** for reproducible demographics and k-NN splits):

```powershell
python -u scripts/run_abduction.py --samples 1000 --seed 42
```

Same via wrapper (clears that movement first): `python -u scripts/regenerate_all_datasets.py --movement abduction --samples 1000 --seed 42 --clear`

OpenSim mesh warnings are suppressed during generation. Full regeneration is ~2–2.5 hours for 1000 samples × 6 movements.

## Trajectory protocol (hardware-aligned)

Each repetition uses **60 steps** (default: 10 hold + 15 dynamic × 2 ramps + 10 hold):

1. `hold_start` — 0° neutral  
2. `dynamic_up` — ramp to target ROM  
3. `hold_peak` — hold at peak  
4. `dynamic_down` — ramp to 0°  
5. `hold_end` — neutral hold  

**Hardware angles:**

| Movement | CSV column | Sign convention |
|----------|------------|-------------------|
| Abduction | `theta_roll_deg` | positive = abduction |
| Adduction | `theta_roll_deg` | negative = adduction |
| Flexion | `theta_pitch_deg` | positive = flexion |
| Extension | `theta_pitch_deg` | negative = extension |
| Internal rotation | `theta_yaw_deg` | positive = internal rotation |
| External rotation | `theta_yaw_deg` | negative = external rotation |

Coronal: `arm_add_r` with `coord_sign: -1`. Sagittal: `arm_flex_r` with `coord_sign: +1`. Axial: `arm_rot_r` with `coord_sign: +1` (`arm_rot_r_deg = theta_yaw_deg`).

**Extension STABILITY:** `hold_tremor_scale` (0.58) targets steadier holds (~0.6–1.8° σ) than flexion.

**Rajagopal limits:** `arm_flex_r` and `arm_rot_r` clamped to **±90°**. Flexion ROM ~65–88°; extension ~25–50°; internal rotation ~50–85°; external rotation ~45–80°.

**Trajectory noise:** Gaussian tremor on all steps. Savitzky–Golay jerk filtering on dynamic ramps only; holds unfiltered for **STABILITY** (SD at `hold_peak`).

## Metrics

| Metric | Formula | Notes |
|--------|---------|--------|
| **ROM** | `max_t \|θ_hardware(t)\|` | Per-movement hardware column |
| **SPEED** | `max_t \|dθ/dt\|` | deg/s on interior dynamic ramp steps only |
| **STABILITY** | `SD(θ_hardware)` at **hold_peak** | Lower = steadier hold |

## Profile → simulation mapping

| Input | Effect |
|-------|--------|
| **age ≤ 40** | `strength_decay = 1.0` |
| **age > 40** | Lower ROM, slower `dynamic_velocity_factor`, extra hold noise |
| **age ≥ 58** | One fewer jerk-filter pass |
| **activity_level** | Velocity, noise, jerk passes |
| **BMI** | Conditional weight; BMI ≥ 30 reduces/caps ROM |
| **extension only** | `hold_tremor_scale` on `noise_amplitude_rad` |

## Output layout

```
datasets/{abduction,adduction,flexion,extension,internal_rotation,external_rotation}/
  samples/sample_XXXXX.json
  samples/sample_XXXXX_trajectory.csv
  index.csv
  manifest.json
  eda/                    # 10 PNG figures
```

## Explore datasets (EDA)

```powershell
python -m pip install pandas matplotlib
$env:PYTHONPATH="src"
python scripts/plot_abduction_eda.py
python scripts/plot_adduction_eda.py
python scripts/plot_flexion_eda.py
python scripts/plot_extension_eda.py
python scripts/plot_internal_rotation_eda.py
python scripts/plot_external_rotation_eda.py
```

Or: `python scripts/plot_movement_eda.py --movement external_rotation`

## Train k-NN models (Phase 2)

After regenerating datasets:

```powershell
$env:PYTHONPATH="src"
python scripts/tune_feature_weights.py --all --rom-goal 3
python scripts/train_knn.py --all --verify
python scripts/report_knn_mae.py
```

Per-movement **distance-weighted k-NN** regressors map demographics (+ derived `strength_decay`, `dynamic_velocity_factor`) to `rom_target_deg`, `SPEED`, and `STABILITY`. Models are **not** combined across movements.

**Default k per movement** (from sweep): abduction 3, flexion 7, adduction/extension/internal/external 9 — see `MOVEMENT_K_NEIGHBORS` in `knn_trainer.py`. Override with `--k`.

**Clinical feature weights:** After `StandardScaler`, features are multiplied by `sqrt(w)` where `w` blends 50% simulator prior (age/BMI/activity emphasized) and 50% train-split |correlation| with targets. Weights are stored in `training_metrics.json` (`feature_weights`). Inference: `transform_for_knn(X, scaler, feature_weights_vector)`.

```powershell
python scripts/report_knn_mae.py
```

```powershell
$env:PYTHONPATH="src"
python -m pip install scikit-learn joblib

# Pilot: train + verify flexion first
python scripts/train_knn.py --movement flexion --verify

# Remaining movements (one at a time or all)
python scripts/train_knn.py --movement abduction --verify
python scripts/train_knn.py --all --verify
```

Verify only (after training):

```powershell
python scripts/verify_knn.py --movement flexion
python scripts/verify_knn.py --all
```

**Artifacts** (separate from OpenSim `models/Rajagopal/`):

```text
trained_models/<movement>/
  scaler.pkl          # StandardScaler — required at inference
  knn_model.pkl       # KNeighborsRegressor (k=7, weights=distance)
  training_metrics.json
```

**FastAPI inference (future):**

1. Load `trained_models/{movement}/scaler.pkl` and `knn_model.pkl`
2. Encode patient: age, sex (`M`/`F`), height_cm, weight_kg, bmi, activity_level (`sedentary`/`moderate`/`active`)
3. `scaler.transform(X)` → `model.predict(X)` → `[rom_target_deg, SPEED, STABILITY]`
4. Enforce movement-specific ROM caps (see `mlframework.training.validation.ROM_MAX_DEG`)

Use `mlframework.training.encode_patient_dict(...)` for the same encoding as training.

## Full project documentation

See **[`project_description.md`](project_description.md)** for the complete end-to-end workflow (Phase 1 data generation → EDA → k-NN training, weight tuning, inference, and results).

See [`context/project_description.md`](context/project_description.md) for additional Phase-1 technical reference (architecture, sign conventions, design history).

## Project layout

- `context/` — detailed `project_description.md`
- `config/` — `profiles.yaml`, `movements.yaml`
- `models/Rajagopal/` — `Rajagopal2016.osim`
- `src/mlframework/` — pipeline modules (`training/` for k-NN)
- `trained_models/` — per-movement `scaler.pkl`, `knn_model.pkl`, `training_metrics.json`
- `scripts/` — `run_*.py`, `regenerate_all_datasets.py`, `train_knn.py`, `tune_feature_weights.py`, `verify_knn.py`, `report_knn_mae.py`, `setup_models.py`
