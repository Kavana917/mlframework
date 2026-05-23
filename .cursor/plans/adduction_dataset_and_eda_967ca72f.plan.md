---
name: Adduction dataset and EDA
overview: "Add shoulder adduction as a second movement dataset parallel to abduction: same pipeline (demographics, profiles, OpenSim, metrics), opposite hardware angle direction, clinically smaller ROM, then generate 1000 samples and produce the same 10 EDA figures under `datasets/adduction/eda/`."
todos:
  - id: config-adduction
    content: Add adduction block to config/movements.yaml (ROM ranges, coord_sign)
    status: completed
  - id: trajectory-metrics-runner
    content: Generalize trajectory angle_sign, compute_rom peak abs, opensim coord_sign + angle_sign
    status: completed
  - id: movement-adduction-rom
    content: Add movements/adduction.py and export compute_adduction_rom
    status: completed
  - id: run-adduction
    content: Create scripts/run_adduction.py → datasets/adduction/
    status: completed
  - id: plot-eda
    content: Refactor shared plot_movement_eda.py + plot_adduction_eda.py wrapper
    status: completed
  - id: readme-run
    content: Update README; generate 1000 samples and 10 EDA PNGs
    status: completed
isProject: false
---

# Adduction dataset and EDA

## Context

Abduction is fully implemented end-to-end:

- Config: `[config/movements.yaml](config/movements.yaml)` (`abduction` block)
- ROM: `[src/mlframework/movements/abduction.py](src/mlframework/movements/abduction.py)`
- Trajectory + OpenSim: `[src/mlframework/trajectory.py](src/mlframework/trajectory.py)`, `[src/mlframework/opensim_runner.py](src/mlframework/opensim_runner.py)`
- Generator + EDA: `[scripts/run_abduction.py](scripts/run_abduction.py)`, `[scripts/plot_abduction_eda.py](scripts/plot_abduction_eda.py)`

Adduction uses the **same** Rajagopal coordinate `arm_add_r` (positive = adduction, negative = abduction). Hardware convention stays: `**theta_roll_deg` positive = abduction**. Adduction trajectories will ramp **negative** (`0 → -ROM → 0`) while keeping the same `coord_sign: -1` mapping (`arm_add_r_deg = -theta_roll_deg`), so OpenSim sees positive adduction at peak.

```mermaid
flowchart LR
  demo[sample_demographics] --> profile[derive_profile_params]
  profile --> rom[compute_adduction_rom]
  rom --> traj[build arc trajectory angle_sign=-1]
  traj --> opensim[prescribe_movement coord_sign=-1]
  opensim --> metrics[compute_metrics peak abs ROM]
  metrics --> index[index.csv]
  index --> eda[plot_adduction_eda 10 PNGs]
```



## 1. Config: `adduction` in movements.yaml

Add an `adduction:` block mirroring `abduction` with movement-specific clinical ROM (glenohumeral adduction is much smaller than abduction):


| Field                      | Abduction (existing)  | Adduction (proposed)  |
| -------------------------- | --------------------- | --------------------- |
| `healthy_rom_deg`          | `[150, 175]`          | `[30, 50]`            |
| `clinical.bmi_cap_max_deg` | `150`                 | `45`                  |
| `athlete_bump.rom_max_deg` | `175`                 | `52`                  |
| `id` / `name`              | abduction / Abduction | adduction / Adduction |


Reuse: `primary_coord: arm_add_r`, same `locked_coords` / `tracked_bodies`, same trajectory steps (`dt`, `hold_steps`, `dynamic_steps`), same phase lists, `**coord_sign: -1**` (rename key from `abduction_sign` in YAML for clarity; keep reading `abduction_sign` as fallback for backward compatibility).

## 2. Small shared library changes

### Trajectory (`[src/mlframework/trajectory.py](src/mlframework/trajectory.py)`)

- Generalize `build_abduction_trajectory_deg` → `build_shoulder_arc_trajectory_deg(rom_deg, hold_steps, dynamic_steps, angle_sign=1)`.
- `angle_sign=1`: current behavior (`0 → +ROM`, abduction).
- `angle_sign=-1`: multiply segment angles by `-1` (`0 → -ROM`, adduction).
- Keep `build_abduction_trajectory_deg` as a thin wrapper calling `angle_sign=1` (no abduction breakage).

### Metrics (`[src/mlframework/metrics.py](src/mlframework/metrics.py)`)

- Change `compute_rom` to **peak absolute excursion**: `max(abs(theta))` (abduction unchanged when angles are only positive; adduction no longer reports ROM=0).
- Update manifest strings in generators accordingly.

### OpenSim runner (`[src/mlframework/opensim_runner.py](src/mlframework/opensim_runner.py)`)

- Rename parameter `abduction_sign` → `coord_sign` internally; accept either `coord_sign` or `abduction_sign` from callers.
- `run_prescribed_simulation(..., angle_sign=1)` to pick trajectory builder direction.
- Abduction path unchanged (`angle_sign=1`).

## 3. Movement module

New `[src/mlframework/movements/adduction.py](src/mlframework/movements/adduction.py)`:

- `compute_adduction_rom(demo, profile, rng)` — same logic as abduction ROM (strength decay, BMI cap, athlete bump) but reading `movements.yaml["adduction"]` and its smaller `healthy_rom_deg` / caps.

Export from `[src/mlframework/movements/__init__.py](src/mlframework/movements/__init__.py)`.

## 4. Scripts

### `[scripts/run_adduction.py](scripts/run_adduction.py)`

Copy structure from `[scripts/run_abduction.py](scripts/run_abduction.py)` with:

- `DATASET_DIR = datasets/adduction`
- Load `movements.yaml["adduction"]`
- `compute_adduction_rom` + `run_prescribed_simulation(..., angle_sign=-1, coord_sign=...)`
- Manifest `movement: adduction`, ROM definition notes peak `|theta_roll_deg|`

### EDA plotting

**Preferred (minimal duplication):** Refactor plot logic into `[scripts/plot_movement_eda.py](scripts/plot_movement_eda.py)` (move functions from `plot_abduction_eda.py`) with:

- `--movement adduction|abduction` (defaults paths to `datasets/{movement}/index.csv` and `eda/`)
- Movement name in figure suptitles

Keep `[scripts/plot_abduction_eda.py](scripts/plot_abduction_eda.py)` as a thin wrapper calling the shared module (preserves existing README commands).

Add `[scripts/plot_adduction_eda.py](scripts/plot_adduction_eda.py)` wrapper defaulting to adduction paths.

## 5. Documentation

Update `[README.md](README.md)`:

- Adduction generation commands (`run_adduction.py --samples 1000 --seed 42`)
- Note hardware sign: positive = abduction, negative = adduction; ROM = peak `|theta_roll_deg|`
- EDA command for `datasets/adduction/eda`

## 6. Run dataset + plots (after implementation)

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python -u scripts/run_adduction.py --samples 1000 --seed 42
python scripts/plot_adduction_eda.py --index datasets/adduction/index.csv --out datasets/adduction/eda
```

Expected validation (spot-check during run):

- **ROM** ~25–50° scale (not 150° abduction range)
- **SPEED** spread driven by `dynamic_velocity_factor` (same profile model as abduction)
- **STABILITY** higher for sedentary / older (hold noise preserved)
- Correlation heatmap: SPEED ↔ `dynamic_velocity_factor` strong; ROM ↔ age/BMI negative

## Out of scope (unless you ask)

- Merging abduction/adduction into one multi-movement CLI
- Re-running abduction after `compute_rom` change (abduction positive-only trajectories → numerically identical ROM)

