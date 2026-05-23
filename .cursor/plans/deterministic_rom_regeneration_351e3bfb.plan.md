---
name: Deterministic ROM Regeneration
overview: Regenerate all six movement datasets so `rom_target_deg` uses deterministic midpoint ROM logic, then re-tune feature weights and retrain k-NN models (fixed per-movement k) with holdout MAE reported against the 1–3° ROM goal.
todos:
  - id: regen-script
    content: Add scripts/regenerate_all_datasets.py wrapper for 6 run_*.py calls (1000 samples, seed 42)
    status: completed
  - id: regen-all-six
    content: Regenerate all 6 datasets with deterministic rom_target_deg
    status: completed
  - id: retune-weights
    content: Run tune_feature_weights.py --all --rom-goal 3
    status: in_progress
  - id: retrain-verify
    content: Run train_knn.py --all --verify and report_knn_mae.py
    status: pending
  - id: docs-update
    content: Update README and project_description with regen + retrain workflow
    status: pending
  - id: mae-summary
    content: Document before/after ROM MAE table vs 1-3° goal for all movements
    status: pending
isProject: false
---

# Deterministic ROM dataset regeneration and ML retrain

## Should abduction be regenerated?

**Yes — include abduction in all six.** Reasons:

- `[compute_movement_rom](src/mlframework/movements/abduction.py)` is shared; every movement already uses midpoint `(lo + hi) / 2`, not random uniform.
- Current abduction `[index.csv](datasets/abduction/index.csv)` still has **old random-sampled** `rom_target_deg` labels; the ~1.72° ROM MAE was tuned on that mix of structure + noise.
- After regen, abduction labels become a **pure function of demographics/profile** (same as flexion/rotations), so models stay **comparable** and FastAPI inference stays consistent across movements.
- Expect abduction ROM MAE to stay **strong** (often still in 1–3°) or improve slightly; it should not be worse if k/weights are re-tuned.

Trajectory noise (SPEED/STABILITY) is unchanged — only the **ROM target label** generation changes.

```mermaid
flowchart TB
  regen[Regenerate 6 datasets seed 42]
  tune[tune_feature_weights.py --all]
  train[train_knn.py --all --verify]
  report[report_knn_mae.py]
  regen --> tune --> train --> report
```



---

## Phase 1 — Regenerate datasets (all 6)

Run from repo root with OpenSim env (same as Phase 1 README):

```powershell
cd c:\Users\Dell\Downloads\mlframework
$env:PYTHONPATH="src"
python scripts/run_abduction.py --samples 1000 --seed 42
python scripts/run_adduction.py --samples 1000 --seed 42
python scripts/run_flexion.py --samples 1000 --seed 42
python scripts/run_extension.py --samples 1000 --seed 42
python scripts/run_internal_rotation.py --samples 1000 --seed 42
python scripts/run_external_rotation.py --samples 1000 --seed 42
```

**Optional:** add `[scripts/regenerate_all_datasets.py](scripts/regenerate_all_datasets.py)` (thin wrapper) so one command runs the six generators sequentially and exits non-zero on failure.

**Per movement overwrites:**

- `datasets/<movement>/index.csv`
- `datasets/<movement>/samples/`*
- `datasets/<movement>/manifest.json`

**Runtime:** ~~20–25 minutes × 6 (~~2–2.5 hours total). Run as a single background job if needed.

**Smoke check after each movement (or after all):**

- `index.csv` has 1000 data rows
- `rom_target_deg` is repeatable for duplicate profile logic (spot-check: same age/BMI/activity → same target when strength_decay matches)

---

## Phase 2 — Re-tune clinical feature weights

Existing pipeline (no API change required):

```powershell
python scripts/tune_feature_weights.py --all --rom-goal 3
```

- Writes `[trained_models/weight_tuning_config.json](trained_models/weight_tuning_config.json)`
- Uses `feature_set=full` (8 features), ROM-focused target mix, per-movement grid + refinement in `[weight_tuning.py](src/mlframework/training/weight_tuning.py)`

---

## Phase 3 — Retrain k-NN with fixed k (unchanged)

```powershell
python scripts/train_knn.py --all --verify
python scripts/report_knn_mae.py
```

**Per-movement k** (from `[knn_trainer.py](src/mlframework/training/knn_trainer.py)` `MOVEMENT_K_NEIGHBORS`):


| Movement                                                   | k   |
| ---------------------------------------------------------- | --- |
| abduction                                                  | 3   |
| flexion                                                    | 7   |
| adduction, extension, internal_rotation, external_rotation | 9   |


Artifacts: `trained_models/<movement>/scaler.pkl`, `knn_model.pkl`, `training_metrics.json`

---

## Phase 4 — Success criteria and reporting


| Metric                   | Target                                               |
| ------------------------ | ---------------------------------------------------- |
| Holdout `mae_rom_target` | **1–3°** per movement (primary)                      |
| `verify_knn.py --all`    | Exit 0                                               |
| SPEED / STABILITY MAE    | Reported; secondary (may shift slightly after regen) |


Produce a before/after table in the completion summary:

- **Before:** last MAE on random-label data (abduction ~1.72°, others ~4–8°)
- **After:** post-regen MAE from `training_metrics.json`

If any movement stays above 3° ROM MAE after regen:

- Re-sweep k with 8 features via `[scripts/sweep_knn_k.py](scripts/sweep_knn_k.py)` (optional follow-up)
- Document residual gap vs `noise_baseline_rom` in metrics

---

## Phase 5 — Docs touch-up (minimal)

Update `[context/project_description.md](context/project_description.md)` §6 ROM sampling (already notes midpoint; add note that datasets were regenerated after this change).

Update `[README.md](README.md)` Train section: explicit `regenerate_all` command and note that **all six** datasets must be regen’d together when ROM logic changes.

---

## Files touched (execution)


| Action         | Path                                                                         |
| -------------- | ---------------------------------------------------------------------------- |
| Add (optional) | `scripts/regenerate_all_datasets.py`                                         |
| Run            | `scripts/run_*.py` × 6                                                       |
| Run            | `scripts/tune_feature_weights.py`                                            |
| Run            | `scripts/train_knn.py`, `scripts/verify_knn.py`, `scripts/report_knn_mae.py` |
| Update         | `README.md`, `context/project_description.md`                                |


No change to `[compute_movement_rom](src/mlframework/movements/abduction.py)` — already deterministic.