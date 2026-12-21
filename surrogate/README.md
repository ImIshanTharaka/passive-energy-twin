# surrogate/ — Phase 3: ML surrogate models

Fast ML models that imitate EnergyPlus for the 10 targets of the frozen Phase 2 dataset
(annual heating and cooling demand, EUI, peak heating and cooling, cooling of the five zones).
Plan: `claude/Phase3_Execution_Plan.md` (Rev 2); status of record: `claude/Phase3_Status_Handoff.md`.
Reads Phase 2 artefacts read-only through `paths.py`; all outputs go to `surrogate/outputs/`.

Status: Sub-tasks 3.1–3.7 complete; 3.8 (packaging) in progress — the deployed surrogate is
`registry.py` (plan `claude/Phase3.8_Execution_Plan.md`, decisions J1–J7).

## Study 2 (Sri Lankan offices) — current

**Since 11 Dec 2026 (step 3T.1) this folder works on the Study 2 dataset** (4,000 training runs at
10 Sri Lankan stations, 35 inputs, 9 targets: total cooling, EUI and peak cooling primary; lighting and
five zone-group cooling secondary; heating is a diagnostic, not a target). Plans:
`claude/Study2_Execution_Plan.md` §6 and `claude/Phase3T.<n>_Execution_Plan.md`.

- `config.yaml` is the **Study 2** protocol and gate G-E (decisions 3T1-D1…D6), append-only. The Study 1
  file is in git at tag `study1-final` (local copy `_archive/config_study1.yaml`, git-ignored).
- Working for Study 2: `config.py`, `cv.py`, `metrics.py` (station groups: "cool" = EEBC zones mixed +
  upland; Nuwara Eliya leave-one-out fold reported as extrapolation), `s0_check.py` (3T.1);
  `climate_indices.py`, `features.py`, `ablation.py` (3T.2: 4 AC-hour climate indices, physics features,
  winner F-D); `models.py`, `mlp.py`, `tune.py`, `benchmark.py` (3T.3: 5 model families, equal tuning
  budgets, M10 selection; primary targets on F-D, lighting and zones on F). Their suites: `test_cv`,
  `test_climate_indices`, `test_features`, `test_ablation`, `test_models`, `test_mlp`, `test_tune`,
  `test_benchmark`.
- 3T.6 (plan `claude/Phase3T.6_Execution_Plan.md`, config block `explain_3t6`): `explain.py` fits the two
  deployed models once on all 4,000 runs (network → total cooling, EUI, lighting; XGBoost → peak cooling;
  `outputs/models/` + `manifest.json` with SHA-256, after a pipeline check against the saved test
  predictions), then the edge test against the 2T.5 one-at-a-time EnergyPlus runs (gate S5), the sweeps
  (gate S6), SHAP in the 23 design inputs + climate block, the re-check of the 2T.7 largest-error runs and
  the explanation timing. Run order: `explain.py --stage all` (or `fit`, `oat`, `sweeps`, `shap --probe`,
  `shap`, `recheck`, `timing`, `figures`, `report`). Suite: `test_explain`.
- 3T.3 run order (plan `claude/Phase3T.3_Execution_Plan.md` §5): `benchmark.py --stage probe` →
  `--stage untuned` → `tune.py --model rf|xgb|lgbm|mlp` → `benchmark.py --stage tuned` →
  `tune.py --model lgbm --targets secondary` (+ the best other family if it is RF or XGBoost) →
  `benchmark.py --stage secondary` → `tune.py --model rf|xgb|lgbm|mlp --feature-set R` →
  `benchmark.py --stage factorial` → `benchmark.py --stage select`.
- Every other module and test suite below is still **Study 1** and is rebuilt in its own 3T step
  (final_test/timing 3T.7, registry 3T.8; climate_gen and target_forms retired in 3T.4). Their
  suites fail until then; the usage text below describes the Study 1 API and is kept as the contract
  for 3T.8.

## How to use the surrogate

Phase 4 (optimiser) and Phase 5 (web service) use **only** `surrogate.registry`. Demo with outputs:
`surrogate_notebook.ipynb`.

```python
from surrogate.registry import Surrogate, Site, DesignError
from surrogate.paths import EPW_DIR

s = Surrogate.load()                         # reads outputs/models/registry.json; SHA-256 of every file checked
site = s.site("colombo")                     # one of the 10 training climates, by key
site = Site.from_epw(EPW_DIR / "london.epw", name="London")   # any site from its EPW file

res = s.predict(designs, site)               # designs: dict, list of dicts or DataFrame with the 21 inputs
res.values, res.lower, res.upper             # n x 10, original units (kWh/m², W/m²); 90 % ranges by default
res.interval_type                            # "standard" (training climate) or "new_site"
res.climate                                  # level (training / new / extrapolation), distance, nearest climate,
                                             #   out-of-range climate values (plain names)
res.message, res.heating_note                # the agreed user-facing text (config.yaml registry_3_8.messages)
res.flags                                    # per design: design_in_domain, design_violations
res.to_frame(), res.to_dict()                # one table (CSV) / JSON-ready (web service)

Y = s.predict_values(designs, site)          # fast path: NumPy array n x 10 in Surrogate.TARGETS order
s.bounds()                                   # the 21 inputs: min, max, integer — the optimiser's search box
s.info()                                     # what is deployed (models, files, hashes, results)
```

Rules:
- **Designs** use the 21 input names of `simulation/config/design_space.yaml`. A design outside the
  ranges (or a non-integer `n_floors`) is refused with `DesignError` (`strict=True`, default);
  `strict=False` predicts and flags it.
- **One site per call.** Ranges: `level=` 0.5, 0.8, 0.9 (default) or 0.95. Training climate → standard
  range; any other site → the wider new-site range, chosen automatically.
- **Climate levels:** `training`; `new` (close to the training climates and every value inside their range);
  `extrapolation` (further away or any value out of range — advisory warning, prediction still given).
- An EPW must parse with the Phase 2 parser and declare no holidays / daylight saving.
- The heating model hardly responds to shading and thermal mass (≤ 2 %): judge shading through cooling and EUI.
- **Speed** (Apple M4, 22 Nov 2026, `outputs/registry/registry_report.md`): one design 6.7 ms (values) /
  14.1 ms (with ranges); 31,507 designs/s in batches of 100,000. **Measure speed on a rested Mac**
  (plugged in, idle ~10 min): right after heavy work the fanless MacBook Air ran everything ~2× slower.
- The module never imports `final_test`, `explain` or `timing` and never reads holdout files.

Maintenance (Mac, from `Project/`):

```bash
./venv/bin/python surrogate/registry.py --stage build    # slim heating GPR + registry.json (after any model change)
./venv/bin/python surrogate/registry.py --stage check    # acceptance: hashes, self-checks, speed
./venv/bin/python surrogate/tests/test_registry.py       # 16 checks (API = tested 3.7 path, exactly)
```

## Files

| File | Purpose |
|---|---|
| `paths.py` | the only place that knows where Phase 2 artefacts live |
| `config.yaml` / `config.py` | the frozen Phase 3 protocol, selection rule, gate and per-sub-task blocks (append-only, each added before its runs) |
| `check_setup.py`, `install_ml.sh`, `check_ml.py` | shared venv and ML library checks (3.1) |
| `requirements.txt`, `phase2_lock.txt` | exact library versions (Phase 3; Phase 2 constraints) |
| `cv.py` | grouped CV (2.8 folds) and leave-one-climate-out, model-agnostic, holdout-guarded |
| `metrics.py` | 2.8 metrics + ranking (Spearman, top-10 % hit rate), LOCO bias/MAPE |
| `s0_check.py` | gate S0: the 2.8 random forest re-run through the harness (3.1) |
| `features.py` | physics-based features from the 28 raw inputs (3.2) |
| `ablation.py` | feature-set ablation (3.2) |
| `models.py`, `mlp.py` | model factories, target forms, decomposed EUI, PyTorch MLP (3.3–3.4) |
| `tune.py`, `benchmark.py` | Optuna tuning and the model benchmark (3.3) |
| `climate_indices.py`, `climate_gen.py` | weather-file climate indices; unseen-climate study (3.4) |
| `uncertainty.py`, `uncertainty_figures.py` | conformal prediction ranges, applicability domain (3.5) |
| `explain.py`, `explain_figures.py` | final model fit, SHAP, physics checks (3.6) |
| `final_test.py`, `timing.py`, `final_figures.py` | the one-time holdout test and speed test (3.7) |
| **`registry.py`** | **the deployed surrogate: `Surrogate`, `Site`, `Prediction`; build / check (3.8)** |
| `surrogate_notebook.ipynb` | demo of the deployed surrogate (3.8) |
| `tests/`, `run_tests.py` | test suites (14 suites); `run_tests.py` runs them all |
| `outputs/models/` | fitted models (3.6), interval models (3.7), slim heating GPR + `registry.json` (3.8); `gpr_heating.pkl` (72 MB) archived outside git |
