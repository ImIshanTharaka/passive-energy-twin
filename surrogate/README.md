# surrogate/ — Phase 3T: ML surrogate models (Sri Lankan offices)

Fast ML models that imitate EnergyPlus for an air-conditioned office at Sri Lankan sites: total cooling, EUI,
peak cooling and lighting. Reads the simulation artefacts read-only through `paths.py`; all outputs go to
`surrogate/outputs/`. **To use the models, see "How to use the surrogate" below: `registry.py` is the only
entry point for Phase 4 and Phase 5.** Study 1 (global climates) is kept at git tag `study1-final`.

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
- 3T.4 was closed without code; the Study 1 files `climate_gen.py`, `test_climate_gen.py` and
  `test_target_forms.py` were removed in 3T.8.
- 3T.5 (`uncertainty_3t5`): `uncertainty.py`, 90 % ranges and domain check. 3T.5b (`learning_curve_3t5b`):
  `learning_curve.py`. 3T.7 (`final_test_3t7`): `final_test.py`, `timing.py`; the holdout was scored once.
- 3T.8 (`registry_3t8`): `registry.py`, the deployed surrogate. Suite: `test_registry`.

## How to use the surrogate

Demo: `surrogate_notebook.ipynb`.

```python
from surrogate.registry import Surrogate, Site, DesignError

s = Surrogate.load()                       # outputs/models/registry.json; SHA-256 of both model files checked
res = s.predict(designs, "colombo")        # designs: dict, list of dicts or DataFrame with the 23 inputs
res = s.predict(designs, Site.from_epw("my_site.epw"))    # any other site, from its weather file

res.values, res.lower, res.upper           # n x 4: total cooling, EUI, lighting (kWh/m2), peak cooling (W/m2)
res.flags                                  # per design: design_in_domain, design_violations
res.site                                   # level (training / new_site / outside), range_type, warning, ...
res.messages                               # the agreed user texts, shown as written
res.to_frame(), res.to_dict()              # one table / JSON-ready

Y = s.predict_values(designs, "colombo")   # optimiser: NumPy array n x 4 in Surrogate.TARGETS order
s.bounds()                                 # the 23 inputs: min, max, integer (the search box)
s.site_names                               # the 13 stations
```

- A design outside `design_space.yaml` is refused with `DesignError`; `strict=False` predicts and flags it.
- One site per call. Training stations use the known-station 90 % ranges, every other site the wider new-site ones
  (Badulla, Kurunegala and Mannar are offered by name but were never trained on).
- A site outside the tested climate box, or a weather file from outside Sri Lanka, is predicted with a warning.
- Measure speed on a rested Mac (plugged in, idle about 10 min).

```bash
./venv/bin/python surrogate/registry.py --stage build    # writes registry.json (code must be committed)
./venv/bin/python surrogate/registry.py --stage check    # self-checks and speed -> outputs/registry/
```

## Files

| File | Purpose |
|---|---|
| `paths.py` | the only place that knows where the simulation artefacts live |
| `config.yaml` / `config.py` | protocol, gate and one block per step (append-only, each added before its runs) |
| `check_setup.py`, `install_ml.sh`, `check_ml.py`, `requirements.txt`, `phase2_lock.txt` | environment |
| `cv.py`, `metrics.py`, `s0_check.py` | grouped and leave-one-station-out CV, metrics, baseline check (3T.1) |
| `features.py`, `climate_indices.py`, `ablation.py` | physics features, climate inputs, feature-set ablation (3T.2) |
| `models.py`, `mlp.py`, `tune.py`, `benchmark.py` | model families, tuning, benchmark (3T.3) |
| `uncertainty.py`, `uncertainty_figures.py` | 90 % ranges, domain check (3T.5) |
| `learning_curve.py`, `learning_curve_figures.py` | is 4,000 runs enough? (3T.5b) |
| `explain.py`, `explain_figures.py` | final models, physics checks, SHAP (3T.6) |
| `final_test.py`, `timing.py`, `final_figures.py` | the one-time holdout test and speed test (3T.7) |
| **`registry.py`** | **the deployed surrogate: `Surrogate`, `Site`, `Prediction` (3T.8)** |
| `surrogate_notebook.ipynb` | demo of the deployed surrogate |
| `tests/`, `run_tests.py` | test suites; `run_tests.py` runs them all |
| `outputs/models/` | the two fitted models, `manifest.json`, `registry.json` |
