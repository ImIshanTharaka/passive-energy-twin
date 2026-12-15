"""
test_tune.py - checks for surrogate/tune.py (3T.3; Study 1 version: Sub-task 3.3 step 3).

The objective equals an independently computed grouped-CV RMSE over all rows; the MLP objective is
the mean RMSE/SD over the 3 primary targets while all 9 targets are trained and scored (3T3-D5);
budgets come from config; feature set per study (primary F-D, secondary F, run E R, transfer-check
file); a resumed study does not repeat trials; outputs are written; range-edge flags follow the
widened 3T3-D3 ranges. Runs in a temporary output folder. Training split only.

Run:  ./venv/bin/python surrogate/tests/test_tune.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from surrogate import cv, features as FE, models, tune
from surrogate.config import CONFIG, ALL_TARGETS, PRIMARY_TARGETS, SECONDARY_TARGETS

optuna.logging.set_verbosity(optuna.logging.WARNING)
CFG = CONFIG["benchmark_3t3"]
_REAL: dict = {}
LGBM_TRIAL = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.9,
              "colsample_bytree": 0.8, "reg_alpha": 1e-3, "reg_lambda": 1e-3}


def _real():
    if not _REAL:
        df, _ = cv.load_training()
        F = FE.engineer(df)
        _REAL.update(df=df, F=F, X=F[FE.feature_set("F-D")])
    return _REAL["df"], _REAL["X"]


class _TmpOut:
    """Point tune.OUT at a temporary folder for the duration of a check."""
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = tune.OUT
        tune.OUT = Path(self.tmp.name)
        return tune.OUT

    def __exit__(self, *exc):
        tune.OUT = self.old
        self.tmp.cleanup()


def check_budgets_from_config():
    for m in ("rf", "xgb", "lgbm"):
        assert tune.budget(m, False) == 60
    assert tune.budget("mlp", False) == 30
    assert tune.budget("lgbm", True) == tune.DEV_TRIALS
    try:
        tune.budget("gpr", False)
    except ValueError:
        return
    raise AssertionError("GPR accepted for Optuna tuning (3T3-D4)")


def check_scored_rmse_uses_all_rows():
    """Study 2: every target is scored on every station (no heating-climate subset, 3T1-D2)."""
    oof = pd.DataFrame({"target": ["eui_kwh_m2"] * 4 + ["cooling_total_kwh_m2"] * 2,
                        "climate_key": ["colombo", "colombo", "kandy", "kandy", "kandy", "colombo"],
                        "y": [10.0, 20.0, 0.0, 0.0, 50.0, 30.0], "yhat": [12.0, 18.0, 3.0, 1.0, 53.0, 26.0]})
    assert abs(tune.scored_rmse(oof, "eui_kwh_m2") - np.sqrt((4 + 4 + 9 + 1) / 4)) < 1e-12
    assert abs(tune.scored_rmse(oof, "cooling_total_kwh_m2") - np.sqrt((9 + 16) / 2)) < 1e-12
    try:
        tune.scored_rmse(oof, "lighting_kwh_m2")
    except ValueError:
        return
    raise AssertionError("empty target accepted")


def check_objective_equals_independent_cv_rmse():
    df, X = _real()
    t = "eui_kwh_m2"
    folds = cv.grouped_folds(df)
    obj = tune.make_objective("lgbm", t, df, X, folds, dev=False, sds={})
    value = obj(optuna.trial.FixedTrial(LGBM_TRIAL))
    params = models.tuned_params("lgbm", LGBM_TRIAL)
    oof = cv.run_grouped(df, X, [t], models.make("lgbm", params))
    ref = float(np.sqrt(np.mean((oof["yhat"] - oof["y"]) ** 2)))
    assert abs(value - ref) < 1e-9, (value, ref)


def check_mlp_objective_is_mean_normalised_primary_rmse():
    df, X = _real()
    sds = {t: tune.target_sd(df, t) for t in PRIMARY_TARGETS}
    for t in PRIMARY_TARGETS:
        assert abs(sds[t] - float(np.std(df[t].to_numpy()))) < 1e-12
    obj = tune.make_objective("mlp", tune.MULTI_STUDY, df, X, cv.grouped_folds(df), dev=True, sds=sds)
    trial = optuna.trial.FixedTrial({"n_layers": 2, "width": 64, "dropout": 0.0, "lr": 1e-3, "weight_decay": 1e-4,
                                     "batch_size": 256})
    value = obj(trial)
    ref = np.mean([trial.user_attrs[f"rmse__{t}"] / sds[t] for t in PRIMARY_TARGETS])
    assert abs(value - ref) < 1e-12
    assert len(ALL_TARGETS) == 9
    assert {k[7:] for k in trial.user_attrs if k.startswith("skill__")} == set(ALL_TARGETS)   # all 9 scored


def check_feature_set_per_study():
    """3T3-D1: primary + MLP study on F-D, secondary on F; the transfer-check file overrides primary only."""
    with _TmpOut() as out:
        for t in PRIMARY_TARGETS:
            assert tune.feature_set_for("lgbm", t) == "F-D"
        for t in SECONDARY_TARGETS:
            assert tune.feature_set_for("lgbm", t) == "F"
        assert tune.feature_set_for("mlp", tune.MULTI_STUDY) == "F-D"
        (out / "benchmark").mkdir(parents=True)
        (out / "benchmark" / "feature_sets.json").write_text(json.dumps({"feature_sets": {"mlp": "S", "xgb": "F-D"}}))
        assert tune.feature_set_for("mlp", tune.MULTI_STUDY) == "S"
        assert tune.feature_set_for("xgb", "eui_kwh_m2") == "F-D"
        assert tune.feature_set_for("lgbm", "eui_kwh_m2") == "F-D"
        assert tune.feature_set_for("mlp", "lighting_kwh_m2") == "F"           # secondary never overridden
        assert tune.feature_set_for("mlp", tune.MULTI_STUDY, dev=True) == "F-D"  # dev reads benchmark_dev


def check_study_names():
    """A study's name carries a set suffix only when it differs from its role's config set."""
    assert tune.study_name("xgb", "eui_kwh_m2") == tune.study_name("xgb", "eui_kwh_m2", "F-D") == "xgb__eui_kwh_m2"
    assert tune.study_name("lgbm", "lighting_kwh_m2", "F") == "lgbm__lighting_kwh_m2"
    assert tune.study_name("lgbm", "lighting_kwh_m2", "F-D") == "lgbm__lighting_kwh_m2__F-D"
    assert tune.study_name("xgb", "eui_kwh_m2", "R") == "xgb__eui_kwh_m2__R"
    assert tune.study_name("mlp", tune.MULTI_STUDY, "R") == "mlp__all__R"
    assert tune.FAC["feature_set"] == "R" and tune.FAC["selection_effect"] == "none"
    assert tune.FAC["models"] == ["rf", "xgb", "lgbm", "mlp"]


def check_study_resumes_without_repeating_and_saves_outputs():
    df, X = _real()
    with _TmpOut() as out:
        st = tune.run_study("lgbm", "eui_kwh_m2", df, X, dev=True, log=lambda s: None)
        tune.save_study(st, dev=True)
        n1 = len(st.trials)
        st2 = tune.run_study("lgbm", "eui_kwh_m2", df, X, dev=True, log=lambda s: None)
        assert len(st2.trials) == n1 == tune.DEV_TRIALS, (n1, len(st2.trials))
        d = out / "tuning_dev"
        assert (d / "optuna.db").exists() and (d / "trials" / "lgbm__eui_kwh_m2.csv").exists()
        data = json.loads((d / "best_params.json").read_text())
        best = data["studies"]["lgbm__eui_kwh_m2"]
        for k, v in CFG["fixed"]["lgbm"].items():
            assert best["params"][k] == v, k
        assert best["feature_set"] == "F-D" and best["n_trials"] == tune.DEV_TRIALS
        assert data["dataset_sha256_training"] == tune.DATASET_SHA256["training"]
        assert tune.load_best(dev=True)["lgbm__eui_kwh_m2"]["best_value"] == best["best_value"]


def check_run_e_studies_stored_apart():
    """Run E (tuned on R) never overwrites the F-D study of the same model and target."""
    df, _ = _real()
    XR = _REAL["F"][FE.feature_set("R")]
    with _TmpOut():
        st = tune.run_study("lgbm", "eui_kwh_m2", df, XR, dev=True, log=lambda s: None, feature_set="R")
        tune.save_study(st, dev=True)
        best = tune.load_best(dev=True)
        assert set(best) == {"lgbm__eui_kwh_m2__R"} and best["lgbm__eui_kwh_m2__R"]["feature_set"] == "R"


def check_cli_refuses_wrong_combinations():
    for argv in (["--model", "gpr"], ["--model", "lgbm", "--feature-set", "F"],
                 ["--model", "lgbm", "--targets", "secondary", "--feature-set", "R"]):
        try:
            tune.main(argv)
        except SystemExit as e:
            assert e.code != 0, argv
            continue
        raise AssertionError(f"accepted {argv}")


def check_edge_flags():
    """Widened ranges (3T3-D3): 2,000 trees and 8 leaves are no longer edges; 3,000 and 4 are."""
    f = tune.edge_flags("lgbm", {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 8, "subsample": 0.75})
    assert not f, f
    f = tune.edge_flags("lgbm", {"n_estimators": 3000, "num_leaves": 4, "learning_rate": 0.05})
    assert any("n_estimators at high end" in x for x in f) and any("num_leaves at low end" in x for x in f)
    assert not any("learning_rate" in x for x in f)
    assert any("max_depth at low end" in x for x in tune.edge_flags("xgb", {"max_depth": 2}))


ALL_CHECKS = [check_budgets_from_config, check_scored_rmse_uses_all_rows, check_objective_equals_independent_cv_rmse,
              check_mlp_objective_is_mean_normalised_primary_rmse, check_feature_set_per_study, check_study_names,
              check_study_resumes_without_repeating_and_saves_outputs, check_run_e_studies_stored_apart,
              check_cli_refuses_wrong_combinations, check_edge_flags]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE TUNING (3T.3) - CHECKS")
    print("=" * 72)
    for chk in ALL_CHECKS:
        total += 1
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {chk.__name__}: {e}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"  ERROR {chk.__name__}: {type(e).__name__}: {e}")
    print("=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
