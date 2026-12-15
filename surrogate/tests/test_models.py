"""
test_models.py - checks for surrogate/models.py (3T.3; Study 1 version: Sub-task 3.3 step 2).

Settings match config.yaml `benchmark_3t3`, the earlier steps (S0 forest, 3T.2 LightGBM) and the library
defaults; the 3T3-D3 widened ranges; Optuna suggestions stay inside the frozen ranges; feature set per
target role (3T3-D1); every factory fits and predicts real F-D rows; the 9-output MLP; fixed seeds give
identical predictions; the GPR learns its scaler and feature selection from training rows only and keeps
the 4 climate indices in the fallback (3T3-D4); the config is append-only above 3T.3. Training split only.

Run:  ./venv/bin/python surrogate/tests/test_models.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import optuna

from surrogate import ablation as A
from surrogate import cv, features as FE, models
from surrogate.config import CONFIG, CONFIG_PATH, ALL_TARGETS, PRIMARY_TARGETS, SECONDARY_TARGETS, S0_REFERENCE

optuna.logging.set_verbosity(optuna.logging.WARNING)
CFG = CONFIG["benchmark_3t3"]
MD5_BEFORE_3T3 = "065cb096d00b18604c26b83b3c351e34"     # config.yaml at the end of 3T.2 (tag study2-3T.2)
CLIMATE = ["ac_enth_excess", "ac_cool_dh25", "ac_ghi", "ac_mean_wind"]
_REAL: dict = {}


def _real(n=300):
    """First n training rows (F-D features) and their EUI - small but real."""
    if not _REAL:
        df, _ = cv.load_training()
        X = FE.engineer(df)[FE.feature_set(CFG["feature_sets"]["primary"])]
        _REAL.update(df=df, X=X)
    df, X = _REAL["df"], _REAL["X"]
    return df.iloc[:n], X.iloc[:n], df["eui_kwh_m2"].to_numpy()[:n]


# ── settings ────────────────────────────────────────────────────────────────────────────────

def check_model_list_and_budgets():
    assert models.MODELS == ("rf", "xgb", "lgbm", "gpr", "mlp")
    assert CFG["tuning"]["trials"] == {"rf": 60, "xgb": 60, "lgbm": 60, "mlp": 30, "gpr": 0}
    assert models.TUNABLE == ("rf", "xgb", "lgbm", "mlp")
    assert CFG["feature_sets"] == {"primary": "F-D", "secondary": "F"}                 # 3T3-D1
    assert len(FE.feature_set("F-D")) == 73 and len(FE.feature_set("F")) == 75
    assert CFG["fresh_fold_seed"] == 7 != CONFIG["protocol"]["seed"]
    assert CFG["tuning"]["pruning"] is False and CFG["tuning"]["n_startup_trials"] == 10 and CFG["tuning"]["seed"] == 42


def check_feature_set_per_target_role():
    for t in PRIMARY_TARGETS:
        assert models.feature_set_for_target(t) == "F-D", t
    for t in SECONDARY_TARGETS:
        assert models.feature_set_for_target(t) == "F", t
    assert set(FE.feature_set("F")) - set(FE.feature_set("F-D")) == set(FE.DAYLIGHT)
    try:
        models.feature_set_for_target("heating_demand_kwh_m2")
    except KeyError:
        return
    raise AssertionError("a Study 1 target was accepted")


def check_widened_ranges_3t3_d3():
    """Study 1 ranges, with the edges its optimum touched widened (3T3-D3); nothing else changed."""
    import yaml
    study1 = yaml.safe_load(open(CONFIG_PATH.parent / "_archive" / "config_study1.yaml")) \
        if (CONFIG_PATH.parent / "_archive" / "config_study1.yaml").exists() else None
    sp = CFG["search_spaces"]
    assert sp["lgbm"]["num_leaves"] == {"type": "int", "low": 4, "high": 128, "log": True}
    assert sp["xgb"]["max_depth"] == {"type": "int", "low": 2, "high": 10}
    for m in ("lgbm", "xgb"):
        assert sp[m]["n_estimators"] == {"type": "int", "low": 100, "high": 3000, "log": True}, m
    if study1 is not None:                           # local copy is git-ignored; checked where present
        s1 = study1["benchmark_3_3"]["search_spaces"]
        changed = {("lgbm", "num_leaves"), ("xgb", "max_depth"), ("lgbm", "n_estimators"), ("xgb", "n_estimators")}
        assert set(s1) == set(sp)
        for m in sp:
            assert set(s1[m]) == set(sp[m]), m
            for k in sp[m]:
                if (m, k) not in changed:
                    assert s1[m][k] == sp[m][k], (m, k)
        assert study1["benchmark_3_3"]["defaults"]["xgb"] == CFG["defaults"]["xgb"]
        assert study1["benchmark_3_3"]["defaults"]["mlp"] == CFG["defaults"]["mlp"]


def check_config_append_only():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    cut = text.index("\n# ── Added 14 Dec 2026 (3T.3")
    assert hashlib.md5(text[:cut].encode("utf-8")).hexdigest() == MD5_BEFORE_3T3, "config.yaml edited above 3T.3"
    assert "\nbenchmark_3t3:\n" in text[cut:], "3T.3 block missing"


def check_defaults_match_earlier_steps_and_libraries():
    assert models.default_params("rf") == S0_REFERENCE["rf_params"] == A.model_params("rf")
    assert models.default_params("lgbm") == A.model_params("lgbm")
    # XGBoost: written-out values = what the library actually uses (booster config after a fit)
    import xgboost
    m = xgboost.XGBRegressor().fit(np.random.default_rng(0).random((40, 3)), np.arange(40.0))
    c = json.loads(m.get_booster().save_config())["learner"]["gradient_booster"]
    tp = c["tree_train_param"]
    d = models.default_params("xgb")
    assert int(c["gbtree_model_param"]["num_trees"]) == d["n_estimators"]
    for ours, lib in (("learning_rate", "eta"), ("max_depth", "max_depth"), ("min_child_weight", "min_child_weight"),
                      ("subsample", "subsample"), ("colsample_bytree", "colsample_bytree"),
                      ("reg_lambda", "lambda"), ("reg_alpha", "alpha"), ("max_bin", "max_bin")):
        assert abs(float(tp[lib]) - float(d[ours])) < 1e-6, f"xgb {ours}: config {d[ours]} vs library {tp[lib]}"
    assert models.default_params("gpr")["nu"] == 2.5 and models.default_params("gpr")["top_k"] is None
    assert models.gpr_params(None) == models.default_params("gpr")
    fb = models.gpr_params(15)
    assert fb["top_k"] == 15 and fb["always_include"] == CLIMATE == CFG["gpr_fallback"]["always_include"]


def check_suggestions_stay_inside_frozen_ranges():
    for model in models.TUNABLE:
        space = models.search_space(model)
        seen = []
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
        study.optimize(lambda tr: seen.append(models.suggest(tr, model)) or 0.0, n_trials=40)
        for p in seen:
            for name, s in space.items():
                v = p[name]
                if s["type"] == "fixed":
                    assert v == s["value"]
                elif s["type"] == "categorical":
                    assert v in s["choices"], (model, name, v)
                else:
                    assert s["low"] <= v <= s["high"], (model, name, v)
                    assert isinstance(v, int) == (s["type"] == "int"), (model, name, type(v))
            for k, v in CFG["fixed"].get(model, {}).items():
                assert p[k] == v, (model, k)
    try:
        models.search_space("gpr")
    except KeyError:
        pass
    else:
        raise AssertionError("gpr must have no Optuna search space (3T3-D4)")


def check_fixed_values_cannot_be_tuned():
    try:
        models.tuned_params("lgbm", {"random_state": 1})
    except ValueError:
        return
    raise AssertionError("a fixed setting was overridden")


def check_unknown_model_rejected():
    for bad in ("svm", "LGBM"):
        try:
            models.default_params(bad)
        except KeyError:
            continue
        raise AssertionError(f"{bad} accepted")


# ── factories on real rows ──────────────────────────────────────────────────────────────────

def _small(model):
    p = models.default_params(model)
    if model == "rf":
        p["n_estimators"] = 30
    if model == "mlp":
        p.update(max_epochs=30)
    return p


def check_every_factory_fits_and_predicts():
    df, X, y = _real(300)
    tr, te = np.arange(240), np.arange(240, 300)
    for model in models.MODELS:
        est = models.make(model, _small(model))("eui_kwh_m2")
        kw = {"groups": df["design_id"].to_numpy()[tr]} if model == "mlp" else {}
        est.fit(X.iloc[tr], y[tr], **kw)
        yhat = np.asarray(est.predict(X.iloc[te]))
        assert yhat.shape == (60,) and np.isfinite(yhat).all(), model
        assert np.corrcoef(yhat, y[te])[0, 1] > 0.5, f"{model} predictions unrelated to the truth"


def check_multi_output_factory():
    df, X, _ = _real(300)
    Y = df[ALL_TARGETS].to_numpy()
    est = models.make_multi("mlp", _small("mlp"))()
    est.fit(X, Y, groups=df["design_id"].to_numpy())
    assert len(ALL_TARGETS) == 9
    assert est.predict(X.iloc[:7]).shape == (7, 9)
    try:
        models.make_multi("lgbm", {})
    except ValueError:
        return
    raise AssertionError("single-output model accepted by make_multi")


def check_fixed_seeds_reproduce():
    df, X, y = _real(300)
    for model in ("rf", "xgb", "lgbm", "mlp"):
        p = _small(model)
        if model in models.TUNABLE:                       # tuned path adds the fixed seeds
            p = {**p, **CFG["fixed"].get(model, {})}
        a = models.make(model, p)("y").fit(X, y).predict(X.iloc[:50])
        b = models.make(model, p)("y").fit(X, y).predict(X.iloc[:50])
        # RF: parallel trees are summed in thread order -> differences ~1e-14 (same tolerance as test_cv)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 if model == "rf" else 0, err_msg=f"{model} not reproducible")


def check_gpr_learns_only_from_training_rows():
    _, X, y = _real(200)
    tr = np.arange(150)
    g = models.GPR(**{**models.default_params("gpr"), "top_k": 5}).fit(X.iloc[tr], y[tr])
    np.testing.assert_allclose(g.scaler_.mean_, X.iloc[tr].to_numpy().mean(0))
    assert len(g.selected_) == 5 and len(g.selected_features_) == 5
    assert set(g.selected_features_) <= set(X.columns)
    # changing the non-training rows changes nothing in the fitted model
    X2 = X.copy()
    X2.iloc[150:] = X2.iloc[150:] * 3.0
    g2 = models.GPR(**{**models.default_params("gpr"), "top_k": 5}).fit(X2.iloc[tr], y[tr])
    assert list(g2.selected_) == list(g.selected_)
    np.testing.assert_allclose(g2.predict(X.iloc[150:]), g.predict(X.iloc[150:]), rtol=1e-10)
    mu, sd = g.predict(X.iloc[150:], return_std=True)
    assert mu.shape == sd.shape == (50,) and (sd > 0).all()
    assert g.length_scales_.shape == (5,) and np.isfinite(g.noise_level_)


def check_gpr_fallback_keeps_climate_indices():
    """3T3-D4: top-k by in-fold gain UNION the 4 AC-hour indices, whatever their rank."""
    _, X, y = _real(200)
    g = models.GPR(**{**models.gpr_params(3)}).fit(X, y)
    sel = g.selected_features_
    assert set(CLIMATE) <= set(sel), sel
    top3 = [X.columns[i] for i in g.gain_ranking_[:3]]
    assert set(sel) == set(top3) | set(CLIMATE) and 4 <= len(sel) <= 7, (sel, top3)
    # without top_k: every input, forced list irrelevant
    g_all = models.GPR(**{**models.default_params("gpr"), "always_include": CLIMATE, "length_scale_bounds": (0.01, 1000.0)})
    assert len(g_all._select(np.zeros((5, X.shape[1])), np.zeros(5))) == X.shape[1]
    # a forced column that is not in X, or an array without names, is refused
    for Xbad, why in ((X.drop(columns=["ac_ghi"]), "missing column"), (X.to_numpy(), "no names")):
        try:
            models.GPR(**models.gpr_params(3)).fit(Xbad, y)
        except ValueError:
            continue
        raise AssertionError(f"GPR accepted always_include with {why}")
    # starting length scale = sqrt(number of GP inputs) (config 'sqrt_d', 15 Dec 2026)
    assert CFG["defaults"]["gpr"]["length_scale_init"] == "sqrt_d"
    assert np.isclose(g.length_scale_start_, np.sqrt(len(sel)))
    assert models.GPR(length_scale_init=2.0)._start(9) == 2.0
    try:
        models.GPR(length_scale_init="auto")._start(9)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown length_scale_init accepted")


def check_gpr_learns_with_all_73_inputs():
    """Regression check for the 15 Dec finding: with 73 inputs a start at length 1.0 left the optimiser at its
    start (correlation 0.08 with the truth); the sqrt(d) start learns (0.98)."""
    _, X, y = _real(300)
    tr, te = np.arange(240), np.arange(240, 300)
    g = models.GPR(**models.default_params("gpr")).fit(X.iloc[tr], y[tr])
    assert X.shape[1] == 73 and np.isclose(g.length_scale_start_, np.sqrt(73))
    assert np.corrcoef(g.predict(X.iloc[te]), y[te])[0, 1] > 0.9
    assert not np.allclose(g.length_scales_, g.length_scale_start_), "length scales never moved from the start"


ALL_CHECKS = [check_model_list_and_budgets, check_feature_set_per_target_role, check_widened_ranges_3t3_d3,
              check_config_append_only, check_defaults_match_earlier_steps_and_libraries,
              check_suggestions_stay_inside_frozen_ranges, check_fixed_values_cannot_be_tuned,
              check_unknown_model_rejected, check_every_factory_fits_and_predicts, check_multi_output_factory,
              check_fixed_seeds_reproduce, check_gpr_learns_only_from_training_rows,
              check_gpr_fallback_keeps_climate_indices, check_gpr_learns_with_all_73_inputs]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE MODELS (3T.3) - CHECKS")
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
