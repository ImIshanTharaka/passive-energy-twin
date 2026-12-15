"""
test_benchmark.py - checks for surrogate/benchmark.py (3T.3; Study 1 version: Sub-task 3.3 step 3).

The pre-registered M10 selection rule and the transfer-check rule on hand-made tables with known
answers; CV-stage gate S1 / S1c / S2 and the M7 preview; refusal to score without (or with
mismatched) tuned settings; the GPR fallback decision read from the probe (with the 4 climate
indices kept, 3T3-D4) and the probe's time-limited GPR fit; secondary settings (3T3-D5/D6);
the 2 x 2 factorial; and small real out-of-fold runs for output shape. Training split only.

Run:  ./venv/bin/python surrogate/tests/test_benchmark.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import benchmark as B, cv, features as FE, models, tune
from surrogate.config import CONFIG, PRIMARY_TARGETS, SECONDARY_TARGETS

H, EUI, PK = "cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"    # H = total cooling (primary)
LT = "lighting_kwh_m2"


def _cands(rows):
    return pd.DataFrame([{"model": m, "feature_set": "F-D", "grouped_design_skill": s, "loco_mape_pct": mape}
                         for m, s, mape in rows])


# ── M10 ─────────────────────────────────────────────────────────────────────────────────────

def check_primary_lowest_loco_mape_wins():
    r = B.select_target(_cands([("rf", 0.95, 20.0), ("xgb", 0.96, 12.0), ("lgbm", 0.97, 15.0), ("mlp", 0.93, 30.0)]), H)
    assert r["model"] == "xgb" and r["status"] == "provisional_until_3T.4" and not r["gate_fail"], r
    assert "9 interpolation stations" in r["rule"]


def check_primary_tie_goes_to_lightgbm():
    r = B.select_target(_cands([("xgb", 0.96, 12.0), ("lgbm", 0.95, 12.5)]), EUI)     # exactly 0.5 points
    assert r["model"] == "lgbm" and "LightGBM within the tie margin" in r["rule"], r
    r = B.select_target(_cands([("xgb", 0.96, 12.0), ("lgbm", 0.95, 12.51)]), EUI)    # just outside
    assert r["model"] == "xgb", r


def check_primary_skill_bar_filters_first():
    # the lowest MAPE has skill 0.89 < 0.90 -> excluded
    r = B.select_target(_cands([("mlp", 0.89, 5.0), ("rf", 0.92, 20.0), ("lgbm", 0.95, 18.0)]), H)
    assert r["model"] == "lgbm" and r["n_passing"] == 2, r
    # nobody passes -> best grouped skill, gate FAIL recorded
    r = B.select_target(_cands([("mlp", 0.85, 5.0), ("rf", 0.88, 20.0)]), H)
    assert r["model"] == "rf" and r["gate_fail"], r


def check_secondary_highest_skill_and_tie():
    c = pd.DataFrame([{"model": "gpr", "feature_set": "F", "grouped_design_skill": 0.950},
                      {"model": "lgbm", "feature_set": "F", "grouped_design_skill": 0.946}])
    r = B.select_target(c, LT)
    assert r["model"] == "lgbm" and r["status"] == "final" and r["skill_bar"] == 0.85, r
    c.loc[1, "grouped_design_skill"] = 0.9449
    assert B.select_target(c, LT)["model"] == "gpr"


def check_gate_cv_stage():
    """S1: skill >= 0.90 (FAIL), no pooled-R2 mark (3T1-D6); S1c: cooler stations lowest within R2 >= 0.80 (WARN);
    S2: secondary skill >= 0.85 (WARN)."""
    table = pd.DataFrame([
        {"model": "lgbm", "feature_set": "F-D", "target": H, "grouped_design_skill": 0.95, "grouped_r2": 0.80,
         "grouped_cool_within_r2_min": 0.79, "grouped_cool_worst_station": "kandy"},
        {"model": "mlp", "feature_set": "F-D", "target": EUI, "grouped_design_skill": 0.89, "grouped_r2": 0.99,
         "grouped_cool_within_r2_min": 0.90, "grouped_cool_worst_station": "diyatalawa"},
        {"model": "lgbm", "feature_set": "F", "target": LT, "grouped_design_skill": 0.84, "grouped_r2": 0.95}])
    sel = {H: {"model": "lgbm", "feature_set": "F-D"}, EUI: {"model": "mlp", "feature_set": "F-D"},
           LT: {"model": "lgbm", "feature_set": "F"}}
    g = B.gate_cv_stage(sel, table)
    assert g[H]["S1"]["result"] == "PASS"                                # low pooled R2 has no mark
    assert g[H]["S1c"]["result"] == "WARN" and g[H]["S1c"]["worst_station"] == "kandy"
    assert g[EUI]["S1"]["result"] == "FAIL" and g[EUI]["S1c"]["result"] == "PASS"
    assert set(g[LT]) == {"S2"} and g[LT]["S2"]["result"] == "WARN"


def check_m7_preview():
    tuned = pd.DataFrame([{"model": "lgbm", "feature_set": "F-D", "target": t, "loco_median_abs_bias_pct": b}
                          for t, b in ((H, 12.0), (EUI, 8.0), (PK, 30.0))])
    sel = {t: {"model": "lgbm", "feature_set": "F-D"} for t in PRIMARY_TARGETS}
    m = B.m7_preview(sel, tuned)
    assert m["values"] == {H: 12.0, EUI: 8.0} and m["would_trigger"] and m["limit_pct"] == 10.0   # peak not in M7
    tuned.loc[0, "loco_median_abs_bias_pct"] = 9.9
    assert not B.m7_preview(sel, tuned)["would_trigger"]


# ── transfer check and helpers ──────────────────────────────────────────────────────────────

def check_transfer_rule():
    rows = []
    for m, fd, r in (("xgb", 0.95, 0.85), ("gpr", 0.90, 0.90), ("mlp", 0.80, 0.85)):
        for t in PRIMARY_TARGETS:
            rows += [{"model": m, "feature_set": "F-D", "target": t, "grouped_design_skill": fd},
                     {"model": m, "feature_set": "R", "target": t, "grouped_design_skill": r}]
    tc = B.transfer_check(pd.DataFrame(rows))
    assert set(tc) == {"xgb", "gpr", "mlp"}
    assert not tc["xgb"]["triggered"] and tc["gpr"]["triggered"] and tc["mlp"]["triggered"]   # equal = not higher


def check_best_other_excludes_lightgbm():
    t = pd.DataFrame([{"model": m, "grouped_design_skill": s} for m, s in
                      (("lgbm", 0.99), ("xgb", 0.95), ("gpr", 0.96), ("rf", 0.93), ("mlp", 0.94))])
    assert B.best_other(t) == "gpr"


def _with_tmp_out(fn):
    with tempfile.TemporaryDirectory() as tmp:
        old_t, old_b = tune.OUT, B.OUT
        tune.OUT = B.OUT = Path(tmp)
        try:
            fn(Path(tmp))
        finally:
            tune.OUT, B.OUT = old_t, old_b


def check_refuses_missing_or_mismatched_tuned_settings():
    def body(tmp):
        try:
            B.tuned_params_for("lgbm", PRIMARY_TARGETS, dev=False)
        except SystemExit:
            pass
        else:
            raise AssertionError("scored without tuned settings")
        d = tmp / "tuning"
        d.mkdir()
        rec = {"feature_set": "F-D", "params": {"n_estimators": 10}}
        (d / "best_params.json").write_text(json.dumps({"studies": {f"lgbm__{t}": rec for t in PRIMARY_TARGETS}}))
        got = B.tuned_params_for("lgbm", PRIMARY_TARGETS, dev=False, feature_set="F-D")
        assert got[H] == {"n_estimators": 10}
        try:
            B.tuned_params_for("lgbm", PRIMARY_TARGETS, dev=False, feature_set="S")
        except SystemExit:
            pass
        else:
            raise AssertionError("mismatched feature set accepted")
        g = B.tuned_params_for("gpr", PRIMARY_TARGETS, dev=False, gpr_top_k=15)
        assert g[H]["top_k"] == 15 and g[H]["nu"] == 2.5 and g[H]["always_include"] == list(models.GPR_ALWAYS)
    _with_tmp_out(body)


def check_secondary_settings_3t3_d5_d6():
    """LightGBM: its own secondary studies on F (checked); MLP: the primary-tuned net (study mlp__all), refitted on F;
    GPR: maximum likelihood with the probe's inputs."""
    def body(tmp):
        d = tmp / "tuning"
        d.mkdir()
        studies = {f"lgbm__{t}": {"feature_set": "F", "params": {"n_estimators": 11}} for t in SECONDARY_TARGETS}
        studies["mlp__all"] = {"feature_set": "F-D", "params": {"width": 64}}
        (d / "best_params.json").write_text(json.dumps({"studies": studies}))
        lg = B.secondary_params("lgbm", False, None)
        assert set(lg) == set(SECONDARY_TARGETS) and lg[LT] == {"n_estimators": 11}
        assert B.secondary_params("mlp", False, None) == {None: {"width": 64}}
        assert B.secondary_params("gpr", False, 15)[LT]["top_k"] == 15
        studies[f"lgbm__{LT}"]["feature_set"] = "F-D"                    # tuned on the wrong set -> refused
        (d / "best_params.json").write_text(json.dumps({"studies": studies}))
        try:
            B.secondary_params("lgbm", False, None)
        except SystemExit:
            return
        raise AssertionError("secondary study tuned on F-D accepted")
    _with_tmp_out(body)


def check_gpr_fallback_read_from_probe():
    def body(tmp):
        try:
            B.resolve_gpr_top_k(dev=False)
        except SystemExit:
            pass
        else:
            raise AssertionError("official stage ran without the timing probe")
        probe = B.out_dir(False) / "timing_probe.json"
        probe.write_text(json.dumps({"gpr_fallback_needed": True}))
        assert B.resolve_gpr_top_k(False) == 15 and B.resolve_gpr_top_k(False, 15) == 15
        p = B.default_for("gpr", False, 15)
        assert p["top_k"] == 15 and p["always_include"] == list(models.GPR_ALWAYS)
        assert "top_k" not in B.default_for("lgbm", False, 15)
        probe.write_text(json.dumps({"gpr_fallback_needed": False}))
        assert B.resolve_gpr_top_k(False) is None and "always_include" not in B.default_for("gpr", False, None)
        try:
            B.resolve_gpr_top_k(False, 15)
        except SystemExit:
            pass
        else:
            raise AssertionError("flag disagreeing with the probe accepted")
        assert B.resolve_gpr_top_k(True) == B.DEV_GPR_TOP_K
    _with_tmp_out(body)


def check_probe_gpr_fit_is_time_limited():
    """The probe stops the full-input GPR fit at the limit (3T3-D4 needs only 'longer than 10 min?')."""
    rng = np.random.default_rng(0)
    X, y = pd.DataFrame(rng.random((40, 3)), columns=list("abc")), rng.random(40)
    s, done = B.timed_gpr_fit(X, y, models.gpr_params(None), limit_s=120)
    assert done and 0 < s < 120, (s, done)
    Xb, yb = pd.DataFrame(rng.random((1500, 30))), rng.random(1500)
    s, done = B.timed_gpr_fit(Xb, yb, models.gpr_params(None), limit_s=2.0)
    assert not done and 2.0 <= s < 30, (s, done)


def check_factorial_table_both_orders():
    """2 x 2 cells -> absolute and relative effects in both orders; GPR has no tuned cells."""
    def tab(rows):
        return pd.DataFrame([{"model": m, "target": t, "grouped_design_skill": sk, "feature_set": fs}
                             for m, fs, t, sk in rows])
    untuned = tab([(m, fs, t, sk) for t in PRIMARY_TARGETS for m, fs, sk in
                   (("xgb", "R", 0.80), ("xgb", "F-D", 0.95), ("gpr", "R", 0.90), ("gpr", "F-D", 0.95))])
    tuned_fd = tab([("xgb", "F-D", t, 0.98) for t in PRIMARY_TARGETS] + [("gpr", "F-D", t, 0.95) for t in PRIMARY_TARGETS])
    tuned_r = tab([("xgb", "R", t, 0.90) for t in PRIMARY_TARGETS])
    f = B.factorial_table(untuned, tuned_fd, tuned_r)
    x = f[(f.model == "xgb") & (f.target == H)].iloc[0]
    assert np.isclose(x.features_gain_untuned, 0.15) and np.isclose(x.features_gain_tuned, 0.08)
    assert np.isclose(x.tuning_gain_R, 0.10) and np.isclose(x.tuning_gain_FD, 0.03)
    assert np.isclose(x.features_rel_untuned, 0.75) and np.isclose(x.features_rel_tuned, 0.8)    # 0.08 / 0.10
    assert np.isclose(x.tuning_rel_R, 0.5) and np.isclose(x.tuning_rel_FD, 0.6)                  # 0.03 / 0.05
    assert np.isclose(x.both_rel, 0.9)
    g = f[(f.model == "gpr") & (f.target == H)].iloc[0]
    assert not g.tuned_by_optuna and np.isnan(g.R_tuned) and np.isnan(g.FD_tuned) and np.isclose(g.features_gain_untuned, 0.05)
    assert np.isclose(B.rel_gain(0.740, 0.947), 0.207 / 0.260)


def check_small_real_oof_shapes():
    df, _ = cv.load_training()
    keep = set(df["design_id"].astype(str).unique()[:60])
    df = df[df["design_id"].astype(str).isin(keep)].reset_index(drop=True)
    F = FE.engineer(df)
    X = F[FE.feature_set("F-D")]
    folds = cv.grouped_folds(df)
    p = {**models.default_params("lgbm"), "n_estimators": 20}
    oof = B.oof_for("lgbm", {t: p for t in PRIMARY_TARGETS}, df, X, PRIMARY_TARGETS, folds, "grouped")
    assert len(oof) == 3 * len(df) and list(oof["target"].unique()) == PRIMARY_TARGETS
    g, ps = B.grouped_rows(oof)
    for c in ("grouped_design_skill", "grouped_cool_within_r2_min", "grouped_cool_design_skill", "grouped_worst_station"):
        assert c in g[H], c
    pm = {**models.default_params("mlp"), "max_epochs": 5}
    oof = B.oof_for("mlp", {None: pm}, df, F[FE.feature_set("F")], SECONDARY_TARGETS, folds, "grouped")
    assert len(oof) == 6 * len(df) and set(oof["target"]) == set(SECONDARY_TARGETS)
    fit = B.fit_seconds_per_fold(oof)
    assert (fit > 0).all() and np.isclose(fit.nunique(), 1)          # one net -> same time for every target
    lo = B.oof_for("lgbm", {t: p for t in PRIMARY_TARGETS}, df, X, PRIMARY_TARGETS, cv.loco_folds(df), "loco")
    rows, tab = B.loco_rows(lo)
    assert "loco_mape_pct" in rows[H] and "loco_ext_mape_pct" in rows[H]        # interpolation + Nuwara Eliya
    assert set(tab["subset"]) == {"interpolation", "extrapolation"}


ALL_CHECKS = [check_primary_lowest_loco_mape_wins, check_primary_tie_goes_to_lightgbm,
              check_primary_skill_bar_filters_first, check_secondary_highest_skill_and_tie, check_gate_cv_stage,
              check_m7_preview, check_transfer_rule, check_best_other_excludes_lightgbm,
              check_refuses_missing_or_mismatched_tuned_settings, check_secondary_settings_3t3_d5_d6,
              check_gpr_fallback_read_from_probe, check_probe_gpr_fit_is_time_limited,
              check_factorial_table_both_orders, check_small_real_oof_shapes]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE BENCHMARK (3T.3) - CHECKS")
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
