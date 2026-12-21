"""
test_explain.py - checks for surrogate/explain.py (3T.6; Study 1 version at tag study1-final).

Key checks: the explain_3t6 config agrees with the deployed set (3T5-D1) and the gate marks S5/S6; only training
stations can be predicted and the 4 climate inputs come from the station; the final-fit code reproduces the CV
code exactly (pipeline check, on a small sample with small models); save -> load predicts identically and a
changed file is refused; the network keeps the right 3 of its 9 outputs; the one-at-a-time counting rules and
gate S5 on synthetic tables; the 2T.5 runs load as 94 runs / 45 informative pairs; the reversal size; S6 is
judged only at the stations named for each expectation; the climate player swaps a whole station; SHAP adds
up; group shares; the re-check reads the 2T.7 file and the saved predictions consistently. Training split only.

Run:  ./venv/bin/python surrogate/tests/test_explain.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import explain as E
from surrogate import features as FE
from surrogate.config import CONFIG, STATION_GROUPS

_CACHE: dict = {}


def _df() -> pd.DataFrame:
    if "df" not in _CACHE:
        _CACHE["df"] = E.load(dev=True)                      # fixed 25 % of designs, all their stations
    return _CACHE["df"]


def _small() -> pd.DataFrame:
    """About 120 designs at all their stations - enough for 5 grouped folds, fast to fit."""
    if "small" not in _CACHE:
        df = _df()
        ids = np.sort(df["design_id"].astype(str).unique())
        keep = set(np.random.default_rng(1).choice(ids, 120, replace=False))
        _CACHE["small"] = df[df["design_id"].astype(str).isin(keep)].reset_index(drop=True)
    return _CACHE["small"]


def _tiny_params() -> dict:
    p = E.model_params(dev=True)
    p["network"].update(max_epochs=8, patience=3)
    p["peak"]["n_estimators"] = 20
    return p


def _fm() -> E.FinalModels:
    if "fm" not in _CACHE:
        objects, _ = E.fit_objects(_small(), _tiny_params(), log=lambda m: None)
        _CACHE["fm"] = E.FinalModels(objects)
    return _CACHE["fm"]


# ── config and data ─────────────────────────────────────────────────────────────────────────

def check_config_matches_deployed_set_and_gate():
    dep = CONFIG["uncertainty_3t5"]["deployed"]
    for t in E.TARGETS:
        model = "mlp" if E.TARGET_OBJECT[t] == "network" else "xgb"
        assert dep[t]["model"] == model and dep[t]["feature_set"] == E.FEATURE_SET == "F-D", t
    assert sorted(E.TARGETS) == sorted(dep)
    g = CONFIG["gate"]
    assert E.MIN_SIGN_SHARE == g["S5"]["share_sign_correct_min"]
    assert E.OAT_REL * 100 == g["S5"]["min_abs_delta_pct"]
    assert E.MAX_REVERSING == g["S6"]["max_share_reversals"]
    assert E.JUDGED_AT["warm"] == tuple(STATION_GROUPS["warm"]) and len(E.JUDGED_AT["warm"]) == 6
    wwr = [e for e in E.EXPECTATIONS if e[0].startswith("wwr_")]
    assert len(wwr) == 4 and all(e[3] == "warm" for e in wwr)
    assert all(e[3] == "all" for e in E.EXPECTATIONS if not e[0].startswith("wwr_"))
    assert "roof_u_value" not in {e[0] for e in E.EXPECTATIONS}      # direction differs by station (plan D3)


def check_raw_frame_training_stations_only():
    tab = E.station_table()
    assert len(tab) == 10 and list(tab.columns) == FE.CLIMATE_INPUTS
    designs = _df()[FE.DESIGN_INPUTS].head(3)
    raw = E.raw_frame(designs, ["colombo", "kandy", "nuwara_eliya"])
    assert np.allclose(raw[FE.CLIMATE_INPUTS].to_numpy(), tab.loc[["colombo", "kandy", "nuwara_eliya"]].to_numpy())
    assert np.allclose(raw[FE.DESIGN_INPUTS].to_numpy(), designs.to_numpy())
    for bad in ("badulla", "kurunegala", "mannar", "london"):
        try:
            E.raw_frame(designs, bad)
        except KeyError:
            continue
        raise AssertionError(f"{bad} accepted")
    # the station table equals the climate inputs of every training row
    df = _df()
    assert np.allclose(E.raw_frame(df, df["climate_key"])[FE.CLIMATE_INPUTS].to_numpy(),
                       df[FE.CLIMATE_INPUTS].to_numpy())


def check_holdout_rows_refused():
    from surrogate.cv import HoldoutLeakError
    df = _small().copy()
    df.loc[0, "batch"] = "holdout_id"
    try:
        E.fit_objects(df, _tiny_params(), log=lambda m: None)
    except HoldoutLeakError:
        return
    raise AssertionError("a holdout row reached fit_objects")


# ── final models ────────────────────────────────────────────────────────────────────────────

def check_pipeline_check_reproduces_cv_code():
    """fit_objects on fold 0 == cv.cross_val_predict(_multi) on fold 0 (the code that made the saved predictions)."""
    from surrogate import benchmark as B, cv
    df = _small()
    p = _tiny_params()
    X = df.pipe(lambda d: FE.engineer(d)[FE.feature_set("F-D")])
    folds = cv.grouped_folds(df)
    oof = pd.concat([B.oof_for("mlp", {None: p["network"]}, df, X, E.NET_TARGETS, folds, "grouped"),
                     B.oof_for("xgb", {E.PEAK_TARGETS[0]: p["peak"]}, df, X, E.PEAK_TARGETS, folds, "grouped")])
    original = E.saved_oof
    try:
        E.saved_oof = lambda t, scheme="grouped": oof[oof["target"] == t][["run_id", "y", "yhat"]].reset_index(drop=True)
        res = E.pipeline_check(df, p, log=lambda m: None)
    finally:
        E.saved_oof = original
    assert sorted(res) == sorted(E.TARGETS)
    for t, r in res.items():
        assert r["ok"] and r["max_rel_diff"] <= 1e-9, (t, r)


def check_save_load_identical_and_tamper_refused():
    fm = _fm()
    raw = _df()[["climate_key", *FE.RAW_INPUTS]].head(200)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        man = fm.save(d, {})
        assert set(man["objects"]) == {"network", "peak"}
        assert man["feature_columns"] == FE.feature_set("F-D")
        back = E.FinalModels.load(d)
        assert np.array_equal(fm.predict(raw).to_numpy(), back.predict(raw).to_numpy())
        with open(d / "peak.pkl", "ab") as fh:
            fh.write(b"x")
        try:
            E.FinalModels.load(d)
        except RuntimeError:
            pass
        else:
            raise AssertionError("changed model file accepted")


def check_network_keeps_the_right_outputs():
    from surrogate.config import ALL_TARGETS
    fm = _fm()
    raw = _df()[["climate_key", *FE.RAW_INPUTS]].head(50)
    full = fm.objects["network"].predict(E.model_matrix(raw))
    assert full.shape == (50, len(ALL_TARGETS))
    pred = fm.predict(raw)
    assert list(pred.columns) == E.TARGETS
    for t in E.NET_TARGETS:
        assert np.array_equal(pred[t].to_numpy(), full[:, ALL_TARGETS.index(t)]), t
    assert np.array_equal(pred[E.PEAK_TARGETS[0]].to_numpy(),
                          fm.objects["peak"].predict(E.model_matrix(raw)).astype(float))
    # chunking does not change predictions
    old = E.CHUNK
    try:
        E.CHUNK = 7
        assert np.allclose(fm.predict(raw).to_numpy(), pred.to_numpy(), rtol=1e-6, atol=1e-9)
    finally:
        E.CHUNK = old


# ── edge test (S5) ──────────────────────────────────────────────────────────────────────────

def _synthetic_oat(rows):
    tab = pd.DataFrame(rows, columns=["parameter", "bound", "climate_key", "target", "duplicate_of_base",
                                      "ep_base", "d_ep", "model_base", "d_model"])
    return E.classify_oat(tab)


def check_oat_counting_rules_and_s5():
    C = "cooling_total_kwh_m2"
    rows = [("glazing_shgc", "hi", "colombo", C, False, 100.0, 20.0, 100.0, 15.0),    # strong, counted, right
            ("glazing_shgc", "lo", "colombo", C, False, 100.0, -20.0, 100.0, -9.0),   # strong, counted, right
            ("floor_area", "hi", "colombo", C, False, 100.0, -5.0, 100.0, -1.0),      # other, counted, right
            ("sidefin_depth", "hi", "colombo", C, False, 100.0, 1.9, 100.0, -3.0),    # 1.9 % -> not counted
            ("orientation", "hi", "colombo", C, True, 100.0, 9.0, 100.0, -9.0)]       # duplicate -> dropped
    tab = _synthetic_oat(rows)
    assert tab["counted"].tolist() == [True, True, True, False, False]
    r = E.s5(tab)
    assert r["status"] == "PASS" and r["n_counted"] == 3 and r["n_counted_strong"] == 2
    assert r["n_dropped_duplicate_pairs"] == 1
    # one strong miss -> FAIL even with a high share
    many = rows + [("floor_area", "lo", "colombo", C, False, 100.0, 5.0, 100.0, 2.0)] * 20
    many[1] = ("glazing_shgc", "lo", "colombo", C, False, 100.0, -20.0, 100.0, 1.0)
    r = E.s5(_synthetic_oat(many))
    assert r["share_sign_correct"] > 0.9 and not r["strong_all_sign_correct"] and r["status"] == "FAIL"
    # share below 90 % with all strong right -> FAIL
    low = rows + [("floor_area", "lo", "colombo", C, False, 100.0, 5.0, 100.0, -2.0)]
    r = E.s5(_synthetic_oat(low))
    assert r["strong_all_sign_correct"] and r["share_sign_correct"] == 0.75 and r["status"] == "FAIL"


def check_oat_runs_load():
    oat = E.load_oat()
    assert len(oat) == 94 and set(oat["climate_key"]) == set(E.OAT_STATIONS)
    assert (oat["design_id"] == "BASE").sum() == 2
    fm = _fm()
    tab = E.oat_table(fm, oat)
    assert len(tab) == 92 * len(E.OAT_TARGETS)
    dup = tab.loc[tab["duplicate_of_base"], ["parameter", "bound"]].drop_duplicates()
    assert dup.values.tolist() == [["orientation", "hi"]], dup
    assert tab.loc[tab["informative"], ["parameter", "bound"]].drop_duplicates().shape[0] == 45
    # EnergyPlus values come from the parser columns of the 4 deployed targets
    base = oat[oat["design_id"] == "BASE"].set_index("climate_key")
    assert (base[E.OAT_TARGETS] > 0).all().all()


# ── sweeps (S6) ─────────────────────────────────────────────────────────────────────────────

def check_reversal_size():
    Y = np.array([[1, 2, 3, 4], [1, 3, 2, 4], [4, 3, 2, 1], [1, 1, 1, 1], [2, 5, 1, 6]], float)
    assert np.allclose(E.reversal_size(Y, "up"), [0, 1, 3, 0, 4])
    assert np.allclose(E.reversal_size(Y, "down"), [3, 3, 0, 0, 5])
    try:
        E.reversal_size(Y, "sideways")
    except ValueError:
        return
    raise AssertionError("bad direction accepted")


def check_sweep_grid_bounds():
    from surrogate.uncertainty import design_bounds
    b = design_bounds()
    for inp in dict.fromkeys(e[0] for e in E.EXPECTATIONS):
        g = E.sweep_grid(inp)
        assert len(g) == E.SWEEP_POINTS and g[0] == b.loc[inp, "min"] and g[-1] == b.loc[inp, "max"]
    try:
        E.sweep_grid("n_floors")
    except ValueError:
        return
    raise AssertionError("integer input swept")


def check_s6_judged_only_at_named_stations():
    fm = _fm()
    starts = E.sweep_starts(_df(), 3)
    assert starts.groupby("climate_key").size().eq(3).all() and starts["climate_key"].nunique() == 10
    rmse = {t: 1e9 for t in E.TARGETS}                       # nothing can reverse
    sw, curves = E.run_sweeps(fm, starts, rmse)
    pooled, per_s, res = E.s6(sw)
    assert res["status"] == "OK" and len(pooled) == len(E.EXPECTATIONS)
    w = pooled[pooled["input"] == "wwr_south"].iloc[0]
    assert w["n"] == 3 * 6                                    # warm stations only
    assert pooled[pooled["input"] == "glazing_shgc"]["n"].eq(30).all()
    cool = per_s[(per_s["input"] == "wwr_south") & per_s["climate_key"].isin(STATION_GROUPS["cool"])]
    assert len(cool) == 4 and not cool["judged"].any()        # reported, not judged
    # a reversal only at a cool station never flags a warm-only expectation
    sw2 = sw.copy()
    m = (sw2["input"] == "wwr_south") & sw2["climate_key"].isin(STATION_GROUPS["cool"])
    sw2.loc[m, "reverses"] = True
    assert E.s6(sw2)[2]["status"] == "OK"
    m2 = (sw2["input"] == "wwr_south") & sw2["climate_key"].eq("colombo")
    sw2.loc[m2, "reverses"] = True
    assert E.s6(sw2)[2]["status"] == "WARN"
    assert curves[("glazing_shgc", "cooling_total_kwh_m2")].shape == (30, E.SWEEP_POINTS)


# ── SHAP ────────────────────────────────────────────────────────────────────────────────────

def check_climate_player_swaps_a_whole_station():
    fm = _fm()
    stations = sorted(E.station_table().index)
    f = E.OverallModel(fm, "network", stations)
    rows = _df().head(4)
    Z = f.encode(rows)
    fr = f.frame(Z)
    assert list(fr["climate_key"]) == list(rows["climate_key"])
    Z2 = Z.copy()
    Z2[:, -1] = stations.index("jaffna")
    assert np.allclose(f.frame(Z2)[FE.CLIMATE_INPUTS].to_numpy(),
                       np.tile(E.station_table().loc["jaffna"].to_numpy(), (4, 1)))
    Z2[0, -1] = 0.5
    try:
        f.frame(Z2)
    except AssertionError:
        return
    raise AssertionError("a fractional station code was accepted")


def check_shap_additivity_and_groups():
    fm = _fm()
    s = {"rows_per_station": 1, "background": 6, "max_evals": 60}
    frame, info = E.explain_object(fm, "network", _df(), s)
    assert info["n_rows"] == 10 and info["additivity_max_rel_gap"] <= E.ADD_TOL
    assert set(frame["target"]) == set(E.NET_TARGETS)
    players = FE.DESIGN_INPUTS + [E.CLIMATE_PLAYER]
    total = frame["base"] + frame[players].sum(axis=1)
    assert np.allclose(total, frame["prediction"], rtol=1e-4, atol=1e-4)
    g = E.design_groups()
    assert sorted(c for v in g.values() for c in v) == sorted(FE.DESIGN_INPUTS)
    sh = E.group_shares(frame, ["target"], with_climate=True)
    assert np.allclose(sh.drop(columns="target").sum(axis=1), 1.0)
    ps = E.group_shares(frame, ["target", "climate_key"], with_climate=False)
    assert E.CLIMATE_PLAYER not in ps.columns and len(ps) == 30
    ranks, groups_cmp, station_cmp = E.compare_2t7(frame)
    assert set(ranks["target"]) == set(E.NET_TARGETS) and ranks["spearman_23_design_inputs"].between(-1, 1).all()
    assert set(groups_cmp["group"]) == {E.CLIMATE_PLAYER, *g}
    assert set(station_cmp["target"]) <= {"cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"}


# ── re-check ────────────────────────────────────────────────────────────────────────────────

def check_recheck_reads_2t7_file_and_saved_predictions():
    tab = E.recheck_table()
    assert len(tab) == 60 and tab["run_id"].nunique() == 27
    assert set(tab["target"]) == {"cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"}
    rmse = E.deployed_rmse()
    for t, g in tab.groupby("target"):
        oof = E.saved_oof(t).set_index("run_id")
        assert np.allclose(g["abs_err_final"], (oof.loc[g["run_id"], "yhat"] - oof.loc[g["run_id"], "y"]).abs())
        assert g["rmse_final"].eq(rmse[t]).all() and rmse[t] > 0
    assert (tab["still_wrong"] == (tab["abs_err_final"] > E.RECHECK_X * tab["rmse_final"])).all()
    res = E.recheck_summary(tab)
    assert res["n_runs"] == 27 and res["n_still_wrong"] == int(tab["still_wrong"].sum())


ALL_CHECKS = [check_config_matches_deployed_set_and_gate, check_raw_frame_training_stations_only,
              check_holdout_rows_refused, check_pipeline_check_reproduces_cv_code,
              check_save_load_identical_and_tamper_refused, check_network_keeps_the_right_outputs,
              check_oat_counting_rules_and_s5, check_oat_runs_load, check_reversal_size, check_sweep_grid_bounds,
              check_s6_judged_only_at_named_stations, check_climate_player_swaps_a_whole_station,
              check_shap_additivity_and_groups, check_recheck_reads_2t7_file_and_saved_predictions]


def main():
    total = failed = 0
    print("=" * 72)
    print("FINAL MODELS, PHYSICS CHECKS AND EXPLANATIONS (3T.6) - CHECKS")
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
