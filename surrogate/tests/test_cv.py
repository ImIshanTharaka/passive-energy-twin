"""
test_cv.py - checks for surrogate/cv.py, metrics.py and config.yaml (Study 2, step 3T.1).

Synthetic checks with known answers (fold isolation, LOCO isolation, holdout guard for all three holdout
batches, every metric, station groups, the Nuwara Eliya extrapolation split, the M7 trigger), then
checks on the real training split (read-only): config matches the dataset manifest, the EEBC zones and
the 2T.7 results; folds are identical to 2T.7; the harness reproduces eda_lib.cv_grouped exactly on a
small forest. The holdout split is never read.

Run:  ./venv/bin/python surrogate/tests/test_cv.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from eda import eda_lib as L
from surrogate import cv, metrics as M
from surrogate.config import (ALL_TARGETS, CONFIG, CONFIG_PATH, COOL_STATIONS, DATASET_SCHEMA, DATASET_SHA256,
                              EXTRAPOLATION_STATIONS, PRIMARY_TARGETS, S0_REFERENCE, SECONDARY_TARGETS,
                              STATION_GROUPS)
from surrogate.paths import DATASET_DIR

SMALL_RF = dict(n_estimators=30, min_samples_leaf=2, max_features=1 / 3, n_jobs=-1, random_state=0)
_REAL: dict = {}


def _real():
    if not _REAL:
        _REAL["df"], _REAL["cols"] = cv.load_training()
    return _REAL["df"], _REAL["cols"]


def _frame(n_designs=40, climates=("jaffna", "colombo", "kandy", "nuwara_eliya"), anchors=10, seed=7):
    """Synthetic training frame: `anchors` designs at every station, the rest station-specific."""
    rng = np.random.default_rng(seed)
    effect = {"jaffna": 150.0, "colombo": 140.0, "kandy": 105.0, "nuwara_eliya": 47.0}
    rows, nxt = [], anchors
    for c in climates:
        ids = [f"A{i:03d}" for i in range(anchors)]
        for _ in range(n_designs - anchors):
            ids.append(f"B{nxt:03d}")
            nxt += 1
        rows += [{"run_id": f"main_{d}_{c}", "batch": "main", "design_id": d, "climate_key": c,
                  "clim": effect[c]} for d in ids]
    df = pd.DataFrame(rows)
    vals = {d: rng.uniform(0, 1, 2) for d in df["design_id"].unique()}
    D = np.vstack([vals[d] for d in df["design_id"]])
    df["x1"], df["x2"] = D[:, 0], D[:, 1]
    df["y"] = df["clim"] + 30 * df["x1"] - 10 * df["x2"] + rng.normal(0, 0.5, len(df))
    return df


class ClimateMean:
    """Predicts the training mean of each station code (column 0): the 'lazy' baseline."""
    def fit(self, X, y):
        X = np.asarray(X, float)
        self.means = pd.Series(y).groupby(X[:, 0]).mean().to_dict()
        self.overall = float(np.mean(y))
        return self

    def predict(self, X):
        return np.array([self.means.get(v, self.overall) for v in np.asarray(X, float)[:, 0]])


# ── config ───────────────────────────────────────────────────────────────────

def check_config_matches_eda_lib_and_manifest():
    p = CONFIG["protocol"]
    assert CONFIG["study"] == 2
    assert p["seed"] == L.SEED and p["grouped_cv"]["n_folds"] == L.N_FOLDS and p["grouped_cv"]["shuffle"] is True
    assert p["grouped_cv"]["group"] == "design_id" and p["loco"]["group"] == "climate_key"
    assert PRIMARY_TARGETS == list(L.PRIMARY_TARGETS) and SECONDARY_TARGETS == list(L.SECONDARY_TARGETS)
    assert S0_REFERENCE["rf_params"] == L.RF_PARAMS == CONFIG["reference_2t7"]["rf_params"]
    manifest = json.loads((DATASET_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    for split in ("training", "holdout"):
        assert manifest["files"][split]["sha256"] == DATASET_SHA256[split], split
    assert manifest["schema_version"] == DATASET_SCHEMA == 3
    assert manifest["columns"]["climate_inputs"] == CONFIG["dataset_revision"]["climate_inputs"]
    assert manifest["target_roles"] == {**{t: "primary" for t in PRIMARY_TARGETS},
                                        **{t: "secondary" for t in SECONDARY_TARGETS}}
    assert CONFIG["protocol"]["holdout"]["batches"] == {"holdout_id": 200, "holdout_ood": 300, "holdout_both": 60}
    assert not any("heating" in t for t in ALL_TARGETS)                     # 3T1-D2: heating is a diagnostic


def check_config_matches_2t7_results():
    eda = json.loads((L.ROOT / "outputs" / "eda" / "eda_metrics.json").read_text(encoding="utf-8"))
    assert eda["dataset_sha256"]["training"] == DATASET_SHA256["training"]
    assert eda["rf_params"] == S0_REFERENCE["rf_params"] and eda["fast"] is False
    ref = {r["target"]: r["design_skill"] for r in eda["signal_grouped"]}
    assert set(ref) == set(ALL_TARGETS) == set(S0_REFERENCE["design_skill"])
    for t, v in S0_REFERENCE["design_skill"].items():
        assert abs(ref[t] - v) < 5e-7, f"{t}: config {v} vs 2T.7 {ref[t]}"


def check_config_append_only():
    """The 3T.1 part of config.yaml is unchanged (MD5 0300ac9e...); the schema 3 revision block supersedes
    dataset_sha256 / reference_2t7, which keep their schema 2 values as the record."""
    text = CONFIG_PATH.read_text(encoding="utf-8")
    cut = text.index("\n# ── Added 14 Dec 2026: dataset revision")
    assert hashlib.md5(text[:cut].encode("utf-8")).hexdigest() == "0300ac9eb3afe718cb95100feb2c4485"
    assert CONFIG["dataset_sha256"]["training"].startswith("806943b1")          # schema 2 record
    assert CONFIG["reference_2t7"]["design_skill"]["cooling_total_kwh_m2"] == 0.735643
    rev = CONFIG["dataset_revision"]
    assert rev["supersedes"] == ["dataset_sha256", "reference_2t7"] and rev["schema"] == 3
    assert DATASET_SHA256 == rev["dataset_sha256"] and S0_REFERENCE == rev["reference"]


def check_gate_thresholds_frozen():
    g, s = CONFIG["gate"], CONFIG["selection"]
    assert list(g) == ["S0", "S1", "S1c", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    assert g["S0"]["tolerance"] == 0.002 and CONFIG["reference_2t7"]["tolerance"] == 0.002
    assert S0_REFERENCE["tolerance"] == 0.002
    assert g["S1"]["design_skill_min"] == 0.90 and "pooled_r2_min" not in g["S1"]          # 3T1-D6
    assert g["S1c"]["within_station_r2_min"] == 0.80 and g["S1c"]["severity"] == "WARN"
    assert g["S2"]["design_skill_min"] == 0.85 and g["S3"]["design_skill_min"] == 0.88
    assert g["S3"]["pooled_r2_max_drop"] == 0.03
    assert g["S4"]["cooling_eui_mape_max_pct"] == 10 and g["S4"]["peak_mape_max_pct"] == 15
    assert g["S4"]["spearman_min"] == 0.90
    assert g["S7"]["coverage_min"] == 0.85 and g["S7"]["coverage_max"] == 0.95
    assert g["S8"]["single_design_ms_max"] == 50 and g["S8"]["batch_designs_per_s_min"] == 10000
    assert {k: v["severity"] for k, v in g.items()} == {"S0": "FAIL", "S1": "FAIL", "S1c": "WARN", "S2": "WARN",
                                                         "S3": "FAIL", "S4": "WARN", "S5": "FAIL", "S6": "WARN",
                                                         "S7": "WARN", "S8": "FAIL"}
    assert s["primary_skill_min"] == 0.90 and s["secondary_skill_min"] == 0.85
    assert CONFIG["m7_trigger"] == {"loco_median_abs_bias_pct": 10.0, "targets": ["cooling_total_kwh_m2", "eui_kwh_m2"]}
    assert CONFIG["signed_off"] == "2026-12-11"


def check_station_groups_config():
    assert STATION_GROUPS == {"cool": ["diyatalawa", "kandy", "nuwara_eliya", "ratnapura"],
                              "warm": ["batticaloa", "colombo", "galle", "hambantota", "jaffna", "trincomalee"]}
    assert COOL_STATIONS == STATION_GROUPS["cool"] and EXTRAPOLATION_STATIONS == ["nuwara_eliya"]
    assert set(EXTRAPOLATION_STATIONS) <= set(COOL_STATIONS)


# ── folds (synthetic) ────────────────────────────────────────────────────────

def check_grouped_folds_isolate_designs():
    df = _frame()
    folds = cv.grouped_folds(df)
    assert len(folds) == 5
    for f in folds:
        assert not set(df["design_id"].iloc[f.train]) & set(df["design_id"].iloc[f.test])
    tested = np.sort(np.concatenate([f.test for f in folds]))
    assert np.array_equal(tested, np.arange(len(df)))


def check_loco_never_trains_on_held_out_station():
    df = _frame()
    folds = cv.loco_folds(df)
    assert [f.name for f in folds] == sorted(df["climate_key"].unique())
    for f in folds:
        assert set(df["climate_key"].iloc[f.test]) == {f.name}
        assert f.name not in set(df["climate_key"].iloc[f.train])
    oof = cv.run_loco(df, df[["x1", "x2"]], ["y"], lambda t: RandomForestRegressor(**SMALL_RF))
    assert len(oof) == len(df) and oof["run_id"].is_unique
    assert (oof["fold"] == oof["climate_key"]).all()


def check_holdout_rows_rejected_everywhere():
    df = _frame()
    for batch in ("holdout_id", "holdout_ood", "holdout_both", "pilot"):
        bad = df.copy()
        bad.loc[0, "batch"] = batch
        calls = [lambda: cv.grouped_folds(bad), lambda: cv.loco_folds(bad),
                 lambda: cv.cross_val_predict(bad, bad[["x1"]], ["y"], lambda t: ClimateMean(),
                                              cv.grouped_folds(df), "grouped")]
        for call in calls:
            try:
                call()
            except L.HoldoutLeakError:
                continue
            raise AssertionError(f"a {batch} row was accepted")
    try:
        cv.grouped_folds(df.drop(columns="batch"))
    except L.HoldoutLeakError:
        pass
    else:
        raise AssertionError("frame without a batch column was accepted")


def check_x_must_align_with_df():
    df = _frame()
    try:
        cv.cross_val_predict(df, df[["x1"]].iloc[:-1], ["y"], lambda t: ClimateMean(), cv.grouped_folds(df), "g")
    except ValueError:
        return
    raise AssertionError("misaligned X accepted")


def check_harness_is_model_agnostic():
    """A non-sklearn object works: the station-mean model has design skill about 0; a model that sees
    the (linear) design signal has skill close to 1."""
    df = _frame()
    df["code"] = df["climate_key"].map({c: i for i, c in enumerate(sorted(df["climate_key"].unique()))}).astype(float)
    lazy = cv.run_grouped(df, df[["code"]], ["y"], lambda t: ClimateMean())
    sk_lazy = M.design_skill(lazy["y"], lazy["yhat"], lazy["climate_key"])
    assert abs(sk_lazy) < 0.1, sk_lazy
    X = pd.get_dummies(df["climate_key"], dtype=float).join(df[["x1", "x2"]])
    lin = cv.run_grouped(df, X, ["y"], lambda t: LinearRegression())
    sk_lin = M.design_skill(lin["y"], lin["yhat"], lin["climate_key"])
    assert sk_lin > 0.95, sk_lin


# ── metrics (synthetic, known answers) ───────────────────────────────────────

def _loco_oof(shift_pct: float, reverse: bool = False, stations=(("colombo", 100.0), ("kandy", 50.0))):
    rows = []
    for c, level in stations:
        y = level + np.arange(20, dtype=float)
        yhat = (y[::-1] if reverse else y) + level * shift_pct / 100      # shift by shift_pct % of the level
        rows.append(pd.DataFrame({"run_id": [f"{c}{i}" for i in range(20)], "design_id": [f"d{i}" for i in range(20)],
                                  "climate_key": c, "target": "cooling_total_kwh_m2", "fold": c,
                                  "y": y, "yhat": yhat, "fit_s": 0.0, "scheme": "loco"}))
    return pd.concat(rows, ignore_index=True)


def check_loco_bias_and_bias_removed_r2():
    s, tab = M.loco_summary(_loco_oof(10.0))
    # yhat = y + 10 % of each station's base level -> bias = 10 % * level / mean(y)
    k = tab.set_index("climate_key").loc["kandy"]
    assert abs(k["bias_pct"] - 100 * 5.0 / 59.5) < 1e-9, k["bias_pct"]
    assert abs(k["r2_bias_removed"] - 1.0) < 1e-12 and abs(k["spearman"] - 1.0) < 1e-12 and k["top_hit"] == 1.0
    assert list(s["subset"]) == ["interpolation"]
    row = s.iloc[0]
    assert abs(row["bias_removed_r2"] - 1.0) < 1e-12 and row["stations"] == 2
    assert row["worst_station"] == "colombo"


def check_nuwara_eliya_reported_as_extrapolation():
    """3T1-D4: the cold-edge fold gets its own summary row and never enters the interpolation summary."""
    oof = _loco_oof(0.0, stations=(("colombo", 100.0), ("kandy", 50.0)))
    ne = _loco_oof(40.0, stations=(("nuwara_eliya", 30.0),))
    s, tab = M.loco_summary(pd.concat([oof, ne], ignore_index=True))
    s = s.set_index("subset")
    assert list(s.index) == ["interpolation", "extrapolation"]
    assert s.loc["interpolation", "stations"] == 2 and s.loc["extrapolation", "stations"] == 1
    assert abs(s.loc["interpolation", "median_abs_bias_pct"]) < 1e-9          # Nuwara Eliya's +bias not mixed in
    assert s.loc["extrapolation", "worst_station"] == "nuwara_eliya"
    assert abs(s.loc["extrapolation", "max_abs_bias_pct"] - 100 * 12.0 / 39.5) < 1e-9
    assert tab.set_index("climate_key").loc["nuwara_eliya", "subset"] == "extrapolation"
    fired, vals = M.m7_triggered(s.reset_index().assign(target="cooling_total_kwh_m2").pipe(
        lambda d: pd.concat([d, d.assign(target="eui_kwh_m2")], ignore_index=True)))
    assert not fired and vals == {"cooling_total_kwh_m2": 0.0, "eui_kwh_m2": 0.0}   # extrapolation row ignored


def check_reversed_ranking_detected():
    s, tab = M.loco_summary(_loco_oof(0.0, reverse=True))
    assert (tab["spearman"] < -0.99).all() and (tab["top_hit"] == 0).all()
    assert abs(s.iloc[0]["median_abs_bias_pct"]) < 1e-9      # level right, ranking wrong


def check_top_hit_rate_known_case():
    y = np.arange(20.0)
    assert M.top_hit_rate(y, y) == 1.0                       # k = 2: designs 0 and 1
    assert M.top_hit_rate(y, np.r_[1.0, 50.0, y[2:]]) == 0.5  # design 1 pushed out, design 2 enters
    assert M.top_hit_rate(y, -y) == 0.0


def check_mape_skips_near_zero_truth():
    y = np.array([0.0, 0.2, 10.0, 20.0])
    yhat = np.array([5.0, 5.0, 11.0, 18.0])
    assert abs(M.mape_pct(y, yhat) - 100 * np.mean([0.1, 0.1])) < 1e-12


def check_m7_trigger_logic():
    s = pd.DataFrame({"target": ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"],
                      "subset": "interpolation", "median_abs_bias_pct": [7.6, 3.9, 50.0]})
    fired, vals = M.m7_triggered(s)
    assert not fired and vals == {"cooling_total_kwh_m2": 7.6, "eui_kwh_m2": 3.9}   # peak not in the rule
    s.loc[1, "median_abs_bias_pct"] = 10.5
    assert M.m7_triggered(s)[0]
    try:
        M.m7_triggered(s[s["target"] != "eui_kwh_m2"])
    except ValueError:
        return
    raise AssertionError("M7 accepted results without EUI")


def check_group_summary_known_case():
    """Perfect at the warm stations, half the design variance missed at one cool station."""
    rows = []
    rng = np.random.default_rng(3)
    for c in ("colombo", "jaffna", "kandy", "nuwara_eliya"):
        y = 50 + rng.normal(0, 10, 40)
        yhat = y.copy()
        if c == "nuwara_eliya":
            yhat = y.mean() + (y - y.mean()) * (1 - np.sqrt(0.5))        # residual = sqrt(0.5) * deviation
        rows.append(pd.DataFrame({"run_id": [f"{c}{i}" for i in range(40)], "design_id": [f"d{i}" for i in range(40)],
                                  "climate_key": c, "target": "eui_kwh_m2", "fold": "0", "y": y, "yhat": yhat,
                                  "fit_s": 0.0, "scheme": "grouped"}))
    oof = pd.concat(rows, ignore_index=True)
    g = M.group_summary(oof).set_index("group")
    assert abs(g.loc["warm", "design_skill"] - 1.0) < 1e-12 and g.loc["warm", "stations"] == 2
    assert abs(g.loc["cool", "within_r2_min"] - 0.5) < 1e-9 and g.loc["cool", "worst_station"] == "nuwara_eliya"
    assert abs(g.loc["cool", "within_r2_mean"] - 0.75) < 1e-9
    summary, per = M.summarise(oof)
    assert abs(summary.iloc[0]["cool_within_r2_min"] - 0.5) < 1e-9
    assert summary.iloc[0]["cool_worst_station"] == "nuwara_eliya"
    assert dict(zip(per["climate_key"], per["group"])) == {"colombo": "warm", "jaffna": "warm",
                                                            "kandy": "cool", "nuwara_eliya": "cool"}


def check_summarise_adds_ranking_columns():
    df = _frame()
    oof = cv.run_grouped(df, df[["clim", "x1", "x2"]], ["y"], lambda t: RandomForestRegressor(**SMALL_RF))
    summary, per = M.summarise(oof)
    assert {"design_skill", "r2", "within_r2_min", "spearman_median", "top_hit_mean"} <= set(summary.columns)
    assert {"spearman", "top_hit", "group"} <= set(per.columns) and len(per) == 4


def check_station_groups_must_match_eebc_zones():
    df = _frame()
    zone = {"colombo": "warm-humid", "jaffna": "warm-dry", "kandy": "mixed", "nuwara_eliya": "upland"}
    df["eebc_zone"] = df["climate_key"].map(zone)
    groups = {"cool": ["kandy", "nuwara_eliya"], "warm": ["colombo", "jaffna"]}
    zones = {"cool": ["mixed", "upland"], "warm": ["warm-dry", "warm-humid"]}
    orig = cv.STATION_GROUPS, cv.STATION_GROUP_ZONES
    try:
        cv.STATION_GROUPS, cv.STATION_GROUP_ZONES = groups, zones
        cv.check_station_groups(df)                                     # consistent: no error
        for bad in ({"cool": ["kandy"], "warm": ["colombo", "jaffna"]},                    # a station missing
                    {"cool": ["kandy", "nuwara_eliya", "colombo"], "warm": ["colombo", "jaffna"]},  # twice
                    {"cool": ["kandy", "colombo"], "warm": ["nuwara_eliya", "jaffna"]}):     # wrong zone
            cv.STATION_GROUPS = bad
            try:
                cv.check_station_groups(df)
            except RuntimeError:
                continue
            raise AssertionError(f"inconsistent station groups accepted: {bad}")
    finally:
        cv.STATION_GROUPS, cv.STATION_GROUP_ZONES = orig


# ── real dataset (read-only, training split only) ────────────────────────────

def check_real_training_split_loads_with_guards():
    df, cols = _real()
    assert df.shape == (4000, 43) and len(cols["inputs"]) == 27 and (df["batch"] == "main").all()
    assert sorted(df["climate_key"].unique()) == sorted(s for g in STATION_GROUPS.values() for s in g)
    assert df.groupby("climate_key").size().eq(400).all()
    assert not set(cols["inputs"]) & set(ALL_TARGETS)


def check_real_folds_identical_to_2t7():
    df, cols = _real()
    groups = df["design_id"].astype(str).to_numpy()
    ref = L.grouped_folds(groups)
    ref2 = list(GroupKFold(n_splits=L.N_FOLDS, shuffle=True, random_state=L.SEED)
                .split(df[cols["inputs"]].to_numpy(float), groups=groups))
    ours = cv.grouped_folds(df)
    assert len(ours) == len(ref) == len(ref2) == 5
    for f, (tr, te), (tr2, te2) in zip(ours, ref, ref2):
        assert np.array_equal(f.train, tr) and np.array_equal(f.test, te)
        assert np.array_equal(f.test, te2)
    loco = cv.loco_folds(df)
    assert len(loco) == 10 and all(len(f.test) == 400 for f in loco)


def check_real_harness_reproduces_eda_lib_exactly():
    """Same folds + same RF -> identical out-of-fold predictions to eda_lib.cv_grouped (small forest)."""
    df, cols = _real()
    t = ["eui_kwh_m2"]
    ref = L.cv_grouped(df, cols["inputs"], t, params=SMALL_RF)
    ours = cv.run_grouped(df, df[cols["inputs"]], t, lambda _: RandomForestRegressor(**SMALL_RF))
    m = ref.merge(ours, on=["run_id", "target"], suffixes=("_ref", "_new"))
    assert len(m) == len(df)
    assert (m["fold_ref"].astype(str) == m["fold_new"]).all()
    np.testing.assert_allclose(m["yhat_new"], m["yhat_ref"], rtol=0, atol=1e-9)
    a, _ = L.evaluate_predictions(ref)
    b, _ = M.summarise(ours)
    for c in ("design_skill", "r2", "within_r2_min"):
        assert abs(a[c].iloc[0] - b[c].iloc[0]) < 1e-12, c
    assert set(b["cool_worst_station"]) <= set(COOL_STATIONS)


# ── multi-output path (added 5 Nov 2026, Sub-task 3.3) ───────────────────────

class MultiLinear:
    """Multi-output linear model that records the groups it was given."""
    def fit(self, X, Y, groups=None):
        self.groups = groups
        self.m = LinearRegression().fit(X, Y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def check_multi_output_matches_single_target_path():
    """One multi-output linear fit per fold = separate linear fits per target (same frame layout)."""
    df = _frame()
    df["y2"] = 2 * df["y"] - 5 * df["x1"]
    X = pd.get_dummies(df["climate_key"], dtype=float).join(df[["x1", "x2"]])
    folds = cv.grouped_folds(df)
    single = cv.cross_val_predict(df, X, ["y", "y2"], lambda t: LinearRegression(), folds, "grouped")
    multi = cv.cross_val_predict_multi(df, X, ["y", "y2"], MultiLinear, folds, "grouped")
    assert list(single.columns) == list(multi.columns)
    for c in ("run_id", "design_id", "climate_key", "target", "fold", "scheme"):
        assert (single[c].to_numpy() == multi[c].to_numpy()).all(), c
    np.testing.assert_allclose(multi["y"], single["y"], rtol=0, atol=0)
    np.testing.assert_allclose(multi["yhat"], single["yhat"], rtol=0, atol=1e-8)


def check_multi_output_passes_training_groups_and_guards():
    df = _frame()
    X = df[["x1", "x2"]]
    seen = []

    class Spy(MultiLinear):
        def fit(self, X, Y, groups=None):
            seen.append(groups)
            return super().fit(X, Y, groups)

    folds = cv.grouped_folds(df)
    cv.cross_val_predict_multi(df, X, ["y"], Spy, folds, "grouped")
    d = df["design_id"].astype(str).to_numpy()
    for f, g in zip(folds, seen):
        assert (g == d[f.train]).all()
    bad = df.copy()
    bad.loc[0, "batch"] = "holdout_id"
    try:
        cv.cross_val_predict_multi(bad, X, ["y"], Spy, folds, "grouped")
    except cv.HoldoutLeakError:
        pass
    else:
        raise AssertionError("holdout row accepted by the multi-output path")

    class WrongShape(MultiLinear):
        def predict(self, X):
            return np.zeros((len(X), 3))

    try:
        cv.cross_val_predict_multi(df, X, ["y"], WrongShape, folds, "grouped")
    except ValueError:
        return
    raise AssertionError("wrong output shape accepted")


ALL_CHECKS = [check_config_matches_eda_lib_and_manifest, check_config_matches_2t7_results, check_config_append_only,
              check_gate_thresholds_frozen,
              check_station_groups_config, check_grouped_folds_isolate_designs,
              check_loco_never_trains_on_held_out_station, check_holdout_rows_rejected_everywhere,
              check_x_must_align_with_df, check_harness_is_model_agnostic, check_loco_bias_and_bias_removed_r2,
              check_nuwara_eliya_reported_as_extrapolation, check_reversed_ranking_detected,
              check_top_hit_rate_known_case, check_mape_skips_near_zero_truth, check_m7_trigger_logic,
              check_group_summary_known_case, check_summarise_adds_ranking_columns,
              check_station_groups_must_match_eebc_zones, check_real_training_split_loads_with_guards,
              check_real_folds_identical_to_2t7, check_real_harness_reproduces_eda_lib_exactly,
              check_multi_output_matches_single_target_path, check_multi_output_passes_training_groups_and_guards]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE CV HARNESS (Study 2, 3T.1) - CHECKS")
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
