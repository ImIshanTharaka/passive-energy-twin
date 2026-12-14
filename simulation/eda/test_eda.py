"""
test_eda.py - Checks for eda/eda_lib.py and eda/run_eda.py (Study 2, Sub-task 2T.7 Parts B-C).

Synthetic Study 2-shaped data with a known answer for every metric, the holdout guard (E1),
grouped folds (E2), the gate and the Option C decision rule; plus a --fast end-to-end run on a
synthetic dataset written by dataset/assemble.py's writer (never touches outputs/).

Run:  python eda/test_eda.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eda import eda_lib as L             # noqa: E402

DESIGN = [c for g in L.DESIGN_GROUPS for c in L.FEATURE_GROUPS[g]]
INPUTS = DESIGN + list(L.CLIMATE_INPUTS)
STATIONS = {"jaffna": 6688.0, "colombo": 6527.0, "kandy": 5339.0, "nuwara_eliya": 3156.0}


def _frame(n_per=60, seed=0, batch="main", stations=STATIONS, anchors=10):
    """Anchors at every station + specific designs; cooling = station level + known design effects."""
    rng = np.random.default_rng(seed)
    bounds = L.design_bounds()
    rows = []
    anchor_x = {f"A{i:03d}": {c: rng.uniform(bounds[c]["min"], bounds[c]["max"]) for c in DESIGN}
                for i in range(anchors)}
    k = 0
    for s, cdd in stations.items():
        for i in range(n_per):
            if i < anchors:
                d, x = f"A{i:03d}", dict(anchor_x[f"A{i:03d}"])
            else:
                d, x = f"B{k:04d}", {c: rng.uniform(bounds[c]["min"], bounds[c]["max"]) for c in DESIGN}
                k += 1
            x["n_floors"] = float(min(5, np.floor(1 + 5 * (x["n_floors"] - 1) / 4)))    # S3: uniform over 1..5
            row = {"run_id": f"{batch}_{d}_{s}", "batch": batch, "design_set": "anchor" if d[0] == "A" else "x",
                   "design_id": d, "climate_key": s, **x}
            for j, ci in enumerate(L.CLIMATE_INPUTS):
                row[ci] = cdd if ci == L.WARMTH_INDEX else cdd / 100 + j
            cool = cdd / 50 + 60 * x["glazing_shgc"] * x["wwr_south"] + 20 * x["roof_solar_absorptance"]
            row.update({"cooling_total_kwh_m2": cool, "eui_kwh_m2": cool + 43.5, "peak_cooling_w_m2": cool / 2,
                        "lighting_kwh_m2": 14 - 3 * x["vt_shgc_ratio"] * x["wwr_south"]})
            for z in ("core", "south", "east", "north", "west"):
                row[f"zone_cooling_{z}_kwh_m2"] = cool * (1.1 if z == "south" else 0.9)
            rows.append(row)
    return pd.DataFrame(rows)


TARGETS = L.PRIMARY_TARGETS + L.SECONDARY_TARGETS
FAST = dict(L.RF_PARAMS_FAST, n_estimators=20, n_jobs=1)


def check_feature_groups_cover_inputs():
    L.check_groups_cover(INPUTS)
    assert len(INPUTS) == 27 and len(DESIGN) == 23 and len(L.CLIMATE_INPUTS) == 4
    try:
        L.check_groups_cover(INPUTS + ["glazing_vt"])
        raise AssertionError("unknown input accepted")
    except ValueError:
        pass
    try:
        L.check_groups_cover([c for c in INPUTS if c != "orientation"])
        raise AssertionError("group with a missing input accepted")
    except ValueError:
        pass


def check_holdout_guard():
    df = _frame(n_per=12)
    for b in ("holdout_id", "holdout_ood", "holdout_both"):
        bad = df.assign(batch=b)
        for fn in (lambda: L.cv_grouped(bad, INPUTS, TARGETS[:1], params=FAST),
                   lambda: L.cv_random(bad, INPUTS, TARGETS[:1], params=FAST),
                   lambda: L.fit_full(bad, INPUTS, TARGETS[0], params=FAST),
                   lambda: L.learning_curve_skill(bad, INPUTS, TARGETS[:1], params=FAST)):
            try:
                fn()
                raise AssertionError(f"holdout batch {b} reached a model function")
            except L.HoldoutLeakError:
                pass
    try:
        L.require_training(df.drop(columns="batch"))
        raise AssertionError("frame without batch accepted")
    except L.HoldoutLeakError:
        pass


def check_grouped_folds_never_split_a_design():
    df = _frame(n_per=30)
    groups = df.design_id.to_numpy()
    for tr, te in L.grouped_folds(groups):
        assert not set(groups[tr]) & set(groups[te])
    oof = L.cv_grouped(df, INPUTS, ["cooling_total_kwh_m2"], params=FAST)
    assert len(oof) == len(df) and oof.run_id.is_unique
    for f, g in oof.groupby("fold"):
        test_designs = set(df.set_index("run_id").loc[g.run_id, "design_id"])
        train = df[~df.run_id.isin(g.run_id)]
        assert not test_designs & set(train.design_id), "an anchor sat in train and test"


def check_metrics_known_answers():
    y = np.array([1.0, 2, 3, 11, 12, 13])
    st = np.array(["a", "a", "a", "b", "b", "b"])
    base = L.climate_baseline(pd.Series(y), pd.Series(st)).to_numpy()
    assert np.allclose(base, [2, 2, 2, 12, 12, 12])
    assert L.design_skill(y, base, st) == 0.0, "station mean has zero design skill"
    assert L.design_skill(y, y, st) == 1.0
    assert L.design_skill(y, base + 2 * (y - base), st) == 0.0                  # overshoot = no skill
    assert abs(L.r2(y, base) - (1 - 4 / np.sum((y - y.mean()) ** 2))) < 1e-12
    m = L.regression_metrics([2.0, 4.0], [3.0, 3.0])
    assert m["mae"] == 1.0 and m["rmse"] == 1.0 and m["cv_rmse"] == 1 / 3 and m["n"] == 2


def check_evaluate_predictions_columns():
    oof = pd.DataFrame({"target": "t", "climate_key": ["a"] * 3 + ["b"] * 3,
                        "y": [1.0, 2, 3, 11, 12, 13], "yhat": [1.0, 2, 3, 12, 12, 12]})
    s, per = L.evaluate_predictions(oof)
    r = s.iloc[0]
    assert r["worst_station"] == "b" and r["within_r2_min"] == 0.0 and r["within_r2_mean"] == 0.5
    assert abs(r["design_skill"] - 0.5) < 1e-12 and len(per) == 2


def check_coverage_and_correlation():
    df = _frame(n_per=200, seed=1)
    cov = L.coverage_uniformity(df, DESIGN, L.design_bounds())
    assert set(cov.test) == {"ks", "chi2"} and (cov.input == "n_floors").sum() == len(STATIONS)
    assert cov.flag.mean() < 0.05, "uniform samples should rarely be flagged"
    skew = df.copy()
    skew["wwr_south"] = 0.1 + 0.7 * np.random.default_rng(2).uniform(size=len(df)) ** 3
    c = L.check_coverage(L.coverage_uniformity(skew, ["wwr_south"], L.design_bounds()))
    assert c.status == "WARN", c.detail
    corr = df.copy()
    corr["wwr_east"] = corr["wwr_south"]
    c2 = L.check_correlation(L.input_correlation(corr, DESIGN))
    assert c2.status == "WARN" and "wwr" in c2.detail


def check_relations_and_station_order():
    df = _frame(n_per=40)
    rho = L.input_target_spearman(df, DESIGN, ["cooling_total_kwh_m2", "lighting_kwh_m2"])
    assert rho.loc["roof_solar_absorptance", "cooling_total_kwh_m2"] > 0.2
    assert rho.loc["vt_shgc_ratio", "lighting_kwh_m2"] < -0.2
    assert L.station_order(df) == ["jaffna", "colombo", "kandy", "nuwara_eliya"]
    hold = _frame(n_per=5, batch="holdout_id", seed=3)
    hr = L.holdout_range_check(df, hold, DESIGN)
    assert list(hr.batch) == ["holdout_id"] and 0 <= hr.min_share_inside.iloc[0] <= 1


def check_signal_checks_and_gate():
    summ = pd.DataFrame([{"target": t, "r2": 0.95, "design_skill": 0.9, "within_r2_mean": 0.9,
                          "within_r2_min": 0.8, "worst_station": "x"} for t in TARGETS])
    cs = L.signal_checks(summ)
    assert len(cs) == 2 * 3 + 6 and all(c.status == "PASS" for c in cs)
    summ.loc[summ.target == "peak_cooling_w_m2", "design_skill"] = 0.69
    summ.loc[summ.target == "lighting_kwh_m2", "r2"] = 0.5
    cs = {c.id: c for c in L.signal_checks(summ)}
    assert cs["R2:peak_cooling_w_m2"].status == "FAIL" and cs["R1:peak_cooling_w_m2"].status == "PASS"
    assert cs["R3:lighting_kwh_m2"].status == "WARN" and cs["R3:lighting_kwh_m2"].severity == "WARN"
    C = L.Check
    assert L.gate_status([C("a", "", "FAIL", "PASS")]) == "GO"
    assert L.gate_status([C("a", "", "WARN", "WARN")]) == "REVIEW"
    assert L.gate_status([C("a", "", "FAIL", "FAIL"), C("b", "", "WARN", "WARN")]) == "NO-GO"


def check_rows_and_assembly_checks():
    df = _frame(n_per=10)
    assert L.check_rows(df, df.head(3), {"training": len(df), "holdout": 3}).status == "PASS"
    assert L.check_rows(df, df.head(3)).status == "FAIL"                       # 4,000 / 560 expected
    assert L.EXPECTED_ROWS == {"training": 4000, "holdout": 560}
    ok = {"gate": "GO", "checks": [{"id": "P4", "status": "PASS"}]}
    assert L.check_assembly(ok).status == "PASS"
    assert L.check_assembly({**ok, "gate": "REVIEW"}).status == "FAIL"
    assert L.check_assembly({"gate": "GO", "checks": []}).status == "FAIL"


def check_decision_rule():
    C = L.Check
    pas = [C("G0", "", "FAIL", "PASS"), C("G1", "", "FAIL", "PASS")]
    lc_up = pd.DataFrame({"target": "peak_cooling_w_m2", "fraction": [0.4, 0.7, 1.0],
                          "design_skill": [0.60, 0.65, 0.68]})
    lc_flat = lc_up.assign(design_skill=[0.66, 0.68, 0.68])
    fail = pas + [C("R2:peak_cooling_w_m2", "", "FAIL", "FAIL")]
    assert L.decide(pas, None)["decision"] == "GO"
    assert L.decide(pas + [C("C1", "", "WARN", "WARN")], None)["decision"] == "REVIEW"
    assert L.decide(fail, lc_up)["decision"] == "PROCEED (documented exception)"
    assert L.decide(fail, lc_flat)["decision"] == "NO-GO"
    d = L.decide([C("G0", "", "FAIL", "FAIL")] + fail[1:], lc_up)
    assert d["decision"] == "NO-GO" and "data checks" in d["reason"]


def check_shap_grouping():
    df = _frame(n_per=40)
    m = L.fit_full(df, INPUTS, "cooling_total_kwh_m2", params=FAST)
    sample = L.stratified_sample(df, 5)
    assert sample.climate_key.value_counts().eq(5).all()
    sv = L.shap_values(m, sample[INPUTS])
    gs = L.shap_grouped(sv)
    assert np.allclose(gs.sum(axis=1), sv.sum(axis=1)), "grouping must be additive"
    share = L.shap_share(gs)
    assert abs(share.sum() - 1) < 1e-9 and share.index[0] in ("climate", "glazing", "window_area", "opaque_envelope")
    ps = L.shap_design_share_by_station(gs, sample.climate_key)
    assert "climate" not in ps.columns and np.allclose(ps.sum(axis=1), 1.0)


def check_learning_curve_and_residuals():
    df = _frame(n_per=40)
    lc = L.learning_curve_skill(df, INPUTS, ["cooling_total_kwh_m2"], params=FAST, fractions=(0.5, 1.0))
    assert list(lc.fraction) == [0.5, 1.0] and lc.n_designs.is_monotonic_increasing
    oof = L.cv_grouped(df, INPUTS, ["cooling_total_kwh_m2"], params=FAST)
    diag = pd.DataFrame({"run_id": df.run_id, "unmet_cool_h": 1.0, "outlier_targets": ""})
    top = L.top_residuals(oof, diag, ["cooling_total_kwh_m2"], n=7)
    assert len(top) == 7 and top.abs_err.is_monotonic_decreasing and "unmet_cool_h" in top.columns


def check_end_to_end_fast():
    """run_eda --fast on a synthetic dataset written by the assembly writer (sha-verified loading)."""
    from dataset import assemble as A
    from eda import run_eda as R
    tr = _frame(n_per=30)
    ho = pd.concat([_frame(n_per=3, batch="holdout_id", seed=5),
                    _frame(n_per=3, batch="holdout_ood", seed=6, stations={"badulla": 4889.0}, anchors=3),
                    _frame(n_per=3, batch="holdout_both", seed=7, stations={"mannar": 6617.0}, anchors=0)],
                   ignore_index=True)
    zone = {"jaffna": "warm-dry", "colombo": "warm-humid", "kandy": "mixed", "nuwara_eliya": "upland",
            "badulla": "mixed", "mannar": "warm-dry"}
    order = A.column_order(DESIGN)
    frames = {}
    for name, f in (("training", tr), ("holdout", ho)):
        f = f.assign(eebc_zone=f.climate_key.map(zone), ashrae_zone="0A")
        frames[name] = f[order]
    diag = pd.DataFrame({"run_id": pd.concat([tr.run_id, ho.run_id]), "outlier_targets": "", "unmet_cool_h": 0.0})
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "dataset"
        d.mkdir()
        files = {}
        for name, fname in (("training", "dataset_training.csv"), ("holdout", "dataset_holdout.csv")):
            files[name] = {"path": fname, "rows": len(frames[name]),
                           "sha256": A._write_csv(frames[name], d / fname)}
        files["diagnostics"] = {"path": "dia.csv", "rows": len(diag), "sha256": A._write_csv(diag, d / "dia.csv")}
        manifest = {"gate": "GO", "checks": [{"id": "P4", "status": "PASS"}], "files": files,
                    "columns": A.roles(DESIGN)}
        (d / A.MANIFEST_NAME).write_text(json.dumps(manifest))
        out = Path(tmp) / "eda"
        old = (L.RF_PARAMS_FAST, L.SHAP_PER_STATION_FAST)
        L.RF_PARAMS_FAST, L.SHAP_PER_STATION_FAST = FAST, 4
        try:
            assert R.main(["--fast", "--out", str(out), "--dataset", str(d)]) == 0
        finally:
            L.RF_PARAMS_FAST, L.SHAP_PER_STATION_FAST = old
        M = json.loads((out / "eda_metrics.json").read_text())
        ids = {c["id"]: c["status"] for c in M["checks"]}
        assert ids["G0"] == "FAIL", "synthetic sizes are not 4,000 / 560, so G0 must fail"
        assert ids["G1"] == "PASS" and M["fast"] is True
        assert M["decision"]["decision"] == "NO-GO" and "G0" in M["decision"]["reason"]
        assert len(M["figures"]) == 11 and (out / "figures" / "F07_rf_parity.png").exists()
        assert (out / "eda_report.md").read_text().startswith("# Phase 2T.7")
        assert not any(r["climate_key"] in ("badulla", "mannar") for r in M["per_station"]), "holdout scored"


ALL_CHECKS = [check_feature_groups_cover_inputs, check_holdout_guard, check_grouped_folds_never_split_a_design,
              check_metrics_known_answers, check_evaluate_predictions_columns, check_coverage_and_correlation,
              check_relations_and_station_order, check_signal_checks_and_gate, check_rows_and_assembly_checks,
              check_decision_rule, check_shap_grouping, check_learning_curve_and_residuals, check_end_to_end_fast]


def main():
    total = failed = 0
    print("=" * 72)
    print("EDA + DATASET GATE (2T.7, Study 2) - CHECKS")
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
