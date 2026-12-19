"""
test_uncertainty.py - checks for surrogate/uncertainty.py (3T.5; Study 1 version at tag study1-final).

Key checks: the finite-sample conformal quantile; ~90 % coverage on exchangeable synthetic data for both
forms; the relative form's scaling and its yhat > 0 guard; clipping at 0; the nested evaluation never
calibrates a group on itself; the pre-registered form rule (3T5-D3) incl. ties; persistence round trips and
the deployed-range helper with mixed range types; the design bounds against design_space.yaml and the
training data; the three climate levels (training stations incl. Nuwara Eliya, held-out stations, new sites
colder than Diyatalawa) and the climate box; the R1 reproduction check; a small network fit is
deterministic; the deployed-model config and the saved 3T.3 predictions it reads. Training split only
(the held-out stations' 4 climate inputs are the only holdout columns read).

Run:  ./venv/bin/python surrogate/tests/test_uncertainty.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from surrogate import cv, features as FE, models
from surrogate import uncertainty as U
from surrogate.config import CONFIG, EXTRAPOLATION_STATIONS
from surrogate.paths import OUT

_CACHE: dict = {}


def _df() -> pd.DataFrame:
    if "df" not in _CACHE:
        _CACHE["df"], _ = cv.load_training()
    return _CACHE["df"]


def _dom() -> U.DomainChecker:
    if "dom" not in _CACHE:
        _CACHE["dom"] = U.DomainChecker.from_frame(_df())
    return _CACHE["dom"]


def _design(n=1) -> pd.DataFrame:
    return pd.DataFrame([_df()[FE.DESIGN_INPUTS].iloc[0]] * n).reset_index(drop=True)


# ── ranges ──────────────────────────────────────────────────────────────────────────────────

def check_quantile_index():
    s = np.arange(1, 20, dtype=float)                       # n = 19 -> k = ceil(20 * 0.9) = 18
    assert U.conformal_quantile(s, 0.9) == 18.0
    assert U.conformal_quantile(np.arange(1, 10.0), 0.9) == 9.0          # n = 9 -> k = 9 = n
    assert U.conformal_quantile(np.arange(1, 9.0), 0.9) == float("inf")  # n = 8 -> k = 9 > n
    assert U.conformal_quantile(s[::-1], 0.5) == 10.0       # input order irrelevant
    for bad in ([], [1.0, np.nan], [1.0, np.inf]):
        try:
            U.conformal_quantile(bad, 0.9)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


def check_coverage_exchangeable_both_forms():
    """Split conformal with n = 99: P(cover) = 0.90 exactly for exchangeable scores (both forms)."""
    rng = np.random.default_rng(0)
    trials, n = 4000, 99
    for form in ("absolute", "relative"):
        yhat = rng.uniform(50, 150, (trials, n + 1))
        noise = rng.normal(0, 1, (trials, n + 1)) * (5.0 if form == "absolute" else 0.05 * yhat)
        y = yhat + noise
        hits = 0
        for i in range(trials):
            m = U.Conformal(form).fit(y[i, :n], yhat[i, :n])
            lo, hi = m.interval(yhat[i, n:])
            hits += int(lo[0] <= y[i, n] <= hi[0])
        cov = hits / trials
        assert 0.885 <= cov <= 0.915, (form, cov)


def check_relative_form_scales_and_guards():
    m = U.Conformal("relative").fit([110.0, 90.0, 105.0, 95.0, 100.0] * 20, [100.0] * 100)
    lo, hi = m.interval([100.0, 200.0])
    assert np.isclose(hi[1] - lo[1], 2 * (hi[0] - lo[0])), "relative width must scale with the prediction"
    a = U.Conformal("absolute").fit([110.0, 90.0] * 50, [100.0] * 100)
    lo, hi = a.interval([100.0, 200.0])
    assert np.isclose(hi[1] - lo[1], hi[0] - lo[0]), "absolute width must be constant"
    try:
        U.Conformal("relative").fit([1.0, 2.0], [1.0, 0.0])
    except ValueError:
        pass
    else:
        raise AssertionError("relative form accepted yhat <= 0")
    try:
        U.Conformal("other")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an unknown form")


def check_lower_end_clipped_at_zero():
    m = U.Conformal("absolute").fit([0.0, 20.0] * 50, [10.0] * 100)      # q = 10
    lo, hi = m.interval([3.0, 50.0])
    assert lo[0] == 0.0 and hi[0] == 13.0 and lo[1] == 40.0, (lo, hi)


def check_nested_never_calibrates_on_itself():
    """Group 'b' has huge errors: its own range must not see them, and each group's q equals the quantile
    of the OTHER groups' scores computed independently."""
    rng = np.random.default_rng(1)
    rows = []
    for g, sd in (("a", 1.0), ("b", 50.0), ("c", 2.0), ("d", 1.5)):
        yhat = rng.uniform(50, 100, 200)
        rows.append(pd.DataFrame({"climate_key": g, "fold": g, "yhat": yhat, "y": yhat + rng.normal(0, sd, 200)}))
    f = pd.concat(rows, ignore_index=True)
    for form in U.FORMS:
        iv = U.nested_intervals(f, "climate_key", form)
        for g in "abcd":
            other = f[f.climate_key != g]
            q = U.conformal_quantile(U.error_scores(other.y, other.yhat, form))
            sub = iv[iv.climate_key == g]
            assert np.allclose(sub["q"], q) and (sub["calib_excluded"] == g).all() and (sub["calib_n"] == 600).all()
        assert iv.loc[iv.climate_key == "b", "covered"].mean() < 0.5, "b's errors leaked into its own range"
    t = U.transfer_intervals(f[f.climate_key != "d"], f[f.climate_key == "d"], "climate_key", "absolute")
    assert (t["calib_n"] == 600).all()


def check_form_rule():
    def s(n_out, w):
        return {"n_stations_outside_band": n_out, "median_width": w}
    assert U.choose_form({"absolute": s(2, 5.0), "relative": s(1, 9.0)})[0] == "relative"
    assert U.choose_form({"absolute": s(1, 9.0), "relative": s(2, 5.0)})[0] == "absolute"
    f, why = U.choose_form({"absolute": s(1, 6.0), "relative": s(1, 5.0)})
    assert f == "relative" and "width" in why
    f, why = U.choose_form({"absolute": s(1, 5.0), "relative": s(1, 5.0)})
    assert f == "absolute" and "tie" in why
    try:
        U.choose_form({"absolute": s(1, 5.0)})
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a missing form")


def check_coverage_band_flags():
    iv = pd.DataFrame({"climate_key": ["x"] * 10 + ["y"] * 10 + ["z"] * 10,
                       "covered": [True] * 9 + [False] + [True] * 10 + [True] * 8 + [False] * 2,
                       "width": 1.0, "rel_width_pct": 1.0, "y": 10.0, "yhat": 10.0})
    ps = U.coverage_by_station(iv).set_index("climate_key")
    assert not ps.at["x", "outside_band"] and ps.at["y", "outside_band"] and ps.at["z", "outside_band"]
    assert U.overall(iv, ps.reset_index())["n_stations_outside_band"] == 2


def check_persistence_and_deployed_ranges():
    a = U.Conformal("absolute").fit([1.0, 3.0] * 50, [2.0] * 100)
    r = U.Conformal("relative").fit([90.0, 110.0] * 50, [100.0] * 100)
    assert U.Conformal.from_dict(a.to_dict()) == a and U.Conformal.from_dict(r.to_dict()) == r
    R = U.DeployedRanges({"eui_kwh_m2": {"standard": a, "new_site": r}})
    preds = pd.DataFrame({"eui_kwh_m2": [100.0, 100.0]}, index=[7, 8])
    out = R.ranges(preds, pd.Series(["standard", "new_site"]))
    assert list(out.index) == [7, 8]
    assert np.allclose(out["eui_kwh_m2_lo"], [99.0, 90.0]) and np.allclose(out["eui_kwh_m2_hi"], [101.0, 110.0])
    assert np.allclose(R.ranges(preds, "standard")["eui_kwh_m2_width"], 2.0)
    try:
        R.ranges(preds, "training")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an unknown range type")


# ── applicability check ─────────────────────────────────────────────────────────────────────

def check_design_bounds_and_training_designs():
    b = U.design_bounds()
    assert list(b.index) == FE.DESIGN_INPUTS and len(b) == 23
    assert b.at["n_floors", "integer"] and b.at["n_floors", "min"] == 1 and b.at["n_floors", "max"] == 5
    assert b.at["roof_u_value", "max"] == 4.15 and b.at["aspect_ratio", "max"] == 4.0
    assert (_dom().design_violations(_df()[FE.DESIGN_INPUTS]) == "").all(), "a training design is outside"
    D = _design(4)
    D.loc[0, "floor_area"] = 499.0
    D.loc[1, "n_floors"] = 2.5
    D.loc[2, "wwr_west"] = np.nan
    v = _dom().design_violations(D)
    assert v[0] == "floor_area" and v[1] == "n_floors" and v[2] == "wwr_west" and v[3] == "", list(v)
    D.loc[3, "floor_area"] = 5000.04                         # inside half the last decimal (0.05)
    assert _dom().design_violations(D)[3] == ""
    try:
        _dom().require_in_domain(D)
    except U.DomainError:
        pass
    else:
        raise AssertionError("strict mode accepted designs outside the space")


def check_climate_box_is_the_9_interpolation_stations():
    dom = _dom()
    assert set(dom.box_stations) == set(dom.stations.index) - set(EXTRAPOLATION_STATIONS)
    assert len(dom.box_stations) == 9 and "nuwara_eliya" not in dom.box_stations
    box = dom.box
    assert box.at["ac_enth_excess", "min_station"] == "diyatalawa"
    assert box.at["ac_cool_dh25", "min_station"] == "diyatalawa"
    ne = dom.stations.loc["nuwara_eliya"]
    assert ne["ac_enth_excess"] < box.at["ac_enth_excess", "min"] and ne["ac_cool_dh25"] < box.at["ac_cool_dh25", "min"]


def check_climate_levels():
    dom = _dom()
    st = dom.stations
    # every training station (Nuwara Eliya included) -> training, standard range
    chk = dom.check(_design(len(st)), st.reset_index(drop=True))
    assert (chk["climate_level"] == "training").all() and (chk["range_type"] == "standard").all()
    assert list(chk["training_station"]) == list(st.index) and not chk["warning"].any()
    # held-out stations -> new_site (their 4 climate inputs only)
    h = U.heldout_station_climates()
    assert sorted(h.index) == ["badulla", "kurunegala", "mannar"], list(h.index)
    chk = dom.check(_design(len(h)), h.reset_index(drop=True))
    assert (chk["climate_level"] == "new_site").all() and (chk["range_type"] == "new_site").all()
    # new sites colder than Diyatalawa -> outside (between Diyatalawa and Nuwara Eliya, and colder than it)
    dy, ne = st.loc["diyatalawa"], st.loc["nuwara_eliya"]
    between = (dy + ne) / 2
    colder = ne * 0.98
    slightly_off_ne = ne * (1 + 1e-4)
    C = pd.DataFrame([between, colder, slightly_off_ne]).reset_index(drop=True)
    chk = dom.check(_design(3), C)
    assert (chk["climate_level"] == "outside").all() and chk["warning"].all() and (chk["range_type"] == "new_site").all()
    assert "ac_enth_excess" in chk["climate_outside"][0] and "ac_cool_dh25" in chk["climate_outside"][0]
    # a single site given as a dict applies to every row
    chk = dom.check(_design(2), dict(st.loc["colombo"]))
    assert (chk["training_station"] == "colombo").all()


def check_domain_round_trip():
    dom = _dom()
    back = U.DomainChecker.from_dict(dom.to_dict())
    C = pd.concat([dom.stations, U.heldout_station_climates()]).reset_index(drop=True)
    a, b = dom.check(_design(len(C)), C), back.check(_design(len(C)), C)
    pd.testing.assert_frame_equal(a, b)


# ── R1 and the deployed configuration ───────────────────────────────────────────────────────

def check_reproduction_check():
    new = pd.DataFrame({"run_id": [1, 2, 1, 2], "target": ["a", "a", "b", "b"], "yhat": [1.0, 2.0, 3.0, 4.0]})
    assert all(v["ok"] for v in U.reproduction_check(new, new.copy(), ["a", "b"], 1e-6).values())
    bad = new.copy()
    bad.loc[0, "yhat"] = 1.001
    r = U.reproduction_check(new, bad, ["a", "b"], 1e-6)
    assert not r["a"]["ok"] and r["b"]["ok"]
    r = U.reproduction_check(new, new.iloc[1:], ["a"], 1e-6)
    assert not r["a"]["ok"] and "differ" in r["a"]["reason"]


def check_network_fit_is_deterministic():
    """Same data, settings and seed -> identical predictions (the basis of the R1 reproduction check)."""
    df = _df()
    rows = df.groupby("climate_key").head(30).reset_index(drop=True)
    X = FE.engineer(rows)[FE.feature_set("F-D")]
    Y = rows[["cooling_total_kwh_m2", "eui_kwh_m2"]].to_numpy(float)
    p = {"n_layers": 2, "width": 32, "max_epochs": 5, "patience": 3}
    preds = []
    for _ in range(2):
        net = models.make_multi("mlp", p)()
        net.fit(X, Y, groups=rows["design_id"].astype(str).to_numpy())
        preds.append(net.predict(X))
    assert np.array_equal(preds[0], preds[1]), "network fit is not deterministic"


def check_deployed_config():
    dep = CONFIG["uncertainty_3t5"]["deployed"]
    assert list(dep) == ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2", "lighting_kwh_m2"]
    assert {v["model"] for v in dep.values()} == {"mlp", "xgb"}, "the tool uses exactly 2 model types"
    assert dep["peak_cooling_w_m2"]["model"] == "xgb" and dep["lighting_kwh_m2"]["oof"] == "r1"
    assert all(v["feature_set"] == "F-D" for v in dep.values())
    assert not set(dep) & set(CONFIG["uncertainty_3t5"]["not_deployed"])
    assert U.LEVEL == 0.90 and U.BAND == (0.85, 0.95) and U.FORMS == ("absolute", "relative")


def check_saved_3t3_predictions_of_the_deployed_models():
    """The official 3T.3 out-of-fold files hold every training row once for each benchmark-sourced target."""
    if not (OUT / "benchmark" / "oof_selected_grouped.csv.gz").exists():
        print("        (skipped: 3T.3 outputs not present)")
        return
    runs = set(_df()["run_id"])
    for t, spec in U.DEPLOYED.items():
        if spec["oof"] != "benchmark":
            continue
        for scheme in ("grouped", "loco"):
            f = U.errors_frame(t, scheme, dev=False, runs=runs)
            assert len(f) == len(runs) and f["run_id"].is_unique, (t, scheme, len(f))
            if scheme == "loco":
                assert (f["fold"] == f["climate_key"]).all(), "LOCO fold name must be the left-out station"


ALL_CHECKS = [check_quantile_index, check_coverage_exchangeable_both_forms, check_relative_form_scales_and_guards,
              check_lower_end_clipped_at_zero, check_nested_never_calibrates_on_itself, check_form_rule,
              check_coverage_band_flags, check_persistence_and_deployed_ranges,
              check_design_bounds_and_training_designs, check_climate_box_is_the_9_interpolation_stations,
              check_climate_levels, check_domain_round_trip, check_reproduction_check,
              check_network_fit_is_deterministic, check_deployed_config,
              check_saved_3t3_predictions_of_the_deployed_models]


def main():
    total = failed = 0
    print("=" * 72)
    print("PREDICTION RANGES AND APPLICABILITY CHECK (3T.5) - CHECKS")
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
