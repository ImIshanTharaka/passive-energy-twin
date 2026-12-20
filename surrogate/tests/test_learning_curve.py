"""
test_learning_curve.py - checks for surrogate/learning_curve.py (3T.5b, plan §4).

Key checks: (1) each station keeps the same share of designs within +/-1 design; (2) an anchor design is
kept or dropped at all its stations together; (3) the test fold is never shrunk and never shares a design
with the shrunk training part (grouped) or its station (LOCO); (4) 100 % returns the training rows
unchanged, so the 100 % fit is the 3T.3 fit (the full reproduction against the saved predictions is
checked at run time, STOP on mismatch); draws are reproducible, differ by seed and by fold; sizes are
nested in count; (5) decide() gives the pre-registered outcome on synthetic gains; (6) holdout rows are
refused; the config block and the run plan (14 cells: grouped 3 x 3 + 1, LOCO 3 + 1). Training split only.

Run:  ./venv/bin/python surrogate/tests/test_learning_curve.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from surrogate import cv
from surrogate import learning_curve as LC
from surrogate.config import CONFIG

_CACHE: dict = {}


def _df() -> pd.DataFrame:
    if "df" not in _CACHE:
        _CACHE["df"], _ = cv.load_training()
    return _CACHE["df"]


def _anchor_ids(rows: pd.DataFrame) -> set:
    n = rows.groupby("design_id")["climate_key"].nunique()
    return set(n.index[n > 1].astype(str))


# ── subsampling ─────────────────────────────────────────────────────────────────────────────

def check_station_share_within_one_design():
    df = _df()
    for scheme, folds in (("grouped", cv.grouped_folds(df)), ("loco", cv.loco_folds(df)[:3])):
        for frac in (0.25, 0.5, 0.75):
            for k, f in enumerate(folds):
                keep = LC.subsample_designs(df, f.train, frac, 101, salt=k)
                tr, kp = df.iloc[f.train], df.iloc[keep]
                for st, g in tr.groupby("climate_key"):
                    n_all = g["design_id"].nunique()
                    n_kept = kp.loc[kp["climate_key"] == st, "design_id"].nunique()
                    assert abs(n_kept - frac * n_all) <= 1.0 + 1e-9, (scheme, frac, f.name, st, n_kept, n_all)


def check_anchor_kept_or_dropped_whole():
    df = _df()
    for k, f in enumerate(cv.grouped_folds(df)):
        keep = LC.subsample_designs(df, f.train, 0.5, 102, salt=k)
        tr, kp = df.iloc[f.train], df.iloc[keep]
        n_tr = tr.groupby("design_id")["climate_key"].nunique()
        n_kp = kp.groupby("design_id")["climate_key"].nunique()
        anchors = _anchor_ids(tr)
        assert anchors, "training fold has no anchor designs"
        kept_anchors = anchors & set(n_kp.index.astype(str))
        assert 0 < len(kept_anchors) < len(anchors)
        for a in kept_anchors:
            assert n_kp[a] == n_tr[a], f"anchor {a} kept at {n_kp[a]} of {n_tr[a]} stations"
        assert set(kp["design_id"].value_counts().index) <= set(tr["design_id"]), "a kept design is not in training"
        # every row of a kept design is kept
        assert len(kp) == int(tr["design_id"].isin(set(kp["design_id"])).sum())


def check_test_fold_untouched_and_disjoint():
    df = _df()
    folds = cv.grouped_folds(df)
    sub = LC.subsample_folds(df, folds, 0.25, 103)
    for f, s in zip(folds, sub):
        assert np.array_equal(f.test, s.test), "test fold was changed"
        assert set(s.train) <= set(f.train) and len(s.train) < len(f.train)
        assert not set(df.iloc[s.train]["design_id"]) & set(df.iloc[s.test]["design_id"])
    lfolds = cv.loco_folds(df)
    for f, s in zip(lfolds, LC.subsample_folds(df, lfolds, 0.25, 101)):
        assert np.array_equal(f.test, s.test)
        assert f.name not in set(df.iloc[s.train]["climate_key"].astype(str)), "LOCO station leaked into training"


def check_full_is_the_3t3_training_set():
    df = _df()
    for f in cv.grouped_folds(df) + cv.loco_folds(df)[:2]:
        out = LC.subsample_designs(df, f.train, 1.0, 999, salt=3)
        assert out is f.train or np.array_equal(out, f.train), "100 % must return the training rows unchanged"


def check_draws_reproducible_and_distinct():
    df = _df()
    f = cv.grouped_folds(df)[0]
    a = LC.subsample_designs(df, f.train, 0.5, 101, salt=0)
    b = LC.subsample_designs(df, f.train, 0.5, 101, salt=0)
    c = LC.subsample_designs(df, f.train, 0.5, 102, salt=0)
    e = LC.subsample_designs(df, f.train, 0.5, 101, salt=1)
    assert np.array_equal(a, b), "same seed must give the same draw"
    assert not np.array_equal(a, c), "different seeds must give different draws"
    assert not np.array_equal(a, e), "different folds must give different draws"
    n = [df.iloc[LC.subsample_designs(df, f.train, q, 101)]["design_id"].nunique() for q in (0.25, 0.5, 0.75, 1.0)]
    assert n == sorted(n) and len(set(n)) == 4, n
    tot = df.iloc[f.train]["design_id"].nunique()
    for q, k in zip((0.25, 0.5, 0.75), n):
        assert abs(k / tot - q) < 0.01, (q, k, tot)


def check_bad_fraction_refused():
    df = _df()
    f = cv.grouped_folds(df)[0]
    for bad in (0.0, -0.1, 1.2):
        try:
            LC.subsample_designs(df, f.train, bad, 101)
        except ValueError:
            continue
        raise AssertionError(f"fraction {bad} accepted")


def check_holdout_refused():
    df = _df().head(50).copy()
    df.loc[df.index[0], "batch"] = "holdout_id"
    try:
        LC.subsample_designs(df, np.arange(len(df)), 0.5, 101)
    except cv.HoldoutLeakError:
        return
    raise AssertionError("holdout row accepted")


# ── decision rule ───────────────────────────────────────────────────────────────────────────

def _grouped(gains: dict, spread: float = 0.002, base: float = 0.95) -> pd.DataFrame:
    rows = []
    for t in LC.RULE_TARGETS:
        g = gains.get(t, 0.0)
        rows += [{"target": t, "frac": 0.75, "mean": base, "spread": spread},
                 {"target": t, "frac": 1.0, "mean": base + g, "spread": 0.0}]
    return pd.DataFrame(rows)


def check_decide_outcomes():
    c, e, p = LC.RULE_TARGETS
    assert LC.decide(_grouped({c: 0.004, e: 0.009, p: -0.003}))["outcome"] == LC.ENOUGH
    assert LC.decide(_grouped({p: 0.010}))["outcome"] == LC.NOTE                  # 0.01 is "note", not "enough"
    assert LC.decide(_grouped({e: 0.019}))["outcome"] == LC.NOTE
    assert LC.decide(_grouped({p: 0.020}))["outcome"] == LC.MORE                  # >= 0.02 and > spread
    assert LC.decide(_grouped({c: 0.025}, spread=0.03))["outcome"] == LC.NOTE     # within chance wobble
    d = LC.decide(_grouped({c: 0.003}))
    assert abs(d["targets"][c]["gain"] - 0.003) < 1e-12 and d["targets"][c]["spread_075"] == 0.002
    # lighting is not judged
    g = pd.concat([_grouped({}), pd.DataFrame([{"target": "lighting_kwh_m2", "frac": 0.75, "mean": 0.5, "spread": 0},
                                               {"target": "lighting_kwh_m2", "frac": 1.0, "mean": 0.9, "spread": 0}])])
    assert LC.decide(g)["outcome"] == LC.ENOUGH


# ── config and run plan ─────────────────────────────────────────────────────────────────────

def check_config_and_plan():
    cfg = CONFIG["learning_curve_3t5b"]
    assert LC.FRACTIONS == [0.25, 0.5, 0.75, 1.0] and LC.DRAWS == [101, 102, 103] and LC.LOCO_DRAWS == [101]
    assert LC.RULE_TARGETS == ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"]
    assert cfg["models"]["network"]["feature_set"] == cfg["models"]["peak"]["feature_set"] == "F-D"
    dep = CONFIG["uncertainty_3t5"]["deployed"]
    for t in LC.TARGETS:                                       # same models as the deployed set (3T5-D1)
        m = "mlp" if t in cfg["models"]["network"]["targets"] else "xgb"
        assert dep[t]["model"] == m and dep[t]["feature_set"] == "F-D", t
    cells = LC.plan()
    assert len(cells) == 10 + 4 and len(set(cells)) == len(cells), len(cells)
    assert ("grouped", 1.0, LC.FULL_DRAW) in cells and ("loco", 1.0, LC.FULL_DRAW) in cells
    assert sum(1 for s, f, _ in cells if s == "grouped" and f == 0.75) == 3


def check_oof_path_names():
    from pathlib import Path
    p = LC.oof_path(Path("x"), "grouped", 0.25, 101)
    assert p.name == "oof_grouped_f025_d101.csv.gz"
    assert LC.oof_path(Path("x"), "loco", 1.0, 0).name == "oof_loco_f100_d0.csv.gz"


ALL_CHECKS = [check_station_share_within_one_design, check_anchor_kept_or_dropped_whole,
              check_test_fold_untouched_and_disjoint, check_full_is_the_3t3_training_set,
              check_draws_reproducible_and_distinct, check_bad_fraction_refused, check_holdout_refused,
              check_decide_outcomes, check_config_and_plan, check_oof_path_names]


def main():
    total = failed = 0
    print("=" * 72)
    print("LEARNING CURVE (3T.5b) - CHECKS")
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
