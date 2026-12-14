"""
test_ablation.py - checks for surrogate/ablation.py (Study 2, 3T.2; decisions 3T2-D6..D8).

Selection rule on synthetic tables (score, 0.005 ties, cooler-station tie-break, fewest columns,
unequal cells refused); the config block is frozen and matches features.py; the earlier parts of
config.yaml are unchanged; set R with the random forest reproduces the S0 reference through the
ablation code path; report and figures build from a synthetic table. Only the training split is read.

Run:  ./venv/bin/python surrogate/tests/test_ablation.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import ablation as AB, cv, features as FE
from surrogate.config import CONFIG, CONFIG_PATH, PRIMARY_TARGETS, S0_REFERENCE, SECONDARY_TARGETS

MD5_BEFORE_3T2 = "af87b4c5907625e1d0f389864bbe8b50"      # config.yaml after the schema 3 revision (14 Dec)


def _table(scores: dict[str, float], cool: dict[str, float] | None = None, cells=None):
    """Synthetic stage-B table: every set gets `score` on every (model, target) cell."""
    cells = cells or [(m, t) for m in ("rf", "lgbm") for t in PRIMARY_TARGETS]
    rows = []
    for fs, s in scores.items():
        for m, t in cells:
            rows.append({"feature_set": fs, "model": m, "target": t, "n_features": len(FE.feature_set(fs)),
                         "grouped_design_skill": s, "grouped_cool_within_r2_min": (cool or {}).get(fs, 0.6)})
    return pd.DataFrame(rows)


# ── selection rule ──────────────────────────────────────────────────────────────────────────

def check_best_score_wins():
    s, w = AB.choose_winner(_table({"R": 0.74, "G": 0.80, "S": 0.86, "E": 0.90, "D": 0.89, "F": 0.95}))
    assert w == "F" and s.loc[s.feature_set == "F", "winner"].item()
    assert not bool(s.loc[s.feature_set == "E", "tied_with_best"].item()), "0.05 below the best is not a tie"


def check_tie_goes_to_cooler_stations_then_fewest_columns():
    t = _table({"E": 0.9000, "D": 0.9030, "F": 0.9045, "F-G": 0.9040}, cool={"E": 0.70, "D": 0.78, "F": 0.75, "F-G": 0.78})
    s, w = AB.choose_winner(t)
    assert set(s.loc[s.tied_with_best, "feature_set"]) == {"E", "D", "F", "F-G"}       # all within 0.005
    assert w == "F-G", w            # D and F-G share the best cooler-station score; F-G has fewer columns (66 < 70)
    s, w = AB.choose_winner(_table({"E": 0.9000, "F": 0.9060}, cool={"E": 0.90, "F": 0.60}))
    assert w == "F", "a set outside the 0.005 tie band cannot win on the tie-break"
    s, w = AB.choose_winner(_table({"E": 0.9000, "F": 0.9050}, cool={"E": 0.70, "F": 0.70}))
    assert w == "E", "exactly 0.005 below the best is tied; equal cooler score -> fewest columns"


def check_unequal_cells_refused():
    t = _table({"R": 0.7, "F": 0.9})
    t = t[~((t.feature_set == "F") & (t.model == "lgbm"))]
    try:
        AB.choose_winner(t)
    except ValueError:
        return
    raise AssertionError("sets scored on different cells accepted")


# ── config ──────────────────────────────────────────────────────────────────────────────────

def check_config_block_frozen():
    c = CONFIG["ablation_3t2"]
    assert c["feature_sets"] == list(FE.FEATURE_SETS) == FE.LADDER + FE.LEAVE_ONE_OUT
    assert c["models"] == ["rf", "lgbm"] and c["protocols"] == ["grouped", "loco"] and c["targets"] == "primary"
    assert c["feature_selection"] == {"score": "mean_grouped_design_skill_primary_x_models", "tie_skill": 0.005,
                                      "tie_break": ["cool_within_r2_min_mean", "fewest_features"]}
    assert c["rf_params"] == "dataset_revision.reference" and AB.model_params("rf") == S0_REFERENCE["rf_params"]
    lg = c["lgbm_params"]
    assert lg["n_estimators"] == 100 and lg["learning_rate"] == 0.1 and lg["num_leaves"] == 31
    assert lg["random_state"] == 42 and lg["deterministic"] is True
    assert AB.model_params("rf", dev=True)["n_estimators"] == 30


def check_config_append_only():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    cut = text.index("\n# ── Added 14 Dec 2026 (3T.2")
    assert hashlib.md5(text[:cut].encode("utf-8")).hexdigest() == MD5_BEFORE_3T2, "config.yaml edited above 3T.2"
    assert "\nablation_3t2:\n" in text[cut:], "3T.2 block missing"


# ── real data ───────────────────────────────────────────────────────────────────────────────

def check_set_r_random_forest_reproduces_s0():
    """Set R through the ablation code path = the S0 / 2T.7 forest (cooling; full 300-tree forest)."""
    df, cols = cv.load_training()
    assert list(cols["inputs"]) == FE.RAW_INPUTS
    F = FE.engineer(df)
    t = "cooling_total_kwh_m2"
    table, ps = AB.score_sets(df, F, ["R"], ["rf"], [t], ["grouped"], log=lambda s: None)
    got = float(table["grouped_design_skill"].iloc[0])
    ref = S0_REFERENCE["design_skill"][t]
    assert abs(got - ref) <= S0_REFERENCE["tolerance"], f"R / RF design skill {got} vs S0 {ref}"
    assert table["n_features"].iloc[0] == 27 and set(ps.scheme) == {"grouped"}
    for c in ("grouped_cool_within_r2_min", "grouped_cool_worst_station", "grouped_spearman_median"):
        assert c in table, c


# ── report and figures ──────────────────────────────────────────────────────────────────────

def check_report_and_figures_build():
    rng = np.random.default_rng(0)
    rows = []
    for fs in FE.FEATURE_SETS:
        for m in ("rf", "lgbm"):
            for t in PRIMARY_TARGETS:
                rows.append({"stage": "B", "feature_set": fs, "model": m, "target": t,
                             "n_features": len(FE.feature_set(fs)),
                             "grouped_design_skill": 0.7 + 0.02 * FE.LADDER.index(fs) if fs in FE.LADDER else 0.78,
                             "grouped_cool_within_r2_min": 0.6 + rng.random() * 0.1,
                             "grouped_r2": 0.9, "grouped_spearman_median": 0.9,
                             "loco_interpolation_mape_pct": 10 - rng.random(),
                             "loco_interpolation_median_abs_bias_pct": 5.0, "loco_extrapolation_mape_pct": 20.0})
    table = pd.DataFrame(rows)
    scores, winner = AB.choose_winner(table)
    assert winner == "F"
    sec = pd.DataFrame([{"feature_set": fs, "model": m, "target": t, "grouped_design_skill": 0.8}
                        for fs in ("R", "F") for m in ("rf", "lgbm") for t in SECONDARY_TARGETS])
    record = {"dev": True, "created_utc": "2026-12-14T00:00:00", "runtime_s": 1.0, "dataset_schema": 3,
              "dataset_sha256_training": "b957100c" * 8, "n_fits": 0, "models": ["rf", "lgbm"],
              "params": {"rf": {}, "lgbm": {}}, "environment": {"python": "3", "platform": "x", "numpy": "2"}}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        AB.write_report(d / "r.md", record, table, scores, winner, sec)
        text = (d / "r.md").read_text(encoding="utf-8")
        for must in ("WINNER", "Leave one group out", "Nuwara Eliya", "Secondary targets", "cooler stations"):
            assert must in text, must
        AB.figures(d, table, ["rf", "lgbm"])
        for f in ("ablation_ladder.png", "ablation_leave_one_out.png", "ablation_ladder.pdf"):
            assert (d / f).stat().st_size > 1000, f


ALL_CHECKS = [check_best_score_wins, check_tie_goes_to_cooler_stations_then_fewest_columns,
              check_unequal_cells_refused, check_config_block_frozen, check_config_append_only,
              check_set_r_random_forest_reproduces_s0, check_report_and_figures_build]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE ABLATION (Study 2, 3T.2) - CHECKS")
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
