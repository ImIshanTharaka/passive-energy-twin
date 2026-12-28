"""test_verify.py - choosing designs for EnergyPlus, reading the results, savings and pass mark O3.
Run:  ./venv/bin/python optimiser/tests/test_verify.py"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import raises, run, surrogate                               # noqa: E402

from optimiser import search as S                                       # noqa: E402
from optimiser import verify as V                                       # noqa: E402
from optimiser.settings import Settings, load_study                     # noqa: E402
from sampling.sampler import load_samples                               # noqa: E402

STUDY, SET = load_study(), Settings.load()
CASES = {c["id"]: c for c in STUDY["cases"]}
_PICKS: dict = {}


def _tiny(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["electricity_kwh_m2", "construction_cost", "life_cycle_cost", "glass"])


def _picks(*ids) -> pd.DataFrame:
    for cid in ids:
        if cid not in _PICKS:
            p = S.make_problem(CASES[cid], surrogate(), STUDY, SET)
            _PICKS[cid] = V.pick_case(p, CASES[cid], S.final_list(p, S.search(p, "nsga2", 1000, 5).X))
    return V.run_list(pd.concat([_PICKS[c] for c in ids], ignore_index=True))[0]


def _results(picks: pd.DataFrame, factor=1.0) -> pd.DataFrame:
    """Invented EnergyPlus results: the model's own values, times `factor` (one number or one per row)."""
    r = picks[["run_id", *V.RESULTS.values()]].copy()
    r[list(V.RESULTS.values())] = r[list(V.RESULTS.values())].mul(np.broadcast_to(factor, len(r)), axis=0)
    return r.drop_duplicates("run_id").set_index("run_id")


def check_selection_rule():
    t = _tiny([(80, 200, 50, "a"), (81, 190, 40, "b"), (82, 150, 20, "a"), (83, 145, 10, "a"), (84, 130, 30, "a"), (90, 100, 60, "a")])
    # cheapest 5, recommended 3, lowest electricity 0, other glass 1; costs taken 100 145 190 200: gaps 45 45 -> middle 122.5 -> row 4
    assert V.pick_five(t) == {"cheapest": 5, "recommended": 3, "lowest_electricity": 0, "other_glass": 1, "between": 4}


def check_selection_when_roles_coincide_or_one_glass():
    t = _tiny([(80, 200, 50, "a"), (81, 180, 45, "a"), (82, 150, 40, "a"), (83, 120, 30, "a"), (84, 100, 10, "a")])
    got = V.pick_five(t)                                                # cheapest = recommended; no other glass
    assert got["recommended"] == 4 and got["lowest_electricity"] == 0 and sorted(got.values()) == [0, 1, 2, 3, 4], got
    raises(V.VerifyError, lambda: V.pick_five(t.head(4)))


def check_picks_of_every_kind_of_case():
    for cid in CASES:
        p = _picks(cid)
        assert p["role"].tolist() == [*V.ROLES, *V.OFFICES]
        r = p.set_index("role")
        assert r.loc["recommended", "life_cycle_cost"] == r.loc[V.ROLES, "life_cycle_cost"].min()
        same = ["floor_area", "aspect_ratio", "n_floors", "floor_height", "orientation", "wwr_north", "wwr_west", "infiltration_q75"]
        for o in V.OFFICES:
            assert (r.loc[o, same].astype(float) == r.loc["recommended", same].astype(float)).all(), (cid, o)
        assert r.loc["code_minimum", "roof_u_value"] == 1.30 and r.loc["typical", "roof_u_value"] == 4.11


def check_run_list_is_what_the_runner_reads():
    two = pd.concat([_PICKS.get("colombo_new", _picks("colombo_new"))] * 2, ignore_index=True)
    two = two.drop(columns="run_id", errors="ignore")
    picks, samples = V.run_list(two)
    assert len(picks) == 14 and len(samples) == picks["run_id"].nunique() <= 7, "identical buildings share a run"
    with tempfile.TemporaryDirectory() as d:
        samples.to_csv(Path(d) / "s.csv", index=False, lineterminator="\n")
        rows = {r["run_id"]: r for r in load_samples(Path(d) / "s.csv")}
    for q in picks.to_dict("records"):
        r = rows[q["run_id"]]
        assert r["climate_key"] == q["site"]
        assert all(abs(r[c] - q[c]) <= 0.00051 * max(1, abs(q[c])) for c in V.DESIGN_INPUTS), q["role"]


def check_perfect_model_gives_the_models_own_numbers():
    picks = _picks("colombo_new", "nuwara_eliya_retrofit")
    t = V.compare(picks, _results(picks), SET)
    assert t["electricity_error_pct"].abs().max() < 1e-9
    priced = t["role"] != "code_minimum"
    assert np.allclose(t.loc[priced, "ep_life_cycle_cost"], t.loc[priced, "life_cycle_cost"], rtol=1e-9)
    assert t.loc[~priced, "ep_life_cycle_cost"].isna().all()
    assert V.judge(t, V.savings(t))["part1_error"]


def check_costs_match_separate_calculation():
    picks = _picks("colombo_new", "kandy_retrofit")
    t = V.compare(picks, _results(picks, 1.04), SET)
    for d in t[t["role"].isin(V.ROLES)].to_dict("records"):
        kwh = d["ep_eui_kwh_m2"] - d["ep_cooling_total_kwh_m2"] * (1 - 1 / H.ECO["cop"])
        want = H.life_cycle(d, d, d["mode"], H.construction(d, d, d["mode"]), kwh, d["ep_peak_cooling_w_m2"])
        assert abs(kwh - d["ep_electricity_kwh_m2"]) < 1e-9 and abs(want / d["ep_life_cycle_cost"] - 1) < 1e-9, d["role"]


def check_savings_by_hand():
    picks = _picks("colombo_new")
    t = V.compare(picks, _results(picks), SET)
    r, s = t.set_index("role"), V.savings(t).iloc[0]
    a, b = r.loc["recommended"], r.loc["typical"]
    assert abs(s["saving_vs_typical_pct"] - 100 * (b["ep_electricity_kwh_m2"] - a["ep_electricity_kwh_m2"]) / b["ep_electricity_kwh_m2"]) < 1e-9
    E = H.ECO["electricity"]
    yearly = lambda x: x["ep_electricity_kwh_m2"] * E["day_rs_kwh"] + 12 * E["demand_rs_kva_month"] * x["ep_peak_cooling_w_m2"] / 1000 / H.ECO["cop"] / E["power_factor"]  # noqa: E731
    assert abs(s["payback_years"] - (a["construction_cost"] - b["construction_cost"]) / (yearly(b) - yearly(a))) < 1e-9


def check_mark_fails_on_a_large_error():
    picks = _picks("colombo_new")
    designs = picks["role"].isin(V.ROLES).to_numpy()
    t = V.compare(picks, _results(picks, np.where(designs, 0.96, 1.0)), SET)
    j = V.judge(t, V.savings(t))
    assert not j["part1_error"] and not j["O3"] and j["part2_beats_both_offices"], j
    t = V.compare(picks, _results(picks, np.where(designs, 1.0, 1.5)), SET)      # only the offices are wrong
    j = V.judge(t, V.savings(t))
    assert j["part1_error"] and j["offices_mean_abs_error_pct"] > 30


def check_mark_fails_when_an_office_wins_and_names_the_fallback():
    picks = _picks("colombo_new")
    bad = np.where(picks["role"] == "recommended", 1.10, 1.0)
    s = V.savings(V.compare(picks, _results(picks, bad), SET)).iloc[0]
    assert not s["pass"] and s["fallback"] in V.ROLES and s["fallback"] != "recommended", s["fallback"]
    worst = np.where(picks["role"].isin(V.ROLES), 1.5, 1.0)
    t = V.compare(picks, _results(picks, worst), SET)
    s = V.savings(t).iloc[0]
    assert s["fallback"] == "none" and not V.judge(t, V.savings(t))["O3"]


def check_small_win_is_called_about_equal():
    picks = _picks("colombo_new")
    t = V.compare(picks, _results(picks), SET)
    t.loc[t["role"] == "code_minimum", "ep_electricity_kwh_m2"] = float(t.loc[t["role"] == "recommended", "ep_electricity_kwh_m2"].iloc[0]) + 0.5
    s = V.savings(t).iloc[0]
    assert s["pass"] and s["about_equal"]
    text = V.write_report({"dev": True, "simulation_commit": "x", "runs": 7, **V.judge(t, V.savings(t))}, t, V.savings(t))
    assert "about equal" in text and "DEV" in text


def check_incomplete_or_changed_runs_are_refused():
    picks, samples = V.run_list(_PICKS["colombo_new"] if "colombo_new" in _PICKS else _picks("colombo_new").drop(columns="run_id"))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        picks.to_csv(d / "picks.csv", index=False)
        samples.to_csv(d / "samples.csv", index=False)
        info = {f"{n}_sha256": V.sha(d / f"{n}.csv") for n in ("samples", "picks")}
        (d / "pick_info.json").write_text(json.dumps(info))
        assert "no EnergyPlus runs" in raises(V.VerifyError, lambda: V.read_runs(d, False))
        runs = d / "runs"
        runs.mkdir()
        (runs / "run_log.csv").write_text("run_id,status\n")
        meta = {"samples_sha256": info["samples_sha256"], "git_dirty_paths": [], "allow_dirty": False, "operation": "config/operation.yaml"}

        def write(res: pd.DataFrame, **change):
            (runs / "run_meta.json").write_text(json.dumps([{**meta, **change}]))
            res.rename(columns={v: k for k, v in V.RESULTS.items()}).to_csv(runs / "results.csv")
            pd.DataFrame(columns=["run_id", "error"]).to_csv(runs / "results_errors.csv", index=False)
        full = _results(picks)
        write(full)
        assert len(V.read_runs(d, False)[1]) == len(samples)
        write(full.iloc[1:])
        assert "missing" in raises(V.VerifyError, lambda: V.read_runs(d, False))
        write(full, git_dirty_paths=["config/operation.yaml"])
        assert "committed" in raises(V.VerifyError, lambda: V.read_runs(d, False))
        write(full, samples_sha256="other")
        assert "another samples" in raises(V.VerifyError, lambda: V.read_runs(d, False))
        write(full)
        (d / "picks.csv").write_text((d / "picks.csv").read_text() + "\n")
        assert "changed" in raises(V.VerifyError, lambda: V.read_runs(d, False))


if __name__ == "__main__":
    run("CHECK WITH ENERGYPLUS", [
        check_selection_rule, check_selection_when_roles_coincide_or_one_glass, check_picks_of_every_kind_of_case,
        check_run_list_is_what_the_runner_reads, check_perfect_model_gives_the_models_own_numbers,
        check_costs_match_separate_calculation, check_savings_by_hand, check_mark_fails_on_a_large_error,
        check_mark_fails_when_an_office_wins_and_names_the_fallback, check_small_win_is_called_about_equal,
        check_incomplete_or_changed_runs_are_refused])
