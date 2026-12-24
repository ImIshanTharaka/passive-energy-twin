"""test_search.py - the search methods, the quality score and the guards of an official run.
Run:  ./venv/bin/python optimiser/tests/test_search.py"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import problem, raises, run, surrogate                      # noqa: E402

from optimiser import search as S                                       # noqa: E402
from optimiser.settings import Settings, load_study                     # noqa: E402

STUDY = load_study()
TRIES = 2000
_RUNS: dict = {}


def _run(method: str, seed: int = 1):
    if (method, seed) not in _RUNS:
        _RUNS[method, seed] = S.search(problem(), method, TRIES, seed)
    return _RUNS[method, seed]


def check_pareto_against_brute_force():
    F = np.random.default_rng(0).integers(0, 30, (400, 2)).astype(float)
    m = S.pareto_mask(F)
    beaten = np.array([((F <= f).all(1) & (F < f).any(1)).any() for f in F])
    assert not (m & beaten).any() and {tuple(f) for f in F[m]} == {tuple(f) for f in F[~beaten]}
    assert m.sum() == len({tuple(f) for f in F[~beaten]}), "identical designs are kept once"


def check_hypervolume():
    assert S.hypervolume([[0, 0]], (1, 1)) == 1 and S.hypervolume([[2, 0]], (1, 1)) == 0
    assert abs(S.hypervolume([[0, 0.5], [0.5, 0], [0.6, 0.6]], (1, 1)) - 0.75) < 1e-12
    from pymoo.indicators.hv import HV
    F = np.random.default_rng(3).random((200, 2))
    assert abs(S.hypervolume(F, (1.1, 1.1)) - HV(ref_point=np.array([1.1, 1.1]))(F)) < 1e-12


def check_same_number_of_tries():
    for m in S.METHODS:
        assert _run(m).tries == TRIES, (m, _run(m).tries)


def check_lists_obey_the_rules_and_hold_no_beaten_design():
    p = problem()
    for m in S.METHODS:
        r = _run(m)
        t = p.describe(r.X)
        assert all(H.obeys_main(d) for d in t.to_dict("records")), m
        assert np.allclose(t[["electricity_kwh_m2", "construction_cost"]], r.F) and S.pareto_mask(r.F).all()


def check_same_seed_same_list():
    for m in S.METHODS:
        again = S.search(problem(), m, TRIES, 1)
        assert np.array_equal(again.F, _run(m).F), m
    assert not np.array_equal(_run("nsga2", 2).F, _run("nsga2").F)


def check_nsga2_beats_random():
    table, _ = S.score_runs([_run(m, s) for m in ("nsga2", "random") for s in (1, 2, 3)], "nsga2", 1.1)
    q = table.groupby("method")["quality"]
    assert q.min()["nsga2"] > q.max()["random"], table
    assert (table.loc[table["method"] == "nsga2", "share_of_merged"] <= 1 + 1e-12).all()


def check_close_to_the_true_best():
    """Only products, no overhang, fixed orientation: all 576 combinations can be listed. No listed one may beat the search."""
    p = problem(mode="new")
    k = [len(v.options) for v in p.variables if v.options]
    grid = np.array(np.meshgrid(*[(np.arange(n) + 0.5) / n for n in k], indexing="ij")).reshape(len(k), -1).T
    X = np.column_stack([grid, np.zeros((len(grid), 5))])
    e = p.evaluate(X)
    best = e.objectives[e.violation == 0]
    best = best[S.pareto_mask(best)]
    _, F = S.merge([S.search(p, "nsga2", 10000, s) for s in (1, 2)])
    span = np.ptp(F, axis=0)
    gap = max(np.maximum((F - b) / span, 0).max(1).min() for b in best)
    assert gap < 0.01, f"a listed design is better by {gap:.1%} of the range"


def check_recommended_is_the_lowest_life_cycle_cost():
    t = S.final_list(problem(), _run("nsga2").X)
    assert t["recommended"].sum() == 1
    assert t.loc[t["recommended"], "life_cycle_cost"].iloc[0] == t["life_cycle_cost"].min()


def check_study_cases():
    ids = [c["id"] for c in STUDY["cases"]]
    assert len(ids) == len(set(ids)) == 10
    s = Settings.load()
    for c in STUDY["cases"]:
        p = S.make_problem(c, surrogate(), STUDY, s)
        assert (p.mode, p.path) == (c["mode"], c["path"]) and ("wwr_north" in p.names) == ("free_windows" in c)
    n = STUDY["search"]
    assert n["designs_per_run"] % n["nsga2"]["population"] == 0
    assert n["designs_per_run"] % (n["ga"]["population"] * n["ga"]["weightings"]) == 0, "every method gets exactly the same tries"


def check_one_case_end_to_end():
    study = {**STUDY, "search": {**STUDY["search"], "dev": {"designs_per_run": 1000, "repeats": 2}}}
    with tempfile.TemporaryDirectory() as tmp:
        res = S.run_case(STUDY["cases"][4], surrogate(), study, Settings.load(), Path(tmp), dev=True, log=lambda *_: None)
        d = Path(tmp) / "colombo_retrofit"
        lst, runs = pd.read_csv(d / "list.csv"), pd.read_csv(d / "runs.csv")
        fronts = pd.read_csv(d / "fronts.csv.gz")
        assert len(runs) == 6 and len(lst) == res["designs_on_list"] and lst["recommended"].sum() == 1
        assert len(fronts) == runs["designs_on_list"].sum() and (runs["tries"] == 1000).all()


def check_official_run_is_guarded():
    s, clean = Settings.load(), {"commit": "x", "uncommitted_code": []}
    S.refuse_if_not_ready(s, clean)
    for name in ("catalogue", "economics"):
        cfg = getattr(s, name)
        open_ = dataclasses.replace(s, **{name: {**cfg, "metadata": {**cfg["metadata"], "prices_locked": False}}})
        assert "not locked" in raises(S.SearchError, lambda: S.refuse_if_not_ready(open_, clean))   # noqa: B023
    raises(S.SearchError, lambda: S.refuse_if_not_ready(Settings.load(economics={"cop": 4}), clean))
    raises(S.SearchError, lambda: S.refuse_if_not_ready(s, {"commit": "x", "uncommitted_code": ["optimiser/cost.py"]}))
    raises(S.SearchError, lambda: S.refuse_if_not_ready(s, {"commit": None, "uncommitted_code": None}))


if __name__ == "__main__":
    run("SEARCH", [check_pareto_against_brute_force, check_hypervolume, check_same_number_of_tries,
                   check_lists_obey_the_rules_and_hold_no_beaten_design, check_same_seed_same_list, check_nsga2_beats_random,
                   check_close_to_the_true_best, check_recommended_is_the_lowest_life_cycle_cost, check_study_cases,
                   check_one_case_end_to_end, check_official_run_is_guarded])
