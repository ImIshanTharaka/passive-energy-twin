"""test_check_search.py - the checker of the search output: accepts good lists and catches planted faults.
Run:  ./venv/bin/python optimiser/tests/test_check_search.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import candidates, problem, run, surrogate                  # noqa: E402

from optimiser import check_search as C                                 # noqa: E402
from optimiser import eebc                                              # noqa: E402
from optimiser import search as S                                       # noqa: E402
from optimiser.settings import Settings, load_study                     # noqa: E402

STUDY = load_study()
CASES = {c["id"]: c for c in STUDY["cases"]}
_LISTS: dict = {}


def _list(cid: str):
    if cid not in _LISTS:
        p = S.make_problem(CASES[cid], surrogate(), STUDY, Settings.load())
        _LISTS[cid] = (S.final_list(p, S.search(p, "nsga2", 1000, 5).X), p.zone)
    t, zone = _LISTS[cid]
    return t.copy(), zone


def _judge(cid: str, t: pd.DataFrame) -> dict:
    return C.judge_o1(t, CASES[cid], _list(cid)[1], STUDY["building"])


def check_prescriptive_matches_separate_calculation():
    rng = np.random.default_rng(4)
    p = problem()
    D = p.evaluate(candidates(p, 1500)).designs
    D["glazing_shgc"], D["vt_shgc_ratio"] = rng.uniform(0.15, 0.4, len(D)), 2.0
    D["glazing_u"], D["wall_u_value"] = rng.uniform(1.5, 3.0, len(D)), rng.uniform(1.0, 3.4, len(D))
    for zone in ("warm-humid", "mixed", "upland"):
        got = eebc.check(D, zone)["ok_prescriptive"].to_numpy()
        want = np.array([H.obeys_prescriptive(d, C.CODE_ZONE[zone]) for d in D.to_dict("records")])
        assert (got == want).all() and 0 < want.sum() < len(D), (zone, want.sum())


def check_good_lists_pass_in_every_case():
    for cid in CASES:
        t, _ = _list(cid)
        r = _judge(cid, t)
        assert r["pass"], (cid, r)


def check_planted_faults_are_caught():
    def fault(cid, text, **change):
        t, _ = _list(cid)
        i = t.index[~t["recommended"]][0]
        for c, v in change.items():
            t.loc[i, c] = v(t.loc[i, c]) if callable(v) else v
        r = _judge(cid, t)
        assert not r["pass"] and any(text in f for f in r["faults"]), (change, r)
    fault("colombo_new", "code rule", roof_u_value=1.31)
    fault("colombo_new_prescriptive", "code rule", glazing_u=2.85)
    fault("colombo_new", "glass: properties", glazing_shgc=lambda v: v * 0.99)
    fault("colombo_new", "construction", construction_cost=lambda v: v + 0.01)
    fault("colombo_new", "life-cycle", life_cycle_cost=lambda v: v + 0.1)
    fault("colombo_new", "electricity", electricity_kwh_m2=lambda v: v - 0.01)
    fault("colombo_new", "stay fixed", wwr_east=0.39)
    fault("colombo_retrofit", "stay fixed", orientation=10.0)
    fault("colombo_retrofit", "existing wall", wall_u_value=2.0)
    fault("colombo_new_free_windows", "window size", wwr_east=0.19)


def check_wrong_mark_and_beaten_design_are_caught():
    t, _ = _list("colombo_new")
    t["recommended"] = np.arange(len(t)) == int(t["life_cycle_cost"].argmax())
    assert any("lowest life-cycle" in f for f in _judge("colombo_new", t)["faults"])
    t, _ = _list("colombo_new")
    twice = pd.concat([t, t[~t["recommended"]].head(1)], ignore_index=True)
    assert any("beaten" in f for f in _judge("colombo_new", twice)["faults"])


def check_search_mark():
    def runs(nsga, random):
        return pd.DataFrame([{"method": m, "quality": q, "share_of_merged": q} for m, v in
                             (("nsga2", nsga), ("ga", [0.9] * 3), ("random", random)) for q in v])
    assert C.judge_o2(runs([0.90, 0.96, 0.99], [0.8, 0.9, 0.97])) | {"pass": True, "beats_best_random_run": False} \
        == C.judge_o2(runs([0.90, 0.96, 0.99], [0.8, 0.9, 0.97]))
    assert not C.judge_o2(runs([0.90, 0.94, 0.99], [0.8, 0.9, 0.9]))["pass"], "below 95 %"
    assert not C.judge_o2(runs([0.96, 0.96, 0.99], [0.8, 0.97, 0.98]))["pass"], "random is better"


if __name__ == "__main__":
    run("CHECK OF THE SEARCH", [check_prescriptive_matches_separate_calculation, check_good_lists_pass_in_every_case,
                                check_planted_faults_are_caught, check_wrong_mark_and_beaten_design_are_caught, check_search_mark])
