"""test_what_if.py - changed money assumptions and pass mark O4; figure labels.
Run:  ./venv/bin/python optimiser/tests/test_what_if.py"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import run, surrogate                                       # noqa: E402

from optimiser import result_figures as F                               # noqa: E402
from optimiser import search as S                                       # noqa: E402
from optimiser import what_if as W                                      # noqa: E402
from optimiser.settings import Settings, load_study                     # noqa: E402

STUDY, SET = load_study(), Settings.load()
CASES = {c["id"]: c for c in STUDY["cases"]}
_LISTS: dict = {}


def _list(cid: str) -> pd.DataFrame:
    if cid not in _LISTS:
        p = S.make_problem(CASES[cid], surrogate(), STUDY, SET)
        _LISTS[cid] = S.final_list(p, S.search(p, "nsga2", 1000, 5).X)
    return _LISTS[cid].copy()


def check_thirteen_changes_one_at_a_time():
    w = W.what_ifs(SET)
    assert len(w) == 13 and len({x["name"] for x in w}) == 13
    assert sum(x["search_again"] for x in w) == 4
    for x in w:
        changed = {k.split(".")[0] for part in x["kw"].values() for k in part}
        assert len(x["kw"]) == 1 and not changed & {"window_frame", "walls", "overhang"}, x
    up = next(x for x in w if x["name"] == "electricity_x1.25")["kw"]["economics"]
    assert up == {"electricity.day_rs_kwh": 51 * 1.25, "electricity.demand_rs_kva_month": 1800 * 1.25}


def check_only_marked_changes_touch_a_search_goal():
    for x in W.what_ifs(SET):
        s = Settings.load(**x["kw"])
        a, b = (S.make_problem(CASES["colombo_retrofit"], surrogate(), STUDY, k) for k in (SET, s))
        X = np.random.default_rng(1).random((300, a.n_variables))
        same = np.array_equal(a.evaluate(X).objectives, b.evaluate(X).objectives)
        assert same != x["search_again"], x["name"]


def check_repricing_matches_separate_calculation():
    keep = H.CAT, H.ECO
    try:
        for cid in ("colombo_new", "kandy_retrofit"):
            t, mode = _list(cid).head(60), CASES[cid]["mode"]
            films = [f["id"] for f in SET.catalogue["films"]]
            if mode == "retrofit":                                      # make sure films and kept items are covered
                t.loc[t.index[:5], "glass"], t.loc[t.index[5:9], "glass"], t.loc[t.index[5:9], "wall_paint"] = films[0], "keep", "keep"
            for x in W.what_ifs(SET):
                s = Settings.load(**x["kw"])
                H.CAT, H.ECO = s.catalogue, s.economics
                got = W.reprice(t, s, mode)
                for g, d in zip(got, t.to_dict("records")):
                    kwh = d["eui_kwh_m2"] - d["cooling_total_kwh_m2"] * (1 - 1 / H.ECO["cop"])
                    # by_hand always counts the AC plant in a new building only, as economics.yaml does
                    want = H.life_cycle(d, d, mode, H.construction(d, d, mode), kwh, d["peak_cooling_w_m2"])
                    assert abs(g / want - 1) < 1e-9, (cid, x["name"])
    finally:
        H.CAT, H.ECO = keep


def check_extra_cost_is_never_negative_and_search_can_only_help():
    for cid in ("colombo_new", "colombo_retrofit"):
        rows = W.test_case(CASES[cid], _list(cid), surrogate(), STUDY, SET, 1000, 1)
        assert len(rows) == 13 and all(r["extra_pct"] >= -1e-9 and r["best"] <= r["ours"] + 1e-6 for r in rows)


def check_mark():
    row = {"case": "c", "what_if": "w", "our_glass": "a", "best_glass": "a", "our_insulation": "i", "best_insulation": "i"}
    t = pd.DataFrame([{**row, "extra_pct": 1.0, "pass": 1.0 <= W.EXTRA_MAX_PCT}, {**row, "extra_pct": 0.2, "pass": True}])
    assert W.judge(t)["O4"]
    t.loc[0, ["extra_pct", "pass"]] = [1.01, 1.01 <= W.EXTRA_MAX_PCT]
    j = W.judge(t)
    assert not j["O4"] and j["failed"][0]["extra_pct"] == 1.01


def check_wrong_saved_costs_are_refused():
    t = _list("colombo_new")
    t["life_cycle_cost"] *= 1.001
    try:
        W.test_case(CASES["colombo_new"], t, surrogate(), STUDY, SET, 1000, 1)
    except ValueError as e:
        assert "reproduced" in str(e)
    else:
        raise AssertionError("not refused")


def check_figure_labels_are_plain():
    labels = [x["label"] for x in W.what_ifs(SET)] + [F.case_name(c) for c in STUDY["cases"]] + list(F.OFFICE.values())
    text = Path(F.__file__).read_text(encoding="utf-8")
    labels += re.findall(r"(?:label|set_title|set_ylabel|set_xlabel|fig\.text)[=(][^\n]*?\"([^\"]+)\"", text)
    labels = [re.sub(r"\{[^}]*\}", "", s) for s in labels]             # leave out the code inside f-strings
    bad = [s for s in labels if re.search(r"\bO[1-4]\b|\b\d[T.]\d\b|4-D|phase|\bRQ|_|NSGA", s, re.I) and "COP" not in s]
    assert len(labels) > 25 and not bad, bad


if __name__ == "__main__":
    run("CHANGED ASSUMPTIONS", [check_thirteen_changes_one_at_a_time, check_only_marked_changes_touch_a_search_goal,
                                check_repricing_matches_separate_calculation, check_extra_cost_is_never_negative_and_search_can_only_help,
                                check_mark, check_wrong_saved_costs_are_refused, check_figure_labels_are_plain])
