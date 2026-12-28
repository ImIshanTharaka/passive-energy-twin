"""test_advise.py - the web tool's call: existing building, locks, equal choices, messages, and the same answers as the study.
Run:  ./venv/bin/python optimiser/tests/test_advise.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import candidates, problem, raises, run, surrogate          # noqa: E402

from optimiser import advise as A                                       # noqa: E402
from optimiser.problem import OVERHANGS, InputError                     # noqa: E402
from optimiser.search import OUT                                        # noqa: E402
from optimiser.settings import Settings, SettingsError, load_study      # noqa: E402
from surrogate.features import CLIMATE_INPUTS, DESIGN_INPUTS            # noqa: E402
from surrogate.registry import DesignError, Site                        # noqa: E402

OLD = load_study()["building"]                                          # with its orientation: a retrofit
NEW = {k: v for k, v in OLD.items() if k != "orientation"}
QUICK = 3000


def ask(site="colombo", mode="new", building=None, **kw) -> dict:
    kw = {"tries": QUICK, **kw}
    return A.suggest(site, {**(NEW if mode == "new" else OLD), **(building or {})}, mode, surrogate=surrogate(), **kw)


def ids_of(d: dict) -> dict:
    return {k: v["id"] for k, v in d["products"].items()}


def check_same_answers_as_the_study():
    """All 10 cases, full size: the recommended design costs at most 0.2 % more over its life than the merged study list."""
    for c in load_study()["cases"]:
        free = c.get("free_windows")
        a = ask(c["site"], c["mode"], path=c["path"], free_windows=tuple(free) if free else None, tries=None)
        t = pd.read_csv(OUT / "search" / c["id"] / "list.csv")
        extra = 100 * (a["recommended"]["money"]["life_cycle_cost"] / t["life_cycle_cost"].min() - 1)
        assert extra <= 0.2, (c["id"], extra)
        best = t[t["recommended"]].iloc[0]
        assert abs(a["recommended"]["energy"]["electricity_kwh_m2"] - best["electricity_kwh_m2"]) < 1.0, c["id"]
        for d in a["trade_offs"]:
            ok = H.obeys_main(d["inputs"]) if c["path"] == "ettv" else H.obeys_prescriptive(d["inputs"], "warm_humid")
            assert ok, (c["id"], "breaks a rule")


def check_words_agree_with_energyplus():
    """"about equal to the code minimum" for exactly the cases that EnergyPlus calls about equal."""
    s = pd.read_csv(OUT / "verify" / "savings.csv").set_index("case")
    for c in load_study()["cases"]:
        t = pd.read_csv(OUT / "search" / c["id"] / "list.csv")
        r = t[t["recommended"]].iloc[0]
        win = r["electricity_kwh_m2"] / (1 - r["saving_vs_code_minimum_pct"] / 100) - r["electricity_kwh_m2"]
        assert (win < A.ABOUT_EQUAL_KWH) == bool(s.loc[c["id"], "about_equal"]), (c["id"], win)


def check_describing_the_typical_office_changes_nothing():
    plain = problem(mode="retrofit")
    told = problem(mode="retrofit", existing={"wall": "brick_225", "wall_paint": 0.50, "roof_insulation": 4.11, "roof_finish": 0.70,
                                              "glass": "tinted_6", **dict.fromkeys(OVERHANGS, 0)})
    X = candidates(plain, 200)
    pd.testing.assert_frame_equal(plain.describe(X), told.describe(X))


def check_costs_of_a_described_building():
    """Costs and life-cycle cost against the separate calculation; overhangs already there are free, but give shade."""
    old = {"wall": "hollow_block_200", "wall_paint": 0.7, "roof_insulation": 1.6, "roof_finish": 0.42,
           "glass": {"glazing_u": 5.7, "glazing_shgc": 0.8, "vt": 0.85}, "overhang_depth_s": 0.6, "overhang_depth_w": 0.9}
    p = problem("kandy", "retrofit", building={"n_floors": 2, "orientation": 30}, existing=old)
    t = p.describe(candidates(p, 300))
    assert (t["wall_u_value"] == 2.58).all() and (t["overhang_depth_s"] == 0.6).all() and (t["overhang_depth_w"] == 0.9).all()
    assert "neutral50_on_tinted" not in set(t["glass"]), "the film is for tinted glass only"
    for r in t.to_dict("records"):
        built = H.construction({**r, "overhang_depth_s": 0, "overhang_depth_w": 0}, r, "retrofit")
        total = H.life_cycle(r, r, "retrofit", built, r["electricity_kwh_m2"], r["peak_cooling_w_m2"])
        assert abs(r["construction_cost"] - built) < 1e-6 * max(built, 1) and abs(r["life_cycle_cost"] / total - 1) < 1e-9
        assert abs(r["ettv"] - H.ettv(r)) < 1e-6
    for pid, thick in (("xps_25", 0.025), ("xps_50", 0.05), ("xps_75", 0.075)):
        u = t.loc[t["roof_insulation"] == pid, "roof_u_value"]
        assert len(u) and abs(u.iloc[0] - 1 / (1 / 1.6 + thick / 0.034)) < 0.02, (pid, u.iloc[0])
    b = p.reference("typical", t.loc[:2, DESIGN_INPUTS]).iloc[0]
    assert (b["overhang_depth_s"], b["overhang_depth_n"], b["roof_u_value"], b["glazing_shgc"], b["construction_cost"]) == (0.6, 0, 1.6, 0.8, 0)


def check_new_insulation_buries_the_old_finish():
    p = problem(mode="retrofit", existing={"roof_insulation": 1.02, "roof_finish": 0.42})
    t = p.describe(candidates(p, 500))
    kept = t["roof_insulation"] == "keep"
    assert (t.loc[kept, "roof_finish"] == "keep").any() and not (t.loc[~kept, "roof_finish"] == "keep").any()
    assert (t.loc[~kept, "cost_roof_finish"] > 0).all()
    locked = problem(mode="retrofit", existing={"roof_insulation": 1.02, "roof_finish": 0.42}, locked={"roof_finish": "keep"})
    assert (locked.describe(candidates(locked, 50))["roof_insulation"] == "keep").all()
    assert "covers the old finish" in raises(InputError, lambda: problem(mode="retrofit", existing={"roof_finish": 0.42}, locked={"roof_finish": "keep"}))


def check_a_good_building_is_left_alone():
    good = {"wall_paint": "white", "roof_insulation": "xps_50", "roof_finish": "cool_high", "glass": "dgu_selective", **dict.fromkeys(OVERHANGS, 0.8)}
    a = ask(mode="retrofit", existing=good)
    r = a["recommended"]
    assert set(ids_of(r).values()) == {"keep"} and r["construction_cost"] == 0 and r["savings"]["payback_years"] == 0
    assert abs(r["savings"]["vs_before_pct"]) < 1e-6 and r["existing_overhangs_kept"] == list("nesw")
    assert abs(r["money"]["life_cycle_cost"] - a["comparison"]["before"]["life_cycle_cost"]) < 0.01


def check_locks_hold():
    lock = {"wall": "brick_225", "glass": "solar_lowe_6", "overhang_depth_n": 0, "overhang_depth_w": 1.0, "orientation": 35}
    a = ask(locked=lock)
    for d in [a["recommended"], *a["near_equal"], *a["trade_offs"]]:
        assert (ids_of(d)["wall"], ids_of(d)["glass"], d["orientation_deg"]) == ("brick_225", "solar_lowe_6", 35)
        assert (d["overhang_depth_m"]["n"], d["overhang_depth_m"]["w"]) == (0, 1.0)
    assert a["near_equal"] == [] and not any("true direction" in m for m in a["messages"])
    b = ask(mode="retrofit", building=dict.fromkeys(("wwr_north", "wwr_east", "wwr_south", "wwr_west"), 0.25), locked={"glass": "keep", "wall_paint": "keep"})
    assert all(ids_of(d)["glass"] == ids_of(d)["wall_paint"] == "keep" for d in b["trade_offs"])
    everything = {"wall": "hollow_block_150", "wall_paint": "white", "roof_insulation": "xps_25", "roof_finish": "cool_high",
                  "glass": "dgu_selective", **dict.fromkeys(OVERHANGS, 0.5), "orientation": 0}
    assert ask(locked=everything)["designs_found"] == 1


def check_equal_choices():
    t = pd.DataFrame({"glass": ["a", "a", "b", "b", "c", "d"], "life_cycle_cost": [100.0, 100.2, 100.9, 100.5, 101.1, 101.0]})
    assert A.near_equal(t) == [3, 5], "best of each other glass, within 1 %, cheapest first"
    a = ask()
    glass = [ids_of(d)["glass"] for d in [a["recommended"], *a["near_equal"]]]
    assert len(set(glass)) == len(glass) and all(0 <= d["extra_life_cycle_pct"] <= 1 for d in a["near_equal"])


def check_trade_off_list():
    a = ask()
    kwh = [d["energy"]["electricity_kwh_m2"] for d in a["trade_offs"]]
    built = [d["construction_cost"] for d in a["trade_offs"]]
    assert len(kwh) <= A.CHART_POINTS + 8 and kwh == sorted(kwh) and built == sorted(built, reverse=True)
    for d in [a["recommended"], *a["near_equal"]]:
        assert d in a["trade_offs"]


def check_when_nothing_obeys_the_code():
    big = dict.fromkeys(("wwr_north", "wwr_east", "wwr_south", "wwr_west"), 0.8)
    none = dict.fromkeys(OVERHANGS, 0)
    a = ask(building=big, locked={"glass": "tinted_6", **none})
    assert a["status"] == "no_design" and "ETTV" in a["message"] and a["closest_ettv"] > 60
    b = ask(locked={"glass": "tinted_6", **none})
    assert b["status"] == "no_design" and {"change": "release", "item": "glass"} in b["ways_out"], b["message"]
    c = ask(locked=none)
    assert c["status"] == "ok", "the way out that was offered works"
    d = ask(path="prescriptive", building=dict.fromkeys(big, 0.5))
    assert "windows 50%" in d["message"] and d["ways_out"] == [{"change": "windows_at_most", "value": 0.4}], d["message"]


def check_user_values_count_for_one_call_only():
    a, b = ask(), ask(prices={"glass.dgu_selective": 90000}, economics={"electricity.day_rs_kwh": 80, "cop": 4})
    assert ids_of(b["recommended"])["glass"] != "dgu_selective"
    assert abs(b["recommended"]["money"]["yearly_electricity_cost"] - 80 * b["recommended"]["energy"]["electricity_kwh_m2"]) < 0.01
    again = ask()
    a.pop("seconds"), again.pop("seconds")
    assert a == again and Settings.load().is_default


def check_defaults_are_complete():
    d = A.defaults()
    json.dumps(d, allow_nan=False)
    s = Settings.load(prices={r["key"]: r["value"] for r in d["prices"]}, economics={r["key"]: r["value"] for r in d["money"]})
    base = Settings.load()
    assert s.catalogue == base.catalogue and s.economics == base.economics, "sending the defaults back changes nothing"
    assert all(r["date"] and (r["source"] or r["status"] in ("assumption", "built_up")) for r in d["prices"]), "every price says where it comes from"
    assert len(d["sites"]) == 13 and d["code_limits"]["ettv_max_w_m2"] == 60


def check_totals_and_json():
    a = ask("nuwara_eliya", "retrofit")
    json.dumps(a, allow_nan=False)
    r, floor = a["recommended"], 4980
    assert abs(r["building_totals"]["construction_rs"] / (floor * r["construction_cost"]) - 1) < 1e-6
    saved = floor * (a["comparison"]["before"]["energy"]["electricity_kwh_m2"] - r["energy"]["electricity_kwh_m2"])
    assert abs(r["building_totals"]["electricity_saved_kwh_per_year"] / saved - 1) < 1e-4
    assert a["comparison"]["before"]["name"] == "Existing office" and any("typical Sri Lankan office" in m for m in a["messages"])


def check_other_sites():
    site = Site("my site", {c: surrogate().site("badulla").climate[c] for c in CLIMATE_INPUTS})
    raises(ValueError, lambda: ask(site))
    a = ask(site, zone="mixed")
    assert a["asked"]["zone"] == "mixed" and any("not trained on this site" in m for m in a["messages"])


def check_bad_input_refused():
    short = {k: v for k, v in NEW.items() if k != "wwr_east"}
    assert "wwr_east" in raises(InputError, lambda: A.suggest("colombo", short, surrogate=surrogate()))
    raises(InputError, lambda: A.suggest("colombo", NEW, "retrofit", surrogate=surrogate()))
    raises(InputError, lambda: ask("london"))
    raises(InputError, lambda: ask(building={"colour": 1}))
    raises(InputError, lambda: ask(building={"orientation": 10}))
    raises(DesignError, lambda: ask(building={"n_floors": 9}))
    raises(DesignError, lambda: ask(building={"n_floors": 2.5}))
    raises(ValueError, lambda: ask(building={"floor_area": float("nan")}))
    raises(InputError, lambda: ask(existing={"glass": "tinted_6"}))
    for lock in ({"wall": "gold"}, {"overhang_depth_n": 2}, {"overhang_depth_n": "deep"}, {"orientation": 200}, {"wwr_north": 0.4}, {"wall": "keep"}):
        raises(InputError, lambda: ask(locked=lock))                    # noqa: B023
    for old in ({"wall": "gold"}, {"glass": {"glazing_u": 5}}, {"glass": {"glazing_u": 5, "glazing_shgc": 0, "vt": 0.5}}, {"wall_paint": 2},
                {"wall": 2.5}, {"windows": 1}, {"roof_insulation": float("nan")}):
        raises(InputError, lambda: ask(mode="retrofit", existing=old))  # noqa: B023
    raises(InputError, lambda: ask(mode="retrofit", locked={"wall": "brick_225"}))
    raises(InputError, lambda: ask(mode="retrofit", existing={"overhang_depth_n": 0.5}, locked={"overhang_depth_n": 1.0}))
    assert "building code" in raises(InputError, lambda: ask(mode="retrofit", locked={"roof_finish": "keep", "roof_insulation": "xps_25"}))
    raises(SettingsError, lambda: ask(economics={"cop": 50}))


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    run("THE WEB TOOL'S CALL", [check_same_answers_as_the_study, check_words_agree_with_energyplus, check_describing_the_typical_office_changes_nothing,
                                check_costs_of_a_described_building, check_new_insulation_buries_the_old_finish, check_a_good_building_is_left_alone,
                                check_locks_hold, check_equal_choices, check_trade_off_list, check_when_nothing_obeys_the_code,
                                check_user_values_count_for_one_call_only, check_defaults_are_complete, check_totals_and_json,
                                check_other_sites, check_bad_input_refused])
