"""test_assess.py - checking an own design, the "why" split, clear glass in an old office, and refusals (step 5.2).
Run:  ./venv/bin/python optimiser/tests/test_assess.py"""

from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
from common import raises, run, surrogate                               # noqa: E402

from optimiser import advise as A, assess as S                          # noqa: E402
from optimiser.problem import GROUPS, OVERHANGS, InputError             # noqa: E402
from optimiser.settings import Settings, SettingsError, existing_only, load_study    # noqa: E402
from surrogate.features import CLIMATE_INPUTS, DESIGN_INPUTS            # noqa: E402
from surrogate.registry import DesignError, Site                        # noqa: E402

OLD = load_study()["building"]
NEW = {k: v for k, v in OLD.items() if k != "orientation"}
MINE = {"wall": "brick_225", "wall_paint": "white", "roof_insulation": "xps_50", "roof_finish": "cool_high", "glass": "tinted_6",
        **dict.fromkeys(OVERHANGS, 1.0), "orientation": 0}
KEEP_ALL = {**dict.fromkeys(("wall_paint", "roof_insulation", "roof_finish", "glass"), "keep"), **dict.fromkeys(OVERHANGS, 0)}


def check(design=None, site="colombo", mode="new", building=None, **kw) -> dict:
    base = MINE if mode == "new" else KEEP_ALL
    return S.assess(site, {**(NEW if mode == "new" else OLD), **(building or {})}, {**base, **(design or {})}, mode, surrogate=surrogate(), **kw)


def as_design(d: dict, mode: str) -> dict:
    """A suggested design written as the user would pick it ("Try changes")."""
    return {**{k: v["id"] for k, v in d["products"].items()}, **{f"overhang_depth_{k}": v for k, v in d["overhang_depth_m"].items()},
            **({"orientation": d["orientation_deg"]} if mode == "new" else {})}


def same(a, b, where="") -> None:
    """Equal words; numbers equal to 1 in 10,000 (the model rounds a little differently for one design than for a hundred)."""
    if isinstance(a, dict):
        assert set(a) == set(b), (where, set(a) ^ set(b))
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, float) and isinstance(b, (int, float)):
        assert abs(a - b) <= 1e-4 * max(1, abs(a)), (where, a, b)
    else:
        assert a == b, (where, a, b)


def check_a_suggested_design_gets_the_same_numbers():
    """New and retrofit, at a warm, a dry and a cool site: every number, word and comparison office of `suggest`."""
    for site, mode, old in (("colombo", "new", None), ("jaffna", "retrofit", None), ("nuwara_eliya", "new", None),
                            ("kandy", "retrofit", {"wall": "hollow_block_200", "roof_insulation": 1.0, "overhang_depth_s": 0.6})):
        a = A.suggest(site, NEW if mode == "new" else OLD, mode, existing=old, tries=3000, surrogate=surrogate())
        for d in [a["recommended"], *a["near_equal"], a["trade_offs"][0], a["trade_offs"][-1]]:
            m = check(as_design(d, mode), site, mode, existing=old)
            same({k: v for k, v in d.items() if k != "extra_life_cycle_pct"}, m["design"], f"{site} {mode}")
            assert all(r["ok"] for r in m["code_rules"])
        m = check(as_design(a["recommended"], mode), site, mode, existing=old)
        same(a["comparison"], m["comparison"])


def check_costs_and_code_by_hand():
    """Random designs, good and bad, against the separate calculation."""
    rng, lists, bad = np.random.default_rng(5), Settings.load().catalogue, 0
    for _ in range(60):
        d = {n: str(rng.choice([r["id"] for r in lists[g]])) for n, g in GROUPS.items()}
        d |= {**{c: round(float(rng.uniform(0.02, 1.5)), 2) for c in OVERHANGS}, "orientation": int(rng.integers(0, 181))}
        a = check(d, building={c: round(float(rng.uniform(0.2, 0.6)), 2) for c in ("wwr_north", "wwr_east", "wwr_south", "wwr_west")})
        m, x = a["design"], a["design"]["inputs"]
        built = H.construction(x, d, "new")
        total = H.life_cycle(x, d, "new", built, m["energy"]["electricity_kwh_m2"], m["energy"]["peak_cooling_w_m2"])
        assert abs(m["construction_cost"] / built - 1) < 1e-6 and abs(m["money"]["life_cycle_cost"] / total - 1) < 1e-6
        rules = {r["rule"]: r for r in a["code_rules"]}
        assert abs(rules["ettv"]["value"] - H.ettv(x)) < 1e-4
        assert all(r["ok"] for r in a["code_rules"]) == m["code_check"]["obeys_main_rules"] == H.obeys_main(x)
        bad += not m["code_check"]["obeys_main_rules"]
    assert 10 < bad < 50, f"the sample should hold good and bad designs, got {bad} bad"


def check_a_design_that_breaks_the_code_is_shown_not_refused():
    """Keeping a bare, dark roof breaks two rules. The search never offers it; here the answer names the rules."""
    a = check(mode="retrofit")
    broken = {r["rule"] for r in a["code_rules"] if not r["ok"]}
    assert broken == {"ettv", "roof_u", "roof_absorptance"}, broken
    assert a["design"]["construction_cost"] == 0 and a["why"]["saves_kwh_m2"] == 0 and a["design"]["savings"]["payback_years"] == 0
    assert all(p["saves_kwh_m2"] == 0 and not p["changed"] for p in a["why"]["parts"])


def check_why_against_every_order():
    """The quick formula against the definition: all 720 orders of making the six changes, for made-up results."""
    rng = np.random.default_rng(1)
    mixes = np.array([[int(b) for b in f"{i:06b}"] for i in range(64)])
    value = rng.normal(size=64)
    of = {tuple(m): v for m, v in zip(mixes.tolist(), value)}
    total = np.zeros(6)
    for order in permutations(range(6)):
        now = [0] * 6
        for i in order:
            before = of[tuple(now)]
            now[i] = 1
            total[i] += of[tuple(now)] - before
    assert np.allclose(S.shapley(value, mixes), total / 720)
    two = S.shapley(np.array([98.0, 94.0, 92.0, 90.0]), np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
    assert np.allclose(two, [-5, -3]), "the example of glass and overhangs: 5 and 3 of the 8"


def check_why_adds_up():
    for site, mode, d in (("colombo", "new", {"glass": "dgu_selective"}), ("nuwara_eliya", "new", {"wall": "hollow_block_150"}),
                          ("jaffna", "retrofit", {"glass": "solar_lowe_6", "overhang_depth_e": 0.8})):
        a = check(d, site, mode)
        w, e = a["why"], a["design"]["energy"]["electricity_kwh_m2"]
        assert abs(sum(p["saves_kwh_m2"] for p in w["parts"]) - w["saves_kwh_m2"]) < 1e-4
        assert abs(w["after_kwh_m2"] - e) < 1e-3 and abs(w["before_kwh_m2"] - a["comparison"]["before"]["energy"]["electricity_kwh_m2"]) < 1e-3
        assert {p["item"] for p in w["parts"]} == set(S.PARTS) - ({"wall"} if mode == "retrofit" else set())
        assert all(p["saves_kwh_m2"] == 0 or p["changed"] for p in w["parts"]), "an unchanged group has no part"
    only = check({"glass": "dgu_solar"}, mode="retrofit")["why"]
    assert only["parts"][0]["item"] == "glass" and abs(only["parts"][0]["saves_kwh_m2"] - only["saves_kwh_m2"]) < 1e-4, "one change gets it all"
    raises(ValueError, lambda: S.why(a["design"]["inputs"], {**a["design"]["inputs"], "n_floors": 5}, "jaffna", "new", 3, surrogate()))


def check_why_for_suggestions():
    a = A.suggest("colombo", NEW, tries=3000, economics={"cop": 4}, surrogate=surrogate())
    b = S.explain(a, "colombo", surrogate())
    json.dumps(b, allow_nan=False)
    for old, new in zip([a["recommended"], *a["near_equal"]], [b["recommended"], *b["near_equal"]]):
        w = new.pop("why")
        assert new == old, "nothing else changes"
        pct = 100 * w["saves_kwh_m2"] / w["before_kwh_m2"]
        assert abs(pct - old["savings"]["vs_before_pct"]) < 1e-3, (pct, old["savings"])
    nothing = {"status": "no_design"}
    assert S.explain(nothing, "colombo") == nothing


def check_ranges():
    a = check()
    for k, v in a["ranges"].items():
        x = a["design"]["energy"][k]
        assert abs(v["low"] - (x - v["plus_minus"])) < 1e-5 and abs(v["high"] - (x + v["plus_minus"])) < 1e-5
    p = surrogate().predict(a["design"]["inputs"], "colombo")
    assert abs(a["ranges"]["peak_cooling_w_m2"]["high"] - p.upper["peak_cooling_w_m2"].iloc[0]) < 1e-3
    half = lambda **kw: check(**kw)["ranges"]["electricity_kwh_m2"]["plus_minus"]  # noqa: E731
    assert half(economics={"cop": 6}) < half() < half(economics={"cop": 2}), "a better AC makes the cooling error count less"
    assert a["range_type"] == "standard" and check(site="badulla")["range_type"] == "new_site" and half(site="badulla") > 2 * half()


def check_clear_glass():
    """Offered as existing glass, with its source; never suggested and never a choice for the new design."""
    clear = existing_only()["glass"][0]
    props = {c: clear[c] for c in ("glazing_u", "glazing_shgc", "vt")}
    a, b = (check(mode="retrofit", existing={"glass": g}) for g in ("clear_6", props))
    assert a["asked"]["existing"] == {"glass": "clear_6"}
    for x in (a, b):
        x.pop("asked")
    assert a == b and a["design"]["inputs"]["glazing_shgc"] == 0.82
    for site in ("colombo", "jaffna", "kandy", "nuwara_eliya"):
        kwh = [check(site=site, mode="retrofit", existing={"glass": g})["design"]["energy"]["electricity_kwh_m2"] for g in ("clear_6", "tinted_6")]
        assert 1 < kwh[0] - kwh[1] < 5, (site, kwh, "clear glass lets in more sun")
    s = A.suggest("colombo", OLD, "retrofit", existing={"glass": "clear_6"}, tries=2000, surrogate=surrogate())
    used = {d["products"]["glass"]["id"] for d in s["trade_offs"]}
    assert s["status"] == "ok" and not used & {"clear_6", "neutral50_on_tinted"}, used
    raises(InputError, lambda: check({"glass": "clear_6"}))
    more = A.defaults()["existing_office"]["more_products"]["glass"][0]
    assert more["id"] == "clear_6" and more["source"]["url"].startswith("https://") and "clear_6" not in json.dumps(A.defaults()["products"])


def check_user_values_and_other_sites():
    a, b = check(), check(prices={"glass.tinted_6": 20000}, economics={"electricity.day_rs_kwh": 80})
    assert b["design"]["construction_cost"] > a["design"]["construction_cost"] and b["design"]["energy"] == a["design"]["energy"]
    assert abs(b["design"]["money"]["yearly_electricity_cost"] - 80 * b["design"]["energy"]["electricity_kwh_m2"]) < 0.01
    site = Site("my site", {c: surrogate().site("badulla").climate[c] for c in CLIMATE_INPUTS})
    raises(ValueError, lambda: check(site=site))
    c = check(site=site, zone="mixed")
    assert c["asked"]["zone"] == "mixed" and any("not trained on this site" in m for m in c["messages"])
    json.dumps([a, b, c], allow_nan=False)


def check_bad_input_refused():
    for d in ({"glass": "gold"}, {"glass": None}, {"overhang_depth_n": 9}, {"overhang_depth_n": None}, {"orientation": None}, {"orientation": 200},
              {"colour": 1}, {"wall": "keep"}, {"glass": "neutral50_on_tinted"}):
        text = raises(InputError, lambda: check(d))                     # noqa: B023
        assert "locked" not in text, text
    raises(InputError, lambda: check(building={"orientation": 10}))
    raises(InputError, lambda: check(building={"wwr_east": None}))
    raises(InputError, lambda: check(site="london"))
    raises(DesignError, lambda: check(building={"n_floors": 9}))
    raises(SettingsError, lambda: check(economics={"cop": 50}))
    raises(InputError, lambda: check({"wall": "brick_225"}, mode="retrofit"))
    raises(InputError, lambda: check(mode="retrofit", existing={"glass": "gold"}))
    raises(InputError, lambda: check({"overhang_depth_n": 1}, mode="retrofit", existing={"overhang_depth_n": 0.5}))
    assert "covers the old roof finish" in raises(InputError, lambda: check({"roof_insulation": "xps_25"}, mode="retrofit"))
    a = check({"overhang_depth_n": None}, mode="retrofit", existing={"overhang_depth_n": 0.5})
    assert a["design"]["overhang_depth_m"]["n"] == 0.5 and a["design"]["construction_cost"] == 0, "what is already there can be left out"
    film = check({"glass": "neutral50_on_tinted"}, mode="retrofit")
    assert film["design"]["products"]["glass"]["id"] == "neutral50_on_tinted" and set(film["design"]["inputs"]) == set(DESIGN_INPUTS)


if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    run("CHECK MY OWN DESIGN", [check_a_suggested_design_gets_the_same_numbers, check_costs_and_code_by_hand,
                                check_a_design_that_breaks_the_code_is_shown_not_refused, check_why_against_every_order, check_why_adds_up,
                                check_why_for_suggestions, check_ranges, check_clear_glass, check_user_values_and_other_sites,
                                check_bad_input_refused])
