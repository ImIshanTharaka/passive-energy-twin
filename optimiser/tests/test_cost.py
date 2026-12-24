"""test_cost.py - prices, settings and costs, against hand numbers and a separate calculation (by_hand.py).
Run:  ./venv/bin/python optimiser/tests/test_cost.py"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
from common import candidates, problem, raises, run                     # noqa: E402

from optimiser import cost                                              # noqa: E402
from optimiser.settings import EDITABLE_ECONOMICS, Settings, SettingsError  # noqa: E402

FOLDER = Path(cost.__file__).resolve().parent


def check_product_rates_follow_the_plan():
    s = Settings.load()
    assert cost.product_rate(s, "glass", "tinted_6", "new") == 37136 + 4419
    assert cost.product_rate(s, "glass", "dgu_solar", "retrofit") == 2325 + 18464 + 2103
    assert cost.product_rate(s, "films", "neutral50_on_tinted", "retrofit") == 12131
    assert cost.product_rate(s, "roof_insulation", "xps_50", "retrofit") == 5332 + 3054
    assert cost.overhang_rate(s, "new") == 15858 and cost.overhang_rate(s, "retrofit") == 23787
    raises(ValueError, lambda: cost.product_rate(s, "films", "neutral50_on_tinted", "new"))
    raises(ValueError, lambda: cost.product_rate(s, "walls", "brick_225", "retrofit"))


def check_money_over_time():
    assert abs(cost.annuity(0.055, 20) - (1 - 1.055 ** -20) / 0.055) < 1e-12
    assert cost.annuity(0.0, 20) == 20
    assert abs(cost.repeat_factor(0.055, 20, 5) - (1.055 ** -5 + 1.055 ** -10 + 1.055 ** -15)) < 1e-12
    assert cost.repeat_factor(0.055, 10, 10) == 0, "nothing is replaced in the last year"


def check_electricity():
    assert cost.electricity(np.array([150.0]), np.array([200.0]), 3.0)[0] == 100.0


def check_construction_and_life_cycle_match_separate_calculation():
    for site, mode in (("colombo", "new"), ("nuwara_eliya", "retrofit")):
        p = problem(site, mode, building=dict(floor_area=2100, n_floors=4, wwr_east=0.3, sidefin_depth=0.2))
        t = p.describe(candidates(p, 150))
        for r in t.to_dict("records"):
            built = H.construction(r, r, mode)
            total = H.life_cycle(r, r, mode, built, r["electricity_kwh_m2"], r["peak_cooling_w_m2"])
            assert abs(r["construction_cost"] / built - 1) < 1e-9, (mode, r["construction_cost"], built)
            assert abs(r["life_cycle_cost"] / total - 1) < 1e-9, (mode, r["life_cycle_cost"], total)
        if mode == "retrofit":
            assert {"keep", "neutral50_on_tinted"} <= set(t["glass"]), "all kinds of retrofit glass were compared"


def check_parts_add_up():
    p = problem()
    t = p.describe(candidates(p, 50))
    assert np.allclose(t[cost.PARTS].sum(axis=1), t["construction_cost"])
    assert (t[cost.PARTS].to_numpy() >= 0).all()


def check_payback():
    got = cost.payback_years([1000, 0, -500, 1000, 0, 100], [200, 50, 100, -10, 0, 0])
    assert got.tolist() == [5, 0, 0, np.inf, 0, np.inf], got


def check_user_values_change_this_run_only():
    base, own = Settings.load(), Settings.load(prices={"glass.dgu_solar": 20000, "overhang.retrofit": 1},
                                              economics={"cop": 4, "electricity.day_rs_kwh": 60})
    assert own.price("glass.dgu_solar") == 20000 and own.price("overhang.retrofit") == 1 and own.money("cop") == 4
    assert base.price("glass.dgu_solar") == 18464 and Settings.load().money("cop") == 3.0
    assert base.is_default and not own.is_default
    p, q = problem(), problem(settings=own)
    x = candidates(p, 200)
    a, b = p.describe(x), q.describe(x)
    dgu = (a["glass"] == "dgu_solar").to_numpy()
    assert (b["construction_cost"] > a["construction_cost"])[dgu].all()
    assert np.allclose(a["construction_cost"][~dgu], b["construction_cost"][~dgu])
    assert (b["electricity_kwh_m2"] < a["electricity_kwh_m2"]).all()


def check_bad_values_refused():
    for prices in ({"glass.gold": 1}, {"glass.dgu_solar": -1}, {"glass.dgu_solar": "dear"}, {"baselines": 1}):
        raises(SettingsError, lambda: Settings.load(prices=prices))         # noqa: B023
    for eco in ({"cop": 0}, {"period_years": 12.5}, {"electricity.category": 1}, {"real_discount_rate": float("nan")}, {"no": 1}):
        raises(SettingsError, lambda: Settings.load(economics=eco))         # noqa: B023
    s = Settings.load()
    for key, (lo, hi, _) in EDITABLE_ECONOMICS.items():
        assert lo <= s.money(key) <= hi, key


def check_no_price_in_the_code():
    s = Settings.load()
    numbers = {str(int(r["cost_rs_m2"])) for g in ("walls", "wall_paints", "roof_insulation", "roof_finishes", "glass", "films")
               for r in s.catalogue[g]} | {"37136", "15858", "23787", "3054", "2325", "2103", "721", "208000", "1800", "51.0", "0.055"}
    for f in ("eebc.py", "cost.py", "problem.py", "search.py", "settings.py"):
        code = re.sub(r'""".*?"""|#.*', "", (FOLDER / f).read_text(encoding="utf-8"), flags=re.S)
        found = numbers & set(re.findall(r"[\d.]+", code))
        assert not found, f"{f}: {found}"


if __name__ == "__main__":
    run("COSTS AND SETTINGS", [check_product_rates_follow_the_plan, check_money_over_time, check_electricity,
                               check_construction_and_life_cycle_match_separate_calculation, check_parts_add_up, check_payback,
                               check_user_values_change_this_run_only, check_bad_values_refused, check_no_price_in_the_code])
