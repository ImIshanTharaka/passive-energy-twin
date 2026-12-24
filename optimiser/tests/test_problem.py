"""test_problem.py - from a shopping choice to the 23 inputs and back.
Run:  ./venv/bin/python optimiser/tests/test_problem.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                      # noqa: E402
from common import candidates, problem, raises, run, surrogate          # noqa: E402

from optimiser.problem import KEPT, OVERHANGS, WINDOWS, DesignProblem   # noqa: E402
from optimiser.settings import Settings, load_study                     # noqa: E402
from surrogate.features import CLIMATE_INPUTS, DESIGN_INPUTS            # noqa: E402
from surrogate.registry import Site                                     # noqa: E402

BUILDING = load_study()["building"]


def check_variables_follow_the_plan():
    new, old, free = problem(), problem(mode="retrofit"), problem(free_windows=(0.2, 0.4))
    assert new.names == ["wall", "wall_paint", "roof_insulation", "roof_finish", "glass", *OVERHANGS, "orientation"]
    assert old.names == ["wall_paint", "roof_insulation", "roof_finish", "glass", *OVERHANGS]
    assert free.names == [*new.names, *WINDOWS]
    size = lambda p: {v.name: len(v.options) for v in p.variables if v.options}  # noqa: E731
    assert size(new) == {"wall": 4, "wall_paint": 3, "roof_insulation": 4, "roof_finish": 2, "glass": 6}
    assert size(old) == {"wall_paint": 4, "roof_insulation": 4, "roof_finish": 2, "glass": 8}, "bare dark roof is not offered"


def check_every_product_carries_its_own_properties():
    s = Settings.load()
    p = problem()
    D, ids, _ = p.decode(candidates(p, 500))
    for name, group, cols in (("wall", "walls", ["wall_u_value", "wall_thermal_mass"]), ("roof_insulation", "roof_insulation", ["roof_u_value"]),
                              ("wall_paint", "wall_paints", ["wall_solar_absorptance"]), ("roof_finish", "roof_finishes", ["roof_solar_absorptance"]),
                              ("glass", "glass", ["glazing_u", "glazing_shgc"])):
        assert set(ids[name]) == {r["id"] for r in s.catalogue[group]}, name
        for r in s.catalogue[group]:
            rows = D[(ids[name] == r["id"]).to_numpy()]
            assert (rows[cols] == [r[c] for c in cols]).all().all(), (name, r["id"])
            if name == "glass":
                assert np.allclose(rows["vt_shgc_ratio"] * rows["glazing_shgc"], r["vt"])


def check_kept_inputs_never_move():
    for kw in ({}, {"mode": "retrofit"}):
        p = problem(**kw)
        D, _, _ = p.decode(candidates(p, 200))
        assert list(D.columns) == DESIGN_INPUTS
        assert (D[KEPT] == [float(BUILDING[c]) for c in KEPT]).all().all()
    assert (D[["wall_u_value", "wall_thermal_mass", "orientation"]] == [2.47, 320, 0]).all().all(), "a retrofit keeps wall and orientation"


def check_dimensions_and_rounding():
    p = problem(free_windows=(0.2, 0.4))
    k = p.names.index("overhang_depth_n")
    for value, want in ((0.0, 0.0), (0.009, 0.0), (0.012, 0.02), (0.5, 0.75), (1.0, 1.5)):
        x = np.full((1, p.n_variables), 0.5)
        x[0, k] = value
        assert abs(p.decode(x)[0]["overhang_depth_n"][0] - want) < 1e-12, value
    D, _, _ = p.decode(np.vstack([np.zeros(p.n_variables), np.ones(p.n_variables), candidates(p, 1000)]))
    b = surrogate().bounds()
    assert (D >= b["min"]).all().all() and (D <= b["max"]).all().all(), "inside the surrogate's ranges"
    assert D[WINDOWS].min().min() == 0.2 and D[WINDOWS].max().max() == 0.4
    assert np.allclose(D["orientation"], D["orientation"].round()) and np.allclose(D[OVERHANGS] * 100, (D[OVERHANGS] * 100).round())


def check_goals_are_the_surrogate_numbers():
    p = problem("kandy")
    X = candidates(p, 60)
    e, t = p.evaluate(X), p.describe(X)
    r = surrogate().predict(e.designs, "kandy").values
    want = r["eui_kwh_m2"] - r["cooling_total_kwh_m2"] * (1 - 1 / 3)
    assert np.allclose(e.objectives[:, 0], want) and np.allclose(t["electricity_kwh_m2"], want)
    assert np.allclose(e.objectives[:, 1], t["construction_cost"])
    assert ((e.violation == 0) == t["ok_main"]).all()


def check_true_direction_of_each_facade():
    p = problem()
    x = np.full((3, p.n_variables), 0.5)
    x[:, p.names.index("orientation")] = [0, 0.25, 1]                   # 0, 45 and 180 deg
    t = p.describe(x)
    assert t[["faces_n", "faces_e", "faces_s", "faces_w"]].to_numpy().tolist() == [
        ["N", "E", "S", "W"], ["NE", "SE", "SW", "NW"], ["S", "W", "N", "E"]]


def check_reference_offices():
    p = problem("nuwara_eliya")
    D, _, _ = p.decode(candidates(p, 30))
    typ, low = p.reference("typical", D), p.reference("code_minimum", D)
    same = [*KEPT, "orientation"]
    assert (typ[same] == D[same]).all().all() and (low[same] == D[same]).all().all(), "same shape, windows, orientation"
    assert (typ[OVERHANGS] == 0).all().all() and (low[OVERHANGS] == 0).all().all()
    one = typ.iloc[0]
    assert (one["wall_u_value"], one["roof_u_value"], one["roof_solar_absorptance"], one["glazing_shgc"]) == (2.47, 4.11, 0.70, 0.63)
    assert (low["wall_thermal_mass"] == D["wall_thermal_mass"]).all(), "code minimum: heat capacity of the design"
    assert (low[["wall_u_value", "roof_u_value", "glazing_u", "glazing_shgc", "vt_shgc_ratio"]] == [3.25, 1.30, 2.39, 0.25, 1.10]).all().all()
    assert "construction_cost" in typ and "construction_cost" not in low
    old = problem("nuwara_eliya", "retrofit")
    E, _, _ = old.decode(candidates(old, 5))
    assert (old.reference("typical", E)["construction_cost"] == 0).all(), "the existing office is already paid"


def check_keeping_everything_costs_nothing():
    p = problem(mode="retrofit")
    x = np.zeros((1, p.n_variables))
    t = p.describe(x).iloc[0]
    assert (t["wall_paint"], t["glass"]) == ("keep", "keep") and t["cost_windows"] == t["cost_wall_paint"] == t["cost_overhangs"] == 0
    assert t["cost_roof_insulation"] > 0 and not t["ok_main"], "tinted glass without shading breaks ETTV"


def check_prescriptive_case_uses_prescriptive_limits():
    p = problem(path="prescriptive")
    X = candidates(p, 3000)
    e, t = p.evaluate(X), p.describe(X)
    assert ((e.violation == 0) == t["ok_prescriptive"]).all() and t["ok_prescriptive"].any()
    assert (t.loc[t["ok_prescriptive"], "glazing_u"] <= 2.84).all()


def check_bad_input_refused():
    p = problem()
    for X in (np.zeros((1, 3)), np.full((1, p.n_variables), 1.01), np.full((1, p.n_variables), np.nan)):
        raises(ValueError, lambda: p.evaluate(X))                       # noqa: B023
    raises(ValueError, lambda: problem(mode="extension"))
    raises(ValueError, lambda: problem(path="performance"))
    raises(ValueError, lambda: problem(mode="retrofit", free_windows=(0.2, 0.4)))
    raises(KeyError, lambda: DesignProblem(surrogate(), "colombo", {"floor_area": 1660}))
    raises(KeyError, lambda: problem("london"))
    site = Site("my site", {c: surrogate().site("galle").climate[c] for c in CLIMATE_INPUTS})
    raises(ValueError, lambda: problem(site))
    assert problem(site, zone="warm-humid").zone == "warm-humid"


if __name__ == "__main__":
    run("DESIGN PROBLEM", [check_variables_follow_the_plan, check_every_product_carries_its_own_properties, check_kept_inputs_never_move,
                           check_dimensions_and_rounding, check_goals_are_the_surrogate_numbers, check_true_direction_of_each_facade, check_reference_offices,
                           check_keeping_everything_costs_nothing, check_prescriptive_case_uses_prescriptive_limits,
                           check_bad_input_refused])
