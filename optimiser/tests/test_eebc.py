"""test_eebc.py - the building-code rules, against hand numbers and a separate calculation (by_hand.py).
Run:  ./venv/bin/python optimiser/tests/test_eebc.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_hand as H                                                     # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from common import candidates, problem, raises, run                     # noqa: E402

from optimiser import eebc                                              # noqa: E402
from optimiser.settings import Settings                                 # noqa: E402
from surrogate.registry import Surrogate                                # noqa: E402

BASE = dict(floor_area=1000.0, aspect_ratio=1.0, n_floors=1, floor_height=4.0, wall_u_value=2.0, roof_u_value=1.0,
            wall_solar_absorptance=0.5, roof_solar_absorptance=0.45, wall_thermal_mass=200.0, infiltration_q75=17.0,
            wwr_north=0.4, wwr_east=0.4, wwr_south=0.4, wwr_west=0.4, glazing_u=5.0, glazing_shgc=0.435, vt_shgc_ratio=1.0,
            overhang_depth_n=0.0, overhang_depth_e=0.0, overhang_depth_s=0.0, overhang_depth_w=0.0, sidefin_depth=0.0,
            orientation=0.0)


def frame(**change) -> pd.DataFrame:
    return pd.DataFrame([{**BASE, **change}])


def check_ettv_hand_numbers():
    # square plan, SC = 0.435 / 0.87 = 0.5; mean CF = (0.80 + 1.13 + 0.83 + 1.23) / 4 = 0.9975
    want = 12 * 0.6 * 2.0 + 3.4 * 0.4 * 5.0 + 211 * 0.4 * 0.9975 * 0.5
    assert abs(eebc.ettv(frame())[0] - want) < 1e-9, (eebc.ettv(frame())[0], want)
    # turned 45 deg: NE, SE, SW, NW -> mean CF 1.01
    want45 = 12 * 0.6 * 2.0 + 3.4 * 0.4 * 5.0 + 211 * 0.4 * (0.97 + 0.98 + 1.06 + 1.03) / 4 * 0.5
    assert abs(eebc.ettv(frame(orientation=45.0))[0] - want45) < 1e-9


def check_ettv_overhang_uses_window_height_of_the_model():
    # window height 4 x sqrt(0.4) = 2.530 m; depth 1.265 m -> ratio 0.5 -> north factor 0.7210
    d = 0.5 * 4 * np.sqrt(0.4)
    drop = eebc.ettv(frame())[0] - eebc.ettv(frame(overhang_depth_n=d))[0]
    assert abs(drop - 211 * 0.4 * 0.80 * 0.5 * (1 - 0.7210) / 4) < 1e-9, drop


def check_ettv_matches_separate_calculation():
    lo, hi = _bounds()
    rng = np.random.default_rng(1)
    D = pd.DataFrame(lo.to_numpy() + rng.random((500, len(lo))) * (hi - lo).to_numpy(), columns=lo.index).assign(n_floors=3)
    got, want = eebc.ettv(D), [H.ettv(r) for r in D.to_dict("records")]
    assert np.allclose(got, want, rtol=1e-12), np.abs(got - want).max()


def _bounds():
    b = problem().surrogate.bounds()
    return b["min"].astype(float), b["max"].astype(float)


def check_shading_tables_plausible():
    t = eebc.SC_OVERHANG
    assert t.shape == (4, 21) and (np.diff(t, axis=1) < 0).all(), "deeper overhang must shade more"
    assert (np.abs(np.diff(t, n=2, axis=1)) < 0.032).all(), "a jump suggests a typing error"
    top = eebc.overhang_sc(np.array([[9.0]]), np.array([[90.0]]))[0, 0]
    assert top == 0.4770, "beyond the table: last value"


def check_facade_areas_match_the_generator():
    from idf_generator.fenestration.fenestration import build_fenestration
    from idf_generator.geometry.geometry import build_geometry
    d = {**BASE, "floor_area": 1660.0, "aspect_ratio": 1.5, "n_floors": 3, "floor_height": 3.6, "wwr_east": 0.25,
         "overhang_depth_n": 0.4, "overhang_depth_e": 1.1, "overhang_depth_w": 0.7}
    f = build_fenestration(build_geometry(1660.0, 1.5, 3, 3.6),
                           **{k: d[k] for k in d if k.startswith(("wwr", "glazing", "vt", "overhang", "sidefin"))})
    g = eebc.facades(pd.DataFrame([d]))
    assert abs(sum(w.area for w in f.windows) - g["window_area"].sum()) < 1e-6
    assert abs(sum(s.area for s in f.shading) - g["overhang_area"].sum()) < 1e-6


def check_each_main_rule_bites():
    good = dict(glazing_shgc=0.38)                                      # ETTV 58; BASE itself is at 63
    assert eebc.check(frame(**good), "warm-humid")["ok_main"][0] and not eebc.check(frame(), "warm-humid")["ok_main"][0]
    for change in (dict(glazing_shgc=0.80), dict(vt_shgc_ratio=0.65), dict(roof_solar_absorptance=0.46), dict(roof_u_value=1.31)):
        r = eebc.check(frame(**{**good, **change}), "warm-humid").iloc[0]
        assert not r["ok_main"] and r["excess_main"] > 0, change
    edge = eebc.check(frame(roof_u_value=1.30, roof_solar_absorptance=0.45, vt_shgc_ratio=0.30 / 0.38, **good), "warm-humid").iloc[0]
    assert edge["ok_main"], "a design exactly on the limits passes"
    assert eebc.rttv(frame(roof_u_value=4.15))[0] < 55, "RTTV never limits a roof without skylights"


def check_prescriptive_path():
    good = dict(wall_u_value=3.25, roof_u_value=1.30, glazing_u=2.84, glazing_shgc=0.23, vt_shgc_ratio=1.4)
    ok = lambda zone, **c: bool(eebc.check(frame(**{**good, **c}), zone)["ok_prescriptive"][0])  # noqa: E731
    assert ok("warm-humid") and not ok("warm-dry") and not ok("mixed") and not ok("upland")
    assert ok("upland", glazing_u=2.39) and ok("mixed", glazing_shgc=0.22)
    for c in (dict(wall_u_value=3.26), dict(roof_u_value=1.31), dict(wwr_east=0.45), dict(glazing_u=2.9), dict(vt_shgc_ratio=1.2)):
        assert not ok("warm-humid", **c), c
    raises(ValueError, lambda: ok("highland"))


def check_overhang_multiplier_not_for_north():
    h = 4 * np.sqrt(0.4)
    deep = {f"overhang_depth_{s}": 0.35 * h for s in "nesw"}
    s = eebc.shaded_shgc(frame(**deep))[0] / 0.435
    assert np.allclose(s, [1.0, 0.74, 0.74, 0.74]), s
    on_edge = eebc.shaded_shgc(frame(overhang_depth_e=0.1 * h, overhang_depth_s=0.1001 * h, overhang_depth_w=1.5))[0] / 0.435
    assert np.allclose(on_edge, [1, 1.0, 0.91, 0.61]), on_edge
    turned = eebc.shaded_shgc(frame(**deep, orientation=90.0))[0] / 0.435       # west facade now faces north
    assert np.allclose(turned, [0.74, 0.74, 0.74, 1.0]), turned


def check_zones_and_reference_office_agree_with_catalogue():
    assert [eebc.station_zone(k) for k in ("colombo", "jaffna", "kandy", "nuwara_eliya")] == ["warm-humid", "warm-dry", "mixed", "upland"]
    b = Settings.load().catalogue["baselines"]["code_minimum"]
    for zone, (u, shgc) in eebc.GLASS_LIMITS.items():
        assert b["glazing"][zone.replace("-", "_")] == {"glazing_u": u, "glazing_shgc": shgc}, zone
    assert (b["wall_u_value"], b["roof_u_value"], b["roof_solar_absorptance"]) == (eebc.WALL_U_MAX, eebc.ROOF_U_MAX, eebc.ROOF_ABSORPTANCE_MAX)


def check_problem_uses_these_rules():
    p = problem()
    e = p.evaluate(candidates(p, 400))
    want = [H.obeys_main(d) for d in e.designs.to_dict("records")]
    assert ((e.violation == 0) == want).all() and 0 < sum(want) < 400
    assert Surrogate.TARGETS[0] == "cooling_total_kwh_m2"


if __name__ == "__main__":
    run("BUILDING CODE", [check_ettv_hand_numbers, check_ettv_overhang_uses_window_height_of_the_model,
                          check_ettv_matches_separate_calculation, check_shading_tables_plausible,
                          check_facade_areas_match_the_generator, check_each_main_rule_bites, check_prescriptive_path,
                          check_overhang_multiplier_not_for_north, check_zones_and_reference_office_agree_with_catalogue,
                          check_problem_uses_these_rules])
