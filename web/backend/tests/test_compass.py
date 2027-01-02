"""test_compass.py - directions from 0 to 359 degrees (step 5.2).
Run:  ./venv/bin/python web/backend/tests/test_compass.py"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "optimiser" / "tests"))
from common import raises, run, surrogate                               # noqa: E402

from optimiser.advise import suggest                                    # noqa: E402
from optimiser.assess import assess                                     # noqa: E402
from web.backend.compass import from_model, swap_sides, to_model        # noqa: E402

B = {"floor_area": 1200, "aspect_ratio": 2, "n_floors": 2, "floor_height": 3.5, "wwr_north": 0.2, "wwr_east": 0.3, "wwr_south": 0.5, "wwr_west": 0.6}
D = {"wall": "brick_225", "wall_paint": "white", "roof_insulation": "xps_25", "roof_finish": "cool_high", "glass": "coated_blue_6",
     "overhang_depth_n": 0.1, "overhang_depth_e": 0.4, "overhang_depth_s": 0.7, "overhang_depth_w": 1.2}
POINTS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def ask(angle: float, building=B, design=D) -> dict:
    q, turned = to_model({"building": building, "design": {**design, "orientation": angle}})
    return from_model(assess("galle", q["building"], q["design"], surrogate=surrogate()), turned)


def check_200_is_20_with_sides_swapped():
    """Swapped by hand, without the code under test."""
    b = {**B, "wwr_north": 0.5, "wwr_south": 0.2, "wwr_east": 0.6, "wwr_west": 0.3}
    d = {**D, "overhang_depth_n": 0.7, "overhang_depth_s": 0.1, "overhang_depth_e": 1.2, "overhang_depth_w": 0.4, "orientation": 20}
    by_hand, a = assess("galle", b, d, surrogate=surrogate()), ask(200)
    for k in ("energy", "money", "construction_cost", "savings", "code_check"):
        assert a["design"][k] == by_hand["design"][k], k
    assert a["why"] == by_hand["why"] and a["ranges"] == by_hand["ranges"]


def check_the_user_sees_own_sides_and_direction():
    for angle in (0, 45, 180, 181, 200, 270, 315, 359):
        a = ask(angle)
        d = a["design"]
        assert d["orientation_deg"] == d["inputs"]["orientation"] == a["asked"]["design"]["orientation"] == angle
        assert d["window_ratio"] == {"north": 0.2, "east": 0.3, "south": 0.5, "west": 0.6} and a["asked"]["building"]["wwr_west"] == 0.6
        assert d["overhang_depth_m"] == {"n": 0.1, "e": 0.4, "s": 0.7, "w": 1.2} and d["inputs"]["overhang_depth_w"] == 1.2
        true = {k: POINTS[round((angle + turn) / 45) % 8] for k, turn in zip("nesw", (0, 90, 180, 270), strict=True)}
        assert d["faces"] == true, (angle, d["faces"], true)
        assert a["comparison"]["before"]["inputs"]["orientation"] == angle


def check_small_angles_pass_unchanged():
    q = {"building": B, "design": {**D, "orientation": 180}}
    assert to_model(q) == (q, False) and to_model({"building": B, "locked": None}) == ({"building": B, "locked": None}, False)
    a = {"faces": {"n": "S"}}
    assert from_model(a, False) is a


def check_question_is_not_changed_in_place():
    q = {"building": {**B, "orientation": 300}, "existing": {"overhang_depth_s": 0.5, "glass": "clear_6"}}
    kept = copy.deepcopy(q)
    m, turned = to_model(q)
    assert q == kept and turned and m["building"]["orientation"] == 120 and m["existing"] == {"overhang_depth_n": 0.5, "glass": "clear_6"}
    assert from_model(m, True) == q and swap_sides(swap_sides(q)) == q


def check_suggestions_with_a_fixed_direction():
    """Locks, kept overhangs and ways out carry the user's side names."""
    q, turned = to_model({"building": B, "locked": {"orientation": 250, "overhang_depth_e": 0.9}})
    a = from_model(suggest("galle", q["building"], locked=q["locked"], tries=2000, surrogate=surrogate()), turned)
    for d in [a["recommended"], *a["near_equal"], *a["trade_offs"]]:
        assert d["orientation_deg"] == 250 and d["overhang_depth_m"]["e"] == 0.9 and d["faces"]["e"] == POINTS[round(340 / 45) % 8]
    q, turned = to_model({"building": {**B, "orientation": 250}, "existing": {"overhang_depth_e": 0.9}})
    a = from_model(suggest("galle", q["building"], "retrofit", existing=q["existing"], tries=2000, surrogate=surrogate()), turned)
    assert a["recommended"]["existing_overhangs_kept"] == ["e"] and a["asked"]["existing"] == {"overhang_depth_e": 0.9}
    no_way = from_model({"ways_out": [{"change": "release", "item": "overhang_depth_w"}]}, True)
    assert no_way["ways_out"][0]["item"] == "overhang_depth_e"


def check_no_side_name_is_forgotten():
    """Every key of a full answer that looks like a side is one that the swap knows."""
    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)
    q = {"building": B, "design": {**D, "orientation": 10}}
    sides = {k for a in (ask(10), q, suggest("galle", B, tries=2000, surrogate=surrogate())) for k in keys(a) if re.search(r"(^|_)([nesw]|north|east|south|west)$", k)}
    assert sides and all(swap_sides({k: 1}) != {k: 1} for k in sides), sides


def check_bad_directions_refused():
    for angle in (-1, 360, 720, float("nan"), float("inf"), "north", True):
        raises(ValueError, lambda: to_model({"building": B, "design": {"orientation": angle}}))      # noqa: B023
    raises(ValueError, lambda: to_model({"building": {"orientation": 1}, "locked": {"orientation": 2}}))


if __name__ == "__main__":
    run("COMPASS", [check_200_is_20_with_sides_swapped, check_the_user_sees_own_sides_and_direction, check_small_angles_pass_unchanged,
                    check_question_is_not_changed_in_place, check_suggestions_with_a_fixed_direction, check_no_side_name_is_forgotten,
                    check_bad_directions_refused])
