"""
test_constructions.py - Invariance and physical-correctness checks for
the constructions module (generator v2, Study 2).

Tests cover:
  1. Target wall and roof U-values (incl. standard films) are met exactly
  2. Wall mass-layer heat capacity matches wall_thermal_mass exactly
     (also when the conductivity is solved: high-U heavy walls, item b)
  3. Solar absorptance sits on the OUTER layer of wall and roof (item a)
  4. Ground slab is the fixed uninsulated F-factor (item g)
  5. Every layer reference exists; thicknesses positive and plausible
  6. Build mode: insulation when needed, solved conductivity otherwise,
     conductivity within physical limits, continuous at the switch
  7. Feasibility: all corners of the draft range build; the largest
     feasible U is reported and enforced
  8. Bad inputs (and Study 1 keyword arguments) are rejected
  9. get_construction_for_surface() mapping, mirrored interzone slab

Run:
    python idf_generator/construction/test_constructions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repository root on sys.path, so the idf_generator package imports
# correctly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import idf_generator.construction.constructions as C

TOLERANCE = 1e-9


# ---------- Parameter grid ----------
# (wall_u, roof_u, wall_mass, wall_absorptance, roof_absorptance)
# Corners and interior of the draft Study 2 ranges
# (wall U 0.3-3.5, roof U 0.3-4.0, mass 50-400, absorptance 0.2-0.9).
TEST_CASES = [
    (0.3, 0.3, 50.0, 0.2, 0.2),     # well insulated, light
    (0.3, 0.3, 400.0, 0.9, 0.9),    # well insulated, heavy
    (3.5, 4.0, 50.0, 0.2, 0.9),     # uninsulated, light
    (3.5, 4.0, 400.0, 0.9, 0.2),    # uninsulated, heavy -> solved conductivity
    (3.39, 1.3, 306.0, 0.6, 0.45),  # EEBC App. 4 single brick wall; EEBC roof limit
    (2.47, 3.0, 300.0, 0.5, 0.7),   # EEBC App. 4 double brick wall
    (1.0, 2.0, 200.0, 0.4, 0.3),    # mid-range
]


def _build(case):
    wu, ru, wm, wa, ra = case
    return C.build_constructions(
        wall_u_value=wu,
        roof_u_value=ru,
        wall_thermal_mass=wm,
        wall_solar_absorptance=wa,
        roof_solar_absorptance=ra,
    )


def _expect_value_error(fn, contains: str = ""):
    try:
        fn()
    except ValueError as e:
        assert contains in str(e), f"message {str(e)!r} lacks {contains!r}"
        return
    raise AssertionError("Expected ValueError")


# ---------- U-value, mass, absorptance ----------

def check_wall_u_value(case):
    cs = _build(case)
    u = cs.assembly_u_value("ExteriorWall")
    assert abs(u - case[0]) < TOLERANCE * case[0], f"wall U {u:.6f}, target {case[0]}"


def check_roof_u_value(case):
    cs = _build(case)
    u = cs.assembly_u_value("Roof")
    assert abs(u - case[1]) < TOLERANCE * case[1], f"roof U {u:.6f}, target {case[1]}"


def check_wall_mass_layer_heat_capacity(case):
    cs = _build(case)
    hc = cs.material_by_name("WallMassLayer").heat_capacity
    assert abs(hc - case[2]) < 1e-9 * case[2], f"mass layer {hc:.4f}, target {case[2]}"


def check_whole_wall_heat_capacity_is_mass_plus_plasters(case):
    """Plasters add a fixed ~42 kJ/m2K; insulation adds < 5 kJ/m2K (U 0.3: ~125 mm, ~3.7)."""
    cs = _build(case)
    extra = cs.total_heat_capacity("ExteriorWall") - case[2]
    plasters = (C.EXTERIOR_PLASTER_THICKNESS + C.INTERIOR_PLASTER_THICKNESS) \
        * C.PLASTER_DENSITY * C.PLASTER_CP / 1000.0
    assert plasters - 1e-9 <= extra < plasters + 5.0, (extra, plasters)


def check_absorptance_on_outer_layers(case):
    cs = _build(case)
    wall_outer = cs.material_by_name(cs.construction_by_name("ExteriorWall").layers[0])
    roof_outer = cs.material_by_name(cs.construction_by_name("Roof").layers[0])
    assert wall_outer.name == "ExteriorPlaster" and roof_outer.name == "RoofScreed"
    assert wall_outer.solar_absorptance == case[3] == wall_outer.visible_absorptance
    assert roof_outer.solar_absorptance == case[4] == roof_outer.visible_absorptance
    # inner faces keep the fixed interior finish
    inner = cs.material_by_name(cs.construction_by_name("ExteriorWall").layers[-1])
    assert inner.solar_absorptance == 0.7


def check_slab_fixed_uninsulated(case):
    cs = _build(case)
    assert abs(cs.ground_floor_ffactor - 0.73 * 1.730735) < 1e-12, cs.ground_floor_ffactor


# ---------- Build mode (item b) ----------

def check_build_mode_and_conductivity(case):
    """Insulation layer present <=> mode 'insulated'; solved k within physical limits."""
    cs = _build(case)
    for con, mass_name, ins_name, mode, k_nom in (
            ("ExteriorWall", "WallMassLayer", "WallInsulation", cs.wall_build_mode,
             C.WALL_MASS_K_NOMINAL),
            ("Roof", "RoofSlab", "RoofInsulation", cs.roof_build_mode, C.ROOF_SLAB_K_NOMINAL)):
        layers = cs.construction_by_name(con).layers
        k = cs.material_by_name(mass_name).conductivity
        if mode == "insulated":
            assert ins_name in layers and len(layers) == 4, layers
            assert k == k_nom, k
            assert cs.material_by_name(ins_name).r_value >= C.MIN_INSULATION_R - 1e-12
        else:
            assert mode == "solved_conductivity", mode
            assert ins_name not in layers and len(layers) == 3, layers
            assert 0.5 < k <= C.MASS_K_MAX, f"{mass_name} k={k}"


def check_heavy_uninsulated_wall_is_solved():
    """The case Study 1 refused: 200 mm-class wall, U 3.5, mass 400."""
    cs = _build((3.5, 1.0, 400.0, 0.5, 0.5))
    assert cs.wall_build_mode == "solved_conductivity"
    assert 2.0 < cs.material_by_name("WallMassLayer").conductivity < 2.3


def check_brick_wall_plausible_conductivity():
    """EEBC App. 4 single brick wall (U 3.39) at ~225 mm brick mass -> k near brick/block values."""
    cs = _build((3.39, 1.0, 306.0, 0.5, 0.5))
    k = cs.material_by_name("WallMassLayer").conductivity
    assert 1.3 < k < 1.8, k


def check_continuous_at_mode_switch():
    """Just either side of the insulation threshold the wall is practically identical."""
    mass = 200.0
    t = C.wall_mass_thickness(mass)
    r_pl = (C.EXTERIOR_PLASTER_THICKNESS + C.INTERIOR_PLASTER_THICKNESS) / C.PLASTER_K
    r_switch = r_pl + t / C.WALL_MASS_K_NOMINAL + C.MIN_INSULATION_R
    u_switch = 1.0 / (C.FILM_R_WALL + r_switch)
    below = _build((u_switch * (1 - 1e-6), 1.0, mass, 0.5, 0.5))
    above = _build((u_switch * (1 + 1e-6), 1.0, mass, 0.5, 0.5))
    assert below.wall_build_mode == "insulated" and above.wall_build_mode == "solved_conductivity"
    r_b, r_a = below.total_r_value("ExteriorWall"), above.total_r_value("ExteriorWall")
    assert abs(r_b - r_a) < 1e-5, (r_b, r_a)
    # At the switch the last 0.01 m2K/W of insulation moves into the mass layer, so k
    # steps down ~11 % while total R, U and mass stay exact (thermally negligible).
    k = above.material_by_name("WallMassLayer").conductivity
    assert 0.85 * C.WALL_MASS_K_NOMINAL < k < C.WALL_MASS_K_NOMINAL, k


# ---------- Feasibility (input to Phase 1T range decisions) ----------

def check_draft_wall_range_corners_feasible():
    for u in (0.3, 3.5):
        for m in (50.0, 400.0):
            _build((u, 1.0, m, 0.5, 0.5))
    assert C.max_wall_u_value(400.0) > 3.5, C.max_wall_u_value(400.0)


def check_max_wall_u_enforced():
    for m in (50.0, 200.0, 400.0):
        u_max = C.max_wall_u_value(m)
        cs = _build((u_max * 0.999, 1.0, m, 0.5, 0.5))
        assert cs.material_by_name("WallMassLayer").conductivity <= C.MASS_K_MAX
        _expect_value_error(lambda: _build((u_max * 1.01, 1.0, m, 0.5, 0.5)),
                            "largest feasible U")


def check_max_roof_u_enforced():
    u_max = C.max_roof_u_value()
    assert 4.0 < u_max < 4.5, u_max          # draft spec max 4.5 is not buildable (Phase 1T)
    _build((1.0, u_max * 0.999, 200.0, 0.5, 0.5))
    _expect_value_error(lambda: _build((1.0, u_max * 1.01, 200.0, 0.5, 0.5)),
                        "largest feasible U")


def check_film_values_ashrae():
    assert abs(C.FILM_R_EXTERIOR - 0.0299) < 1e-4
    assert abs(C.FILM_R_INTERIOR_WALL - 0.1198) < 1e-4
    assert abs(C.FILM_R_INTERIOR_ROOF - 0.1074) < 1e-4


# ---------- Structural tests ----------

def check_all_layers_in_materials_list(case):
    cs = _build(case)
    material_names = {m.name for m in cs.materials}
    for con in cs.constructions:
        for layer_name in con.layers:
            assert layer_name in material_names, \
                f"Construction {con.name!r} references unknown material {layer_name!r}"


def check_every_material_used(case):
    """No orphan Material objects (EnergyPlus warns on unused materials)."""
    cs = _build(case)
    used = {layer for con in cs.constructions for layer in con.layers}
    assert {m.name for m in cs.materials} == used, \
        {m.name for m in cs.materials} ^ used


def check_no_duplicate_names(case):
    cs = _build(case)
    mats = [m.name for m in cs.materials]
    cons = [c.name for c in cs.constructions]
    assert len(mats) == len(set(mats)), mats
    assert len(cons) == len(set(cons)), cons


def check_all_named_refs_exist(case):
    cs = _build(case)
    for ref in (cs.exterior_wall, cs.interior_wall, cs.roof,
                cs.interior_ceiling_floor, cs.interior_ceiling):
        cs.construction_by_name(ref)  # raises if missing


def check_layer_thicknesses_reasonable(case):
    """Positive and plausible: 0.1 mm .. 0.5 m."""
    cs = _build(case)
    for m in cs.materials:
        assert 1e-4 <= m.thickness <= 0.5, \
            f"Material {m.name!r} thickness {m.thickness*1000:.2f} mm is out of range"


def check_construction_set_names(case):
    cs = _build(case)
    assert {c.name for c in cs.constructions} == {
        "ExteriorWall", "InteriorWall", "Roof",
        "InteriorCeilingFloor", "InteriorCeilingFloorReversed"}


# ---------- Bad-input tests ----------

def check_rejects_bad_u_values():
    _expect_value_error(lambda: _build((-1.0, 1.0, 100.0, 0.5, 0.5)))
    _expect_value_error(lambda: _build((1.0, 0.0, 100.0, 0.5, 0.5)))
    _expect_value_error(lambda: _build((7.0, 1.0, 100.0, 0.5, 0.5)), "film-only")   # 1/U < films


def check_rejects_zero_mass():
    _expect_value_error(lambda: _build((1.0, 1.0, 0.0, 0.5, 0.5)))


def check_rejects_bad_absorptance():
    for bad in (0.0, 0.01, 0.99, 1.0, -0.2):
        _expect_value_error(lambda: _build((1.0, 1.0, 100.0, bad, 0.5)), "wall_solar_absorptance")
        _expect_value_error(lambda: _build((1.0, 1.0, 100.0, 0.5, bad)), "roof_solar_absorptance")


def check_rejects_study1_keywords():
    try:
        C.build_constructions(wall_r_value=4.0, roof_r_value=4.0,
                              floor_r_value=2.0, wall_thermal_mass=100.0)
        raise AssertionError("Expected TypeError for Study 1 keyword arguments")
    except TypeError:
        pass


# ---------- Surface-mapping tests ----------

def check_surface_mapping():
    cs = _build(TEST_CASES[-1])
    assert C.get_construction_for_surface("Wall", "Outdoors", cs) == "ExteriorWall"
    assert C.get_construction_for_surface("Wall", "Surface", cs) == "InteriorWall"
    assert C.get_construction_for_surface("Roof", "Outdoors", cs) == "Roof"
    assert C.get_construction_for_surface("Ceiling", "Surface", cs) == "InteriorCeilingFloorReversed"
    assert C.get_construction_for_surface("Floor", "Surface", cs) == "InteriorCeilingFloor"


def check_interzone_ceiling_mirrors_floor():
    """EnergyPlus requires the two sides of a floor/ceiling slab to be mirrored."""
    cs = _build(TEST_CASES[-1])
    floor = cs.construction_by_name(cs.interior_ceiling_floor)
    ceiling = cs.construction_by_name(cs.interior_ceiling)
    assert tuple(ceiling.layers) == tuple(reversed(floor.layers))


def check_get_construction_ground_floor():
    """Ground floors are per-zone F-factor constructions, not a shared name."""
    cs = _build(TEST_CASES[-1])
    for bc in ("Ground", "GroundFCfactorMethod"):
        _expect_value_error(lambda: C.get_construction_for_surface("Floor", bc, cs))
    assert C.ground_floor_construction_name("Zone_F0_Core") == "GroundFloor_Zone_F0_Core"


def check_get_construction_unknown_combo_rejected():
    cs = _build(TEST_CASES[-1])
    _expect_value_error(lambda: C.get_construction_for_surface("Wall", "Ground", cs))


def check_assembly_u_only_for_envelope():
    cs = _build(TEST_CASES[-1])
    try:
        cs.assembly_u_value("InteriorWall")
        raise AssertionError("Expected KeyError")
    except KeyError:
        pass


# ---------- Runner ----------

ALL_CHECKS = [
    check_wall_u_value,
    check_roof_u_value,
    check_wall_mass_layer_heat_capacity,
    check_whole_wall_heat_capacity_is_mass_plus_plasters,
    check_absorptance_on_outer_layers,
    check_slab_fixed_uninsulated,
    check_build_mode_and_conductivity,
    check_all_layers_in_materials_list,
    check_every_material_used,
    check_no_duplicate_names,
    check_all_named_refs_exist,
    check_layer_thicknesses_reasonable,
    check_construction_set_names,
]

NO_ARG_CHECKS = [
    check_heavy_uninsulated_wall_is_solved,
    check_brick_wall_plausible_conductivity,
    check_continuous_at_mode_switch,
    check_draft_wall_range_corners_feasible,
    check_max_wall_u_enforced,
    check_max_roof_u_enforced,
    check_film_values_ashrae,
    check_rejects_bad_u_values,
    check_rejects_zero_mass,
    check_rejects_bad_absorptance,
    check_rejects_study1_keywords,
    check_surface_mapping,
    check_interzone_ceiling_mirrors_floor,
    check_get_construction_ground_floor,
    check_get_construction_unknown_combo_rejected,
    check_assembly_u_only_for_envelope,
]


def main():
    total = failed = 0
    for case in TEST_CASES:
        print("=" * 72)
        print(f"CASE wall U={case[0]}, roof U={case[1]}, mass={case[2]}, "
              f"abs wall/roof={case[3]}/{case[4]}")
        print("-" * 72)
        for chk in ALL_CHECKS:
            total += 1
            try:
                chk(case)
                print(f"  PASS  {chk.__name__}")
            except Exception as e:          # noqa: BLE001 - report every failure
                failed += 1
                print(f"  FAIL  {chk.__name__}: {type(e).__name__}: {e}")

    print("\n" + "=" * 72)
    print("BUILD-MODE, FEASIBILITY, BAD-INPUT & MAPPING TESTS")
    print("=" * 72)
    for chk in NO_ARG_CHECKS:
        total += 1
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except Exception as e:              # noqa: BLE001
            failed += 1
            print(f"  FAIL  {chk.__name__}: {type(e).__name__}: {e}")

    print("\n" + "=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
