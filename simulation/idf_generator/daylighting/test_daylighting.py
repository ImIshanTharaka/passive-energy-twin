"""
test_daylighting.py - Checks for the daylighting module (generator v2, item d).

Tests cover:
  1. One sensor + one continuous-dimming control per PERIMETER zone on every
     floor; none in core zones
  2. Every sensor lies strictly inside its own zone's footprint, at half the
     perimeter depth from the facade, at work-plane height above that floor
     and below the ceiling
  3. Set-point, minimum power/light fractions and height come from
     config/operation.yaml; each control covers all lights of its zone
  4. Names unique; every control references a sensor in the same zone
  5. Bad role rejected

Run:
    python idf_generator/daylighting/test_daylighting.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import idf_generator.daylighting.daylighting as D
import idf_generator.geometry.geometry as G
from idf_generator.operation.operation import default_operation

TOL = 1e-9

GEOM_CASES = [
    (500.0, 1.0, 1, 3.0),       # small square, one storey
    (5000.0, 3.0, 5, 4.5),      # long, tall
    (1600.0, 1.5, 2, 3.5),      # smoke-run design
]


def _build(case):
    geom = G.build_geometry(*case)
    return geom, D.build_daylighting(geom, default_operation())


def _inside(pt, poly) -> bool:
    """Strictly inside a convex CCW polygon (all cross products > 0)."""
    x, y = pt
    n = len(poly)
    for i in range(n):
        (x1, y1, _), (x2, y2, _) = poly[i], poly[(i + 1) % n]
        if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 1e-9:
            return False
    return True


def check_one_control_per_perimeter_zone(case):
    geom, dl = _build(case)
    perim = {z.name for z in geom.zones if z.role != "Core"}
    assert {c.zone_name for c in dl.controls} == perim
    assert {p.zone_name for p in dl.reference_points} == perim
    assert len(dl.controls) == len(dl.reference_points) == 4 * case[2]
    assert not any(z.role == "Core" and z.name in {c.zone_name for c in dl.controls}
                   for z in geom.zones)


def check_sensor_inside_own_zone(case):
    geom, dl = _build(case)
    zones = {z.name: z for z in geom.zones}
    for p in dl.reference_points:
        assert _inside((p.x, p.y), zones[p.zone_name].footprint), (p.name, p.x, p.y)
        # and not inside any other zone of the same floor
        z0 = zones[p.zone_name]
        for z in geom.zones:
            if z.floor_index == z0.floor_index and z.name != z0.name:
                assert not _inside((p.x, p.y), z.footprint), (p.name, z.name)


def check_sensor_depth_from_config(case):
    geom, dl = _build(case)
    zones = {z.name: z for z in geom.zones}
    L, W, d = geom.length, geom.width, geom.perim_depth
    f = default_operation().daylight_sensor_depth_fraction
    for p in dl.reference_points:
        role = zones[p.zone_name].role
        dist = {"South": p.y, "North": W - p.y, "West": p.x, "East": L - p.x}[role]
        assert abs(dist - f * d) < TOL, (p.name, dist)


def check_back_of_zone_sensor_still_inside(case):
    """The deepest allowed sensor (fraction 0.95) is still inside its own zone."""
    geom = G.build_geometry(*case)
    zones = {z.name: z for z in geom.zones}
    for z in geom.zones:
        if z.role == "Core":
            continue
        x, y = D.sensor_xy(z.role, geom.length, geom.width, geom.perim_depth, 0.95)
        assert _inside((x, y), zones[z.name].footprint), (z.name, x, y)


def check_glare_view_towards_window(case):
    geom, dl = _build(case)
    roles = {z.name: z.role for z in geom.zones}
    for c in dl.controls:
        assert c.glare_azimuth_deg == D.GLARE_AZIMUTH[roles[c.zone_name]], c.name


def check_sensor_height(case):
    geom, dl = _build(case)
    op = default_operation()
    zones = {z.name: z for z in geom.zones}
    for p in dl.reference_points:
        z_floor = zones[p.zone_name].footprint[0][2]
        assert abs(p.z - (z_floor + op.daylight_height_m)) < TOL, (p.name, p.z)
        assert p.z < z_floor + geom.floor_height


def check_settings_from_config(case):
    _, dl = _build(case)
    op = default_operation()
    for c in dl.controls:
        assert c.illuminance_setpoint == op.daylight_lux == 500.0
        assert c.minimum_input_power_fraction == op.daylight_min_power_fraction == 0.3
        assert c.minimum_light_output_fraction == op.daylight_min_light_fraction == 0.2
        assert c.control_type == "Continuous" and c.method == "SplitFlux"
        assert c.fraction_controlled == 1.0


def check_names_and_references(case):
    _, dl = _build(case)
    pts = {p.name: p for p in dl.reference_points}
    assert len(pts) == len(dl.reference_points)
    assert len({c.name for c in dl.controls}) == len(dl.controls)
    for c in dl.controls:
        assert pts[c.reference_point_name].zone_name == c.zone_name, c.name


def check_switch_off_gives_no_controls():
    import dataclasses
    geom = G.build_geometry(*GEOM_CASES[0])
    off = dataclasses.replace(default_operation(), daylight_enabled=False)
    dl = D.build_daylighting(geom, off)
    assert dl.controls == () and dl.reference_points == ()


def check_rejects_core_role_and_bad_depth():
    for args in (("Core", 50.0, 30.0, 4.57), ("South", 50.0, 30.0, 4.57, 1.0),
                 ("South", 50.0, 30.0, 4.57, 0.0)):
        try:
            D.sensor_xy(*args)
            raise AssertionError(f"Expected ValueError for {args}")
        except ValueError:
            pass


PER_CASE = [
    check_one_control_per_perimeter_zone,
    check_sensor_inside_own_zone,
    check_sensor_depth_from_config,
    check_back_of_zone_sensor_still_inside,
    check_glare_view_towards_window,
    check_sensor_height,
    check_settings_from_config,
    check_names_and_references,
]
NO_CASE = [check_rejects_core_role_and_bad_depth, check_switch_off_gives_no_controls]


def main():
    total = failed = 0
    print("=" * 72)
    print("DAYLIGHTING MODULE")
    print("=" * 72)
    for case in GEOM_CASES:
        print(f"\nCase: area={case[0]:.0f}, AR={case[1]}, floors={case[2]}, h={case[3]}")
        for chk in PER_CASE:
            total += 1
            try:
                chk(case)
                print(f"  PASS  {chk.__name__}")
            except Exception as e:          # noqa: BLE001
                failed += 1
                print(f"  FAIL  {chk.__name__}: {type(e).__name__}: {e}")
    print()
    for chk in NO_CASE:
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
