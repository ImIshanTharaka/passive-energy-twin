"""
test_internal_loads.py - Invariance checks for the internal_loads module.

Since this module produces fixed (not parameterized) data, tests focus
on STRUCTURAL invariants:
  - All named references resolve to a real schedule
  - All schedules reference a real ScheduleTypeLimits
  - Schedule intervals end at 24:00 (full day coverage)
  - Fraction-type values are in [0, 1]
  - Temperature values are in a physical range
  - Heating setpoint < cooling setpoint at every time
  - The 8 expected schedules and 4 type limits are present
  - No duplicate names
  Study 2 (generator v2, item f) - schedules come from config/operation.yaml:
  - Profiles reproduce the config exactly on every day type
  - AC available only 08:00-17:30 weekdays / 08:00-13:00 Saturday; off Sunday
  - Set-points 25/20 C in AC hours; infiltration 0.25 in AC hours, 1.0 outside
  - No occupants while the AC is unavailable (checked every 15 min)
  - saturday_mode = off and unoccupied_hvac = setback switch the schedules

Run:
    python tests/test_internal_loads.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repository root on sys.path, so the idf_generator package imports
# correctly from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
import tempfile

import yaml

import idf_generator.internal_loads.internal_loads as IL
import idf_generator.operation.operation as OP
TOLERANCE = 1e-6


def _time_to_hours(t: str) -> float:
    """Convert 'HH:MM' to a float hour value, e.g. '14:30' -> 14.5."""
    h, m = t.split(":")
    return int(h) + int(m) / 60.0


# ---------- Structural ----------

def check_expected_schedules_present():
    loads = IL.build_internal_loads()
    expected = {
        "OfficeOccupancy", "OfficeLighting", "OfficeEquipment",
        "OfficeActivity", "HeatingSetpoint", "CoolingSetpoint",
        "InfiltrationSchedule", "HVACAvailability",
    }
    actual = {s.name for s in loads.schedules}
    assert actual == expected, \
        f"Expected schedules {expected}, got {actual}"


def check_expected_type_limits_present():
    loads = IL.build_internal_loads()
    expected = {"Fraction", "Temperature", "ActivityLevel", "OnOff"}
    actual = {t.name for t in loads.schedule_type_limits}
    assert actual == expected, \
        f"Expected type limits {expected}, got {actual}"


def check_no_duplicate_schedule_names():
    loads = IL.build_internal_loads()
    names = [s.name for s in loads.schedules]
    assert len(names) == len(set(names)), f"Duplicate schedule names: {names}"


def check_no_duplicate_type_limits_names():
    loads = IL.build_internal_loads()
    names = [t.name for t in loads.schedule_type_limits]
    assert len(names) == len(set(names)), f"Duplicate type limit names: {names}"


def check_all_named_refs_resolve():
    loads = IL.build_internal_loads()
    refs = [
        loads.occupancy_schedule_name,
        loads.lighting_schedule_name,
        loads.equipment_schedule_name,
        loads.activity_schedule_name,
        loads.heating_setpoint_schedule_name,
        loads.cooling_setpoint_schedule_name,
        loads.infiltration_schedule_name,
        loads.hvac_availability_schedule_name,
    ]
    for r in refs:
        loads.schedule_by_name(r)  # raises if missing


def check_all_schedules_reference_valid_type_limits():
    loads = IL.build_internal_loads()
    tl_names = {t.name for t in loads.schedule_type_limits}
    for s in loads.schedules:
        assert s.schedule_type_limits in tl_names, \
            f"Schedule {s.name!r} references unknown type limits {s.schedule_type_limits!r}"


# ---------- Schedule format ----------

def check_intervals_end_at_24():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        for dp in s.day_patterns:
            assert dp.intervals, f"{s.name}: empty day pattern"
            last = dp.intervals[-1]
            assert last.until_time == "24:00", \
                f"{s.name}: last interval ends at {last.until_time}, expected 24:00"


def check_intervals_monotonic():
    """Until times must be strictly increasing within a day pattern."""
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        for dp in s.day_patterns:
            prev_h = 0.0
            for iv in dp.intervals:
                h = _time_to_hours(iv.until_time)
                assert h > prev_h, \
                    f"{s.name}: time {iv.until_time} not after previous {prev_h}"
                prev_h = h


def check_day_types_nonempty():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        for dp in s.day_patterns:
            assert len(dp.day_types) > 0, \
                f"{s.name}: day pattern with no day_types"


# ---------- Value ranges ----------

def check_fraction_values_in_range():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        if s.schedule_type_limits != "Fraction":
            continue
        for dp in s.day_patterns:
            for iv in dp.intervals:
                assert 0.0 <= iv.value <= 1.0, \
                    f"{s.name} value {iv.value} outside [0, 1]"


def check_temperature_values_reasonable():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        if s.schedule_type_limits != "Temperature":
            continue
        for dp in s.day_patterns:
            for iv in dp.intervals:
                assert 10.0 <= iv.value <= 35.0, \
                    f"{s.name} value {iv.value} unreasonable (expected 10..35 C)"


def check_onoff_values_binary():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        if s.schedule_type_limits != "OnOff":
            continue
        for dp in s.day_patterns:
            for iv in dp.intervals:
                assert iv.value in (0.0, 1.0), \
                    f"{s.name} OnOff value {iv.value} not 0 or 1"


def check_activity_level_positive():
    loads = IL.build_internal_loads()
    for s in loads.schedules:
        if s.schedule_type_limits != "ActivityLevel":
            continue
        for dp in s.day_patterns:
            for iv in dp.intervals:
                assert iv.value > 0, \
                    f"{s.name} activity value {iv.value} not positive"


# ---------- Setpoint consistency ----------

def check_heating_below_cooling():
    """Heating set-point below cooling at every quarter hour of every day type."""
    loads = IL.build_internal_loads()
    h = loads.schedule_by_name(loads.heating_setpoint_schedule_name)
    c = loads.schedule_by_name(loads.cooling_setpoint_schedule_name)
    for dt in ("Weekdays", "Saturday", "AllOtherDays"):
        for q in range(96):
            hr = q / 4
            assert IL.schedule_value_at(h, dt, hr) < IL.schedule_value_at(c, dt, hr), (dt, hr)


def check_setpoints_from_config():
    """25/20 C during AC hours, setback values outside (Study 2, EEBC s6.3.2.2)."""
    loads = IL.build_internal_loads()
    op = loads.operation
    h = loads.schedule_by_name(loads.heating_setpoint_schedule_name)
    c = loads.schedule_by_name(loads.cooling_setpoint_schedule_name)
    assert IL.schedule_value_at(c, "Weekdays", 10.0) == op.cooling_c == 25.0
    assert IL.schedule_value_at(h, "Weekdays", 10.0) == op.heating_c == 20.0
    assert IL.schedule_value_at(c, "Weekdays", 20.0) == op.setback_cooling_c
    assert IL.schedule_value_at(h, "AllOtherDays", 10.0) == op.setback_heating_c
    assert IL.COOLING_SETPOINT_OCCUPIED == 25.0 and IL.HEATING_SETPOINT_OCCUPIED == 20.0


def _avail(loads, dt, hr):
    return IL.schedule_value_at(loads.schedule_by_name(loads.hvac_availability_schedule_name), dt, hr)


def check_ac_available_only_in_office_hours():
    loads = IL.build_internal_loads()
    for hr, exp in ((7.75, 0.0), (8.0, 1.0), (12.0, 1.0), (17.25, 1.0), (17.5, 0.0), (23.0, 0.0)):
        assert _avail(loads, "Weekdays", hr) == exp, ("Weekdays", hr)
    for hr, exp in ((7.9, 0.0), (8.0, 1.0), (12.9, 1.0), (13.0, 0.0)):
        assert _avail(loads, "Saturday", hr) == exp, ("Saturday", hr)
    assert all(_avail(loads, "AllOtherDays", q / 4) == 0.0 for q in range(96))
    for dt in ("SummerDesignDay", "WinterDesignDay"):
        assert _avail(loads, dt, 10.0) == 1.0 and _avail(loads, dt, 20.0) == 0.0


def check_infiltration_follows_ac():
    loads = IL.build_internal_loads()
    inf = loads.schedule_by_name(loads.infiltration_schedule_name)
    for dt in ("Weekdays", "Saturday", "AllOtherDays"):
        for q in range(96):
            on = _avail(loads, dt, q / 4) == 1.0
            assert IL.schedule_value_at(inf, dt, q / 4) == (0.25 if on else 1.0), (dt, q / 4)


def check_no_people_without_ac():
    loads = IL.build_internal_loads()
    occ = loads.schedule_by_name(loads.occupancy_schedule_name)
    for dt in ("Weekdays", "Saturday", "AllOtherDays"):
        for q in range(96):
            if IL.schedule_value_at(occ, dt, q / 4) > 0:
                assert _avail(loads, dt, q / 4) == 1.0, (dt, q / 4)


def check_profiles_match_config():
    loads = IL.build_internal_loads()
    op = loads.operation
    for sched_name, prof in (("OfficeOccupancy", "occupancy"), ("OfficeLighting", "lighting"),
                             ("OfficeEquipment", "equipment")):
        spec = loads.schedule_by_name(sched_name)
        for dt, eplus in IL.EPLUS_DAY_TYPES.items():
            dp = next(d for d in spec.day_patterns if d.day_types == eplus)
            assert tuple((iv.until_time, iv.value) for iv in dp.intervals) == op.profile(prof, dt), \
                (sched_name, dt)


def check_weekday_people_hours():
    """Equivalent full-occupancy hours: weekday ~7.7 h (08:30-17:00 at 0.95, lunch 0.5)."""
    loads = IL.build_internal_loads()
    occ = loads.schedule_by_name(loads.occupancy_schedule_name)
    eflh = sum(IL.schedule_value_at(occ, "Weekdays", q / 4) for q in range(96)) / 4
    assert 7.0 < eflh < 8.0, eflh


def _with(mutate):
    raw = yaml.safe_load(OP.DEFAULT_PATH.read_text())
    mutate(raw)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(raw, f)
    return IL.build_internal_loads(OP.load_operation(f.name))


def check_saturday_off_mode():
    loads = _with(lambda r: r.__setitem__("saturday_mode", "off"))
    for s in loads.schedules:
        assert not any("Saturday" in dp.day_types for dp in s.day_patterns), s.name
    assert _avail(loads, "Saturday", 10.0) == 0.0          # falls to AllOtherDays
    occ = loads.schedule_by_name(loads.occupancy_schedule_name)
    assert IL.schedule_value_at(occ, "Saturday", 10.0) == 0.0


def check_setback_mode_always_available():
    loads = _with(lambda r: r.__setitem__("unoccupied_hvac", "setback"))
    for dt in ("Weekdays", "Saturday", "AllOtherDays"):
        assert all(_avail(loads, dt, q / 4) == 1.0 for q in range(96)), dt
    c = loads.schedule_by_name(loads.cooling_setpoint_schedule_name)
    assert IL.schedule_value_at(c, "Weekdays", 22.0) == 30.0
    assert IL.schedule_value_at(c, "Weekdays", 10.0) == 25.0


# ---------- Density values ----------

def check_density_values_positive():
    loads = IL.build_internal_loads()
    assert loads.occupant_density > 0
    assert loads.lighting_power_density > 0
    assert loads.equipment_power_density > 0
    assert loads.activity_level > 0
    assert loads.oa_per_person > 0
    assert loads.oa_per_area > 0


def check_doe_density_values():
    """Match exactly the documented DOE Medium Office values."""
    loads = IL.build_internal_loads()
    assert loads.occupant_density == 0.0538
    assert loads.lighting_power_density == 6.9
    assert loads.equipment_power_density == 6.78
    assert loads.activity_level == 120.0
    assert loads.oa_per_person == 0.0025
    assert loads.oa_per_area == 0.0003


# ---------- Runner ----------

ALL_CHECKS = [
    check_expected_schedules_present,
    check_expected_type_limits_present,
    check_no_duplicate_schedule_names,
    check_no_duplicate_type_limits_names,
    check_all_named_refs_resolve,
    check_all_schedules_reference_valid_type_limits,
    check_intervals_end_at_24,
    check_intervals_monotonic,
    check_day_types_nonempty,
    check_fraction_values_in_range,
    check_temperature_values_reasonable,
    check_onoff_values_binary,
    check_activity_level_positive,
    check_heating_below_cooling,
    check_setpoints_from_config,
    check_ac_available_only_in_office_hours,
    check_infiltration_follows_ac,
    check_no_people_without_ac,
    check_profiles_match_config,
    check_weekday_people_hours,
    check_saturday_off_mode,
    check_setback_mode_always_available,
    check_density_values_positive,
    check_doe_density_values,
]


def main():
    total = failed = 0
    print("=" * 72)
    print("INTERNAL LOADS MODULE - STRUCTURAL CHECKS")
    print("=" * 72)
    for chk in ALL_CHECKS:
        total += 1
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except Exception as e:          # noqa: BLE001 - report every failure
            failed += 1
            print(f"  FAIL  {chk.__name__}: {type(e).__name__}: {e}")
    print("=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
