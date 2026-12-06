"""
test_operation.py - Checks for config/operation.yaml and its loader (generator v2).

Tests cover:
  1. The shipped file loads and holds the agreed decisions
     (25/20 C, 65 % RH, AC off outside 08:00-17:30, Saturday half-day, 500 lux)
  2. ac_window() and profile() honour saturday_mode
  3. Every rule that could silently change results is rejected with a
     clear message: unquoted YAML off, heating >= cooling, bad times,
     non-increasing times, missing 24:00, fractions outside [0, 1],
     people outside the AC hours, unknown modes, schema version, missing keys
  4. The file hash is reported (identifies the operating assumptions per run)

Run:
    python idf_generator/operation/test_operation.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

import idf_generator.operation.operation as OP

RAW = yaml.safe_load(OP.DEFAULT_PATH.read_text())


def _load_modified(mutate, text: str | None = None):
    """Write a modified copy of the shipped file and load it."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        if text is not None:
            f.write(text)
        else:
            raw = copy.deepcopy(RAW)
            mutate(raw)
            yaml.safe_dump(raw, f)
        path = f.name
    return OP.load_operation(path)


def _expect_error(mutate=None, contains: str = "", text: str | None = None):
    try:
        _load_modified(mutate, text)
    except OP.OperationConfigError as e:
        assert contains in str(e), f"message {str(e)!r} lacks {contains!r}"
        return
    raise AssertionError("Expected OperationConfigError")


# ---------- Shipped file ----------

def check_default_loads_with_agreed_values():
    op = OP.default_operation()
    assert (op.cooling_c, op.heating_c) == (25.0, 20.0)
    assert op.dehumidify_above_rh == 65.0
    assert op.unoccupied_hvac == "off" and op.saturday_mode == "half_day"
    assert op.ac_hours == {"weekday": ("08:00", "17:30"), "saturday": ("08:00", "13:00")}
    assert op.daylight_lux == 500.0 and op.daylight_height_m == 0.8
    assert op.daylight_sensor_depth_fraction == 0.94 and op.daylight_enabled is True
    assert (op.infiltration_ac_on, op.infiltration_ac_off) == (0.25, 1.0)
    assert len(op.sha256) == 64


def check_profiles_peak_values():
    op = OP.default_operation()
    assert max(v for _, v in op.profile("occupancy", "weekday")) == 0.95
    assert max(v for _, v in op.profile("lighting", "weekday")) == 0.90
    assert max(v for _, v in op.profile("occupancy", "saturday")) == 0.30
    assert op.profile("occupancy", "off_day") == (("24:00", 0.0),)
    assert op.profile("lighting", "off_day") == (("24:00", 0.05),)


def check_ac_window_and_saturday_mode():
    op = OP.default_operation()
    assert op.ac_window("weekday") == (8.0, 17.5)
    assert op.ac_window("saturday") == (8.0, 13.0)
    assert op.ac_window("off_day") is None
    assert op.active_day_types == ("weekday", "saturday", "off_day")
    off = _load_modified(lambda r: r.__setitem__("saturday_mode", "off"))
    assert off.ac_window("saturday") is None
    assert off.profile("occupancy", "saturday") == off.profile("occupancy", "off_day")
    assert off.active_day_types == ("weekday", "off_day")


def check_setback_mode_loads():
    op = _load_modified(lambda r: r.__setitem__("unoccupied_hvac", "setback"))
    assert op.unoccupied_hvac == "setback" and op.setback_cooling_c == 30.0


def check_hash_changes_with_content():
    a = OP.default_operation().sha256
    b = _load_modified(lambda r: r["setpoints"].__setitem__("cooling_c", 24.0)).sha256
    assert a != b


# ---------- Rejections ----------

def check_rejects_unquoted_off():
    text = OP.DEFAULT_PATH.read_text().replace('unoccupied_hvac: "off"', "unoccupied_hvac: off")
    assert "unoccupied_hvac: off" in text
    _expect_error(text=text, contains="quote it")


def check_rejects_heating_not_below_cooling():
    _expect_error(lambda r: r["setpoints"].__setitem__("heating_c", 25.0), "below cooling")


def check_rejects_out_of_range_setpoint():
    _expect_error(lambda r: r["setpoints"].__setitem__("cooling_c", 35.0), "setpoints.cooling_c")


def check_rejects_bad_setback():
    _expect_error(lambda r: r["setback"].__setitem__("cooling_c", 24.0), "setback.cooling_c")


def check_rejects_bad_time_format():
    _expect_error(lambda r: r["ac_hours"].__setitem__("weekday", ["8:00", "17:30"]), "HH:MM")
    _expect_error(lambda r: r["ac_hours"].__setitem__("weekday", ["08:00", "24:30"]), "HH:MM")


def check_rejects_ac_start_after_end():
    _expect_error(lambda r: r["ac_hours"].__setitem__("weekday", ["17:30", "08:00"]), "before end")


def check_rejects_non_increasing_times():
    _expect_error(lambda r: r["lighting"].__setitem__(
        "weekday", [["08:00", 0.05], ["08:00", 0.3], ["24:00", 0.05]]), "not after")


def check_rejects_missing_2400():
    _expect_error(lambda r: r["equipment"].__setitem__(
        "off_day", [["23:00", 0.4]]), "24:00")


def check_rejects_fraction_out_of_range():
    _expect_error(lambda r: r["lighting"].__setitem__(
        "weekday", [["12:00", 1.2], ["24:00", 0.05]]), "fraction")


def check_rejects_people_outside_ac_hours():
    _expect_error(lambda r: r["occupancy"].__setitem__(
        "weekday", [["07:00", 0.0], ["17:00", 0.95], ["24:00", 0.0]]), "outside the AC hours")
    _expect_error(lambda r: r["occupancy"].__setitem__(
        "off_day", [["24:00", 0.1]]), "outside the AC hours")


def check_rejects_unknown_modes():
    _expect_error(lambda r: r.__setitem__("saturday_mode", "full_day"), "saturday_mode")
    _expect_error(lambda r: r.__setitem__("unoccupied_hvac", "standby"), "unoccupied_hvac")


def check_daylighting_switch():
    off = _load_modified(lambda r: r["daylighting"].__setitem__("enabled", False))
    assert off.daylight_enabled is False
    _expect_error(lambda r: r["daylighting"].__setitem__("enabled", "yes"), "daylighting.enabled")


def check_rejects_sensor_outside_zone():
    _expect_error(lambda r: r["daylighting"].__setitem__("sensor_depth_fraction", 1.0),
                  "sensor_depth_fraction")
    _expect_error(lambda r: r["daylighting"].__setitem__("sensor_depth_fraction", 0.0),
                  "sensor_depth_fraction")


def check_rejects_wrong_schema_and_missing_key():
    _expect_error(lambda r: r["metadata"].__setitem__("schema_version", 1), "schema_version")
    _expect_error(lambda r: r.pop("calendar"), "calendar")


# ---------- Calendar (1T-D4) ----------

def check_default_calendar():
    """2026 Poya + mercantile holidays: 18 dates (14 weekdays, 4 Saturdays), start Thursday."""
    import datetime as dt
    cfg = OP.default_operation()
    assert cfg.reference_year == 2026 and cfg.start_weekday == "Thursday"
    days = cfg.holiday_dates
    assert len(days) == 18 and list(days) == sorted(days)
    assert sum(d.weekday() < 5 for d in days) == 14
    assert sum(d.weekday() == 5 for d in days) == 4
    assert dt.date(2026, 4, 14) in days and dt.date(2026, 4, 3) not in days   # New Year in, Good Friday out
    assert cfg.day_type_of(dt.date(2026, 1, 15)) == "off_day"      # Thai Pongal, Thursday
    assert cfg.day_type_of(dt.date(2026, 1, 16)) == "weekday"
    assert cfg.day_type_of(dt.date(2026, 1, 3)) == "off_day"       # Poya on a Saturday
    assert cfg.day_type_of(dt.date(2026, 1, 10)) == "saturday"
    assert cfg.day_type_of(dt.date(2026, 1, 4)) == "off_day"       # Sunday


def _set_holidays(items, year=2026):
    return lambda r: r.__setitem__("calendar", {"reference_year": year, "holidays": items})


def check_rejects_bad_holidays():
    _expect_error(_set_holidays([{"date": "2025-12-25", "name": "x"}]), "not in the reference year")
    _expect_error(_set_holidays([{"date": "2026-02-01", "name": "Navam Poya"}]), "Sunday")
    _expect_error(_set_holidays([{"date": "2026-01-15", "name": "a"},
                                 {"date": "2026-01-15", "name": "b"}]), "listed twice")
    _expect_error(_set_holidays([{"date": "2026-02-04", "name": "a"},
                                 {"date": "2026-01-15", "name": "b"}]), "date order")
    _expect_error(_set_holidays([{"date": "2026-13-01", "name": "x"}]), "YYYY-MM-DD")
    _expect_error(_set_holidays([{"date": "2026-01-15"}]), "exactly date and name")
    _expect_error(_set_holidays([{"date": "2026-01-15", "name": " "}]), "name")
    _expect_error(_set_holidays([], year=2024), "leap year")
    _expect_error(_set_holidays([], year="2026"), "reference_year")
    _expect_error(lambda r: r["calendar"].__setitem__("holidays", None), "must be a list")


def check_empty_holiday_list_allowed():
    cfg = _load_modified(_set_holidays([], year=2023))
    assert cfg.holidays == () and cfg.start_weekday == "Sunday"
    _expect_error(lambda r: r["humidity"].pop("dehumidify_above_rh"), "humidity.dehumidify_above_rh")


ALL_CHECKS = [
    check_default_loads_with_agreed_values,
    check_profiles_peak_values,
    check_ac_window_and_saturday_mode,
    check_setback_mode_loads,
    check_hash_changes_with_content,
    check_rejects_unquoted_off,
    check_rejects_heating_not_below_cooling,
    check_rejects_out_of_range_setpoint,
    check_rejects_bad_setback,
    check_rejects_bad_time_format,
    check_rejects_ac_start_after_end,
    check_rejects_non_increasing_times,
    check_rejects_missing_2400,
    check_rejects_fraction_out_of_range,
    check_rejects_people_outside_ac_hours,
    check_rejects_unknown_modes,
    check_rejects_sensor_outside_zone,
    check_daylighting_switch,
    check_rejects_wrong_schema_and_missing_key,
    check_default_calendar,
    check_rejects_bad_holidays,
    check_empty_holiday_list_allowed,
]


def main():
    failed = 0
    print("=" * 72)
    print("OPERATION CONFIG - LOAD AND VALIDATION TESTS")
    print("=" * 72)
    for chk in ALL_CHECKS:
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except Exception as e:          # noqa: BLE001
            failed += 1
            print(f"  FAIL  {chk.__name__}: {type(e).__name__}: {e}")
    total = len(ALL_CHECKS)
    print("\n" + "=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
