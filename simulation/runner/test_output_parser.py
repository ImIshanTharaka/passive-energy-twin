"""
test_output_parser.py - Checks for runner/output_parser.py (Study 2, Phase 2T.3).

Uses REAL EnergyPlus 24.1 SQL files made with generator v2 by
runner/make_smoke_runs.py (outputs/smoke_2T3/, mid-range office, 2 floors, 10,000 m2):
    colombo_o000, colombo_o090, nuwara_eliya, colombo_nodl (daylighting off).
Failure cases are made by damaging a temporary COPY (the originals are never
touched - also checked). The peak rule is also tested on synthetic calendars.

Run:  python runner/test_output_parser.py
      (first time:  python runner/make_smoke_runs.py)
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import math
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner import output_parser as O                                  # noqa: E402
from idf_generator.operation import operation as OPM                   # noqa: E402

SMOKE = ROOT / "outputs" / "smoke_2T3"
REAL = SMOKE / "colombo_o000" / "eplusout.sql"
REAL_90 = SMOKE / "colombo_o090" / "eplusout.sql"
REAL_NE = SMOKE / "nuwara_eliya" / "eplusout.sql"
REAL_NODL = SMOKE / "colombo_nodl" / "eplusout.sql"
_TMP = tempfile.TemporaryDirectory()
OP = OPM.default_operation()
PIN_TOL = 0.001                        # relative; Mac and Linux EnergyPlus 24.1.0 builds


def copy(name="x.sql", src: Path = REAL) -> Path:
    p = Path(_TMP.name) / name
    shutil.copy(src, p)
    return p


def damage(sql: str, *params) -> Path:
    p = copy(f"d{abs(hash(sql))}.sql")
    con = sqlite3.connect(p)
    con.execute(sql, params)
    con.commit()
    con.close()
    return p


def expect_error(path: Path, fragment: str, **kw):
    try:
        O.parse_sql(path, **kw)
    except O.OutputError as e:
        assert fragment in str(e), f"error {e!s} lacks {fragment!r}"
        return
    raise AssertionError(f"no OutputError (expected {fragment!r})")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def close(a: float, b: float, rel: float = PIN_TOL) -> bool:
    return abs(a - b) <= rel * max(abs(b), 1e-9)


def operation_with(**ac_hours) -> OPM.OperationConfig:
    """A temporary operation.yaml with other AC hours (e.g. weekday=("07:00", "17:30"))."""
    text = OPM.DEFAULT_PATH.read_text()
    for day, (a, b) in ac_hours.items():
        old = next(ln for ln in text.splitlines() if ln.strip().startswith(f"{day}:") and "[" in ln
                   and ln.count('"') == 4)
        text = text.replace(old, f'  {day}:  ["{a}", "{b}"]', 1)
    p = Path(_TMP.name) / f"op_{abs(hash(str(ac_hours)))}.yaml"
    p.write_text(text)
    return OPM.load_operation(p)


# ---------------------------------------------------------------------------
# Real runs
# ---------------------------------------------------------------------------

def check_real_run_values():
    """Pinned values of the Colombo smoke run (4 Dec 2026, EnergyPlus 24.1.0; 1T.3: infiltration
    q75 = 17, 2026 holidays, run starts Thursday)."""
    r = O.parse_sql(REAL)
    pinned = {"cond_area_m2": 10000.0, "cool_supply_total_kwh_m2": 116.925, "cool_supply_sens_kwh_m2": 75.698,
              "cool_supply_latent_kwh_m2": 41.228, "cool_oa_total_kwh_m2": 36.524,
              "cool_sens_kwh_m2": 69.527, "sys_cool_kwh_m2": 116.925, "lights_kwh_m2": 13.658,
              "equip_kwh_m2": 31.021, "eui_site_kwh_m2": 161.603, "peak_cool_steady_w_m2": 57.754,
              "peak_cool_hourly_w_m2": 103.856, "peak_cool_startup_w_m2": 103.856}
    for k, v in pinned.items():
        assert close(r[k], v), f"{k}: {r[k]} != {v}"
    assert (r["n_zones"], r["n_floors"], r["ep_version"]) == (10, 2, "24.1.0")
    assert (r["peak_cool_steady_at"], r["peak_cool_hourly_at"], r["peak_cool_startup_at"]) == \
        ("04-20 12", "04-15 09", "04-15 09")
    assert r["sys_heat_kwh_m2"] == 0.0 and r["heat_supply_total_kwh_m2"] == 0.0
    assert r["operation_sha256"] == OP.sha256
    assert O.consistency_problems(r) == [] and O.consistency_warnings(r) == []


def check_all_columns_present():
    for p in (REAL, REAL_NE, REAL_NODL):
        r = O.parse_sql(p)
        public = {k for k in r if not k.startswith("_")}
        assert set(O.COLUMNS) - {"run_id"} == public, set(O.COLUMNS) ^ (public | {"run_id"})


def check_targets_schema():
    """Schema 2: 3 primary + 6 secondary targets; heating is diagnostic only (2T3-D3)."""
    assert len(O.TARGETS) == 9 and set(O.TARGETS.values()) <= set(O.COLUMNS)
    assert O.PRIMARY_TARGETS == ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"]
    assert O.TARGETS["cooling_total_kwh_m2"] == "cool_supply_total_kwh_m2"          # 2T2-D11
    assert O.TARGETS["peak_cooling_w_m2"] == "peak_cool_steady_w_m2"               # 2T3-D1
    assert O.TARGETS["lighting_kwh_m2"] == "lights_kwh_m2" and \
        O.TARGET_ROLES["lighting_kwh_m2"] == "secondary"                           # 2T3-D4
    assert all(O.TARGETS[f"zone_cooling_{g}_kwh_m2"] == f"zone_cool_supply_{g}_kwh_m2"
               for g in O.ZONE_GROUPS)                                             # 2T3-D2
    assert not any("heat" in t or "heat" in c for t, c in O.TARGETS.items())
    assert set(O.PRIMARY_TARGETS) | set(O.SECONDARY_TARGETS) == set(O.TARGETS)


def check_zone_groups_add_up_to_building():
    """Area-weighted zone-group values must equal the building totals exactly."""
    r = O.parse_sql(REAL)
    con = sqlite3.connect(REAL)
    areas = {g: 0.0 for g in O.ZONE_GROUPS}
    for name, a, m in con.execute("SELECT ZoneName, FloorArea, Multiplier FROM Zones"):
        areas[name.split("_")[-1].lower()] += a * m
    con.close()
    for prefix, building in (("zone_cool_supply", "cool_supply_total_kwh_m2"),
                             ("zone_cool_sens", "cool_sens_kwh_m2"), ("zone_heat_sens", "heat_sens_kwh_m2")):
        total = sum(r[f"{prefix}_{g}_kwh_m2"] * areas[g] for g in O.ZONE_GROUPS)
        assert abs(total / sum(areas.values()) - r[building]) < 1e-9 * max(r[building], 1), prefix


def check_physics_of_smoke_runs():
    c, ne = O.parse_sql(REAL), O.parse_sql(REAL_NE)
    # supply side includes moisture and outdoor air: well above the Study 1 zone-sensible target
    assert 1.5 < c["cool_supply_total_kwh_m2"] / c["cool_sens_kwh_m2"] < 2.1
    assert 0.25 < c["cool_latent_frac"] < 0.5 and ne["cool_latent_frac"] < c["cool_latent_frac"], "humid coast"
    assert ne["cool_supply_total_kwh_m2"] < 0.5 * c["cool_supply_total_kwh_m2"], "hill country cools less"
    assert ne["peak_cool_steady_w_m2"] < c["peak_cool_steady_w_m2"]
    assert c["cool_oa_total_kwh_m2"] > 4 * ne["cool_oa_total_kwh_m2"], "hot humid outdoor air"
    assert c["zone_cool_supply_core_kwh_m2"] < c["zone_cool_supply_west_kwh_m2"], "core has no solar"
    assert c["zone_cool_supply_north_kwh_m2"] < c["zone_cool_supply_east_kwh_m2"]
    for r in (c, ne):
        assert r["sys_heat_kwh_m2"] == 0.0 and r["peak_cool_hourly_w_m2"] >= r["peak_cool_startup_w_m2"]
        assert r["cool_outside_ac_frac"] == 0.0, "AC off outside office hours"
        assert 50 < r["eui_site_kwh_m2"] < 300 and r["unmet_cool_h"] < O.UNMET_COOL_WARN_H
        assert 0.3 <= r["dl_power_mult_mean"] < 1.0 and r["dl_exceeded_h_mean"] > 0
        assert r["equip_kwh_m2"] == c["equip_kwh_m2"], "equipment is climate-free"


def check_orientation_changes_facade_split_not_totals():
    a, b = O.parse_sql(REAL), O.parse_sql(REAL_90)
    assert abs(a["equip_kwh_m2"] - b["equip_kwh_m2"]) < 1e-9, "equipment is orientation-free"
    assert abs(a["lights_kwh_m2"] - b["lights_kwh_m2"]) < 0.1, "dimming changes lights only slightly"
    assert abs(a["zone_cool_supply_south_kwh_m2"] - b["zone_cool_supply_south_kwh_m2"]) > 1.0
    assert abs(a["cool_supply_total_kwh_m2"] / b["cool_supply_total_kwh_m2"] - 1) < 0.05


def check_daylighting_off_run():
    on, off = O.parse_sql(REAL), O.parse_sql(REAL_NODL)
    for col in O.V_DL:
        assert math.isnan(off[col]) and not math.isnan(on[col]), col
    assert off["lights_kwh_m2"] > on["lights_kwh_m2"] * 1.1, "dimming saves lighting energy"
    assert off["cool_supply_total_kwh_m2"] > on["cool_supply_total_kwh_m2"], "less light heat to remove"
    assert O.consistency_problems(off) == []


def check_peak_rule_on_real_run():
    """Start-up and run-start hours are excluded; the steady peak lies in normal AC hours."""
    con = sqlite3.connect(REAL)
    series = O._hourly_series(con, O.V_DCOOL)
    con.close()
    labels = O.classify_hours(series, OP)
    assert len(series) == 8760 and series[0][3] == "Thursday", "run starts on Thursday 1 Jan (2026)"
    r = O.parse_sql(REAL)
    m, d, h = int(r["peak_cool_steady_at"][:2]), int(r["peak_cool_steady_at"][3:5]), int(r["peak_cool_steady_at"][6:])
    i = next(k for k, s in enumerate(series) if s[:3] == (m, d, h))
    assert labels[i] == "ac" and h != 9
    # the all-hours peak is the start-up hour after the 3-day New Year closure - excluded,
    # and the rest of that day is 'after_closure' (rule d); 1 Jan is in the run-start week
    lab_at = {s[:3]: lab for s, lab in zip(series, labels)}
    assert r["peak_cool_hourly_at"] == "04-15 09" and lab_at[(4, 15, 9)] == "startup"
    assert lab_at[(4, 15, 12)] == "after_closure" and lab_at[(4, 16, 12)] == "ac"
    assert lab_at[(1, 1, 12)] == "run_start"
    # holidays: Holiday day type in the SQL, no cooling at all (AC off)
    hol = {(m, d) for m, d, _h, dt, _v in series if dt == "Holiday"}
    assert hol == {(x.month, x.day) for x in OP.holiday_dates} and len(hol) == 18
    assert all(s[4] == 0 for s in series if (s[0], s[1]) in hol)
    # every value outside the AC hours is zero (AC off)
    assert all(s[4] == 0 for s, lab in zip(series, labels) if lab == "off")
    assert r["peak_cool_startup_w_m2"] > 1.5 * r["peak_cool_steady_w_m2"], "spike >> operating peak"


# ---------------------------------------------------------------------------
# Peak rule on synthetic calendars
# ---------------------------------------------------------------------------

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def synthetic_year(values: dict | None = None, holidays=(), start=_dt.date(2017, 1, 1)):
    """365 x 24 hourly rows (month, day, hour_ending, day_type, J); 2017 starts on Sunday.
    values: {(month, day, hour_ending): J}; every other AC hour = 1.0, non-AC hours 0."""
    values = values or {}
    rows = []
    for n in range(365):
        date = start + _dt.timedelta(days=n)
        dt = "Holiday" if (date.month, date.day) in holidays else DAYS[date.weekday()]
        ac = O._ac_hours(OP.ac_window(O._DAY_TYPE[dt]))
        for h in range(1, 25):
            rows.append((date.month, date.day, h, dt, values.get((date.month, date.day, h), 1.0 if h in ac else 0.0)))
    return rows


def labels_of(series, keys):
    lab = O.classify_hours(series, OP)
    idx = {s[:3]: i for i, s in enumerate(series)}
    return {k: lab[idx[k]] for k in keys}


def check_ac_hours_from_operation_yaml():
    """AC 08:00-17:30 weekdays -> hours ending 9..18; Saturday 08:00-13:00 -> 9..13; Sunday none."""
    assert O._ac_hours(OP.ac_window("weekday")) == list(range(9, 19))
    assert O._ac_hours(OP.ac_window("saturday")) == list(range(9, 14))
    assert O._ac_hours(OP.ac_window("off_day")) == []
    assert O._ac_hours((8.5, 17.0)) == list(range(9, 18)), "a half hour counts as an AC hour"


def check_startup_hours_excluded_every_ac_day():
    s = synthetic_year()
    # Mon 16 Jan, Tue 17 Jan, Sat 21 Jan, Sun 22 Jan, Mon 23 Jan
    L = labels_of(s, [(1, 16, 9), (1, 16, 10), (1, 16, 11), (1, 17, 9), (1, 17, 10), (1, 21, 9),
                      (1, 21, 10), (1, 21, 13), (1, 21, 14), (1, 22, 12), (1, 17, 8), (1, 17, 18),
                      (1, 17, 19)])
    assert L[(1, 16, 9)] == L[(1, 16, 10)] == "startup", "Monday: 2 start-up hours after Sunday"
    assert L[(1, 16, 11)] == "ac"
    assert L[(1, 17, 9)] == "startup" and L[(1, 17, 10)] == "ac", "Tuesday: 1 start-up hour"
    assert L[(1, 21, 9)] == "startup" and L[(1, 21, 10)] == "ac", "Saturday after Friday: 1 hour"
    assert L[(1, 21, 13)] == "ac" and L[(1, 21, 14)] == "off", "Saturday AC ends 13:00"
    assert L[(1, 22, 12)] == "off", "Sunday: AC off"
    assert L[(1, 17, 8)] == "off" and L[(1, 17, 18)] == "ac" and L[(1, 17, 19)] == "off", "17:00-17:30 is AC"


def check_run_start_week_excluded():
    s = synthetic_year()
    L = labels_of(s, [(1, 2, 12), (1, 7, 10), (1, 9, 12)])
    assert L[(1, 2, 12)] == L[(1, 7, 10)] == "run_start" and L[(1, 9, 12)] == "ac"
    assert O.RUN_START_DAYS == 7


def check_day_after_holiday_gets_extra_hour():
    """Wed 18 Jan a holiday -> Thu 19 Jan is treated like a Monday (2 start-up hours)."""
    s = synthetic_year(holidays={(1, 18)})
    L = labels_of(s, [(1, 18, 12), (1, 19, 9), (1, 19, 10), (1, 19, 11), (1, 20, 10)])
    assert L[(1, 18, 12)] == "off" and L[(1, 19, 9)] == L[(1, 19, 10)] == "startup"
    assert L[(1, 19, 11)] == "ac" and L[(1, 20, 10)] == "ac"


def check_long_closure_day_excluded():
    """Rule (d): New Year Mon 10 + Tue 11 Apr 2017 holidays -> Sunday-Tuesday closed (3 days)
    -> Wed 12 Apr: 2 start-up hours, then 'after_closure' all day; Thu 13 normal. A Saturday
    holiday + Sunday (2 days) also counts; an ordinary weekend never does."""
    s = synthetic_year(holidays={(4, 10), (4, 11), (1, 14)})
    L = labels_of(s, [(4, 12, 9), (4, 12, 10), (4, 12, 11), (4, 12, 18), (4, 13, 9), (4, 13, 11),
                      (1, 16, 11), (1, 23, 11), (4, 17, 11)])
    assert L[(4, 12, 9)] == L[(4, 12, 10)] == "startup"
    assert L[(4, 12, 11)] == L[(4, 12, 18)] == "after_closure"
    assert L[(4, 13, 9)] == "startup" and L[(4, 13, 11)] == "ac"
    assert L[(1, 16, 11)] == "after_closure", "Saturday holiday + Sunday = 2 no-AC days"
    assert L[(1, 23, 11)] == L[(4, 17, 11)] == "ac", "ordinary Mondays are never excluded"


def check_long_closure_follows_saturday_mode():
    """With saturday_mode off the normal weekend is 2 no-AC days: ordinary Mondays stay 'ac',
    a Friday holiday (3 days) makes the Monday 'after_closure'."""
    import dataclasses
    op_off = dataclasses.replace(OP, saturday_mode="off")
    s = synthetic_year(holidays={(1, 20)})
    lab = O.classify_hours(s, op_off)
    idx = {r[:3]: i for i, r in enumerate(s)}
    assert lab[idx[(1, 16, 11)]] == "ac" and lab[idx[(1, 23, 11)]] == "after_closure"


def check_calendar_mismatch_detected():
    """A run parsed with a holiday list other than the one it was built with is refused."""
    import dataclasses
    op_nohol = dataclasses.replace(OP, holidays=())
    try:
        O.parse_sql(REAL, operation=op_nohol)
    except O.OutputError as e:
        assert "Holiday days" in str(e), e
        return
    raise AssertionError("calendar mismatch accepted")


def check_peaks_pick_the_right_hours():
    spikes = {(1, 2, 12): 99.0,          # run-start week: ignored by steady
              (3, 6, 9): 50.0,           # Monday start-up (largest start-up)
              (3, 6, 10): 40.0,          # Monday second hour: excluded
              (3, 7, 9): 45.0,           # Tuesday start-up
              (3, 7, 10): 7.0,           # Tuesday second hour: KEPT
              (5, 10, 16): 6.0}
    s = synthetic_year(spikes)
    area = 3600.0                        # J -> W/m2 is J / 3600 / area = J / 1.296e7
    k = 3600.0 * area
    pk = O.hourly_peaks([(m, d, h, dt, v * k) for m, d, h, dt, v in s], area, OP)
    assert pk["hourly"] == (99.0, "01-02 12")
    assert pk["steady"] == (7.0, "03-07 10")
    assert pk["startup"] == (50.0, "03-06 09")
    assert pk["outside_ac_frac"] == 0.0
    empty = O.hourly_peaks([], area, OP)
    assert math.isnan(empty["steady"][0]) and empty["steady"][1] == ""
    zero = O.hourly_peaks([(m, d, h, dt, 0.0) for m, d, h, dt, _ in s], area, OP)
    assert zero["steady"] == (0.0, "") and zero["outside_ac_frac"] == 0.0


def check_rule_follows_operation_yaml():
    """Moving the AC start to 07:00 moves the start-up hour to hour-ending 08."""
    op7 = operation_with(weekday=("07:00", "17:30"))
    assert O._ac_hours(op7.ac_window("weekday"))[0] == 8
    s = [(m, d, h, dt, 1.0) for m, d, h, dt, _ in synthetic_year()]
    lab = O.classify_hours(s, op7)
    idx = {x[:3]: i for i, x in enumerate(s)}
    assert lab[idx[(1, 17, 8)]] == "startup" and lab[idx[(1, 17, 9)]] == "ac"
    assert lab[idx[(1, 16, 9)]] == "startup" and lab[idx[(1, 16, 10)]] == "ac"


def check_wrong_operation_detected():
    """Parsing with other office hours than the run used -> cooling 'outside AC hours'.
    Built with dataclasses.replace: the loader would (rightly) refuse occupants outside
    the AC hours, but here we only need a parser-side mismatch."""
    import dataclasses
    op9 = dataclasses.replace(OP, ac_hours={**OP.ac_hours, "weekday": ("09:00", "17:30")})
    r = O.parse_sql(REAL, operation=op9)
    assert r["cool_outside_ac_frac"] > O.OUTSIDE_AC_TOL
    assert any("outside the AC hours" in p for p in O.consistency_problems(r))


def check_unknown_day_type_rejected():
    s = synthetic_year()
    s[30 * 24] = s[30 * 24][:3] + ("SummerDesignDay",) + s[30 * 24][4:]
    try:
        O.classify_hours(s, OP)
    except O.OutputError as e:
        assert "day type" in str(e)
        return
    raise AssertionError("unknown day type accepted")


# ---------------------------------------------------------------------------
# Damaged SQL copies
# ---------------------------------------------------------------------------

def _dict_index(name: str, freq: str) -> int:
    con = sqlite3.connect(REAL)
    i = con.execute("SELECT ReportDataDictionaryIndex FROM ReportDataDictionary WHERE Name=? AND "
                    "ReportingFrequency=?", (name, freq)).fetchone()[0]
    con.close()
    return i


def check_hourly_must_sum_to_annual():
    i = _dict_index(O.V_DCOOL, "Hourly")
    p = damage("UPDATE ReportData SET Value = Value * 1.01 WHERE ReportDataDictionaryIndex = ?", i)
    expect_error(p, "sums to")


def check_hourly_must_cover_the_year():
    i = _dict_index(O.V_DCOOL, "Hourly")
    p = damage("DELETE FROM ReportData WHERE ReportDataDictionaryIndex = ? AND TimeIndex IN "
               "(SELECT TimeIndex FROM Time WHERE Month = 12)", i)
    expect_error(p, "expected 8760")


def check_missing_hourly_cooling_detected():
    p = damage("DELETE FROM ReportDataDictionary WHERE Name=? AND ReportingFrequency='Hourly'", O.V_DCOOL)
    expect_error(p, "needed for the peak target")


def check_missing_zone_output_detected():
    p = damage("DELETE FROM ReportDataDictionary WHERE KeyValue='ZONE_F1_WEST IDEAL LOADS AIR SYSTEM' "
               "AND Name='Zone Ideal Loads Supply Air Total Cooling Energy'")
    expect_error(p, "9 of 10 zones")


def check_missing_meter_detected():
    p = damage("DELETE FROM ReportDataDictionary WHERE Name=? AND ReportingFrequency='Run Period'", O.V_DHEAT)
    expect_error(p, O.V_DHEAT)


def check_wrong_units_detected():
    p = damage("UPDATE ReportDataDictionary SET Units='kWh' WHERE Name=? AND ReportingFrequency='Run Period'",
               O.V_DCOOL)
    expect_error(p, "unexpected units")


def check_unexpected_zone_name_detected():
    p = damage("UPDATE Zones SET ZoneName='PLENUM_1' WHERE ZoneName='ZONE_F1_CORE'")
    expect_error(p, "unexpected zone name")


def check_broken_layout_detected():
    p = damage("DELETE FROM Zones WHERE ZoneName='ZONE_F1_EAST'")
    expect_error(p, "zone layout")


def check_area_mismatch_detected():
    p = damage("UPDATE Zones SET FloorArea = FloorArea * 1.1 WHERE ZoneName='ZONE_F0_CORE'")
    expect_error(p, "ABUPS conditioned area")


def check_missing_or_corrupt_file():
    expect_error(Path(_TMP.name) / "nope.sql", "no such file")
    bad = Path(_TMP.name) / "bad.sql"
    bad.write_bytes(b"this is not a database" * 50)
    expect_error(bad, "SQLite error")


def check_original_sql_never_modified():
    before = {p: md5(p) for p in (REAL, REAL_NE)}
    O.parse_sql(REAL)
    O.parse_sql(REAL_NE)
    assert {p: md5(p) for p in before} == before


def check_consistency_rules_fire():
    r = O.parse_sql(REAL)
    cases = {
        "supply vs DistrictCooling": {"sys_cool_kwh_m2": r["sys_cool_kwh_m2"] * 1.01},
        "sensible + latent": {"cool_supply_latent_kwh_m2": r["cool_supply_latent_kwh_m2"] + 2},
        "EUI parts": {"eui_site_kwh_m2": r["eui_site_kwh_m2"] + 5},
        "electric end uses": {"elec_kwh_m2": r["elec_kwh_m2"] + 5},
        "zone lights": {"_zone_lights_kwh_m2": r["lights_kwh_m2"] + 1},
        "steady > hourly": {"peak_cool_steady_w_m2": r["peak_cool_hourly_w_m2"] + 1},
        "no steady peak": {"peak_cool_steady_w_m2": math.nan, "peak_cool_steady_at": ""},
        "outside AC": {"cool_outside_ac_frac": 0.01},
        "negative": {"heat_sens_kwh_m2": -1.0},
        "zone groups zero": {f"zone_cool_supply_{g}_kwh_m2": 0.0 for g in O.ZONE_GROUPS},
    }
    for name, change in cases.items():
        assert O.consistency_problems({**r, **change}), name
    assert O.consistency_problems(r) == []


def check_setback_runs_may_cool_outside_ac_hours():
    """2T.5 part C 'setback' variant: cooling outside AC hours is expected, not an error."""
    r = O.parse_sql(REAL)
    late = {**r, "cool_outside_ac_frac": 0.2}
    assert any("outside the AC hours" in p for p in O.consistency_problems(late))
    assert O.consistency_problems(late, allow_outside_ac=True) == []
    assert O.consistency_problems({**late, "heat_sens_kwh_m2": -1.0}, allow_outside_ac=True), \
        "other rules still apply to setback runs"


def check_batch_is_parsed_with_its_own_operation_copy():
    """parse_batch reads <batch>/operation.yaml (written by the batch runner). A run made with
    the base calendar, parsed in a batch whose copy has no holidays, must be refused."""
    variant = ROOT / "config" / "variants" / "no_holidays.yaml"
    if not variant.exists():
        raise AssertionError("config/variants missing - run python runner/make_variants.py")
    for name, op_file, expect_error in (("b_base", O.default_operation().source_path, False),
                                        ("b_var", variant, True)):
        b = Path(_TMP.name) / name
        (b / "r1").mkdir(parents=True)
        shutil.copy(REAL, b / "r1" / "eplusout.sql")
        shutil.copy(op_file, b / "operation.yaml")
        (b / "run_log.csv").write_text("run_id,status\nr1,ok\n")
        results, errors = O.parse_batch(b)
        if expect_error:
            assert not results and errors and "Holiday" in errors[0]["error"], errors
        else:
            assert len(results) == 1 and not errors, errors


def check_warnings_fire_but_keep_the_run():
    r = O.parse_sql(REAL)
    assert O.consistency_warnings(r) == []
    w = O.consistency_warnings({**r, "sys_heat_kwh_m2": 2.0, "unmet_cool_h": 25.0})
    assert len(w) == 2 and "heating" in w[0] and "occupied" in w[1]
    assert O.consistency_problems({**r, "sys_heat_kwh_m2": 2.0, "eui_site_kwh_m2": r["eui_site_kwh_m2"] + 2.0}) == []


def check_batch_parses_only_ok_runs():
    b = Path(_TMP.name) / "batch"
    b.mkdir()
    for rid in ("r_ok", "r_ok2", "r_broken", "r_failed", "r_warn"):
        (b / rid).mkdir()
    shutil.copy(REAL, b / "r_ok" / "eplusout.sql")
    shutil.copy(REAL_NODL, b / "r_ok2" / "eplusout.sql")
    (b / "r_broken" / "eplusout.sql").write_bytes(b"x" * 100)
    shutil.copy(REAL_90, b / "r_warn" / "eplusout.sql")     # 0.17 occupied unmet hours
    with (b / "run_log.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "status"])
        w.writerows([["r_ok", "ok"], ["r_ok2", "failed"], ["r_ok2", "ok"],     # rerun: latest wins
                     ["r_broken", "ok"], ["r_failed", "failed"], ["r_warn", "ok"]])
    saved = O.UNMET_COOL_WARN_H
    try:
        O.UNMET_COOL_WARN_H = 0.1                   # all three runs exceed 0.1 occupied h
        results, errors = O.parse_batch(b)
    finally:
        O.UNMET_COOL_WARN_H = saved
    assert [r["run_id"] for r in results] == ["r_ok", "r_ok2", "r_warn"]
    assert [e["run_id"] for e in errors] == ["r_broken"]
    with (b / "results.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == O.COLUMNS and len(rows) == 3
    assert rows[1]["dl_power_mult_mean"] == "", "NaN written as empty"
    assert close(float(rows[0]["eui_site_kwh_m2"]), 161.603)
    assert "_zone_lights_kwh_m2" not in rows[0], "internal check value not written"
    with (b / "results_warnings.csv").open() as fh:
        warns = list(csv.DictReader(fh))
    assert [w["run_id"] for w in warns] == ["r_ok", "r_ok2", "r_warn"] and "occupied" in warns[0]["warning"]


ALL_CHECKS = [
    check_real_run_values,
    check_all_columns_present,
    check_targets_schema,
    check_zone_groups_add_up_to_building,
    check_physics_of_smoke_runs,
    check_orientation_changes_facade_split_not_totals,
    check_daylighting_off_run,
    check_peak_rule_on_real_run,
    check_ac_hours_from_operation_yaml,
    check_startup_hours_excluded_every_ac_day,
    check_run_start_week_excluded,
    check_day_after_holiday_gets_extra_hour,
    check_long_closure_day_excluded,
    check_long_closure_follows_saturday_mode,
    check_calendar_mismatch_detected,
    check_peaks_pick_the_right_hours,
    check_rule_follows_operation_yaml,
    check_wrong_operation_detected,
    check_unknown_day_type_rejected,
    check_hourly_must_sum_to_annual,
    check_hourly_must_cover_the_year,
    check_missing_hourly_cooling_detected,
    check_missing_zone_output_detected,
    check_missing_meter_detected,
    check_wrong_units_detected,
    check_unexpected_zone_name_detected,
    check_broken_layout_detected,
    check_area_mismatch_detected,
    check_missing_or_corrupt_file,
    check_original_sql_never_modified,
    check_consistency_rules_fire,
    check_warnings_fire_but_keep_the_run,
    check_batch_parses_only_ok_runs,
    check_setback_runs_may_cool_outside_ac_hours,
    check_batch_is_parsed_with_its_own_operation_copy,
]


def main():
    total = failed = 0
    print("=" * 72)
    print("OUTPUT PARSER - TESTS (Study 2, generator v2 smoke runs)")
    print("=" * 72)
    missing = [p for p in (REAL, REAL_90, REAL_NE, REAL_NODL) if not p.exists()]
    if missing:
        for p in missing:
            print(f"  ERROR smoke-run SQL not found: {p}")
        print("  -> run:  python runner/make_smoke_runs.py")
        print(f"RESULTS: 0/1 passed, 1 failed")
        sys.exit(1)
    for chk in ALL_CHECKS:
        total += 1
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {chk.__name__}: {e}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"  ERROR {chk.__name__}: {type(e).__name__}: {e}")
    print("=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
