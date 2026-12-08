#!/usr/bin/env python3
"""
output_parser.py - Extract the ML targets from an EnergyPlus eplusout.sql
(Study 2, Phase 2T.3; plan: claude/Phase2T.3_Execution_Plan.md).

Generator v2 (Sri Lankan office): ideal-loads AC on only in office hours
(config/operation.yaml), dehumidification to 65 % RH, daylight dimming.

TARGETS (schema 2, decisions T-D8, 2T2-D11, 2T3-D1..D4)
-------
  primary    cooling_total_kwh_m2   SUPPLY-SIDE total cooling: sum over zones of "Zone Ideal
                                    Loads Supply Air Total Cooling Energy" (= DistrictCooling:
                                    Facility). Includes moisture removal and outdoor-air
                                    conditioning - what the AC plant delivers (Colombo smoke:
                                    1.7 x the Study 1 zone-sensible target).
             eui_kwh_m2             ABUPS Total Site Energy = lights + equipment + DistrictCooling
                                    + DistrictHeatingWater (checked).
             peak_cooling_w_m2      OPERATING peak: highest hourly DistrictCooling:Facility value,
                                    excluding the AC start-up hours (2T3-D1, below).
  secondary  lighting_kwh_m2        InteriorLights:Electricity (after daylight dimming).
             zone_cooling_<g>_kwh_m2  supply-side total cooling of zone group g (core, south,
                                    east, north, west) per m2 of that group, summed over floors.
                                    Area-weighted groups add up to cooling_total exactly.
                                    Facade names are the BUILDING's own sides (before rotation).
  Heating and peak heating are DIAGNOSTICS (2T3-D3: 0.00 kWh/m2 in every smoke run).

PEAK RULE (2T3-D1)
---------
EnergyPlus labels an hourly value by the hour it ENDS (hour 9 = 08:00-09:00). Excluded:
  (a) the first AC hour of every AC day - the ideal-loads system has unlimited capacity and
      removes the heat stored overnight in one hour (Colombo smoke: hour 09 is 40-70 % above
      the rest of the day; a real plant uses optimum start, EEBC s6.3.3.2.3);
  (b) the second AC hour on the first AC day after a day with no AC (Monday; also a day after
      a holiday) - a short tail (Colombo Monday mean 50.2 at hour 10 vs 48.7 at 11);
  (c) the first RUN_START_DAYS days of the run period - the start-of-year state depends on the
      warm-up (measured in 2T.3 with 1 Jan a Sunday, AC off: light office 145 W/m2 on 2 Jan vs
      79 on 9 Jan; since 1T-D4 the run starts on Thursday 1 Jan 2026, kept as a safe margin).
  (d) every AC hour of the first AC day after a closure LONGER than the normal weekend
      (holiday-extended closures, 1T-D4/1T-D6): the building heat-soaks while the AC is off
      and the whole next day runs high (Colombo smoke: 63.9 W/m2 on Wed 15 Apr after the
      3-day New Year closure vs 56-58 after a normal weekend); a real plant pre-cools
      (EEBC s6.3.3.2.3 optimum start). The normal weekend = 1 no-AC day (Sunday) with the
      Saturday half day, 2 with saturday_mode off, so ordinary Mondays are never excluded.
AC hours come from config/operation.yaml (OperationConfig.ac_window), never hard-coded, and
"a day with no AC" is read from the calendar in the SQL itself, so holidays are handled. The
SQL's Holiday days must equal the operation.yaml holiday list (1T-D4), else the run was made
with another calendar and is refused.
The unfiltered maximum (peak_*_hourly) and the largest start-up hour (peak_cool_startup)
are kept as diagnostics.

COLUMNS (intensities per m2 of conditioned floor area from the SQL Zones table, unless noted)
-------
  identity      run_id, ep_version, operation_sha256, cond_area_m2, n_zones, n_floors
  cooling       cool_supply_total/_sens/_latent_kwh_m2    Supply Air ... Cooling Energy
                cool_oa_total_kwh_m2                      Outdoor Air Total Cooling Energy
                cool_sens/_total_kwh_m2, cool_zone_latent_kwh_m2   Zone ... Cooling (Study 1 defs)
                cool_latent_frac                          supply latent / supply total
                sys_cool_kwh_m2                           DistrictCooling:Facility meter
                cool_meter_kwh_m2                         Cooling:EnergyTransfer meter
  heating       heat_sens/_total_kwh_m2 (zone), heat_supply_total_kwh_m2,
                sys_heat_kwh_m2 (DistrictHeatingWater:Facility), heat_meter_kwh_m2
  electricity   lights_kwh_m2, equip_kwh_m2, elec_kwh_m2
  energy        eui_site_kwh_m2
  peaks         peak_cool_{steady,hourly,startup}_w_m2 + _at ("MM-DD HH", hour ENDING at HH:00)
                peak_heat_{steady,hourly}_w_m2 + _at (hourly Heating:EnergyTransfer)
                cool_outside_ac_frac   share of annual cooling in non-AC hours (expected 0)
  zone groups   zone_cool_supply_<g>_kwh_m2 (target), zone_cool_sens_<g>_kwh_m2,
                zone_heat_sens_<g>_kwh_m2 (diagnostics)
  daylighting   dl_power_mult_mean, dl_illuminance_mean_lux, dl_exceeded_h_mean
                (means over the controlled zones; blank when daylighting is off)
  comfort/QA    rh_mean_pct (whole-year mean over zones, information only),
                unmet_heat_h, unmet_cool_h (SystemSummary "Time Setpoint Not Met", OCCUPIED hours)

USAGE (from simulation/)
-----
  python runner/output_parser.py outputs/smoke_2T3/colombo_o000/eplusout.sql   # one run, printed
  python runner/output_parser.py outputs/pilot      # batch -> results.csv, results_errors.csv,
                                                    #          results_warnings.csv
      (only runs logged "ok" in run_log.csv are parsed)
"""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from idf_generator.operation.operation import OperationConfig, default_operation   # noqa: E402

J_PER_KWH = 3.6e6
ZONE_GROUPS = ("core", "south", "east", "north", "west")
_ZONE_RE = re.compile(r"^ZONE_F(\d+)_(CORE|SOUTH|EAST|NORTH|WEST)$")
AREA_TOL = 0.005                       # SQL zone area vs ABUPS conditioned area
HOURLY_SUM_TOL = 0.001                 # sum of 8,760 hourly values vs annual meter
SUPPLY_METER_TOL = 0.001               # supply-side total vs DistrictCooling meter
OUTSIDE_AC_TOL = 0.001                 # max share of annual cooling outside AC hours

# Peak rule (2T3-D1)
STARTUP_HOURS = 1                      # (a) first AC hour of every AC day
AFTER_OFF_DAY_EXTRA_HOURS = 1          # (b) one more on the first AC day after a day with no AC
RUN_START_DAYS = 7                     # (c) warm-up artefact at the start of the run period

# Warning thresholds (reported, run kept; 2T3 plan item C)
HEATING_WARN_KWH_M2 = 1.0              # 2T3-D3: heating expected ~0 at every Sri Lankan station
UNMET_COOL_WARN_H = 10.0               # occupied hours; ideal loads should meet the set-point

# EnergyPlus day type -> operation.yaml day type
_DAY_TYPE = {**{d: "weekday" for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")},
             "Saturday": "saturday", "Sunday": "off_day", "Holiday": "off_day",
             "CustomDay1": "off_day", "CustomDay2": "off_day"}

# Chosen ML targets: dataset name -> parser column (schema 2). Used by 2T.7 to build the dataset.
TARGETS = {
    "cooling_total_kwh_m2": "cool_supply_total_kwh_m2",
    "eui_kwh_m2": "eui_site_kwh_m2",
    "peak_cooling_w_m2": "peak_cool_steady_w_m2",
    "lighting_kwh_m2": "lights_kwh_m2",
    **{f"zone_cooling_{g}_kwh_m2": f"zone_cool_supply_{g}_kwh_m2" for g in ZONE_GROUPS},
}
TARGET_ROLES = {name: ("primary" if name in ("cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2")
                       else "secondary") for name in TARGETS}
PRIMARY_TARGETS = [t for t, r in TARGET_ROLES.items() if r == "primary"]
SECONDARY_TARGETS = [t for t, r in TARGET_ROLES.items() if r == "secondary"]

V_HEAT_METER, V_COOL_METER = "Heating:EnergyTransfer", "Cooling:EnergyTransfer"
V_DCOOL, V_DHEAT = "DistrictCooling:Facility", "DistrictHeatingWater:Facility"
V_ELEC, V_LIGHTS, V_EQUIP = "Electricity:Facility", "InteriorLights:Electricity", "InteriorEquipment:Electricity"
V_ZONE = "Zone Ideal Loads Zone {} {} Energy"             # .format("Sensible"|"Total", "Heating"|"Cooling")
V_SUP_COOL = "Zone Ideal Loads Supply Air {} Cooling Energy"   # Total | Sensible | Latent
V_SUP_HEAT = "Zone Ideal Loads Supply Air Total Heating Energy"
V_ZONE_LAT = "Zone Ideal Loads Zone Latent Cooling Energy"
V_OA_COOL = "Zone Ideal Loads Outdoor Air Total Cooling Energy"
V_ZONE_LIGHTS = "Zone Lights Electricity Energy"
V_RH = "Zone Air Relative Humidity"
V_DL = {"dl_power_mult_mean": "Daylighting Lighting Power Multiplier",
        "dl_illuminance_mean_lux": "Daylighting Reference Point 1 Illuminance",
        "dl_exceeded_h_mean": "Daylighting Reference Point 1 Daylight Illuminance Setpoint Exceeded Time"}

COLUMNS = (["run_id", "ep_version", "operation_sha256", "cond_area_m2", "n_zones", "n_floors",
            "cool_supply_total_kwh_m2", "cool_supply_sens_kwh_m2", "cool_supply_latent_kwh_m2",
            "cool_oa_total_kwh_m2", "cool_sens_kwh_m2", "cool_total_kwh_m2", "cool_zone_latent_kwh_m2",
            "cool_latent_frac", "sys_cool_kwh_m2", "cool_meter_kwh_m2",
            "heat_sens_kwh_m2", "heat_total_kwh_m2", "heat_supply_total_kwh_m2", "sys_heat_kwh_m2",
            "heat_meter_kwh_m2",
            "lights_kwh_m2", "equip_kwh_m2", "elec_kwh_m2", "eui_site_kwh_m2",
            "peak_cool_steady_w_m2", "peak_cool_steady_at", "peak_cool_hourly_w_m2", "peak_cool_hourly_at",
            "peak_cool_startup_w_m2", "peak_cool_startup_at",
            "peak_heat_steady_w_m2", "peak_heat_steady_at", "peak_heat_hourly_w_m2", "peak_heat_hourly_at",
            "cool_outside_ac_frac"]
           + [f"zone_cool_supply_{g}_kwh_m2" for g in ZONE_GROUPS]
           + [f"zone_cool_sens_{g}_kwh_m2" for g in ZONE_GROUPS]
           + [f"zone_heat_sens_{g}_kwh_m2" for g in ZONE_GROUPS]
           + list(V_DL) + ["rh_mean_pct", "unmet_heat_h", "unmet_cool_h"])


class OutputError(Exception):
    """The SQL file is missing something the targets need."""


# ---------------------------------------------------------------------------
# SQL helpers
# ---------------------------------------------------------------------------

def _connect(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise OutputError(f"no such file: {path}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)    # never modify the run's output


def _num(s) -> float:
    try:
        return float(str(s).strip())
    except (TypeError, ValueError):
        return math.nan


def _runperiod(con, name: str, *, unit: Optional[str] = "J", required=True) -> dict[str, float]:
    """{KeyValue: value} of a Run Period variable/meter ({} if absent and not required)."""
    rows = con.execute(
        "SELECT d.KeyValue, d.Units, SUM(r.Value) FROM ReportData r JOIN ReportDataDictionary d "
        "ON r.ReportDataDictionaryIndex = d.ReportDataDictionaryIndex "
        "WHERE d.Name = ? AND d.ReportingFrequency = 'Run Period' GROUP BY d.KeyValue, d.Units",
        (name,)).fetchall()
    if not rows:
        if required:
            raise OutputError(f"output missing from SQL: '{name}' (Run Period)")
        return {}
    if unit is not None and any(u != unit for _, u, _ in rows):
        raise OutputError(f"'{name}': unexpected units {sorted({u for _, u, _ in rows})}, expected {unit}")
    return {(k or "").upper(): v for k, _, v in rows}          # meters have no key (NULL)


def _total(con, name: str) -> float:
    return sum(_runperiod(con, name).values())


def _hourly_series(con, name: str) -> list[tuple[int, int, int, str, float]]:
    """(month, day, hour_ending, day_type, J) for an Hourly meter; [] if not requested."""
    return con.execute(
        "SELECT t.Month, t.Day, t.Hour, t.DayType, r.Value FROM ReportData r "
        "JOIN ReportDataDictionary d ON r.ReportDataDictionaryIndex = d.ReportDataDictionaryIndex "
        "JOIN Time t ON r.TimeIndex = t.TimeIndex "
        "WHERE d.Name = ? AND d.ReportingFrequency = 'Hourly' AND COALESCE(t.WarmupFlag, 0) = 0 "
        "ORDER BY r.TimeIndex", (name,)).fetchall()


def _tab(con, report: str, table: str, row: str, col: str, *, report_for="Entire Facility",
         required=True) -> tuple[float, str]:
    r = con.execute(
        "SELECT Value, Units FROM TabularDataWithStrings WHERE ReportName=? AND ReportForString=? "
        "AND TableName=? AND RowName=? AND ColumnName=?",
        (report, report_for, table, row, col)).fetchone()
    if r is None:
        if required:
            raise OutputError(f"tabular value missing: {report} / {table} / {row} / {col}")
        return math.nan, ""
    return _num(r[0]), r[1]


def _zones(con) -> dict[str, tuple[str, int, float]]:
    """{ZONE: (group, floor_index, area_m2 incl. multiplier)} - validates naming and layout."""
    out = {}
    for name, area, mult in con.execute("SELECT ZoneName, FloorArea, Multiplier FROM Zones"):
        m = _ZONE_RE.match(name.upper())
        if not m:
            raise OutputError(f"unexpected zone name '{name}' (generator naming changed?)")
        out[name.upper()] = (m.group(2).lower(), int(m.group(1)), float(area) * float(mult))
    if not out:
        raise OutputError("no zones in SQL")
    floors = {f for _, f, _ in out.values()}
    if floors != set(range(len(floors))) or len(out) != 5 * len(floors):
        raise OutputError(f"zone layout is not 5 zones x {len(floors)} floors ({len(out)} zones)")
    return out


def _per_zone(con, name: str, zones: dict) -> dict[str, float]:
    """{ZONE: J} for a per-zone ideal-loads variable (key '<ZONE> IDEAL LOADS AIR SYSTEM')."""
    raw = _runperiod(con, name)
    out = {}
    for z in zones:
        for key in (f"{z} IDEAL LOADS AIR SYSTEM", z):
            if key in raw:
                out[z] = raw[key]
                break
    if len(out) != len(zones):
        raise OutputError(f"'{name}' for {len(out)} of {len(zones)} zones")
    return out


# ---------------------------------------------------------------------------
# Peak rule (2T3-D1)
# ---------------------------------------------------------------------------

def _ac_hours(window: Optional[tuple[float, float]]) -> list[int]:
    """Hours ENDING 1..24 that overlap the AC window (start, end) in decimal hours."""
    if window is None:
        return []
    start, end = window
    return [h for h in range(1, 25) if h - 1 < end and h > start]


def classify_hours(series, operation: OperationConfig) -> list[str]:
    """Label every value of an hourly series: 'ac', 'startup', 'after_closure',
    'run_start' or 'off'.

    Days are taken in calendar order from the series itself, so a holiday (day type
    'Holiday') counts as a day with no AC and the day after it gets the extra hour;
    after a closure longer than the normal weekend the whole day is 'after_closure'.
    """
    normal_off_days = 1 if operation.ac_window("saturday") is not None else 2
    days: "OrderedDict[tuple[int, int], list[int]]" = OrderedDict()
    for i, (m, d, _h, _dt, _v) in enumerate(series):
        days.setdefault((m, d), []).append(i)
    labels = ["off"] * len(series)
    prev_had_ac = True                       # day 1 is inside the run-start exclusion anyway
    off_run = 0                              # consecutive no-AC days before this day
    for day_no, idx in enumerate(days.values()):
        dt = series[idx[0]][3]
        if dt not in _DAY_TYPE:
            raise OutputError(f"unexpected day type {dt!r} in the hourly series")
        ac = _ac_hours(operation.ac_window(_DAY_TYPE[dt]))
        n_start = STARTUP_HOURS + (0 if prev_had_ac else AFTER_OFF_DAY_EXTRA_HOURS)
        startup = set(ac[:n_start])
        for i in idx:
            h = series[i][2]
            if h in ac:
                labels[i] = ("run_start" if day_no < RUN_START_DAYS else
                             "startup" if h in startup else
                             "after_closure" if off_run > normal_off_days else "ac")
        prev_had_ac = bool(ac)
        off_run = 0 if ac else off_run + 1
    return labels


def _check_calendar(series, operation: OperationConfig, meter: str) -> None:
    """Holiday days in the SQL must be exactly the operation.yaml holidays (1T-D4)."""
    in_sql = sorted({(m, d) for m, d, _h, dt, _v in series if dt == "Holiday"})
    expected = sorted((x.month, x.day) for x in operation.holiday_dates)
    if in_sql != expected:
        raise OutputError(
            f"hourly '{meter}': Holiday days {in_sql} differ from operation.yaml {expected} "
            "(run generated with another calendar?)")


def hourly_peaks(series, area: float, operation: OperationConfig) -> dict:
    """{'hourly'|'steady'|'startup': (W/m2, 'MM-DD HH')} and the share outside AC hours.

    NaN / '' when the series is empty or has no value of that kind.
    """
    def best(rows):
        if not rows:
            return math.nan, ""
        m, d, h, _, j = max(rows, key=lambda r: r[4])
        if j <= 0:
            return 0.0, ""                   # no load of this kind: no time to report
        return j / 3600.0 / area, f"{m:02d}-{d:02d} {h:02d}"
    if not series:
        return {"hourly": best([]), "steady": best([]), "startup": best([]), "outside_ac_frac": math.nan}
    labels = classify_hours(series, operation)
    total = sum(r[4] for r in series)
    outside = sum(r[4] for r, lab in zip(series, labels) if lab == "off")
    return {"hourly": best(series),
            "steady": best([r for r, lab in zip(series, labels) if lab == "ac"]),
            "startup": best([r for r, lab in zip(series, labels) if lab == "startup"]),
            "outside_ac_frac": outside / total if total > 0 else 0.0}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def parse_sql(path: str | Path, operation: Optional[OperationConfig] = None) -> dict:
    """All columns for one run, as a flat dict (keys = COLUMNS minus run_id).

    operation: the OperationConfig the run was generated with (None = config/operation.yaml).
    """
    path = Path(path)
    op = operation if operation is not None else default_operation()
    con = _connect(path)
    try:
        zones = _zones(con)
        area = sum(a for _, _, a in zones.values())
        abups_area, _ = _tab(con, "AnnualBuildingUtilityPerformanceSummary", "Building Area",
                             "Net Conditioned Building Area", "Area")
        if abs(abups_area - area) > AREA_TOL * area:
            raise OutputError(f"zone area {area:.1f} m2 != ABUPS conditioned area {abups_area:.1f} m2")
        to_kwh_m2 = lambda j: j / J_PER_KWH / area                                  # noqa: E731

        out: dict = {"cond_area_m2": round(area, 3), "n_zones": len(zones),
                     "n_floors": len({f for _, f, _ in zones.values()}),
                     "operation_sha256": op.sha256}
        ver = con.execute("SELECT EnergyPlusVersion FROM Simulations").fetchone()
        m = re.search(r"Version\s+([\d.]+)", ver[0] if ver else "")
        out["ep_version"] = m.group(1) if m else ""

        # -- cooling -------------------------------------------------------
        sup = {k: _per_zone(con, V_SUP_COOL.format(k), zones) for k in ("Total", "Sensible", "Latent")}
        out["cool_supply_total_kwh_m2"] = to_kwh_m2(sum(sup["Total"].values()))
        out["cool_supply_sens_kwh_m2"] = to_kwh_m2(sum(sup["Sensible"].values()))
        out["cool_supply_latent_kwh_m2"] = to_kwh_m2(sum(sup["Latent"].values()))
        out["cool_oa_total_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_OA_COOL, zones).values()))
        zone_cs = _per_zone(con, V_ZONE.format("Sensible", "Cooling"), zones)
        out["cool_sens_kwh_m2"] = to_kwh_m2(sum(zone_cs.values()))
        out["cool_total_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_ZONE.format("Total", "Cooling"), zones).values()))
        out["cool_zone_latent_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_ZONE_LAT, zones).values()))
        ct = out["cool_supply_total_kwh_m2"]
        out["cool_latent_frac"] = out["cool_supply_latent_kwh_m2"] / ct if ct > 0 else 0.0
        out["sys_cool_kwh_m2"] = to_kwh_m2(_total(con, V_DCOOL))
        out["cool_meter_kwh_m2"] = to_kwh_m2(_total(con, V_COOL_METER))

        # -- heating (diagnostics, 2T3-D3) ---------------------------------
        zone_hs = _per_zone(con, V_ZONE.format("Sensible", "Heating"), zones)
        out["heat_sens_kwh_m2"] = to_kwh_m2(sum(zone_hs.values()))
        out["heat_total_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_ZONE.format("Total", "Heating"), zones).values()))
        out["heat_supply_total_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_SUP_HEAT, zones).values()))
        out["sys_heat_kwh_m2"] = to_kwh_m2(_total(con, V_DHEAT))
        out["heat_meter_kwh_m2"] = to_kwh_m2(_total(con, V_HEAT_METER))

        # -- electricity and EUI -------------------------------------------
        out["lights_kwh_m2"] = to_kwh_m2(_total(con, V_LIGHTS))
        out["equip_kwh_m2"] = to_kwh_m2(_total(con, V_EQUIP))
        out["elec_kwh_m2"] = to_kwh_m2(_total(con, V_ELEC))
        out["_zone_lights_kwh_m2"] = to_kwh_m2(sum(_per_zone(con, V_ZONE_LIGHTS, zones).values()))
        site, unit = _tab(con, "AnnualBuildingUtilityPerformanceSummary", "Site and Source Energy",
                          "Total Site Energy", "Energy Per Conditioned Building Area")
        if unit != "MJ/m2":
            raise OutputError(f"ABUPS site energy in {unit!r}, expected MJ/m2")
        out["eui_site_kwh_m2"] = site / 3.6

        # -- peaks (2T3-D1) -------------------------------------------------
        for mode, meter, annual_col in (("cool", V_DCOOL, "sys_cool_kwh_m2"),
                                        ("heat", V_HEAT_METER, "heat_meter_kwh_m2")):
            series = _hourly_series(con, meter)
            if series:
                if len(series) not in (8760, 8784):
                    raise OutputError(f"hourly '{meter}': {len(series)} values, expected 8760")
                _check_calendar(series, op, meter)
                annual = out[annual_col] * J_PER_KWH * area
                hsum = sum(r[4] for r in series)
                if abs(hsum - annual) > HOURLY_SUM_TOL * max(annual, 1.0):
                    raise OutputError(f"hourly '{meter}' sums to {hsum:.4g} J, annual is {annual:.4g} J")
            elif mode == "cool":
                raise OutputError(f"hourly '{meter}' missing (needed for the peak target)")
            pk = hourly_peaks(series, area, op)
            kinds = ("steady", "hourly", "startup") if mode == "cool" else ("steady", "hourly")
            for kind in kinds:
                out[f"peak_{mode}_{kind}_w_m2"], out[f"peak_{mode}_{kind}_at"] = pk[kind]
            if mode == "cool":
                out["cool_outside_ac_frac"] = pk["outside_ac_frac"]

        # -- zone groups ----------------------------------------------------
        for prefix, per_zone in (("zone_cool_supply", sup["Total"]), ("zone_cool_sens", zone_cs),
                                 ("zone_heat_sens", zone_hs)):
            for g in ZONE_GROUPS:
                names = [z for z, (grp, _, _) in zones.items() if grp == g]
                g_area = sum(zones[z][2] for z in names)
                out[f"{prefix}_{g}_kwh_m2"] = sum(per_zone[z] for z in names) / J_PER_KWH / g_area

        # -- daylighting and humidity (information) ------------------------
        for col, name in V_DL.items():
            vals = list(_runperiod(con, name, unit=None, required=False).values())
            out[col] = sum(vals) / len(vals) if vals else math.nan
        rh = list(_runperiod(con, V_RH, unit="%", required=False).values())
        out["rh_mean_pct"] = sum(rh) / len(rh) if rh else math.nan

        # OCCUPIED hours only: with the AC off at night the zones float above 25 C, so the
        # all-hours count is meaningless (Colombo smoke: 4,686 h all hours, 0.5 h occupied).
        for mode, col in (("heat", "During Occupied Heating"), ("cool", "During Occupied Cooling")):
            out[f"unmet_{mode}_h"], _ = _tab(con, "SystemSummary", "Time Setpoint Not Met",
                                             "Facility", col, required=False)
        return out
    except sqlite3.Error as e:
        raise OutputError(f"SQLite error: {e}") from e
    finally:
        con.close()


def consistency_problems(r: dict, allow_outside_ac: bool = False) -> list[str]:
    """Physics/bookkeeping checks that must hold for every valid run (plan item C).

    allow_outside_ac: True for runs made with unoccupied_hvac = setback (2T.5 part C),
    where the plant cools to the setback set-point outside the AC hours by design."""
    p = []
    for k in COLUMNS:
        v = r.get(k)
        if isinstance(v, float) and not math.isnan(v) and v < -1e-9 and k.endswith(("_m2", "_h")):
            p.append(f"{k} negative ({v})")
    # (1) supply-side total = DistrictCooling meter
    if abs(r["cool_supply_total_kwh_m2"] - r["sys_cool_kwh_m2"]) > SUPPLY_METER_TOL * max(r["sys_cool_kwh_m2"], 1):
        p.append(f"supply total cooling {r['cool_supply_total_kwh_m2']:.3f} != DistrictCooling "
                 f"{r['sys_cool_kwh_m2']:.3f}")
    # (2) supply total = sensible + latent
    parts = r["cool_supply_sens_kwh_m2"] + r["cool_supply_latent_kwh_m2"]
    if abs(r["cool_supply_total_kwh_m2"] - parts) > 0.001 * max(r["cool_supply_total_kwh_m2"], 1):
        p.append(f"supply total cooling {r['cool_supply_total_kwh_m2']:.3f} != sensible + latent ({parts:.3f})")
    # (3) EUI = electricity + district cooling + district heating
    eui_parts = r["elec_kwh_m2"] + r["sys_cool_kwh_m2"] + r["sys_heat_kwh_m2"]
    if abs(r["eui_site_kwh_m2"] - eui_parts) > max(0.005 * r["eui_site_kwh_m2"], 0.05):
        p.append(f"EUI {r['eui_site_kwh_m2']:.2f} != elec + district cooling + district heating ({eui_parts:.2f})")
    # (4) electricity = lights + equipment
    if abs(r["elec_kwh_m2"] - r["lights_kwh_m2"] - r["equip_kwh_m2"]) > 0.01 * max(r["elec_kwh_m2"], 1):
        p.append("electricity != lights + equipment (unexpected electric end use)")
    # (5) per-zone lights = InteriorLights meter
    zl = r.get("_zone_lights_kwh_m2")
    if zl is not None and abs(zl - r["lights_kwh_m2"]) > 0.001 * max(r["lights_kwh_m2"], 1):
        p.append(f"zone lights {zl:.3f} != InteriorLights meter {r['lights_kwh_m2']:.3f}")
    # (7) peaks: steady <= all hours; steady peak exists when there is cooling
    if r["cool_supply_total_kwh_m2"] > 0:
        if math.isnan(r["peak_cool_steady_w_m2"]) or r["peak_cool_steady_at"] == "":
            p.append("no steady cooling peak although there is cooling")
        elif r["peak_cool_steady_w_m2"] > r["peak_cool_hourly_w_m2"] + 1e-9:
            p.append("steady cooling peak > all-hours peak")
    # (7b) no cooling outside AC hours - the run used the same operation.yaml as the parser
    f = r.get("cool_outside_ac_frac", math.nan)
    if isinstance(f, float) and not math.isnan(f) and f > OUTSIDE_AC_TOL and not allow_outside_ac:
        p.append(f"{100 * f:.2f} % of cooling outside the AC hours of operation.yaml "
                 "(run made with other office hours?)")
    if r["cool_supply_total_kwh_m2"] + 1e-6 < r["cool_supply_sens_kwh_m2"]:
        p.append("total cooling < sensible cooling")
    if r["heat_total_kwh_m2"] + 1e-6 < r["heat_sens_kwh_m2"]:
        p.append("total heating < sensible heating")
    if sum(r[f"zone_cool_supply_{g}_kwh_m2"] for g in ZONE_GROUPS) <= 0 and r["cool_supply_total_kwh_m2"] > 0:
        p.append("zone cooling all zero but building cooling > 0")
    return p


def consistency_warnings(r: dict) -> list[str]:
    """Unexpected but possible results: the run is kept, the pilot/campaign report shows them."""
    w = []
    if r["sys_heat_kwh_m2"] > HEATING_WARN_KWH_M2:
        w.append(f"heating {r['sys_heat_kwh_m2']:.2f} kWh/m2 (expected ~0, decision 2T3-D3)")
    if isinstance(r.get("unmet_cool_h"), float) and r["unmet_cool_h"] > UNMET_COOL_WARN_H:
        w.append(f"cooling set-point not met {r['unmet_cool_h']:.1f} occupied h")
    return w


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return v


def parse_batch(batch_dir: str | Path, operation: Optional[OperationConfig] = None
                ) -> tuple[list[dict], list[dict]]:
    """Parse every run logged 'ok' in <batch>/run_log.csv -> results.csv
    (+ results_errors.csv, results_warnings.csv). Returns (results, errors).

    operation None -> <batch>/operation.yaml (the copy the batch runner made when the
    batch was simulated), else config/operation.yaml (batches made before 2T.5)."""
    batch_dir = Path(batch_dir)
    if operation is None and (batch_dir / "operation.yaml").exists():
        from idf_generator.operation.operation import load_operation
        operation = load_operation(batch_dir / "operation.yaml")
    allow_outside = (operation or default_operation()).unoccupied_hvac != "off"
    log = batch_dir / "run_log.csv"
    if not log.exists():
        raise OutputError(f"{log} not found - run the batch runner first")
    with log.open(newline="") as fh:
        latest = {r["run_id"]: r for r in csv.DictReader(fh)}
    ok_ids = sorted(rid for rid, r in latest.items() if r["status"] == "ok")
    results, errors, warnings = [], [], []
    for rid in ok_ids:
        try:
            r = {"run_id": rid, **parse_sql(batch_dir / rid / "eplusout.sql", operation)}
            probs = consistency_problems(r, allow_outside_ac=allow_outside)
            if probs:
                errors.append({"run_id": rid, "error": "; ".join(probs)})
            warns = consistency_warnings(r)
            if warns:
                warnings.append({"run_id": rid, "warning": "; ".join(warns)})
            results.append(r)
        except OutputError as e:
            errors.append({"run_id": rid, "error": str(e)})
    with (batch_dir / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: _fmt(r.get(k, math.nan)) for k in COLUMNS} for r in results)
    for name, rows, field in (("results_errors.csv", errors, "error"),
                              ("results_warnings.csv", warnings, "warning")):
        with (batch_dir / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["run_id", field])
            w.writeheader()
            w.writerows(rows)
    return results, errors


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    target = Path(argv[0])
    if target.is_file():
        r = parse_sql(target)
        for k in COLUMNS[1:]:
            v = r[k]
            print(f"  {k:30} {v:12.3f}" if isinstance(v, float) else f"  {k:30} {v!s:>12}")
        probs, warns = consistency_problems(r), consistency_warnings(r)
        print("consistency: OK" if not probs else "consistency PROBLEMS:\n  " + "\n  ".join(probs))
        if warns:
            print("warnings:\n  " + "\n  ".join(warns))
        return 0 if not probs else 1
    results, errors = parse_batch(target)
    print(f"{target}: {len(results)} runs parsed -> results.csv;  {len(errors)} problems -> results_errors.csv")
    for e in errors[:20]:
        print(f"  {e['run_id']}: {e['error']}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
