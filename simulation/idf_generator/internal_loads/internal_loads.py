"""
internal_loads.py - Fixed internal loads, schedules, and operations.

This module declares ALL internal-load parameters and operational
schedules that are held constant across simulations. None of these are
sampled - the design space covers envelope, geometry and fenestration.

STUDY 2 (generator v2, Dec 2026) - item (f) of claude/Phase2T.2_Execution_Plan.md.
Schedules, set-points and the off-hours rule now come from
config/operation.yaml (via idf_generator.operation). Only the per-area
densities below stay fixed in code (DOE Medium Office values; EEBC 2021
Table 9.4-1 office LPD = 6.9 W/m2, Table 6.3-1 fresh air ~ DOE values).

The single sampled parameter related to operations (infiltration rate,
in ACH at 50 Pa) is NOT in this module. Its rate is applied to per-zone
ZoneInfiltration:DesignFlowRate objects in generator.py, multiplied by
the infiltration *schedule* defined here.

FIXED VALUES
------------
  Occupant density:          0.0538 people/m^2   (1 per 18.6 m^2, DOE)
  Lighting power density:    6.9    W/m^2        (ASHRAE 90.1-2019 = EEBC office)
  Equipment power density:   6.78   W/m^2        (DOE prototype)
  Activity level:            120    W/person     (ASHRAE 55 seated work)
  Outdoor air per person:    0.0025 m^3/s        (ASHRAE 62.1, office)
  Outdoor air per area:      0.0003 m^3/s/m^2    (ASHRAE 62.1, office)

SCHEDULES PRODUCED (from config/operation.yaml)
-----------------------------------------------
  OfficeOccupancy        - 0..1 fraction of design occupancy
  OfficeLighting         - 0..1 fraction of design LPD (before daylight dimming)
  OfficeEquipment        - 0..1 fraction of design EPD
  OfficeActivity         - W/person (constant 120)
  HeatingSetpoint        - occupied value in AC hours, setback value outside
  CoolingSetpoint        - occupied value in AC hours, setback value outside
  InfiltrationSchedule   - ac_on multiplier in AC hours, ac_off outside
  HVACAvailability       - 1 in AC hours, 0 outside (unoccupied_hvac = off);
                           constant 1 (unoccupied_hvac = setback)

Day types: weekday -> Weekdays + SummerDesignDay + WinterDesignDay;
saturday -> Saturday (only when saturday_mode = half_day); off_day ->
AllOtherDays (Sunday, holidays, custom days; also Saturday when
saturday_mode = off). Outside the AC hours with unoccupied_hvac = off the
set-point schedules hold the setback values; they have no effect because
the system is unavailable, but keep the thermostat well defined.

DOWNSTREAM USE
--------------
hvac.py reads the set-point and availability schedule names and the
operation config (humidity limit). generator.py creates one People,
Lights, ElectricEquipment and ZoneInfiltration object per zone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..operation.operation import OperationConfig, default_operation, to_hours


# ============================================================
# Fixed values (exported as module-level constants for reuse)
# ============================================================

OCCUPANT_DENSITY = 0.0538           # people/m^2
LIGHTING_POWER_DENSITY = 6.9        # W/m^2
EQUIPMENT_POWER_DENSITY = 6.78      # W/m^2
ACTIVITY_LEVEL = 120.0              # W/person (ASHRAE 55, seated)
OA_PER_PERSON = 0.0025              # m^3/s per person
OA_PER_AREA = 0.0003                # m^3/s per m^2

# Occupied set-points of the DEFAULT operation file, for downstream readers
# (surrogate/climate_indices.py). The generator itself always uses the
# OperationConfig it is given.
HEATING_SETPOINT_OCCUPIED = default_operation().heating_c
COOLING_SETPOINT_OCCUPIED = default_operation().cooling_c


# ============================================================
# Data classes
# ============================================================

@dataclass(frozen=True)
class ScheduleTypeLimitsSpec:
    """
    EnergyPlus ScheduleTypeLimits object. Validates that schedule values
    fall within allowed ranges. Required for every Schedule:Compact.
    """
    name: str
    lower_limit: float | None = None
    upper_limit: float | None = None
    numeric_type: str = "Continuous"
    unit_type: str = "Dimensionless"


@dataclass(frozen=True)
class ScheduleInterval:
    """
    One (until_time, value) entry in a day pattern. Interpreted as:
    'this value applies from the previous Until time up to until_time'.
    """
    until_time: str      # "HH:MM" 24-hour
    value: float


@dataclass(frozen=True)
class ScheduleDayPattern:
    """
    One 'For: <day_types>' block in a Schedule:Compact. The intervals
    must end at 24:00 to fully cover one day.
    """
    day_types: tuple[str, ...]
    intervals: tuple[ScheduleInterval, ...]


@dataclass(frozen=True)
class ScheduleSpec:
    """EnergyPlus Schedule:Compact object, valid for the full year."""
    name: str
    schedule_type_limits: str        # name of a ScheduleTypeLimitsSpec
    day_patterns: tuple[ScheduleDayPattern, ...]
    through_date: str = "12/31"


@dataclass(frozen=True)
class InternalLoadsSet:
    """Complete fixed loads + schedules for one simulation."""
    # Densities and rates
    occupant_density: float
    lighting_power_density: float
    equipment_power_density: float
    activity_level: float
    oa_per_person: float
    oa_per_area: float

    # Schedule definitions
    schedule_type_limits: tuple[ScheduleTypeLimitsSpec, ...]
    schedules: tuple[ScheduleSpec, ...]

    # Named references (consumed by hvac.py and generator.py)
    occupancy_schedule_name: str
    lighting_schedule_name: str
    equipment_schedule_name: str
    activity_schedule_name: str
    heating_setpoint_schedule_name: str
    cooling_setpoint_schedule_name: str
    infiltration_schedule_name: str
    hvac_availability_schedule_name: str

    # The operation settings these schedules were built from
    operation: OperationConfig

    def schedule_by_name(self, name: str) -> ScheduleSpec:
        for s in self.schedules:
            if s.name == name:
                return s
        raise KeyError(f"Schedule {name!r} not in InternalLoadsSet")

    def type_limits_by_name(self, name: str) -> ScheduleTypeLimitsSpec:
        for t in self.schedule_type_limits:
            if t.name == name:
                return t
        raise KeyError(f"ScheduleTypeLimits {name!r} not in InternalLoadsSet")


# ============================================================
# Schedule type limits (4 distinct types used)
# ============================================================

_FRACTION_LIMITS = ScheduleTypeLimitsSpec(
    name="Fraction", lower_limit=0.0, upper_limit=1.0,
    numeric_type="Continuous", unit_type="Dimensionless",
)
_TEMPERATURE_LIMITS = ScheduleTypeLimitsSpec(
    name="Temperature", lower_limit=-60.0, upper_limit=100.0,
    numeric_type="Continuous", unit_type="Temperature",
)
_ACTIVITY_LIMITS = ScheduleTypeLimitsSpec(
    name="ActivityLevel", lower_limit=0.0,
    numeric_type="Continuous", unit_type="ActivityLevel",
)
_ONOFF_LIMITS = ScheduleTypeLimitsSpec(
    name="OnOff", lower_limit=0.0, upper_limit=1.0,
    numeric_type="Discrete", unit_type="Dimensionless",
)


# ============================================================
# EnergyPlus day-type groups
# ============================================================

EPLUS_DAY_TYPES: dict[str, tuple[str, ...]] = {
    "weekday": ("Weekdays", "SummerDesignDay", "WinterDesignDay"),
    "saturday": ("Saturday",),
    "off_day": ("AllOtherDays",),
}
_ALL_DAYS = ("AllDays",)


# ============================================================
# Schedule builders
# ============================================================

def _profile_schedule(name: str, op: OperationConfig, profile_name: str) -> ScheduleSpec:
    return ScheduleSpec(
        name=name,
        schedule_type_limits="Fraction",
        day_patterns=tuple(
            ScheduleDayPattern(
                day_types=EPLUS_DAY_TYPES[dt],
                intervals=tuple(ScheduleInterval(u, v) for u, v in op.profile(profile_name, dt)),
            )
            for dt in op.active_day_types
        ),
    )


def _window_intervals(window: Optional[tuple[float, float]], start: str, end: str,
                      on: float, off: float) -> tuple[ScheduleInterval, ...]:
    """'off' before start, 'on' from start to end, 'off' after; None -> 'off' all day."""
    if window is None:
        return (ScheduleInterval("24:00", off),)
    out: list[ScheduleInterval] = []
    if window[0] > 0.0:
        out.append(ScheduleInterval(start, off))
    out.append(ScheduleInterval(end, on))
    if window[1] < 24.0:
        out.append(ScheduleInterval("24:00", off))
    return tuple(out)


def _ac_schedule(name: str, limits: str, op: OperationConfig, on: float, off: float,
                 always_on: bool = False) -> ScheduleSpec:
    if always_on:
        return ScheduleSpec(name=name, schedule_type_limits=limits,
                            day_patterns=(ScheduleDayPattern(_ALL_DAYS, (ScheduleInterval("24:00", on),)),))
    patterns = []
    for dt in op.active_day_types:
        window = op.ac_window(dt)
        start, end = op.ac_hours.get(dt, ("00:00", "24:00"))
        patterns.append(ScheduleDayPattern(EPLUS_DAY_TYPES[dt],
                                           _window_intervals(window, start, end, on, off)))
    return ScheduleSpec(name=name, schedule_type_limits=limits, day_patterns=tuple(patterns))


def _activity_schedule() -> ScheduleSpec:
    return ScheduleSpec(
        name="OfficeActivity",
        schedule_type_limits="ActivityLevel",
        day_patterns=(ScheduleDayPattern(_ALL_DAYS, (ScheduleInterval("24:00", ACTIVITY_LEVEL),)),),
    )


# ============================================================
# Top-level API
# ============================================================

def build_internal_loads(operation: Optional[OperationConfig] = None) -> InternalLoadsSet:
    """
    Build the InternalLoadsSet from the fixed densities and an operation config.

    operation : OperationConfig; None -> config/operation.yaml.
    """
    op = operation if operation is not None else default_operation()

    occupancy = _profile_schedule("OfficeOccupancy", op, "occupancy")
    lighting = _profile_schedule("OfficeLighting", op, "lighting")
    equipment = _profile_schedule("OfficeEquipment", op, "equipment")
    activity = _activity_schedule()
    heating = _ac_schedule("HeatingSetpoint", "Temperature", op,
                           on=op.heating_c, off=op.setback_heating_c)
    cooling = _ac_schedule("CoolingSetpoint", "Temperature", op,
                           on=op.cooling_c, off=op.setback_cooling_c)
    infiltration = _ac_schedule("InfiltrationSchedule", "Fraction", op,
                                on=op.infiltration_ac_on, off=op.infiltration_ac_off)
    availability = _ac_schedule("HVACAvailability", "OnOff", op, on=1.0, off=0.0,
                                always_on=(op.unoccupied_hvac == "setback"))

    return InternalLoadsSet(
        occupant_density=OCCUPANT_DENSITY,
        lighting_power_density=LIGHTING_POWER_DENSITY,
        equipment_power_density=EQUIPMENT_POWER_DENSITY,
        activity_level=ACTIVITY_LEVEL,
        oa_per_person=OA_PER_PERSON,
        oa_per_area=OA_PER_AREA,
        schedule_type_limits=(_FRACTION_LIMITS, _TEMPERATURE_LIMITS,
                              _ACTIVITY_LIMITS, _ONOFF_LIMITS),
        schedules=(occupancy, lighting, equipment, activity,
                   heating, cooling, infiltration, availability),
        occupancy_schedule_name=occupancy.name,
        lighting_schedule_name=lighting.name,
        equipment_schedule_name=equipment.name,
        activity_schedule_name=activity.name,
        heating_setpoint_schedule_name=heating.name,
        cooling_setpoint_schedule_name=cooling.name,
        infiltration_schedule_name=infiltration.name,
        hvac_availability_schedule_name=availability.name,
        operation=op,
    )


def schedule_value_at(spec: ScheduleSpec, eplus_day_type: str, hour: float) -> float:
    """Value of a schedule at decimal hour (0 <= hour < 24) on a day type.
    Used by tests and later by the parser's transition-hour rule (2T.3)."""
    for dp in spec.day_patterns:
        if eplus_day_type in dp.day_types or "AllDays" in dp.day_types:
            break
    else:
        dp = next(d for d in spec.day_patterns if "AllOtherDays" in d.day_types)
    for iv in dp.intervals:
        if hour < to_hours(iv.until_time):
            return iv.value
    return dp.intervals[-1].value
