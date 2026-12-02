"""
operation.py - Load and validate config/operation.yaml (generator v2, Study 2).

The operation file is the single source of truth for how the office is run:
set-points, humidity limit, AC hours, occupancy/lighting/equipment profiles,
infiltration multipliers and daylighting settings. internal_loads.py, hvac.py
and the daylighting module read an OperationConfig; nothing is hard-coded
there. Plan: claude/Phase2T.2_Execution_Plan.md (decisions 2T2-D2..D5, D8).

PUBLIC API
----------
    load_operation(path=None) -> OperationConfig
        path None -> simulation/config/operation.yaml
    default_operation() -> OperationConfig     (cached load of the default file)

    OperationConfig.ac_window(day_type) -> (start_h, end_h) or None
    OperationConfig.profile(name, day_type) -> tuple[(until "HH:MM", value)]
    OperationConfig.active_day_types -> ("weekday", "saturday", "off_day")
        or ("weekday", "off_day") when saturday_mode = off

Every rule that could silently change results is checked at load time and
raises OperationConfigError with the offending key.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "operation.yaml"

SCHEMA_VERSION = 1
DAY_TYPES = ("weekday", "saturday", "off_day")
PROFILE_NAMES = ("occupancy", "lighting", "equipment")
UNOCCUPIED_MODES = ("off", "setback")
SATURDAY_MODES = ("half_day", "off")

_TIME_RE = re.compile(r"^([01]\d|2[0-4]):([0-5]\d)$")


class OperationConfigError(ValueError):
    """Invalid config/operation.yaml content."""


Profile = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class OperationConfig:
    cooling_c: float
    heating_c: float
    unoccupied_hvac: str                 # "off" | "setback"
    setback_cooling_c: float
    setback_heating_c: float
    dehumidify_above_rh: float           # % RH
    saturday_mode: str                   # "half_day" | "off"
    ac_hours: dict[str, tuple[str, str]]          # weekday, saturday
    profiles: dict[str, dict[str, Profile]]       # name -> day type -> profile
    infiltration_ac_on: float
    infiltration_ac_off: float
    daylight_enabled: bool
    daylight_lux: float
    daylight_height_m: float
    daylight_sensor_depth_fraction: float
    daylight_min_power_fraction: float
    daylight_min_light_fraction: float
    source_path: str
    sha256: str

    @property
    def active_day_types(self) -> tuple[str, ...]:
        return DAY_TYPES if self.saturday_mode == "half_day" else ("weekday", "off_day")

    def ac_window(self, day_type: str) -> Optional[tuple[float, float]]:
        """AC-on window in decimal hours, or None (off day / Saturday off)."""
        if day_type == "off_day" or (day_type == "saturday" and self.saturday_mode == "off"):
            return None
        start, end = self.ac_hours[day_type]
        return to_hours(start), to_hours(end)

    def profile(self, name: str, day_type: str) -> Profile:
        """Profile used on that day; Saturday follows off_day when saturday_mode = off."""
        if day_type == "saturday" and self.saturday_mode == "off":
            day_type = "off_day"
        return self.profiles[name][day_type]


# ---------- Public loaders ----------

def load_operation(path: Optional[str | Path] = None) -> OperationConfig:
    p = Path(path) if path is not None else DEFAULT_PATH
    raw_bytes = p.read_bytes()
    raw = yaml.safe_load(raw_bytes)
    if not isinstance(raw, dict):
        raise OperationConfigError(f"{p}: top level must be a mapping")
    return _parse(raw, str(p), hashlib.sha256(raw_bytes).hexdigest())


@lru_cache(maxsize=1)
def default_operation() -> OperationConfig:
    return load_operation(DEFAULT_PATH)


def to_hours(t: str) -> float:
    m = _TIME_RE.match(t) if isinstance(t, str) else None
    if not m or (m.group(1) == "24" and m.group(2) != "00"):
        raise OperationConfigError(f"time {t!r} is not 'HH:MM' (00:00-24:00)")
    return int(m.group(1)) + int(m.group(2)) / 60.0


# ---------- Parsing and validation ----------

def _parse(raw: dict[str, Any], src: str, sha: str) -> OperationConfig:
    ver = _get(raw, "metadata", "schema_version")
    if ver != SCHEMA_VERSION:
        raise OperationConfigError(f"metadata.schema_version {ver!r} != {SCHEMA_VERSION}")

    cooling = _num(raw, "setpoints", "cooling_c", lo=18.0, hi=30.0)
    heating = _num(raw, "setpoints", "heating_c", lo=10.0, hi=25.0)
    if not heating < cooling:
        raise OperationConfigError(f"setpoints: heating {heating} must be below cooling {cooling}")

    mode = _get(raw, "unoccupied_hvac")
    if mode not in UNOCCUPIED_MODES:      # note: unquoted YAML off is boolean False
        raise OperationConfigError(f"unoccupied_hvac must be one of {UNOCCUPIED_MODES} "
                                   f"(quote it in YAML), got {mode!r}")
    sb_cool = _num(raw, "setback", "cooling_c", lo=cooling, hi=40.0)
    sb_heat = _num(raw, "setback", "heating_c", lo=5.0, hi=heating)
    if not (sb_heat <= heating and sb_cool >= cooling):
        raise OperationConfigError("setback values must be looser than the occupied set-points")

    rh = _num(raw, "humidity", "dehumidify_above_rh", lo=40.0, hi=90.0)

    sat = _get(raw, "saturday_mode")
    if sat not in SATURDAY_MODES:
        raise OperationConfigError(f"saturday_mode must be one of {SATURDAY_MODES}, got {sat!r}")

    ac_hours: dict[str, tuple[str, str]] = {}
    for dt in ("weekday", "saturday"):
        pair = _get(raw, "ac_hours", dt)
        if not (isinstance(pair, list) and len(pair) == 2):
            raise OperationConfigError(f"ac_hours.{dt} must be [start, end]")
        s, e = to_hours(pair[0]), to_hours(pair[1])
        if not 0.0 <= s < e <= 24.0:
            raise OperationConfigError(f"ac_hours.{dt}: start {pair[0]} must be before end {pair[1]}")
        ac_hours[dt] = (pair[0], pair[1])

    profiles: dict[str, dict[str, Profile]] = {}
    for name in PROFILE_NAMES:
        profiles[name] = {dt: _profile(_get(raw, name, dt), f"{name}.{dt}") for dt in DAY_TYPES}

    cfg = OperationConfig(
        cooling_c=cooling, heating_c=heating, unoccupied_hvac=mode,
        setback_cooling_c=sb_cool, setback_heating_c=sb_heat,
        dehumidify_above_rh=rh, saturday_mode=sat, ac_hours=ac_hours,
        profiles=profiles,
        infiltration_ac_on=_num(raw, "infiltration", "ac_on", lo=0.0, hi=1.0),
        infiltration_ac_off=_num(raw, "infiltration", "ac_off", lo=0.0, hi=1.0),
        daylight_enabled=_bool(raw, "daylighting", "enabled"),
        daylight_lux=_num(raw, "daylighting", "illuminance_lux", lo=100.0, hi=2000.0),
        daylight_height_m=_num(raw, "daylighting", "reference_height_m", lo=0.5, hi=1.2),
        daylight_sensor_depth_fraction=_num(raw, "daylighting", "sensor_depth_fraction",
                                            lo=0.1, hi=0.95),
        daylight_min_power_fraction=_num(raw, "daylighting", "minimum_input_power_fraction",
                                         lo=0.0, hi=1.0),
        daylight_min_light_fraction=_num(raw, "daylighting", "minimum_light_output_fraction",
                                         lo=0.0, hi=1.0),
        source_path=src, sha256=sha,
    )
    _check_people_only_when_ac_on(cfg)
    return cfg


def _check_people_only_when_ac_on(cfg: OperationConfig) -> None:
    """Occupants may be present only while the AC is available (no one sits in
    an uncooled office in the model; also keeps outdoor air tied to people)."""
    for dt in DAY_TYPES:
        # Checked against the file's own AC hours whatever saturday_mode is,
        # so switching the mode can never make a profile invalid.
        window = (None if dt == "off_day"
                  else (to_hours(cfg.ac_hours[dt][0]), to_hours(cfg.ac_hours[dt][1])))
        prev = 0.0
        for until, value in cfg.profiles["occupancy"][dt]:
            end = to_hours(until)
            if value > 0:
                if window is None or prev < window[0] - 1e-9 or end > window[1] + 1e-9:
                    raise OperationConfigError(
                        f"occupancy.{dt}: people ({value}) between {prev:g} h and {end:g} h "
                        f"outside the AC hours {window}")
            prev = end


def _profile(items: Any, where: str) -> Profile:
    if not isinstance(items, list) or not items:
        raise OperationConfigError(f"{where}: must be a non-empty list of [until, value]")
    out: list[tuple[str, float]] = []
    prev = 0.0
    for it in items:
        if not (isinstance(it, list) and len(it) == 2):
            raise OperationConfigError(f"{where}: entry {it!r} must be [until, value]")
        until, value = it
        h = to_hours(until)
        if h <= prev:
            raise OperationConfigError(f"{where}: time {until} is not after the previous one")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise OperationConfigError(f"{where}: value {value!r} at {until} not a fraction in [0, 1]")
        out.append((until, float(value)))
        prev = h
    if out[-1][0] != "24:00":
        raise OperationConfigError(f"{where}: last time must be 24:00, got {out[-1][0]}")
    return tuple(out)


def _get(raw: dict[str, Any], *keys: str) -> Any:
    node: Any = raw
    for i, k in enumerate(keys):
        if not isinstance(node, dict) or k not in node:
            raise OperationConfigError(f"missing key {'.'.join(keys[:i + 1])}")
        node = node[k]
    return node


def _bool(raw: dict[str, Any], *keys: str) -> bool:
    v = _get(raw, *keys)
    if not isinstance(v, bool):
        raise OperationConfigError(f"{'.'.join(keys)} must be true or false, got {v!r}")
    return v


def _num(raw: dict[str, Any], *keys: str, lo: float, hi: float) -> float:
    v = _get(raw, *keys)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise OperationConfigError(f"{'.'.join(keys)} must be a number, got {v!r}")
    if not lo <= v <= hi:
        raise OperationConfigError(f"{'.'.join(keys)}={v} outside [{lo}, {hi}]")
    return float(v)
