"""
daylighting.py - Daylight dimming in the perimeter zones (generator v2, item d).

Study 2 adds daylighting controls so that windows and their visible
transmittance (VT) have a lighting benefit as well as a solar-heat cost.
Without them an optimiser would always push the window-to-wall ratio to its
minimum. Plan: claude/Phase2T.2_Execution_Plan.md (decision 2T2-D4).

WHAT IS MODELLED
----------------
  One Daylighting:ReferencePoint (a light sensor) and one
  Daylighting:Controls object per PERIMETER zone on every floor; core zones
  get none (no windows; > 4.57 m from the facade).

  Sensor position: centre of the zone's length, at sensor_depth_fraction of
  the perimeter depth from the facade (operation.yaml; 0.5 = 2.29 m), at
  work-plane height above that floor (reference_height_m, 0.8 m).
  Control: continuous dimming to keep operation.yaml illuminance_lux (500 lux,
  EEBC 2021 App. 6, general offices) at the sensor; lights cannot dim below
  minimum_light_output_fraction (0.2) and then draw
  minimum_input_power_fraction (0.3) of full power (EnergyPlus defaults).
  The sensor controls all the lights of its zone (fraction 1.0): the whole
  perimeter zone lies within 6 m of the window, where EEBC 2021 s9.3.4.1
  makes daylight control mandatory.
  Method: SplitFlux (EnergyPlus default, fast; interior reflections by the
  split-flux method, no Radiance). The glare reference point is the same
  sensor, looking towards the window (reported only; no glare control), which
  also avoids an EnergyPlus warning per control object.

SWITCH: daylighting.enabled (operation.yaml). Training data: true (EEBC 2021
s9.3.4.1 requires daylight control in new buildings; it is still uncommon in
existing Sri Lankan offices). The pilot runs false for comparison.

SMOKE-RUN FINDING (2 Dec 2026, Colombo): with the sensor at mid-depth the
perimeter zones exceed 500 lux nearly all office hours even at WWR 0.10, so
lights sit at the minimum power fraction and VT/WWR change lighting energy by
< 2 %. Moving the sensor to the back of the zone widens the spread (WWR 0.10:
+12 % lighting). See claude/Phase2T.2_Execution_Plan.md (D4).

COORDINATES
-----------
GlobalGeometryRules uses Coordinate_System = Relative and (default)
Daylighting_Reference_Point_Coordinate_System = Relative; every zone origin
is (0, 0, 0), so the building-relative footprint coordinates of geometry.py
are used directly and rotate with Building North Axis.
    South zone: (L/2, f d)       North zone: (L/2, W - f d)
    West zone:  (f d, W/2)       East zone:  (L - f d, W/2)
with L, W = building length/width, d = perimeter depth and
f = sensor_depth_fraction (decision 2T2-D4: 0.94, back of the zone). View direction for glare (clockwise from the
zone y-axis, i.e. building north): South 180, East 90, North 0, West 270.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..geometry.geometry import BuildingGeometry
    from ..operation.operation import OperationConfig

PERIMETER_ROLES = ("North", "East", "South", "West")


@dataclass(frozen=True)
class ReferencePointSpec:
    """Daylighting:ReferencePoint (one light sensor)."""
    name: str
    zone_name: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class DaylightingControlSpec:
    """Daylighting:Controls for one zone, single reference point."""
    name: str
    zone_name: str
    reference_point_name: str
    illuminance_setpoint: float          # lux
    glare_azimuth_deg: float = 0.0       # view direction towards the window
    fraction_controlled: float = 1.0
    method: str = "SplitFlux"
    control_type: str = "Continuous"
    minimum_input_power_fraction: float = 0.3
    minimum_light_output_fraction: float = 0.2


@dataclass(frozen=True)
class DaylightingSet:
    reference_points: tuple[ReferencePointSpec, ...]
    controls: tuple[DaylightingControlSpec, ...]


# View direction towards the facade, degrees clockwise from the zone y-axis.
GLARE_AZIMUTH = {"North": 0.0, "East": 90.0, "South": 180.0, "West": 270.0}


def sensor_xy(role: str, length: float, width: float, perim_depth: float,
              depth_fraction: float = 0.5) -> tuple[float, float]:
    """Plan position of the sensor of a perimeter zone (building-relative)."""
    if not 0.0 < depth_fraction < 1.0:
        raise ValueError(f"depth_fraction must be in (0, 1), got {depth_fraction}")
    dist = perim_depth * depth_fraction
    positions = {
        "South": (length / 2.0, dist),
        "North": (length / 2.0, width - dist),
        "West": (dist, width / 2.0),
        "East": (length - dist, width / 2.0),
    }
    if role not in positions:
        raise ValueError(f"no daylight sensor for zone role {role!r}")
    return positions[role]


def build_daylighting(geometry: "BuildingGeometry", operation: "OperationConfig") -> DaylightingSet:
    """One reference point + one continuous-dimming control per perimeter zone;
    empty set when operation.yaml daylighting.enabled is false."""
    points: list[ReferencePointSpec] = []
    controls: list[DaylightingControlSpec] = []
    if not operation.daylight_enabled:
        return DaylightingSet(reference_points=(), controls=())
    for zone in geometry.zones:
        if zone.role not in PERIMETER_ROLES:
            continue
        x, y = sensor_xy(zone.role, geometry.length, geometry.width, geometry.perim_depth,
                         operation.daylight_sensor_depth_fraction)
        z = zone.footprint[0][2] + operation.daylight_height_m
        rp = ReferencePointSpec(name=f"{zone.name}_DaylightRefPt", zone_name=zone.name,
                                x=x, y=y, z=z)
        points.append(rp)
        controls.append(DaylightingControlSpec(
            name=f"{zone.name}_DaylightCtrl",
            zone_name=zone.name,
            reference_point_name=rp.name,
            illuminance_setpoint=operation.daylight_lux,
            glare_azimuth_deg=GLARE_AZIMUTH[zone.role],
            minimum_input_power_fraction=operation.daylight_min_power_fraction,
            minimum_light_output_fraction=operation.daylight_min_light_fraction,
        ))
    return DaylightingSet(reference_points=tuple(points), controls=tuple(controls))
