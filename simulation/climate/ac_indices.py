"""
ac_indices.py - AC-hour climate indices: the 4 climate inputs of the Study 2 dataset (schema 3).

Revision of 2T.7 (decided in 3T.2, claude/Phase3T.2_Execution_Plan.md, 3T2-D1..D3): each weather
station is described by 4 numbers summed over the hours the office AC actually runs
(config/operation.yaml), against the room the AC holds (cooling set-point 25 degC, 55 % RH).
No fitted constants: a new site needs only its EPW file and the operation file.

AC hours (from the generator's own operation loader, so the weights equal what EnergyPlus ran):
    weekday Mon-Fri 08:00-17:30, Saturday 08:00-13:00 (saturday_mode half_day), none on Sundays and
    the 18 holidays of the 2026 reference year; the year starts on the weekday of 1 January of the
    reference year (2026: Thursday), as the RunPeriod. EPW hours are hour-ENDING: hour h covers
    (h-1, h], so each hour is weighted by the part of it inside the AC window (17:00-18:00 -> 0.5).
    2026: 247 weekdays x 9.5 h + 48 Saturdays x 5 h = 2,586.5 AC hours.

Inputs (INPUT_COLUMNS), w = AC-hour weight:
    ac_enth_excess   sum w * max(0, h_out - h_room)   kJ/kg.h   outdoor-air heat + moisture above room air
                                                               (fresh-air and leakage load)
    ac_cool_dh25     sum w * max(0, T_out - T_room)    K.h      heat through walls, roof and glass
    ac_ghi           sum w * GHI / 1000                kWh/m2   sun during office hours
    ac_mean_wind     sum w * wind / sum w              m/s      drives leakage while the AC runs
Reported only (DIAGNOSTIC_COLUMNS):
    ac_latent_excess sum w * max(0, W_out - W_room) * 2501     kJ/kg.h   moisture part
    ac_mean_dbt      sum w * T_out / sum w                     degC
    night_mean_dbt   mean T_out over hours with w = 0          degC      (heat soak before start-up)

Psychrometrics: ASHRAE Handbook - Fundamentals (2017) ch. 1: saturation pressure eqs. (5)-(6)
(Hyland-Wexler), humidity ratio eq. (20) with the hourly EPW station pressure, enthalpy eq. (32).
Outdoor humidity from the EPW dew point; room air at T_room / RH_ROOM at the same pressure.

    from climate.ac_indices import indices_from_epw, station_table
    station_table(["colombo", "kandy"])        # DataFrame, index climate_key, INDEX_COLUMNS

Run (from simulation/):  python climate/ac_indices.py        # table for every registered station
"""

from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from climate.climate_features import load_climate_registry          # noqa: E402
from climate.epw_parser import EPWData, parse_epw                    # noqa: E402
from idf_generator.operation.operation import OperationConfig, default_operation  # noqa: E402

EPW_DIR = ROOT / "climate" / "epw_files"
RH_ROOM = 0.55                     # 3T2-D1: centre of the EEBC 2021 s6.3.2.2 band (55 +/- 10 % RH)
H_FG0 = 2501.0                     # kJ/kg, latent heat of vaporisation at 0 degC
CP_DA, CP_WV = 1.006, 1.86         # kJ/kg.K, dry air and water vapour
MW_RATIO = 0.621945                # molar-mass ratio water / dry air
N_HOURS = 8760

INPUT_COLUMNS = ["ac_enth_excess", "ac_cool_dh25", "ac_ghi", "ac_mean_wind"]
DIAGNOSTIC_COLUMNS = ["ac_latent_excess", "ac_mean_dbt", "night_mean_dbt"]
INDEX_COLUMNS = INPUT_COLUMNS + DIAGNOSTIC_COLUMNS
UNITS = {"ac_enth_excess": "kJ/kg·h (AC hours, above 25 °C / 55 % RH room air)",
         "ac_cool_dh25": "°C·h (AC hours, base 25 °C)", "ac_ghi": "kWh/m² (AC hours)",
         "ac_mean_wind": "m/s (AC-hour mean)", "ac_latent_excess": "kJ/kg·h (AC hours)",
         "ac_mean_dbt": "°C (AC-hour mean)", "night_mean_dbt": "°C (mean outside AC hours)"}


# ----------------------------------------------------------------------------
# Psychrometrics (vectorised, SI)
# ----------------------------------------------------------------------------

def saturation_pressure(t_c) -> np.ndarray:
    """Saturation vapour pressure (Pa) over ice (t < 0 degC) or liquid water; ASHRAE 2017 ch. 1 eqs. (5)-(6)."""
    t = np.asarray(t_c, dtype=float) + 273.15
    ice = (-5.6745359e3 / t + 6.3925247 - 9.677843e-3 * t + 6.2215701e-7 * t ** 2
           + 2.0747825e-9 * t ** 3 - 9.484024e-13 * t ** 4 + 4.1635019 * np.log(t))
    water = (-5.8002206e3 / t + 1.3914993 - 4.8640239e-2 * t + 4.1764768e-5 * t ** 2
             - 1.4452093e-8 * t ** 3 + 6.5459673 * np.log(t))
    return np.exp(np.where(t < 273.15, ice, water))


def humidity_ratio(p_w, p_atm) -> np.ndarray:
    """Humidity ratio W (kg water / kg dry air) from vapour and total pressure (Pa); eq. (20)."""
    p_w, p_atm = np.asarray(p_w, dtype=float), np.asarray(p_atm, dtype=float)
    return MW_RATIO * p_w / (p_atm - p_w)


def enthalpy(t_c, w) -> np.ndarray:
    """Moist-air specific enthalpy (kJ/kg dry air); eq. (32)."""
    t_c, w = np.asarray(t_c, dtype=float), np.asarray(w, dtype=float)
    return CP_DA * t_c + w * (H_FG0 + CP_WV * t_c)


# ----------------------------------------------------------------------------
# AC-hour weights
# ----------------------------------------------------------------------------

def ac_weights(op: OperationConfig | None = None, n_hours: int = N_HOURS) -> np.ndarray:
    """Weight of each hour-ending EPW hour inside the AC window (0..1), for the reference year.

    Row i is day i // 24 of the reference year (1 January first, 29 February never: TMY files have
    8,760 hours) and hour-ending h = i % 24 + 1, covering clock time (h-1, h].
    """
    op = default_operation() if op is None else op
    if n_hours % 24:
        raise ValueError(f"{n_hours} hours is not a whole number of days")
    year = op.reference_year
    if (dt.date(year, 12, 31) - dt.date(year, 1, 1)).days + 1 != n_hours // 24:
        raise ValueError(f"reference year {year} has {(dt.date(year, 12, 31) - dt.date(year, 1, 1)).days + 1} "
                         f"days; the weather file has {n_hours // 24}")
    w = np.zeros(n_hours)
    for d in range(n_hours // 24):
        day = dt.date(year, 1, 1) + dt.timedelta(days=d)
        window = op.ac_window(op.day_type_of(day))
        if window is None:
            continue
        start, end = window
        for h in range(24):                      # clock hour h .. h+1 = hour-ending h+1
            w[d * 24 + h] = max(0.0, min(h + 1.0, end) - max(float(h), start))
    return w


def _check_epw_calendar(epw_path: Path) -> None:
    """Refuse EPWs that declare holidays or daylight saving (EnergyPlus would change day types)."""
    with open(epw_path, encoding="latin-1") as fh:
        for line in fh:
            if line.upper().startswith("HOLIDAYS/DAYLIGHT SAVINGS"):
                f = [x.strip() for x in line.split(",")]
                if f[1].upper() != "NO" or any(x not in ("0", "") for x in f[2:5]):
                    raise ValueError(f"{epw_path.name}: holidays/daylight saving declared ({line.strip()}); "
                                     "the AC-hour weights assume none")
                return
    raise ValueError(f"{epw_path.name}: no HOLIDAYS/DAYLIGHT SAVINGS header line")


# ----------------------------------------------------------------------------
# Indices
# ----------------------------------------------------------------------------

def indices_from_epw(epw: EPWData, op: OperationConfig | None = None) -> dict[str, float]:
    """The 7 indices (INDEX_COLUMNS) for one parsed EPW. No station key, no holdout guard."""
    op = default_operation() if op is None else op
    t_room = op.cooling_c                    # 3T2-D1: the room the AC holds = cooling set-point
    _check_epw_calendar(Path(epw.path))
    if epw.n_hours != N_HOURS:
        raise ValueError(f"{epw.path}: {epw.n_hours} hours, expected {N_HOURS}")
    w = ac_weights(op, epw.n_hours)
    t, p = epw.dry_bulb, epw.atm_pressure
    w_out = humidity_ratio(saturation_pressure(epw.dew_point), p)
    w_room = humidity_ratio(RH_ROOM * saturation_pressure(np.full_like(t, t_room)), p)
    h_out, h_room = enthalpy(t, w_out), enthalpy(np.full_like(t, t_room), w_room)
    sw = w.sum()
    out = {
        "ac_enth_excess": float((np.clip(h_out - h_room, 0, None) * w).sum()),
        "ac_cool_dh25": float((np.clip(t - t_room, 0, None) * w).sum()),
        "ac_ghi": float((epw.glob_horiz_rad * w).sum() / 1000.0),
        "ac_mean_wind": float((epw.wind_speed * w).sum() / sw),
        "ac_latent_excess": float((np.clip(w_out - w_room, 0, None) * H_FG0 * w).sum()),
        "ac_mean_dbt": float((t * w).sum() / sw),
        "night_mean_dbt": float(t[w == 0].mean()),
    }
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError(f"{epw.path}: non-finite climate index {out}")
    return out


def station_table(keys: list[str], op: OperationConfig | None = None, epw_dir: Path = EPW_DIR) -> pd.DataFrame:
    """Index table (index = climate_key, columns = INDEX_COLUMNS) for registered stations. No holdout
    guard: the dataset assembly builds both splits (the surrogate side guards, surrogate/climate_indices.py)."""
    registry = load_climate_registry(check_files=False)
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise KeyError(f"unknown station(s) {unknown}")
    rows = [indices_from_epw(parse_epw(Path(epw_dir) / registry[k].epw_filename), op) for k in keys]
    return pd.DataFrame(rows, index=pd.Index(list(keys), name="climate_key"))[INDEX_COLUMNS]


def main() -> int:
    registry = load_climate_registry(check_files=False)
    keys = sorted(registry, key=lambda k: (registry[k].role, k))
    t = station_table(keys)
    t.insert(0, "role", [registry[k].role for k in keys])
    pd.set_option("display.width", 170)
    print(f"AC-hour climate indices ({ac_weights().sum():.1f} AC h/yr, room {default_operation().cooling_c:g} degC "
          f"/ {RH_ROOM:.0%} RH)\n")
    print(t.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
