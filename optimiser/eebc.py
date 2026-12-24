#!/usr/bin/env python3
"""
eebc.py - does a design obey the Energy Efficiency Building Code of Sri Lanka 2021 (EEBC)?

    res = check(designs, zone="warm-humid")       # DataFrame, one row per design

Main rule set of this study (4-D4): ETTV <= 60 (s5.5.1), VLT >= 0.30 (s5.3.2), aged roof absorptance <= 0.45
(s5.3.3 a: reflectance >= 0.55) and roof U <= 1.30. The last one is the prescriptive roof limit; it is stricter than
the code on the ETTV / RTTV path, where a roof without skylights always passes RTTV <= 55.
Every design also gets a yes / no for the prescriptive path (s5.4).

ETTV = heat through walls and windows, averaged over the four facades (Appendix 1):
    12 (1 - WWR) Uw + 3.4 WWR Uf + 211 WWR CF SC,   SC = SC of the glass x SC of the overhang
    SC of the glass = SHGC / 0.87 (3 mm clear glass has SHGC 0.87)
    CF and the overhang SC are interpolated between the 8 compass directions and between overhang ratios.

Not checked (stated in the thesis): sealing of gaps (s5.3.1); the glass U-value excludes the frame. Side fins are ignored
in ETTV, which can only make the result stricter.
All limits and tables below are the code's own values, not settings.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import yaml

from surrogate.features import FACADES, VT_MAX
from surrogate.paths import CLIMATE_CONFIG

ETTV_MAX, RTTV_MAX = 60.0, 55.0
VLT_MIN, ROOF_ABSORPTANCE_MAX = 0.30, 0.45
ROOF_U_MAX, WALL_U_MAX, WWR_MAX = 1.30, 3.25, 0.40           # Tables 5.4-1 to 5.4-3, conditioned
SHGC_CLEAR_3MM = 0.87                                        # SC = SHGC / 0.87 (ASHRAE; also BCA Singapore, the source of App. 2)
GLASS_LIMITS = {"warm-humid": (2.84, 0.23), "warm-dry": (2.84, 0.22), "upland": (2.39, 0.25)}    # (U, SHGC)
MIXED_USES = "warm-dry"                                      # districts listed under both warm zones: the stricter SHGC
TOL = 1e-9

# Table A.1-1, vertical wall (90 deg pitch): N, NE, E, SE, S, SW, W, NW (and N again for interpolation)
CF_90 = np.array([0.80, 0.97, 1.13, 0.98, 0.83, 1.06, 1.23, 1.03, 0.80])

# Tables A.1-2 to A.1-5, horizontal projection at 0 deg; ratio R1 = depth / window height = 0 (no shade), 0.1, ..., 2.0
R1 = np.round(np.arange(0, 2.01, 0.1), 1)
SC_OVERHANG = np.array([
    # north and south
    [1, .9380, .8773, .8167, .7560, .7210, .7041, .6923, .6871, .6819, .6767,
     .6731, .6713, .6705, .6698, .6690, .6683, .6675, .6667, .6660, .6652],
    # north-east and north-west
    [1, .9273, .8630, .8054, .7563, .7171, .6787, .6549, .6327, .6105, .5922,
     .5809, .5722, .5634, .5547, .5466, .5413, .5359, .5306, .5253, .5200],
    # east and west
    [1, .9363, .8752, .8228, .7703, .7248, .6911, .6574, .6237, .5998, .5827,
     .5656, .5485, .5314, .5156, .5051, .4995, .4939, .4882, .4826, .4770],
    # south-east and south-west
    [1, .9253, .8574, .7964, .7413, .6981, .6578, .6289, .6059, .5828, .5619,
     .5502, .5413, .5323, .5234, .5150, .5096, .5042, .4988, .4933, .4879]])
SC_ROW = np.array([0, 1, 2, 3, 0, 3, 2, 1, 0])               # which row serves N, NE, E, SE, S, SW, W, NW, N

# Table 5.4-4: SHGC multiplier for overhangs, south / east / west only; projection factor 0-0.1, 0.1-0.2, ...
PF_EDGES = np.round(np.arange(0.1, 0.95, 0.1), 1)
PF_MULTIPLIER = np.array([1.00, 0.91, 0.82, 0.74, 0.67, 0.61, 0.56, 0.51, 0.47, 0.44])


# ── zones ───────────────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _station_zones() -> dict[str, str]:
    cfg = yaml.safe_load(CLIMATE_CONFIG.read_text(encoding="utf-8"))
    return {k: v["eebc_zone"] for k, v in cfg["climates"].items()}


def station_zone(key: str) -> str:
    """EEBC zone of one of the 13 stations: warm-humid, warm-dry, mixed or upland."""
    zones = _station_zones()
    if key not in zones:
        raise KeyError(f"no EEBC zone known for {key!r}: give the zone")
    return zones[key]


def code_zone(zone: str) -> str:
    """The zone whose table applies ('mixed' -> the stricter of the two warm zones)."""
    z = MIXED_USES if zone == "mixed" else zone
    if z not in GLASS_LIMITS:
        raise ValueError(f"unknown EEBC zone {zone!r}; have {[*GLASS_LIMITS, 'mixed']}")
    return z


# ── geometry, shared with cost.py (same rules as the EnergyPlus generator) ──────────────────────

def facades(D: pd.DataFrame) -> dict[str, np.ndarray]:
    """Arrays n x 4 (north, east, south, west facade): areas in m2 for all storeys, lengths in m.
    One centred window per facade and storey, sqrt(WWR) of the wall in width and height; overhang as wide as the window."""
    v = {c: D[c].to_numpy(float) for c in ("floor_area", "aspect_ratio", "n_floors", "floor_height", "orientation")}
    width = np.sqrt(v["floor_area"] / v["aspect_ratio"])
    side = {"L": width * v["aspect_ratio"], "W": width}
    length = np.column_stack([side[f[3]] for f in FACADES])
    wwr = D[[f[1] for f in FACADES]].to_numpy(float)
    depth = D[[f[2] for f in FACADES]].to_numpy(float)
    h, n = v["floor_height"][:, None], v["n_floors"][:, None]
    gross = length * h * n
    return {"length": length, "wwr": wwr, "gross_area": gross, "window_area": gross * wwr,
            "opaque_area": gross * (1 - wwr), "projection_factor": depth / (h * np.sqrt(wwr)),
            "overhang_area": depth * length * np.sqrt(wwr) * n,
            "azimuth": (v["orientation"][:, None] + np.array([f[4] for f in FACADES])) % 360.0}


# ── indices ─────────────────────────────────────────────────────────────────────────────────────

def overhang_sc(projection_factor: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Effective shading coefficient of an overhang (1 = no shade)."""
    rows = np.stack([np.interp(projection_factor, R1, t) for t in SC_OVERHANG])
    i = np.floor(azimuth / 45.0).astype(int)
    frac = azimuth / 45.0 - i
    pick = lambda k: np.take_along_axis(rows, SC_ROW[k][None], axis=0)[0]  # noqa: E731
    return pick(i) * (1 - frac) + pick(i + 1) * frac


def ettv(D: pd.DataFrame, g: dict | None = None) -> np.ndarray:
    """Envelope thermal transfer value, W/m2."""
    g = facades(D) if g is None else g
    uw, uf, shgc = (D[c].to_numpy(float)[:, None] for c in ("wall_u_value", "glazing_u", "glazing_shgc"))
    cf = np.interp(g["azimuth"], np.arange(0, 361, 45), CF_90)
    sc = shgc / SHGC_CLEAR_3MM * overhang_sc(g["projection_factor"], g["azimuth"])
    per_facade = 12 * (1 - g["wwr"]) * uw + 3.4 * g["wwr"] * uf + 211 * g["wwr"] * cf * sc
    return (per_facade * g["gross_area"]).sum(1) / g["gross_area"].sum(1)


def rttv(D: pd.DataFrame) -> np.ndarray:
    """Roof thermal transfer value without skylights, W/m2 (Appendix 2)."""
    return 12.5 * D["roof_u_value"].to_numpy(float)


def vlt(D: pd.DataFrame) -> np.ndarray:
    return np.minimum(D["vt_shgc_ratio"].to_numpy(float) * D["glazing_shgc"].to_numpy(float), VT_MAX)


def shaded_shgc(D: pd.DataFrame, g: dict | None = None) -> np.ndarray:
    """SHGC per facade after the overhang multiplier (s5.4.2.2). A facade within 45 deg of north gets none; a value on the
    edge between two classes, or beyond the table, takes the larger multiplier / the last class."""
    g = facades(D) if g is None else g
    m = PF_MULTIPLIER[np.searchsorted(PF_EDGES, g["projection_factor"] - TOL, side="left")]
    north = (g["azimuth"] <= 45) | (g["azimuth"] >= 315)
    return D["glazing_shgc"].to_numpy(float)[:, None] * np.where(north, 1.0, m)


# ── the check ───────────────────────────────────────────────────────────────────────────────────

def check(designs: pd.DataFrame, zone: str) -> pd.DataFrame:
    """ettv, rttv, vlt, shgc_shaded_max; ok_main and ok_prescriptive; and the two 'excess' columns used by the search
    (sum of relative violations, 0 = obeys)."""
    g = facades(designs)
    u_max, shgc_max = GLASS_LIMITS[code_zone(zone)]
    col = lambda c: designs[c].to_numpy(float)  # noqa: E731
    e, r, light = ettv(designs, g), rttv(designs), vlt(designs)
    shgc = shaded_shgc(designs, g).max(1)
    wwr = g["window_area"].sum(1) / g["gross_area"].sum(1)
    over = lambda value, limit: np.maximum(value / limit - 1 - TOL, 0.0)  # noqa: E731
    mandatory = (np.maximum(1 - light / VLT_MIN - TOL, 0.0) + over(col("roof_solar_absorptance"), ROOF_ABSORPTANCE_MAX)
                 + over(col("roof_u_value"), ROOF_U_MAX))
    main = mandatory + over(e, ETTV_MAX) + over(r, RTTV_MAX)
    presc = (mandatory + over(wwr, WWR_MAX) + over(col("wall_u_value"), WALL_U_MAX) + over(col("glazing_u"), u_max)
             + over(shgc, shgc_max))
    return pd.DataFrame({"ettv": e, "rttv": r, "vlt": light, "shgc_shaded_max": shgc, "excess_main": main,
                         "excess_prescriptive": presc, "ok_main": main == 0, "ok_prescriptive": presc == 0},
                        index=designs.index)
