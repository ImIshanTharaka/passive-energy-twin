"""
features.py - physics features for the Study 2 surrogates (3T.2, decisions 3T2-D5/D6;
claude/Phase3T.2_Execution_Plan.md §3).

One deterministic function turns the 27 model inputs (23 design + 4 AC-hour climate indices, dataset
schema 3) into the engineered features used by every surrogate. Training (3T.2-3T.7), the Phase 4
optimiser and the Phase 5 API all call `engineer()`, so there is no train/serve skew.

    from surrogate.features import engineer, feature_set
    F = engineer(df)                       # DataFrame with the 27 inputs (other columns ignored)
    X = F[feature_set("F")]                # one of the 10 ablation sets
    f1 = engineer({"floor_area": 1200.0, ..., "ac_enth_excess": 65359.1, ...})   # one design -> 1 row

Every formula reproduces what the Study 2 generator built (geometry, window rule, VT rule, leakage
method; cross-checked in tests/test_features.py). Features use ONLY the 27 inputs and fixed archetype
constants - never a target - so they cannot leak and cost nothing at prediction time.

Groups (3T2-D5):  G geometry (9) . S sun through glass (24) . E envelope and leakage (8)
                  D daylight (2) . X climate x building (5)
Sets (3T2-D6):    ladder R -> G -> S -> E -> D -> F (= + X) and leave-one-group-out F-G, F-S, F-E, F-D

Units: lengths m, areas m2; "per floor" = per m2 of conditioned floor (n x A); UA terms W/K per m2 floor.
Notation: A floor area per storey, AR aspect ratio, n storeys, h storey height, W = sqrt(A/AR),
L = AR*W, P = 2(L+W). N/S facades span L, E/W facades span W (building-relative, before rotation).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Pure-data generator constants (no eppy), so the features stay equal to Phase 2 by construction.
from idf_generator.fenestration.fenestration import MIN_SHADING_DEPTH, VT_MAX

# ── Inputs (dataset manifest roles, schema 3, same order) ───────────────────────────────────

DESIGN_INPUTS: list[str] = [
    "floor_area", "aspect_ratio", "n_floors", "floor_height",
    "wall_u_value", "roof_u_value", "wall_solar_absorptance", "roof_solar_absorptance",
    "wall_thermal_mass", "infiltration_q75",
    "wwr_north", "wwr_east", "wwr_south", "wwr_west", "glazing_u", "glazing_shgc", "vt_shgc_ratio",
    "overhang_depth_n", "overhang_depth_e", "overhang_depth_s", "overhang_depth_w",
    "sidefin_depth", "orientation",
]
CLIMATE_INPUTS: list[str] = ["ac_enth_excess", "ac_cool_dh25", "ac_ghi", "ac_mean_wind"]
RAW_INPUTS: list[str] = DESIGN_INPUTS + CLIMATE_INPUTS

# ── Fixed archetype / physics constants (generator values checked in tests/test_features.py) ─

PERIM_DEPTH = 4.57                 # m, geometry.build_geometry default (DOE 15 ft)
Q75_TO_DESIGN = 0.112              # generator.Q75_TO_DESIGN_FACTOR (PNNL-18898; generator imports eppy)
INFIL_WIND_COEFF = 0.224           # s/m, generator.INFILTRATION_WIND_COEFF
INFIL_AC_ON = 0.25                 # operation.yaml infiltration.ac_on (fan pressurisation while AC runs)
RHO_CP_AIR = 1.2 * 1006.0          # J/(m3 K), air volumetric heat capacity

# suffix, wwr column, overhang column, footprint side spanned by the facade, outward azimuth
# relative to the building north axis (geometry.WALL_ADJACENCY)
FACADES: tuple[tuple[str, str, str, str, float], ...] = (
    ("n", "wwr_north", "overhang_depth_n", "L", 0.0),
    ("e", "wwr_east", "overhang_depth_e", "W", 90.0),
    ("s", "wwr_south", "overhang_depth_s", "L", 180.0),
    ("w", "wwr_west", "overhang_depth_w", "W", 270.0),
)
TRUE_DIRECTIONS: tuple[tuple[str, float], ...] = (("N", 0.0), ("E", 90.0), ("S", 180.0), ("W", 270.0))

# ── Feature names per group (column order of engineer()) ────────────────────────────────────

GEOMETRY: list[str] = [
    "geo_length", "geo_width", "geo_total_floor_area", "geo_wall_to_floor", "geo_envelope_to_floor",
    "geo_perimeter_fraction", "geo_inv_floors", "geo_single_storey", "geo_compactness",
]
SOLAR: list[str] = (
    [f"sol_glazed_ratio_{f[0]}" for f in FACADES] + ["sol_glazed_ratio"]
    + [f"sol_aperture_{f[0]}" for f in FACADES] + ["sol_aperture"]
    + ["sol_orient_sin", "sol_orient_cos"]
    + [f"sol_aperture_true_{d}" for d, _ in TRUE_DIRECTIONS]
    + [f"sol_pf_overhang_{f[0]}" for f in FACADES]
    + [f"sol_pf_fin_{f[0]}" for f in FACADES]
)
ENVELOPE: list[str] = ["ua_wall", "ua_roof", "ua_glass", "ua_infiltration", "ua_total",
                       "sol_wall", "roof_exposure", "mass_wall"]
DAYLIGHT: list[str] = ["glz_vt", "day_aperture"]
CLIMATE_X: list[str] = ["cx_aperture_ghi", "cx_ua_dh", "cx_roof_ghi", "cx_wall_ghi", "cx_infil_enth"]

GROUPS: dict[str, list[str]] = {"G": GEOMETRY, "S": SOLAR, "E": ENVELOPE, "D": DAYLIGHT, "X": CLIMATE_X}
GROUP_NAMES: dict[str, str] = {"R": "raw inputs", "G": "geometry", "S": "sun through glass",
                               "E": "envelope and leakage", "D": "daylight", "X": "climate x building"}
ENGINEERED: list[str] = GEOMETRY + SOLAR + ENVELOPE + DAYLIGHT + CLIMATE_X
ALL_FEATURES: list[str] = RAW_INPUTS + ENGINEERED

FEATURE_GROUPS: dict[str, str] = {**{c: "R" for c in RAW_INPUTS},
                                  **{c: g for g, cols in GROUPS.items() for c in cols}}


def _set(*groups: str) -> list[str]:
    return RAW_INPUTS + [c for g in groups for c in GROUPS[g]]


# 3T2-D6: ladder (cumulative) + leave one group out of the full set F. F-X equals the ladder step D.
FEATURE_SETS: dict[str, list[str]] = {
    "R": _set(),
    "G": _set("G"),
    "S": _set("G", "S"),
    "E": _set("G", "S", "E"),
    "D": _set("G", "S", "E", "D"),
    "F": _set("G", "S", "E", "D", "X"),
    "F-G": _set("S", "E", "D", "X"),
    "F-S": _set("G", "E", "D", "X"),
    "F-E": _set("G", "S", "D", "X"),
    "F-D": _set("G", "S", "E", "X"),
}
LADDER: list[str] = ["R", "G", "S", "E", "D", "F"]
LEAVE_ONE_OUT: list[str] = ["F-G", "F-S", "F-E", "F-D"]
LEFT_OUT_GROUP: dict[str, str] = {"F-G": "G", "F-S": "S", "F-E": "E", "F-D": "D", "D": "X"}

# ── Raw inputs behind each feature (SHAP in user inputs, 3T.6) ──────────────────────────────

_FOOT = ("floor_area", "aspect_ratio")
_WWR = tuple(f[1] for f in FACADES)


def _parents() -> dict[str, tuple[str, ...]]:
    p: dict[str, set[str]] = {c: {c} for c in RAW_INPUTS}
    p["geo_length"] = p["geo_width"] = set(_FOOT)
    p["geo_total_floor_area"] = {"floor_area", "n_floors"}
    p["geo_wall_to_floor"] = {*_FOOT, "floor_height"}
    p["geo_envelope_to_floor"] = {*_FOOT, "floor_height", "n_floors"}
    p["geo_perimeter_fraction"] = set(_FOOT)
    p["geo_inv_floors"] = p["geo_single_storey"] = {"n_floors"}
    p["geo_compactness"] = {*_FOOT, "n_floors", "floor_height"}
    for sfx, wwr, oh, _, _ in FACADES:
        p[f"sol_glazed_ratio_{sfx}"] = {*_FOOT, "floor_height", wwr}
        p[f"sol_aperture_{sfx}"] = p[f"sol_glazed_ratio_{sfx}"] | {"glazing_shgc"}
        p[f"sol_pf_overhang_{sfx}"] = {oh, wwr, "floor_height"}
        p[f"sol_pf_fin_{sfx}"] = {"sidefin_depth", wwr, *_FOOT}
    p["sol_glazed_ratio"] = {*_FOOT, "floor_height", *_WWR}
    p["sol_aperture"] = p["sol_glazed_ratio"] | {"glazing_shgc"}
    p["sol_orient_sin"] = p["sol_orient_cos"] = {"orientation"}
    for d, _ in TRUE_DIRECTIONS:
        p[f"sol_aperture_true_{d}"] = p["sol_aperture"] | {"orientation"}
    opaque = {*_FOOT, "floor_height", *_WWR}
    p["ua_wall"] = {"wall_u_value"} | opaque
    p["ua_roof"] = {"roof_u_value", "n_floors"}
    p["ua_glass"] = {"glazing_u", *_FOOT, "floor_height", *_WWR}
    p["ua_infiltration"] = {"infiltration_q75", *_FOOT, "floor_height", "n_floors"}
    p["ua_total"] = p["ua_wall"] | p["ua_roof"] | p["ua_glass"] | p["ua_infiltration"]
    p["sol_wall"] = {"wall_u_value", "wall_solar_absorptance"} | opaque
    p["roof_exposure"] = {"roof_u_value", "roof_solar_absorptance", "n_floors"}
    p["mass_wall"] = {"wall_thermal_mass"} | opaque
    p["glz_vt"] = {"glazing_shgc", "vt_shgc_ratio"}
    p["day_aperture"] = p["glz_vt"] | {*_FOOT, "floor_height", *_WWR}
    p["cx_aperture_ghi"] = p["sol_aperture"] | {"ac_ghi"}
    p["cx_ua_dh"] = p["ua_wall"] | p["ua_roof"] | p["ua_glass"] | {"ac_cool_dh25"}
    p["cx_roof_ghi"] = p["roof_exposure"] | {"ac_ghi"}
    p["cx_wall_ghi"] = p["sol_wall"] | {"ac_ghi"}
    p["cx_infil_enth"] = p["ua_infiltration"] | {"ac_mean_wind", "ac_enth_excess"}
    return {c: tuple(r for r in RAW_INPUTS if r in p[c]) for c in ALL_FEATURES}


RAW_PARENTS: dict[str, tuple[str, ...]] = _parents()

# ── Validation ──────────────────────────────────────────────────────────────────────────────


def _as_frame(inputs: pd.DataFrame | Mapping[str, float] | Sequence[Mapping[str, float]]) -> pd.DataFrame:
    if isinstance(inputs, pd.DataFrame):
        return inputs
    if isinstance(inputs, Mapping):
        return pd.DataFrame([dict(inputs)])
    return pd.DataFrame([dict(r) for r in inputs])


def _validate(X: pd.DataFrame) -> None:
    missing = [c for c in RAW_INPUTS if c not in X.columns]
    if missing:
        raise KeyError(f"engineer(): missing input column(s) {missing}")
    vals = X[RAW_INPUTS].to_numpy(dtype=float, copy=True)
    if not np.isfinite(vals).all():
        bad = sorted({RAW_INPUTS[j] for j in np.where(~np.isfinite(vals))[1]})
        raise ValueError(f"engineer(): non-finite values in {bad}")
    # Physical validity only (the design-space bounds are the applicability-domain check, 3T.5).
    pos = ["floor_area", "floor_height", "wall_u_value", "roof_u_value", "glazing_u", "vt_shgc_ratio"]
    rules = {c: X[c] > 0 for c in pos}
    rules.update({
        "aspect_ratio": X["aspect_ratio"] >= 1.0,
        "n_floors": (X["n_floors"] >= 1) & (X["n_floors"] == np.round(X["n_floors"])),
        "glazing_shgc": (X["glazing_shgc"] > 0) & (X["glazing_shgc"] <= 1),
        "wall_solar_absorptance": X["wall_solar_absorptance"].between(0, 1),
        "roof_solar_absorptance": X["roof_solar_absorptance"].between(0, 1),
        "wall_thermal_mass": X["wall_thermal_mass"] >= 0,
        "infiltration_q75": X["infiltration_q75"] >= 0,
        "sidefin_depth": X["sidefin_depth"] >= 0,
        **{c: X[c] >= 0 for c in CLIMATE_INPUTS},
    })
    for _, wwr, oh, _, _ in FACADES:
        rules[wwr] = (X[wwr] > 0) & (X[wwr] < 1)
        rules[oh] = X[oh] >= 0
    bad = [k for k, ok in rules.items() if not bool(np.all(ok))]
    if bad:
        raise ValueError(f"engineer(): physically invalid values in {bad}")
    width = np.sqrt(X["floor_area"] / X["aspect_ratio"])
    if bool(np.any(width - 2 * PERIM_DEPTH <= 0)):
        raise ValueError("engineer(): footprint too narrow for the 4.57 m perimeter zones "
                         "(geometry.compute_zone_footprints would fail)")


# ── Public API ──────────────────────────────────────────────────────────────────────────────


def engineer(inputs: pd.DataFrame | Mapping[str, float] | Sequence[Mapping[str, float]]) -> pd.DataFrame:
    """Return the 27 raw inputs followed by the 48 engineered features (ALL_FEATURES order).

    `inputs`: a DataFrame holding at least the 27 RAW_INPUTS (other columns are ignored and never
    read), one design dict, or a list of dicts. The index of a DataFrame input is preserved."""
    X = _as_frame(inputs)
    _validate(X)
    v = {c: X[c].to_numpy(dtype=float, copy=True) for c in RAW_INPUTS}
    out: dict[str, np.ndarray] = dict(v)

    # G - geometry (geometry.compute_building_dimensions / compute_zone_footprints)
    fa, ar, n, h = v["floor_area"], v["aspect_ratio"], v["n_floors"], v["floor_height"]
    W = np.sqrt(fa / ar)
    L = ar * W
    side = {"L": L, "W": W}
    a_fl = L * W                                         # = floor_area (per storey)
    perim = 2.0 * (L + W)
    a_perim_zone = a_fl - (L - 2 * PERIM_DEPTH) * (W - 2 * PERIM_DEPTH)    # perimeter-zone floor, per storey
    out["geo_length"], out["geo_width"] = L, W
    out["geo_total_floor_area"] = a_fl * n
    out["geo_wall_to_floor"] = perim * h / a_fl
    out["geo_envelope_to_floor"] = (perim * h * n + a_fl) / (a_fl * n)    # walls + roof (outdoor surfaces)
    out["geo_perimeter_fraction"] = a_perim_zone / a_fl
    out["geo_inv_floors"] = 1.0 / n
    out["geo_single_storey"] = (n == 1).astype(float)
    out["geo_compactness"] = (perim * h * n + 2.0 * a_fl) / (a_fl * h * n)

    # S - sun through glass (fenestration._place_window_on_wall: one centred window per wall,
    # width = wall length * sqrt(wwr), height = storey height * sqrt(wwr); shading only if depth >= 0.02 m)
    shgc, theta = v["glazing_shgc"], v["orientation"]
    glazed, aperture = {}, {}
    for sfx, wwr_c, _, s, _ in FACADES:
        glazed[sfx] = v[wwr_c] * side[s] * h / a_fl
        aperture[sfx] = shgc * glazed[sfx]
    for sfx, *_ in FACADES:
        out[f"sol_glazed_ratio_{sfx}"] = glazed[sfx]
    out["sol_glazed_ratio"] = sum(glazed.values())
    for sfx, *_ in FACADES:
        out[f"sol_aperture_{sfx}"] = aperture[sfx]
    out["sol_aperture"] = sum(aperture.values())                       # SHGC x window area / floor area
    rad = np.deg2rad(theta)
    out["sol_orient_sin"], out["sol_orient_cos"] = np.sin(rad), np.cos(rad)
    for d, az_dir in TRUE_DIRECTIONS:                    # North Axis is clockwise: true az = theta + rel
        out[f"sol_aperture_true_{d}"] = sum(
            aperture[sfx] * np.maximum(0.0, np.cos(np.deg2rad(theta + rel - az_dir)))
            for sfx, _, _, _, rel in FACADES)
    for sfx, wwr_c, oh_c, _, _ in FACADES:
        d_oh = v[oh_c]
        out[f"sol_pf_overhang_{sfx}"] = np.where(d_oh >= MIN_SHADING_DEPTH, d_oh / (h * np.sqrt(v[wwr_c])), 0.0)
    d_fin = v["sidefin_depth"]
    for sfx, wwr_c, _, s, _ in FACADES:
        out[f"sol_pf_fin_{sfx}"] = np.where(d_fin >= MIN_SHADING_DEPTH, d_fin / (side[s] * np.sqrt(v[wwr_c])), 0.0)

    # E - envelope and leakage, per m2 floor (U-values include air films in Study 2)
    opaque_to_floor = out["geo_wall_to_floor"] - out["sol_glazed_ratio"]
    out["ua_wall"] = v["wall_u_value"] * opaque_to_floor
    out["ua_roof"] = v["roof_u_value"] / n
    out["ua_glass"] = v["glazing_u"] * out["sol_glazed_ratio"]
    # Flow/ExteriorArea = 0.112 q75 / 3600 (m3/s per m2 of walls + roof) at the reference wind speed
    # 1/0.224 = 4.47 m/s, x 0.25 while the AC runs (1T-D1, generator._add_internal_loads)
    out["ua_infiltration"] = (RHO_CP_AIR * Q75_TO_DESIGN * v["infiltration_q75"] / 3600.0 * INFIL_AC_ON
                              * out["geo_envelope_to_floor"])
    out["ua_total"] = out["ua_wall"] + out["ua_roof"] + out["ua_glass"] + out["ua_infiltration"]
    out["sol_wall"] = v["wall_u_value"] * v["wall_solar_absorptance"] * opaque_to_floor
    out["roof_exposure"] = v["roof_u_value"] * v["roof_solar_absorptance"] / n
    out["mass_wall"] = v["wall_thermal_mass"] * opaque_to_floor

    # D - daylight (fenestration: VT = min(ratio x SHGC, 0.90); dimming in the perimeter zones only)
    vt = np.minimum(v["vt_shgc_ratio"] * shgc, VT_MAX)
    out["glz_vt"] = vt
    out["day_aperture"] = vt * out["sol_glazed_ratio"] * a_fl / a_perim_zone

    # X - climate x building (AC-hour indices, 3T2-D2)
    out["cx_aperture_ghi"] = out["sol_aperture"] * v["ac_ghi"]
    out["cx_ua_dh"] = (out["ua_wall"] + out["ua_roof"] + out["ua_glass"]) * v["ac_cool_dh25"]
    out["cx_roof_ghi"] = out["roof_exposure"] * v["ac_ghi"]
    out["cx_wall_ghi"] = out["sol_wall"] * v["ac_ghi"]
    out["cx_infil_enth"] = out["ua_infiltration"] * INFIL_WIND_COEFF * v["ac_mean_wind"] * v["ac_enth_excess"]

    return pd.DataFrame({c: out[c] for c in ALL_FEATURES}, index=X.index)


def feature_set(name: str) -> list[str]:
    """Column list of one ablation set (R, G, S, E, D, F, F-G, F-S, F-E, F-D)."""
    if name not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {name!r}; have {list(FEATURE_SETS)}")
    return list(FEATURE_SETS[name])
