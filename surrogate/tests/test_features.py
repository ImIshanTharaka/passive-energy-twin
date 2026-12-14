"""
test_features.py - checks for surrogate/features.py (Study 2, 3T.2; plan §3).

The key checks rebuild real designs with the Study 2 generator's own spec modules (geometry,
fenestration) and require every engineered quantity to equal what EnergyPlus was actually given:
wall, roof and window areas, window sizes, shading devices, the VT rule, the leakage flow
(Flow/ExteriorArea x outdoor-surface area of the zones that have one) and the generator constants.
Then: set definitions and counts, orientation by hand, input handling, no NaN/inf at the
design-space corners, the feature -> raw-input map (SHAP in 3T.6) complete and exact, and physics
directions. Only the training split is read.

Run:  ./venv/bin/python surrogate/tests/test_features.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import json
import math
import re
import sys

import numpy as np
import pandas as pd
import yaml

from idf_generator.fenestration.fenestration import MIN_SHADING_DEPTH, VT_MAX, build_fenestration
from idf_generator.geometry.geometry import build_geometry
from idf_generator.operation.operation import default_operation
from surrogate import cv
from surrogate import features as FE
from surrogate.paths import DATASET_DIR, DESIGN_SPACE, SIM_ROOT

N_DESIGNS = 20
TOL = 1e-9
_CACHE: dict = {}
DIR_SFX = {"North": "n", "East": "e", "South": "s", "West": "w"}


def _train():
    if "df" not in _CACHE:
        _CACHE["df"], _CACHE["cols"] = cv.load_training()
    return _CACHE["df"], _CACHE["cols"]


def _sample(n=N_DESIGNS, seed=3):
    """n distinct designs (one row each) from the training split, shading devices included."""
    df, _ = _train()
    one = df.drop_duplicates("design_id")
    return one.sample(n=n, random_state=seed).reset_index(drop=True)


def _build(row):
    geom = build_geometry(float(row.floor_area), float(row.aspect_ratio), int(row.n_floors),
                          float(row.floor_height))
    fen = build_fenestration(
        geom, row.wwr_north, row.wwr_east, row.wwr_south, row.wwr_west,
        row.glazing_u, row.glazing_shgc, row.vt_shgc_ratio,
        row.overhang_depth_n, row.overhang_depth_e, row.overhang_depth_s, row.overhang_depth_w,
        row.sidefin_depth)
    return geom, fen


def _close(a, b, what, rel=TOL):
    assert math.isclose(float(a), float(b), rel_tol=rel, abs_tol=1e-12), f"{what}: {a} != {b}"


def _bounds():
    spec = yaml.safe_load(DESIGN_SPACE.read_text(encoding="utf-8"))["continuous_parameters"]
    return {k: (float(v["min"]), float(v["max"])) for k, v in spec.items()}


def _outdoor(geom):
    """Surfaces with outdoor boundary (exterior walls and roofs) per zone."""
    return {z.name: [s for s in z.surfaces if s.boundary_condition == "Outdoors"] for z in geom.zones}


# ── definitions ─────────────────────────────────────────────────────────────────────────────

def check_raw_inputs_match_manifest():
    man = json.loads((DATASET_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == 3
    assert FE.RAW_INPUTS == man["columns"]["inputs"], "RAW_INPUTS order differs from the manifest"
    assert FE.DESIGN_INPUTS == man["columns"]["design_inputs"]
    assert FE.CLIMATE_INPUTS == man["columns"]["climate_inputs"]
    assert set(FE.DESIGN_INPUTS) == set(_bounds()), "design inputs differ from design_space.yaml"


def check_group_and_set_sizes():
    assert [len(FE.GROUPS[g]) for g in "GSEDX"] == [9, 24, 8, 2, 5]
    assert len(FE.ENGINEERED) == 48 and len(FE.ALL_FEATURES) == 75
    assert len(set(FE.ALL_FEATURES)) == 75, "duplicate feature names"
    sizes = {k: len(v) for k, v in FE.FEATURE_SETS.items()}
    assert sizes == {"R": 27, "G": 36, "S": 60, "E": 68, "D": 70, "F": 75,
                     "F-G": 66, "F-S": 51, "F-E": 67, "F-D": 73}, sizes
    for name in ("sol_aperture", "roof_exposure", "ua_infiltration", "geo_envelope_to_floor"):
        assert name in FE.ENGINEERED, f"{name} (named in the plan) missing"


def check_ladder_and_leave_one_out_structure():
    sets = {k: set(v) for k, v in FE.FEATURE_SETS.items()}
    for a, b in zip(FE.LADDER, FE.LADDER[1:]):
        assert sets[a] < sets[b], f"{a} is not a strict subset of {b}"
    for g in "GSED":
        assert sets[f"F-{g}"] == sets["F"] - set(FE.GROUPS[g]), f"F-{g} wrong"
    assert sets["F"] - set(FE.GROUPS["X"]) == sets["D"], "F minus climate x building must equal D"
    for k, cols in FE.FEATURE_SETS.items():
        assert cols == [c for c in FE.ALL_FEATURES if c in set(cols)], f"set {k} not in canonical order"
    assert set(FE.LADDER + FE.LEAVE_ONE_OUT) == set(FE.FEATURE_SETS)
    assert FE.feature_set("S") == FE.FEATURE_SETS["S"]


def check_constants_match_generator():
    import inspect
    src = (SIM_ROOT / "idf_generator" / "generator" / "generator.py").read_text(encoding="utf-8")
    num = lambda name: float(re.search(rf"^{name}\s*=\s*([0-9.]+)", src, re.M).group(1))   # noqa: E731
    assert FE.Q75_TO_DESIGN == num("Q75_TO_DESIGN_FACTOR") == 0.112
    assert FE.INFIL_WIND_COEFF == num("INFILTRATION_WIND_COEFF") == 0.224
    assert "Flow/ExteriorArea" in src and "flow_per_ext_area = Q75_TO_DESIGN_FACTOR * infiltration_q75 / 3600.0" in src
    assert FE.INFIL_AC_ON == default_operation().infiltration_ac_on == 0.25
    assert FE.PERIM_DEPTH == inspect.signature(build_geometry).parameters["perim_depth"].default
    assert MIN_SHADING_DEPTH == 0.02 and VT_MAX == 0.90


# ── against the generator (20 real designs) ─────────────────────────────────────────────────

def check_geometry_matches_generator():
    S = _sample()
    F = FE.engineer(S)
    for i, row in S.iterrows():
        geom, _ = _build(row)
        f = F.loc[i]
        A = geom.total_floor_area
        _close(f.geo_length, geom.length, "length")
        _close(f.geo_width, geom.width, "width")
        _close(f.geo_total_floor_area, A, "total floor area")
        walls = [s for z in geom.zones for s in z.exterior_walls]
        _close(f.geo_wall_to_floor, sum(w.area for w in walls) / A, "wall/floor")
        out = [s for v in _outdoor(geom).values() for s in v]
        _close(f.geo_envelope_to_floor, sum(s.area for s in out) / A, "walls + roof / floor")
        perim_area = sum(z.floor_area for z in geom.zones if z.role != "Core")
        _close(f.geo_perimeter_fraction, perim_area / A, "perimeter fraction")
        roofs = [s for z in geom.zones for s in z.surfaces if s.surface_type == "Roof"]
        grounds = [s for z in geom.zones for s in z.surfaces if s.surface_type == "Floor"
                   and s.boundary_condition == "Ground"]
        _close(f.geo_inv_floors, sum(r.area for r in roofs) / A, "roof/floor")
        volume = sum(z.volume for z in geom.zones)
        env = sum(w.area for w in walls) + sum(r.area for r in roofs) + sum(g.area for g in grounds)
        _close(f.geo_compactness, env / volume, "compactness")
        _close(f.geo_single_storey, float(geom.n_floors == 1), "single storey")


def check_windows_shading_and_vt_match_generator():
    S = _sample()
    F = FE.engineer(S)
    n_shaded = n_capped = 0
    for i, row in S.iterrows():
        geom, fen = _build(row)
        f = F.loc[i]
        A = geom.total_floor_area
        wall_dir = {s.name: s.direction for z in geom.zones for s in z.exterior_walls}
        wall_len = {s.name: math.dist(s.vertices[1], s.vertices[2]) for z in geom.zones for s in z.exterior_walls}
        area = {k: 0.0 for k in DIR_SFX.values()}
        for win in fen.windows:
            sfx = DIR_SFX[wall_dir[win.parent_wall_name]]
            area[sfx] += win.area
            UL, LL, LR, _ = win.vertices
            h_win, w_win = math.dist(UL, LL), math.dist(LL, LR)
            assert w_win < wall_len[win.parent_wall_name] + 1e-9
            oh = getattr(row, f"overhang_depth_{sfx}")
            exp_oh = oh / h_win if oh >= MIN_SHADING_DEPTH else 0.0
            exp_fin = row.sidefin_depth / w_win if row.sidefin_depth >= MIN_SHADING_DEPTH else 0.0
            _close(f[f"sol_pf_overhang_{sfx}"], exp_oh, f"overhang PF {sfx}")
            _close(f[f"sol_pf_fin_{sfx}"], exp_fin, f"fin PF {sfx}")
        for sfx, a in area.items():
            _close(f[f"sol_glazed_ratio_{sfx}"], a / A, f"glazed ratio {sfx}")
            _close(f[f"sol_aperture_{sfx}"], row.glazing_shgc * a / A, f"aperture {sfx}")
        win_area = sum(area.values())
        _close(f.sol_glazed_ratio, win_area / A, "glazed ratio total")
        _close(f.sol_aperture, row.glazing_shgc * win_area / A, "solar aperture = SHGC x window area / floor area")
        kinds = {(DIR_SFX[wall_dir[s.base_surface_name]], s.kind) for s in fen.shading}
        for sfx in DIR_SFX.values():
            assert ((sfx, "Overhang") in kinds) == (f[f"sol_pf_overhang_{sfx}"] > 0), f"overhang {sfx}"
            assert ((sfx, "SideFinLeft") in kinds) == (f[f"sol_pf_fin_{sfx}"] > 0), f"fin {sfx}"
        n_shaded += len(fen.shading)
        # daylight: VT as written to EnergyPlus; light per m2 of the dimmed (perimeter) zones
        _close(f.glz_vt, fen.glazing.visible_transmittance, "VT")
        n_capped += fen.glazing.vt_capped
        perim_area = sum(z.floor_area for z in geom.zones if z.role != "Core")
        _close(f.day_aperture, fen.glazing.visible_transmittance * win_area / perim_area, "day aperture")
    assert n_shaded > 0, "sample contains no shading devices - test is vacuous"
    # VT cap reached: the rule min(ratio x SHGC, 0.90) on a case that hits it
    f = FE.engineer(_one(glazing_shgc=0.8, vt_shgc_ratio=2.0)).iloc[0]
    assert f.glz_vt == 0.90


def check_envelope_terms_match_generator():
    S = _sample()
    F = FE.engineer(S)
    for i, row in S.iterrows():
        geom, fen = _build(row)
        f = F.loc[i]
        A = geom.total_floor_area
        walls = [s for z in geom.zones for s in z.exterior_walls]
        opaque = sum(w.area for w in walls) - sum(win.area for win in fen.windows)
        _close(f.ua_wall, row.wall_u_value * opaque / A, "ua_wall")
        roofs = sum(s.area for z in geom.zones for s in z.surfaces if s.surface_type == "Roof")
        _close(f.ua_roof, row.roof_u_value * roofs / A, "ua_roof")
        _close(f.ua_glass, row.glazing_u * sum(w.area for w in fen.windows) / A, "ua_glass")
        # leakage exactly as generator._add_internal_loads writes it: Flow/ExteriorArea on every zone
        # with an outdoor surface (cores below the top floor have none), x 0.25 while the AC runs
        flow = sum(FE.Q75_TO_DESIGN * row.infiltration_q75 / 3600.0 * sum(s.area for s in srf)
                   for srf in _outdoor(geom).values() if srf)
        _close(f.ua_infiltration, FE.RHO_CP_AIR * flow * FE.INFIL_AC_ON / A, "ua_infiltration")
        _close(f.ua_total, f.ua_wall + f.ua_roof + f.ua_glass + f.ua_infiltration, "ua_total")
        _close(f.sol_wall, row.wall_u_value * row.wall_solar_absorptance * opaque / A, "sol_wall")
        _close(f.roof_exposure, row.roof_u_value * row.roof_solar_absorptance * roofs / A,
               "roof exposure = roof U x absorptance / storeys")
        _close(f.mass_wall, row.wall_thermal_mass * opaque / A, "mass_wall")


def check_climate_cross_terms():
    df, _ = _train()
    F = FE.engineer(df)
    assert np.allclose(F.cx_aperture_ghi, F.sol_aperture * df.ac_ghi, rtol=1e-12)
    assert np.allclose(F.cx_ua_dh, (F.ua_wall + F.ua_roof + F.ua_glass) * df.ac_cool_dh25, rtol=1e-12)
    assert np.allclose(F.cx_roof_ghi, F.roof_exposure * df.ac_ghi, rtol=1e-12)
    assert np.allclose(F.cx_wall_ghi, F.sol_wall * df.ac_ghi, rtol=1e-12)
    assert np.allclose(F.cx_infil_enth, F.ua_infiltration * 0.224 * df.ac_mean_wind * df.ac_enth_excess, rtol=1e-12)
    # within a station every cross term is the design term times one constant
    for k, g in df.groupby("climate_key"):
        r = (F.loc[g.index, "cx_aperture_ghi"] / F.loc[g.index, "sol_aperture"]).to_numpy()
        assert np.allclose(r, r[0], rtol=1e-12), k


# ── orientation by hand ─────────────────────────────────────────────────────────────────────

def _one(**kw):
    base = {c: float(np.mean(b)) for c, b in _bounds().items()}
    base.update(n_floors=2.0, ac_enth_excess=65000.0, ac_cool_dh25=11000.0, ac_ghi=1350.0, ac_mean_wind=2.0)
    base.update(kw)
    return base


def check_true_direction_aperture_by_hand():
    d = _one(wwr_north=0.2, wwr_east=0.3, wwr_south=0.5, wwr_west=0.4)
    for theta in (0.0, 90.0, 45.0, 180.0, 123.4):
        f = FE.engineer({**d, "orientation": theta}).iloc[0]
        ap = {s: f[f"sol_aperture_{s}"] for s in "nesw"}
        if theta == 0.0:
            exp = {"N": ap["n"], "E": ap["e"], "S": ap["s"], "W": ap["w"]}
        elif theta == 90.0:                        # building "north" faces true east
            exp = {"N": ap["w"], "E": ap["n"], "S": ap["e"], "W": ap["s"]}
        elif theta == 180.0:
            exp = {"N": ap["s"], "E": ap["w"], "S": ap["n"], "W": ap["e"]}
        elif theta == 45.0:                        # north facade at 45 deg: half-way N/E
            c = math.cos(math.radians(45))
            exp = {"N": c * (ap["n"] + ap["w"]), "E": c * (ap["n"] + ap["e"]),
                   "S": c * (ap["e"] + ap["s"]), "W": c * (ap["s"] + ap["w"])}
        else:
            exp = None
        if exp:
            for k, val in exp.items():
                assert abs(f[f"sol_aperture_true_{k}"] - val) < 1e-12, f"theta={theta} true_{k}"
        tot = sum(f[f"sol_aperture_true_{k}"] for k in "NESW")
        assert f.sol_aperture - 1e-12 <= tot <= math.sqrt(2) * f.sol_aperture + 1e-12
    assert abs(FE.engineer({**d, "orientation": 30.0}).iloc[0].sol_orient_sin - 0.5) < 1e-12


# ── input handling ──────────────────────────────────────────────────────────────────────────

def check_dict_list_and_frame_agree():
    S = _sample(5)
    F = FE.engineer(S)
    rows = [{c: float(r[c]) for c in FE.RAW_INPUTS} for _, r in S.iterrows()]
    pd.testing.assert_frame_equal(FE.engineer(rows), F.reset_index(drop=True))
    pd.testing.assert_frame_equal(FE.engineer(rows[2]), F.iloc[[2]].reset_index(drop=True))


def check_only_raw_inputs_are_read_and_index_kept():
    df, cols = _train()
    S = df.sample(50, random_state=1)
    F = FE.engineer(S)
    assert list(F.columns) == FE.ALL_FEATURES and F.index.equals(S.index)
    junk = S.copy()
    for t in cols["targets"]:
        junk[t] = np.nan                          # targets unreadable
    junk["extra"] = "x"
    junk = junk[list(reversed(junk.columns))]     # column order irrelevant
    pd.testing.assert_frame_equal(FE.engineer(junk), F)
    pd.testing.assert_frame_equal(F[FE.RAW_INPUTS], S[FE.RAW_INPUTS].astype(float))
    pd.testing.assert_frame_equal(FE.engineer(S), F)            # deterministic


def check_invalid_inputs_raise():
    d = _one(orientation=10.0)
    cases = [{"n_floors": 2.5}, {"wwr_east": 0.0}, {"floor_area": np.nan}, {"aspect_ratio": 0.8},
             {"glazing_shgc": 1.2}, {"roof_solar_absorptance": 1.3}, {"infiltration_q75": -1.0},
             {"ac_ghi": -5.0}, {"vt_shgc_ratio": 0.0},
             {"floor_area": 200.0, "aspect_ratio": 3.0}]      # W = 8.2 m < 2 x 4.57 m: no core
    for change in cases:
        try:
            FE.engineer({**d, **change})
        except ValueError:
            continue
        raise AssertionError(f"{change} accepted")
    for missing in ("ac_mean_wind", "vt_shgc_ratio"):
        try:
            FE.engineer({k: v for k, v in d.items() if k != missing})
        except KeyError:
            continue
        raise AssertionError(f"missing {missing} accepted")
    try:
        FE.feature_set("C-G")                     # a Study 1 set name
    except KeyError:
        pass
    else:
        raise AssertionError("unknown set accepted")


def check_finite_on_training_set_and_design_space_corners():
    df, _ = _train()
    assert np.isfinite(FE.engineer(df).to_numpy()).all(), "NaN/inf on the training set"
    b = _bounds()
    rng = np.random.default_rng(0)
    clim = df[FE.CLIMATE_INPUTS].drop_duplicates().to_numpy()
    n = 4000
    corners = {k: np.where(rng.random(n) < 0.5, lo, hi) for k, (lo, hi) in b.items()}
    C = pd.DataFrame(corners)
    C[FE.CLIMATE_INPUTS] = clim[rng.integers(0, len(clim), n)]
    F = FE.engineer(C)
    assert np.isfinite(F.to_numpy()).all(), "NaN/inf at a design-space corner"
    assert (F[FE.ENVELOPE].to_numpy() > 0).all() and (F[["sol_glazed_ratio", "sol_aperture"]].to_numpy() > 0).all()
    assert (F.ua_wall > 0).all(), "glazing exceeded the wall area"
    assert (F.glz_vt <= VT_MAX).all() and (F.geo_perimeter_fraction <= 1).all()


def check_raw_parents_complete_and_exact():
    """Each feature changes when (and only when) one of its listed raw parents changes."""
    assert set(FE.RAW_PARENTS) == set(FE.ALL_FEATURES)
    base = _sample(30, seed=11)
    base["orientation"] = np.random.default_rng(2).uniform(0, 360, len(base))
    # keep VT off its cap in the base so the ratio is a live parent of glz_vt
    base["vt_shgc_ratio"] = np.minimum(base["vt_shgc_ratio"], 0.8 / base["glazing_shgc"])
    F0 = FE.engineer(base)
    b = _bounds()
    rng = np.random.default_rng(5)
    moved: dict[str, set] = {c: set() for c in FE.ALL_FEATURES}
    for raw in FE.RAW_INPUTS:
        P = base.copy()
        if raw in b:
            lo, hi = b[raw]
            new = rng.uniform(lo, hi, len(P))
            if raw == "n_floors":
                new = np.where(P[raw] == 1, 3.0, 1.0)
            if raw == "orientation":
                new = rng.uniform(0, 360, len(P))
            P[raw] = new
        else:
            P[raw] = P[raw] * 1.37 + 11.0
        F1 = FE.engineer(P)
        for c in FE.ALL_FEATURES:
            if not np.allclose(F1[c].to_numpy(), F0[c].to_numpy(), rtol=1e-12, atol=0):
                moved[c].add(raw)
    for c in FE.ALL_FEATURES:
        assert moved[c] <= set(FE.RAW_PARENTS[c]), f"{c} depends on unlisted {moved[c] - set(FE.RAW_PARENTS[c])}"
        assert moved[c] == set(FE.RAW_PARENTS[c]), f"{c}: listed parents never move it: {set(FE.RAW_PARENTS[c]) - moved[c]}"


def check_physics_directions():
    d = _one(orientation=20.0)
    e = lambda **kw: FE.engineer({**d, **kw}).iloc[0]            # noqa: E731
    lo, hi = e(glazing_u=1.2), e(glazing_u=5.8)
    assert hi.ua_glass > lo.ua_glass and hi.ua_total > lo.ua_total
    lo, hi = e(glazing_shgc=0.2), e(glazing_shgc=0.7)
    assert hi.sol_aperture > lo.sol_aperture and hi.ua_glass == lo.ua_glass and hi.cx_aperture_ghi > lo.cx_aperture_ghi
    lo, hi = e(wall_u_value=0.3), e(wall_u_value=3.5)
    assert hi.ua_wall > lo.ua_wall and hi.sol_wall > lo.sol_wall
    lo, hi = e(roof_solar_absorptance=0.2), e(roof_solar_absorptance=0.9)
    assert hi.roof_exposure > lo.roof_exposure and hi.ua_roof == lo.ua_roof
    lo, hi = e(infiltration_q75=1.8), e(infiltration_q75=33.0)
    assert hi.ua_infiltration > lo.ua_infiltration and hi.cx_infil_enth > lo.cx_infil_enth
    lo, hi = e(wwr_south=0.2), e(wwr_south=0.7)
    assert hi.ua_wall < lo.ua_wall and hi.ua_glass > lo.ua_glass and hi.sol_pf_overhang_s < lo.sol_pf_overhang_s
    assert hi.day_aperture > lo.day_aperture
    one, five = e(n_floors=1.0), e(n_floors=5.0)
    assert math.isclose(five.ua_roof, one.ua_roof / 5) and five.roof_exposure < one.roof_exposure
    assert five.geo_envelope_to_floor < one.geo_envelope_to_floor and five.geo_single_storey == 0
    cool, hot = e(ac_cool_dh25=100.0), e(ac_cool_dh25=13000.0)
    assert hot.cx_ua_dh > cool.cx_ua_dh and hot.ua_total == cool.ua_total


ALL_CHECKS = [check_raw_inputs_match_manifest, check_group_and_set_sizes, check_ladder_and_leave_one_out_structure,
              check_constants_match_generator, check_geometry_matches_generator,
              check_windows_shading_and_vt_match_generator, check_envelope_terms_match_generator,
              check_climate_cross_terms, check_true_direction_aperture_by_hand, check_dict_list_and_frame_agree,
              check_only_raw_inputs_are_read_and_index_kept, check_invalid_inputs_raise,
              check_finite_on_training_set_and_design_space_corners, check_raw_parents_complete_and_exact,
              check_physics_directions]


def main():
    total = failed = 0
    print("=" * 72)
    print("SURROGATE FEATURES (Study 2, 3T.2) - CHECKS")
    print("=" * 72)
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
