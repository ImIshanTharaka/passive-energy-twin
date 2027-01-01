#!/usr/bin/env python3
"""
advise.py - the one call of the web tool: a building goes in, a short list of good designs comes out (step 4.5).

    from optimiser.advise import defaults, suggest
    answer = suggest("colombo", {"floor_area": 1660, "aspect_ratio": 1.5, "n_floors": 3, "floor_height": 3.6,
                                 "wwr_north": 0.4, "wwr_east": 0.4, "wwr_south": 0.4, "wwr_west": 0.4},
                     locked={"wall": "brick_225", "orientation": 0})
    answer = suggest("kandy", {..., "orientation": 90}, mode="retrofit",
                     existing={"wall": "hollow_block_200", "glass": "tinted_6", "roof_insulation": 1.0, "overhang_depth_s": 0.6})
    defaults()                       # every price, money setting, product property and code limit, with source and date

Both return plain dictionaries that can be sent as JSON. One NSGA-II run of 20,000 designs; at most 0.13 % dearer over its
life than the merged study lists (4.3). Money: Rs per m2 of total floor, and Rs for the whole building in `building_totals`.

`suggest` answers with status "ok" or "no_design". Wrong input raises InputError, SettingsError or the surrogate's
DesignError, each with a message for the user. Energy values are the surrogate's, so savings are estimates.

    ./venv/bin/python optimiser/advise.py [--site kandy] [--mode retrofit]      # prints an example (the study building)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from optimiser import eebc
from optimiser.problem import (EXISTING, GROUPS, KEPT, LOCKABLE, OVERHANGS, PATHS, SHAPE, WINDOWS, DesignProblem,
                               InputError)
from optimiser.search import NoDesign, final_list, search
from optimiser.settings import (EDITABLE_ECONOMICS, PRODUCT_LISTS, SINGLE_PRICES, Settings, _price_record, existing_only,
                                load_study)
from surrogate.features import DESIGN_INPUTS
from surrogate.registry import Site, Surrogate

NEAR_EQUAL_PCT = 1.0        # 4.5-C: another glass within 1 % of the lowest life-cycle cost is an equal choice
CHART_POINTS = 60           # the list has hundreds of designs; the chart gets an even selection
# Electricity win over the code-minimum office, kWh/m2, below which the two are called about equal. 4.4: a tie is 1, and the
# surrogate flattered this win by up to 1.2. With 2.0 all 10 study cases get the same words as from EnergyPlus.
ABOUT_EQUAL_KWH = 2.0
HELP_TRIES = 2000           # short searches that look for a way out when nothing obeys the code
WINDOW_STEPS = (0.60, 0.50, 0.40, 0.30, 0.20)

ESTIMATE = ("Savings are estimates from a fast model. In our checks with the full simulation (EnergyPlus) the real savings were "
            "about 0.5 to 2 percentage points smaller. Differences below about 1 kWh/m2 per year are ties.")
TURNED = ("The sides are named as if the building were not turned. Where the design turns the building, use the true direction "
          "of each side (`faces`).")
ENERGY = ["electricity_kwh_m2", "cooling_electricity_kwh_m2", "peak_cooling_w_m2"]
MONEY = ["yearly_electricity_cost", "yearly_demand_cost", "ac_plant_cost", "running_cost_today", "upkeep_cost_today", "life_cycle_cost"]


@lru_cache(maxsize=1)
def _surrogate() -> Surrogate:
    return Surrogate.load()


def _clean(x):
    """Plain JSON types; a payback that never comes (infinite) becomes None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(x) else None
    return x if x is None else str(x)


# ── what the user sees before asking ────────────────────────────────────────────────────────────

def defaults(settings: Settings | None = None) -> dict:
    """The defaults of the tool (plan 5.2): prices and money settings can be changed by the user, the rest is shown."""
    s = settings or Settings.load()
    cat, eco, sources = s.catalogue, s.economics, s.catalogue["sources"]

    def origin(rec: dict) -> dict:
        src = sources.get(rec.get("source")) or {}
        return {"status": rec.get("price_status"), "source": src.get("title"), "url": src.get("url"),
                "date": src.get("read") or cat["metadata"]["date"]}

    prices = [{"key": k, "name": r.get("name") or r.get("item") or k, "value": r["cost_rs_m2"], "unit": "Rs/m2 of item", **origin(r)}
              for k, r in [(f"{g}.{r['id']}", r) for g in PRODUCT_LISTS for r in cat[g]] + [(k, _price_record(cat, k)) for k in SINGLE_PRICES]]
    hidden = {"parts", "cost_rs_m2", "price_status", "source"}
    products = {g: [{k: v for k, v in r.items() if k not in hidden} for r in cat[g]] for g in PRODUCT_LISTS}
    tariff = eco["electricity"]
    money = []
    for key, (lo, hi, whole) in EDITABLE_ECONOMICS.items():
        rec = {"key": key, "value": s.money(key), "min": lo, "max": hi, "whole_number": whole, "date": eco["metadata"]["date"]}
        if key.startswith("electricity.") and key != "electricity.power_factor":
            rec |= {"source": tariff["source"], "date": tariff["effective_from"]}
        elif key == "ac_plant.cost_rs_per_kw_cooling":
            rec |= {"source": eco["ac_plant"]["basis"]}
        money.append(rec)
    bounds = _surrogate().bounds()
    b = load_study()["building"]
    return _clean({
        "prices": prices, "money": money, "products": products,
        "code_limits": {"ettv_max_w_m2": eebc.ETTV_MAX, "rttv_max_w_m2": eebc.RTTV_MAX, "daylight_transmittance_min": eebc.VLT_MIN,
                        "roof_absorptance_max": eebc.ROOF_ABSORPTANCE_MAX, "roof_u_max": eebc.ROOF_U_MAX,
                        "source": sources["EEBC"]["title"]},
        "building_inputs": {c: {"min": bounds.loc[c, "min"], "max": bounds.loc[c, "max"], "whole_number": bool(bounds.loc[c, "integer"]),
                                "default": b[c] if c in ("infiltration_q75", "sidefin_depth") else None} for c in [*KEPT, "orientation"]},
        "existing_office": {"items": EXISTING, "if_left_blank": cat["baselines"]["typical"], "more_products": existing_only()},
        "lockable": LOCKABLE,
        "sites": _surrogate().site_names})


# ── the user's input ────────────────────────────────────────────────────────────────────────────

def read_building(site: str | Site, building: dict, mode: str, surrogate: Surrogate) -> tuple[dict, dict]:
    """Checks the building and fills in what was left out: (all values, the assumed ones)."""
    unknown = set(building) - {*KEPT, "orientation"}
    if unknown:
        raise InputError(f"building: unknown {sorted(unknown)}")
    given = {k: v for k, v in building.items() if v is not None}
    missing = [c for c in [*SHAPE, *WINDOWS, *(["orientation"] if mode == "retrofit" else [])] if c not in given]
    if missing:
        raise InputError(f"building: please give {missing}")
    assumed = {c: load_study()["building"][c] for c in ("infiltration_q75", "sidefin_depth") if c not in given}
    full = {"orientation": 0.0, **assumed, **given}
    probe = {**{c: surrogate.bounds().loc[c, "min"] for c in DESIGN_INPUTS}, **full}
    try:
        surrogate.predict_values(probe, site)                               # refuses values outside the allowed ranges
    except KeyError as e:
        raise InputError(str(e.args[0])) from None
    if not all(math.isfinite(float(v)) for v in full.values()):
        raise InputError("building: every value must be a number")
    return full, assumed


def existing_properties(existing: dict) -> dict:
    """A glass of existing_only.yaml (clear glass) becomes its properties; everything else stays as it is."""
    for rec in existing_only()["glass"]:
        if existing.get("glass") == rec["id"]:
            return {**existing, "glass": {c: rec[c] for c in ("glazing_u", "glazing_shgc", "vt")}}
    return existing


# ── one design, one comparison office ───────────────────────────────────────────────────────────

def _design(p: DesignProblem, r: pd.Series) -> dict:
    products = {}
    for name, group in GROUPS.items():
        if name in r:
            rec = next((x for g in (group, "films") for x in p.settings.catalogue[g] if x["id"] == r[name]), None)
            products[name] = {"id": r[name], "name": rec["name"] if rec else "Keep the existing one"}
    win = float(r["_code_minimum_kwh"] - r["electricity_kwh_m2"])
    floor = float(r["floor_area"] * r["n_floors"])
    before = r["electricity_kwh_m2"] / (1 - r["saving_vs_typical_pct"] / 100)
    return {"products": products, "overhang_depth_m": {c[-1]: r[c] for c in OVERHANGS},
            "existing_overhangs_kept": [c[-1] for c in OVERHANGS if p.existing_overhangs[c] > 0],
            "window_ratio": {c[4:]: r[c] for c in WINDOWS}, "orientation_deg": r["orientation"], "faces": {k: r[f"faces_{k}"] for k in "nesw"},
            "inputs": {c: r[c] for c in DESIGN_INPUTS}, "energy": {c: r[c] for c in ENERGY},
            "construction_cost": r["construction_cost"], "construction_parts": {c: r[c] for c in r.index if c.startswith("cost_")},
            "money": {c: r[c] for c in MONEY}, "extra_life_cycle_pct": r["_extra_life_pct"],
            "savings": {"vs_before_pct": r["saving_vs_typical_pct"], "vs_code_minimum_pct": r["saving_vs_code_minimum_pct"],
                        "payback_years": r["payback_vs_typical_years"],
                        "against_code_minimum": "better" if win >= ABOUT_EQUAL_KWH else "about equal" if win > -1 else "worse"},
            "code_check": {"ettv": r["ettv"], "rttv": r["rttv"], "daylight_transmittance": r["vlt"], "roof_u": r["roof_u_value"],
                           "roof_absorptance": r["roof_solar_absorptance"], "obeys_main_rules": r["ok_main"],
                           "obeys_prescriptive_path": r["ok_prescriptive"]},
            "building_totals": {"floor_m2": floor, "construction_rs": floor * r["construction_cost"],
                                "electricity_kwh_per_year": floor * r["electricity_kwh_m2"],
                                "electricity_saved_kwh_per_year": floor * (before - r["electricity_kwh_m2"]),
                                "life_cycle_rs": floor * r["life_cycle_cost"]}}


def _office(r: pd.Series, name: str) -> dict:
    return {"name": name, "inputs": {c: r[c] for c in DESIGN_INPUTS}, "energy": {c: r[c] for c in ENERGY}, "ettv": r["ettv"],
            "obeys_main_rules": r["ok_main"], "construction_cost": r.get("construction_cost"), "life_cycle_cost": r.get("life_cycle_cost")}


def near_equal(t: pd.DataFrame) -> list[int]:
    """4.5-C: for every other glass its cheapest design over its life, if within 1 % of the recommended one."""
    life = t["life_cycle_cost"]
    best = life.idxmin()
    rows = [life[g.index].idxmin() for glass, g in t.groupby("glass") if glass != t.loc[best, "glass"]]
    return sorted((int(i) for i in rows if life[i] <= life[best] * (1 + NEAR_EQUAL_PCT / 100)), key=lambda i: life[i])


def chart_rows(t: pd.DataFrame, always: list[int]) -> list[int]:
    """An even selection along construction cost, with both ends and the designs in `always`."""
    built = t["construction_cost"].to_numpy(float)
    wanted = np.linspace(built.min(), built.max(), CHART_POINTS)
    return sorted({*always, *(int(np.abs(built - w).argmin()) for w in wanted), int(t["electricity_kwh_m2"].to_numpy().argmin())})


# ── when nothing obeys the code ─────────────────────────────────────────────────────────────────

def _no_design(make, p: DesignProblem, closest: np.ndarray, building: dict, locked: dict, free, seed: int) -> dict:
    """Says which rule fails and tries single changes: release one lock, or smaller windows."""
    r = p.describe(closest[None]).iloc[0]
    if p.path == "ettv":
        why = (f"No design obeys the building code. The closest one lets too much heat through walls and windows: "
               f"ETTV {r['ettv']:.0f} W/m2, limit {eebc.ETTV_MAX:.0f}.")
    else:
        u, shgc = eebc.GLASS_LIMITS[eebc.code_zone(p.zone)]
        window = eebc.facades(r[DESIGN_INPUTS].astype(float).to_frame().T)
        share = window["window_area"].sum() / window["gross_area"].sum()
        broken = [text for bad, text in (
            (share > eebc.WWR_MAX + 1e-9, f"windows {share:.0%} of the walls (limit {eebc.WWR_MAX:.0%})"),
            (r["wall_u_value"] > eebc.WALL_U_MAX, f"wall U {r['wall_u_value']:.2f} (limit {eebc.WALL_U_MAX})"),
            (r["glazing_u"] > u, f"glass U {r['glazing_u']:.2f} (limit {u})"),
            (r["shgc_shaded_max"] > shgc + 1e-9, f"glass SHGC with shading {r['shgc_shaded_max']:.2f} (limit {shgc})")) if bad]
        why = "No design obeys the prescriptive path of the building code. The closest one breaks: " + "; ".join(broken) + "."

    def works(**change) -> bool:
        try:
            search(make(**change), "nsga2", HELP_TRIES, seed)
            return True
        except NoDesign:
            return False

    ways = [{"change": "release", "item": k} for k in locked if works(locked={c: v for c, v in locked.items() if c != k})]
    if p.mode == "new" and not free:
        for limit in WINDOW_STEPS:
            smaller = {c: min(building[c], limit) for c in WINDOWS}
            if smaller != {c: building[c] for c in WINDOWS} and works(building={**building, **smaller}):
                ways.append({"change": "windows_at_most", "value": limit})
                break
    help_ = [f"release the lock on {w['item']}" if w["change"] == "release" else f"use windows of at most {w['value']:.0%} on every side" for w in ways]
    text = " A design is possible if you " + ", or ".join(help_) + "." if help_ else " No single change we tried is enough: change several things together."
    return {"status": "no_design", "message": why + text, "ways_out": ways, "closest_ettv": r["ettv"]}


# ── the call ────────────────────────────────────────────────────────────────────────────────────

def suggest(site: str | Site, building: dict, mode: str = "new", existing: dict | None = None, locked: dict | None = None,
            prices: dict | None = None, economics: dict | None = None, path: str = "ettv", zone: str | None = None,
            free_windows: tuple[float, float] | None = None, surrogate: Surrogate | None = None, tries: int | None = None,
            seed: int | None = None) -> dict:
    """The recommended design, equal choices with other glass, the trade-off list and two comparison offices.

    site       one of the 13 stations, or Site.from_epw(...) together with its EEBC `zone`
    building   floor_area (per storey), aspect_ratio, n_floors, floor_height, wwr_north/east/south/west; optional
               infiltration_q75 and sidefin_depth; a retrofit also needs orientation (0-180: 200 deg is 20 deg with
               opposite sides swapped)
    existing   retrofit only: product ids or properties of what is there now; items left out = typical office
    locked     product ids, overhang depths, and for a new building the orientation, that the search must keep
    prices, economics    the user's own values, for this call only (keys as in defaults())"""
    study = load_study()
    surrogate = surrogate or _surrogate()
    settings = Settings.load(prices=prices, economics=economics)
    if mode == "new" and building.get("orientation") is not None:
        raise InputError("new building: put a fixed orientation in `locked`; otherwise the search chooses it")
    full, assumed = read_building(site, building, mode, surrogate)
    existing = {k: v for k, v in (existing or {}).items() if v is not None}
    locked = {k: v for k, v in (locked or {}).items() if v is not None}

    def make(building=full, locked=locked) -> DesignProblem:
        return DesignProblem(surrogate, site, building, mode, settings, zone=zone, path=path, free_windows=free_windows,
                             existing=existing_properties(existing), locked=locked)

    p = make()
    seed = int(study["search"]["seed"] if seed is None else seed)
    asked = {"site": p.site.name, "zone": p.zone, "mode": mode, "path": path, "building": full, "assumed": assumed, "existing": existing,
             "locked": locked, "user_values": settings.user_values}
    try:
        run = search(p, "nsga2", int(tries or study["search"]["designs_per_run"]), seed)
    except NoDesign as e:
        return _clean({"asked": asked, **_no_design(make, p, e.closest, full, locked, free_windows, seed)})

    t = final_list(p, run.X)
    best = int(t["life_cycle_cost"].idxmin())
    t["_extra_life_pct"] = 100 * (t["life_cycle_cost"] / t["life_cycle_cost"][best] - 1)
    minimum = p.reference("code_minimum", t[DESIGN_INPUTS])
    t["_code_minimum_kwh"] = minimum["electricity_kwh_m2"]
    equal = near_equal(t)
    before = p.reference("typical", t.loc[[best], DESIGN_INPUTS]).iloc[0]
    status = surrogate.site_status(p.site)
    left = [k for k in GROUPS if k not in existing] if mode == "retrofit" else []
    messages = [ESTIMATE, *status["messages"]]
    if mode == "new" and "orientation" not in locked:
        messages.append(TURNED)
    if left:
        messages.append(f"Not described, so taken from a typical Sri Lankan office: {', '.join(left)}.")
    if assumed:
        messages.append("Not given, so assumed: " + ", ".join(f"{k} = {v:g}" for k, v in assumed.items()) + ".")
    rows = chart_rows(t, [best, *equal])
    return _clean({
        "status": "ok", "asked": asked, "recommended": _design(p, t.loc[best]), "near_equal": [_design(p, t.loc[i]) for i in equal],
        "comparison": {"before": _office(before, "Existing office" if mode == "retrofit" else "Typical Sri Lankan office"),
                       "code_minimum": _office(minimum.loc[best], "Code-minimum office")},
        "trade_offs": [_design(p, t.loc[i]) for i in rows], "designs_found": len(t), "messages": messages,
        "site_warning": status["warning"], "seconds": run.seconds})


# ── example ─────────────────────────────────────────────────────────────────────────────────────

def show(a: dict) -> str:
    """The answer in a few lines of text."""
    if a["status"] != "ok":
        return a["message"]
    per = lambda d: f"{d['energy']['electricity_kwh_m2']:.1f} kWh/m2 a year"  # noqa: E731
    L = []
    for title, d in [("RECOMMENDED", a["recommended"]), *[("EQUAL CHOICE", d) for d in a["near_equal"]]]:
        s, pay = d["savings"], d["savings"]["payback_years"]
        L += [f"{title}: {per(d)}, build Rs {d['construction_cost']:,.0f}/m2, whole life Rs {d['money']['life_cycle_cost']:,.0f}/m2 (+{d['extra_life_cycle_pct']:.2f} %)",
              *[f"    {k:16s} {v['name']}" for k, v in d["products"].items()],
              "    overhangs        " + ", ".join(f"{d['faces'][k]} {v:.2f} m" for k, v in d["overhang_depth_m"].items()),
              f"    saves {s['vs_before_pct']:.1f} % of electricity; against the code minimum: {s['against_code_minimum']}; "
              + ("never pays back" if pay is None else f"pays back in {pay:.1f} years")]
    L += [f"COMPARED WITH: {o['name']}: {per(o)}" for o in a["comparison"].values()]
    return "\n".join([*L, f"{a['designs_found']} good trade-offs found in {a['seconds']:.1f} s"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: example of the web tool's call, for the study building")
    ap.add_argument("--site", default="colombo")
    ap.add_argument("--mode", default="new", choices=["new", "retrofit"])
    ap.add_argument("--json", action="store_true", help="print the full answer")
    a = ap.parse_args(argv)
    b = load_study()["building"]
    if a.mode == "new":
        b.pop("orientation")
    try:
        answer = suggest(a.site, b, a.mode)
    except ValueError as e:
        ap.error(str(e))
    print(json.dumps(answer, indent=2, allow_nan=False) if a.json else show(answer))
    return 0


assert set(PATHS) == {"ettv", "prescriptive"}

if __name__ == "__main__":
    sys.exit(main())
