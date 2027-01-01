#!/usr/bin/env python3
"""
assess.py - checks one design chosen by the user, and explains where a saving comes from (step 5.2).

    from optimiser.assess import assess, explain
    a = assess("colombo", building, {"wall": "brick_225", "wall_paint": "white", "roof_insulation": "xps_50", "roof_finish": "cool_high",
               "glass": "tinted_6", "overhang_depth_n": 1, "overhang_depth_e": 1, "overhang_depth_s": 1, "overhang_depth_w": 1,
               "orientation": 0})
    b = explain(suggest("colombo", building), "colombo")        # the answer of advise.suggest, with "why" added to its designs

assess   the numbers of `suggest` for this one design, plus the 90 % ranges, every code rule with value and limit, and "why".
         Nothing is searched. Unlike in the search, a product that breaks the code by itself is allowed: the check says so.
why      splits the electricity saving over the groups of products (ADR-4). Every mix of old and new groups is predicted
         (6 groups: 64 mixes; a retrofit keeps its wall: 5 groups, 32 mixes). The part of a group is its average effect over
         all orders in which the changes could be made (exact Shapley values), so the parts add up to the saving.
         The old side is the typical office, or the existing one in a retrofit: same shape, windows and direction.

No energy, cost or code formula is written here; they are those of problem.py, cost.py and eebc.py.
"""

from __future__ import annotations

from itertools import product as all_mixes
from math import factorial

import numpy as np
import pandas as pd

from optimiser import eebc
from optimiser.advise import ESTIMATE, _clean, _design, _office, _surrogate, existing_properties, read_building
from optimiser.cost import electricity
from optimiser.problem import GROUPS, KEEP, OVERHANGS, PROPERTIES, DesignProblem, InputError
from optimiser.ranges import ElectricityRange
from optimiser.settings import Settings
from surrogate.features import DESIGN_INPUTS
from surrogate.registry import Site, Surrogate

PARTS = {**PROPERTIES, "overhangs": tuple(OVERHANGS)}        # group -> the model inputs it changes
SMALL_KWH = 1.0                                              # a part below this is within the model's error


class OwnDesign(DesignProblem):
    """The same building and prices, but the user may pick what the search would not offer."""

    @staticmethod
    def _obeys_alone(o: dict) -> bool:
        return True


# ── why ─────────────────────────────────────────────────────────────────────────────────────────

def shapley(value: np.ndarray, mixes: np.ndarray) -> np.ndarray:
    """Exact Shapley values. `mixes`: all 2^n rows of 0 (old) and 1 (new); `value`: the result of each mix."""
    n = mixes.shape[1]
    of = {tuple(m): v for m, v in zip(mixes.tolist(), value.tolist())}
    parts = np.zeros(n)
    for m, v in of.items():
        size = sum(m)
        weight = factorial(size) * factorial(n - size - 1) / factorial(n) if size < n else 0.0
        for i in range(n):
            if m[i] == 0:
                parts[i] += weight * (of[(*m[:i], 1, *m[i + 1:])] - v)
    return parts


def why(before: dict, after: dict, site: str | Site, mode: str, cop: float, surrogate: Surrogate | None = None) -> dict:
    """The electricity saving between two offices (the 23 inputs of each), split over the groups; largest part first."""
    groups = [g for g in PARTS if not (g == "wall" and mode == "retrofit")]
    changed = {c for g in groups for c in PARTS[g]}
    other = [c for c in DESIGN_INPUTS if c not in changed and abs(float(before[c]) - float(after[c])) > 1e-9]
    if other:
        raise ValueError(f"the two offices also differ in {other}")
    mixes = np.array(list(all_mixes((0, 1), repeat=len(groups))))
    D = pd.DataFrame({c: np.full(len(mixes), float(after[c])) for c in DESIGN_INPUTS})
    for j, g in enumerate(groups):
        for c in PARTS[g]:
            D[c] = np.where(mixes[:, j] == 1, float(after[c]), float(before[c]))
    Y = (surrogate or _surrogate()).predict_values(D, site)
    t = Surrogate.TARGETS
    kwh = electricity(Y[:, t.index("cooling_total_kwh_m2")], Y[:, t.index("eui_kwh_m2")], float(cop))
    saves = -shapley(kwh, mixes)
    rows = [{"item": g, "saves_kwh_m2": round(float(s), 6) + 0.0, "changed": any(float(before[c]) != float(after[c]) for c in PARTS[g]), "small": abs(s) < SMALL_KWH}
            for g, s in zip(groups, saves)]
    return {"before_kwh_m2": kwh[0], "after_kwh_m2": kwh[-1], "saves_kwh_m2": kwh[0] - kwh[-1],
            "parts": sorted(rows, key=lambda r: -r["saves_kwh_m2"])}


def explain(answer: dict, site: str | Site, surrogate: Surrogate | None = None) -> dict:
    """The answer of `suggest` with "why" in the recommended design and its equal choices."""
    if answer["status"] != "ok":
        return answer
    cop = Settings.load(economics=answer["asked"]["user_values"]["economics"]).money("cop")
    old = answer["comparison"]["before"]["inputs"]

    def with_why(d: dict) -> dict:
        before = {**old, "orientation": d["inputs"]["orientation"]}          # the comparison office faces the same way as the design
        return {**d, "why": _clean(why(before, d["inputs"], site, answer["asked"]["mode"], cop, surrogate))}

    return {**answer, "recommended": with_why(answer["recommended"]), "near_equal": [with_why(d) for d in answer["near_equal"]]}


# ── check my own design ─────────────────────────────────────────────────────────────────────────

def code_rules(r: pd.Series) -> list[dict]:
    """The main rules one by one: own value, limit, obeyed or not. All obeyed = `obeys_main_rules`."""
    rows = [("ettv", r["ettv"], "max", eebc.ETTV_MAX), ("daylight_transmittance", r["vlt"], "min", eebc.VLT_MIN),
            ("roof_u", r["roof_u_value"], "max", eebc.ROOF_U_MAX), ("roof_absorptance", r["roof_solar_absorptance"], "max", eebc.ROOF_ABSORPTANCE_MAX),
            ("rttv", r["rttv"], "max", eebc.RTTV_MAX)]
    return [{"rule": name, "value": v, "limit": limit, "limit_is": kind,
             "ok": v / limit <= 1 + eebc.TOL if kind == "max" else v / limit >= 1 - eebc.TOL} for name, v, kind, limit in rows]


def _problem(site, building: dict, design: dict, mode: str, settings: Settings, zone, existing: dict, surrogate: Surrogate) -> DesignProblem:
    if mode == "retrofit" and design.get("roof_finish") == KEEP and design.get("roof_insulation") not in (None, KEEP):
        raise InputError("design: new roof insulation covers the old roof finish, so choose a new roof finish too")
    try:
        p = OwnDesign(surrogate, site, building, mode, settings, zone=zone, existing=existing_properties(existing), locked=design)
    except InputError as e:
        raise InputError(str(e).replace("locked", "design", 1)) from None
    missing = [v.name for v in p.variables if v.name not in p.locked]
    if missing:
        raise InputError(f"design: please give {missing}")
    return p


def assess(site: str | Site, building: dict, design: dict, mode: str = "new", existing: dict | None = None, prices: dict | None = None,
           economics: dict | None = None, zone: str | None = None, surrogate: Surrogate | None = None) -> dict:
    """Energy with ranges, costs, code check, comparison offices and "why" for one design.

    design     a product id for wall, wall_paint, roof_insulation, roof_finish and glass; the depth of the four overhangs; and for
               a new building the orientation (0-180). In a retrofit: no wall, "keep" leaves an item as it is, and an
               overhang that is already there can be left out.
    The other arguments are those of `suggest`."""
    surrogate = surrogate or _surrogate()
    settings = Settings.load(prices=prices, economics=economics)
    design = {k: v for k, v in design.items() if v is not None}
    existing = {k: v for k, v in (existing or {}).items() if v is not None}
    if mode == "new" and building.get("orientation") is not None:
        raise InputError("new building: the orientation is part of the design")
    full, assumed = read_building(site, building, mode, surrogate)
    p = _problem(site, full, design, mode, settings, zone, existing, surrogate)

    r = p.describe(np.zeros((1, p.n_variables))).iloc[0].copy()              # every item has one option left: the user's
    row = r[DESIGN_INPUTS].astype(float).to_frame().T
    minimum, before = p.reference("code_minimum", row).iloc[0], p.reference("typical", row).iloc[0]
    r["_code_minimum_kwh"], r["_extra_life_pct"] = minimum["electricity_kwh_m2"], 0.0
    mine = _design(p, r)
    del mine["extra_life_cycle_pct"]                                         # there is no list to compare with

    status, cop = surrogate.site_status(p.site), float(settings.money("cop"))
    half = {"electricity_kwh_m2": ElectricityRange.load().half_width(status["range_type"], cop),
            "peak_cooling_w_m2": surrogate.ranges.models["peak_cooling_w_m2"][status["range_type"]].q}
    left = [k for k in GROUPS if k not in existing] if mode == "retrofit" else []
    messages = [ESTIMATE, *status["messages"]]
    if left:
        messages.append(f"Not described, so taken from a typical Sri Lankan office: {', '.join(left)}.")
    if assumed:
        messages.append("Not given, so assumed: " + ", ".join(f"{k} = {v:g}" for k, v in assumed.items()) + ".")
    return _clean({
        "status": "ok",
        "asked": {"site": p.site.name, "zone": p.zone, "mode": mode, "building": full, "assumed": assumed, "existing": existing, "design": design,
                  "user_values": settings.user_values},
        "design": mine,
        "ranges": {k: {"plus_minus": h, "low": max(r[k] - h, 0.0), "high": r[k] + h} for k, h in half.items()},
        "range_type": status["range_type"],
        "code_rules": code_rules(r),
        "why": why(before, r, p.site, mode, cop, surrogate),
        "comparison": {"before": _office(before, "Existing office" if mode == "retrofit" else "Typical Sri Lankan office"),
                       "code_minimum": _office(minimum, "Code-minimum office")},
        "messages": messages, "site_warning": status["warning"]})
