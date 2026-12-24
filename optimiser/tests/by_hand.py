"""
by_hand.py - the code rules and the costs worked out a second time, one design at a time, in plain arithmetic.

Shares nothing with eebc.py / cost.py / problem.py: it reads the YAML files itself and has its own copy of the code tables.
Used by the tests and by pass mark O1 ("checked by separate test calculations").
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "config"
CAT = yaml.safe_load((CONFIG / "catalogue.yaml").read_text(encoding="utf-8"))
ECO = yaml.safe_load((CONFIG / "economics.yaml").read_text(encoding="utf-8"))

CF = {0: 0.80, 45: 0.97, 90: 1.13, 135: 0.98, 180: 0.83, 225: 1.06, 270: 1.23, 315: 1.03, 360: 0.80}
_NS = "0.9380 0.8773 0.8167 0.7560 0.7210 0.7041 0.6923 0.6871 0.6819 0.6767 0.6731 0.6713 0.6705 0.6698 0.6690 0.6683"
_EW = "0.9363 0.8752 0.8228 0.7703 0.7248 0.6911 0.6574 0.6237 0.5998 0.5827 0.5656 0.5485 0.5314 0.5156 0.5051 0.4995"
_NENW = "0.9273 0.8630 0.8054 0.7563 0.7171 0.6787 0.6549 0.6327 0.6105 0.5922 0.5809 0.5722 0.5634 0.5547 0.5466 0.5413"
_SESW = "0.9253 0.8574 0.7964 0.7413 0.6981 0.6578 0.6289 0.6059 0.5828 0.5619 0.5502 0.5413 0.5323 0.5234 0.5150 0.5096"
_T = {k: [1.0] + [float(x) for x in t.split()] for k, t in dict(ns=_NS, ew=_EW, nenw=_NENW, sesw=_SESW).items()}
SC2 = {0: "ns", 45: "nenw", 90: "ew", 135: "sesw", 180: "ns", 225: "sesw", 270: "ew", 315: "nenw", 360: "ns"}
SIDES = (("wwr_north", "overhang_depth_n", 0), ("wwr_east", "overhang_depth_e", 90),
         ("wwr_south", "overhang_depth_s", 180), ("wwr_west", "overhang_depth_w", 270))


def walls(d: dict) -> list[dict]:
    short = math.sqrt(d["floor_area"] / d["aspect_ratio"])
    out = []
    for wwr, oh, turn in SIDES:
        wide = short * d["aspect_ratio"] if turn in (0, 180) else short
        window_w, window_h = wide * math.sqrt(d[wwr]), d["floor_height"] * math.sqrt(d[wwr])
        out.append({"gross": wide * d["floor_height"], "window": window_w * window_h, "overhang": window_w * d[oh],
                    "ratio": d[oh] / window_h, "azimuth": (d["orientation"] + turn) % 360})
    return out                                                    # areas of one storey


def _overhang(ratio: float, direction: int) -> float:
    t, k = _T[SC2[direction]], int(ratio * 10)
    return t[k] + (t[k + 1] - t[k]) * (ratio * 10 - k)


def ettv(d: dict) -> float:
    heat = area = 0.0
    for w in walls(d):
        a, b = 45 * int(w["azimuth"] // 45), 45 * int(w["azimuth"] // 45) + 45
        f = (w["azimuth"] - a) / 45
        cf = CF[a] * (1 - f) + CF[b] * f
        shade = _overhang(w["ratio"], a) * (1 - f) + _overhang(w["ratio"], b) * f
        heat += (12 * (w["gross"] - w["window"]) * d["wall_u_value"] + 3.4 * w["window"] * d["glazing_u"]
                 + 211 * w["window"] * cf * d["glazing_shgc"] / 0.87 * shade)
        area += w["gross"]
    return heat / area


def obeys_main(d: dict) -> bool:
    return (ettv(d) <= 60 + 1e-6 and 12.5 * d["roof_u_value"] <= 55 and d["roof_u_value"] <= 1.30
            and d["roof_solar_absorptance"] <= 0.45 and d["vt_shgc_ratio"] * d["glazing_shgc"] >= 0.30 - 1e-9)


_SHGC_CUT = [1.00, 0.91, 0.82, 0.74, 0.67, 0.61, 0.56, 0.51, 0.47, 0.44]      # overhang ratio 0-0.1, 0.1-0.2, ..., above 0.9


def obeys_prescriptive(d: dict, code_zone: str) -> bool:
    """code_zone: warm_humid, warm_dry or upland. The glass limits are those of the code-minimum office in catalogue.yaml."""
    limit = CAT["baselines"]["code_minimum"]["glazing"][code_zone]
    if not (d["vt_shgc_ratio"] * d["glazing_shgc"] >= 0.30 - 1e-9 and d["roof_solar_absorptance"] <= 0.45
            and d["roof_u_value"] <= 1.30 and d["wall_u_value"] <= 3.25 and d["glazing_u"] <= limit["glazing_u"]):
        return False
    W = walls(d)
    if sum(w["window"] for w in W) > 0.40 * sum(w["gross"] for w in W) * (1 + 1e-9):
        return False
    for w in W:
        step = max(0, min(9, math.ceil(w["ratio"] * 10 - 1e-8) - 1))
        cut = 1.0 if w["azimuth"] <= 45 or w["azimuth"] >= 315 else _SHGC_CUT[step]
        if d["glazing_shgc"] * cut > limit["glazing_shgc"] * (1 + 1e-9):
            return False
    return True


def _find(group: str, pid: str) -> dict:
    return next(r for r in CAT[group] if r["id"] == pid)


def construction(d: dict, ids: dict, mode: str) -> float:
    """Rs per m2 of total floor. ids: wall (new only), wall_paint, roof_insulation, roof_finish, glass; 'keep' = nothing bought."""
    price = lambda g, i: 0.0 if i == "keep" else _find(g, i)["cost_rs_m2"]  # noqa: E731
    W, n = walls(d), d["n_floors"]
    window, opaque = n * sum(w["window"] for w in W), n * sum(w["gross"] - w["window"] for w in W)
    shade, roof = n * sum(w["overhang"] for w in W), d["floor_area"]
    films = {f["id"]: f["cost_rs_m2"] for f in CAT["films"]}
    if mode == "new":
        glass = CAT["window_frame"]["cost_rs_m2"] + price("glass", ids["glass"])
        overhang, screed, wall = CAT["overhang"]["cost_rs_m2"], 0, price("walls", ids["wall"])
    else:
        overhang, screed, wall = CAT["overhang"]["retrofit"]["cost_rs_m2"], CAT["roof_insulation_retrofit_extra"]["cost_rs_m2"], 0
        if ids["glass"] == "keep":
            glass = 0
        elif ids["glass"] in films:
            glass = films[ids["glass"]]
        else:
            glass = CAT["retrofit_glass_removal"]["cost_rs_m2"] + price("glass", ids["glass"]) + CAT["retrofit_glass_fixing"]["cost_rs_m2"]
    total = (window * glass + opaque * (wall + price("wall_paints", ids["wall_paint"]))
             + roof * (price("roof_insulation", ids["roof_insulation"]) + screed + price("roof_finishes", ids["roof_finish"]))
             + shade * overhang)
    return total / (d["floor_area"] * n)


def life_cycle(d: dict, ids: dict, mode: str, built: float, kwh: float, peak_w: float) -> float:
    """Year by year: what is paid in each year, brought back to today."""
    r, E, M = ECO["real_discount_rate"], ECO["electricity"], ECO["maintenance"]
    W, n = walls(d), d["n_floors"]
    floor = d["floor_area"] * n
    opaque, window = n * sum(w["gross"] - w["window"] for w in W), n * sum(w["window"] for w in W)
    film = {f["id"]: f["cost_rs_m2"] for f in CAT["films"]}.get(ids["glass"], 0)
    peak_kw = peak_w * floor / 1000
    total = built * floor + (peak_kw * ECO["ac_plant"]["cost_rs_per_kw_cooling"] if mode == "new" else 0)
    for year in range(1, ECO["period_years"] + 1):
        pay = kwh * floor * E["day_rs_kwh"] + 12 * E["demand_rs_kva_month"] * peak_kw / ECO["cop"] / E["power_factor"]
        if year < ECO["period_years"]:
            if year % M["wall_repaint_interval_years"] == 0:
                pay += opaque * CAT["wall_repaint"]["cost_rs_m2"]
            if year % M["roof_recoat_interval_years"] == 0:
                pay += d["floor_area"] * CAT["roof_recoat"]["cost_rs_m2"]
            if year % M["window_film_life_years"] == 0:
                pay += window * film
        total += pay / (1 + r) ** year
    return total / floor
