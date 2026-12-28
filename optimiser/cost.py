#!/usr/bin/env python3
"""
cost.py - electricity, construction cost and life-cycle cost. Every result is per m2 of total floor area.

    electricity (kWh/yr)  = (EUI - cooling) + cooling / COP
    construction cost     = windows + walls + wall paint + roof insulation + roof finish + overhangs
                            (only parts that differ between designs; a retrofit counts only what is added or replaced)
    life-cycle cost       = construction + AC plant + today's value of (electricity + demand charge + upkeep)

"Today's value": Rs 1 paid in t years counts as 1 / (1 + r)^t, with r the real discount rate; prices stay in 2026 rupees.
Demand charge: only the cooling part of the building's peak, for 12 months, because lights and equipment are the same
in every design. AC plant: peak cooling x Rs per kW; a retrofit keeps its plant (setting ac_plant.count_in_retrofit).
Repainting falls in years 5, 10, 15 of 20; nothing is replaced in the last year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from optimiser.eebc import facades
from optimiser.settings import Settings

PARTS = ["cost_windows", "cost_walls", "cost_wall_paint", "cost_roof_insulation", "cost_roof_finish", "cost_overhangs"]
MODES = ("new", "retrofit")


# ── price of one product, Rs per m2 of its own area ─────────────────────────────────────────────

def product_rate(s: Settings, group: str, pid: str, mode: str) -> float:
    """What choosing this product adds (group: walls, wall_paints, roof_insulation, roof_finishes, glass, films)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    p = s.price(f"{group}.{pid}")
    if mode == "new":
        if group == "films":
            raise ValueError("window films are offered only in a retrofit")
        return p + s.price("window_frame") if group == "glass" else p
    if group == "walls":
        raise ValueError("a retrofit keeps its walls")
    if group == "roof_insulation":
        return p + s.price("roof_insulation_retrofit_extra")
    if group == "glass":
        return s.price("retrofit_glass_removal") + p + s.price("retrofit_glass_fixing")
    return p


def overhang_rate(s: Settings, mode: str) -> float:
    return s.price("overhang" if mode == "new" else "overhang.retrofit")


# ── money over time ─────────────────────────────────────────────────────────────────────────────

def annuity(rate: float, years: int) -> float:
    """Today's value of Rs 1 paid at the end of every year."""
    return float(sum((1 + rate) ** -t for t in range(1, years + 1)))


def repeat_factor(rate: float, years: int, interval: int) -> float:
    """Today's value of Rs 1 paid every `interval` years, not in the final year."""
    return float(sum((1 + rate) ** -t for t in range(interval, years, interval)))


# ── the three results ───────────────────────────────────────────────────────────────────────────

def electricity(cooling: np.ndarray, eui: np.ndarray, cop: float) -> np.ndarray:
    return (eui - cooling) + cooling / cop


def _areas(D: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    g = facades(D)
    roof = D["floor_area"].to_numpy(float)
    return roof * D["n_floors"].to_numpy(float), {"window": g["window_area"].sum(1), "opaque": g["opaque_area"].sum(1),
                                                   "roof": roof, "overhang": g["overhang_area"]}


def construction(D: pd.DataFrame, rates: dict[str, np.ndarray | float]) -> pd.DataFrame:
    """Rs per m2 floor by part. `rates`: Rs per m2 of item: window, wall, wall_paint, roof_insulation, roof_finish, overhang.
    `overhang` is one rate, or four (north, east, south, west) when some overhangs are already there and cost nothing."""
    floor, a = _areas(D)
    r = rates["overhang"]                                         # one rate: same arithmetic as in the official search
    shade = r * a["overhang"].sum(1) if np.ndim(r) == 0 else a["overhang"] @ r
    total = {"cost_windows": rates["window"] * a["window"], "cost_walls": rates["wall"] * a["opaque"],
             "cost_wall_paint": rates["wall_paint"] * a["opaque"],
             "cost_roof_insulation": rates["roof_insulation"] * a["roof"],
             "cost_roof_finish": rates["roof_finish"] * a["roof"], "cost_overhangs": shade}
    out = pd.DataFrame({k: v / floor for k, v in total.items()}, index=D.index)[PARTS]
    out["construction_cost"] = out.sum(axis=1)
    return out


def life_cycle(D: pd.DataFrame, construction_cost: np.ndarray, elec: np.ndarray, peak_w_m2: np.ndarray, s: Settings,
               mode: str, coated_roof: np.ndarray | bool = True, film_rate: np.ndarray | float = 0.0) -> pd.DataFrame:
    """Life-cycle cost and its parts, Rs per m2 floor. `coated_roof`: the roof has a finish that is recoated;
    `film_rate`: Rs per m2 of window film, renewed at the end of its life (0 = no film)."""
    r, years = float(s.money("real_discount_rate")), int(s.money("period_years"))
    floor, a = _areas(D)
    every = lambda key: repeat_factor(r, years, int(s.money(f"maintenance.{key}")))  # noqa: E731
    yearly_energy = elec * s.money("electricity.day_rs_kwh")
    cooling_kva = peak_w_m2 / 1000 / s.money("cop") / s.money("electricity.power_factor")
    yearly_demand = cooling_kva * s.money("electricity.demand_rs_kva_month") * 12
    upkeep = (s.price("wall_repaint") * a["opaque"] * every("wall_repaint_interval_years")
              + s.price("roof_recoat") * a["roof"] * np.asarray(coated_roof, float) * every("roof_recoat_interval_years")
              + film_rate * a["window"] * every("window_film_life_years")) / floor
    counts_plant = mode == "new" or bool(s.money("ac_plant.count_in_retrofit"))
    plant = peak_w_m2 / 1000 * s.money("ac_plant.cost_rs_per_kw_cooling") * counts_plant
    out = pd.DataFrame({"yearly_electricity_cost": yearly_energy, "yearly_demand_cost": yearly_demand,
                        "ac_plant_cost": plant, "running_cost_today": (yearly_energy + yearly_demand) * annuity(r, years),
                        "upkeep_cost_today": upkeep}, index=D.index)
    out["life_cycle_cost"] = (construction_cost + out["ac_plant_cost"] + out["running_cost_today"] + out["upkeep_cost_today"])
    return out


def payback_years(extra_construction: np.ndarray, yearly_saving: np.ndarray) -> np.ndarray:
    """Simple payback. 0 = not dearer to build and not dearer to run; inf = never paid back."""
    extra, saving = np.asarray(extra_construction, float), np.asarray(yearly_saving, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(saving > 0, np.maximum(extra, 0) / saving, np.where((extra <= 0) & (saving == 0), 0.0, np.inf))
