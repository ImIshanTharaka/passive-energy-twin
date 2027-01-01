#!/usr/bin/env python3
"""
settings.py - reads the prices and money settings (optimiser/config/*.yaml) and applies a user's own values.

    s = Settings.load()                                              # the defaults (thesis results)
    s = Settings.load(prices={"glass.dgu_solar": 20000, "window_frame": 35000},
                      economics={"cop": 3.5, "electricity.day_rs_kwh": 60})

The YAML files hold defaults (plan 5.2). A user may change prices and money settings, for that run only; product
properties and code limits cannot be changed here. Nothing in this folder's code repeats a price or a setting.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "config"
CATALOGUE_PATH = CONFIG_DIR / "catalogue.yaml"
ECONOMICS_PATH = CONFIG_DIR / "economics.yaml"
STUDY_PATH = CONFIG_DIR / "study.yaml"
EXISTING_ONLY_PATH = CONFIG_DIR / "existing_only.yaml"

PRODUCT_LISTS = ("walls", "wall_paints", "roof_insulation", "roof_finishes", "glass", "films")
SINGLE_PRICES = ("wall_repaint", "roof_insulation_retrofit_extra", "roof_recoat", "window_frame",
                 "retrofit_glass_removal", "retrofit_glass_fixing", "overhang", "overhang.retrofit")
# editable money settings: allowed minimum, maximum, whole number?
EDITABLE_ECONOMICS: dict[str, tuple[float, float, bool]] = {
    "period_years": (1, 60, True),
    "real_discount_rate": (0.0, 0.30, False),
    "cop": (1.0, 10.0, False),
    "electricity.day_rs_kwh": (0.0, 1000.0, False),
    "electricity.demand_rs_kva_month": (0.0, 50000.0, False),
    "electricity.power_factor": (0.5, 1.0, False),
    "maintenance.wall_repaint_interval_years": (1, 60, True),
    "maintenance.roof_recoat_interval_years": (1, 60, True),
    "maintenance.window_film_life_years": (1, 60, True),
    "ac_plant.cost_rs_per_kw_cooling": (0.0, 5e6, False),
    "ac_plant.count_in_retrofit": (0, 1, True),
}


class SettingsError(ValueError):
    """A price or setting is missing, not editable or out of range."""


def _read(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_study() -> dict:
    return _read(STUDY_PATH)


def existing_only() -> dict[str, list[dict]]:
    """Products that an old office may have but the tool never suggests, e.g. clear glass: {"glass": [record, ...]}."""
    d = _read(EXISTING_ONLY_PATH)
    return {group: [{**r, "source": d["sources"][r["source"]]} for r in d[group]] for group in PRODUCT_LISTS if group in d}


@dataclass(frozen=True)
class Settings:
    catalogue: dict
    economics: dict
    user_values: dict                  # what the user changed; empty = defaults

    @classmethod
    def load(cls, prices: dict | None = None, economics: dict | None = None) -> "Settings":
        cat, eco = _read(CATALOGUE_PATH), _read(ECONOMICS_PATH)
        _check_defaults(cat)
        cat, eco = copy.deepcopy(cat), copy.deepcopy(eco)
        for key, value in (prices or {}).items():
            _price_record(cat, key)["cost_rs_m2"] = _number(key, value, 0.0, math.inf, False)
        for key, value in (economics or {}).items():
            if key not in EDITABLE_ECONOMICS:
                raise SettingsError(f"{key!r} is not an editable setting; editable: {sorted(EDITABLE_ECONOMICS)}")
            node, leaf = _node(eco, key)
            node[leaf] = _number(key, value, *EDITABLE_ECONOMICS[key])
        return cls(cat, eco, {"prices": dict(prices or {}), "economics": dict(economics or {})})

    @property
    def prices_locked(self) -> bool:
        return self.catalogue["metadata"]["prices_locked"] is True and self.economics["metadata"]["prices_locked"] is True

    @property
    def is_default(self) -> bool:
        return not (self.user_values["prices"] or self.user_values["economics"])

    def price(self, key: str) -> float:
        """Rs per m2 of the item: 'walls.brick_225', 'glass.tinted_6', 'window_frame', 'overhang.retrofit', ..."""
        return float(_price_record(self.catalogue, key)["cost_rs_m2"])

    def product(self, group: str, pid: str) -> dict:
        return _price_record(self.catalogue, f"{group}.{pid}")

    def money(self, key: str) -> float:
        """A money setting by its dotted name, e.g. 'electricity.day_rs_kwh'."""
        node, leaf = _node(self.economics, key)
        return node[leaf]


def _node(tree: dict, dotted: str) -> tuple[dict, str]:
    *path, leaf = dotted.split(".")
    for p in path:
        tree = tree[p]
    if leaf not in tree:
        raise SettingsError(f"unknown setting {dotted!r}")
    return tree, leaf


def _price_record(cat: dict, key: str) -> dict:
    if key in SINGLE_PRICES:
        node = cat
        for part in key.split("."):
            node = node[part]
        return node
    group, _, pid = key.partition(".")
    if group in PRODUCT_LISTS:
        for rec in cat[group]:
            if rec["id"] == pid:
                return rec
    raise SettingsError(f"unknown price {key!r}")


def _number(key: str, value, lo: float, hi: float, whole: bool):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{key} = {value!r} is not a number") from None
    if not (math.isfinite(v) and lo <= v <= hi) or (whole and v != round(v)):
        raise SettingsError(f"{key} = {value!r} must be {'a whole number ' if whole else ''}from {lo:g} to {hi:g}")
    return int(v) if whole else v


def _check_defaults(cat: dict) -> None:
    """Every default price equals the sum of its parts; ids are unique; every film names an existing glass."""
    records = [(f"{g}.{r['id']}", r) for g in PRODUCT_LISTS for r in cat[g]] + [(k, _price_record(cat, k)) for k in SINGLE_PRICES]
    for key, rec in records:
        if "parts" in rec and abs(sum(rec["parts"].values()) - rec["cost_rs_m2"]) > 1:
            raise SettingsError(f"{key}: cost_rs_m2 is not the sum of its parts")
    for g in PRODUCT_LISTS:
        ids = [r["id"] for r in cat[g]]
        if len(set(ids)) != len(ids):
            raise SettingsError(f"{g}: repeated id")
    glass = {r["id"] for r in cat["glass"]}
    for f in cat["films"]:
        if f["on_glass"] not in glass:
            raise SettingsError(f"film {f['id']}: unknown glass {f['on_glass']}")
