"""
questions.py - what the browser may send, checked before any calculation (pass mark Q4).

Two steps, so that every message names one field and says what to do:
    shape     pydantic: known fields only, numbers are numbers
    values    check(): inside the range the model was trained for, products from the lists
Ranges, products and settings are read from the optimiser; no limit is repeated here.
Rules that need the whole building (for example a lock that breaks the building code) are left to the optimiser.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from optimiser.advise import _surrogate
from optimiser.problem import GROUPS, KEEP, OVERHANGS, SHAPE, WINDOWS
from optimiser.settings import EDITABLE_ECONOMICS, PRODUCT_LISTS, SINGLE_PRICES, Settings, existing_only
from web.backend.words import word

MAX_PRICE = 10_000_000
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Product = Annotated[str, Field(max_length=60)]


class Refused(ValueError):
    """The question cannot be answered; `errors` = [{"field": "building.floor_area", "message": "..."}]."""

    def __init__(self, errors: list[dict]):
        super().__init__(errors)
        self.errors = errors


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Building(_Strict):
    """Size and windows. Side A is `north` in the names, B `east`, C `south`, D `west`, whatever their true direction."""
    floor_area: Number = Field(description="m2 per storey")
    aspect_ratio: Number = Field(description="length / width; sides A and C are the long ones")
    n_floors: Number
    floor_height: Number = Field(description="m")
    wwr_north: Number = Field(description="window share of side A, 0-1")
    wwr_east: Number
    wwr_south: Number
    wwr_west: Number
    infiltration_q75: Number | None = Field(None, description="air leakage, m3/h per m2 of envelope at 75 Pa; empty = usual value")
    sidefin_depth: Number | None = Field(None, description="m; empty = none")
    orientation: Number | None = Field(None, description="retrofit only: direction side A faces, 0-359 degrees from north")


class WallValues(_Strict):
    wall_u_value: Number
    wall_thermal_mass: Number


class GlassValues(_Strict):
    glazing_u: Number
    glazing_shgc: Number
    vt: Number


class Existing(_Strict):
    """What a building to be retrofitted has now: a product, its values, or empty = as in a typical office."""
    wall: Product | WallValues | None = None
    wall_paint: Product | Number | None = Field(None, description="product or solar absorptance")
    roof_insulation: Product | Number | None = Field(None, description="product or U-value of the whole roof")
    roof_finish: Product | Number | None = Field(None, description="product or solar absorptance")
    glass: Product | GlassValues | None = None
    overhang_depth_n: Number | None = None
    overhang_depth_e: Number | None = None
    overhang_depth_s: Number | None = None
    overhang_depth_w: Number | None = None


class Choices(_Strict):
    """A product for each item, overhang depths in m, and for a new building the direction side A faces."""
    wall: Product | None = None
    wall_paint: Product | None = None
    roof_insulation: Product | None = None
    roof_finish: Product | None = None
    glass: Product | None = None
    overhang_depth_n: Number | None = None
    overhang_depth_e: Number | None = None
    overhang_depth_s: Number | None = None
    overhang_depth_w: Number | None = None
    orientation: Number | None = None


class _Question(_Strict):
    site: Annotated[str, Field(max_length=40)]
    mode: Literal["new", "retrofit"] = "new"
    building: Building
    existing: Existing | None = None
    prices: dict[str, Number] = Field(default_factory=dict, max_length=100, description="own prices, keys as in /defaults")
    economics: dict[str, Number] = Field(default_factory=dict, max_length=50, description="own money settings, keys as in /defaults")


class AssessQuestion(_Question):
    design: Choices


class SuggestQuestion(_Question):
    locked: Choices | None = None


# ── values ──────────────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _facts() -> dict:
    cat = Settings.load().catalogue
    return {"bounds": _surrogate().bounds().to_dict("index"), "sites": _surrogate().site_names,
            "products": {n: {r["id"] for r in cat[g]} for n, g in GROUPS.items()}, "films": {r["id"]: r for r in cat["films"]},
            "typical_glass": cat["baselines"]["typical"]["glass"], "old": {n: {r["id"] for r in existing_only().get(g, ())} for n, g in GROUPS.items()},
            "prices": {f"{g}.{r['id']}" for g in PRODUCT_LISTS for r in cat[g]} | set(SINGLE_PRICES)}


def _range(v: float, lo: float, hi: float, whole: bool) -> str | None:
    if lo <= v <= hi and (not whole or v == round(v)):
        return None
    return f"must be {'a whole number ' if whole else ''}from {lo:,g} to {hi:,g}"


def check(q: AssessQuestion | SuggestQuestion) -> dict:
    """The question as a plain dictionary without empty fields, or Refused with one message per wrong field."""
    f, errors = _facts(), []
    retrofit = q.mode == "retrofit"

    def wrong(field: str, text: str) -> None:
        errors.append({"field": field, "message": text[:1].upper() + text[1:]})

    def in_range(field: str, key: str, v) -> None:
        b = f["bounds"][key]
        if key in WINDOWS:
            text = None if b["min"] <= v <= b["max"] else f"must be from {b['min']:.0%} to {b['max']:.0%}"
        else:
            text = _range(v, 0, 359, True) if key == "orientation" else _range(v, b["min"], b["max"], b["integer"])
        if text:
            wrong(field, f"{word(key)} {text}")

    if q.site not in f["sites"]:
        wrong("site", "choose a site from the list")
    given = q.building.model_dump(exclude_none=True)
    for k, v in given.items():
        in_range(f"building.{k}", k, v)
    if retrofit and "orientation" not in given:
        wrong("building.orientation", "please give the direction side A faces")
    if not retrofit and "orientation" in given:
        wrong("building.orientation", "in a new building the direction belongs to the design, not to the building")

    existing = q.existing.model_dump(exclude_none=True) if q.existing else {}
    if existing and not retrofit:
        wrong("existing", "only a retrofit has an existing office")
    for k, v in existing.items():
        field = f"existing.{k}"
        if isinstance(v, str):
            if v not in f["products"][k] | f["old"][k]:
                wrong(field, f"{word(k)}: choose a product from the list, or type its values")
        elif isinstance(v, dict):
            for c, x in v.items():
                if c == "vt":
                    if not 0 < x <= 1:
                        wrong(f"{field}.vt", "VT of the glass must be between 0 and 1")
                else:
                    in_range(f"{field}.{c}", c, x)
            if k == "glass" and v["glazing_shgc"] > 0:
                lo, hi = f["bounds"]["vt_shgc_ratio"]["min"], f["bounds"]["vt_shgc_ratio"]["max"]
                if not lo <= v["vt"] / v["glazing_shgc"] <= hi:
                    wrong(f"{field}.vt", f"VT divided by SHGC must be from {lo:g} to {hi:g}")
        else:
            in_range(field, {"wall_paint": "wall_solar_absorptance", "roof_insulation": "roof_u_value", "roof_finish": "roof_solar_absorptance"}.get(k, k), v)

    part = "design" if isinstance(q, AssessQuestion) else "locked"
    chosen = getattr(q, part)
    choices = chosen.model_dump(exclude_none=True) if chosen else {}
    for k, v in choices.items():
        field = f"{part}.{k}"
        if retrofit and k in ("wall", "orientation"):
            wrong(field, f"a retrofit keeps its {'wall' if k == 'wall' else 'direction'}; describe it in the form")
        elif k in GROUPS:
            film = f["films"].get(v) if k == "glass" and retrofit else None
            if film and existing.get("glass", f["typical_glass"]) != film["on_glass"]:
                wrong(field, "this window film is only for the tinted glass of the list")
            elif not film and v not in f["products"][k] | ({KEEP} if retrofit else set()):
                wrong(field, f"{word(k)}: choose a product from the list")
        else:
            in_range(field, k, v)
            if k in OVERHANGS and isinstance(v, float) and existing.get(k, 0) >= 0.02 and abs(existing[k] - v) > 0.005:
                wrong(field, f"{word(k)}: the building already has one of {existing[k]:g} m")
    if part == "design":
        for k in [*GROUPS, *OVERHANGS, "orientation"]:
            if k not in choices and not (retrofit and (k in ("wall", "orientation") or existing.get(k, 0) and k in OVERHANGS)):
                wrong(f"design.{k}", f"please choose the {word(k)}")
        if retrofit and choices.get("roof_finish") == KEEP and choices.get("roof_insulation", KEEP) != KEEP:
            wrong("design.roof_finish", "new roof insulation covers the old roof finish, so choose a new one")

    for k, v in q.prices.items():
        if k not in f["prices"]:
            wrong(f"prices.{k}"[:80], "this price is not in the list")
        elif text := _range(v, 0, MAX_PRICE, False):
            wrong(f"prices.{k}", f"the price {text}")
    for k, v in q.economics.items():
        if k not in EDITABLE_ECONOMICS:
            wrong(f"economics.{k}"[:80], "this setting cannot be changed")
        elif text := _range(v, *EDITABLE_ECONOMICS[k]):
            wrong(f"economics.{k}", f"the value {text}")
    if errors:
        raise Refused(errors)
    return {"site": q.site, "mode": q.mode, "building": given, "existing": existing, part: choices, "prices": dict(q.prices), "economics": dict(q.economics)}


assert set(SHAPE) | set(WINDOWS) <= set(Building.model_fields) and set(Choices.model_fields) == {*GROUPS, *OVERHANGS, "orientation"}
