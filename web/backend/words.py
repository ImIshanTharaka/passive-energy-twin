"""words.py - the optimiser speaks in names of the code ("overhang_depth_n"); the user reads plain words ("the overhang on side A")."""

from __future__ import annotations

import re
from functools import lru_cache

from optimiser.settings import PRODUCT_LISTS, Settings, existing_only

SIDES = {"north": "A", "east": "B", "south": "C", "west": "D", "n": "A", "e": "B", "s": "C", "w": "D"}
WORDS = {
    "floor_area": "floor area per storey", "aspect_ratio": "length ÷ width", "n_floors": "number of storeys", "floor_height": "storey height",
    "infiltration_q75": "air leakage", "sidefin_depth": "side fins", "orientation": "direction of side A", "wall": "wall", "wall_paint": "wall paint",
    "roof_insulation": "roof insulation", "roof_finish": "roof finish", "glass": "glass", "site": "site", "mode": "new building or retrofit",
    "building": "building", "design": "design", "existing": "existing office", "locked": "fixed choices", "prices": "prices", "economics": "money settings",
    "wall_u_value": "U-value of the wall", "wall_thermal_mass": "thermal mass of the wall", "wall_solar_absorptance": "solar absorptance of the wall",
    "roof_u_value": "U-value of the roof", "roof_solar_absorptance": "solar absorptance of the roof", "glazing_u": "U-value of the glass",
    "glazing_shgc": "SHGC of the glass", "vt": "VT of the glass",
    **{f"wwr_{k}": f"windows on side {SIDES[k]}" for k in ("north", "east", "south", "west")},
    **{f"overhang_depth_{k}": f"overhang on side {SIDES[k]}" for k in "nesw"}}
_CODE_NAME = re.compile(r"\b(" + "|".join(sorted((w for w in WORDS if "_" in w), key=len, reverse=True)) + r")\b")


def word(name: str) -> str:
    return WORDS.get(name, name)


@lru_cache(maxsize=1)
def product_names() -> dict[str, str]:
    cat = Settings.load().catalogue
    return {"keep": "keep what is there", **{r["id"]: r["name"] for g in PRODUCT_LISTS for r in cat[g]}, **{r["id"]: r["name"] for g in existing_only().values() for r in g}}


def plain(text: str) -> str:
    """A message of the optimiser in the words of the screen."""
    text = re.sub(r"'(\w+)'", lambda m: product_names().get(m[1], m[1]) if m[1] in product_names() else m[0], text)
    text = _CODE_NAME.sub(lambda m: WORDS[m[1]], text)
    text = text.replace(" (`faces`)", "").removeprefix("locked ").removeprefix("design ")
    return text[:1].upper() + text[1:]
