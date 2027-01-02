"""
compass.py - lets the user give any direction from 0 to 359 degrees (web/docs/architecture.md, section 6, rule 2).

The model knows 0 to 180. A rectangular building turned by 180 degrees has the same outline, only its sides change places. So
for a larger angle 180 is subtracted and opposite sides are swapped (north with south, east with west) in everything that is
sent to the optimiser, and swapped back in everything that comes out:

    question, turned = to_model({"building": ..., "design": ...})
    answer = from_model(optimiser_answer, turned)

Example: the "north" side faces 200 degrees. The model gets 20 degrees with the sides swapped.
"""

from __future__ import annotations

import math
import re

_PAIRS = [("n", "s"), ("e", "w"), ("north", "south"), ("east", "west")]
_PAIRS += [(f"{prefix}{a}", f"{prefix}{b}") for prefix in ("wwr_", "overhang_depth_", "faces_") for a, b in _PAIRS]
SWAP = {**dict(_PAIRS), **{b: a for a, b in _PAIRS}}
_IN_TEXT = re.compile(r"\b(?:wwr_(?:north|east|south|west)|overhang_depth_[nesw])\b")       # names inside a message
ANGLES = ("orientation", "orientation_deg")


def swap_sides(x):
    """Every key or word that names a side of the building becomes the opposite side. True directions ("N", "SE") stay."""
    if isinstance(x, dict):
        return {SWAP.get(k, k): swap_sides(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [swap_sides(v) for v in x]
    if isinstance(x, str):
        return SWAP[x] if x in SWAP else _IN_TEXT.sub(lambda m: SWAP[m[0]], x)
    return x


def _add_to_angles(x, degrees: float):
    if isinstance(x, dict):
        return {k: v + degrees if k in ANGLES and isinstance(v, (int, float)) else _add_to_angles(v, degrees) for k, v in x.items()}
    return [_add_to_angles(v, degrees) for v in x] if isinstance(x, list) else x


def to_model(question: dict) -> tuple[dict, bool]:
    """The question as the optimiser wants it, and whether the building was turned. The direction stands in one of the
    parts building, design or locked; without one (the search chooses it) nothing changes."""
    given = [part["orientation"] for part in (question.get(k) or {} for k in ("building", "design", "locked")) if part.get("orientation") is not None]
    if not given:
        return question, False
    if len(given) > 1:
        raise ValueError("the direction is given twice")
    angle = given[0]
    if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle) or not 0 <= angle < 360:
        raise ValueError(f"direction {angle!r} must be a number from 0 to 359")
    if angle <= 180:
        return question, False
    return _add_to_angles(swap_sides(question), -180), True


def from_model(answer: dict, turned: bool) -> dict:
    """The answer with the user's own sides and direction."""
    return _add_to_angles(swap_sides(answer), 180) if turned else answer
