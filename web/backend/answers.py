"""
answers.py - the shape of every answer: the contract with the web page, whose types are generated from it (5.3).

An answer that does not fit is an error of ours and is found by the tests: unknown fields are not allowed here either.
Money is in Rs per m2 of total floor unless the name ends in `_rs`; energy is in kWh per m2 and year. Sides: see questions.Building.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class FieldError(_Strict):
    field: str | None = Field(description="e.g. building.floor_area; empty = the whole question")
    message: str


class Problem(_Strict):
    errors: list[FieldError]


class Item(_Strict):
    id: str
    name: str


class PerSide(_Strict):
    n: float
    e: float
    s: float
    w: float


class Faces(_Strict):
    """True compass direction of each side."""
    n: str
    e: str
    s: str
    w: str


class WindowRatio(_Strict):
    north: float
    east: float
    south: float
    west: float


class Energy(_Strict):
    electricity_kwh_m2: float
    cooling_electricity_kwh_m2: float
    peak_cooling_w_m2: float


class Money(_Strict):
    yearly_electricity_cost: float
    yearly_demand_cost: float
    ac_plant_cost: float
    running_cost_today: float
    upkeep_cost_today: float
    life_cycle_cost: float


class Savings(_Strict):
    vs_before_pct: float
    vs_code_minimum_pct: float
    payback_years: float | None = Field(description="empty = never pays back")
    against_code_minimum: Literal["better", "about equal", "worse"]


class CodeCheck(_Strict):
    ettv: float
    rttv: float
    daylight_transmittance: float
    roof_u: float
    roof_absorptance: float
    obeys_main_rules: bool
    obeys_prescriptive_path: bool


class Totals(_Strict):
    floor_m2: float
    construction_rs: float
    electricity_kwh_per_year: float
    electricity_saved_kwh_per_year: float
    life_cycle_rs: float


class WhyPart(_Strict):
    item: Literal["wall", "wall_paint", "roof_insulation", "roof_finish", "glass", "overhangs"]
    saves_kwh_m2: float
    changed: bool
    small: bool = Field(description="below 1 kWh/m2, within the error of the model")


class Why(_Strict):
    """Electricity saving against the office `comparison.before`; the parts add up to the total."""
    before_kwh_m2: float
    after_kwh_m2: float
    saves_kwh_m2: float
    parts: list[WhyPart]


class Design(_Strict):
    products: dict[str, Item]
    overhang_depth_m: PerSide
    existing_overhangs_kept: list[Literal["n", "e", "s", "w"]]
    window_ratio: WindowRatio
    orientation_deg: float
    faces: Faces
    inputs: dict[str, float]
    energy: Energy
    construction_cost: float
    construction_parts: dict[str, float]
    money: Money
    savings: Savings
    code_check: CodeCheck
    building_totals: Totals


class SuggestedDesign(Design):
    extra_life_cycle_pct: float


class ExplainedDesign(SuggestedDesign):
    why: Why


class Office(_Strict):
    name: str
    inputs: dict[str, float]
    energy: Energy
    ettv: float
    obeys_main_rules: bool
    construction_cost: float | None
    life_cycle_cost: float | None


class Comparison(_Strict):
    before: Office = Field(description="typical office, or the existing one in a retrofit")
    code_minimum: Office


class Asked(_Strict):
    site: str
    zone: str
    mode: Literal["new", "retrofit"]
    path: str | None = None
    building: dict[str, float]
    assumed: dict[str, float]
    existing: dict[str, Any]
    locked: dict[str, Any] | None = None
    design: dict[str, Any] | None = None
    user_values: dict[str, dict[str, float]]


class Range(_Strict):
    plus_minus: float
    low: float
    high: float


class CodeRule(_Strict):
    rule: Literal["ettv", "daylight_transmittance", "roof_u", "roof_absorptance", "rttv"]
    value: float
    limit: float
    limit_is: Literal["max", "min"]
    ok: bool


class AssessAnswer(_Strict):
    status: Literal["ok"]
    asked: Asked
    design: Design
    ranges: dict[Literal["electricity_kwh_m2", "peak_cooling_w_m2"], Range]
    range_type: Literal["standard", "new_site"]
    code_rules: list[CodeRule]
    why: Why
    comparison: Comparison
    messages: list[str]
    site_warning: bool


class Suggestions(_Strict):
    status: Literal["ok"]
    asked: Asked
    recommended: ExplainedDesign
    near_equal: list[ExplainedDesign]
    comparison: Comparison
    trade_offs: list[SuggestedDesign]
    designs_found: int
    messages: list[str]
    site_warning: bool
    seconds: float


class WayOut(_Strict):
    change: Literal["release", "windows_at_most"]
    item: str | None = None
    value: float | None = None


class NoDesign(_Strict):
    status: Literal["no_design"]
    asked: Asked
    message: str
    ways_out: list[WayOut]
    closest_ettv: float


SuggestAnswer = Annotated[Suggestions | NoDesign, Field(discriminator="status")]


class Price(_Strict):
    key: str
    name: str
    value: float
    unit: str
    status: str | None
    source: str | None
    url: str | None
    date: str


class MoneySetting(_Strict):
    key: str
    value: float
    min: float
    max: float
    whole_number: bool
    date: str
    source: str | None = None


class CodeLimits(_Strict):
    ettv_max_w_m2: float
    rttv_max_w_m2: float
    daylight_transmittance_min: float
    roof_absorptance_max: float
    roof_u_max: float
    source: str


class InputRange(_Strict):
    min: float
    max: float
    whole_number: bool
    default: float | None


class ExistingOffice(_Strict):
    items: list[str]
    if_left_blank: dict[str, Any]
    more_products: dict[str, list[dict[str, Any]]]


class Defaults(_Strict):
    prices: list[Price]
    money: list[MoneySetting]
    products: dict[str, list[dict[str, Any]]]
    code_limits: CodeLimits
    building_inputs: dict[str, InputRange]
    existing_office: ExistingOffice
    lockable: list[str]
    sites: dict[str, str]


class Health(_Strict):
    status: Literal["ok"]
    model: dict[str, str]
    search_workers: int
