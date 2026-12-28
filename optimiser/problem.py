#!/usr/bin/env python3
"""
problem.py - turns a shopping choice into the 23 numbers of the surrogate, and scores it.

    p = DesignProblem(surrogate, site="colombo", building=load_study()["building"], mode="new")
    e = p.evaluate(X)          # fast, used by the search: electricity, construction cost, rule violation
    t = p.describe(X)          # full table: products, 23 inputs, energy, costs, life-cycle cost, code check, comparisons

A candidate is a row x of numbers from 0 to 1, one per variable (4-D2):
    a product list   0-1 is cut into equal pieces, one per product
    a dimension      0-1 is stretched over the allowed range (overhang depth rounded to 1 cm, orientation to 1 deg)
New building: wall, wall paint, roof insulation, roof finish, glass, 4 overhangs, orientation (+ 4 window ratios if free).
Retrofit: walls, orientation and windows stay. Every other item can also be kept as it is ("keep", cost 0). The existing
office is the typical office of catalogue.yaml, except for what `existing` says (4.5-A). An overhang that is already there
stays as it is and costs nothing; new insulation is added to what the roof has.
Products that break a code rule by themselves are not offered. `locked` fixes a product, an overhang depth or the
orientation, which the search then leaves alone (4.5-B).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from optimiser import cost, eebc
from optimiser.settings import PRODUCT_LISTS, Settings
from surrogate.features import DESIGN_INPUTS, FACADES
from surrogate.registry import Site, Surrogate

GROUPS = {"wall": "walls", "wall_paint": "wall_paints", "roof_insulation": "roof_insulation",
          "roof_finish": "roof_finishes", "glass": "glass"}
PROPERTIES = {"wall": ("wall_u_value", "wall_thermal_mass"), "wall_paint": ("wall_solar_absorptance",),
              "roof_insulation": ("roof_u_value",), "roof_finish": ("roof_solar_absorptance",),
              "glass": ("glazing_u", "glazing_shgc", "vt_shgc_ratio")}
OVERHANGS = [f[2] for f in FACADES]
WINDOWS = [f[1] for f in FACADES]
SHAPE = ["floor_area", "aspect_ratio", "n_floors", "floor_height"]
KEPT = [*SHAPE, *WINDOWS, "infiltration_q75", "sidefin_depth"]                   # the 10 inputs set by the user
STEP = {**{c: 0.01 for c in OVERHANGS}, **{c: 0.01 for c in WINDOWS}, "orientation": 1.0}
MIN_OVERHANG = 0.02                       # the generator builds nothing shallower; such a depth becomes 0
PATHS = {"ettv": "excess_main", "prescriptive": "excess_prescriptive"}
KEEP = "keep"
EXISTING = [*GROUPS, *OVERHANGS]          # what a user may say about the office to be retrofitted
LOCKABLE = [*GROUPS, *OVERHANGS, "orientation"]
COMPASS = np.array(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])


class InputError(ValueError):
    """The user's own values cannot be used; the message says why."""


@dataclass(frozen=True)
class Variable:
    name: str
    options: tuple[dict, ...] = ()        # product list; empty for a dimension
    lo: float = 0.0
    hi: float = 1.0


@dataclass
class Evaluation:
    objectives: np.ndarray                # n x 2: electricity (kWh/m2 yr), construction cost (Rs/m2)
    violation: np.ndarray                 # n; 0 = obeys the code rules of this case
    designs: pd.DataFrame                 # the 23 inputs
    choices: pd.DataFrame                 # product id per list
    outputs: np.ndarray                   # n x 4, Surrogate.TARGETS order


def glass_properties(rec: dict) -> dict:
    return {"glazing_u": rec["glazing_u"], "glazing_shgc": rec["glazing_shgc"],
            "vt_shgc_ratio": rec["vt"] / rec["glazing_shgc"]}


class DesignProblem:
    def __init__(self, surrogate: Surrogate, site: str | Site, building: dict, mode: str = "new",
                 settings: Settings | None = None, zone: str | None = None, path: str = "ettv",
                 free_windows: tuple[float, float] | None = None, existing: dict | None = None,
                 locked: dict | None = None):
        if mode not in cost.MODES:
            raise ValueError(f"mode must be one of {cost.MODES}, got {mode!r}")
        if path not in PATHS:
            raise ValueError(f"path must be one of {tuple(PATHS)}, got {path!r}")
        if mode == "retrofit" and free_windows:
            raise ValueError("a retrofit keeps its windows")
        if mode == "new" and existing:
            raise InputError("a new building has no existing materials")
        missing = [c for c in [*KEPT, "orientation"] if c not in building]
        if missing:
            raise KeyError(f"building: missing {missing}")
        self.surrogate, self.mode, self.path = surrogate, mode, path
        self.site = surrogate.site(site) if isinstance(site, str) else site
        if zone is None and not isinstance(site, str):
            raise ValueError("give the EEBC zone for a site that is not one of the 13 stations")
        self.zone = zone or eebc.station_zone(site)
        eebc.code_zone(self.zone)
        self.settings = settings or Settings.load()
        self.building = {c: float(building[c]) for c in [*KEPT, "orientation"]}
        self.typical = self._typical()                                        # retrofit: the existing office
        self.existing_glass = self.settings.catalogue["baselines"]["typical"]["glass"]      # None = not a catalogue glass
        self.existing_overhangs = dict.fromkeys(OVERHANGS, 0.0)
        self._describe_existing(existing or {})
        self.fixed: dict[str, float] = {c: d for c, d in self.existing_overhangs.items() if d > 0}
        self.locked = self._locks(locked or {})
        self.variables = self._variables(free_windows)
        self.names = [v.name for v in self.variables]
        self._overhang_rate = cost.overhang_rate(self.settings, mode)
        if any(self.existing_overhangs.values()):                             # those already there cost nothing
            self._overhang_rate = self._overhang_rate * np.array([d == 0 for d in self.existing_overhangs.values()], float)

    @property
    def n_variables(self) -> int:
        return len(self.variables)

    # -- products -------------------------------------------------------------------------------
    def _typical(self) -> dict:
        """The typical office: product properties of catalogue.yaml `baselines.typical`."""
        b, s = self.settings.catalogue["baselines"]["typical"], self.settings
        wall = s.product("walls", b["wall"])
        return {"wall_u_value": wall["wall_u_value"], "wall_thermal_mass": wall["wall_thermal_mass"],
                "wall_solar_absorptance": b["wall_solar_absorptance"], "roof_u_value": b["roof_u_value"],
                "roof_solar_absorptance": b["roof_solar_absorptance"], **glass_properties(s.product("glass", b["glass"]))}

    # -- the user's own building and wishes -------------------------------------------------------
    def _in_range(self, key: str, value) -> float:
        lo, hi = self.surrogate.bounds().loc[key, ["min", "max"]]
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise InputError(f"{key} = {value!r} is not a number") from None
        if not lo <= v <= hi:                                                 # also refuses nan
            raise InputError(f"{key} = {v:g} is outside the allowed range {lo:g} to {hi:g}")
        return v

    def _depth(self, key: str, value) -> float:
        v = round(self._in_range(key, value), 2)
        return 0.0 if v < MIN_OVERHANG else v

    def _describe_existing(self, existing: dict) -> None:
        """Each item: a product id of the catalogue, or its properties, e.g. {"glazing_u": 5.8, "glazing_shgc": 0.8,
        "vt": 0.85}; an item with one property may be a plain number. Items left out are those of the typical office."""
        for name, value in existing.items():
            if value is None:
                continue
            if name in OVERHANGS:
                self.existing_overhangs[name] = self._depth(name, value)
                continue
            if name not in GROUPS:
                raise InputError(f"existing: unknown item {name!r}; have {EXISTING}")
            need = ("glazing_u", "glazing_shgc", "vt") if name == "glass" else PROPERTIES[name]
            if isinstance(value, str):
                rec = next((r for r in self.settings.catalogue[GROUPS[name]] if r["id"] == value), None)
                if rec is None:
                    raise InputError(f"existing {name}: unknown product {value!r}; have "
                                     f"{[r['id'] for r in self.settings.catalogue[GROUPS[name]]]}, or give {list(need)}")
            else:
                rec = value if isinstance(value, dict) else {need[0]: value}
                if set(rec) != set(need):
                    raise InputError(f"existing {name}: give {list(need)}")
            if name == "glass":
                try:
                    vt, shgc = float(rec["vt"]), float(rec["glazing_shgc"])
                except (TypeError, ValueError):
                    raise InputError("existing glass: vt and glazing_shgc must be numbers") from None
                if not (0 < vt <= 1 and 0 < shgc <= 1):
                    raise InputError("existing glass: vt and glazing_shgc must be between 0 and 1")
                rec = {**rec, "vt_shgc_ratio": vt / shgc}
                self.existing_glass = value if isinstance(value, str) else None
            self.typical.update({c: self._in_range(c, rec[c]) for c in PROPERTIES[name]})

    def _locks(self, locked: dict) -> dict:
        out = {}
        for name, value in locked.items():
            if value is None:
                continue
            if name not in LOCKABLE:
                raise InputError(f"locked: unknown item {name!r}; have {LOCKABLE}")
            if self.mode == "retrofit" and name in ("wall", "orientation"):
                raise InputError(f"a retrofit always keeps its {name}; describe it as part of the existing building")
            if name in GROUPS:
                out[name] = value
                continue
            v = self._depth(name, value) if name in OVERHANGS else round(self._in_range(name, value))
            if self.existing_overhangs.get(name, 0) not in (0, v):
                raise InputError(f"{name}: the building already has an overhang of {self.existing_overhangs[name]:g} m there")
            out[name] = self.fixed[name] = float(v)
        return out

    def _insulated(self, u: float) -> float:
        """Roof U with boards added to the existing roof. The catalogue values are for a bare slab."""
        bare, now = float(self.settings.catalogue["baselines"]["typical"]["roof_u_value"]), self.typical["roof_u_value"]
        return u if self.mode == "new" or now == bare else round(1 / (1 / now + 1 / u - 1 / bare), 2)

    def _options(self, name: str) -> tuple[dict, ...]:
        s, group = self.settings, GROUPS[name]
        out = []
        if self.mode == "retrofit":
            out.append({"id": KEEP, "rate": 0.0, "film": 0.0, **{c: self.typical[c] for c in PROPERTIES[name]}})
        for rec in s.catalogue[group]:
            props = glass_properties(rec) if name == "glass" else {c: rec[c] for c in PROPERTIES[name]}
            if name == "roof_insulation":
                props = {"roof_u_value": self._insulated(props["roof_u_value"])}
                if props["roof_u_value"] < self.surrogate.bounds().loc["roof_u_value", "min"]:
                    continue                                                  # better than the model was trained for
            out.append({"id": rec["id"], "rate": cost.product_rate(s, group, rec["id"], self.mode), "film": 0.0, **props})
        if name == "glass" and self.mode == "retrofit":
            for rec in s.catalogue["films"]:
                if rec["on_glass"] == self.existing_glass:
                    rate = cost.product_rate(s, "films", rec["id"], self.mode)
                    out.append({"id": rec["id"], "rate": rate, "film": rate, **glass_properties(rec)})
        if name == "roof_insulation" and self.locked.get("roof_finish") == KEEP:
            out = [o for o in out if o["id"] == KEEP]                         # new insulation would bury the finish
        allowed = tuple(o for o in out if self._obeys_alone(o))
        if not allowed and self.locked.get("roof_finish") == KEEP:
            raise InputError("the roof needs insulation to obey the building code, and that covers the old finish: do not lock roof_finish")
        if not allowed:
            raise ValueError(f"no {name} in the catalogue obeys the code")
        if name in self.locked:
            want = self.locked[name]
            if want in {o["id"] for o in out} - {o["id"] for o in allowed}:
                raise InputError(f"{name}: {want!r} breaks a rule of the building code by itself; have {[o['id'] for o in allowed]}")
            allowed = tuple(o for o in allowed if o["id"] == want)
            if not allowed:
                raise InputError(f"locked {name}: {want!r} is not offered here; have {[o['id'] for o in out]}")
        return allowed

    @staticmethod
    def _obeys_alone(o: dict) -> bool:
        vt = o.get("vt_shgc_ratio", 1.0) * o.get("glazing_shgc", 1.0)
        return (o.get("roof_u_value", 0) <= eebc.ROOF_U_MAX and vt >= eebc.VLT_MIN - eebc.TOL
                and o.get("roof_solar_absorptance", 0) <= eebc.ROOF_ABSORPTANCE_MAX)

    def _variables(self, free_windows) -> list[Variable]:
        lists = [n for n in GROUPS if not (n == "wall" and self.mode == "retrofit")]
        bounds = self.surrogate.bounds()
        dims = [Variable(c, lo=bounds.loc[c, "min"], hi=bounds.loc[c, "max"]) for c in OVERHANGS]
        if self.mode == "new":
            dims.append(Variable("orientation", lo=bounds.loc["orientation", "min"], hi=bounds.loc["orientation", "max"]))
        dims = [d for d in dims if d.name not in self.fixed]
        if free_windows:
            dims += [Variable(c, lo=float(free_windows[0]), hi=float(free_windows[1])) for c in WINDOWS]
        return [Variable(n, options=self._options(n)) for n in lists] + dims

    # -- decoding and scoring -------------------------------------------------------------------
    def decode(self, X: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
        """X (n x variables, 0-1) -> designs, product ids, prices (Rs per m2 of item)."""
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != self.n_variables:
            raise ValueError(f"expected {self.n_variables} variables, got {X.shape[1]}")
        if not (np.isfinite(X).all() and X.min(initial=0) >= 0 and X.max(initial=0) <= 1):
            raise ValueError("candidate values must be from 0 to 1")
        n = len(X)
        col = {c: np.full(n, self.building[c]) for c in [*KEPT, "orientation"]}
        rate = {k: np.zeros(n) for k in [*GROUPS, "film"]}
        ids = {}
        col.update({c: np.full(n, v) for c, v in self.fixed.items()})
        if self.mode == "retrofit":
            col.update({c: np.full(n, float(self.typical[c])) for c in PROPERTIES["wall"]})
        for j, var in enumerate(self.variables):
            x = X[:, j]
            if var.options:
                i = np.minimum((x * len(var.options)).astype(int), len(var.options) - 1)
                take = lambda key: np.array([o[key] for o in var.options])[i]  # noqa: B023, E731
                ids[var.name] = take("id")
                rate[var.name] = take("rate")
                rate["film"] = rate["film"] + take("film")
                col.update({c: take(c).astype(float) for c in PROPERTIES[var.name]})
            else:
                v = np.round((var.lo + x * (var.hi - var.lo)) / STEP[var.name]) * STEP[var.name]
                v = np.clip(np.round(v, 4), var.lo, var.hi)
                col[var.name] = np.where(v < MIN_OVERHANG, 0.0, v) if var.name in OVERHANGS else v
        if self.mode == "retrofit":                             # a new screed buries the old finish: the roof is coated again
            buried = (ids["roof_insulation"] != KEEP) & (ids["roof_finish"] == KEEP)
            if buried.any():
                new = next(o for o in self.variables[self.names.index("roof_finish")].options if o["id"] != KEEP)
                ids["roof_finish"] = np.where(buried, new["id"], ids["roof_finish"])
                rate["roof_finish"] = np.where(buried, new["rate"], rate["roof_finish"])
                col["roof_solar_absorptance"] = np.where(buried, new["roof_solar_absorptance"], col["roof_solar_absorptance"])
        rates = {"window": rate["glass"], "overhang": self._overhang_rate, "film": rate["film"],
                 **{k: rate[k] for k in ("wall", "wall_paint", "roof_insulation", "roof_finish")}}
        return pd.DataFrame(col)[DESIGN_INPUTS], pd.DataFrame(ids), rates

    def evaluate(self, X: np.ndarray) -> Evaluation:
        D, ids, rates = self.decode(X)
        Y = self.surrogate.predict_values(D, self.site)
        F = np.column_stack([self._electricity(Y), cost.construction(D, rates)["construction_cost"].to_numpy()])
        return Evaluation(F, eebc.check(D, self.zone)[PATHS[self.path]].to_numpy(), D, ids, Y)

    def _electricity(self, Y: np.ndarray) -> np.ndarray:
        t = Surrogate.TARGETS
        return cost.electricity(Y[:, t.index("cooling_total_kwh_m2")], Y[:, t.index("eui_kwh_m2")],
                                float(self.settings.money("cop")))

    def _energy_table(self, Y: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame(Y, columns=Surrogate.TARGETS)
        out.insert(0, "electricity_kwh_m2", self._electricity(Y))
        out["cooling_electricity_kwh_m2"] = out["cooling_total_kwh_m2"] / float(self.settings.money("cop"))
        return out

    # -- full description -----------------------------------------------------------------------
    def describe(self, X: np.ndarray) -> pd.DataFrame:
        """One row per candidate; per m2 of total floor. Savings compare with the two reference offices of the same
        shape, windows and orientation; payback is against the typical office. The inputs are building-relative (the "north"
        facade of a building turned by 180 deg looks south), so `faces_n` ... `faces_w` give the true direction of each."""
        D, ids, rates = self.decode(X)
        true = COMPASS[np.round(eebc.facades(D)["azimuth"] / 45).astype(int) % 8]
        faces = pd.DataFrame(true, columns=["faces_n", "faces_e", "faces_s", "faces_w"])
        Y = self.surrogate.predict_values(D, self.site)
        energy = self._energy_table(Y)
        capital = cost.construction(D, rates)
        elec, peak = energy["electricity_kwh_m2"].to_numpy(), energy["peak_cooling_w_m2"].to_numpy()
        lcc = cost.life_cycle(D, capital["construction_cost"].to_numpy(), elec, peak, self.settings, self.mode,
                              film_rate=rates["film"])
        typical, minimum = self.reference("typical", D), self.reference("code_minimum", D)
        yearly = lambda t: (t["yearly_electricity_cost"] + t["yearly_demand_cost"]).to_numpy()  # noqa: E731
        compare = pd.DataFrame({
            "saving_vs_typical_pct": 100 * (1 - elec / typical["electricity_kwh_m2"].to_numpy()),
            "saving_vs_code_minimum_pct": 100 * (1 - elec / minimum["electricity_kwh_m2"].to_numpy()),
            "payback_vs_typical_years": cost.payback_years(
                capital["construction_cost"].to_numpy() - typical["construction_cost"].to_numpy(),
                yearly(typical) - yearly(lcc))})
        return pd.concat([ids, D, faces, energy, capital, lcc, eebc.check(D, self.zone), compare], axis=1)

    def reference(self, name: str, D: pd.DataFrame) -> pd.DataFrame:
        """The typical or the code-minimum office for each design: same shape, windows, orientation, air leakage and
        fins. The code-minimum office is not made of priced products, so it has no costs. In a retrofit "typical" means
        the existing office, as the user described it: nothing is bought."""
        base = self.settings.catalogue["baselines"]
        R = D.copy()
        R[OVERHANGS] = float(base[name]["overhang_depth"])
        if name == "typical":
            R = R.assign(**{c: float(v) for c, v in self.typical.items()})
            if self.mode == "retrofit":
                R = R.assign(**self.existing_overhangs)
        elif name == "code_minimum":
            b = base[name]
            glass = b["glazing"][eebc.code_zone(self.zone).replace("-", "_")]
            R = R.assign(wall_u_value=b["wall_u_value"], wall_solar_absorptance=b["wall_solar_absorptance"],
                         roof_u_value=b["roof_u_value"], roof_solar_absorptance=b["roof_solar_absorptance"],
                         glazing_u=glass["glazing_u"], glazing_shgc=glass["glazing_shgc"],
                         vt_shgc_ratio=b["vt_shgc_ratio"])                       # wall mass: same as the design
        else:
            raise ValueError(f"unknown reference office {name!r}")
        energy = self._energy_table(self.surrogate.predict_values(R, self.site)).set_axis(R.index)
        out = pd.concat([R, energy, eebc.check(R, self.zone)], axis=1)
        if name == "code_minimum":
            return out
        s, b, new = self.settings, base[name], self.mode == "new"
        paint = min(s.catalogue["wall_paints"], key=lambda r: abs(r["wall_solar_absorptance"] - b["wall_solar_absorptance"]))
        rates = {"window": cost.product_rate(s, "glass", b["glass"], "new") * new,
                 "wall": cost.product_rate(s, "walls", b["wall"], "new") * new,
                 "wall_paint": cost.product_rate(s, "wall_paints", paint["id"], "new") * new,
                 "roof_insulation": 0.0, "roof_finish": 0.0, "overhang": 0.0}    # bare concrete roof
        capital = cost.construction(R, rates)
        lcc = cost.life_cycle(R, capital["construction_cost"].to_numpy(), energy["electricity_kwh_m2"].to_numpy(),
                              energy["peak_cooling_w_m2"].to_numpy(), s, self.mode,
                              coated_roof=self.typical["roof_solar_absorptance"] <= eebc.ROOF_ABSORPTANCE_MAX)   # only a coating is this light
        return pd.concat([out, capital, lcc], axis=1)


assert set(GROUPS.values()) <= set(PRODUCT_LISTS)
