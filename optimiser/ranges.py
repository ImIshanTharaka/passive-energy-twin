#!/usr/bin/env python3
"""
ranges.py - the likely range (90 %) of electricity, for the AC efficiency (COP) the user types (step 5.2).

    half = ElectricityRange.load().half_width("standard", cop=3.0)       # 0.99: electricity +/- 0.99 kWh/m2 a year

The surrogate has ranges for cooling, EUI, peak cooling and lighting (3T.5), but not for electricity, which the tool works
out afterwards: electricity = (EUI - cooling) + cooling / COP. So its error is (e_EUI - e_cooling) + e_cooling / COP, with
the two errors of the same building. Same method as 3T.5: take the saved predictions of models that had not seen the
building, work out the error of electricity, and use the size that 90 % of the errors stay under (plain split-conformal).
Nothing is simulated or trained. As in 3T.5 there are two ranges:
    standard   new designs at the 10 training stations                       4,000 errors
    new_site   every station left out in turn, without Nuwara Eliya (3T1-D4)   3,600 errors
The form is "+/- a fixed amount", which the 3T.5 rule gave for all four outputs; the report shows what it gives here.

    ./venv/bin/python optimiser/ranges.py        # builds outputs/ranges/electricity_errors.csv.gz and range_report.md
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from optimiser.cost import electricity
from surrogate import uncertainty as U
from surrogate.paths import PROJECT_ROOT

FOLDER = PROJECT_ROOT / "optimiser" / "outputs" / "ranges"
ERRORS = FOLDER / "electricity_errors.csv.gz"
REPORT = FOLDER / "range_report.md"
COOLING, EUI = "cooling_total_kwh_m2", "eui_kwh_m2"
SCHEMES = {"standard": ("grouped", "fold"), "new_site": ("loco", "climate_key")}     # saved predictions, group kept out in the test
REPORT_COPS = (2.0, 2.5, 3.0, 4.0, 6.0, 10.0)


@dataclass(frozen=True)
class ElectricityRange:
    errors: dict[str, np.ndarray]              # range type -> n x 2: error of cooling, error of EUI (truth - prediction)

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls) -> "ElectricityRange":
        t = pd.read_csv(ERRORS)
        return cls({k: g[["cooling_error", "eui_error"]].to_numpy(float) for k, g in t.groupby("range_type")})

    def half_width(self, range_type: str, cop: float) -> float:
        e = self.errors[range_type]
        return U.conformal_quantile(np.abs(electricity(e[:, 0], e[:, 1], float(cop))), U.LEVEL)


# ── build and report (reads the research files; the tool never does) ────────────────────────────

def saved_predictions(range_type: str) -> pd.DataFrame:
    """Truth and prediction of cooling and EUI, both from the deployed network, one row per building."""
    scheme, _ = SCHEMES[range_type]
    keys = ["run_id", "design_id", "climate_key", "fold"]
    t = U.errors_frame(COOLING, scheme, False).merge(U.errors_frame(EUI, scheme, False), on=keys, suffixes=("_cooling", "_eui"),
                                                     validate="one_to_one")
    if range_type == "new_site":
        t = t[~t["climate_key"].isin(U.EXTRAPOLATION_STATIONS)]
    return t.reset_index(drop=True)


def unseen_test_designs() -> pd.DataFrame:
    """The locked test of 3T.7 (scored once, 21 Dec 2026). Used only to look at the finished range, never to set it."""
    p = pd.read_csv(PROJECT_ROOT / "surrogate" / "outputs" / "final_test" / "predictions.csv.gz")
    w = p[p["target"].isin([COOLING, EUI])].pivot(index=["run_id", "climate_key", "batch", "range_type"], columns="target", values=["y", "yhat"])
    return pd.DataFrame({"y_cooling": w["y", COOLING], "y_eui": w["y", EUI], "yhat_cooling": w["yhat", COOLING],
                         "yhat_eui": w["yhat", EUI]}).reset_index()


def as_electricity(t: pd.DataFrame, cop: float) -> pd.DataFrame:
    return t.assign(y=electricity(t["y_cooling"], t["y_eui"], cop), yhat=electricity(t["yhat_cooling"], t["yhat_eui"], cop))


def build() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    frames = {k: saved_predictions(k) for k in SCHEMES}
    pd.concat([pd.DataFrame({"range_type": k, "cooling_error": t["y_cooling"] - t["yhat_cooling"], "eui_error": t["y_eui"] - t["yhat_eui"]})
               for k, t in frames.items()]).round(6).to_csv(ERRORS, index=False, compression={"method": "gzip", "mtime": 0})
    ElectricityRange.load.cache_clear()
    r, test = ElectricityRange.load(), unseen_test_designs()
    L = ["# Likely range of electricity (step 5.2)", "",
         "Built by `optimiser/ranges.py` from the saved predictions of 3T.5. No new simulation or training. Level 90 %.", "",
         "**Coverage** = the share of buildings whose EnergyPlus result falls inside the range; the aim is 90 %, accepted 85 to 95 % as in 3T.5.",
         "*Practice*: the group being scored never helps to set its own range. *Unseen*: the locked test designs of 3T.7, looked at after the range was fixed.", "",
         "| COP | Case | Range, kWh/m² | Coverage, practice | Stations outside 85–95 % | Coverage, unseen (n) | Form by the 3T.5 rule |", "|---|---|---|---|---|---|---|"]
    for cop in REPORT_COPS:
        for kind, t in frames.items():
            f = as_electricity(t, cop)
            res = {}
            for form in U.FORMS:
                iv = U.nested_intervals(f, SCHEMES[kind][1], form)
                res[form] = U.overall(iv, U.coverage_by_station(iv))
            a, q = res["absolute"], r.half_width(kind, cop)
            e = as_electricity(test[test["range_type"] == kind], cop)
            hit = ((e["y"] - e["yhat"]).abs() <= q)
            L.append(f"| {cop:g} | {'known station' if kind == 'standard' else 'new site'} | ± {q:.2f} | {a['coverage']:.1%} | "
                     f"{a['n_stations_outside_band']} of {a['n_stations']} | {hit.mean():.1%} ({len(hit)}) | "
                     f"{'fixed amount' if U.choose_form(res)[0] == 'absolute' else 'percentage'} |")
    L += ["", "## Unseen designs by station, COP 3", "", "| Station | Case | Buildings | Coverage | Mean error, kWh/m² |", "|---|---|---|---|---|"]
    e = as_electricity(test, 3.0)
    e["q"] = e["range_type"].map({k: r.half_width(k, 3.0) for k in SCHEMES})
    for (kind, key), g in e.groupby(["range_type", "climate_key"]):
        L.append(f"| {key} | {'known station' if kind == 'standard' else 'new site'} | {len(g)} | {((g['y'] - g['yhat']).abs() <= g['q']).mean():.0%} | {(g['yhat'] - g['y']).mean():+.2f} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {ERRORS.relative_to(PROJECT_ROOT)} and {REPORT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    sys.exit(build())
