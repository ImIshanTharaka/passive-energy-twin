#!/usr/bin/env python3
"""
verify.py - checks the chosen designs with EnergyPlus and works out the savings (step 4.4, pass mark O3).

Which designs (4.4-A), five per case, taken from the saved list of best trade-offs by a fixed rule:
    cheapest             lowest construction cost
    recommended          lowest life-cycle cost
    lowest_electricity   lowest electricity
    other_glass          lowest life-cycle cost among the designs with another glass than the recommended one
    between              the listed design nearest the middle of the widest gap in construction cost left by the others
A design already taken (or a case with one glass only) is replaced by the same gap rule.
Comparison offices (4.4-B): typical and code-minimum, same shape, windows and orientation as the recommended design.
Savings (4.4-C): electricity, cooling and peak from EnergyPlus; life-cycle cost and payback worked out again from them.

O3, part 1: mean absolute electricity error of the listed designs <= 3 % (comparison offices shown separately).
O3, part 2: in every case the recommended design uses less electricity than both comparison offices in EnergyPlus.
            A win below 1 kWh/m2 passes and is written as "about equal". Fallback for a case that fails: the simulated
            design with the lowest life-cycle cost among those that do beat both offices.

    ./venv/bin/python optimiser/verify.py pick [--dev]       -> outputs/verify/samples.csv, picks.csv, pick_info.json
    simulation/runner/batch_runner.py with that samples.csv  -> outputs/verify/runs/          (command printed by `pick`)
    ./venv/bin/python optimiser/verify.py report [--dev]     -> outputs/verify/verify_report.md, designs.csv, savings.csv,
                                                                verify_result.json
Exit code of `report`: 0 = O3 met. --dev reads the short search in outputs/search_dev; never a result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optimiser import cost
from optimiser.check_search import read_case
from optimiser.problem import DesignProblem
from optimiser.search import OUT, PROJECT, git_state, make_problem, refuse_if_not_ready
from optimiser.settings import Settings, load_study
from sampling.transform import load_design_space
from surrogate.features import DESIGN_INPUTS
from surrogate.registry import Surrogate

ROLES = ["cheapest", "recommended", "lowest_electricity", "other_glass", "between"]
OFFICES = ["typical", "code_minimum"]
ERROR_MAX_PCT = 3.0                                                     # O3, plan section 6
ABOUT_EQUAL = 1.0                                                       # kWh/m2, plan section 7
BATCH = "verify"
SAMPLE_IDS = ["run_id", "batch", "design_set", "design_id", "climate_key"]
# EnergyPlus result column (runner/output_parser.py) -> name used here
RESULTS = {"cool_supply_total_kwh_m2": "cooling_total_kwh_m2", "eui_site_kwh_m2": "eui_kwh_m2",
           "peak_cool_steady_w_m2": "peak_cooling_w_m2", "lights_kwh_m2": "lighting_kwh_m2"}
MODEL = ["electricity_kwh_m2", "cooling_electricity_kwh_m2", *RESULTS.values()]


class VerifyError(RuntimeError):
    """The EnergyPlus results are incomplete or do not belong to the chosen designs."""


def folder(dev: bool) -> Path:
    return OUT / ("verify_dev" if dev else "verify")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── choosing the designs ────────────────────────────────────────────────────────────────────────

def pick_five(t: pd.DataFrame) -> dict[str, int]:
    """Row number of the five designs of one list, by role."""
    if len(t) < len(ROLES):
        raise VerifyError(f"only {len(t)} designs on the list")
    built, life = t["construction_cost"].to_numpy(float), t["life_cycle_cost"].to_numpy(float)
    best = int(life.argmin())
    other = np.flatnonzero(t["glass"].to_numpy() != t["glass"].iloc[best])
    wanted = {"recommended": best, "cheapest": int(built.argmin()), "lowest_electricity": int(t["electricity_kwh_m2"].to_numpy().argmin()),
              "other_glass": int(other[life[other].argmin()]) if len(other) else None}
    out: dict[str, int] = {}
    for role, i in wanted.items():
        if i is not None and i not in out.values():
            out[role] = i
    for role in ROLES:                                                  # the gap rule fills what is left
        if role not in out:
            taken = np.sort(built[list(out.values())])
            k = int(np.diff(taken).argmax()) if len(taken) > 1 else 0
            middle = (taken[k] + taken[min(k + 1, len(taken) - 1)]) / 2
            order = np.argsort(np.abs(built - middle), kind="stable")
            out[role] = int(next(i for i in order if i not in out.values()))
    return {r: out[r] for r in ROLES}


def film_rate(glass: pd.Series, s: Settings) -> np.ndarray:
    rates = {f["id"]: s.price(f"films.{f['id']}") for f in s.catalogue["films"]}
    return glass.map(rates).fillna(0.0).to_numpy(float)


def pick_case(p: DesignProblem, case: dict, lst: pd.DataFrame) -> pd.DataFrame:
    """Seven rows: five designs and two comparison offices, with the 23 inputs, model energy and construction cost."""
    chosen = pick_five(lst)
    t = lst.iloc[list(chosen.values())].copy()
    t.insert(0, "role", list(chosen))
    t.insert(1, "list_row", list(chosen.values()))
    rows = [t]
    base = lst.iloc[[chosen["recommended"]]][DESIGN_INPUTS].astype(float)
    for name in OFFICES:
        r = p.reference(name, base)
        r.insert(0, "role", name)
        rows.append(r)
    keep = ["role", "list_row", *[c for c in ("wall", "wall_paint", "roof_insulation", "roof_finish", "glass") if c in lst],
            *DESIGN_INPUTS, *MODEL, "construction_cost", "life_cycle_cost"]
    out = pd.concat(rows, ignore_index=True).reindex(columns=keep)
    out.insert(0, "case", case["id"])
    out.insert(1, "site", case["site"])
    out.insert(2, "mode", case["mode"])
    return out


def run_list(picks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(picks with run_id, samples for the batch runner). Identical buildings at the same site share one run."""
    space = load_design_space()
    text = [{k: (str(int(v)) if space.spec(k).is_integer else f"{v:.{space.spec(k).decimals}f}")
             for k, v in space.from_values(d).items()} for d in picks[space.sampled_names].astype(float).to_dict("records")]
    ids: dict[tuple, str] = {}
    rows, run_ids = [], []
    for site, d in zip(picks["site"], text):
        key = (site, *d.values())
        if key not in ids:
            did = f"V{len(ids) + 1:02d}"
            ids[key] = f"{BATCH}_{did}_{site}"
            rows.append({"run_id": ids[key], "batch": BATCH, "design_set": BATCH, "design_id": did, "climate_key": site, **d})
        run_ids.append(ids[key])
    out = picks.copy()
    out.insert(3, "run_id", run_ids)
    return out, pd.DataFrame(rows)[[*SAMPLE_IDS, *space.idf_names]]


def pick(dev: bool, only: list[str] | None = None) -> int:
    study, settings, git = load_study(), Settings.load(), git_state()
    if not dev:
        refuse_if_not_ready(settings, git)
        if only:
            raise VerifyError("the official check covers all cases")
    d = folder(dev)
    if (d / "runs" / "run_log.csv").exists():
        raise VerifyError(f"{d.name}/runs already holds EnergyPlus runs; move that folder away before choosing again")
    surrogate, tables, source = Surrogate.load(), [], {}
    for case in study["cases"]:
        if only and case["id"] not in only:
            continue
        path = OUT / ("search_dev" if dev else "search") / case["id"]
        _, lst, _, _ = read_case(path, study, dev)
        tables.append(pick_case(make_problem(case, surrogate, study, settings), case, lst))
        source[case["id"]] = sha(path / "list.csv")
    picks, samples = run_list(pd.concat(tables, ignore_index=True))
    d.mkdir(parents=True, exist_ok=True)
    picks.to_csv(d / "picks.csv", index=False)
    samples.to_csv(d / "samples.csv", index=False, lineterminator="\n")
    (d / "pick_info.json").write_text(json.dumps(
        {"dev": dev, "git": git, "designs_and_offices": len(picks), "runs": len(samples), "lists_sha256": source,
         "samples_sha256": sha(d / "samples.csv"), "picks_sha256": sha(d / "picks.csv")}, indent=2), encoding="utf-8")
    rel = d.relative_to(PROJECT)
    print(f"{len(picks)} designs and offices, {len(samples)} different EnergyPlus runs -> {rel}/samples.csv\nNext:\n"
          f"  ./venv/bin/python simulation/runner/batch_runner.py --samples {rel}/samples.csv --out {rel}/runs --workers 8\n"
          f"  ./venv/bin/python optimiser/verify.py report{' --dev' if dev else ''}")
    return 0


# ── reading EnergyPlus ──────────────────────────────────────────────────────────────────────────

def read_runs(d: Path, dev: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(picks, EnergyPlus results by run_id), refused unless every run is there, clean and from committed code."""
    from runner.output_parser import parse_batch
    info = json.loads((d / "pick_info.json").read_text(encoding="utf-8"))
    for name in ("samples", "picks"):
        if sha(d / f"{name}.csv") != info[f"{name}_sha256"]:
            raise VerifyError(f"{name}.csv was changed after the designs were chosen")
    runs = d / "runs"
    if not (runs / "run_log.csv").exists():
        raise VerifyError("no EnergyPlus runs yet; run `verify.py pick` and then the batch runner")
    meta = json.loads((runs / "run_meta.json").read_text(encoding="utf-8"))
    if any(m["samples_sha256"] != info["samples_sha256"] for m in meta):
        raise VerifyError("the runs were made with another samples.csv")
    if not dev and any(m["git_dirty_paths"] != [] or m["allow_dirty"] or m["operation"] != "config/operation.yaml" for m in meta):
        raise VerifyError("the runs were not made with committed code and the standard operation settings")
    results = runs / "results.csv"
    if not results.exists() or results.stat().st_mtime < (runs / "run_log.csv").stat().st_mtime:
        parse_batch(runs)
    bad = pd.read_csv(runs / "results_errors.csv")
    if len(bad):
        raise VerifyError(f"EnergyPlus results with problems: {bad.to_dict('records')[:5]}")
    r = pd.read_csv(results, float_precision="round_trip").set_index("run_id")[list(RESULTS)].rename(columns=RESULTS)
    picks = pd.read_csv(d / "picks.csv", float_precision="round_trip", keep_default_na=False, na_values=[""])
    missing = sorted(set(picks["run_id"]) - set(r.index))
    if missing or r.isna().any().any():
        raise VerifyError(f"missing or empty results: {missing[:5] or 'NaN'}; run the batch runner with --rerun-failed")
    return picks, r


# ── comparing ───────────────────────────────────────────────────────────────────────────────────

def compare(picks: pd.DataFrame, results: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Every design and office with its EnergyPlus values (ep_...), errors and money worked out from EnergyPlus."""
    t = picks.reset_index(drop=True).copy()
    for c in RESULTS.values():
        t[f"ep_{c}"] = results.loc[t["run_id"], c].to_numpy(float)
    cop = float(s.money("cop"))
    t["ep_electricity_kwh_m2"] = cost.electricity(t["ep_cooling_total_kwh_m2"], t["ep_eui_kwh_m2"], cop)
    t["ep_cooling_electricity_kwh_m2"] = t["ep_cooling_total_kwh_m2"] / cop
    for short, c in (("electricity", "electricity_kwh_m2"), ("peak", "peak_cooling_w_m2")):
        t[f"{short}_error_pct"] = 100 * (t[c] / t[f"ep_{c}"] - 1)
    t["electricity_error"] = t["electricity_kwh_m2"] - t["ep_electricity_kwh_m2"]
    parts = []
    for (mode, office), g in t.groupby(["mode", t["role"] == "typical"], sort=False):
        g = g[g["role"] != "code_minimum"]                              # not made of priced products: no costs
        if len(g):
            parts.append(cost.life_cycle(g, g["construction_cost"].to_numpy(float), g["ep_electricity_kwh_m2"].to_numpy(),
                                         g["ep_peak_cooling_w_m2"].to_numpy(), s, mode, coated_roof=not office,
                                         film_rate=0.0 if office else film_rate(g["glass"], s)))
    money = pd.concat(parts)
    t["ep_yearly_cost"] = (money["yearly_electricity_cost"] + money["yearly_demand_cost"]).reindex(t.index)
    t["ep_life_cycle_cost"] = money["life_cycle_cost"].reindex(t.index)
    return t


def savings(t: pd.DataFrame) -> pd.DataFrame:
    """One row per case: the recommended design against the two offices, all from EnergyPlus, with the model beside it."""
    rows = []
    for case, g in t.groupby("case", sort=False):
        r = g.set_index("role")
        rec, typ, low = r.loc["recommended"], r.loc["typical"], r.loc["code_minimum"]
        designs = r.loc[ROLES]
        e = "ep_electricity_kwh_m2"
        beats = designs[designs[e] < min(typ[e], low[e])]
        margin = float(min(typ[e], low[e]) - rec[e])
        pct = lambda a, b: float(100 * (1 - a / b)) if b else float("nan")  # noqa: E731
        order = lambda c: list(designs[c].sort_values(kind="stable").index)  # noqa: E731
        rows.append({
            "case": case, "ep_typical": typ[e], "ep_code_minimum": low[e], "ep_recommended": rec[e],
            "saving_vs_typical_pct": pct(rec[e], typ[e]), "saving_vs_code_minimum_pct": pct(rec[e], low[e]),
            "saving_vs_code_minimum": float(low[e] - rec[e]),
            "cooling_saving_vs_typical_pct": pct(rec["ep_cooling_total_kwh_m2"], typ["ep_cooling_total_kwh_m2"]),
            "cooling_saving_vs_code_minimum_pct": pct(rec["ep_cooling_total_kwh_m2"], low["ep_cooling_total_kwh_m2"]),
            "peak_saving_vs_typical_pct": pct(rec["ep_peak_cooling_w_m2"], typ["ep_peak_cooling_w_m2"]),
            "model_saving_vs_typical_pct": pct(rec["electricity_kwh_m2"], typ["electricity_kwh_m2"]),
            "model_saving_vs_code_minimum_pct": pct(rec["electricity_kwh_m2"], low["electricity_kwh_m2"]),
            "extra_construction_cost": float(rec["construction_cost"] - typ["construction_cost"]),
            "yearly_saving": float(typ["ep_yearly_cost"] - rec["ep_yearly_cost"]),
            "payback_years": float(cost.payback_years(rec["construction_cost"] - typ["construction_cost"],
                                                      typ["ep_yearly_cost"] - rec["ep_yearly_cost"])),
            "life_cycle_saving_vs_typical_pct": pct(rec["ep_life_cycle_cost"], typ["ep_life_cycle_cost"]),
            "margin": margin, "pass": margin > 0, "about_equal": 0 < margin < ABOUT_EQUAL,
            "fallback": "" if margin > 0 else (str(beats["ep_life_cycle_cost"].idxmin()) if len(beats) else "none"),
            "recommended_still_lowest_life_cycle": bool(rec["ep_life_cycle_cost"] <= designs["ep_life_cycle_cost"].min()),
            "lowest_life_cycle_role": str(designs["ep_life_cycle_cost"].idxmin()),
            "extra_life_cycle_pct": float(100 * (rec["ep_life_cycle_cost"] / designs["ep_life_cycle_cost"].min() - 1)),
            "same_electricity_order": order("electricity_kwh_m2") == order(e),
            "glass_recommended": rec["glass"], "glass_other": designs.loc["other_glass", "glass"],
            "other_glass_extra_life_cycle_pct": float(100 * (designs.loc["other_glass", "ep_life_cycle_cost"] / rec["ep_life_cycle_cost"] - 1))})
    return pd.DataFrame(rows)


def judge(t: pd.DataFrame, sv: pd.DataFrame) -> dict:
    listed = t["role"].isin(ROLES)
    err = lambda m, c: float(t.loc[m, c].abs().mean())  # noqa: E731
    mean = err(listed, "electricity_error_pct")
    part1, part2 = mean <= ERROR_MAX_PCT, bool(sv["pass"].all())
    return {"O3": bool(part1 and part2), "part1_error": bool(part1), "part2_beats_both_offices": part2,
            "designs": int(listed.sum()), "mean_abs_error_pct": mean, "mean_abs_error_kwh_m2": err(listed, "electricity_error"),
            "mean_error_kwh_m2": float(t.loc[listed, "electricity_error"].mean()),
            "worst_abs_error_pct": float(t.loc[listed, "electricity_error_pct"].abs().max()),
            "offices_mean_abs_error_pct": err(~listed, "electricity_error_pct"),
            "peak_mean_abs_error_pct": err(listed, "peak_error_pct"),
            "by_case": {k: err(listed & (t["case"] == k), "electricity_error_pct") for k in sv["case"]},
            "cases_failed": sv.loc[~sv["pass"], "case"].tolist(), "about_equal": sv.loc[sv["about_equal"], "case"].tolist()}


def write_report(res: dict, t: pd.DataFrame, sv: pd.DataFrame) -> str:
    yes = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    L = ["# Chosen designs checked with EnergyPlus" + (" (DEV, not a result)" if res["dev"] else ""), "",
         f"**O3: {yes(res['O3'])}** ({res['runs']} EnergyPlus runs, code `{res['simulation_commit']}`)", "",
         f"- Part 1, average electricity error {res['mean_abs_error_pct']:.2f} % (limit {ERROR_MAX_PCT:g} %): **{yes(res['part1_error'])}**. "
         f"{res['designs']} designs; {res['mean_abs_error_kwh_m2']:.2f} kWh/m2 on average, worst {res['worst_abs_error_pct']:.2f} %; "
         f"the model is {'too low' if res['mean_error_kwh_m2'] < 0 else 'too high'} by {abs(res['mean_error_kwh_m2']):.2f} kWh/m2 on balance.",
         f"- Part 2, the recommended design uses less electricity than both comparison offices: **{yes(res['part2_beats_both_offices'])}**"
         + (f". Failed: {', '.join(res['cases_failed'])}" if res["cases_failed"] else "")
         + (f". About equal (win below {ABOUT_EQUAL:g} kWh/m2): {', '.join(res['about_equal'])}" if res["about_equal"] else ""),
         f"- Without a mark: comparison offices {res['offices_mean_abs_error_pct']:.2f} % electricity error; peak cooling of the designs "
         f"{res['peak_mean_abs_error_pct']:.2f} %.", "",
         "## Savings of the recommended design, from EnergyPlus (the model's value in brackets)", "",
         "| Case | Typical | Code-minimum | Recommended, kWh/m2 | Saving vs typical | vs code minimum | Cooling saving vs typical | vs code minimum | Payback, years | Life-cycle cost saving | Beats both |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sv.itertuples():
        L.append(f"| {r.case} | {r.ep_typical:.1f} | {r.ep_code_minimum:.1f} | {r.ep_recommended:.1f} | {r.saving_vs_typical_pct:.1f} % ({r.model_saving_vs_typical_pct:.1f}) "
                 f"| {r.saving_vs_code_minimum_pct:.1f} % ({r.model_saving_vs_code_minimum_pct:.1f}) | {r.cooling_saving_vs_typical_pct:.1f} % "
                 f"| {r.cooling_saving_vs_code_minimum_pct:.1f} % | {r.payback_years:.1f} | {r.life_cycle_saving_vs_typical_pct:.1f} % "
                 f"| {'about equal' if r.about_equal else yes(r[sv.columns.get_loc('pass') + 1])} |")
    L += ["", "## Do the choices survive?", "",
          "| Case | Average error, % | Same electricity order | Recommended still lowest life-cycle cost of the five | Glass: recommended | other | Other glass: extra life-cycle cost |",
          "|---|---|---|---|---|---|---|"]
    for r in sv.itertuples():
        still = "yes" if r.recommended_still_lowest_life_cycle else f"no: {r.lowest_life_cycle_role} is {r.extra_life_cycle_pct:.2f} % cheaper"
        L.append(f"| {r.case} | {res['by_case'][r.case]:.2f} | {'yes' if r.same_electricity_order else 'no'} | {still} | {r.glass_recommended} "
                 f"| {r.glass_other} | {r.other_glass_extra_life_cycle_pct:+.2f} % |")
    for r in sv[~sv["pass"]].itertuples():
        L.append(f"\nFallback for {r.case}: {r.fallback}")
    L += ["", "## All runs", "", "| Case | Building | Model, kWh/m2 | EnergyPlus, kWh/m2 | Error | Peak: model | EnergyPlus, W/m2 |", "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        L.append(f"| {r.case} | {r.role} | {r.electricity_kwh_m2:.1f} | {r.ep_electricity_kwh_m2:.1f} | {r.electricity_error_pct:+.2f} % "
                 f"| {r.peak_cooling_w_m2:.1f} | {r.ep_peak_cooling_w_m2:.1f} |")
    return "\n".join(L) + "\n"


def report(dev: bool) -> int:
    d = folder(dev)
    picks, results = read_runs(d, dev)
    settings = Settings.load()
    if not dev:
        refuse_if_not_ready(settings, git_state())
    t = compare(picks, results, settings)
    sv = savings(t)
    commits = {m["git_commit"] for m in json.loads((d / "runs" / "run_meta.json").read_text(encoding="utf-8"))}
    if len(commits) != 1:
        raise VerifyError(f"the runs come from different code versions: {sorted(map(str, commits))}")
    res = {"dev": dev, "simulation_commit": commits.pop(), "runs": int(picks["run_id"].nunique()), **judge(t, sv)}
    t.to_csv(d / "designs.csv", index=False)
    sv.to_csv(d / "savings.csv", index=False)
    (d / "verify_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    text = write_report(res, t, sv)
    (d / "verify_report.md").write_text(text, encoding="utf-8")
    print(text.split("## Do the choices")[0])
    return 0 if res["O3"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: check the chosen designs with EnergyPlus (O3) and report savings")
    ap.add_argument("stage", choices=("pick", "report"))
    ap.add_argument("--dev", action="store_true", help="use the short search in outputs/search_dev (never a result)")
    ap.add_argument("--case", nargs="+", help="pick --dev only: these case ids")
    a = ap.parse_args(argv)
    return pick(a.dev, a.case) if a.stage == "pick" else report(a.dev)


if __name__ == "__main__":
    sys.exit(main())
