#!/usr/bin/env python3
"""
check_search.py - pass marks O1 and O2 on the saved output of search.py, and the tables of step 4.3.

O1  every listed design obeys the rules: 100 %. Rules, costs and product properties are worked out a second time by
    tests/by_hand.py, which shares no code with the search.
O2  in every case the middle NSGA-II run (median quality score) beats the middle random run, and covers >= 95 % of the
    quality score of the merged list. Also shown, without a mark: does it beat even the best random run?
No mark: how much dearer (life-cycle cost) is the design recommended by one NSGA-II run alone than by the merged list?
    It can be slightly negative: life-cycle cost also counts peak cooling, which is not a goal of the search, so a design that
    the merged list drops as beaten can be a little cheaper over its life.

    ./venv/bin/python optimiser/check_search.py [--dev]
reads optimiser/outputs/search/<case>/ and writes there: check_result.json, search_report.md, methods.csv, recommended.csv.
Exit code 0 = both marks met.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optimiser.search import OUT, final_list, make_problem, pareto_mask
from optimiser.settings import CATALOGUE_PATH, ECONOMICS_PATH, STUDY_PATH, Settings, load_study
from surrogate.registry import REGISTRY_PATH, Surrogate

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import by_hand as H                                                     # noqa: E402

SHARE_MIN = 0.95                                                        # O2, plan section 6
CODE_ZONE = {"warm-humid": "warm_humid", "warm-dry": "warm_dry", "mixed": "warm_dry", "upland": "upland"}
LISTS = {"wall": ("walls", ("wall_u_value", "wall_thermal_mass")), "wall_paint": ("wall_paints", ("wall_solar_absorptance",)),
         "roof_insulation": ("roof_insulation", ("roof_u_value",)), "roof_finish": ("roof_finishes", ("roof_solar_absorptance",)),
         "glass": ("glass", ("glazing_u", "glazing_shgc"))}
SHOWN = ["wall", "wall_paint", "roof_insulation", "roof_finish", "glass", "overhang_depth_n", "overhang_depth_e",
         "overhang_depth_s", "overhang_depth_w", "orientation", "faces_n", "faces_e", "faces_s", "faces_w", "wwr_north",
         "wwr_east", "wwr_south", "wwr_west", "electricity_kwh_m2", "cooling_electricity_kwh_m2", "peak_cooling_w_m2",
         "construction_cost", "life_cycle_cost", "ettv", "ok_prescriptive", "saving_vs_typical_pct",
         "saving_vs_code_minimum_pct", "payback_vs_typical_years"]


class CheckError(RuntimeError):
    """The saved output is incomplete or does not belong to the current settings."""


def near(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(b))


def product_values(d: dict, name: str) -> dict:
    """What the catalogue says about the chosen product ('keep' = the typical office)."""
    group, columns = LISTS[name]
    typical = H.CAT["baselines"]["typical"]
    if d[name] != "keep":
        films = {f["id"]: f for f in H.CAT["films"]} if name == "glass" else {}
        rec = films.get(d[name]) or next(r for r in H.CAT[group] if r["id"] == d[name])
    elif name == "glass":
        rec = next(r for r in H.CAT["glass"] if r["id"] == typical["glass"])
    else:
        rec = typical
    out = {c: rec[c] for c in columns}
    if name == "glass":
        out["vt_shgc_ratio"] = rec["vt"] / rec["glazing_shgc"]
    return out


def faults(d: dict, case: dict, zone: str, building: dict) -> list[str]:
    """Everything wrong with one listed design; empty = fine."""
    out = []
    if not (H.obeys_prescriptive(d, CODE_ZONE[zone]) if case["path"] == "prescriptive" else H.obeys_main(d)):
        out.append("breaks a code rule")
    for name in LISTS:
        if name in d and not all(near(d[c], v) for c, v in product_values(d, name).items()):
            out.append(f"{name}: properties differ from the catalogue")
    free = [] if case["mode"] == "retrofit" else ["orientation"]
    if "free_windows" in case:
        lo, hi = case["free_windows"]
        windows = [c for c in building if c.startswith("wwr_")]
        free += windows
        if not all(lo - 1e-9 <= d[c] <= hi + 1e-9 for c in windows):
            out.append("window size outside the allowed range")
    if not all(near(d[c], v) for c, v in building.items() if c not in free):
        out.append("an input that must stay fixed was changed")
    if case["mode"] == "retrofit":
        old = next(r for r in H.CAT["walls"] if r["id"] == H.CAT["baselines"]["typical"]["wall"])
        if not (near(d["wall_u_value"], old["wall_u_value"]) and near(d["wall_thermal_mass"], old["wall_thermal_mass"])):
            out.append("the existing wall was changed")
    built = H.construction(d, d, case["mode"])
    if not near(built, d["construction_cost"]):
        out.append("construction cost differs")
    cop = H.ECO["cop"]
    kwh = d["eui_kwh_m2"] - d["cooling_total_kwh_m2"] * (1 - 1 / cop)
    if not near(kwh, d["electricity_kwh_m2"], 1e-6):
        out.append("electricity differs")
    if not near(H.life_cycle(d, d, case["mode"], built, d["electricity_kwh_m2"], d["peak_cooling_w_m2"]), d["life_cycle_cost"]):
        out.append("life-cycle cost differs")
    return out


def read_case(folder: Path, study: dict, dev: bool) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    names = ["summary.json", "list.csv", "runs.csv", "fronts.csv.gz"]
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        raise CheckError(f"{folder.name}: missing {missing}; run search.py for this case")
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    lst, runs, fronts = (pd.read_csv(folder / n, float_precision="round_trip", keep_default_na=False) for n in names[1:])
    if "official" not in s:
        raise CheckError(f"{folder.name}: the search did not finish this case")
    now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (CATALOGUE_PATH, ECONOMICS_PATH, STUDY_PATH, REGISTRY_PATH)}
    changed = [k for k, v in now.items() if s["sha256"].get(k) != v]
    if changed:
        raise CheckError(f"{folder.name}: {changed} changed after the search")
    cfg = study["search"]
    use = {**cfg, **cfg["dev"]} if dev else cfg
    if s["official"] == dev or (not dev and s["git"]["uncommitted_code"] != []):
        raise CheckError(f"{folder.name}: not {'a dev' if dev else 'an official'} run")
    n = runs.groupby("method")["seed"].nunique().to_dict()
    if n != dict.fromkeys(cfg["methods"], use["repeats"]) or len(runs) != len(n) * use["repeats"]:
        raise CheckError(f"{folder.name}: expected {use['repeats']} runs per method, got {n}")
    if not (runs["tries"] == use["designs_per_run"]).all():
        raise CheckError(f"{folder.name}: the methods did not get the same number of tries")
    return s, lst, runs, fronts


def judge_o1(lst: pd.DataFrame, case: dict, zone: str, building: dict) -> dict:
    found = [faults(d, case, zone, building) for d in lst.to_dict("records")]
    list_faults = []
    if not pareto_mask(lst[["electricity_kwh_m2", "construction_cost"]].to_numpy()).all():
        list_faults.append("a listed design is beaten by another one")
    marked = lst.index[lst["recommended"]]
    if len(marked) != 1 or lst["life_cycle_cost"].iloc[marked[0]] != lst["life_cycle_cost"].min():
        list_faults.append("the recommended design is not the one with the lowest life-cycle cost")
    bad = sum(bool(f) for f in found)
    return {"designs": len(lst), "designs_with_a_fault": bad, "faults": sorted({x for f in found for x in f} | set(list_faults)),
            "pass": len(lst) > 0 and bad == 0 and not list_faults}


def judge_o2(runs: pd.DataFrame) -> dict:
    q = runs.groupby("method")["quality"]
    nsga, random = q.median()["nsga2"], q.median()["random"]
    share = runs.groupby("method")["share_of_merged"].median()
    lowest = runs.loc[runs["method"] == "nsga2", "share_of_merged"].min()
    return {"share_nsga2": float(share["nsga2"]), "share_nsga2_lowest_run": float(lowest), "share_ga": float(share["ga"]),
            "share_random": float(share["random"]), "beats_random": bool(nsga > random),
            "beats_best_random_run": bool(nsga > q.max()["random"]), "pass": bool(nsga > random and share["nsga2"] >= SHARE_MIN)}


def one_run_alone(problem, fronts: pd.DataFrame, best: float) -> list[float]:
    """Extra life-cycle cost (%) of the design recommended by each single NSGA-II run."""
    f = fronts[fronts["method"] == "nsga2"]
    return [float(100 * (final_list(problem, g[problem.names].to_numpy())["life_cycle_cost"].min() / best - 1))
            for _, g in f.groupby("seed")]


def report(res: dict, rec: pd.DataFrame) -> str:
    yes = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    L = ["# Search: check of the saved output" + (" (DEV, not a result)" if res["dev"] else ""), "",
         f"Code commit of the search: `{res['search_commit']}`", "",
         f"- **O1, all listed designs obey the rules: {yes(res['O1'])}** ({res['designs']} designs, each checked by a separate calculation)",
         f"- **O2, the search is good: {yes(res['O2'])}**", "",
         "Share of the merged list's quality score, middle run of each method:", "",
         "| Case | Designs | NSGA-II | NSGA-II, worst run | GA | Random | Beats even the best random run | One run alone: extra life-cycle cost, median / worst | O1 | O2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cases"].items():
        a, b, e = c["O1"], c["O2"], c["one_run_extra_cost_pct"]
        L.append(f"| {k} | {a['designs']} | {b['share_nsga2']:.1%} | {b['share_nsga2_lowest_run']:.1%} | {b['share_ga']:.1%} | {b['share_random']:.1%} "
                 f"| {'yes' if b['beats_best_random_run'] else 'no'} | {np.median(e):.2f} % / {max(e):.2f} % | {yes(a['pass'])} | {yes(b['pass'])} |")
    L += ["", "A negative extra cost is possible: life-cycle cost also counts peak cooling, which is not a goal of the search."]
    for k, c in res["cases"].items():
        if c["O1"]["faults"]:
            L.append(f"\n{k}: {'; '.join(c['O1']['faults'])}")
    L += ["", "Recommended designs (lowest life-cycle cost). Overhangs by true direction. Predicted by the surrogate, not yet checked with EnergyPlus.", "",
          "| Case | Wall | Paint | Roof insulation | Roof finish | Glass | Overhangs, m | Electricity, kWh/m2 | Construction, Rs/m2 | Life-cycle, Rs/m2 | Saving vs typical | vs code minimum | Payback, years |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rec.iterrows():
        shade = ", ".join(f"{r['faces_' + s]} {r['overhang_depth_' + s]:.2f}" for s in "nesw")
        L.append(f"| {k} | {r['wall']} | {r['wall_paint']} | {r['roof_insulation']} | {r['roof_finish']} | {r['glass']} | {shade} "
                 f"| {r['electricity_kwh_m2']:.1f} | {r['construction_cost']:,.0f} | {r['life_cycle_cost']:,.0f} | {r['saving_vs_typical_pct']:.1f} % "
                 f"| {r['saving_vs_code_minimum_pct']:.1f} % | {r['payback_vs_typical_years']:.1f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: check the saved search output (O1, O2)")
    ap.add_argument("--dev", action="store_true", help="check outputs/search_dev instead")
    a = ap.parse_args(argv)
    folder, study = OUT / ("search_dev" if a.dev else "search"), load_study()
    surrogate, settings = Surrogate.load(), Settings.load()
    cases, rows, methods, commits = {}, {}, [], set()
    for case in study["cases"]:
        k = case["id"]
        s, lst, runs, fronts = read_case(folder / k, study, a.dev)
        problem = make_problem(case, surrogate, study, settings)
        commits.add(s["git"]["commit"])
        cases[k] = {"O1": judge_o1(lst, case, s["zone"], study["building"]), "O2": judge_o2(runs),
                    "one_run_extra_cost_pct": one_run_alone(problem, fronts, lst["life_cycle_cost"].min())}
        rows[k] = lst[lst["recommended"]].iloc[0].reindex(SHOWN).fillna({"wall": "existing"})
        g = runs.groupby("method")
        methods.append(pd.DataFrame({"case": k, "runs": g.size(), "share_median": g["share_of_merged"].median(),
                                     "share_min": g["share_of_merged"].min(), "share_max": g["share_of_merged"].max(),
                                     "seconds_median": g["seconds"].median()}).reset_index())
        print(f"  {k:26s} O1 {'PASS' if cases[k]['O1']['pass'] else 'FAIL'}   O2 {'PASS' if cases[k]['O2']['pass'] else 'FAIL'}")
    if len(commits) != 1:
        raise CheckError(f"the cases come from different code versions: {sorted(map(str, commits))}")
    res = {"dev": a.dev, "search_commit": commits.pop(), "O1": all(c["O1"]["pass"] for c in cases.values()),
           "O2": all(c["O2"]["pass"] for c in cases.values()), "designs": sum(c["O1"]["designs"] for c in cases.values()), "cases": cases}
    rec = pd.DataFrame(rows).T.rename_axis("case")
    (folder / "check_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (folder / "search_report.md").write_text(report(res, rec), encoding="utf-8")
    rec.to_csv(folder / "recommended.csv")
    pd.concat(methods).to_csv(folder / "methods.csv", index=False)
    print(f"O1 {'PASS' if res['O1'] else 'FAIL'}, O2 {'PASS' if res['O2'] else 'FAIL'} -> {(folder / 'search_report.md').name}")
    return 0 if res["O1"] and res["O2"] else 1


if __name__ == "__main__":
    sys.exit(main())
