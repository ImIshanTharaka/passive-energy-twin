#!/usr/bin/env python3
"""
what_if.py - is the recommendation stable when one money assumption changes (step 4.4, pass mark O4)?

For every case and every what-if of economics.yaml (`what_ifs`, one at a time):
    extra cost = life-cycle cost of OUR design / lowest life-cycle cost under the what-if - 1        O4: at most 1 %
Energy values are the surrogate's. Method (4.4-D):
    electricity price, discount rate, years, AC plant cost  change neither goal of the search, so the list of best
                                                            trade-offs stays the same: it is priced again
    COP, glass and insulation prices                        change a goal: search again (3 NSGA-II runs merged), and
                                                            the saved list also competes
"Electricity cost" scales the unit price and the demand charge. "Glass and insulation" scales the catalogue prices of
glass, window film and roof insulation; not the frame, the removal and fixing of glass, the screed or the insulated wall.

    ./venv/bin/python optimiser/what_if.py [--dev]
writes outputs/what_if/ : what_if.csv, what_if_result.json, what_if_report.md. Exit code 0 = O4 met.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from optimiser import cost
from optimiser.check_search import read_case
from optimiser.search import OUT, final_list, git_state, make_problem, merge, refuse_if_not_ready, search
from optimiser.settings import Settings, load_study
from optimiser.verify import film_rate
from surrogate.registry import Surrogate

EXTRA_MAX_PCT = 1.0                                                     # O4, plan section 6
SEARCH_RUNS = 3
GROUPS = {"wall": "walls", "wall_paint": "wall_paints", "roof_insulation": "roof_insulation", "roof_finish": "roof_finishes"}


def what_ifs(s: Settings) -> list[dict]:
    """Every change to test: name, label, user values for Settings.load, and whether a search goal changes."""
    w, eco, out = s.economics["what_ifs"], s.money, []
    pct = lambda f: f"{100 * (f - 1):+.0f} %"  # noqa: E731
    add = lambda name, label, again, **kw: out.append({"name": name, "label": label, "search_again": again, "kw": kw})  # noqa: E731
    known = {"electricity_cost_factor", "cop", "real_discount_rate", "period_years", "glass_and_insulation_price_factor", "ac_plant_cost_factor"}
    if set(w) != known:
        raise ValueError(f"economics.yaml what_ifs: expected {sorted(known)}, got {sorted(w)}")
    for f in w["electricity_cost_factor"]:
        keys = ("electricity.day_rs_kwh", "electricity.demand_rs_kva_month")
        add(f"electricity_x{f:g}", f"Electricity price {pct(f)}", False, economics={k: eco(k) * f for k in keys})
    for v in w["cop"]:
        add(f"cop_{v:g}", f"AC efficiency (COP) {v:g}", True, economics={"cop": v})
    for v in w["real_discount_rate"]:
        add(f"discount_{v:g}", f"Discount rate {100 * v:g} %", False, economics={"real_discount_rate": v})
    for v in w["period_years"]:
        add(f"years_{v:g}", f"{v:g} years", False, economics={"period_years": v})
    for f in w["glass_and_insulation_price_factor"]:
        keys = [f"{g}.{r['id']}" for g in ("glass", "films", "roof_insulation") for r in s.catalogue[g]]
        add(f"glass_insulation_x{f:g}", f"Glass and insulation price {pct(f)}", True, prices={k: s.price(k) * f for k in keys})
    for f in w["ac_plant_cost_factor"]:
        k = "ac_plant.cost_rs_per_kw_cooling"
        add(f"ac_plant_x{f:g}", f"AC plant cost {pct(f)}", False, economics={k: eco(k) * f})
    return out


def reprice(t: pd.DataFrame, s: Settings, mode: str) -> np.ndarray:
    """Life-cycle cost of listed designs under other prices and settings (energy values unchanged)."""
    def rate(group: str, pid: str) -> float:
        return 0.0 if pid == "keep" else cost.product_rate(s, group, pid, mode)
    films = {f["id"] for f in s.catalogue["films"]}
    col = lambda name: t[name].map({i: rate(GROUPS[name], i) for i in t[name].unique()}).to_numpy(float)  # noqa: E731
    rates = {"window": t["glass"].map({i: rate("films" if i in films else "glass", i) for i in t["glass"].unique()}).to_numpy(float),
             "wall": col("wall") if mode == "new" else 0.0, "overhang": cost.overhang_rate(s, mode),
             **{k: col(k) for k in ("wall_paint", "roof_insulation", "roof_finish")}}
    built = cost.construction(t, rates)["construction_cost"].to_numpy()
    kwh = cost.electricity(t["cooling_total_kwh_m2"].to_numpy(), t["eui_kwh_m2"].to_numpy(), float(s.money("cop")))
    return cost.life_cycle(t, built, kwh, t["peak_cooling_w_m2"].to_numpy(), s, mode, film_rate=film_rate(t["glass"], s))["life_cycle_cost"].to_numpy()


def test_case(case: dict, lst: pd.DataFrame, surrogate: Surrogate, study: dict, base: Settings, tries: int, runs: int) -> list[dict]:
    if not np.allclose(reprice(lst, base, case["mode"]), lst["life_cycle_cost"], rtol=1e-9):
        raise ValueError(f"{case['id']}: the saved life-cycle costs cannot be reproduced")
    ours = int(np.flatnonzero(lst["recommended"])[0])
    seed, out = study["search"]["seed"], []
    for w in what_ifs(base):
        s = Settings.load(**w["kw"])
        life = reprice(lst, s, case["mode"])
        i = int(life.argmin())
        best, winner = float(life[i]), lst.iloc[i]
        if w["search_again"]:
            p = make_problem(case, surrogate, study, s)
            found = final_list(p, merge([search(p, "nsga2", tries, seed + r, study["search"]) for r in range(runs)])[0])
            j = int(found["life_cycle_cost"].to_numpy().argmin())
            if found["life_cycle_cost"].iloc[j] < best:
                best, winner = float(found["life_cycle_cost"].iloc[j]), found.iloc[j]
        extra = 100 * (float(life[ours]) / best - 1)
        out.append({"case": case["id"], "what_if": w["name"], "label": w["label"], "searched_again": w["search_again"],
                    "ours": float(life[ours]), "best": best, "extra_pct": extra, "pass": extra <= EXTRA_MAX_PCT,
                    "our_glass": lst["glass"].iloc[ours], "best_glass": winner["glass"], "our_insulation": lst["roof_insulation"].iloc[ours],
                    "best_insulation": winner["roof_insulation"]})
    return out


def judge(t: pd.DataFrame) -> dict:
    worst = t.loc[t["extra_pct"].idxmax()]
    return {"O4": bool(t["pass"].all()), "tests": len(t), "failed": t.loc[~t["pass"], ["case", "what_if", "extra_pct"]].to_dict("records"),
            "worst": {"case": worst["case"], "what_if": worst["what_if"], "extra_pct": float(worst["extra_pct"])},
            "glass_changes": int((t["our_glass"] != t["best_glass"]).sum()),
            "insulation_changes": int((t["our_insulation"] != t["best_insulation"]).sum())}


def write_report(res: dict, t: pd.DataFrame) -> str:
    wide = t.pivot(index="label", columns="case", values="extra_pct").loc[t["label"].drop_duplicates(), t["case"].drop_duplicates()]
    L = ["# What if a money assumption is wrong?" + (" (DEV, not a result)" if res["dev"] else ""), "",
         f"**O4: {'PASS' if res['O4'] else 'FAIL'}** ({res['tests']} tests, limit {EXTRA_MAX_PCT:g} %, code `{res['git']['commit']}`). "
         f"Largest: {res['worst']['extra_pct']:.2f} % ({res['worst']['case']}, {res['worst']['what_if']}).", "",
         "Extra life-cycle cost (%) of keeping our design instead of the best one under the changed assumption:", "",
         "| What if | " + " | ".join(wide.columns) + " |", "|---" * (len(wide.columns) + 1) + "|"]
    L += [f"| {k} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for k, r in zip(wide.index, wide.to_numpy())]
    ch = t[t["our_glass"] != t["best_glass"]]
    L += ["", f"## Another glass would be the best one in {len(ch)} of {len(t)} tests", "", "| Case | Our glass | Best glass instead | Under |", "|---|---|---|---|"]
    L += [f"| {c} | {a} | {b} | {'; '.join(g['label'])} |" for (c, a, b), g in ch.groupby(["case", "our_glass", "best_glass"], sort=False)]
    L += ["", f"Another roof insulation thickness would be the best one in {res['insulation_changes']} tests."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: is the recommendation stable (O4)?")
    ap.add_argument("--dev", action="store_true", help="use outputs/search_dev and short searches (never a result)")
    a = ap.parse_args(argv)
    study, base, git = load_study(), Settings.load(), git_state()
    if not a.dev:
        refuse_if_not_ready(base, git)
    tries = study["search"]["dev"]["designs_per_run"] if a.dev else study["search"]["designs_per_run"]
    surrogate, rows = Surrogate.load(), []
    for case in study["cases"]:
        _, lst, _, _ = read_case(OUT / ("search_dev" if a.dev else "search") / case["id"], study, a.dev)
        got = test_case(case, lst, surrogate, study, base, tries, SEARCH_RUNS)
        rows += got
        print(f"  {case['id']:26s} largest extra cost {max(r['extra_pct'] for r in got):.2f} %")
    t = pd.DataFrame(rows)
    res = {"dev": a.dev, "git": git, "search_runs": SEARCH_RUNS, "designs_per_run": tries, **judge(t)}
    d = OUT / ("what_if_dev" if a.dev else "what_if")
    d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / "what_if.csv", index=False)
    (d / "what_if_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (d / "what_if_report.md").write_text(write_report(res, t), encoding="utf-8")
    print(f"O4 {'PASS' if res['O4'] else 'FAIL'}: {res['tests']} tests, largest {res['worst']['extra_pct']:.2f} % -> {d.name}/what_if_report.md")
    return 0 if res["O4"] else 1


if __name__ == "__main__":
    sys.exit(main())
