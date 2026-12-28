#!/usr/bin/env python3
"""
search.py - looks for the best trade-offs between electricity and construction cost (4-D1, 4-D6).

Three methods, each with the same number of tries (designs scored) per run:
    random   tries designs blindly; the yardstick
    ga       genetic algorithm, one goal at a time: the tries are shared between several weightings of the two goals
    nsga2    NSGA-II (Deb et al. 2002), both goals together; the main method
Whatever the method, a run's list = every design it scored that obeys the rules and that no other scored design beats in
both goals. The final list of a case = the merged NSGA-II runs. Recommended design = lowest life-cycle cost on it.

Quality score = hypervolume: the area between the list and a fixed bad corner. Both goals are scaled to 0-1 over the best
designs of all methods; the corner is (1.1, 1.1). Bigger is better.

CLI (official on the Mac; --dev is a short code check, never a result)
    ./venv/bin/python optimiser/search.py [--dev] [--case colombo_new ...]
writes optimiser/outputs/search/<case>/ : list.csv (final list, described), runs.csv (score of every run),
fronts.csv.gz (list of every run) and summary.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from optimiser.problem import DesignProblem
from optimiser.settings import CATALOGUE_PATH, ECONOMICS_PATH, STUDY_PATH, Settings, load_study
from surrogate.registry import REGISTRY_PATH, Surrogate

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = ROOT / "outputs"


class SearchError(RuntimeError):
    """The run is refused or found nothing."""


class NoDesign(SearchError):
    """No scored design obeys the rules; `closest` is the candidate that came nearest."""

    def __init__(self, closest: np.ndarray):
        super().__init__("no design that obeys the code rules was found")
        self.closest = closest


# ── lists of best trade-offs ────────────────────────────────────────────────────────────────────

def pareto_mask(F: np.ndarray) -> np.ndarray:
    """True where no other row is as low in both goals and lower in one. Of identical rows only the first is kept."""
    F = np.asarray(F, float)
    order = np.lexsort((F[:, 1], F[:, 0]))
    best_before = np.concatenate([[np.inf], np.minimum.accumulate(F[order, 1])[:-1]])
    mask = np.zeros(len(F), bool)
    mask[order] = F[order, 1] < best_before
    return mask


def hypervolume(F: np.ndarray, corner: tuple[float, float]) -> float:
    """Area dominated by the points of F inside the corner (two goals, both to be lowered)."""
    F = np.asarray(F, float).reshape(-1, 2)
    F = F[(F < np.asarray(corner)).all(1)]
    if len(F) == 0:
        return 0.0
    F = F[pareto_mask(F)]
    F = F[np.argsort(F[:, 0])]
    right = np.append(F[1:, 0], corner[0])
    return float(((right - F[:, 0]) * (corner[1] - F[:, 1])).sum())


@dataclass
class Run:
    method: str
    seed: int
    tries: int
    seconds: float
    X: np.ndarray                      # the run's list, lowest electricity first
    F: np.ndarray


class Recorder:
    """Scores designs, counts the tries and keeps the best trade-offs seen so far."""

    def __init__(self, problem: DesignProblem, budget: int):
        self.problem, self.budget, self.tries = problem, budget, 0
        self.X, self.F = np.empty((0, problem.n_variables)), np.empty((0, 2))
        self.closest, self.least = None, np.inf                  # the candidate with the smallest rule violation

    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.tries + len(X) > self.budget:
            raise SearchError(f"more than {self.budget} tries")
        e = self.problem.evaluate(X)
        self.tries += len(X)
        i = int(e.violation.argmin())
        if e.violation[i] < self.least:
            self.closest, self.least = X[i].copy(), float(e.violation[i])
        ok = e.violation == 0
        allX, allF = np.vstack([self.X, X[ok]]), np.vstack([self.F, e.objectives[ok]])
        keep = pareto_mask(allF)
        self.X, self.F = allX[keep], allF[keep]
        return e.objectives, e.violation

    def run(self, method: str, seed: int, seconds: float) -> Run:
        o = np.argsort(self.F[:, 0])
        return Run(method, seed, self.tries, seconds, self.X[o], self.F[o])


# ── the three methods ───────────────────────────────────────────────────────────────────────────

def _random(rec: Recorder, seed: int, cfg: dict) -> None:
    rng = np.random.default_rng(seed)
    while rec.tries < rec.budget:
        rec(rng.random((min(5000, rec.budget - rec.tries), rec.problem.n_variables)))


def _pymoo_minimize(algorithm, score, n_var: int, n_obj: int, tries: int, seed: int) -> None:
    """Runs a pymoo algorithm on candidates in the 0-1 box; `score` returns goals and rule violation. A design that breaks a
    rule always ranks behind one that obeys them."""
    from pymoo.config import Config
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    Config.warnings["not_compiled"] = False

    class Box(Problem):
        def __init__(self):
            super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=1, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"], g = score(X)
            out["G"] = g[:, None]

    minimize(Box(), algorithm, ("n_eval", tries), seed=seed, verbose=False, copy_algorithm=False)


def _nsga2(rec: Recorder, seed: int, cfg: dict) -> None:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    size = int(cfg["nsga2"]["population"])
    _pymoo_minimize(NSGA2(pop_size=size), rec, rec.problem.n_variables, 2, rec.budget // size * size, seed)


def _ga(rec: Recorder, seed: int, cfg: dict) -> None:
    """One GA per weighting w: lower w x electricity + (1 - w) x cost, each goal scaled to 0-1 between the two single-goal
    winners, which are searched first (with a weight of 0.001 on the other goal to settle ties)."""
    from pymoo.algorithms.soo.nonconvex.ga import GA
    size, k = int(cfg["ga"]["population"]), int(cfg["ga"]["weightings"])
    per = rec.budget // k // size * size
    if k < 2 or per < size:
        raise SearchError("too few tries for this many weightings")
    weights = np.linspace(0, 1, k)
    weights = np.concatenate([weights[[0, -1]], weights[1:-1]])
    scale: dict = {}

    for j, w in enumerate(weights):
        w = float(np.clip(w, 0.001, 0.999))
        if j < 2:
            scale.clear()                                    # the first population sets the scale of a single-goal search

        def score(X, w=w):
            F, g = rec(X)
            if not scale:
                scale.update(lo=F.min(0), span=np.maximum(np.ptp(F, axis=0), 1e-9))
            return ((F - scale["lo"]) / scale["span"] @ np.array([w, 1 - w]))[:, None], g

        _pymoo_minimize(GA(pop_size=size), score, rec.problem.n_variables, 1, per, seed * 1000 + j)
        if j == 1 and len(rec.F):
            scale.update(lo=rec.F.min(0), span=np.maximum(np.ptp(rec.F, axis=0), 1e-9))


METHODS = {"random": _random, "ga": _ga, "nsga2": _nsga2}


def search(problem: DesignProblem, method: str = "nsga2", tries: int = 20000, seed: int = 42, cfg: dict | None = None) -> Run:
    """One run of one method."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; have {sorted(METHODS)}")
    rec = Recorder(problem, int(tries))
    t0 = time.perf_counter()
    METHODS[method](rec, int(seed), cfg or load_study()["search"])
    if len(rec.F) == 0:
        raise NoDesign(rec.closest)
    return rec.run(method, int(seed), time.perf_counter() - t0)


def merge(runs: list[Run]) -> tuple[np.ndarray, np.ndarray]:
    """The best trade-offs of several runs together, lowest electricity first."""
    X, F = np.vstack([r.X for r in runs]), np.vstack([r.F for r in runs])
    keep = pareto_mask(F)
    o = np.argsort(F[keep][:, 0])
    return X[keep][o], F[keep][o]


def final_list(problem: DesignProblem, X: np.ndarray) -> pd.DataFrame:
    """The described list with one design marked `recommended` (lowest life-cycle cost)."""
    t = problem.describe(X)
    t.insert(0, "recommended", np.arange(len(t)) == int(t["life_cycle_cost"].to_numpy().argmin()))
    return t


# ── one study case ──────────────────────────────────────────────────────────────────────────────

def make_problem(case: dict, surrogate: Surrogate, study: dict, settings: Settings) -> DesignProblem:
    free = case.get("free_windows")
    return DesignProblem(surrogate, case["site"], study["building"], case["mode"], settings, path=case["path"],
                         free_windows=tuple(free) if free else None)


def score_runs(runs: list[Run], main: str, corner: float) -> tuple[pd.DataFrame, dict]:
    """Hypervolume of every run and of the merged main-method list, on one common scale."""
    _, F_all = merge(runs)
    lo, span = F_all.min(0), np.maximum(np.ptp(F_all, axis=0), 1e-9)
    hv = lambda F: hypervolume((F - lo) / span, (corner, corner))  # noqa: E731
    merged = hv(merge([r for r in runs if r.method == main])[1])
    table = pd.DataFrame([{"method": r.method, "seed": r.seed, "tries": r.tries, "seconds": r.seconds, "designs_on_list": len(r.F),
                           "quality": hv(r.F), "share_of_merged": hv(r.F) / merged if merged else np.nan} for r in runs])
    return table, {"scale_low": lo.tolist(), "scale_span": span.tolist(), "corner": corner, "merged_quality": merged}


def run_case(case: dict, surrogate: Surrogate, study: dict, settings: Settings, out: Path, dev: bool, log=print) -> dict:
    cfg = study["search"]
    use = {**cfg, **cfg["dev"]} if dev else cfg
    p = make_problem(case, surrogate, study, settings)
    runs = [search(p, m, use["designs_per_run"], cfg["seed"] + r, cfg) for m in cfg["methods"] for r in range(use["repeats"])]
    table, scale = score_runs(runs, "nsga2", float(cfg["hypervolume_reference"]))
    X, _ = merge([r for r in runs if r.method == "nsga2"])
    best = final_list(p, X)
    mid = table.groupby("method")["quality"].median()
    nsga = table[table["method"] == "nsga2"]["share_of_merged"].median()
    best_random = table[table["method"] == "random"]["quality"].max()
    if not best["ok_main" if case["path"] == "ettv" else "ok_prescriptive"].all():
        raise SearchError(f"{case['id']}: a listed design breaks the rules")
    d = out / case["id"]
    d.mkdir(parents=True, exist_ok=True)
    best.to_csv(d / "list.csv", index=False)
    table.to_csv(d / "runs.csv", index=False)
    pd.concat([pd.DataFrame(np.column_stack([r.F, r.X]), columns=["electricity_kwh_m2", "construction_cost", *p.names])
               .assign(method=r.method, seed=r.seed) for r in runs]).to_csv(d / "fronts.csv.gz", index=False)
    rec = best[best["recommended"]].iloc[0]
    keep = [*[v.name for v in p.variables], *[c for c in best if c.startswith("faces_")], "electricity_kwh_m2", "construction_cost", "life_cycle_cost", "ettv",
            "ok_prescriptive", "saving_vs_typical_pct", "saving_vs_code_minimum_pct", "payback_vs_typical_years"]
    res = {"case": case, "zone": p.zone, "designs_on_list": len(best), **scale,
           "median_quality": mid.to_dict(), "nsga2_median_share_of_merged": float(nsga),
           "nsga2_median_beats_random_median": bool(mid["nsga2"] > mid["random"]),
           "nsga2_median_beats_best_random": bool(mid["nsga2"] > best_random),
           "recommended": json.loads(rec[keep].to_json()), "seconds": float(table["seconds"].sum())}
    (d / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"  {case['id']:26s} {len(best):5d} designs; NSGA-II {nsga:.1%} of merged; random {mid['random'] / scale['merged_quality']:.1%}, "
        f"GA {mid['ga'] / scale['merged_quality']:.1%}; {res['seconds']:.0f} s")
    return res


# ── official run ────────────────────────────────────────────────────────────────────────────────

def git_state() -> dict:
    def run(*args) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=PROJECT, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.rstrip("\n") if r.returncode == 0 else None
    status = run("status", "--porcelain", "--untracked-files=all", "--", "optimiser", "surrogate", "simulation")
    skip = ("optimiser/outputs/", "surrogate/outputs/", "simulation/outputs/")
    changed = None if status is None else [ln[3:] for ln in status.splitlines() if ln and not ln[3:].startswith(skip)]
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_code": changed}


def refuse_if_not_ready(settings: Settings, git: dict) -> None:
    """Guards of an official run."""
    if not settings.prices_locked:
        raise SearchError("prices are not locked (metadata.prices_locked in catalogue.yaml and economics.yaml)")
    if not settings.is_default:
        raise SearchError("an official run uses the default prices and settings")
    if git["uncommitted_code"] != []:
        raise SearchError(f"commit the code before an official run: {git['uncommitted_code']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: search the study cases")
    ap.add_argument("--dev", action="store_true", help="short code check in outputs/search_dev (never a result)")
    ap.add_argument("--case", nargs="+", help="only these case ids")
    a = ap.parse_args(argv)
    study, settings, git = load_study(), Settings.load(), git_state()
    cases = [c for c in study["cases"] if not a.case or c["id"] in a.case]
    unknown = set(a.case or []) - {c["id"] for c in study["cases"]}
    if unknown:
        ap.error(f"unknown case {sorted(unknown)}; have {[c['id'] for c in study['cases']]}")
    if not a.dev:
        refuse_if_not_ready(settings, git)
    out = OUT / ("search_dev" if a.dev else "search")
    out.mkdir(parents=True, exist_ok=True)
    print(f"search.py{' --dev' if a.dev else ''}: {len(cases)} cases -> {out.relative_to(PROJECT)}")
    surrogate = Surrogate.load()
    import pymoo
    info = {"official": not a.dev, "created_utc": datetime.now(timezone.utc).isoformat(), "git": git,
            "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "pymoo": pymoo.__version__,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (CATALOGUE_PATH, ECONOMICS_PATH, STUDY_PATH, REGISTRY_PATH)}}
    for case in cases:
        res = run_case(case, surrogate, study, settings, out, a.dev)
        path = out / case["id"] / "summary.json"
        path.write_text(json.dumps({**info, **res}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
