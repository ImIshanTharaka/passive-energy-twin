"""
timing.py - Phase 3T.7: speed of the deployed surrogate on the Mac (gate S8). Never reads the holdout.

Plan: claude/Phase3T.7_Execution_Plan.md decision 3T7-D6; settings in config.yaml `final_test_3t7.timing`, marks in
`gate.S8` (fixed 11 Dec 2026). Study 1 version at tag study1-final.

In plain words
    How long does the surrogate take for ONE design (the web tool, Phase 5), and how many designs per second in a
    batch (the optimiser, Phase 4)? The timed path is the full one the tool runs (final_test.ToolPath):
        23 design inputs + 4 climate numbers -> domain check -> feature engineering -> neural network + XGBoost
        -> 4 predictions with their 90 % ranges.
    Compared with EnergyPlus (2T.6 campaign: 16.1 s per run; 2.2 s per run throughput in parallel).

    load      model load time (unpickling + SHA-256 checks), cold
    single    warm-up calls, then 500 calls, one training design per call -> median and 95th percentile (ms)
    batch     10,000 and 100,000 training designs (resampled), 5 repeats each -> median designs per second
    parts     where the time goes: domain check, features, each model, ranges (one design and 10,000 designs)
    S8        FAIL unless median single <= 50 ms AND the 100,000-design batch >= 10,000 designs/s

    caffeinate -i ./venv/bin/python surrogate/timing.py          # official (Mac on power, other apps closed)
    ./venv/bin/python surrogate/timing.py --dev                  # quick code check (fewer, smaller calls)

Writes outputs/timing/timing_result.json and timing_report.md (re-runnable: speed is not a holdout result).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import explain as X
from surrogate import features as FE
from surrogate import final_test as FT
from surrogate import uncertainty as U
from surrogate.config import CONFIG, CONFIG_PATH
from surrogate.paths import OUT

CFG = FT.CFG["timing"]
S8 = CONFIG["gate"]["S8"]
SEED = 42


def out_dir(dev: bool) -> Path:
    return OUT / ("timing_dev" if dev else "timing")


def settings(dev: bool) -> dict:
    keys = ("warmup_calls", "single_calls", "batch_sizes", "batch_repeats", "batch_size_for_gate")
    src = FT._DEV["timing"] if dev else CFG
    return {k: src[k] for k in keys}


def design_pool() -> pd.DataFrame:
    """Training designs at their stations: climate_key + 27 raw inputs (the holdout is never used)."""
    from surrogate import cv
    df, _ = cv.load_training()
    return df[["climate_key", *FE.RAW_INPUTS]].reset_index(drop=True)


def time_single(fn, pool: pd.DataFrame, calls: int, warmup: int) -> dict:
    order = np.random.default_rng(SEED).permutation(len(pool))
    for i in range(warmup):
        fn(pool.iloc[[order[i]]])
    ms = []
    for k in range(calls):
        row = pool.iloc[[order[(warmup + k) % len(pool)]]]
        t0 = time.perf_counter()
        fn(row)
        ms.append(1e3 * (time.perf_counter() - t0))
    ms = np.asarray(ms)
    return {"calls": calls, "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()), "max_ms": float(ms.max())}


def make_batch(pool: pd.DataFrame, size: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + size)
    return pool.iloc[rng.integers(0, len(pool), size)].reset_index(drop=True)


def time_batch(fn, pool: pd.DataFrame, size: int, repeats: int) -> dict:
    batch = make_batch(pool, size)
    fn(batch.iloc[:min(size, 100)])                       # warm-up
    secs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(batch)
        secs.append(time.perf_counter() - t0)
    n_out = len(out[0] if isinstance(out, tuple) else out)
    if n_out != size:
        raise AssertionError(f"batch of {size} returned {n_out} rows")
    med = float(np.median(secs))
    return {"designs": size, "repeats": repeats, "median_s": med, "designs_per_s": size / med,
            "us_per_design": 1e6 * med / size, "all_s": [float(s) for s in secs]}


def evaluate_s8(single_median_ms: float, batch_per_s: float, batch_size: int) -> dict:
    ok_s = single_median_ms <= float(S8["single_design_ms_max"])
    ok_b = batch_per_s >= float(S8["batch_designs_per_s_min"])
    return {"status": "PASS" if ok_s and ok_b else "FAIL", "severity": S8["severity"],
            "single_median_ms": single_median_ms, "single_max_ms": float(S8["single_design_ms_max"]),
            "batch_size": batch_size, "batch_designs_per_s": batch_per_s,
            "batch_min_per_s": float(S8["batch_designs_per_s_min"])}


def machine() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine(),
            "cpu_count": os.cpu_count()}
    try:
        import subprocess
        info["cpu_brand"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                           text=True).stdout.strip() or None
    except OSError:
        info["cpu_brand"] = None
    from surrogate.mlp import _torch
    info["torch_threads"] = _torch().get_num_threads()
    return info


def parts(tool: FT.ToolPath, rows: pd.DataFrame, repeats: int) -> dict:
    """Median seconds of each step of the tool path on `rows` (features computed once, as in predict())."""
    steps = {
        "domain_check": lambda: tool.dom.check(rows[FE.DESIGN_INPUTS], rows[FE.CLIMATE_INPUTS]),
        "features": lambda: X.model_matrix(rows),
    }
    Xm = X.model_matrix(rows)
    for n in X.OBJECTS:
        steps[f"model_{n}"] = (lambda n=n: tool.fm._predict_chunk(n, Xm))
    pred = FT.predict(tool.fm, rows)
    steps["ranges"] = lambda: tool.R.ranges(pred, "standard")
    out = {}
    for k, f in steps.items():
        f()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t0)
        out[k] = float(np.median(ts))
    return out


def run(dev: bool, log=print) -> dict:
    s = settings(dev)
    t0 = time.perf_counter()
    fm = X.FinalModels.load(FT.models_dir())
    load_models_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    R = FT.load_ranges()
    dom = U.DomainChecker.from_training()
    load_other_s = time.perf_counter() - t0
    log(f"load: models {load_models_s:.2f} s, ranges + domain check {load_other_s:.2f} s")
    tool = FT.ToolPath(fm, dom, R)
    pool = design_pool()
    single = time_single(tool, pool, s["single_calls"], s["warmup_calls"])
    batches = [time_batch(tool, pool, n, s["batch_repeats"]) for n in s["batch_sizes"]]
    one = pool.iloc[[0]]
    big = make_batch(pool, s["batch_sizes"][0])
    split_single = parts(tool, one, max(5, s["single_calls"] // 10))
    split_batch = parts(tool, big, max(2, s["batch_repeats"]))
    gate_batch = next(b for b in batches if b["designs"] == int(s["batch_size_for_gate"]))
    s8 = evaluate_s8(single["median_ms"], gate_batch["designs_per_s"], gate_batch["designs"])
    ep = CFG["energyplus_s_per_run"]
    speedup = {"single_vs_energyplus_run": float(ep["single"]) / (single["median_ms"] / 1e3),
               "batch_vs_campaign_throughput": float(ep["campaign_throughput"]) * gate_batch["designs_per_s"],
               "energyplus_s_per_run": ep}
    result = {"official": not dev, "dev": dev, "created_utc": datetime.now(timezone.utc).isoformat(),
              "config_md5": FT.md5_text(CONFIG_PATH), "git": FT.git_state(), "settings": s, "machine": machine(),
              "environment": FT.environment(), "path": list(CFG["path"]),
              "load_s": {"models": load_models_s, "ranges_and_domain": load_other_s},
              "single": single, "batch": batches,
              "parts_single_s": split_single, "parts_batch_s": {"designs": s["batch_sizes"][0], **split_batch},
              "speedup": speedup, "s8": s8}
    d = out_dir(dev)
    d.mkdir(parents=True, exist_ok=True)
    FT.write_json(d / "timing_result.json", result)
    write_report(d, result)
    log(f"single median {single['median_ms']:.1f} ms (p95 {single['p95_ms']:.1f}) | "
        + " | ".join(f"batch {b['designs']:,}: {b['designs_per_s']:,.0f} designs/s" for b in batches))
    log(f"S8 {s8['status']}: single {s8['single_median_ms']:.1f} ms (≤ {s8['single_max_ms']:.0f}), batch "
        f"{s8['batch_designs_per_s']:,.0f} designs/s (≥ {s8['batch_min_per_s']:,.0f}) | speed-up vs EnergyPlus "
        f"{speedup['single_vs_energyplus_run']:,.0f}x single, {speedup['batch_vs_campaign_throughput']:,.0f}x batch")
    return result


def write_report(d: Path, r: dict) -> Path:
    m = r["machine"]
    L = [f"# Surrogate speed (3T.7){' — DEV (code check only)' if r['dev'] else ''}", "",
         f"{r['created_utc']} · {m.get('cpu_brand') or m['processor']} · {m['cpu_count']} cores · torch threads "
         f"{m['torch_threads']} · commit `{(r['git'] or {}).get('commit')}`", "",
         "Timed path (what the tool runs): " + " → ".join(r["path"]) + ".", "",
         f"Model load {r['load_s']['models']:.2f} s; ranges and domain check {r['load_s']['ranges_and_domain']:.2f} s.", "",
         "| One design, median (ms) | p95 (ms) | " + " | ".join(f"Batch {b['designs']:,} (designs/s)" for b in r["batch"]) + " |",
         "|---|---|" + "---|" * len(r["batch"]),
         f"| {r['single']['median_ms']:.1f} | {r['single']['p95_ms']:.1f} | "
         + " | ".join(f"{b['designs_per_s']:,.0f}" for b in r["batch"]) + " |", "",
         "Where the time goes (median seconds): one design — "
         + ", ".join(f"{k} {1e3 * v:.1f} ms" for k, v in r["parts_single_s"].items())
         + f"; {r['parts_batch_s']['designs']:,} designs — "
         + ", ".join(f"{k} {v:.3f} s" for k, v in r["parts_batch_s"].items() if k != "designs") + ".", "",
         f"Speed-up vs EnergyPlus: {r['speedup']['single_vs_energyplus_run']:,.0f}× for one design (16.1 s per run); "
         f"{r['speedup']['batch_vs_campaign_throughput']:,.0f}× in batch (2.2 s per run in the parallel campaign).", "",
         f"**S8 {r['s8']['status']}** (one design ≤ {r['s8']['single_max_ms']:.0f} ms and batch of "
         f"{r['s8']['batch_size']:,} ≥ {r['s8']['batch_min_per_s']:,.0f} designs/s).", ""]
    p = d / "timing_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3T.7 surrogate timing (gate S8); never reads the holdout")
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    run(a.dev)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
