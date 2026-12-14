"""
s0_check.py - Study 2 step 3T.1: gate check S0 (claude/Phase3T.1_Execution_Plan.md §4).

The untuned 2T.7 random forest (300 trees, 27 inputs = 23 design + 4 AC-hour climate indices, dataset
schema 3) is re-run through the surrogate harness (surrogate.cv + surrogate.metrics). Its grouped-CV
design skill must equal the 2T.7 result (simulation/outputs/eda/eda_metrics.json, copied into
config.yaml as dataset_revision.reference = config.S0_REFERENCE; schema 2: reference_2t7) within
+/- 0.002 for all 9 targets (an exact match is expected: same folds, same forest). A pass proves the
harness reads the Study 2 dataset exactly as the dataset gate G-D did, so every later 3T number is
comparable with the 2T.7 baseline.

    ./venv/bin/python surrogate/s0_check.py

Writes surrogate/outputs/s0/s0_result.json and s0_report.md. Training split only.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from surrogate import cv, metrics as M
from surrogate.config import (ALL_TARGETS, CONFIG, COOL_STATIONS, DATASET_SCHEMA, DATASET_SHA256,
                              PRIMARY_TARGETS, S0_REFERENCE)
from surrogate.paths import OUT

OUT_DIR = OUT / "s0"


def main() -> int:
    t0 = time.time()
    ref = S0_REFERENCE
    tol = ref["tolerance"]
    params = dict(ref["rf_params"])

    df, cols = cv.load_training()
    print(f"Training rows {len(df)}, inputs {len(cols['inputs'])}, stations {df['climate_key'].nunique()}")
    print(f"RF {params['n_estimators']} trees x {CONFIG['protocol']['grouped_cv']['n_folds']} folds "
          f"x {len(ALL_TARGETS)} targets ...", flush=True)

    oof = cv.run_grouped(df, df[cols["inputs"]], ALL_TARGETS, lambda t: RandomForestRegressor(**params))
    summary, _ = M.summarise(oof)
    summary = summary.set_index("target").loc[ALL_TARGETS]

    rows = []
    for t in ALL_TARGETS:
        new, old = float(summary.at[t, "design_skill"]), float(ref["design_skill"][t])
        rows.append({"target": t, "role": "primary" if t in PRIMARY_TARGETS else "secondary",
                     "skill_2t7": old, "skill_new": new, "diff": new - old, "pass": abs(new - old) <= tol,
                     "pooled_r2": float(summary.at[t, "r2"]),
                     "within_r2_min": float(summary.at[t, "within_r2_min"]),
                     "worst_station": str(summary.at[t, "worst_station"]),
                     "cool_design_skill": float(summary.at[t, "cool_design_skill"]),
                     "cool_within_r2_min": float(summary.at[t, "cool_within_r2_min"]),
                     "cool_worst_station": str(summary.at[t, "cool_worst_station"]),
                     "spearman_median": float(summary.at[t, "spearman_median"]),
                     "top_hit_mean": float(summary.at[t, "top_hit_mean"])})
    res = pd.DataFrame(rows)
    status = "PASS" if res["pass"].all() else "FAIL"
    runtime = time.time() - t0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {"check": "S0", "study": CONFIG["study"], "status": status, "tolerance": tol,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset_schema": DATASET_SCHEMA, "dataset_sha256_training": DATASET_SHA256["training"],
              "rf_params": params,
              "inputs": len(cols["inputs"]), "cool_stations": COOL_STATIONS, "runtime_s": round(runtime, 1),
              "results": rows,
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              **{p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")}}}
    (OUT_DIR / "s0_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    lines = ["# S0 reproduction check (Study 2, step 3T.1)", "",
             f"**{status}** - the untuned random forest of the dataset gate (2T.7) re-run through the surrogate "
             f"harness; design skill must match 2T.7 within ± {tol} for all {len(ALL_TARGETS)} targets.", "",
             f"Run {record['created_utc'][:19]} UTC, {runtime:.0f} s, dataset sha256 "
             f"`{record['dataset_sha256_training'][:12]}…` (schema {DATASET_SCHEMA}), {len(cols['inputs'])} inputs, "
             f"scikit-learn {version('scikit-learn')}.", "",
             "| Target | Role | Design skill, 2T.7 | Design skill, now | Difference | Result | Pooled R² | "
             "Lowest within-station R² (station) | Cooler stations: design skill | Cooler stations: lowest "
             "within-station R² (station) | Spearman (median) | Top-10 % hit |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['target']} | {r['role']} | {r['skill_2t7']:.6f} | {r['skill_new']:.6f} | "
                     f"{r['diff']:+.6f} | {'PASS' if r['pass'] else 'FAIL'} | {r['pooled_r2']:.3f} | "
                     f"{r['within_r2_min']:.3f} ({r['worst_station']}) | {r['cool_design_skill']:.3f} | "
                     f"{r['cool_within_r2_min']:.3f} ({r['cool_worst_station']}) | "
                     f"{r['spearman_median']:.3f} | {r['top_hit_mean']:.3f} |")
    lines += ["", f"Cooler stations (EEBC zones mixed + upland, decision 3T1-D3): {', '.join(COOL_STATIONS)}. "
              "Their columns, Spearman and the top-10 % hit rate are recorded here as the untuned baseline "
              "for gate check S1c and later steps; S0 itself checks design skill only."]
    (OUT_DIR / "s0_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print(res[["target", "skill_2t7", "skill_new", "diff", "pass", "cool_within_r2_min"]]
          .to_string(index=False, float_format="%.6f"))
    print(f"\nS0 {status}  ({runtime:.0f} s) - wrote surrogate/outputs/s0/s0_result.json, s0_report.md")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
