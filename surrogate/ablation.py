#!/usr/bin/env python3
"""
ablation.py - Study 2 step 3T.2: feature-set ablation (claude/Phase3T.2_Execution_Plan.md, 3T2-D5..D8).

Stage B: 10 feature sets (ladder R -> G -> S -> E -> D -> F and leave-one-group-out F-G, F-S, F-E, F-D)
         x 2 untuned tree models (RF = the 2T.7 / S0 forest, LightGBM = library defaults; config.yaml
         ablation_3t2) x 3 primary targets, each scored by grouped CV (5 folds, selection) and
         leave-one-station-out (10 folds, reported only; Nuwara Eliya on its own line, 3T1-D4).
Stage C: the raw set R and the winner x 2 models x 6 secondary targets, grouped CV, reported only.
Only scores are kept; 1,020 temporary fits.

Selection (pre-registered, 3T2-D7): score = mean grouped-CV design skill over the 3 primary targets and
both models; the best score wins; sets within 0.005 of it are tied; among tied sets the higher
cooler-station score wins (mean over targets x models of the lowest within-station R2 at Ratnapura,
Kandy, Diyatalawa, Nuwara Eliya), then the fewest features. LOCO is never used to choose.

    ./venv/bin/python surrogate/ablation.py            # official run (Mac)
    ./venv/bin/python surrogate/ablation.py --dev      # quick code check: 30 RF trees, separate folder

Writes surrogate/outputs/ablation/ (dev or partial runs: surrogate/outputs/ablation_dev/):
    ablation_table.csv           one row per set x model x target (primary): grouped and LOCO metrics
    ablation_per_station.csv     per station (both protocols)
    ablation_secondary.csv       stage C
    ablation_result.json         scores, winner, settings, dataset sha256, versions
    ablation_report.md           tables in plain form
    ablation_ladder.png/.pdf     design skill, cooler-station R2 and LOCO MAPE along the ladder
    ablation_leave_one_out.png/.pdf   skill lost when each group is removed from the full set F
Training split only.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd

from surrogate import cv, features as FE, metrics as M
from surrogate.config import (CONFIG, COOL_STATIONS, DATASET_SCHEMA, DATASET_SHA256, PRIMARY_TARGETS,
                              S0_REFERENCE, SECONDARY_TARGETS)
from surrogate.paths import OUT

CFG = CONFIG.get("ablation_3t2", {})
MODEL_LABEL = {"rf": "Random forest", "lgbm": "LightGBM"}
SHORT = {"cooling_total_kwh_m2": "Cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak",
         "lighting_kwh_m2": "Lighting", "zone_cooling_core_kwh_m2": "Core zone",
         "zone_cooling_south_kwh_m2": "South zone", "zone_cooling_east_kwh_m2": "East zone",
         "zone_cooling_north_kwh_m2": "North zone", "zone_cooling_west_kwh_m2": "West zone"}
SET_LABEL = {"R": "R  raw 27", "G": "G  + geometry", "S": "S  + sun through glass", "E": "E  + envelope, leakage",
             "D": "D  + daylight", "F": "F  + climate x building", "F-G": "F - geometry", "F-S": "F - sun",
             "F-E": "F - envelope", "F-D": "F - daylight"}
COLORS = {"rf": "#2a78d6", "lgbm": "#eb6834"}
BAR_LABEL = {"G": "geometry", "S": "sun\nthrough\nglass", "E": "envelope\nand\nleakage", "D": "daylight",
             "X": "climate\n× building"}
MARKERS = {"rf": "o", "lgbm": "s"}
GROUPED_COLS = ("design_skill", "r2", "mae", "rmse", "cv_rmse", "within_r2_min", "worst_station",
                "spearman_median", "top_hit_mean", "cool_design_skill", "cool_within_r2_min", "cool_worst_station")
LOCO_COLS = ("mape_pct", "median_abs_bias_pct", "max_abs_bias_pct", "worst_station", "bias_removed_r2",
             "spearman_median")


# ── models ──────────────────────────────────────────────────────────────────────────────────

def model_params(model: str, dev: bool = False) -> dict:
    if model == "rf":
        p = dict(S0_REFERENCE["rf_params"])
        if dev:
            p["n_estimators"] = 30
        return p
    if model == "lgbm":
        return dict(CFG["lgbm_params"])
    raise KeyError(model)


def factory(model: str, params: dict):
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return lambda target: RandomForestRegressor(**params)
    from lightgbm import LGBMRegressor
    return lambda target: LGBMRegressor(**params)


# ── selection rule (3T2-D7) ─────────────────────────────────────────────────────────────────

def choose_winner(table: pd.DataFrame, tie: float | None = None) -> tuple[pd.DataFrame, str]:
    """Score per set (mean grouped design skill over targets x models), cooler-station score, winner."""
    tie = CFG.get("feature_selection", {}).get("tie_skill", 0.005) if tie is None else tie
    s = (table.groupby("feature_set")
         .agg(score=("grouped_design_skill", "mean"), cool_score=("grouped_cool_within_r2_min", "mean"),
              n_features=("n_features", "first"), n=("grouped_design_skill", "size"))
         .reset_index())
    if s["n"].nunique() != 1:
        raise ValueError(f"sets scored on different numbers of (target, model) cells: {dict(zip(s.feature_set, s.n))}")
    best = s["score"].max()
    s["tied_with_best"] = s["score"] >= best - tie - 1e-12
    pool = s[s["tied_with_best"]].sort_values(["cool_score", "n_features", "score"], ascending=[False, True, False])
    winner = str(pool.iloc[0]["feature_set"])
    s["winner"] = s["feature_set"] == winner
    order = {k: i for i, k in enumerate(FE.FEATURE_SETS)}
    s = s.sort_values("feature_set", key=lambda c: c.map(order)).reset_index(drop=True)
    return s, winner


# ── run ─────────────────────────────────────────────────────────────────────────────────────

def score_sets(df, F, sets, models, targets, protocols, dev=False, log=print, stage="B"):
    rows, per_station = [], []
    n_combo = len(sets) * len(models)
    k, t_all = 0, time.time()
    for fs in sets:
        X = F[FE.feature_set(fs)]
        for model in models:
            k += 1
            params = model_params(model, dev)
            t0 = time.time()
            res = {t: {"stage": stage, "feature_set": fs, "model": model, "target": t, "n_features": X.shape[1]}
                   for t in targets}
            if "grouped" in protocols:
                oof = cv.run_grouped(df, X, targets, factory(model, params))
                summ, pc = M.summarise(oof)
                for _, r in summ.iterrows():
                    res[r["target"]].update({f"grouped_{c}": r[c] for c in GROUPED_COLS})
                    res[r["target"]]["grouped_fit_s"] = float(
                        oof.loc[oof.target == r["target"]].groupby("fold")["fit_s"].first().sum())
                per_station.append(pc.assign(stage=stage, feature_set=fs, model=model, scheme="grouped"))
            if "loco" in protocols:
                oof = cv.run_loco(df, X, targets, factory(model, params))
                summ, tab = M.loco_summary(oof)
                for _, r in summ.iterrows():
                    res[r["target"]].update({f"loco_{r['subset']}_{c}": r[c] for c in LOCO_COLS})
                per_station.append(tab.assign(stage=stage, feature_set=fs, model=model, scheme="loco"))
            rows += list(res.values())
            msg = "  ".join(f"{SHORT[t]} {res[t].get('grouped_design_skill', float('nan')):.3f}" for t in targets)
            log(f"[{stage} {k:2d}/{n_combo}] {fs:4s} {model:5s} ({X.shape[1]:2d} columns)  design skill: {msg}"
                f"   {time.time() - t0:5.1f} s  (total {time.time() - t_all:5.0f} s)")
    table = pd.DataFrame(rows)
    per_station = pd.concat(per_station, ignore_index=True) if per_station else pd.DataFrame()
    return table, per_station


# ── report ──────────────────────────────────────────────────────────────────────────────────

def _f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _block(title, table, col, models, targets, sets, d=3, note=None):
    out = [f"## {title}", ""] + ([note, ""] if note else [])
    out += ["| set | " + " | ".join(f"{MODEL_LABEL[m]} {SHORT[t]}" for m in models for t in targets) + " |",
            "|---|" + "---|" * (len(targets) * len(models))]
    for fs in sets:
        vals = []
        for m in models:
            for t in targets:
                sel = table[(table.feature_set == fs) & (table.model == m) & (table.target == t)]
                vals.append(_f(float(sel[col].iloc[0]), d) if len(sel) and col in sel else "—")
        out.append(f"| {SET_LABEL[fs]} | " + " | ".join(vals) + " |")
    return out + [""]


def write_report(path, record, table, scores, winner, secondary):
    T, models = PRIMARY_TARGETS, record["models"]
    sets = [s for s in FE.FEATURE_SETS if s in set(table.feature_set)]
    L = [f"# Feature ablation (Study 2, step 3T.2){' — DEV RUN, not official' if record['dev'] else ''}", "",
         f"Run {record['created_utc'][:19]} UTC, {record['runtime_s']:.0f} s, dataset schema {record['dataset_schema']} "
         f"sha256 `{record['dataset_sha256_training'][:12]}…`, {record['n_fits']} temporary fits. Untuned models "
         "(random forest = the 2T.7 forest, LightGBM = library defaults). Training split only.", "",
         "Design skill = share of the differences between designs *at the same station* that the model explains. "
         f"Cooler stations = {', '.join(COOL_STATIONS)} (EEBC mixed + upland zones).", "",
         "## 1. Selection (3T2-D7): mean grouped-CV design skill over 3 primary targets × 2 models", "",
         "| set | columns | score | cooler-station score | tied with best (±0.005) | chosen |",
         "|---|---|---|---|---|---|"]
    for _, r in scores.iterrows():
        L.append(f"| {SET_LABEL[r.feature_set]} | {int(r.n_features)} | {r.score:.4f} | {r.cool_score:.4f} | "
                 f"{'yes' if r.tied_with_best else ''} | {'**WINNER**' if r.winner else ''} |")
    L += ["", f"**Winner: {SET_LABEL[winner]}** ({int(scores.loc[scores.winner, 'n_features'].iloc[0])} columns): "
          "highest score; among sets within 0.005 of the best, the higher cooler-station score, then the fewest columns.", ""]
    L += _block("2. Grouped CV — design skill (higher is better)", table, "grouped_design_skill", models, T, sets)
    L += _block("3. Grouped CV — lowest within-station R² at the cooler stations (gate S1c mark 0.80)", table,
                "grouped_cool_within_r2_min", models, T, sets)
    L += _block("4. Grouped CV — pooled R²", table, "grouped_r2", models, T, sets)
    L += _block("5. Grouped CV — within-station ranking (median Spearman ρ)", table, "grouped_spearman_median",
                models, T, sets)
    if {"F", *FE.LEAVE_ONE_OUT, "D"} <= set(sets):
        full = table[table.feature_set == "F"].set_index(["model", "target"])["grouped_design_skill"]
        L += ["## 6. Leave one group out — design skill lost when a group is removed from the full set F", "",
              "| removed group | " + " | ".join(f"{MODEL_LABEL[m]} {SHORT[t]}" for m in models for t in T) + " | mean |",
              "|---|" + "---|" * (len(T) * len(models) + 1)]
        for fs, g in list(FE.LEFT_OUT_GROUP.items()):
            part = table[table.feature_set == fs].set_index(["model", "target"])["grouped_design_skill"]
            d = full - part
            vals = [_f(float(d.loc[(m, t)]), 4) for m in models for t in T]
            L.append(f"| {FE.GROUP_NAMES[g]} ({fs}) | " + " | ".join(vals) + f" | {_f(float(d.mean()), 4)} |")
        L += ["", "Positive = skill is lost without that group (it carries information no other group has); "
              "near zero or negative = the group adds nothing beyond the others.", ""]
    if "loco_interpolation_mape_pct" in table:
        note = ("REPORTED ONLY, never used to choose (3T1-D4). Interpolation = the 9 stations other than Nuwara Eliya; "
                "Nuwara Eliya (the cold edge) is an extrapolation and shown separately.")
        L += _block("7a. Unseen station (leave one station out), 9 interpolation stations — MAPE % (lower is better)",
                    table, "loco_interpolation_mape_pct", models, T, sets, 1, note)
        L += _block("7b. Interpolation stations — median |station bias| %", table,
                    "loco_interpolation_median_abs_bias_pct", models, T, sets, 1)
        L += _block("7c. Nuwara Eliya left out (extrapolation) — MAPE %", table,
                    "loco_extrapolation_mape_pct", models, T, sets, 1)
    if secondary is not None and len(secondary):
        sec_t = [t for t in SECONDARY_TARGETS if t in set(secondary.target)]
        L += _block("8. Secondary targets (reported only) — grouped-CV design skill", secondary,
                    "grouped_design_skill", models, sec_t, [s for s in ("R", winner) if s in set(secondary.feature_set)])
    ref = S0_REFERENCE["design_skill"]
    L += ["## Reference", "", "Untuned 2T.7 random forest on the 27 raw inputs (S0 reference): " +
          ", ".join(f"{SHORT[t]} {ref[t]:.3f}" for t in T) + ". Set R with the random forest reproduces it.", "",
          "## Settings", "", f"- Random forest: `{json.dumps(record['params'].get('rf'))}`",
          f"- LightGBM: `{json.dumps(record['params'].get('lgbm'))}`",
          "- Environment: Python " + record["environment"]["python"] + ", "
          + ", ".join(f"{k} {v}" for k, v in record["environment"].items() if k not in ("python", "platform"))]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ── figures ─────────────────────────────────────────────────────────────────────────────────

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8a85")
    ax.tick_params(colors="#55554f", labelsize=8)
    ax.grid(axis="y", color="#e4e3dd", linewidth=0.6)
    ax.set_axisbelow(True)


def figures(out_dir, table, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ladder = [s for s in FE.LADDER if s in set(table.feature_set)]
    panels = [("grouped_design_skill", "Design skill (grouped CV)", 3),
              ("grouped_cool_within_r2_min", "Lowest R², cooler stations", 3)]
    if "loco_interpolation_mape_pct" in table:
        panels.append(("loco_interpolation_mape_pct", "MAPE %, unseen station", 1))
    fig, axes = plt.subplots(len(panels), 3, figsize=(10, 3.0 * len(panels)), squeeze=False)
    for j, t in enumerate(PRIMARY_TARGETS):
        for i, (col, ylab, d) in enumerate(panels):
            ax = axes[i, j]
            _style(ax)
            for m in models:
                sub = table[(table.model == m) & (table.target == t)].set_index("feature_set").loc[ladder]
                ax.plot(range(len(ladder)), sub[col], color=COLORS[m], marker=MARKERS[m], markersize=6,
                        linewidth=2, label=MODEL_LABEL[m])
                ax.annotate(f"{sub[col].iloc[-1]:.{d}f}", (len(ladder) - 1, sub[col].iloc[-1]),
                            xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color="#3a3a36")
            if col == "grouped_cool_within_r2_min":
                ax.axhline(0.80, color="#8a8a85", linewidth=0.8, linestyle=(0, (4, 3)))
            ax.set_xticks(range(len(ladder)), ladder)
            ax.set_xlim(-0.3, len(ladder) - 0.4)
            if i == 0:
                ax.set_title(SHORT[t], fontsize=10, color="#22221f", loc="left")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8.5, color="#3a3a36")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.supxlabel("Inputs (cumulative): R raw · G +geometry · S +sun through glass · E +envelope, leakage · "
                  "D +daylight · F +climate × building", fontsize=8.5, color="#3a3a36")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"ablation_ladder.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if not ({"F", "D"} | set(FE.LEAVE_ONE_OUT)) <= set(table.feature_set):
        return
    full = table[table.feature_set == "F"].set_index(["model", "target"])["grouped_design_skill"]
    groups = list(FE.LEFT_OUT_GROUP.items())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    w = 0.38
    for j, t in enumerate(PRIMARY_TARGETS):
        ax = axes[j]
        _style(ax)
        ax.axhline(0, color="#8a8a85", linewidth=0.8)
        for k, m in enumerate(models):
            vals = [float(full.loc[(m, t)] - table[(table.feature_set == fs) & (table.model == m) & (table.target == t)]
                          ["grouped_design_skill"].iloc[0]) for fs, _ in groups]
            x = np.arange(len(groups)) + (k - (len(models) - 1) / 2) * w
            ax.bar(x, vals, width=w - 0.04, color=COLORS[m], label=MODEL_LABEL[m], edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(groups)), [BAR_LABEL[g] for _, g in groups], fontsize=7.5)
        ax.set_title(SHORT[t], fontsize=10, color="#22221f", loc="left")
    axes[0].set_ylabel("Design skill lost when removed", fontsize=8.5, color="#3a3a36")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"ablation_leave_one_out.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    if not CFG:
        raise SystemExit("config.yaml has no ablation_3t2 block: append it (plan §5) before any 3T.2 run")
    ap = argparse.ArgumentParser(description="Study 2 step 3T.2 feature ablation")
    ap.add_argument("--dev", action="store_true", help="30 RF trees, writes outputs/ablation_dev (not official)")
    ap.add_argument("--sets", nargs="+", default=CFG["feature_sets"], choices=list(FE.FEATURE_SETS))
    ap.add_argument("--models", nargs="+", default=CFG["models"], choices=["rf", "lgbm"])
    ap.add_argument("--protocols", nargs="+", default=CFG["protocols"], choices=["grouped", "loco"])
    ap.add_argument("--no-secondary", action="store_true", help="skip stage C")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figures from outputs/ablation/ablation_table.csv (no fitting)")
    a = ap.parse_args(argv)
    if a.replot:
        out_dir = OUT / "ablation"
        table = pd.read_csv(out_dir / "ablation_table.csv")
        figures(out_dir, table, [m for m in CFG["models"] if m in set(table.model)])
        print(f"redrew figures in {out_dir}")
        return 0
    official = (not a.dev and a.sets == CFG["feature_sets"] and a.models == CFG["models"]
                and a.protocols == CFG["protocols"] and not a.no_secondary)
    out_dir = OUT / ("ablation" if official else "ablation_dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_b = len(a.sets) * len(a.models) * len(PRIMARY_TARGETS) * (5 * ("grouped" in a.protocols)
                                                                + 10 * ("loco" in a.protocols))
    n_c = 0 if a.no_secondary else 2 * len(a.models) * len(SECONDARY_TARGETS) * 5
    print(f"Feature ablation: {len(a.sets)} sets x {len(a.models)} models x {len(PRIMARY_TARGETS)} primary targets, "
          f"protocols {a.protocols} + secondary report -> {n_b + n_c} fits{'' if official else '  [DEV]'}", flush=True)
    df, cols = cv.load_training()
    if list(cols["inputs"]) != FE.RAW_INPUTS:
        raise RuntimeError("dataset inputs differ from features.RAW_INPUTS")
    F = FE.engineer(df)
    log = lambda s: print(s, flush=True)                     # noqa: E731
    table, per_station = score_sets(df, F, a.sets, a.models, PRIMARY_TARGETS, a.protocols, a.dev, log, "B")
    scores, winner = choose_winner(table) if "grouped" in a.protocols else (pd.DataFrame(), None)
    secondary = None
    if winner and not a.no_secondary:
        sec_sets = ["R"] + ([winner] if winner != "R" else [])
        secondary, sec_ps = score_sets(df, F, sec_sets, a.models, SECONDARY_TARGETS, ["grouped"], a.dev, log, "C")
        per_station = pd.concat([per_station, sec_ps], ignore_index=True)
    runtime = time.time() - t0

    params = {m: model_params(m, a.dev) for m in a.models}
    pkgs = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "matplotlib")
    record = {"step": "3T.2 feature ablation", "official": official, "dev": a.dev,
              "created_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": round(runtime, 1),
              "dataset_schema": DATASET_SCHEMA, "dataset_sha256_training": DATASET_SHA256["training"],
              "rows": len(df), "feature_sets": a.sets, "models": a.models, "protocols": a.protocols,
              "targets": PRIMARY_TARGETS, "secondary_targets": [] if secondary is None else SECONDARY_TARGETS,
              "n_fits": n_b + (0 if secondary is None else n_c), "params": params,
              "selection_rule": CFG["feature_selection"], "cool_stations": COOL_STATIONS,
              "scores": scores.to_dict(orient="records"), "winner": winner,
              "winner_columns": FE.feature_set(winner) if winner else None,
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              **{p: version(p) for p in pkgs}}}
    table.to_csv(out_dir / "ablation_table.csv", index=False)
    per_station.to_csv(out_dir / "ablation_per_station.csv", index=False)
    if secondary is not None:
        secondary.to_csv(out_dir / "ablation_secondary.csv", index=False)
    (out_dir / "ablation_result.json").write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
    if winner:
        write_report(out_dir / "ablation_report.md", record, table, scores, winner, secondary)
        figures(out_dir, table, a.models)

    print()
    if winner:
        print(scores[["feature_set", "n_features", "score", "cool_score", "tied_with_best", "winner"]]
              .to_string(index=False, float_format="%.4f"))
        print(f"\nWINNER: {winner} ({len(FE.feature_set(winner))} columns)")
    print(f"{'OFFICIAL' if official else 'DEV'} run, {runtime:.0f} s - wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
