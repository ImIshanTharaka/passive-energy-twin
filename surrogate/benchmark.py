#!/usr/bin/env python3
"""
benchmark.py - 3T.3: model benchmark and selection (claude/Phase3T.3_Execution_Plan.md, decisions 3T3-D1...D7).

Stages (run in this order; each writes its own files, `select` combines them):

    probe     timing test: one fold per model (defaults + mid-range settings; GPR on all F-D columns and
              with the 3T3-D4 fallback) -> timing_probe.json: run-time estimates and the fallback decision
    untuned   run A: 5 models x {R, F-D} x 3 primary targets, default settings, grouped CV; then the
              transfer check (does F-D also suit XGBoost, GPR, MLP?) -> untuned_table.csv, feature_sets.json
    transfer  only if the transfer check triggers for a model: 3T.2 ablation (10 sets, defaults) for that
              model (--model); the model is then tuned and scored on its own winner
    tuned     run C: tuned settings (tuning/best_params.json; GPR by maximum likelihood) scored by grouped CV
              (seed 42), fresh folds (seed 7) and leave-one-station-out -> tuned_table.csv, OOF files
    secondary run D: 6 secondary targets on F, tuned LightGBM + the best other family -> secondary_table.csv
    factorial run E: RF, XGBoost, LightGBM, MLP tuned on R (tune.py --feature-set R) -> 2 x 2
              {R, F-D} x {untuned, tuned}: factorial_table.csv, factorial_report.md. No effect on selection
    select    M10 per target (primary provisional until 3T.4, secondary final), CV-stage gate S1/S1c/S2,
              M7 preview -> selection.json, benchmark_report.md, figures, oof_selected_*.csv.gz

    ./venv/bin/python surrogate/benchmark.py --stage probe
    ./venv/bin/python surrogate/benchmark.py --stage untuned
    ./venv/bin/python surrogate/benchmark.py --stage tuned          # GPR inputs read from timing_probe.json
    ./venv/bin/python surrogate/benchmark.py --stage secondary
    ./venv/bin/python surrogate/benchmark.py --stage factorial
    ./venv/bin/python surrogate/benchmark.py --stage select
    ./venv/bin/python surrogate/benchmark.py --stage untuned --dev  # small: 25 % of designs, small models

Writes surrogate/outputs/benchmark/ (dev: benchmark_dev/). Training split only.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import cv, features as FE, metrics as M, models
from surrogate.config import (CONFIG, DATASET_SHA256, PRIMARY_TARGETS, SECONDARY_TARGETS, ALL_TARGETS,
                              COOL_STATIONS, EXTRAPOLATION_STATIONS)
from surrogate.paths import OUT

CFG = CONFIG["benchmark_3t3"]
SEL = CONFIG["selection"]
GATE = CONFIG["gate"]
FAC = CFG["factorial"]
FS_P, FS_S, REF = CFG["feature_sets"]["primary"], CFG["feature_sets"]["secondary"], CFG["reference_set"]
SHORT = {"cooling_total_kwh_m2": "Cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak cooling",
         "lighting_kwh_m2": "Lighting", "zone_cooling_core_kwh_m2": "Zone core",
         "zone_cooling_south_kwh_m2": "Zone south", "zone_cooling_east_kwh_m2": "Zone east",
         "zone_cooling_north_kwh_m2": "Zone north", "zone_cooling_west_kwh_m2": "Zone west"}
# categorical slots 1-5 of the validated palette, fixed per model (entity, not rank); contrast WARN for
# slots 3-5 -> every chart also uses a marker shape per model and direct labels / tables (as Study 1).
COLORS = {"rf": "#2a78d6", "lgbm": "#eb6834", "xgb": "#1baf7a", "gpr": "#eda100", "mlp": "#e87ba4"}
MARKERS = {"rf": "o", "lgbm": "s", "xgb": "^", "gpr": "D", "mlp": "v"}
GROUPED_COLS = ("design_skill", "r2", "mae", "rmse", "cv_rmse", "within_r2_min", "spearman_median", "top_hit_mean",
                "cool_design_skill", "cool_within_r2_min")
LOCO_COLS = ("median_abs_bias_pct", "max_abs_bias_pct", "worst_station", "mape_pct", "bias_removed_r2",
             "spearman_median", "top_hit_mean")
DEV_DESIGN_SHARE = 0.25
DEV_GPR_TOP_K = 5
DEV_GPR_PROBE_LIMIT_S = 30.0                             # dev probe only: stop the full-input GPR fit early


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8a85")
    ax.tick_params(colors="#55554f", labelsize=8)
    ax.grid(axis="y", color="#e4e3dd", linewidth=0.6)
    ax.set_axisbelow(True)


def out_dir(dev: bool) -> Path:
    d = OUT / ("benchmark_dev" if dev else "benchmark")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── data ────────────────────────────────────────────────────────────────────────────────────

def load(dev: bool):
    """(df, F): training rows and all engineered columns. Dev: a fixed 25 % sample of designs
    (all their stations) for quick code checks."""
    df, _ = cv.load_training()
    if dev:
        ids = np.sort(df["design_id"].astype(str).unique())
        keep = set(np.random.default_rng(0).choice(ids, int(DEV_DESIGN_SHARE * len(ids)), replace=False))
        df = df[df["design_id"].astype(str).isin(keep)].reset_index(drop=True)
    return df, FE.engineer(df)


def dev_params(model: str, params: dict, dev: bool) -> dict:
    from surrogate.tune import dev_shrink
    if not dev:
        return dict(params)
    p = dev_shrink(model, params)
    if model == "gpr":
        p["top_k"] = DEV_GPR_TOP_K
        p["always_include"] = list(models.GPR_ALWAYS)
    return p


# ── scoring helpers ─────────────────────────────────────────────────────────────────────────

def oof_for(model: str, params_by_target: dict, df, X, targets: list[str], folds, scheme: str) -> pd.DataFrame:
    """Out-of-fold predictions. Single-output models may have different settings per target; the MLP is
    one multi-output net (params_by_target[None]) trained on all 9 targets, and `targets` are kept."""
    if model in models.MULTI_OUTPUT:
        oof = cv.cross_val_predict_multi(df, X, ALL_TARGETS, models.make_multi(model, params_by_target[None]),
                                         folds, scheme)
        return oof[oof["target"].isin(targets)].reset_index(drop=True)
    parts = [cv.cross_val_predict(df, X, [t], models.make(model, params_by_target[t]), folds, scheme) for t in targets]
    return pd.concat(parts, ignore_index=True)


def fit_seconds_per_fold(oof: pd.DataFrame) -> pd.Series:
    return oof.groupby(["target", "fold"])["fit_s"].first().groupby("target").mean()


def grouped_rows(oof, prefix="grouped") -> tuple[dict, pd.DataFrame]:
    summ, ps = M.summarise(oof)
    fit = fit_seconds_per_fold(oof)
    rows = {}
    for _, r in summ.iterrows():
        rows[r["target"]] = {f"{prefix}_{c}": float(r[c]) for c in GROUPED_COLS if c in r}
        rows[r["target"]][f"{prefix}_worst_station"] = r["worst_station"]
        if "cool_worst_station" in r:
            rows[r["target"]][f"{prefix}_cool_worst_station"] = r["cool_worst_station"]
        rows[r["target"]][f"{prefix}_fit_s_per_fold"] = float(fit[r["target"]])
    return rows, ps


def loco_rows(oof) -> tuple[dict, pd.DataFrame]:
    """interpolation stations -> loco_*; the extrapolation station (Nuwara Eliya) -> loco_ext_* (3T1-D4)."""
    summ, tab = M.loco_summary(oof)
    rows: dict = {}
    for _, r in summ.iterrows():
        pre = "loco" if r["subset"] == M.INTERPOLATION else "loco_ext"
        rows.setdefault(r["target"], {}).update({f"{pre}_{c}": r[c] for c in LOCO_COLS})
    return rows, tab


def environment() -> dict:
    pkgs = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "optuna", "torch", "matplotlib")
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for p in pkgs:
        try:
            env[p] = version(p)
        except Exception:                               # noqa: BLE001
            env[p] = None
    return env


def config_md5() -> str:
    import hashlib
    from surrogate.config import CONFIG_PATH
    return hashlib.md5(CONFIG_PATH.read_bytes()).hexdigest()


def record_stage(d: Path, stage: str, info: dict, dev: bool):
    path = d / "benchmark_result.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    data["stages"][stage] = {"official": not dev, "dev": dev, "created_utc": datetime.now(timezone.utc).isoformat(),
                             "dataset_sha256_training": DATASET_SHA256["training"], "config_md5": config_md5(),
                             "environment": environment(), **info}
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


# ── transfer check (Study 1 E3/D5) ──────────────────────────────────────────────────────────

def transfer_check(untuned: pd.DataFrame) -> dict:
    """Per model in transfer_check.models: mean untuned grouped skill over the primary targets on F-D vs R.
    triggered = F-D does NOT score higher than R -> that model gets its own set (--stage transfer)."""
    out = {}
    for m in CFG["transfer_check"]["models"]:
        g = untuned[untuned["model"] == m]
        s_fs = float(g.loc[g["feature_set"] == FS_P, "grouped_design_skill"].mean())
        s_ref = float(g.loc[g["feature_set"] == REF, "grouped_design_skill"].mean())
        out[m] = {FS_P: s_fs, REF: s_ref, "triggered": not (s_fs > s_ref)}
    return out


# ── M10 selection (pre-registered, config `selection`) ──────────────────────────────────────

def select_target(cands: pd.DataFrame, target: str) -> dict:
    """M10 for one target. cands: one row per candidate with model, feature_set, grouped_design_skill
    (and loco_mape_pct = interpolation-station LOCO MAPE for primary targets)."""
    primary = target in PRIMARY_TARGETS
    bar = SEL["primary_skill_min"] if primary else SEL["secondary_skill_min"]
    c = cands.reset_index(drop=True)
    passing = c[c["grouped_design_skill"] >= bar]
    rec = {"target": target, "kind": "primary" if primary else "secondary", "skill_bar": bar,
           "n_candidates": len(c), "n_passing": len(passing),
           "status": CFG["selection_status"]["primary" if primary else "secondary"]}
    if passing.empty:
        best = c.loc[c["grouped_design_skill"].idxmax()]
        rec.update(model=best["model"], feature_set=best["feature_set"], rule="no candidate passes: best grouped skill",
                   gate_fail=True)
        return rec
    if primary:
        key, best_val = "loco_mape_pct", passing["loco_mape_pct"].min()
        tied = passing[passing[key] <= best_val + SEL["tie_mape_points"] + 1e-12]
        rule = f"lowest LOCO MAPE, 9 interpolation stations (ties within {SEL['tie_mape_points']} points -> LightGBM)"
        best = passing.loc[passing[key].idxmin()]
    else:
        key, best_val = "grouped_design_skill", passing["grouped_design_skill"].max()
        tied = passing[passing[key] >= best_val - SEL["tie_skill"] - 1e-12]
        rule = f"highest grouped skill (ties within {SEL['tie_skill']} -> LightGBM)"
        best = passing.loc[passing[key].idxmax()]
    chosen = best
    if SEL["tie_break"] == "lightgbm" and (tied["model"] == "lgbm").any() and best["model"] != "lgbm":
        chosen = tied[tied["model"] == "lgbm"].iloc[0]
        rule += "; LightGBM within the tie margin"
    rec.update(model=chosen["model"], feature_set=chosen["feature_set"], rule=rule, gate_fail=False,
               value=float(chosen[key]), best_model_by_value=best["model"], best_value=float(best_val),
               tied_models=sorted(tied["model"].tolist()))
    return rec


def _row(table: pd.DataFrame, t: str, r: dict) -> pd.Series:
    return table[(table["target"] == t) & (table["model"] == r["model"]) & (table["feature_set"] == r["feature_set"])].iloc[0]


def gate_cv_stage(sel: dict, table: pd.DataFrame) -> dict:
    """G-E checks on cross-validation for the picks: S1 (primary skill, FAIL), S1c (cooler stations,
    lowest within-station R², WARN), S2 (secondary skill, WARN). The binding gate is evaluated in 3T.7."""
    out = {}
    for t, r in sel.items():
        row = _row(table, t, r)
        skill = float(row["grouped_design_skill"])
        if t in PRIMARY_TARGETS:
            cool = float(row["grouped_cool_within_r2_min"])
            out[t] = {"S1": {"design_skill": skill, "pooled_r2": float(row["grouped_r2"]),
                             "result": "PASS" if skill >= GATE["S1"]["design_skill_min"] else "FAIL"},
                      "S1c": {"within_r2_min": cool, "worst_station": row.get("grouped_cool_worst_station"),
                              "result": "PASS" if cool >= GATE["S1c"]["within_station_r2_min"] else "WARN"}}
        else:
            out[t] = {"S2": {"design_skill": skill,
                             "result": "PASS" if skill >= GATE["S2"]["design_skill_min"] else "WARN"}}
    return out


def m7_preview(sel: dict, tuned: pd.DataFrame) -> dict:
    """Interpolation-station LOCO median |bias| of the provisional picks for cooling and EUI (decided in 3T.4)."""
    lim = CONFIG["m7_trigger"]["loco_median_abs_bias_pct"]
    vals = {t: float(_row(tuned, t, sel[t])["loco_median_abs_bias_pct"]) for t in CFG["m7_preview"]["targets"] if t in sel}
    return {"values": vals, "limit_pct": lim, "would_trigger": any(v > lim for v in vals.values()),
            "decided_in": CFG["m7_preview"]["decided_in"]}


# ── GPR fallback (3T3-D4) ───────────────────────────────────────────────────────────────────

def resolve_gpr_top_k(dev: bool, flag: int | None = None) -> int | None:
    """Top-k for every GPR fit, decided once by the timing probe (rule frozen in config): one full GPR fit
    > gpr_fallback.max_fit_minutes -> top_k = gpr_fallback.top_k (+ the 4 climate indices) for ALL GPR fits
    (R and F-D alike, so the transfer check stays on equal terms). Official runs need the probe first;
    a --gpr-top-k flag must agree with it. Dev runs always use the small dev setting."""
    if dev:
        return DEV_GPR_TOP_K
    path = out_dir(dev) / "timing_probe.json"
    if not path.exists():
        raise SystemExit("run `benchmark.py --stage probe` first: it decides the GPR inputs (3T3-D4)")
    needed = bool(json.loads(path.read_text(encoding="utf-8"))["gpr_fallback_needed"])
    k = int(CFG["gpr_fallback"]["top_k"]) if needed else None
    if flag is not None and flag != k:
        raise SystemExit(f"--gpr-top-k {flag} disagrees with the timing probe (fallback needed: {needed})")
    return k


def default_for(model: str, dev: bool, gpr_top_k: int | None) -> dict:
    p = models.gpr_params(gpr_top_k) if model == "gpr" else models.default_params(model)
    return dev_params(model, p, dev)


# ── stages ──────────────────────────────────────────────────────────────────────────────────

MID = {"rf": {"n_estimators": 500, "max_features": 0.5, "min_samples_leaf": 2, "max_depth": None, "max_samples": 0.75},
       "lgbm": {"n_estimators": 1000, "learning_rate": 0.05, "num_leaves": 32, "min_child_samples": 20, "subsample": 0.8,
                "colsample_bytree": 0.65, "reg_alpha": 1e-3, "reg_lambda": 1e-3},
       "xgb": {"n_estimators": 1000, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 3.0, "subsample": 0.8,
               "colsample_bytree": 0.65, "reg_alpha": 1e-3, "reg_lambda": 1e-3},
       "mlp": {"n_layers": 3, "width": 256, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128}}


def estimate_hours(t: dict, gpr_fit: float) -> dict:
    """Rough Mac hours per run from one-fold fit times (mid-range settings stand for an average trial)."""
    nP, nS, B = len(PRIMARY_TARGETS), len(SECONDARY_TARGETS), CFG["tuning"]["trials"]
    trees = ("rf", "xgb", "lgbm")
    est = {
        "A_untuned": (sum(t[f"{m}_default"] for m in trees) * nP * 5 * 2 + gpr_fit * nP * 5 * 2
                      + t["mlp_default"] * 5 * 2) / 3600,
        "B_tuning": (sum(B[m] * nP * 5 * t[f"{m}_mid"] for m in trees) + B["mlp"] * 5 * t["mlp_mid"]) / 3600,
        "C_tuned": (sum(t[f"{m}_mid"] * nP * 20 for m in trees) + t["mlp_mid"] * 20 + gpr_fit * nP * 20) / 3600,
        "D_secondary": (B["lgbm"] * nS * 5 * t["lgbm_mid"] + nS * 5 * t["lgbm_mid"] + 5 * t["mlp_mid"]) / 3600,
        "E_factorial": (sum(B[m] * nP * 5 * t[f"{m}_mid"] for m in trees) * 0.6 + B["mlp"] * 5 * t["mlp_mid"]) / 3600,
    }
    est["total"] = sum(est.values())
    return est


def _gpr_fit_worker(X, y, params, queue):
    """Child process: one GPR fit; puts its wall time (s) on the queue."""
    t0 = time.perf_counter()
    models.make("gpr", params)("eui_kwh_m2").fit(X, y)
    queue.put(time.perf_counter() - t0)


def timed_gpr_fit(X, y, params: dict, limit_s: float) -> tuple[float, bool]:
    """(seconds, finished). The full-input GPR fit runs in a child process that is stopped at the limit:
    the 3T3-D4 rule only needs to know whether one fit takes longer than the limit, so the probe never
    waits longer than that (a full fit on 3,200 rows x 73 inputs can take far longer)."""
    import multiprocessing as mp
    import queue as _q
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_gpr_fit_worker, args=(X, y, params, q), daemon=True)
    t0 = time.perf_counter()
    p.start()
    p.join(limit_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return time.perf_counter() - t0, False
    try:
        return float(q.get(timeout=5)), True
    except _q.Empty:
        raise RuntimeError(f"GPR probe fit failed in the child process (exit code {p.exitcode})")


def stage_probe(dev: bool, log=print) -> dict:
    """One fold (fold 0), EUI, inputs F-D: default and mid-range settings per model; GPR also with the fallback."""
    df, F = load(dev)
    X = F[FE.feature_set(FS_P)]
    f = cv.grouped_folds(df)[0]
    y = df["eui_kwh_m2"].to_numpy()
    Y = df[ALL_TARGETS].to_numpy()
    groups = df["design_id"].astype(str).to_numpy()
    k_fb = int(CFG["gpr_fallback"]["top_k"])
    gpr_limit = 60 * CFG["gpr_fallback"]["max_fit_minutes"]
    probe_limit = DEV_GPR_PROBE_LIMIT_S if dev else gpr_limit
    configs = [(m, "default", dev_params(m, models.default_params(m), dev)) for m in models.MODELS if m != "gpr"]
    configs += [(m, "mid", dev_params(m, models.tuned_params(m, p), dev)) for m, p in MID.items()]
    configs.append(("gpr", "fallback", models.gpr_params(k_fb)))
    times = {}
    for m, label, p in configs:
        t0 = time.perf_counter()
        if m in models.MULTI_OUTPUT:
            est = models.make_multi(m, p)()
            est.fit(X.iloc[f.train], Y[f.train], groups=groups[f.train])
        else:
            est = models.make(m, p)("eui_kwh_m2")
            est.fit(X.iloc[f.train], y[f.train])
        fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        est.predict(X.iloc[f.test])
        pred = time.perf_counter() - t0
        times[f"{m}_{label}"] = {"fit_s": round(fit, 2), "predict_s": round(pred, 3)}
        if m == "gpr":
            times[f"{m}_{label}"]["n_inputs"] = int(len(est.selected_))
            times[f"{m}_{label}"]["inputs"] = est.selected_features_
        log(f"  {m:5s} {label:9s} fit {fit:8.1f} s   predict {pred:6.3f} s")
    log(f"  gpr   all {X.shape[1]} inputs: one fit, stopped at {probe_limit:.0f} s if not finished ...")
    full_s, finished = timed_gpr_fit(X.iloc[f.train], y[f.train], models.gpr_params(None), probe_limit)
    times["gpr_default"] = {"fit_s": round(full_s, 2), "finished": finished, "n_inputs": int(X.shape[1])}
    log(f"  gpr   default   fit {full_s:8.1f} s   {'finished' if finished else 'NOT finished - stopped at the limit'}")
    t = {k: v["fit_s"] for k, v in times.items()}
    fallback = (not finished) or full_s > gpr_limit
    est_h = estimate_hours(t, t["gpr_fallback"] if fallback else t["gpr_default"])
    info = {"fold": "grouped fold 0", "target": "eui_kwh_m2", "feature_set": FS_P, "n_inputs": int(X.shape[1]),
            "train_rows": int(len(f.train)), "times": times,
            "gpr_fallback_rule_s": gpr_limit, "gpr_probe_limit_s": probe_limit, "gpr_full_fit_finished": finished,
            "gpr_fallback_needed": bool(fallback),
            "gpr_fallback": {"top_k": k_fb, "always_include": list(models.GPR_ALWAYS)},
            "estimate_hours": {k: round(v, 2) for k, v in est_h.items()},
            "note": "rough: mid-range settings stand for an average tuning trial; real trials vary 0.2x-3x"}
    d = out_dir(dev)
    (d / "timing_probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    record_stage(d, "probe", {"gpr_fallback_needed": bool(fallback)}, dev)
    log(f"GPR fit on all {X.shape[1]} inputs {'>' if not finished else ''}{t['gpr_default']:.0f} s vs limit "
        f"{probe_limit:.0f} s -> fallback "
        f"{'NEEDED (top ' + str(k_fb) + ' + 4 climate indices)' if fallback else 'not needed'}")
    log("estimated hours: " + ", ".join(f"{k} {v:.1f}" for k, v in est_h.items()))
    return info


def stage_untuned(dev: bool, gpr_top_k=None, log=print):
    df, F = load(dev)
    folds = cv.grouped_folds(df)
    rows, pss = [], []
    for m in models.MODELS:
        p = default_for(m, dev, gpr_top_k)
        pbt = {None: p} if m in models.MULTI_OUTPUT else {t: p for t in PRIMARY_TARGETS}
        for fs in (REF, FS_P):
            X = F[FE.feature_set(fs)]
            t0 = time.time()
            oof = oof_for(m, pbt, df, X, PRIMARY_TARGETS, folds, "grouped")
            g, ps = grouped_rows(oof)
            for t in PRIMARY_TARGETS:
                rows.append({"model": m, "feature_set": fs, "tuned": False, "target": t, "n_features": X.shape[1], **g[t]})
            pss.append(ps.assign(model=m, feature_set=fs, tuned=False))
            log(f"  {m:5s} {fs:4s} untuned  " + "  ".join(f"{SHORT[t]} {g[t]['grouped_design_skill']:.3f}" for t in PRIMARY_TARGETS)
                + f"   {time.time() - t0:6.1f} s")
    table = pd.DataFrame(rows)
    d = out_dir(dev)
    table.to_csv(d / "untuned_table.csv", index=False)
    pd.concat(pss, ignore_index=True).to_csv(d / "untuned_per_station.csv", index=False)
    tc = transfer_check(table)
    fsets = {m: FS_P for m in models.MODELS}
    (d / "feature_sets.json").write_text(json.dumps({"feature_sets": fsets, "transfer_check": tc,
                                                     "note": "primary-target sets; a triggered model gets its own "
                                                             "set from --stage transfer. Secondary targets: F"},
                                                    indent=2), encoding="utf-8")
    record_stage(d, "untuned", {"transfer_check": tc, "gpr_top_k": gpr_top_k,
                                "params": {m: default_for(m, dev, gpr_top_k) for m in models.MODELS}}, dev)
    for m, r in tc.items():
        log(f"  transfer check {m}: {FS_P} {r[FS_P]:.4f} vs {REF} {r[REF]:.4f} -> "
            f"{'TRIGGERED: run --stage transfer --model ' + m if r['triggered'] else f'ok ({FS_P} suits it)'}")
    return table, tc


def stage_transfer(model: str, dev: bool, gpr_top_k=None, log=print):
    from surrogate.ablation import choose_winner
    df, F = load(dev)
    folds = cv.grouped_folds(df)
    p = default_for(model, dev, gpr_top_k)
    pbt = {None: p} if model in models.MULTI_OUTPUT else {t: p for t in PRIMARY_TARGETS}
    rows = []
    for fs in FE.FEATURE_SETS:
        X = F[FE.feature_set(fs)]
        g, _ = grouped_rows(oof_for(model, pbt, df, X, PRIMARY_TARGETS, folds, "grouped"))
        rows += [{"feature_set": fs, "model": model, "target": t, "n_features": X.shape[1], **g[t]} for t in PRIMARY_TARGETS]
        log(f"  {model} {fs:4s} " + "  ".join(f"{SHORT[t]} {g[t]['grouped_design_skill']:.3f}" for t in PRIMARY_TARGETS))
    table = pd.DataFrame(rows)
    scores, winner = choose_winner(table)
    d = out_dir(dev)
    table.to_csv(d / f"transfer_ablation_{model}.csv", index=False)
    path = d / "feature_sets.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["feature_sets"][model] = winner
    data.setdefault("transfer_winners", {})[model] = {"winner": winner, "scores": scores.to_dict(orient="records")}
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    record_stage(d, f"transfer_{model}", {"winner": winner, "gpr_top_k": gpr_top_k}, dev)
    log(f"  transfer ablation for {model}: winner {winner}")
    return winner


def feature_sets(dev: bool) -> dict:
    """Primary-target feature set per model (F-D unless the transfer check gave a model its own)."""
    path = out_dir(dev) / "feature_sets.json"
    if not path.exists():
        return {m: FS_P for m in models.MODELS}
    return json.loads(path.read_text(encoding="utf-8"))["feature_sets"]


def tuned_params_for(model: str, targets: list[str], dev: bool, gpr_top_k=None, allow_missing=False,
                     feature_set: str | None = None, study_set: str | None = None) -> dict:
    """{target: params} (or {None: params} for the MLP) from tuning/best_params.json; GPR = defaults
    (maximum likelihood, 3T3-D4). feature_set = the set the model is scored on (checked against the study);
    study_set = the set in the study name (only for run E, 'R')."""
    from surrogate.tune import load_best, study_name, MULTI_STUDY
    if model == "gpr":
        p = default_for("gpr", dev, gpr_top_k)
        return {t: p for t in targets}
    best = load_best(dev)
    if model in models.MULTI_OUTPUT:
        keys = {None: study_name(model, MULTI_STUDY, study_set)}
    else:
        keys = {t: study_name(model, t, study_set) for t in targets}
    out = {}
    for t, k in keys.items():
        if k not in best:
            if allow_missing:
                out[t] = dev_params(model, models.default_params(model), dev)
                continue
            raise SystemExit(f"no tuned settings for {k}: run surrogate/tune.py --model {model}"
                             f"{' --targets secondary' if t in SECONDARY_TARGETS else ''}"
                             f"{' --feature-set ' + study_set if study_set else ''} first")
        if feature_set and best[k].get("feature_set") != feature_set:
            msg = (f"{k} was tuned on {best[k].get('feature_set')} but {model} is scored on {feature_set}; "
                   "re-tune after the transfer ablation")
            if not dev:
                raise SystemExit(msg)
            print(f"  [DEV] warning: {msg}", flush=True)
        out[t] = best[k]["params"]
    return out


def stage_tuned(dev: bool, gpr_top_k=None, log=print):
    df, F = load(dev)
    fsets = feature_sets(dev)
    folds = {"grouped": cv.grouped_folds(df), "fresh": cv.grouped_folds(df, seed=CFG["fresh_fold_seed"]),
             "loco": cv.loco_folds(df)}
    rows, pss, oofs, oofs_loco, params_used = [], [], [], [], {}
    for m in models.MODELS:
        X = F[FE.feature_set(fsets[m])]
        pbt = tuned_params_for(m, PRIMARY_TARGETS, dev, gpr_top_k, allow_missing=dev, feature_set=fsets[m])
        params_used[m] = {str(k): v for k, v in pbt.items()}
        res = {t: {"model": m, "feature_set": fsets[m], "tuned": m in models.TUNABLE, "target": t, "n_features": X.shape[1]}
               for t in PRIMARY_TARGETS}
        t0 = time.time()
        oof = oof_for(m, pbt, df, X, PRIMARY_TARGETS, folds["grouped"], "grouped")
        g, ps = grouped_rows(oof)
        oofs.append(oof.assign(model=m, feature_set=fsets[m]))
        pss.append(ps.assign(model=m, scheme="grouped"))
        fr, _ = grouped_rows(oof_for(m, pbt, df, X, PRIMARY_TARGETS, folds["fresh"], "grouped"), prefix="fresh")
        oof_l = oof_for(m, pbt, df, X, PRIMARY_TARGETS, folds["loco"], "loco")
        oofs_loco.append(oof_l.assign(model=m, feature_set=fsets[m]))
        lo, tab = loco_rows(oof_l)
        pss.append(tab.assign(model=m, scheme="loco"))
        for t in PRIMARY_TARGETS:
            res[t].update(g[t])
            res[t].update(fr[t])
            res[t].update(lo[t])
            res[t]["optimism_skill"] = res[t]["grouped_design_skill"] - res[t]["fresh_design_skill"]
        rows += list(res.values())
        log(f"  {m:5s} tuned  skill " + "  ".join(f"{SHORT[t]} {g[t]['grouped_design_skill']:.3f}" for t in PRIMARY_TARGETS)
            + "   LOCO MAPE " + "  ".join(f"{lo[t]['loco_mape_pct']:.1f}%" for t in PRIMARY_TARGETS)
            + "   |bias| " + "  ".join(f"{lo[t]['loco_median_abs_bias_pct']:.1f}%" for t in PRIMARY_TARGETS)
            + f"   {time.time() - t0:6.0f} s")
    table = pd.DataFrame(rows)
    d = out_dir(dev)
    table.to_csv(d / "tuned_table.csv", index=False)
    pd.concat(pss, ignore_index=True).to_csv(d / "tuned_per_station.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(d / "oof_tuned_grouped.csv.gz", index=False)
    pd.concat(oofs_loco, ignore_index=True).to_csv(d / "oof_tuned_loco.csv.gz", index=False)
    record_stage(d, "tuned", {"gpr_top_k": gpr_top_k, "feature_sets": fsets, "params": params_used}, dev)
    return table


def best_other(tuned: pd.DataFrame) -> str:
    s = tuned[tuned["model"] != "lgbm"].groupby("model")["grouped_design_skill"].mean()
    return str(s.idxmax())


def secondary_params(m: str, dev: bool, gpr_top_k) -> dict:
    """3T3-D5/D6: LightGBM (and RF/XGBoost) from their secondary studies on F; the MLP refits its primary-tuned
    settings on F (no re-tuning); the GPR uses maximum likelihood on F."""
    if m in models.MULTI_OUTPUT:
        return tuned_params_for(m, PRIMARY_TARGETS, dev, gpr_top_k, allow_missing=dev)       # study mlp__all
    return tuned_params_for(m, SECONDARY_TARGETS, dev, gpr_top_k, allow_missing=dev, feature_set=FS_S)


def stage_secondary(dev: bool, gpr_top_k=None, log=print):
    d = out_dir(dev)
    tuned = pd.read_csv(d / "tuned_table.csv")
    other = best_other(tuned)
    df, F = load(dev)
    X = F[FE.feature_set(FS_S)]
    folds = cv.grouped_folds(df)
    rows, pss, oofs, params_used = [], [], [], {}
    for m in ("lgbm", other):
        pbt = secondary_params(m, dev, gpr_top_k)
        params_used[m] = {str(k): v for k, v in pbt.items()}
        t0 = time.time()
        oof = oof_for(m, pbt, df, X, SECONDARY_TARGETS, folds, "grouped")
        g, ps = grouped_rows(oof)
        rows += [{"model": m, "feature_set": FS_S, "tuned": m in models.TUNABLE,
                  "retuned_on_F": m not in models.MULTI_OUTPUT and m in models.TUNABLE, "target": t,
                  "n_features": X.shape[1], **g[t]} for t in SECONDARY_TARGETS]
        pss.append(ps.assign(model=m))
        oofs.append(oof.assign(model=m, feature_set=FS_S))
        log(f"  {m:5s} secondary on {FS_S}  " + "  ".join(f"{SHORT[t]} {g[t]['grouped_design_skill']:.3f}"
                                                         for t in SECONDARY_TARGETS) + f"   {time.time() - t0:6.0f} s")
    table = pd.DataFrame(rows)
    table.to_csv(d / "secondary_table.csv", index=False)
    pd.concat(pss, ignore_index=True).to_csv(d / "secondary_per_station.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(d / "oof_secondary_grouped.csv.gz", index=False)
    record_stage(d, "secondary", {"models": ["lgbm", other], "best_other": other, "gpr_top_k": gpr_top_k,
                                  "feature_set": FS_S, "params": params_used}, dev)
    return table


def stage_select(dev: bool, log=print):
    d = out_dir(dev)
    tuned = pd.read_csv(d / "tuned_table.csv")
    sec = pd.read_csv(d / "secondary_table.csv") if (d / "secondary_table.csv").exists() else pd.DataFrame()
    sel = {t: select_target(tuned[tuned["target"] == t], t) for t in PRIMARY_TARGETS}
    if not sec.empty:
        sel.update({t: select_target(sec[sec["target"] == t], t) for t in SECONDARY_TARGETS})
    both = pd.concat([tuned, sec], ignore_index=True)
    gate = gate_cv_stage(sel, both)
    m7 = m7_preview(sel, tuned)
    fs_file = json.loads((d / "feature_sets.json").read_text(encoding="utf-8")) if (d / "feature_sets.json").exists() else {}
    result = {"official": not dev, "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset_sha256_training": DATASET_SHA256["training"], "config_md5": config_md5(),
              "rule": {"selection": SEL, "status": CFG["selection_status"]},
              "selection": sel, "gate_cv_stage": gate, "m7_preview": m7,
              "transfer_check": fs_file.get("transfer_check"), "feature_sets_primary": fs_file.get("feature_sets"),
              "feature_set_secondary": FS_S, "best_other_family": best_other(tuned)}
    (d / "selection.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    save_selected_oof(d, sel)
    untuned = pd.read_csv(d / "untuned_table.csv") if (d / "untuned_table.csv").exists() else pd.DataFrame()
    write_report(d, untuned, tuned, sec, result)
    figures(d, untuned, tuned, sel)
    record_stage(d, "select", {"selection": {t: r["model"] for t, r in sel.items()}}, dev)
    for t, r in sel.items():
        checks = "; ".join(f"{k} {v['result']}" for k, v in gate[t].items())
        log(f"  {SHORT[t]:13s} -> {models.LABEL[r['model']]:22s} on {r['feature_set']:4s} ({r['status']}; {checks})")
    log(f"  M7 preview (3T.4 decides): median |bias| " + ", ".join(f"{SHORT[t]} {v:.1f} %" for t, v in m7["values"].items())
        + f" vs {m7['limit_pct']} % -> {'would trigger' if m7['would_trigger'] else 'within the limit'}")
    return result


def save_selected_oof(d: Path, sel: dict):
    """Out-of-fold predictions of the picks only (grouped for all 9 targets, LOCO for the primary) -> 3T.5."""
    parts = {"grouped": [], "loco": []}
    for name, scheme in (("oof_tuned_grouped.csv.gz", "grouped"), ("oof_secondary_grouped.csv.gz", "grouped"),
                         ("oof_tuned_loco.csv.gz", "loco")):
        path = d / name
        if not path.exists():
            continue
        oof = pd.read_csv(path)
        for t, r in sel.items():
            g = oof[(oof.target == t) & (oof.model == r["model"]) & (oof.feature_set == r["feature_set"])]
            if len(g):
                parts[scheme].append(g)
    for scheme, p in parts.items():
        if p:
            pd.concat(p, ignore_index=True).to_csv(d / f"oof_selected_{scheme}.csv.gz", index=False)


# ── run E: 2 x 2 factorial {R, F-D} x {untuned, tuned} (3T3-D7) ─────────────────────────────

def rel_gain(before, after):
    """Share of the remaining error removed: (after - before) / (1 - before). Puts gains made from
    different starting points on equal terms (a +0.02 step from 0.96 removes half of what was left)."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (after - before) / (1.0 - before)


def factorial_table(untuned: pd.DataFrame, tuned_fd: pd.DataFrame, tuned_r: pd.DataFrame) -> pd.DataFrame:
    """One row per model x primary target: the four cells and both orders of the two effects."""
    def cell(tab, m, t, fs_=None):
        if tab.empty:
            return np.nan
        q = tab[(tab.model == m) & (tab.target == t)]
        if fs_ is not None:
            q = q[q.feature_set == fs_]
        return float(q["grouped_design_skill"].iloc[0]) if len(q) else np.nan

    rows = []
    for m in models.MODELS:
        for t in PRIMARY_TARGETS:
            ru, fu = cell(untuned, m, t, REF), cell(untuned, m, t, FS_P)
            tuned = m in models.TUNABLE
            ft = cell(tuned_fd, m, t) if tuned else np.nan
            rt = cell(tuned_r, m, t) if tuned else np.nan
            rows.append({"model": m, "target": t, "tuned_by_optuna": tuned,
                         "R_untuned": ru, "R_tuned": rt, "FD_untuned": fu, "FD_tuned": ft,
                         "features_gain_untuned": fu - ru, "features_gain_tuned": ft - rt,
                         "tuning_gain_R": rt - ru, "tuning_gain_FD": ft - fu,
                         "features_rel_untuned": float(rel_gain(ru, fu)), "features_rel_tuned": float(rel_gain(rt, ft)),
                         "tuning_rel_R": float(rel_gain(ru, rt)), "tuning_rel_FD": float(rel_gain(fu, ft)),
                         "both_gain": ft - ru, "both_rel": float(rel_gain(ru, ft))})
    return pd.DataFrame(rows)


def stage_factorial(dev: bool, log=print):
    d = out_dir(dev)
    untuned, tuned_fd = pd.read_csv(d / "untuned_table.csv"), pd.read_csv(d / "tuned_table.csv")
    df, F = load(dev)
    folds = cv.grouped_folds(df)
    fs_r = FAC["feature_set"]
    X = F[FE.feature_set(fs_r)]
    rows, oofs, params_used = [], [], {}
    for m in FAC["models"]:
        pbt = tuned_params_for(m, PRIMARY_TARGETS, dev, allow_missing=dev, feature_set=fs_r, study_set=fs_r)
        params_used[m] = {str(k): v for k, v in pbt.items()}
        t0 = time.time()
        oof = oof_for(m, pbt, df, X, PRIMARY_TARGETS, folds, "grouped")
        g, _ = grouped_rows(oof)
        oofs.append(oof.assign(model=m))
        rows += [{"model": m, "feature_set": fs_r, "tuned": True, "target": t, "n_features": X.shape[1], **g[t]}
                 for t in PRIMARY_TARGETS]
        log(f"  {m:5s} tuned on {fs_r}  skill " + "  ".join(f"{SHORT[t]} {g[t]['grouped_design_skill']:.3f}"
                                                         for t in PRIMARY_TARGETS) + f"   {time.time() - t0:6.0f} s")
    tuned_r = pd.DataFrame(rows)
    tuned_r.to_csv(d / "tuned_R_table.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(d / "oof_tuned_R_grouped.csv.gz", index=False)
    fac = factorial_table(untuned, tuned_fd, tuned_r)
    fac.to_csv(d / "factorial_table.csv", index=False)
    write_factorial_report(d, fac, dev)
    factorial_figure(d, fac)
    record_stage(d, "factorial", {"selection_effect": FAC["selection_effect"], "params": params_used}, dev)
    return fac


def write_factorial_report(d: Path, fac: pd.DataFrame, dev: bool):
    L = [f"# Features x tuning — 2 x 2 factorial (3T.3 run E){' — DEV RUN' if dev else ''}", "",
         "Planned before any 3T.3 run (3T3-D7, config `benchmark_3t3.factorial`). The 3-column grid of run A/C "
         "measures the feature gain before tuning and the tuning gain after the features, so the two are confounded "
         f"by order and by the skill ceiling. Adding 'tuned on {REF}' gives both orders. Same budgets, search spaces, "
         "sampler, objective and folds as run B. Reported only — no effect on the selection or the gate.", "",
         "**Relative gain** = share of the remaining error removed = (skill after − skill before) / (1 − skill before).", "",
         "## 1. Grouped-CV design skill — the four cells", "",
         f"| model | target | {REF} untuned | {REF} tuned | {FS_P} untuned | {FS_P} tuned |", "|---|---|---|---|---|---|"]
    for _, r in fac.iterrows():
        L.append(f"| {models.LABEL[r.model]} | {SHORT[r.target]} | {_f(r.R_untuned)} | {_f(r.R_tuned)} | "
                 f"{_f(r.FD_untuned)} | {_f(r.FD_tuned)} |")
    L += ["", "The GPR has no Optuna tuning (3T3-D4), so only its untuned cells exist.", "",
          "## 2. Feature effect, both orders", "",
          "| model | target | gain untuned | gain tuned | rel. untuned | rel. tuned |", "|---|---|---|---|---|---|"]
    for _, r in fac.iterrows():
        L.append(f"| {models.LABEL[r.model]} | {SHORT[r.target]} | {_f(r.features_gain_untuned)} | {_f(r.features_gain_tuned)} | "
                 f"{_f(100 * r.features_rel_untuned, 0)} % | {_f(100 * r.features_rel_tuned, 0)} % |")
    L += ["", "## 3. Tuning effect, both orders", "",
          f"| model | target | gain on {REF} | gain on {FS_P} | rel. on {REF} | rel. on {FS_P} |", "|---|---|---|---|---|---|"]
    for _, r in fac[fac.tuned_by_optuna].iterrows():
        L.append(f"| {models.LABEL[r.model]} | {SHORT[r.target]} | {_f(r.tuning_gain_R)} | {_f(r.tuning_gain_FD)} | "
                 f"{_f(100 * r.tuning_rel_R, 0)} % | {_f(100 * r.tuning_rel_FD, 0)} % |")
    tuned = fac[fac.tuned_by_optuna]
    L += ["", "## 4. Means over the 3 primary targets (models tuned by Optuna)", "",
          f"| model | features rel. (untuned → tuned order) | tuning rel. (on {REF} → on {FS_P}) | both together rel. |",
          "|---|---|---|---|"]
    for m, g in tuned.groupby("model", sort=False):
        L.append(f"| {models.LABEL[m]} | {_f(100 * g.features_rel_untuned.mean(), 0)} % → {_f(100 * g.features_rel_tuned.mean(), 0)} % | "
                 f"{_f(100 * g.tuning_rel_R.mean(), 0)} % → {_f(100 * g.tuning_rel_FD.mean(), 0)} % | {_f(100 * g.both_rel.mean(), 0)} % |")
    (d / "factorial_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def factorial_figure(d: Path, fac: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tuned = [m for m in models.MODELS if m in models.TUNABLE]
    fig, axes = plt.subplots(len(tuned), 3, figsize=(9.5, 2.1 * len(tuned)), squeeze=False)
    for i, m in enumerate(tuned):
        for j, t in enumerate(PRIMARY_TARGETS):
            ax = axes[i][j]
            _style(ax)
            r = fac[(fac.model == m) & (fac.target == t)].iloc[0]
            lo = np.nanmin([r.R_untuned, r.R_tuned, r.FD_untuned, r.FD_tuned])
            gap = 0.08 * (1 - lo + 0.15 * (1 - lo))          # min label separation (axis units)
            yr, yc = r.R_tuned, r.FD_tuned
            if np.isfinite(yr) and np.isfinite(yc) and abs(yc - yr) < gap:
                mid = (yr + yc) / 2
                yr, yc = (mid - gap / 2, mid + gap / 2) if r.FD_tuned >= r.R_tuned else (mid + gap / 2, mid - gap / 2)
            for cells, ls, mfc, lab, ylab in (((r.R_untuned, r.R_tuned), "--", "white", REF, yr),
                                              ((r.FD_untuned, r.FD_tuned), "-", COLORS[m], FS_P, yc)):
                ax.plot([0, 1], cells, ls, color=COLORS[m], lw=2)
                ax.plot([0, 1], cells, MARKERS[m], color=COLORS[m], mfc=mfc, mec=COLORS[m], mew=1.5, ms=7)
                ax.text(1.06, ylab, lab, fontsize=7.5, va="center", color="#3a3a36")
            ax.set_xticks([0, 1], ["untuned", "tuned"], fontsize=7.5)
            ax.set_xlim(-0.2, 1.35)
            ax.set_ylim(lo - 0.15 * (1 - lo), 1.0)
            if i == 0:
                ax.set_title(SHORT[t], fontsize=10, loc="left", color="#22221f")
            if j == 0:
                ax.set_ylabel(models.LABEL[m].replace(" (MLP)", ""), fontsize=8.5, color="#3a3a36")
    fig.text(0.01, 0.5, "Grouped-CV design skill", rotation=90, va="center", fontsize=8.5, color="#3a3a36")
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(d / f"factorial.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ── report and figures ──────────────────────────────────────────────────────────────────────

def _f(x, d=3):
    try:
        return "—" if x is None or not np.isfinite(float(x)) else f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def write_report(d: Path, untuned, tuned, sec, result):
    P = PRIMARY_TARGETS
    L = [f"# Model benchmark (3T.3){' — DEV RUN, not official' if not result['official'] else ''}", "",
         f"Built {result['created_utc'][:19]} UTC, dataset sha256 `{result['dataset_sha256_training'][:12]}…`, "
         f"config MD5 `{result['config_md5'][:8]}…`. Grouped CV = the 2T.7 folds (seed 42); design skill = share of "
         "the differences between designs within a station that the model explains. Primary targets on "
         f"{FS_P}, secondary on {FS_S} (3T3-D1). Training split only.", "",
         "## 1. RQ1 grid — grouped-CV design skill (higher is better)", "",
         "| model | " + " | ".join(f"{SHORT[t]} {REF} untuned | {SHORT[t]} {FS_P} untuned | {SHORT[t]} tuned" for t in P) + " |",
         "|---|" + "---|" * (3 * len(P))]
    for m in models.MODELS:
        vals = []
        for t in P:
            for fs in (REF, FS_P):
                s = untuned[(untuned.model == m) & (untuned.feature_set == fs) & (untuned.target == t)] if not untuned.empty else untuned
                vals.append(_f(s["grouped_design_skill"].iloc[0]) if len(s) else "—")
            s = tuned[(tuned.model == m) & (tuned.target == t)]
            vals.append(_f(s["grouped_design_skill"].iloc[0]) if len(s) else "—")
        L.append(f"| {models.LABEL[m]} | " + " | ".join(vals) + " |")
    L += ["", "The GPR is not tuned by Optuna (3T3-D4): its 'tuned' column is the maximum-likelihood fit.", ""]

    def block(title, col, d_=3, table=tuned, targets=P, note=None):
        out = [f"## {title}", "", "| model | " + " | ".join(SHORT[t] for t in targets) + " |", "|---|" + "---|" * len(targets)]
        for m in table["model"].unique():
            vals = []
            for t in targets:
                s = table[(table.model == m) & (table.target == t)]
                vals.append(_f(s[col].iloc[0], d_) if len(s) and col in s else "—")
            out.append(f"| {models.LABEL[m]} | " + " | ".join(vals) + " |")
        return out + ([note] if note else []) + [""]

    L += block("2. Tuned — cooler stations: lowest within-station R² (gate S1c mark 0.80)", "grouped_cool_within_r2_min",
               note=f"Cooler stations = EEBC mixed + upland zones: {', '.join(COOL_STATIONS)}.")
    L += block("3. Tuned — cooler stations: design skill", "grouped_cool_design_skill")
    L += block("4. Tuned — pooled R² (reported, no mark)", "grouped_r2")
    L += block("5. Tuned — MAE (kWh/m² or W/m²)", "grouped_mae", 2)
    L += block("6. Tuned — RMSE", "grouped_rmse", 2)
    L += block("7. Tuned — CV(RMSE)", "grouped_cv_rmse", 3)
    L += block("8. Tuned — within-station ranking (median Spearman ρ)", "grouped_spearman_median")
    L += block("9. Tuned — top-10 % hit rate", "grouped_top_hit_mean")
    L += block("10. Fresh-fold check — design skill on GroupKFold seed 7", "fresh_design_skill")
    L += block("10b. Tuning optimism = skill(seed 42) − skill(seed 7)", "optimism_skill", 4,
               note="Positive = the seed-42 number is flattered by tuning on those folds; a few thousandths is normal.")
    L += block("11. Unseen station (LOCO, 9 interpolation stations) — MAPE % (used by M10 for primary targets)",
               "loco_mape_pct", 1)
    L += block("11b. LOCO median |station bias| % (M7 limit 10 % for cooling and EUI, judged in 3T.4)",
               "loco_median_abs_bias_pct", 1)
    L += block("11c. LOCO bias-removed R² (ranking at an unseen station)", "loco_bias_removed_r2")
    L += block(f"11d. Extrapolation: {', '.join(EXTRAPOLATION_STATIONS)} left out — MAPE % (reported only, 3T1-D4)",
               "loco_ext_mape_pct", 1)
    L += block("12. Training time — mean fit seconds per fold", "grouped_fit_s_per_fold", 1,
               note="MLP: one fit trains all 9 targets, so its time is the whole network's.")
    if result.get("transfer_check"):
        L += ["## 13. Transfer check — mean untuned skill over the 3 primary targets", "",
              f"| model | {FS_P} | {REF} | triggered |", "|---|---|---|---|"]
        for m, r in result["transfer_check"].items():
            L.append(f"| {models.LABEL[m]} | {_f(r[FS_P], 4)} | {_f(r[REF], 4)} | {'YES' if r['triggered'] else 'no'} |")
        L.append("")
    if not sec.empty:
        L += block(f"14. Secondary targets on {FS_S} — design skill (LightGBM + best other family)", "grouped_design_skill",
                   table=sec, targets=SECONDARY_TARGETS)
    L += ["## 15. Selection (M10, pre-registered) and CV-stage gate", "",
          "| target | selected | inputs | status | rule | gate (CV stage) |", "|---|---|---|---|---|---|"]
    for t, r in result["selection"].items():
        g = result["gate_cv_stage"][t]
        checks = "; ".join(f"{k} {v['result']} ({', '.join(f'{kk} {_f(vv)}' for kk, vv in v.items() if kk not in ('result', 'worst_station'))})"
                           for k, v in g.items())
        L.append(f"| {SHORT[t]} | {models.LABEL[r['model']]} | {r['feature_set']} | {r['status']} | {r['rule']} | {checks} |")
    m7 = result["m7_preview"]
    L += ["", f"**M7 preview** (decided in 3T.4 on the final picks): median |station bias| "
          + ", ".join(f"{SHORT[t]} {_f(v, 1)} %" for t, v in m7["values"].items())
          + f" vs limit {m7['limit_pct']} % → {'would trigger' if m7['would_trigger'] else 'within the limit'}.", "",
          "Primary picks are provisional until 3T.4 adds target forms and judges M7. The binding gate (S1–S8) is "
          "evaluated in 3T.7 on the holdout."]
    (d / "benchmark_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def station_heat_order() -> list[str]:
    """Training stations from hottest to coolest (AC-hour degree-hours above 25 °C, dataset column ac_cool_dh25)."""
    df, _ = cv.load_training()
    return df.groupby("climate_key")["ac_cool_dh25"].mean().sort_values(ascending=False).index.astype(str).tolist()


def figures(d: Path, untuned, tuned, sel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # RQ1 grid: per target, skill for each model in three columns (R untuned, F-D untuned, tuned)
    cols = [f"{REF}\nuntuned", f"{FS_P}\nuntuned", f"{FS_P}\ntuned"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for j, t in enumerate(PRIMARY_TARGETS):
        ax = axes[j]
        _style(ax)
        for k, m in enumerate(models.MODELS):
            vals = []
            for fs in (REF, FS_P):
                s = untuned[(untuned.model == m) & (untuned.feature_set == fs) & (untuned.target == t)] if not untuned.empty else untuned
                vals.append(float(s["grouped_design_skill"].iloc[0]) if len(s) else np.nan)
            s = tuned[(tuned.model == m) & (tuned.target == t)]
            vals.append(float(s["grouped_design_skill"].iloc[0]) if len(s) else np.nan)
            x = np.arange(3) + (k - 2) * 0.09
            ax.plot(x, vals, "-", color=COLORS[m], lw=2, alpha=0.9)
            ax.plot(x, vals, MARKERS[m], color=COLORS[m], ms=8, mec="white", mew=1.5,
                    label=models.LABEL[m] if j == 0 else None)
        ax.axhline(SEL["primary_skill_min"], color="#8a8a85", lw=0.8, ls="--")
        ax.text(-0.36, SEL["primary_skill_min"] + 0.005, "S1 mark 0.90", fontsize=7, color="#55554f", va="bottom", ha="left")
        ax.set_xticks(range(3), cols, fontsize=7.5)
        ax.set_xlim(-0.4, 2.4)
        ax.set_title(SHORT[t], fontsize=10, loc="left", color="#22221f")
    axes[0].set_ylabel("Grouped-CV design skill", fontsize=8.5, color="#3a3a36")
    fig.legend(loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    save(fig, "rq1_grid")

    # fresh-fold optimism
    if "optimism_skill" in tuned:
        fig, ax = plt.subplots(figsize=(7.5, 2.8))
        _style(ax)
        w = 0.16
        for k, m in enumerate(models.MODELS):
            v = [float(tuned[(tuned.model == m) & (tuned.target == t)]["optimism_skill"].iloc[0]) for t in PRIMARY_TARGETS]
            ax.bar(np.arange(3) + (k - 2) * w, v, width=w - 0.02, color=COLORS[m], label=models.LABEL[m],
                   edgecolor="white", linewidth=1)
        ax.axhline(0, color="#8a8a85", lw=0.8)
        ax.set_xticks(range(3), [SHORT[t] for t in PRIMARY_TARGETS], fontsize=8)
        ax.set_ylabel("skill(seed 42) − skill(seed 7)", fontsize=8, color="#3a3a36")
        ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        save(fig, "fresh_fold_optimism")

    # unseen-station bias per station (hottest -> coolest), one panel per primary target
    path = d / "tuned_per_station.csv"
    if path.exists():
        ps = pd.read_csv(path)
        ps = ps[ps["scheme"] == "loco"]
        if not ps.empty:
            heat = station_heat_order()
            order = [s for s in heat if s in set(ps["climate_key"])]
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
            for j, t in enumerate(PRIMARY_TARGETS):
                ax = axes[j]
                _style(ax)
                for k, m in enumerate(models.MODELS):
                    g = ps[(ps.model == m) & (ps.target == t)].set_index("climate_key").reindex(order)
                    x = np.arange(len(order)) + (k - 2) * 0.12
                    ax.plot(x, g["bias_pct"], MARKERS[m], color=COLORS[m], ms=6, mec="white", mew=1,
                            label=models.LABEL[m] if j == 0 else None)
                lim = CONFIG["m7_trigger"]["loco_median_abs_bias_pct"]
                ax.axhline(0, color="#8a8a85", lw=0.8)
                for s in (lim, -lim):
                    ax.axhline(s, color="#8a8a85", lw=0.6, ls="--")
                for k_, o in enumerate(order):                    # extrapolation fold (Nuwara Eliya), reported apart
                    if o in EXTRAPOLATION_STATIONS:
                        ax.axvspan(k_ - 0.45, k_ + 0.45, color="#f1f0ea", zorder=0)
                ax.set_xticks(range(len(order)), [o.replace("_", " ").title() for o in order], rotation=45, ha="right", fontsize=7)
                ax.set_xlabel("left-out station, hottest → coolest (shaded: extrapolation)", fontsize=7.5, color="#3a3a36")
                ax.set_title(SHORT[t], fontsize=10, loc="left", color="#22221f")
                if j == 0:
                    ax.set_ylabel("Bias at the left-out station, %", fontsize=8.5, color="#3a3a36")
            fig.legend(loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.1))
            save(fig, "loco_bias_by_station")

    # parity: selected model and best other family per primary target
    path = d / "oof_tuned_grouped.csv.gz"
    if not path.exists():
        return
    oof = pd.read_csv(path)
    other = best_other(tuned)
    for t in PRIMARY_TARGETS:
        chosen = sel[t]["model"]
        show = [chosen] + [m for m in (other, "lgbm") if m != chosen][:1]
        fig, axes = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.3), squeeze=False)
        for i, m in enumerate(show):
            ax = axes[0][i]
            _style(ax)
            ax.grid(axis="x", color="#e4e3dd", linewidth=0.6)
            g = oof[(oof.model == m) & (oof.target == t)]
            lo, hi = float(min(g.y.min(), g.yhat.min())), float(max(g.y.max(), g.yhat.max()))
            ax.plot([lo, hi], [lo, hi], color="#8a8a85", lw=0.8)
            ax.scatter(g.y, g.yhat, s=5, color=COLORS[m], alpha=0.35, linewidths=0)
            r = tuned[(tuned.model == m) & (tuned.target == t)].iloc[0]
            ax.set_title(f"{models.LABEL[m]}{' (selected)' if m == chosen else ''}", fontsize=9, loc="left", color="#22221f")
            ax.text(0.03, 0.95, f"design skill {r.grouped_design_skill:.3f}\npooled R² {r.grouped_r2:.3f}",
                    transform=ax.transAxes, fontsize=7.5, va="top", color="#3a3a36")
            ax.set_xlabel(f"EnergyPlus {SHORT[t]}", fontsize=8, color="#3a3a36")
            if i == 0:
                ax.set_ylabel(f"Surrogate {SHORT[t]}", fontsize=8, color="#3a3a36")
        save(fig, f"parity_{t}")


# ── main ────────────────────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3T.3 model benchmark")
    ap.add_argument("--stage", required=True,
                    choices=["probe", "untuned", "transfer", "tuned", "secondary", "factorial", "select"])
    ap.add_argument("--model", choices=list(CFG["transfer_check"]["models"]), help="for --stage transfer")
    ap.add_argument("--gpr-top-k", type=int, default=None,
                    help="optional check; official stages read the GPR inputs from timing_probe.json (3T3-D4)")
    ap.add_argument("--dev", action="store_true", help="25 %% of designs, small models; writes outputs/benchmark_dev")
    a = ap.parse_args(argv)
    if a.gpr_top_k not in (None, CFG["gpr_fallback"]["top_k"]):
        ap.error(f"--gpr-top-k must be {CFG['gpr_fallback']['top_k']} (frozen in config)")
    log = lambda s: print(s, flush=True)                 # noqa: E731
    t0 = time.time()
    print(f"Benchmark stage '{a.stage}'{'  [DEV]' if a.dev else ''}", flush=True)
    if a.stage == "probe":
        stage_probe(a.dev, log)
    elif a.stage == "factorial":
        stage_factorial(a.dev, log)
    elif a.stage == "select":
        stage_select(a.dev, log)
    else:
        k = resolve_gpr_top_k(a.dev, a.gpr_top_k)
        print(f"GPR inputs: {'top ' + str(k) + ' + the 4 climate indices (3T3-D4 fallback)' if k else 'all columns'}"
              f"{' [dev]' if a.dev else ''}", flush=True)
        if a.stage == "untuned":
            stage_untuned(a.dev, k, log)
        elif a.stage == "transfer":
            if not a.model:
                ap.error("--stage transfer needs --model")
            stage_transfer(a.model, a.dev, k, log)
        elif a.stage == "tuned":
            stage_tuned(a.dev, k, log)
        else:
            stage_secondary(a.dev, k, log)
    print(f"{'DEV' if a.dev else 'OFFICIAL'} stage '{a.stage}' done in {time.time() - t0:.0f} s -> "
          f"{out_dir(a.dev).relative_to(OUT.parent.parent)}/", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
