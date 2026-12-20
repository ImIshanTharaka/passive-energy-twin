#!/usr/bin/env python3
"""
learning_curve.py - 3T.5b: learning curve of the deployed models
(claude/Phase3T.5b_Execution_Plan.md Rev 1.0, decisions 3T5b-D1...D6; config block `learning_curve_3t5b`).

Question: would the deployed models get noticeably better with more simulations? The models are refitted
on 25 / 50 / 75 / 100 % of the training designs inside every training fold and scored on the full test
fold. If the 75 -> 100 % step adds almost nothing, 4,000 runs are enough (pre-registered rule, plan §3).

Models (3T5b-D1): the 3T.3 tuned 9-output network on F-D (total cooling, EUI, lighting kept) and the 3T.3
tuned XGBoost on F-D (peak cooling). Settings, seeds and early stopping unchanged; nothing is re-tuned.

Subsampling (3T5b-D3): whole designs, never single rows. A design seen at more than one station (an
anchor design) is kept or dropped at all its stations together; station-specific designs keep the same
share at every station, so only the amount of data changes, not the climate mix. The test fold is never
touched. Seeds 101-103 for the smaller sizes (3T5b-D4); 100 % = the 3T.3 fit, re-computed and checked
against the saved out-of-fold predictions (STOP if it differs).

Schemes: grouped 5-fold CV by design (gated) and leave-one-station-out (3T5b-D5, reported only:
median |station bias| over the 9 interpolation stations, Nuwara Eliya on its own line).

    from surrogate import learning_curve as LC
    keep = LC.subsample_designs(df, fold.train, 0.5, seed=101, salt=0)   # row positions kept
    LC.decide(summary)                                                    # ENOUGH / ENOUGH_WITH_NOTE / MORE_DATA

CLI (training split only, resumable: one file per scheme x size x draw in outputs/learning_curve/oof/):
    ./venv/bin/python surrogate/learning_curve.py --stage smoke    # 25 %, 1 draw, 1 fold per scheme (~1 min)
    ./venv/bin/python surrogate/learning_curve.py --stage run      # all sizes, draws, both schemes (~25 min)
    ./venv/bin/python surrogate/learning_curve.py --stage report   # results.csv, summary.md, figures
    ./venv/bin/python surrogate/learning_curve.py --stage all      # run + report
    add --dev for a code check on 25 % of designs with tiny models (outputs/learning_curve_dev/, not meaningful)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eda import eda_lib as L
from surrogate import features as FE
from surrogate import metrics as M
from surrogate.config import ALL_TARGETS, CONFIG, DATASET_SHA256, EXTRAPOLATION_STATIONS
from surrogate.paths import OUT

# ── settings: config.yaml block learning_curve_3t5b (appended 20 Dec 2026, before any run) ─────────

CFG = CONFIG["learning_curve_3t5b"]
NET = dict(CFG["models"]["network"])
PEAK = dict(CFG["models"]["peak"])
FRACTIONS: list[float] = [float(f) for f in CFG["fractions"]]
DRAWS: list[int] = [int(s) for s in CFG["draws"]]
LOCO_DRAWS: list[int] = [int(s) for s in CFG["loco"]["draws"]]
RULE = dict(CFG["rule"])
RULE_TARGETS: list[str] = list(RULE["targets"])
REPRO = dict(CFG["reproduce_full"])
TARGETS: list[str] = list(NET["targets"]) + list(PEAK["targets"])   # cooling, EUI, lighting, peak
FULL = 1.0
FULL_DRAW = 0                                            # label of the single 100 % fit

ENOUGH, NOTE, MORE = "ENOUGH", "ENOUGH_WITH_NOTE", "MORE_DATA"
SHORT = {"cooling_total_kwh_m2": "Total cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak cooling",
         "lighting_kwh_m2": "Lighting"}

if FRACTIONS[-1] != FULL or sorted(FRACTIONS) != FRACTIONS or not all(0 < f <= 1 for f in FRACTIONS):
    raise RuntimeError(f"fractions must be increasing in (0, 1] and end at 1.0: {FRACTIONS}")
if list(RULE["compare"]) != [0.75, 1.0] or any(f not in FRACTIONS for f in RULE["compare"]):
    raise RuntimeError(f"rule.compare {RULE['compare']} must be [0.75, 1.0] and in fractions")
if set(TARGETS) - set(ALL_TARGETS) or set(RULE_TARGETS) - set(TARGETS):
    raise RuntimeError("learning_curve_3t5b targets are not dataset targets / deployed targets")
if NET["model"] != "mlp" or NET["study"] != "mlp__all" or PEAK["model"] != "xgb":
    raise RuntimeError("learning_curve_3t5b.models must be the deployed set (mlp__all network + XGBoost)")


# ════════════════════════════════════════════════════════════════════════════════════════════
# Subsampling (3T5b-D3)
# ════════════════════════════════════════════════════════════════════════════════════════════

def _n_keep(n: int, frac: float) -> int:
    """Designs kept out of n: nearest integer, at least 1 when n > 0 (round half up, not banker's)."""
    if n == 0:
        return 0
    return max(1, min(n, int(np.floor(frac * n + 0.5))))


def subsample_designs(df: pd.DataFrame, train: np.ndarray, frac: float, seed: int, salt: int = 0) -> np.ndarray:
    """Row positions (subset of `train`, sorted) of the designs kept at share `frac`.

    Within the training rows: anchor designs (seen at more than one station) are drawn as whole designs;
    station-specific designs are drawn station by station with the same share. frac = 1 returns `train`
    unchanged (same array order, so the 100 % fit is the 3T.3 fit). `salt` separates folds so every fold
    gets its own draw for the same seed.
    """
    L.require_training(df)
    if not 0 < frac <= 1:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    train = np.asarray(train)
    if frac == FULL:
        return train
    sub = df.iloc[train]
    design = sub["design_id"].astype(str).to_numpy()
    climate = sub["climate_key"].astype(str).to_numpy()
    n_sta = pd.Series(climate).groupby(design).nunique()
    anchors = np.sort(n_sta.index[n_sta > 1].to_numpy())
    rng = np.random.default_rng([int(seed), int(salt), int(round(frac * 1000))])
    keep = set(rng.choice(anchors, _n_keep(len(anchors), frac), replace=False)) if len(anchors) else set()
    single = pd.DataFrame({"design": design, "climate": climate}).drop_duplicates("design")
    single = single[~single["design"].isin(set(anchors))]
    for _, g in single.groupby("climate", sort=True):
        ids = np.sort(g["design"].to_numpy())
        keep |= set(rng.choice(ids, _n_keep(len(ids), frac), replace=False))
    mask = np.isin(design, np.array(sorted(keep), dtype=object))
    return np.sort(train[mask])


def subsample_folds(df: pd.DataFrame, folds: list, frac: float, seed: int) -> list:
    """Same folds with each training part shrunk to `frac` of its designs; test parts unchanged."""
    from surrogate.cv import Fold
    return [Fold(f.name, subsample_designs(df, f.train, frac, seed, salt=k), f.test) for k, f in enumerate(folds)]


# ════════════════════════════════════════════════════════════════════════════════════════════
# Runs
# ════════════════════════════════════════════════════════════════════════════════════════════

def out_dir(dev: bool, smoke: bool = False) -> Path:
    d = OUT / ("learning_curve_dev" if dev else "learning_curve_smoke" if smoke else "learning_curve")
    (d / "oof").mkdir(parents=True, exist_ok=True)
    return d


def oof_path(d: Path, scheme: str, frac: float, draw: int) -> Path:
    return d / "oof" / f"oof_{scheme}_f{int(round(frac * 100)):03d}_d{draw}.csv.gz"


def plan(dev: bool = False) -> list[tuple[str, float, int]]:
    """(scheme, frac, draw) cells of the official run, grouped first."""
    cells = []
    for scheme, draws in (("grouped", DRAWS), ("loco", LOCO_DRAWS)):
        for f in FRACTIONS:
            for s in ([FULL_DRAW] if f == FULL else draws):
                cells.append((scheme, f, s))
    return cells


def load_inputs(dev: bool):
    from surrogate import benchmark as B
    df, F = B.load(dev)
    fs = NET["feature_set"]
    if PEAK["feature_set"] != fs:
        raise RuntimeError("both deployed models use the same feature set (F-D)")
    return df, F[FE.feature_set(fs)]


def model_params(dev: bool) -> tuple[dict, dict]:
    from surrogate import benchmark as B
    from surrogate.config import PRIMARY_TARGETS
    net = B.tuned_params_for("mlp", PRIMARY_TARGETS, dev, allow_missing=dev, feature_set=NET["feature_set"])
    peak = B.tuned_params_for("xgb", PEAK["targets"], dev, allow_missing=dev, feature_set=PEAK["feature_set"])
    if dev:
        net = {k: B.dev_params("mlp", v, True) for k, v in net.items()}
        peak = {k: B.dev_params("xgb", v, True) for k, v in peak.items()}
    return net, peak


def run_cell(df, X, folds, net, peak, scheme: str, frac: float, draw: int) -> pd.DataFrame:
    """Out-of-fold predictions of both deployed models for one (scheme, size, draw)."""
    from surrogate import benchmark as B
    sub = subsample_folds(df, folds, frac, draw if frac < FULL else 0)
    parts = [B.oof_for("mlp", net, df, X, list(NET["targets"]), sub, scheme).assign(model="mlp"),
             B.oof_for("xgb", peak, df, X, list(PEAK["targets"]), sub, scheme).assign(model="xgb")]
    oof = pd.concat(parts, ignore_index=True)
    n_train = {f.name: len(f.train) for f in sub}
    n_design = {f.name: df.iloc[f.train]["design_id"].nunique() for f in sub}
    return oof.assign(feature_set=NET["feature_set"], frac=frac, draw=draw,
                      n_train_rows=oof["fold"].map(n_train), n_train_designs=oof["fold"].map(n_design))


def _saved_full(scheme: str) -> pd.DataFrame:
    """The saved 100 % out-of-fold predictions of the deployed models (3T.3 benchmark + 3T.5 r1 for lighting)."""
    parts = []
    b = pd.read_csv(OUT / "benchmark" / f"oof_selected_{scheme}.csv.gz")
    for t in REPRO[scheme]["benchmark"]:
        m = NET["model"] if t in NET["targets"] else PEAK["model"]
        parts.append(b[(b.target == t) & (b.model == m) & (b.feature_set == NET["feature_set"])])
    r = pd.read_csv(OUT / "uncertainty" / f"oof_r1_{scheme}.csv.gz")
    for t in REPRO[scheme]["r1"]:
        parts.append(r[(r.target == t) & (r.model == "mlp") & (r.feature_set == NET["feature_set"])])
    return pd.concat(parts, ignore_index=True)


def reproduction(oof: pd.DataFrame, scheme: str) -> dict:
    from surrogate.uncertainty import reproduction_check
    targets = list(REPRO[scheme]["benchmark"]) + list(REPRO[scheme]["r1"])
    return reproduction_check(oof, _saved_full(scheme), targets, float(REPRO["rtol"]))


def record(d: Path, key: str, info: dict, dev: bool):
    from surrogate import benchmark as B
    path = d / "learning_curve_result.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cells": {}}
    data["cells"][key] = {"official": not dev, "created_utc": datetime.now(timezone.utc).isoformat(),
                          "dataset_sha256_training": DATASET_SHA256["training"], "config_md5": B.config_md5(),
                          "environment": B.environment(), **info}
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def stage_run(dev: bool, smoke: bool = False, force: bool = False, log=print) -> Path:
    from surrogate import cv
    d = out_dir(dev, smoke)
    df, X = load_inputs(dev)
    net, peak = model_params(dev)
    all_folds = {"grouped": cv.grouped_folds(df), "loco": cv.loco_folds(df)}
    cells = [("grouped", 0.25, DRAWS[0]), ("loco", 0.25, LOCO_DRAWS[0])] if smoke else plan(dev)
    log(f"  {len(cells)} cells, {len(df)} training rows, {X.shape[1]} inputs -> {d}")
    for i, (scheme, frac, draw) in enumerate(cells, 1):
        path = oof_path(d, scheme, frac, draw)
        if path.exists() and not force:
            log(f"  [{i:2d}/{len(cells)}] {scheme:7s} {frac:4.0%} draw {draw}: done earlier, skipped")
            continue
        folds = all_folds[scheme][:1] if smoke else all_folds[scheme]
        t0 = time.time()
        oof = run_cell(df, X, folds, net, peak, scheme, frac, draw)
        info = {"scheme": scheme, "frac": frac, "draw": draw, "seconds": round(time.time() - t0, 1),
                "folds": [f.name for f in folds], "smoke": smoke,
                "train_rows_per_fold": oof.groupby("fold")["n_train_rows"].first().to_dict()}
        if frac == FULL and not dev and not smoke:
            rep = reproduction(oof, scheme)
            info["reproduction"] = rep
            bad = [t for t, r in rep.items() if not r["ok"]]
            for t, r in rep.items():
                log(f"     100 % reproduces saved {t}: {'yes' if r['ok'] else 'NO'}  {r}")
            if bad:
                record(d, path.stem, info, dev)
                raise SystemExit(f"100 % {scheme} does not reproduce the saved predictions for {bad}: STOP and "
                                 "report (the models would not be the deployed ones). Nothing saved for this cell.")
        oof.to_csv(path, index=False)
        record(d, path.stem, info, dev)
        log(f"  [{i:2d}/{len(cells)}] {scheme:7s} {frac:4.0%} draw {draw}: {info['seconds']:6.0f} s, "
            f"{int(np.mean(list(info['train_rows_per_fold'].values())))} training rows per fold")
    return d


# ════════════════════════════════════════════════════════════════════════════════════════════
# Scoring and the decision rule (3T5b-D6)
# ════════════════════════════════════════════════════════════════════════════════════════════

def score_cell(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per target: design skill (grouped) or median |station bias| (LOCO)."""
    scheme = str(oof["scheme"].iloc[0])
    base = {"scheme": scheme, "frac": float(oof["frac"].iloc[0]), "draw": int(oof["draw"].iloc[0]),
            "n_train_rows": float(oof.groupby("fold")["n_train_rows"].first().mean())}
    rows = []
    if scheme == "grouped":
        summ, _ = M.summarise(oof.drop(columns=["model"]))
        for _, r in summ.iterrows():
            rows.append({**base, "target": r["target"], "design_skill": float(r["design_skill"]),
                         "r2": float(r["r2"]), "cv_rmse": float(r["cv_rmse"]),
                         "within_r2_min": float(r["within_r2_min"])})
    else:
        summ, _ = M.loco_summary(oof.drop(columns=["model"]))
        for t, g in summ.groupby("target"):
            row = {**base, "target": t}
            for _, r in g.iterrows():
                pre = "loco" if r["subset"] == M.INTERPOLATION else "loco_ext"
                row[f"{pre}_median_abs_bias_pct"] = float(r["median_abs_bias_pct"])
                row[f"{pre}_mape_pct"] = float(r["mape_pct"])
            rows.append(row)
    return pd.DataFrame(rows)


def results(d: Path) -> pd.DataFrame:
    files = sorted((d / "oof").glob("oof_*.csv.gz"))
    if not files:
        raise SystemExit(f"no results in {d / 'oof'}: run --stage run first")
    return pd.concat([score_cell(pd.read_csv(p)) for p in files], ignore_index=True)


def summary_table(res: pd.DataFrame, scheme: str, value: str) -> pd.DataFrame:
    """Mean, min, max over draws per target and size."""
    g = res[res["scheme"] == scheme].groupby(["target", "frac"])
    out = g[value].agg(["mean", "min", "max", "count"]).reset_index()
    out["spread"] = out["max"] - out["min"]
    out["n_train_rows"] = g["n_train_rows"].mean().to_numpy()
    return out


def decide(grouped: pd.DataFrame) -> dict:
    """Plan §3 on the grouped design-skill summary (columns target, frac, mean, spread).

    gain = mean skill at 1.00 - mean at 0.75 per rule target.
      every gain < enough_below                            -> ENOUGH
      any gain >= more_data_at AND gain > spread at 0.75   -> MORE_DATA
      otherwise                                            -> ENOUGH_WITH_NOTE
    (A gain >= more_data_at that is not larger than the 0.75 draw spread is chance-level -> note.)
    """
    lo, hi = (float(x) for x in RULE["compare"])
    per = {}
    for t in RULE_TARGETS:
        g = grouped[grouped["target"] == t].set_index("frac")
        if lo not in g.index or hi not in g.index:
            raise ValueError(f"decide: {t} has no result at {lo} and {hi}")
        gain = float(g.loc[hi, "mean"] - g.loc[lo, "mean"])
        spread = float(g.loc[lo, "spread"])
        per[t] = {"gain": gain, "spread_075": spread,
                  "more": gain >= float(RULE["more_data_at"]) and gain > spread,
                  "note": gain >= float(RULE["enough_below"])}
    if any(v["more"] for v in per.values()):
        outcome = MORE
    elif any(v["note"] for v in per.values()):
        outcome = NOTE
    else:
        outcome = ENOUGH
    return {"outcome": outcome, "targets": per}


def write_summary(d: Path, res: pd.DataFrame, dec: dict) -> Path:
    g = summary_table(res, "grouped", "design_skill")
    lo = summary_table(res, "loco", "loco_median_abs_bias_pct") if (res["scheme"] == "loco").any() else None
    ext = summary_table(res, "loco", "loco_ext_median_abs_bias_pct") if lo is not None else None
    lines = ["# Learning curve of the deployed models (3T.5b)", "",
             f"Written {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from {d.name}/oof. "
             "Training split only; holdout untouched.", "",
             f"## Decision: **{dec['outcome']}**", "",
             "| Target | Skill at 75 % (mean) | Skill at 100 % | Gain | Spread of 75 % draws |",
             "|---|---|---|---|---|"]
    for t, v in dec["targets"].items():
        gt = g[g.target == t].set_index("frac")
        lines.append(f"| {SHORT[t]} | {gt.loc[0.75, 'mean']:.4f} | {gt.loc[1.0, 'mean']:.4f} | "
                     f"{v['gain']:+.4f} | {v['spread_075']:.4f} |")
    lines += ["", f"Rule (plan §3): ENOUGH if every gain < {RULE['enough_below']}; MORE_DATA if any gain >= "
              f"{RULE['more_data_at']} and larger than the 75 % draw spread; otherwise ENOUGH_WITH_NOTE.", "",
              "## Design skill (grouped 5-fold CV by design): mean [min-max] over draws", ""]
    fr = sorted(g["frac"].unique())
    lines += ["| Target | " + " | ".join(f"{f:.0%} (~{int(g[g.frac == f].n_train_rows.mean())} runs)" for f in fr) + " |",
              "|---|" + "---|" * len(fr)]
    for t in TARGETS:
        cells = []
        for f in fr:
            r = g[(g.target == t) & (g.frac == f)].iloc[0]
            cells.append(f"{r['mean']:.4f}" + (f" [{r['min']:.4f}-{r['max']:.4f}]" if r["count"] > 1 else ""))
        lines.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
    if lo is not None:
        lines += ["", "## New-site check (leave one station out, reported only)", "",
                  "Median |station bias| % over the 9 interpolation stations; Nuwara Eliya (beyond the tested "
                  "climates) in brackets.", "",
                  "| Target | " + " | ".join(f"{f:.0%}" for f in fr) + " |", "|---|" + "---|" * len(fr)]
        for t in TARGETS:
            cells = []
            for f in fr:
                a = lo[(lo.target == t) & (lo.frac == f)]
                b = ext[(ext.target == t) & (ext.frac == f)]
                cells.append(f"{a['mean'].iloc[0]:.2f} ({b['mean'].iloc[0]:.1f})" if len(a) else "-")
            lines.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
    p = d / "summary.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def stage_report(dev: bool, smoke: bool = False, log=print) -> dict:
    d = out_dir(dev, smoke)
    res = results(d)
    res.to_csv(d / "results.csv", index=False)
    log(f"  wrote results.csv ({len(res)} rows)")
    if smoke:
        log(res.to_string(index=False))
        return {}
    g = summary_table(res, "grouped", "design_skill")
    dec = decide(g)
    (d / "decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    log(f"  wrote {write_summary(d, res, dec).name}")
    from surrogate import learning_curve_figures as LF
    for p in LF.make_all(d, res):
        log(f"  wrote {p.name}")
    log(f"  DECISION: {dec['outcome']}  " + "  ".join(f"{SHORT[t]} gain {v['gain']:+.4f}"
                                                     for t, v in dec["targets"].items()))
    return dec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=["smoke", "run", "report", "all"])
    ap.add_argument("--dev", action="store_true", help="25 %% of designs, tiny models; numbers not meaningful")
    ap.add_argument("--force", action="store_true", help="recompute cells that already have a result file")
    a = ap.parse_args(argv)
    t0 = time.time()
    print(f"[3T.5b] stage {a.stage}{' (DEV)' if a.dev else ''}", flush=True)
    if a.stage == "smoke":
        stage_run(a.dev, smoke=True, force=True)
        stage_report(a.dev, smoke=True)
    if a.stage in ("run", "all"):
        stage_run(a.dev, force=a.force)
    if a.stage in ("report", "all"):
        stage_report(a.dev)
    print(f"  done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
