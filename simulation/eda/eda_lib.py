"""
eda_lib.py - Computation library for Sub-task 2T.7 Parts B-C (Study 2 EDA, baseline model, dataset gate G-D).

Pure functions only: no figures, no file writes. run_eda.py (CLI) calls these; test_eda.py checks them.
Plan: claude/Phase2T.7_Execution_Plan.md §4-§5 (decisions 2T7-D1...D6; E1-E7 carried over from Study 1, 2.8).

Sections
    B  coverage       coverage_uniformity, input_correlation
    C  relations      input_target_spearman (descriptive; judged directions are 2T.6 check D, 2T7-D4)
    D  signal         climate_baseline, design_skill, regression_metrics, cv_grouped, cv_random,
                      evaluate_predictions
    E  SHAP           fit_full, shap_values, shap_grouped, shap_importance, shap_share
    F  learning       learning_curve_skill
    G  residuals      top_residuals
       gate           Check, gate_status, check_rows, check_assembly, check_coverage, check_correlation,
                      signal_checks, decide (Option C)

Guards
    E1  Every function that fits or scores a model calls require_training(); a holdout frame
        raises HoldoutLeakError. The holdout is descriptive only until 3T.7.
    E2  cv_grouped() asserts that no design_id is in both train and test.
    E4  Thresholds below are fixed before any result is seen (plan §5, approved 9 Dec 2026).
    E7  Data comes only through load_split() -> dataset.assemble.load_dataset() (sha256-verified).
        Nothing here writes to outputs/dataset/.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.assemble import (CLIMATE_INPUTS, MANIFEST_NAME, OUT_DIR as DATASET_DIR,  # noqa: E402
                              PRIMARY_TARGETS, SECONDARY_TARGETS, WARMTH_INDEX, load_dataset)

DESIGN_SPACE = ROOT / "config" / "design_space.yaml"
TRAINING_BATCH = "main"
EXPECTED_ROWS = {"training": 4000, "holdout": 560}

# ── Thresholds (E4 / 2T7-D3: same as Study 1, fixed before results are seen) ─────
R2_POOLED_MIN = 0.85                   # R1 (primary, FAIL) / R3 (secondary, WARN)
DESIGN_SKILL_MIN = 0.70                # R2 (primary, FAIL)
KS_ALPHA = 0.01                        # C1
INPUT_CORR_MAX = 0.15                  # C2 (2T.4 achieved 0.009 for training)

# ── Fixed, untuned baseline (E5) ──────────────────────────────────────────────
SEED = 42
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=2, max_features=1 / 3, n_jobs=-1, random_state=SEED)
RF_PARAMS_FAST = dict(RF_PARAMS, n_estimators=50)
N_FOLDS = 5
SHAP_PER_STATION = 100
SHAP_PER_STATION_FAST = 20
SHAP_PER_STATION_SECONDARY = 30
LEARNING_FRACTIONS = (0.4, 0.7, 1.0)

# ── SHAP input groups (every model input in exactly one group; plan §4) ──────
FEATURE_GROUPS = {
    "climate": list(CLIMATE_INPUTS),
    "geometry": ["floor_area", "aspect_ratio", "n_floors", "floor_height"],
    "opaque_envelope": ["wall_u_value", "roof_u_value", "wall_solar_absorptance", "roof_solar_absorptance",
                        "wall_thermal_mass", "infiltration_q75"],
    "glazing": ["glazing_u", "glazing_shgc", "vt_shgc_ratio"],
    "window_area": ["wwr_north", "wwr_east", "wwr_south", "wwr_west"],
    "shading": ["overhang_depth_n", "overhang_depth_e", "overhang_depth_s", "overhang_depth_w", "sidefin_depth"],
    "orientation": ["orientation"],
}
DESIGN_GROUPS = [g for g in FEATURE_GROUPS if g != "climate"]


class HoldoutLeakError(RuntimeError):
    """A holdout row reached a function that fits or scores a model (E1)."""


# ═════════════════════════════════════════════════════════════════════════════
# Loading
# ═════════════════════════════════════════════════════════════════════════════

def load_split(split: str, dataset_dir: Path = DATASET_DIR) -> tuple[pd.DataFrame, dict, str]:
    """(frame, column roles, sha256) via the verified 2T.7 loader (E7)."""
    df, cols = load_dataset(split, dataset_dir)
    entry = json.loads((Path(dataset_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))["files"][split]
    return df, cols, entry["sha256"]


def load_manifest(dataset_dir: Path = DATASET_DIR) -> dict:
    return json.loads((Path(dataset_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


def require_training(df: pd.DataFrame) -> None:
    """E1 guard: only the training split (batch 'main') may be fitted or scored."""
    if "batch" not in df.columns:
        raise HoldoutLeakError("frame has no 'batch' column; cannot prove it is training data")
    bad = set(df["batch"].astype(str).unique()) - {TRAINING_BATCH}
    if bad:
        raise HoldoutLeakError(f"non-training rows passed to a model function (batch {sorted(bad)}); "
                               "the holdout is descriptive only until 3T.7 (E1)")


def design_bounds(path: Path = DESIGN_SPACE) -> dict[str, dict]:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["continuous_parameters"]
    return {k: {"min": float(v["min"]), "max": float(v["max"]), "integer": v.get("type") == "integer"}
            for k, v in spec.items()}


def station_order(df: pd.DataFrame) -> list[str]:
    """Stations hottest first (AC-hour degree-hours above 25 °C, descending), the order of every table and figure."""
    return list(df.groupby("climate_key")[WARMTH_INDEX].first().sort_values(ascending=False).index.astype(str))


def stratified_sample(df: pd.DataFrame, per_station: int, seed: int = SEED) -> pd.DataFrame:
    """per_station rows from every station (fixed seed), original order kept."""
    parts = [g.sample(n=min(per_station, len(g)), random_state=seed) for _, g in df.groupby("climate_key")]
    return pd.concat(parts).sort_index()


# ═════════════════════════════════════════════════════════════════════════════
# B. Coverage
# ═════════════════════════════════════════════════════════════════════════════

def coverage_uniformity(df: pd.DataFrame, inputs: list[str], bounds: dict[str, dict]) -> pd.DataFrame:
    """C1: per (input, station) test against the sampled uniform distribution.

    Continuous: one-sample KS against U(min, max). Integer (n_floors): chi-square of level counts.
    """
    from scipy import stats
    rows = []
    for station, g in df.groupby("climate_key"):
        for col in inputs:
            b = bounds[col]
            x = g[col].to_numpy(float)
            if b["integer"]:
                levels = np.arange(int(b["min"]), int(b["max"]) + 1)
                counts = np.array([(x == lv).sum() for lv in levels])
                stat, p = stats.chisquare(counts)
                test = "chi2"
            else:
                stat, p = stats.kstest(x, "uniform", args=(b["min"], b["max"] - b["min"]))
                test = "ks"
            rows.append({"input": col, "climate_key": str(station), "test": test,
                         "stat": float(stat), "p": float(p), "n": int(len(x))})
    out = pd.DataFrame(rows)
    out["flag"] = out["p"] < KS_ALPHA
    return out


def input_correlation(df: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """C2: largest pairwise |Spearman rho| among design inputs, per station."""
    rows = []
    for station, g in df.groupby("climate_key"):
        rho = g[inputs].rank().corr().to_numpy(copy=True)
        np.fill_diagonal(rho, 0.0)
        i, j = np.unravel_index(np.abs(rho).argmax(), rho.shape)
        rows.append({"climate_key": str(station), "max_abs_rho": float(abs(rho[i, j])),
                     "pair": f"{inputs[i]} ~ {inputs[j]}"})
    out = pd.DataFrame(rows)
    out["flag"] = out["max_abs_rho"] > INPUT_CORR_MAX
    return out


def holdout_range_check(train: pd.DataFrame, hold: pd.DataFrame, inputs: list[str]) -> pd.DataFrame:
    """Descriptive (E1): share of holdout rows inside the training min-max of each input, per batch."""
    lo, hi = train[inputs].min(), train[inputs].max()
    rows = []
    for b, g in hold.groupby("batch"):
        inside = ((g[inputs] >= lo) & (g[inputs] <= hi)).mean()
        rows.append({"batch": b, "rows": len(g), "min_share_inside": float(inside.min()),
                     "input_least_inside": str(inside.idxmin())})
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# C. Relations (descriptive)
# ═════════════════════════════════════════════════════════════════════════════

def input_target_spearman(df: pd.DataFrame, inputs: list[str], targets: list[str]) -> pd.DataFrame:
    """Mean over stations of the within-station Spearman rho (inputs x targets).

    Within-station so that the large station effect does not hide the design effects.
    """
    mats = []
    for _, g in df.groupby("climate_key"):
        r = g[inputs + targets].rank().corr().loc[inputs, targets]
        mats.append(r.to_numpy(float))
    return pd.DataFrame(np.nanmean(mats, axis=0), index=inputs, columns=targets)


def climate_index_correlation(climate: pd.DataFrame, indices: list[str]) -> pd.DataFrame:
    """Pearson r between the climate input indices across stations (descriptive)."""
    return climate[indices].astype(float).corr()


# ═════════════════════════════════════════════════════════════════════════════
# D. Signal: baseline random forest
# ═════════════════════════════════════════════════════════════════════════════

def climate_baseline(y: pd.Series, station: pd.Series) -> pd.Series:
    """The 'lazy' predictor: each row gets its station's mean (E3)."""
    return y.groupby(station.to_numpy()).transform("mean")


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1.0 - np.sum((y - yhat) ** 2) / sst) if sst > 0 else float("nan")


def design_skill(y, yhat, station) -> float:
    """1 - SSE(model) / SSE(station-mean predictor), pooled over stations (Study 1 definition).

    The share of the within-station (design-driven) variance explained:
    0 for the station-mean predictor itself, 1 for a perfect model, < 0 if worse than station means.
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    base = climate_baseline(pd.Series(y), pd.Series(np.asarray(station))).to_numpy()
    sse_base = np.sum((y - base) ** 2)
    return float(1.0 - np.sum((y - yhat) ** 2) / sse_base) if sse_base > 0 else float("nan")


def regression_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return {"r2": r2(y, yhat), "mae": float(np.mean(np.abs(y - yhat))), "rmse": rmse,
            "cv_rmse": rmse / float(np.mean(y)) if np.mean(y) != 0 else float("nan"), "n": int(len(y))}


def _rf(params: dict):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(**params)


def grouped_folds(groups: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED) -> list:
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                 .split(np.zeros(len(groups)), groups=groups))
    for tr, te in folds:
        overlap = set(groups[tr]) & set(groups[te])
        if overlap:
            raise AssertionError(f"design_id in both train and test: {sorted(overlap)[:5]}")
    return folds


def cv_grouped(df: pd.DataFrame, inputs: list[str], targets: list[str], group: str = "design_id",
               params: dict = RF_PARAMS, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """E2: out-of-fold predictions, GroupKFold on design_id. One RF per target.

    Returns long frame: run_id, climate_key, target, fold, y, yhat.
    """
    require_training(df)
    X = df[inputs].to_numpy(float)
    folds = grouped_folds(df[group].astype(str).to_numpy(), n_folds, seed)
    return _oof(df, X, targets, folds, params, scheme="grouped")


def cv_random(df: pd.DataFrame, inputs: list[str], targets: list[str], params: dict = RF_PARAMS,
              test_size: float = 0.2, seed: int = SEED) -> pd.DataFrame:
    """E2 comparison only: one random 80/20 row split (anchor designs can straddle it)."""
    from sklearn.model_selection import train_test_split
    require_training(df)
    X = df[inputs].to_numpy(float)
    tr, te = train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed)
    return _oof(df, X, targets, [(tr, te)], params, scheme="random")


def _oof(df, X, targets, folds, params, scheme) -> pd.DataFrame:
    parts = []
    for t in targets:
        y = df[t].to_numpy(float)
        for k, (tr, te) in enumerate(folds):
            m = _rf(params).fit(X[tr], y[tr])
            parts.append(pd.DataFrame({"run_id": df["run_id"].to_numpy()[te],
                                       "climate_key": df["climate_key"].astype(str).to_numpy()[te],
                                       "target": t, "fold": k, "y": y[te], "yhat": m.predict(X[te])}))
    out = pd.concat(parts, ignore_index=True)
    out["scheme"] = scheme
    return out


def evaluate_predictions(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-target summary, per-target-per-station table).

    summary columns: r2 (pooled), mae, rmse, cv_rmse, n, station_only_r2, design_skill, within_r2_mean,
                     within_r2_min, worst_station.
    """
    summary, per_station = [], []
    for t, g in oof.groupby("target", sort=False):
        m = regression_metrics(g["y"], g["yhat"])
        base = climate_baseline(g["y"].reset_index(drop=True), g["climate_key"].reset_index(drop=True))
        m["station_only_r2"] = r2(g["y"], base)
        m["design_skill"] = design_skill(g["y"], g["yhat"], g["climate_key"])
        within = {}
        for c, gc in g.groupby("climate_key"):
            row = {"target": t, "climate_key": c, **regression_metrics(gc["y"], gc["yhat"])}
            per_station.append(row)
            within[c] = row["r2"]
        w = pd.Series(within)
        m["within_r2_mean"] = float(w.mean())
        m["within_r2_min"] = float(w.min())
        m["worst_station"] = str(w.idxmin())
        summary.append({"target": t, **m})
    return pd.DataFrame(summary), pd.DataFrame(per_station)


# ═════════════════════════════════════════════════════════════════════════════
# E. SHAP
# ═════════════════════════════════════════════════════════════════════════════

def fit_full(df: pd.DataFrame, inputs: list[str], target: str, params: dict = RF_PARAMS):
    """RF on all training rows (for SHAP only; never scored)."""
    require_training(df)
    return _rf(params).fit(df[inputs].to_numpy(float), df[target].to_numpy(float))


def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP; returns a frame aligned with X (rows x inputs)."""
    import shap
    vals = shap.TreeExplainer(model).shap_values(X.to_numpy(float), check_additivity=False)
    return pd.DataFrame(vals, index=X.index, columns=X.columns)


def check_groups_cover(inputs: list[str], groups: dict = FEATURE_GROUPS) -> None:
    flat = [c for cols in groups.values() for c in cols]
    dup = sorted({c for c in flat if flat.count(c) > 1})
    missing, extra = sorted(set(inputs) - set(flat)), sorted(set(flat) - set(inputs))
    if dup or missing or extra:
        raise ValueError(f"feature groups: duplicated {dup}, missing {missing}, unknown {extra}")


def shap_grouped(sv: pd.DataFrame, groups: dict = FEATURE_GROUPS) -> pd.DataFrame:
    """Per-row group SHAP = sum of the group's feature SHAP values (additive, so exact)."""
    check_groups_cover(list(sv.columns), groups)
    return pd.DataFrame({g: sv[cols].sum(axis=1) for g, cols in groups.items()}, index=sv.index)


def shap_importance(sv: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per column, descending."""
    return sv.abs().mean().sort_values(ascending=False)


def shap_share(sv_grouped: pd.DataFrame) -> pd.Series:
    """Share of total mean |SHAP| per group (sums to 1)."""
    imp = sv_grouped.abs().mean()
    return (imp / imp.sum()).sort_values(ascending=False)


def shap_design_share_by_station(sv_grouped: pd.DataFrame, station: pd.Series) -> pd.DataFrame:
    """Per station, share of mean |SHAP| among the design groups only ('which passive lever matters where')."""
    a = sv_grouped[DESIGN_GROUPS].abs().groupby(np.asarray(station).astype(str)).mean()
    return a.div(a.sum(axis=1), axis=0)


# ═════════════════════════════════════════════════════════════════════════════
# F. Learning curve, G. residuals
# ═════════════════════════════════════════════════════════════════════════════

def learning_curve_skill(df: pd.DataFrame, inputs: list[str], targets: list[str], params: dict = RF_PARAMS,
                         fractions=LEARNING_FRACTIONS, seed: int = SEED) -> pd.DataFrame:
    """Design skill (grouped CV) when training on a growing random share of the designs.

    Simulations are deterministic, so if skill still rises with more designs the shortfall
    is model capacity / sample size, not noise in the data.
    """
    require_training(df)
    designs = np.random.default_rng(seed).permutation(np.sort(df["design_id"].astype(str).unique()))
    rows = []
    for frac in fractions:
        keep = set(designs[: int(round(frac * len(designs)))])
        sub = df[df["design_id"].astype(str).isin(keep)].reset_index(drop=True)
        summ, _ = evaluate_predictions(cv_grouped(sub, inputs, targets, params=params, seed=seed))
        for _, r in summ.iterrows():
            rows.append({"fraction": frac, "n_designs": len(keep), "n_rows": len(sub), "target": r["target"],
                         "design_skill": r["design_skill"], "r2": r["r2"]})
    return pd.DataFrame(rows)


def top_residuals(oof: pd.DataFrame, diagnostics: pd.DataFrame | None, targets: list[str], n: int = 20) -> pd.DataFrame:
    """Largest |y - yhat| per target, joined to the 2T.7 diagnostics (flags, unmet hours, peak time)."""
    g = oof[oof["target"].isin(targets)].copy()
    g["abs_err"] = (g["y"] - g["yhat"]).abs()
    top = g.sort_values("abs_err", ascending=False).groupby("target", sort=False).head(n)
    if diagnostics is not None:
        keep = [c for c in ("run_id", "sim_n_floors", "unmet_cool_h", "peak_cool_steady_at", "outlier_targets",
                            "band_exception", "parser_warnings") if c in diagnostics]
        top = top.merge(diagnostics[keep], on="run_id", how="left")
    return top.reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════
# Gate G-D (plan §5)
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Check:
    id: str
    name: str
    severity: str      # what a failure of this check means: FAIL | WARN | INFO
    status: str        # PASS | FAIL | WARN | INFO
    detail: str = ""
    data: dict = field(default_factory=dict)


def gate_status(checks: list[Check]) -> str:
    """NO-GO if any FAIL, REVIEW if any WARN, else GO."""
    statuses = {c.status for c in checks}
    if "FAIL" in statuses:
        return "NO-GO"
    if "WARN" in statuses:
        return "REVIEW"
    return "GO"


def check_rows(df: pd.DataFrame, holdout: pd.DataFrame, expected: dict = EXPECTED_ROWS) -> Check:
    ok = (len(df) == expected["training"] and len(holdout) == expected["holdout"]
          and set(df["batch"].astype(str)) == {TRAINING_BATCH})
    return Check("G0", "data loaded via load_dataset (sha256 verified)", "FAIL", "PASS" if ok else "FAIL",
                 f"training {len(df)} rows, holdout {len(holdout)} rows (expected {expected['training']}, "
                 f"{expected['holdout']})")


def check_assembly(manifest: dict) -> Check:
    """G1: Part A gate GO and its P4 check (2T.6 campaign report GO) passed."""
    p4 = next((c for c in manifest.get("checks", []) if c.get("id") == "P4"), None)
    ok = manifest.get("gate") == "GO" and p4 is not None and p4.get("status") == "PASS"
    return Check("G1", "assembly gate GO and 2T.6 campaign GO (P4)", "FAIL", "PASS" if ok else "FAIL",
                 f"assembly gate {manifest.get('gate')}; P4 {p4.get('status') if p4 else 'missing'}")


def check_coverage(cov: pd.DataFrame) -> Check:
    flagged = cov[cov["flag"]]
    return Check("C1", "input uniformity per station (KS / chi2)", "WARN", "WARN" if len(flagged) else "PASS",
                 f"{len(flagged)}/{len(cov)} (input, station) pairs with p < {KS_ALPHA}; min p {cov['p'].min():.3g}",
                 {"flagged": flagged[["input", "climate_key", "p"]].to_dict("records")})


def check_correlation(cor: pd.DataFrame) -> Check:
    worst = cor.loc[cor["max_abs_rho"].idxmax()]
    return Check("C2", "design-input independence per station", "WARN", "WARN" if cor["flag"].any() else "PASS",
                 f"max |rho| {worst['max_abs_rho']:.3f} ({worst['pair']}, {worst['climate_key']}); "
                 f"limit {INPUT_CORR_MAX}")


def signal_checks(summary: pd.DataFrame, primary: list[str] = PRIMARY_TARGETS,
                  secondary: list[str] = SECONDARY_TARGETS) -> list[Check]:
    """R1-R3 from the grouped-CV summary."""
    s = summary.set_index("target")
    out = []
    for t in primary:
        r = s.loc[t]
        out.append(Check(f"R1:{t}", f"pooled R² ≥ {R2_POOLED_MIN}", "FAIL",
                         "PASS" if r["r2"] >= R2_POOLED_MIN else "FAIL", f"R² {r['r2']:.3f}"))
        out.append(Check(f"R2:{t}", f"design skill ≥ {DESIGN_SKILL_MIN}", "FAIL",
                         "PASS" if r["design_skill"] >= DESIGN_SKILL_MIN else "FAIL",
                         f"skill {r['design_skill']:.3f} (within-station R² mean {r['within_r2_mean']:.3f}, "
                         f"lowest {r['within_r2_min']:.3f} at {r['worst_station']})"))
    for t in secondary:
        if t in s.index:
            r = s.loc[t]
            out.append(Check(f"R3:{t}", f"pooled R² ≥ {R2_POOLED_MIN}", "WARN",
                             "PASS" if r["r2"] >= R2_POOLED_MIN else "WARN",
                             f"R² {r['r2']:.3f}, design skill {r['design_skill']:.3f}"))
    return out


DATA_CHECK_PREFIXES = ("G0", "G1", "C1", "C2")    # failures here mean the DATA is suspect
MODEL_CHECK_PREFIXES = ("R1:", "R2:", "R3:")      # failures here can be the baseline MODEL


def _is(check_id: str, prefixes) -> bool:
    return any(check_id.startswith(p) for p in prefixes)


def decide(checks: list[Check], learning: pd.DataFrame | None) -> dict:
    """Pre-registered decision rule (Option C, Study 1 2.8 §5.1, kept for Study 2 by 2T7-D3).

    GO / REVIEW follow the gate. On NO-GO:
      - any FAIL in a data check (G0, G1, C*)               -> NO-GO: fix the data
      - only R1/R2 FAILs, and design skill rises with every
        increase in training designs for each failing target -> PROCEED (documented exception)
      - otherwise                                           -> NO-GO: investigate
    The gate itself is never altered; the decision is recorded next to it.
    """
    gate = gate_status(checks)
    failed = [c.id for c in checks if c.status == "FAIL"]
    out = {"gate": gate, "failed_checks": failed,
           "rule": "Option C (Study 1 plan 2.8 §5.1; kept for Study 2 by 2T7-D3, 9 Dec 2026)"}
    if gate == "GO":
        return {**out, "decision": "GO", "reason": "all checks pass"}
    if gate == "REVIEW":
        return {**out, "decision": "REVIEW", "reason": "warnings only; read them before Phase 3T"}
    data_fail = [f for f in failed if _is(f, DATA_CHECK_PREFIXES)]
    if data_fail:
        return {**out, "decision": "NO-GO", "reason": f"data checks failed: {data_fail}; fix the data first"}
    model_fail = [f for f in failed if _is(f, ("R1:", "R2:"))]
    targets = sorted({f.split(":", 1)[1] for f in model_fail})
    rising = {}
    if learning is not None and len(learning):
        for t in targets:
            s = learning[learning["target"] == t].sort_values("fraction")["design_skill"].to_numpy()
            rising[t] = bool(len(s) >= 2 and np.all(np.diff(s) > 0))
    if targets and rising and all(rising.get(t, False) for t in targets):
        return {**out, "decision": "PROCEED (documented exception)", "rising_with_data": rising,
                "reason": ("all data checks pass; only baseline-model checks failed "
                           f"({model_fail}) and design skill still rises with training size, so the shortfall "
                           "is attributed to the untuned RF, not the dataset. Phase 3T must exceed the thresholds.")}
    return {**out, "decision": "NO-GO", "rising_with_data": rising,
            "reason": "model checks failed and skill does not rise with more designs; investigate before Phase 3T"}
