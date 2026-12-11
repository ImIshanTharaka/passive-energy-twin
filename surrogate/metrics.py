"""
metrics.py - surrogate scores (Study 1 M2, re-used for Study 2 in 3T.1): a thin layer over the 2T.7
eda_lib plus the ranking, station-group and unseen-station metrics that Phase 4 depends on.

Reused from 2T.7 unchanged (so numbers stay comparable with the dataset gate G-D):
    regression_metrics (pooled R2, MAE, RMSE, CV(RMSE)), design_skill, evaluate_predictions
    (per-target summary + per-station table: within-station R2 mean / min, worst station).

Added on top:
    ranking_by_station  within-station Spearman rho and top-10 % hit rate
    group_summary       design skill and within-station R2 per station group (3T1-D3: EEBC zones;
                        "cool" = Ratnapura, Kandy, Diyatalawa, Nuwara Eliya - gate check S1c)
    summarise           2T.7 summary + median Spearman, hit rate and the cool-group columns
    loco_summary        per held-out station: bias %, MAPE %, bias-removed R2, ranking; summarised
                        separately for the interpolation stations and the extrapolation station
                        Nuwara Eliya (3T1-D4)
    m7_triggered        the pre-registered station-coverage trigger (3T1-D5: cooling and EUI)

Every target is scored on every station (Study 2 has no heating target, 3T1-D2).
"Best" design = lowest value (every target is an energy or load to minimise).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from eda import eda_lib as L
from surrogate.config import CONFIG, EXTRAPOLATION_STATIONS, STATION_GROUPS

regression_metrics = L.regression_metrics
design_skill = L.design_skill
r2 = L.r2
TOP_FRACTION = CONFIG["metrics"]["top_fraction"]
MAPE_MIN_Y = CONFIG["metrics"]["mape_min_y"]
INTERPOLATION, EXTRAPOLATION = "interpolation", "extrapolation"


# ── ranking ───────────────────────────────────────────────────────────────────

def top_hit_rate(y, yhat, fraction: float = TOP_FRACTION) -> float:
    """Share of the truly best `fraction` of designs (lowest y) that the model also puts there."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    k = max(1, int(round(fraction * len(y))))
    true_best = set(np.argsort(y, kind="stable")[:k])
    pred_best = set(np.argsort(yhat, kind="stable")[:k])
    return len(true_best & pred_best) / k


def spearman(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(yhat) == 0:
        return float("nan")
    return float(spearmanr(y, yhat).statistic)


def ranking_by_station(oof: pd.DataFrame, fraction: float = TOP_FRACTION) -> pd.DataFrame:
    """target, climate_key, n, spearman, top_hit - within each station."""
    rows = []
    for t, g in oof.groupby("target", sort=False):
        for c, gc in g.groupby("climate_key"):
            rows.append({"target": t, "climate_key": c, "n": len(gc), "spearman": spearman(gc["y"], gc["yhat"]),
                         "top_hit": top_hit_rate(gc["y"], gc["yhat"], fraction)})
    return pd.DataFrame(rows)


# ── station groups (3T1-D3) ───────────────────────────────────────────────────

def station_group(station: str) -> str:
    for g, stations in STATION_GROUPS.items():
        if station in stations:
            return g
    raise KeyError(f"station {station!r} is in no station group of config.yaml")


def group_summary(oof: pd.DataFrame, groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """target, group, stations, n, design_skill, within_r2_mean, within_r2_min, worst_station.

    design_skill = 1 - SSE / SSE(station means) pooled over the group's stations (2T.7 definition);
    within_r2_min is what gate check S1c reads for the cool group.
    """
    groups = STATION_GROUPS if groups is None else groups
    rows = []
    for t, g in oof.groupby("target", sort=False):
        for name, stations in groups.items():
            gg = g[g["climate_key"].isin(stations)]
            if gg.empty:
                continue
            within = pd.Series({c: r2(gc["y"], gc["yhat"]) for c, gc in gg.groupby("climate_key")})
            rows.append({"target": t, "group": name, "stations": int(len(within)), "n": int(len(gg)),
                         "design_skill": design_skill(gg["y"], gg["yhat"], gg["climate_key"]),
                         "within_r2_mean": float(within.mean()), "within_r2_min": float(within.min()),
                         "worst_station": str(within.idxmin())})
    return pd.DataFrame(rows)


def summarise(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary, per_station).

    summary: eda_lib.evaluate_predictions columns (r2, mae, rmse, cv_rmse, n, station_only_r2,
    design_skill, within_r2_mean, within_r2_min, worst_station) + spearman_median, top_hit_mean,
    cool_design_skill, cool_within_r2_min, cool_worst_station.
    per_station: per target x station regression metrics + spearman, top_hit, group.
    """
    summary, per_station = L.evaluate_predictions(oof)
    rank = ranking_by_station(oof)
    agg = rank.groupby("target").agg(spearman_median=("spearman", "median"), top_hit_mean=("top_hit", "mean"))
    summary = summary.merge(agg, left_on="target", right_index=True, how="left")
    cool = group_summary(oof, {"cool": STATION_GROUPS["cool"]})
    if not cool.empty:
        cool = cool.set_index("target")[["design_skill", "within_r2_min", "worst_station"]].add_prefix("cool_")
        summary = summary.merge(cool, left_on="target", right_index=True, how="left")
    per_station = per_station.merge(rank[["target", "climate_key", "spearman", "top_hit"]],
                                    on=["target", "climate_key"], how="left")
    lookup = {st: g for g, sts in STATION_GROUPS.items() for st in sts}
    per_station["group"] = per_station["climate_key"].map(lookup)          # NaN for a station in no group
    return summary, per_station


# ── unseen stations (LOCO) ────────────────────────────────────────────────────

def bias_pct(y, yhat) -> float:
    """Station-level bias: 100 * (mean prediction - mean truth) / mean truth."""
    my = float(np.mean(y))
    return 100.0 * (float(np.mean(yhat)) - my) / my if my != 0 else float("nan")


def mape_pct(y, yhat, min_y: float = MAPE_MIN_Y) -> float:
    """Mean absolute percentage error over rows with |y| >= min_y."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    keep = np.abs(y) >= min_y
    return float(100.0 * np.mean(np.abs(yhat[keep] - y[keep]) / np.abs(y[keep]))) if keep.any() else float("nan")


def loco_subset(station: str) -> str:
    """3T1-D4: 'extrapolation' for the cold-edge station(s), else 'interpolation'."""
    return EXTRAPOLATION if station in EXTRAPOLATION_STATIONS else INTERPOLATION


def loco_summary(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per target x subset, table per target x held-out station) for leave-one-station-out predictions.

    per station : subset, n, bias_pct, abs_bias_pct, mape_pct, r2_bias_removed (within-station R2 after
                  removing that station's mean error = ranking/shape quality), spearman, top_hit
    summary     : one row per target and subset ('interpolation' = the 9 stations inside the training
                  range, 'extrapolation' = Nuwara Eliya): stations, median / max |bias| % and worst
                  station, pooled MAPE %, bias_removed_r2 (design skill of the bias-corrected
                  predictions, pooled over the subset's stations), spearman_median, top_hit_mean.
                  The selection rule (M10) and the M7 trigger read the interpolation rows only.
    """
    if (oof["scheme"] != "loco").any():
        raise ValueError("loco_summary expects predictions from cv.run_loco (scheme 'loco')")
    table, summary = [], []
    for t, g in oof.groupby("target", sort=False):
        corrected = g["yhat"] - g.groupby("climate_key")["yhat"].transform("mean") \
            + g.groupby("climate_key")["y"].transform("mean")
        rows_t = []
        for c, gc in g.groupby("climate_key"):
            b = bias_pct(gc["y"], gc["yhat"])
            rows_t.append({"target": t, "climate_key": c, "subset": loco_subset(str(c)), "n": len(gc),
                           "bias_pct": b, "abs_bias_pct": abs(b), "mape_pct": mape_pct(gc["y"], gc["yhat"]),
                           "r2_bias_removed": r2(gc["y"], corrected.loc[gc.index]),
                           "spearman": spearman(gc["y"], gc["yhat"]), "top_hit": top_hit_rate(gc["y"], gc["yhat"])})
        table += rows_t
        tc_all = pd.DataFrame(rows_t)
        for subset in (INTERPOLATION, EXTRAPOLATION):
            tc = tc_all[tc_all["subset"] == subset]
            if tc.empty:
                continue
            gs = g[g["climate_key"].astype(str).map(loco_subset) == subset]
            worst = tc.loc[tc["abs_bias_pct"].idxmax()]
            summary.append({"target": t, "subset": subset, "stations": int(len(tc)),
                            "median_abs_bias_pct": float(tc["abs_bias_pct"].median()),
                            "max_abs_bias_pct": float(worst["abs_bias_pct"]), "worst_station": worst["climate_key"],
                            "mape_pct": mape_pct(gs["y"], gs["yhat"]),
                            "bias_removed_r2": design_skill(gs["y"], corrected.loc[gs.index], gs["climate_key"]),
                            "spearman_median": float(tc["spearman"].median()),
                            "top_hit_mean": float(tc["top_hit"].mean())})
    return pd.DataFrame(summary), pd.DataFrame(table)


def m7_triggered(loco_sum: pd.DataFrame) -> tuple[bool, dict]:
    """Pre-registered trigger (M7, 3T1-D5): interpolation-station LOCO median |bias| above the limit
    for cooling OR EUI -> review station coverage."""
    cfg = CONFIG["m7_trigger"]
    interp = loco_sum[loco_sum["subset"] == INTERPOLATION] if "subset" in loco_sum.columns else loco_sum
    values = interp.set_index("target")["median_abs_bias_pct"]
    missing = [t for t in cfg["targets"] if t not in values.index]
    if missing:
        raise ValueError(f"M7 needs interpolation LOCO results for {missing}")
    vals = {t: float(values[t]) for t in cfg["targets"]}
    return any(v > cfg["loco_median_abs_bias_pct"] for v in vals.values()), vals
