#!/usr/bin/env python3
"""
run_eda.py - Sub-task 2T.7 Parts B-C (Study 2): EDA figures, baseline model, report and dataset gate G-D.

Reads the frozen 2T.7 dataset through eda_lib.load_split() (sha256-verified, E7), runs plan
sections A-G (claude/Phase2T.7_Execution_Plan.md §4), applies gate G-D (§5) and the
pre-registered Option C decision rule, and writes everything to outputs/eda/.
Never writes to outputs/dataset/.

    python eda/run_eda.py            # official run, once, on the Mac (RF 300 trees, SHAP 100 rows/station)
    python eda/run_eda.py --fast     # development only: 50 trees, small SHAP sample - not the gate
    python eda/run_eda.py --out DIR  # write somewhere else

The holdout is only described (E1): its inputs appear in F02 and its stations in F04, and the
held-out stations' climate inputs are checked against the training range (descriptive);
no model is fitted or scored on it (that happens once, in 3T.7).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import matplotlib.ticker                # noqa: E402,F401
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from eda import eda_lib as L            # noqa: E402

OUT_DEFAULT = ROOT / "outputs" / "eda"

# ── Style (dataviz reference palette, light mode: static thesis figures) ──────
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ZONE_ORDER = ["warm-dry", "warm-humid", "mixed", "upland"]           # EEBC 2021 climate zones
ZONE_COLOR = {"warm-dry": SERIES[1], "warm-humid": SERIES[0], "mixed": SERIES[2], "upland": SERIES[6]}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_bluered", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a3a2", "#b52f2f"])
LABEL = {"cooling_total_kwh_m2": "Total cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak cooling",
         "lighting_kwh_m2": "Lighting", "zone_cooling_core_kwh_m2": "Core cooling",
         "zone_cooling_south_kwh_m2": "South-zone cooling", "zone_cooling_east_kwh_m2": "East-zone cooling",
         "zone_cooling_north_kwh_m2": "North-zone cooling", "zone_cooling_west_kwh_m2": "West-zone cooling"}
GROUP_LABEL = {"climate": "climate", "geometry": "geometry", "opaque_envelope": "walls & roof",
               "glazing": "glass type", "window_area": "window area", "shading": "shading",
               "orientation": "orientation"}


def unit(t: str) -> str:
    return "W/m²" if t.startswith("peak") else "kWh/m²·yr"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "pdf.fonttype": 42, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, figdir: Path, name: str, written: list):
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"{name}.{ext}")
    plt.close(fig)
    written.append(name)


def nice(station: str) -> str:
    return station.replace("_", " ").title()


# ═════════════════════════════════════════════════════════════════════════════
# Figures
# ═════════════════════════════════════════════════════════════════════════════

def f01_targets(df, hold, order, zones, figdir, w):
    """Targets by station (training) + the held-out stations (holdout_ood anchors), hottest first."""
    ho = hold[hold["batch"] == "holdout_ood"]
    ho_order = L.station_order(ho) if len(ho) else []
    labels = order + ho_order
    targets = L.PRIMARY_TARGETS + ["lighting_kwh_m2"]
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 12), sharex=True)
    for ax, t in zip(axes, targets):
        data = [df.loc[df["climate_key"] == c, t].to_numpy() for c in order] + \
               [ho.loc[ho["climate_key"] == c, t].to_numpy() for c in ho_order]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=3, markeredgecolor=MUTED))
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(ZONE_COLOR[zones[labels[i]]])
            b.set_edgecolor(SURFACE)
            if i >= len(order):
                b.set_hatch("///")
                b.set_alpha(0.7)
        for k in ("medians", "whiskers", "caps"):
            for line in bp[k]:
                line.set_color(INK if k == "medians" else INK2)
                line.set_linewidth(1.2 if k == "medians" else 0.8)
        ax.axvline(len(order) + 0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_ylabel(f"{LABEL[t]}\n({unit(t)})")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks(range(1, len(labels) + 1), [nice(c).replace(" ", "\n") for c in labels], fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ZONE_COLOR[z]) for z in ZONE_ORDER]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, hatch="///", edgecolor=INK2))
    axes[0].legend(handles, [f"EEBC {z}" for z in ZONE_ORDER] + ["held-out station (anchors, not trained on)"],
                   ncol=5, loc="upper right", fontsize=7.5)
    fig.suptitle("F01  Targets by station, hottest first (AC-hour degree-hours > 25 °C). Training: 400 runs per station; "
                 "held-out: the 100 anchors", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, figdir, "F01_targets_by_station", w)


def f02_inputs(df, hold, cols, bounds, figdir, w):
    ins = cols["design_inputs"]
    fig, axes = plt.subplots(4, 6, figsize=(13, 8))
    for ax, c in zip(axes.flat, ins):
        lo, hi = bounds[c]["min"], bounds[c]["max"]
        bins = np.arange(lo - 0.5, hi + 1.5) if bounds[c]["integer"] else np.linspace(lo, hi, 21)
        ax.hist(df[c], bins=bins, density=True, color=SERIES[0], alpha=0.85, rwidth=0.92,
                label=f"training ({len(df):,})")
        ax.hist(hold[c], bins=bins, density=True, histtype="step", color=SERIES[1], linewidth=1.5,
                label=f"holdout ({len(hold):,})")
        ax.set_title(c, fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(ins):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("F02  Design-input coverage: training vs holdout (density; the sampled range is the x-axis)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, figdir, "F02_input_histograms", w)


def f03_correlation(df, cols, figdir, w):
    ins = cols["design_inputs"]
    mats = [g[ins].rank().corr().abs().to_numpy() for _, g in df.groupby("climate_key")]
    m = np.max(mats, axis=0)
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=L.INPUT_CORR_MAX)
    ax.set_xticks(range(len(ins)), ins, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ins)), ins, fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(f"max |Spearman ρ| over stations (scale ends at the C2 limit {L.INPUT_CORR_MAX})")
    ax.set_title(f"F03  Design-input correlation, worst station per pair (max {np.nanmax(m):.3f})", loc="left")
    save(fig, figdir, "F03_input_correlation", w)


def f04_climate(clim, figdir, w):
    """a) station climate space (AC-hour heat vs outdoor-air enthalpy), b) |r| between the 4 climate inputs."""
    X, Y = "ac_cool_dh25", "ac_enth_excess"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 0.85]})
    # the hot lowland stations sit close together: list their labels in a column at the left, with leaders
    span_x = float(clim[X].max() - clim[X].min())
    hot = clim[clim[X] >= clim[X].min() + 0.6 * span_x].sort_values(Y, ascending=False)
    x_lab = float(clim[X].min()) + 0.30 * span_x
    step_y = 0.045 * float(clim[Y].max() - clim[Y].min())
    lab_y = {k: float(clim[Y].max()) + step_y - i * step_y for i, k in enumerate(hot.index)}
    for k, r in clim.iterrows():
        held = r["role"] == "holdout"
        ax.scatter(r[X], r[Y], s=70, color=ZONE_COLOR[r["eebc_zone"]],
                   edgecolor=INK if held else SURFACE, linewidth=1.5 if held else 2, zorder=3,
                   marker="D" if held else "o")
        text = nice(k) + (" (held out)" if held else "")
        if k in lab_y:
            ax.annotate(text, (r[X], r[Y]), xytext=(x_lab, lab_y[k]), textcoords="data",
                        fontsize=7.5, color=INK2, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.7))
        else:
            ax.annotate(text, (r[X], r[Y]), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlabel("AC-hour degree-hours above 25 °C (°C·h)")
    ax.set_ylabel("AC-hour outdoor-air enthalpy excess (kJ/kg·h)")
    ax.set_title("a) Stations: heat vs heat + moisture of outdoor air, AC hours only (◇ = held out)",
                 loc="left", fontsize=9.5)
    idx = L.CLIMATE_INPUTS
    m = L.climate_index_correlation(clim, idx).abs().to_numpy()
    im = bx.imshow(m, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(idx)):
        for j in range(len(idx)):
            if np.isfinite(m[i, j]):
                bx.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if m[i, j] > 0.6 else INK)
    bx.set_xticks(range(len(idx)), idx, rotation=45, ha="right", fontsize=8)
    bx.set_yticks(range(len(idx)), idx, fontsize=8)
    bx.grid(False)
    fig.colorbar(im, ax=bx, shrink=0.8).set_label("|Pearson r| across the 13 stations")
    bx.set_title("b) The 4 climate inputs", loc="left", fontsize=9.5)
    fig.suptitle("F04  Climate of the 13 Sri Lankan stations (AC-hour indices, climate/ac_indices.py)",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, figdir, "F04_climate_space", w)


def f05_target_corr(df, cols, figdir, w):
    t = cols["targets"]
    m = df[t].rank().corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1)
    for i in range(len(t)):
        for j in range(len(t)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color=SURFACE if abs(m[i, j]) > 0.7 else INK)
    names = [LABEL[x] for x in t]
    ax.set_xticks(range(len(t)), names, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(t)), names, fontsize=7.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("Spearman ρ (pooled)")
    ax.set_title("F05  Target–target correlation", loc="left")
    save(fig, figdir, "F05_target_correlation", w)


def f06_input_target(rho, figdir, w):
    fig, ax = plt.subplots(figsize=(8.5, 8))
    m = rho.to_numpy(float)
    im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if abs(m[i, j]) >= 0.1:
                ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=6.5,
                        color=SURFACE if abs(m[i, j]) > 0.6 else INK)
    ax.set_xticks(range(m.shape[1]), [LABEL[c] for c in rho.columns], rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(m.shape[0]), rho.index, fontsize=7.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("mean within-station Spearman ρ")
    ax.set_title("F06  Design input → target, within station (|ρ| < 0.1 left blank). "
                 "Descriptive; judged directions: 2T.6 check D", loc="left", fontsize=9)
    save(fig, figdir, "F06_input_target_spearman", w)


def f07_parity(oof, summ, zones, figdir, w):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    s = summ.set_index("target")
    for ax, t in zip(axes, L.PRIMARY_TARGETS):
        g = oof[oof["target"] == t]
        for z in ZONE_ORDER:
            h = g[g["climate_key"].map(zones) == z]
            ax.scatter(h["y"], h["yhat"], s=6, alpha=0.5, color=ZONE_COLOR[z], label=z, linewidths=0)
        lo, hi = float(g[["y", "yhat"]].min().min()), float(g[["y", "yhat"]].max().max())
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1)
        r = s.loc[t]
        ax.set_title(f"{LABEL[t]}: R² {r['r2']:.3f} · design skill {r['design_skill']:.3f}", fontsize=9, loc="left")
        ax.set_xlabel(f"simulated ({unit(t)})")
        ax.set_ylabel("baseline RF out-of-fold prediction")
    axes[0].legend(fontsize=8, markerscale=3, loc="upper left")
    fig.suptitle("F07  Baseline random forest, 5-fold CV grouped by design_id (every point is predicted "
                 "by a model that never saw that design)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, figdir, "F07_rf_parity", w)


def f08_shap_groups(shares, figdir, w):
    groups = list(L.FEATURE_GROUPS)
    targets = list(shares.index)
    fig, ax = plt.subplots(figsize=(11, 5))
    left = np.zeros(len(targets))
    for k, g in enumerate(groups):
        v = shares[g].to_numpy()
        ax.barh(range(len(targets)), v, left=left, color=SERIES[k], edgecolor=SURFACE, linewidth=2, height=0.7,
                label=GROUP_LABEL[g])
        for i, (l0, vi) in enumerate(zip(left, v)):
            if vi >= 0.08:
                ax.text(l0 + vi / 2, i, f"{vi:.0%}", ha="center", va="center", fontsize=7, color=SURFACE)
        left += v
    ax.set_yticks(range(len(targets)), [LABEL[t] for t in targets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=7, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("F08  Share of mean |SHAP| by input group, per target", loc="left", pad=28)
    save(fig, figdir, "F08_shap_groups", w)


def f09_shap_station(per_station, order, figdir, w):
    ts = [t for t in L.PRIMARY_TARGETS if t in per_station]
    fig, axes = plt.subplots(1, len(ts), figsize=(14, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    axes = np.atleast_1d(axes)
    groups = L.DESIGN_GROUPS
    im = None
    for ax, t in zip(axes, ts):
        m = per_station[t].reindex(index=order, columns=groups)
        im = ax.imshow(m.to_numpy(float), cmap=SEQ, vmin=0, vmax=0.6, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color=SURFACE if v > 0.35 else INK)
        ax.set_xticks(range(len(groups)), [GROUP_LABEL[g] for g in groups], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(order)), [nice(c) for c in order], fontsize=8)
        ax.grid(False)
        ax.set_title(LABEL[t], fontsize=9.5, loc="left")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("share of design-driven |SHAP|")
    fig.suptitle("F09  Which passive lever matters where (stations hottest first)", x=0.01, ha="left")
    save(fig, figdir, "F09_shap_by_station", w)


def f10_learning(lc, figdir, w):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for k, t in enumerate(L.PRIMARY_TARGETS):
        g = lc[lc["target"] == t].sort_values("fraction")
        ax.plot(g["n_designs"], g["design_skill"], color=SERIES[k], marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label=LABEL[t])
        ax.annotate(f"{g['design_skill'].iloc[-1]:.3f}", (g["n_designs"].iloc[-1], g["design_skill"].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.axhline(L.DESIGN_SKILL_MIN, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ax.get_xlim()[0], L.DESIGN_SKILL_MIN, f" gate {L.DESIGN_SKILL_MIN}", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("training designs (grouped 5-fold CV)")
    ax.set_ylabel("design skill")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("F10  Learning curve: does skill still rise with more designs?", loc="left")
    save(fig, figdir, "F10_learning_curve", w)


def f11_shap_features(shap_imp, figdir, w):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, t in zip(axes, L.PRIMARY_TARGETS):
        imp = shap_imp[t].head(15)[::-1]
        colors = [SERIES[1] if c in L.CLIMATE_INPUTS else SERIES[0] for c in imp.index]
        ax.barh(range(len(imp)), imp.to_numpy(), color=colors, height=0.7)
        ax.set_yticks(range(len(imp)), imp.index, fontsize=8)
        ax.set_xlabel(f"mean |SHAP| ({unit(t)})")
        ax.set_title(LABEL[t], fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
    fig.suptitle("F11  Top 15 inputs by mean |SHAP| (orange = climate index; the 4 indices share one main signal "
                 "across 10 stations, so read them as a group, F08)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, figdir, "F11_shap_features", w)


# ═════════════════════════════════════════════════════════════════════════════
# Report
# ═════════════════════════════════════════════════════════════════════════════

def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else floatfmt.format(v)
        if isinstance(v, (list, tuple)):
            return ", ".join(map(str, v))
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(path: Path, M: dict, T: dict, figs: list, fast: bool):
    d = M["decision"]
    lines = [
        "# Phase 2T.7 — EDA report and dataset gate G-D (Study 2)", "",
        f"Generated {M['created_utc']} by `eda/run_eda.py`"
        f"{' **--fast (development only, not the official gate)**' if fast else ''}. "
        "Rules: `claude/Phase2T.7_Execution_Plan.md` §4–§5.",
        f"Dataset: `dataset_training.csv` sha256 `{M['dataset_sha256']['training'][:12]}…`, "
        f"`dataset_holdout.csv` `{M['dataset_sha256']['holdout'][:12]}…`. RF: {M['rf_params']}.", "",
        "## Gate and decision", "",
        f"- **Gate G-D: {d['gate']}**",
        f"- **Decision: {d['decision']}**: {d['reason']}",
        f"- Rule: {d['rule']}. Failed checks: {', '.join(d['failed_checks']) or 'none'}", "",
        "## Checks", "", md_table(T["checks"]), "",
        "## Baseline model: 5-fold CV grouped by design_id", "",
        "`r2` = pooled R² over all 4,000 runs. `station_only_r2` = R² of a 'model' that only knows the station "
        "average (how much of the spread is just the station). `design_skill` = 1 − SSE(model) / SSE(station "
        "average): the share of the design-driven differences the model explains (the main mark). "
        "`cv_rmse` = RMSE / mean.", "",
        md_table(T["summary"]), "",
        "### Within-station R² (primary targets; stations hottest first)", "", md_table(T["within"]), "",
        "### Random 80/20 split vs grouped CV (anchor leakage gap)", "", md_table(T["leak"]), "",
        "### Learning curve (for the decision rule)", "", md_table(T["learning"]), "",
        "## Coverage", "",
        f"- C1: {T['c1']}", f"- C2: {T['c2']}", "",
        "### Holdout inputs inside the training range (descriptive, E1)", "", md_table(T["hold_range"]), "",
        "### Held-out stations: climate inputs inside the training range (descriptive, E1)", "",
        "Share of holdout rows whose 4 AC-hour climate indices lie inside the training min-max "
        "(1.0 = every held-out station is an interpolation case).", "",
        md_table(T["hold_climate_range"]), "",
        "## SHAP: share of mean |SHAP| by input group", "", md_table(T["shares"], "{:.1%}"), "",
        "## Largest out-of-fold errors (top 5 per primary target; all 20 in top_residuals.csv)", "",
        md_table(T["resid"]), "",
        "Each must be physically explainable; record the explanation in the 2T.7 plan.", "",
        "## Figures", "", *[f"- `figures/{f}.png` / `.pdf`" for f in figs], "",
        "## Environment", "", "```", json.dumps(M["environment"], indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def environment() -> dict:
    import scipy, sklearn, shap   # noqa: E401
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "shap": shap.__version__, "matplotlib": matplotlib.__version__}


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sub-task 2T.7 EDA and dataset gate G-D (Study 2)")
    ap.add_argument("--fast", action="store_true", help="development only: 50 trees, small SHAP sample")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--dataset", type=Path, default=L.DATASET_DIR, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    t0 = time.time()
    rf = L.RF_PARAMS_FAST if a.fast else L.RF_PARAMS
    shap_n_primary = L.SHAP_PER_STATION_FAST if a.fast else L.SHAP_PER_STATION
    shap_n_secondary = 10 if a.fast else L.SHAP_PER_STATION_SECONDARY
    out, figdir = a.out, a.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    style()

    def step(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    step("load (sha256-verified)")
    df, cols, sha_tr = L.load_split("training", a.dataset)
    hold, _, sha_ho = L.load_split("holdout", a.dataset)
    diag, _, _ = L.load_split("diagnostics", a.dataset)
    manifest = L.load_manifest(a.dataset)
    order = L.station_order(df)
    both = pd.concat([df, hold])
    clim = both.groupby("climate_key")[["eebc_zone", *L.CLIMATE_INPUTS]].first()
    clim["role"] = ["training" if k in set(df.climate_key) else "holdout" for k in clim.index]
    zones = clim["eebc_zone"].to_dict()
    bounds = L.design_bounds()
    checks = [L.check_rows(df, hold), L.check_assembly(manifest)]

    step("B coverage")
    cov = L.coverage_uniformity(df, cols["design_inputs"], bounds)
    cor = L.input_correlation(df, cols["design_inputs"])
    c1, c2 = L.check_coverage(cov), L.check_correlation(cor)
    checks += [c1, c2]
    hold_range = L.holdout_range_check(df, hold, cols["design_inputs"])
    hold_climate_range = L.holdout_range_check(df, hold, cols["climate_inputs"])

    step("C relations")
    rho = L.input_target_spearman(df, cols["design_inputs"], cols["targets"])

    step(f"D grouped CV ({rf['n_estimators']} trees x {L.N_FOLDS} folds x {len(cols['targets'])} targets)")
    oof = L.cv_grouped(df, cols["inputs"], cols["targets"], params=rf)
    summ, per = L.evaluate_predictions(oof)
    checks += L.signal_checks(summ, cols["primary_targets"], cols["secondary_targets"])
    step("D random 80/20 split (leakage gap)")
    oof_r = L.cv_random(df, cols["inputs"], cols["targets"], params=rf)
    summ_r, _ = L.evaluate_predictions(oof_r)
    step("F learning curve (primary targets)")
    lc = L.learning_curve_skill(df, cols["inputs"], cols["primary_targets"], params=rf)
    decision = L.decide(checks, lc)

    step("E SHAP")
    shap_imp, shares, per_station = {}, {}, {}
    for t in cols["targets"]:
        n = shap_n_primary if t in cols["primary_targets"] else shap_n_secondary
        sample = L.stratified_sample(df, n)
        model = L.fit_full(df, cols["inputs"], t, params=rf)
        sv = L.shap_values(model, sample[cols["inputs"]])
        gs = L.shap_grouped(sv)
        shap_imp[t] = L.shap_importance(sv)
        shares[t] = L.shap_share(gs)
        if t in cols["primary_targets"]:
            per_station[t] = L.shap_design_share_by_station(gs, sample["climate_key"])
        step(f"   SHAP {t} ({len(sample)} rows)")
    shares_df = pd.DataFrame(shares).T.reindex(columns=list(L.FEATURE_GROUPS))

    step("figures")
    figs: list[str] = []
    f01_targets(df, hold, order, zones, figdir, figs)
    f02_inputs(df, hold, cols, bounds, figdir, figs)
    f03_correlation(df, cols, figdir, figs)
    f04_climate(clim, figdir, figs)
    f05_target_corr(df, cols, figdir, figs)
    f06_input_target(rho, figdir, figs)
    f07_parity(oof, summ, zones, figdir, figs)
    f08_shap_groups(shares_df, figdir, figs)
    f09_shap_station(per_station, order, figdir, figs)
    f10_learning(lc, figdir, figs)
    f11_shap_features(shap_imp, figdir, figs)

    step("write outputs")
    resid = L.top_residuals(oof, diag, cols["primary_targets"], n=20)
    resid.to_csv(out / "top_residuals.csv", index=False)
    pd.concat([oof, oof_r], ignore_index=True).to_csv(out / "cv_predictions.csv", index=False)
    leak = summ[["target", "r2", "design_skill"]].merge(
        summ_r[["target", "r2", "design_skill"]], on="target", suffixes=("_grouped", "_random"))
    leak["r2_gap"] = leak["r2_random"] - leak["r2_grouped"]
    leak["skill_gap"] = leak["design_skill_random"] - leak["design_skill_grouped"]
    within = per[per["target"].isin(cols["primary_targets"])].pivot(index="climate_key", columns="target",
                                                                    values="r2")
    within = within.reindex(index=order, columns=cols["primary_targets"]).reset_index()
    checks_df = pd.DataFrame([{"id": c.id, "check": c.name, "severity": c.severity, "status": c.status,
                               "detail": c.detail} for c in checks])
    M = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fast": a.fast,
         "dataset_sha256": {"training": sha_tr, "holdout": sha_ho}, "rf_params": rf,
         "shap_rows_per_station": {"primary": shap_n_primary, "secondary": shap_n_secondary},
         "thresholds": {"r2_pooled_min": L.R2_POOLED_MIN, "design_skill_min": L.DESIGN_SKILL_MIN,
                        "ks_alpha": L.KS_ALPHA, "input_corr_max": L.INPUT_CORR_MAX},
         "decision": decision, "gate": decision["gate"], "checks": checks_df.to_dict("records"),
         "station_order": order,
         "signal_grouped": summ.to_dict("records"), "signal_random": summ_r.to_dict("records"),
         "leakage_gap": leak.to_dict("records"), "per_station": per.to_dict("records"),
         "learning_curve": lc.to_dict("records"), "coverage_min_p": float(cov["p"].min()),
         "coverage_flagged": c1.data.get("flagged", []), "input_corr": cor.to_dict("records"),
         "holdout_range": hold_range.to_dict("records"),
         "holdout_climate_range": hold_climate_range.to_dict("records"),
         "input_target_spearman": rho.round(4).to_dict("index"),
         "climate_index_corr": L.climate_index_correlation(clim, L.CLIMATE_INPUTS).round(4).to_dict("index"),
         "shap_importance": {t: s.to_dict() for t, s in shap_imp.items()},
         "shap_group_share": shares_df.to_dict("index"),
         "shap_design_share_by_station": {t: m.to_dict("index") for t, m in per_station.items()},
         "figures": figs, "environment": environment(), "runtime_s": round(time.time() - t0, 1)}
    (out / "eda_metrics.json").write_text(json.dumps(M, indent=2, default=_json_default), encoding="utf-8")
    T = {"checks": checks_df,
         "summary": summ[["target", "r2", "station_only_r2", "design_skill", "within_r2_mean", "within_r2_min",
                          "worst_station", "mae", "rmse", "cv_rmse"]],
         "within": within, "leak": leak, "learning": lc, "c1": c1.detail, "c2": c2.detail,
         "hold_range": hold_range, "hold_climate_range": hold_climate_range,
         "shares": shares_df.reset_index().rename(columns={"index": "target"}),
         "resid": resid.groupby("target", sort=False).head(5)[
             [c for c in ("target", "run_id", "y", "yhat", "abs_err", "sim_n_floors", "unmet_cool_h",
                          "outlier_targets", "band_exception") if c in resid.columns]]}
    write_report(out / "eda_report.md", M, T, figs, a.fast)
    step(f"done -> {out}")
    print(f"\nGATE G-D: {decision['gate']}   DECISION: {decision['decision']}\n  {decision['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
