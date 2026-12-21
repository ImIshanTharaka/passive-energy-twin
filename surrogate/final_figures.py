"""
final_figures.py - Phase 3T.7 figures from the saved final-test tables (never reads the holdout file itself).

Four figures (PNG + PDF), descriptive labels only (no step, gate or decision codes):
    final_parity                 predicted vs EnergyPlus, 4 targets, the three exam parts in three colours
    final_skill_practice_vs_exam design skill: practice tests (grouped cross-validation) vs new designs
    final_range_coverage         90 % range coverage per station (known-station ranges at the 10 training stations,
                                 new-site ranges at the 3 held-out stations)
    final_new_station_error      error at each held-out station next to the same models' leave-one-station-out error

    ./venv/bin/python surrogate/final_test.py --stage figures [--dev]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import final_test as FT

TARGETS = FT.TARGETS
PRIMARY = FT.JUDGED_PRIMARY
SHORT, UNIT = FT.SHORT, FT.UNIT
BATCH_COLOR = {"holdout_id": "#257de0", "holdout_ood": "#f47230", "holdout_both": "#00b894"}
BATCH_LABEL = {"holdout_id": "New designs, known stations", "holdout_ood": "Known designs, new stations",
               "holdout_both": "New designs, new stations"}
PRACTICE, EXAM = "#8a8a85", "#257de0"
INK, INK2, AXIS, GRID, MUTED, BAND = "#191919", "#666666", "#8a8a85", "#e4e3dd", "#b5b4ae", "#eef3fb"
STATION_NAME = {"badulla": "Badulla", "kurunegala": "Kurunegala", "mannar": "Mannar", "batticaloa": "Batticaloa",
                "colombo": "Colombo", "diyatalawa": "Diyatalawa", "galle": "Galle", "hambantota": "Hambantota",
                "jaffna": "Jaffna", "kandy": "Kandy", "nuwara_eliya": "Nuwara Eliya", "ratnapura": "Ratnapura",
                "trincomalee": "Trincomalee"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.labelcolor": INK2, "text.color": INK})
    return plt


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _save(fig, d: Path, name: str) -> list[Path]:
    out = []
    for ext in ("png", "pdf"):
        p = d / f"{name}.{ext}"
        if p.exists():
            p.chmod(0o644)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        out.append(p)
    return out


def _name(k: str) -> str:
    return STATION_NAME.get(k, k.replace("_", " ").title())


def parity(lf: pd.DataFrame, d: Path, plt) -> list[Path]:
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4))
    for ax, t in zip(axes, TARGETS):
        g = lf[lf.target == t]
        lo, hi = float(min(g.y.min(), g.yhat.min())), float(max(g.y.max(), g.yhat.max()))
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, linewidth=1, zorder=1)
        for b in FT.BATCH_ORDER:
            gb = g[g.batch == b]
            ax.scatter(gb.y, gb.yhat, s=12, color=BATCH_COLOR[b], edgecolor="white", linewidth=0.4, alpha=0.85,
                       label=BATCH_LABEL[b], zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_title(SHORT[t])
        ax.set_xlabel(f"EnergyPlus ({UNIT[t]})")
        ax.set_ylabel(f"Surrogate ({UNIT[t]})" if t == TARGETS[0] else "")
        _style(ax, "both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.suptitle("Final surrogate models on the sealed test runs", fontweight="bold", y=1.02)
    out = _save(fig, d, "final_parity")
    plt.close(fig)
    return out


def skill(s3: pd.DataFrame, d: Path, plt) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = np.arange(len(TARGETS))
    s = s3.set_index("target").loc[TARGETS]
    lo = min(0.85, float(s[["holdout_design_skill", "cv_design_skill"]].min().min()) - 0.01)
    ax.axhline(FT.S3_SKILL_MIN, color=INK2, linewidth=1, linestyle="--", zorder=1)
    ax.text(len(TARGETS) - 0.45, FT.S3_SKILL_MIN + 0.002, f"pass mark {FT.S3_SKILL_MIN:.2f} (primary targets)",
            color=INK2, fontsize=7.5, ha="right", va="bottom")
    ax.scatter(x - 0.1, s["cv_design_skill"], s=60, color=PRACTICE, edgecolor="white", linewidth=1,
               label="Practice tests (cross-validation, 4,000 runs)", zorder=3)
    ax.scatter(x + 0.1, s["holdout_design_skill"], s=60, color=EXAM, edgecolor="white", linewidth=1,
               label="New designs at known stations (200 sealed runs)", zorder=3)
    for i, t in enumerate(TARGETS):
        ax.text(i + 0.18, s.at[t, "holdout_design_skill"], f"{s.at[t, 'holdout_design_skill']:.3f}", fontsize=7.5,
                color=INK, va="center")
    ax.set_xticks(x, [SHORT[t] for t in TARGETS])
    ax.set_xlim(-0.5, len(TARGETS) - 0.3)
    ax.set_ylim(lo, 1.006)
    ax.set_ylabel("Design skill (share of design-driven\ndifferences explained)")
    _style(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    ax.set_title("Accuracy on new designs vs the practice tests")
    out = _save(fig, d, "final_skill_practice_vs_exam")
    plt.close(fig)
    return out


def coverage(lf: pd.DataFrame, d: Path, plt) -> list[Path]:
    cov = lf.assign(kind=np.where(lf.batch == "holdout_id", "known", "new")) \
            .groupby(["target", "kind", "climate_key"])["covered"].mean().reset_index()
    known = sorted(cov[cov.kind == "known"].climate_key.unique(), key=_name)
    new = sorted(cov[cov.kind == "new"].climate_key.unique(), key=_name)
    order = [("known", k) for k in known] + [("new", k) for k in new]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, t in zip(axes, TARGETS):
        g = cov[cov.target == t].set_index(["kind", "climate_key"])["covered"]
        ax.axhspan(*FT.S7_BAND, color=BAND, zorder=0)
        ax.axhline(0.90, color=INK2, linewidth=0.8, linestyle="--", zorder=1)
        xs = np.arange(len(order))
        for i, (kind, k) in enumerate(order):
            col = BATCH_COLOR["holdout_id"] if kind == "known" else BATCH_COLOR["holdout_ood"]
            ax.scatter(i, g.loc[(kind, k)], s=40, color=col, edgecolor="white", linewidth=0.8, zorder=3,
                       label=("Known-station range, new designs (20 per station)" if kind == "known"
                              else "New-site range, new stations (120 per station)"))
        ax.axvline(len(known) - 0.5, color=GRID, linewidth=1)
        ax.set_xticks(xs, [_name(k) for _, k in order], rotation=60, ha="right", fontsize=7)
        ax.set_ylim(-0.02, 1.04)
        ax.set_title(SHORT[t])
        _style(ax)
    axes[0].set_ylabel("Share of runs inside the 90 % range")
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.24),
               fontsize=8)
    fig.suptitle("90 % prediction ranges on the sealed test runs (shaded: 0.85–0.95)", fontweight="bold", y=1.02)
    out = _save(fig, d, "final_range_coverage")
    plt.close(fig)
    return out


def new_station_error(s4: pd.DataFrame, loco: pd.DataFrame, d: Path, plt) -> list[Path]:
    fig, axes = plt.subplots(1, len(PRIMARY), figsize=(11, 3.3))
    li = loco[loco.subset == "interpolation"]
    for ax, t in zip(axes, PRIMARY):
        lt = li[li.target == t].sort_values("mape_pct")
        ht = s4[s4.target == t].sort_values("mape_pct")
        ax.scatter(np.zeros(len(lt)), lt.mape_pct, s=36, color=MUTED, edgecolor="white", linewidth=0.8, zorder=2,
                   label="Training station left out of training (9 stations)")
        for k, r in lt.iterrows():
            if r.mape_pct == lt.mape_pct.max():
                ax.text(0.08, r.mape_pct, _name(r.climate_key), fontsize=7, color=INK2, va="center")
        ax.scatter(np.ones(len(ht)), ht.mape_pct, s=46, color=BATCH_COLOR["holdout_ood"], edgecolor="white",
                   linewidth=0.8, zorder=3, label="Held-out station, final models (120 designs each)")
        mark = FT.S4_MAPE_MAX[t]
        ymax = max(mark, lt.mape_pct.max(), ht.mape_pct.max()) * 1.15
        last = -1e9
        for r in ht.itertuples():                      # labels pushed apart so close dots stay readable
            y = max(r.mape_pct, last + 0.055 * ymax)
            ax.text(1.08, y, _name(r.station), fontsize=7.5, color=INK, va="center")
            last = y
        ax.axhline(mark, color=INK2, linewidth=1, linestyle="--", zorder=1)
        ax.text(-0.35, mark, f"limit {mark:.0f} %", color=INK2, fontsize=7.5, va="bottom")
        ax.set_xticks([0, 1], ["Leave one station out\n(practice)", "Held-out stations\n(sealed test)"])
        ax.set_xlim(-0.4, 1.6)
        ax.set_ylim(0, ymax)
        ax.set_title(SHORT[t])
        _style(ax)
    axes[0].set_ylabel("Mean absolute error (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    fig.suptitle("Error at weather stations the models never saw", fontweight="bold", y=1.02)
    out = _save(fig, d, "final_new_station_error")
    plt.close(fig)
    return out


def make_all(dev: bool, log=print) -> list[Path]:
    d = FT.out_dir(dev)
    plt = _plt()
    lf = pd.read_csv(d / "predictions.csv.gz")
    s3 = pd.read_csv(d / "s3_new_designs.csv")
    s4 = pd.read_csv(d / "s4_new_stations.csv")
    loco = pd.read_csv(d / "loco_reference.csv")
    out = parity(lf, d, plt) + skill(s3, d, plt) + coverage(lf, d, plt) + new_station_error(s4, loco, d, plt)
    log(f"figures: {len(out)} files in {d}")
    return out
