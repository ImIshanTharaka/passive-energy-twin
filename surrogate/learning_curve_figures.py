"""
learning_curve_figures.py - figures for 3T.5b (learning curve), drawn from results.csv only.

    LC1  design skill (new designs at the training stations) vs share of training designs, one line per
         target, whiskers = min-max over the 3 random draws, dashed line at the 0.90 minimum.
    LC2  median |station bias| at a station left out of training vs share of training designs
         (9 stations inside the training range).

Static PNG + PDF for the thesis. Colour and marker per target as in the prediction-range figures (palette
slots 1-4, fixed order); labels are descriptive (no internal step numbers or codes); summary.md holds the
table view.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from surrogate.config import CONFIG  # noqa: E402
from surrogate.learning_curve import SHORT, summary_table  # noqa: E402

ORDER = ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2", "lighting_kwh_m2"]
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))   # same slots as the range figures
MARKERS = dict(zip(ORDER, ["o", "s", "^", "D"]))
MODEL = {"cooling_total_kwh_m2": "neural network", "eui_kwh_m2": "neural network",
         "lighting_kwh_m2": "neural network", "peak_cooling_w_m2": "XGBoost"}
INK, INK2, AXIS, GRID = "#191919", "#666666", "#8a8a85", "#e4e3dd"
SKILL_MIN = float(CONFIG["selection"]["primary_skill_min"])            # 0.90 (M10)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _xticks(ax, tab: pd.DataFrame):
    fr = sorted(tab["frac"].unique())
    runs = tab.groupby("frac")["n_train_rows"].mean()
    ax.set_xticks([f * 100 for f in fr])
    ax.set_xticklabels([f"{f:.0%}\n(~{int(round(runs[f], -1)):,} runs)" for f in fr])
    ax.set_xlim(18, 107)
    ax.set_xlabel("Share of the training designs used to fit the model", color=INK, fontsize=9)


def _lines(ax, tab: pd.DataFrame, targets: list[str]):
    for i, t in enumerate(targets):
        g = tab[tab["target"] == t].sort_values("frac")
        x = g["frac"] * 100 + (i - (len(targets) - 1) / 2) * 0.8          # small offset so whiskers do not overlap
        ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], color=COLORS[t],
                    marker=MARKERS[t], markersize=5, linewidth=1.6, capsize=2.5, elinewidth=1,
                    label=f"{SHORT[t]} ({MODEL[t]})")


def _total_runs() -> int:
    """Training runs in the dataset (4,000): the final models are fitted on all of them."""
    from surrogate import cv
    df, _ = cv.load_training()
    return len(df)


def _note(fig, tab: pd.DataFrame, how: str):
    """Footnote: what '100 %' means (the training part of each test split, not all runs)."""
    full = int(round(tab.loc[tab["frac"] == tab["frac"].max(), "n_train_rows"].mean()))
    fig.text(0.01, 0.012, f"100 % = {full:,} runs: the training part of each test split ({how}).\n"
             f"The final models are fitted on all {_total_runs():,} runs.",
             color=INK2, fontsize=7, ha="left", va="bottom")


def _save(fig, d: Path, name: str, bottom: float = 0.0) -> list[Path]:
    fig.tight_layout(rect=(0, bottom, 1, 1))
    out = []
    for ext in ("png", "pdf"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        out.append(p)
    plt.close(fig)
    return out


def lc1(d: Path, res: pd.DataFrame) -> list[Path]:
    tab = summary_table(res, "grouped", "design_skill")
    targets = [t for t in ORDER if t in set(tab["target"])]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    _style(ax)
    _lines(ax, tab, targets)
    ax.axhline(SKILL_MIN, color=INK2, linestyle="--", linewidth=1)
    ax.text(19, SKILL_MIN + 0.002, f"minimum accepted ({SKILL_MIN:.2f})", color=INK2, fontsize=7.5, va="bottom")
    ax.set_ylim(min(SKILL_MIN - 0.01, float(tab["min"].min()) - 0.005), 1.0)
    ax.set_ylabel("Design skill (new designs, known stations)", color=INK, fontsize=9)
    _xticks(ax, tab)
    ax.set_title("Accuracy of the final models vs amount of training data", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    _note(fig, tab, "designs split into 5 groups; train on 4, test on the 5th")
    return _save(fig, d, "LC1_design_skill_vs_data", bottom=0.07)


def lc2(d: Path, res: pd.DataFrame) -> list[Path]:
    if not (res["scheme"] == "loco").any():
        return []
    tab = summary_table(res, "loco", "loco_median_abs_bias_pct")
    targets = [t for t in ORDER if t in set(tab["target"])]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    _style(ax)
    _lines(ax, tab, targets)
    ax.set_ylim(0, float(tab["max"].max()) * 1.6)                         # room for the legend above the lines
    ax.set_ylabel("Median error of the station average (%)\nstation left out of training", color=INK, fontsize=9)
    _xticks(ax, tab)
    ax.set_title("Accuracy at a new site vs amount of training data (same 10 stations)", color=INK,
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    _note(fig, tab, "one station's 400 runs left out for testing; train on the other 9 stations")
    return _save(fig, d, "LC2_new_site_error_vs_data", bottom=0.07)


def make_all(d: Path, res: pd.DataFrame) -> list[Path]:
    return lc1(d, res) + lc2(d, res)
