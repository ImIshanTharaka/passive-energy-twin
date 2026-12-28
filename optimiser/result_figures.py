#!/usr/bin/env python3
"""
result_figures.py - the four figures of RQ2 (step 4.4), from saved files only. Labels are plain: no step, mark or decision codes.

    tradeoff_by_site       construction cost against electricity, new buildings and retrofits, with the comparison offices
    electricity_savings    electricity of typical, code-minimum and recommended offices, cooling and the rest (EnergyPlus)
    model_vs_energyplus    electricity predicted by the model against EnergyPlus
    changed_assumptions    extra life-cycle cost of keeping our design when one assumption changes

    ./venv/bin/python optimiser/result_figures.py [--dev]      -> outputs/figures/*.png and *.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optimiser.search import OUT, PROJECT
from optimiser.settings import load_study
from optimiser.verify import OFFICES, ROLES
from optimiser.what_if import EXTRA_MAX_PCT

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"                   # same colours as the Phase 3 figures
INK, INK2, AXIS, GRID, MUTED = "#191919", "#666666", "#8a8a85", "#e4e3dd", "#b5b4ae"
SITE = {"colombo": "Colombo", "jaffna": "Jaffna", "kandy": "Kandy", "nuwara_eliya": "Nuwara Eliya"}
OFFICE = {"typical": "Typical office", "code_minimum": "Code-minimum office", "recommended": "Recommended design"}


def site_name(key: str) -> str:
    return SITE.get(key, key.replace("_", " ").title())


def case_name(c: dict) -> str:
    extra = ", free windows" if "free_windows" in c else ", prescriptive rules" if c["path"] == "prescriptive" else ""
    return f"{site_name(c['site'])}, {c['mode'] if c['mode'] == 'retrofit' else 'new'}{extra}"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelcolor": INK2,
                         "text.color": INK, "pdf.fonttype": 42})
    return plt


def _style(ax, grid: str = "both") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, d: Path, name: str, plt) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def tradeoff(designs: pd.DataFrame, lists: dict[str, pd.DataFrame], main: list[dict], d: Path, plt) -> None:
    sites = list(dict.fromkeys(c["site"] for c in main))
    fig, axes = plt.subplots(2, len(sites), figsize=(3.1 * len(sites), 5.8), squeeze=False)
    for c in main:
        ax = axes[0 if c["mode"] == "new" else 1, sites.index(c["site"])]
        g, lst = designs[designs["case"] == c["id"]].set_index("role"), lists[c["id"]]
        x = lambda r: r["construction_cost"] / 1000  # noqa: E731
        ax.plot(x(lst), lst["electricity_kwh_m2"], color=MUTED, linewidth=2, label="Best trade-offs (model)", zorder=2)
        others = g.loc[[r for r in ROLES if r != "recommended"]]
        ax.scatter(x(others), others["ep_electricity_kwh_m2"], s=34, color=BLUE, edgecolor="white", linewidth=0.8,
                   label="Other checked designs (EnergyPlus)", zorder=4)
        rec, typ, low = g.loc["recommended"], g.loc["typical"], g.loc["code_minimum"]
        ax.scatter(x(rec), rec["ep_electricity_kwh_m2"], s=130, marker="*", color=GREEN, edgecolor="white", linewidth=0.8,
                   label="Recommended design (EnergyPlus)", zorder=5)
        ax.scatter(x(typ), typ["ep_electricity_kwh_m2"], s=46, marker="s", color=ORANGE, edgecolor="white", linewidth=0.8,
                   label="Typical office (EnergyPlus)", zorder=4)
        ax.axhline(low["ep_electricity_kwh_m2"], color=INK2, linewidth=1, linestyle="--", label="Code-minimum office (EnergyPlus)", zorder=1)
        ax.set_title(f"{site_name(c['site'])}, {'new building' if c['mode'] == 'new' else 'retrofit'}")
        ax.margins(0.08)
        _style(ax)
    for row in axes:
        row[0].set_ylabel("Electricity (kWh/m² per year)")
    for ax in axes[1]:
        ax.set_xlabel("Construction cost (thousand Rs/m²)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.6)
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    _save(fig, d, "tradeoff_by_site", plt)


def electricity_savings(designs: pd.DataFrame, main: list[dict], d: Path, plt) -> None:
    modes = [m for m in ("new", "retrofit") if any(c["mode"] == m for c in main)]
    fig, axes = plt.subplots(1, len(modes), figsize=(5.4 * len(modes), 3.8), sharey=True, squeeze=False)
    shade = {"typical": MUTED, "code_minimum": AXIS, "recommended": BLUE}
    for ax, mode in zip(axes[0], modes):
        cases = [c for c in main if c["mode"] == mode]
        for i, c in enumerate(cases):
            g = designs[designs["case"] == c["id"]].set_index("role")
            for j, role in enumerate([*OFFICES, "recommended"]):
                total, cool = g.loc[role, "ep_electricity_kwh_m2"], g.loc[role, "ep_cooling_electricity_kwh_m2"]
                pos = i + (j - 1) * 0.27
                ax.bar(pos, cool, 0.24, color=shade[role], label=OFFICE[role] if i == 0 else None, zorder=2)
                ax.bar(pos, total - cool, 0.24, bottom=cool, color=shade[role], alpha=0.35, edgecolor="white", linewidth=1.2, zorder=2)
                ax.text(pos, total + 1, f"{total:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(range(len(cases)), [site_name(c["site"]) for c in cases])
        ax.set_title("New building" if mode == "new" else "Retrofit")
        _style(ax, "y")
        ax.tick_params(axis="x", length=0)
    axes[0, 0].set_ylabel("Electricity (kWh/m² per year)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    fig.text(0.5, -0.115, "Solid part: cooling. Pale part: lights and equipment. All values from EnergyPlus.", ha="center", fontsize=8, color=INK2)
    _save(fig, d, "electricity_savings", plt)


def model_vs_energyplus(designs: pd.DataFrame, limit: float, d: Path, plt) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    a, b = designs["ep_electricity_kwh_m2"], designs["electricity_kwh_m2"]
    lo, hi = min(a.min(), b.min()) - 3, max(a.max(), b.max()) + 3
    line = np.array([lo, hi])
    ax.fill_between(line, line * (1 - limit / 100), line * (1 + limit / 100), color="#eef3fb", label=f"Within ±{limit:g} %", zorder=0)
    ax.plot(line, line, color=MUTED, linewidth=1.2, zorder=1)
    for mask, color, marker, label in ((designs["role"].isin(ROLES), BLUE, "o", "Designs found by the search"),
                                       (designs["role"].isin(OFFICES), ORANGE, "s", "Comparison offices")):
        ax.scatter(a[mask], b[mask], s=34, color=color, marker=marker, edgecolor="white", linewidth=0.8, label=label, zorder=3)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="EnergyPlus (kWh/m² per year)", ylabel="Fast model (kWh/m² per year)")
    ax.set_title("Electricity: fast model against EnergyPlus")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    _save(fig, d, "model_vs_energyplus", plt)


def changed_assumptions(w: pd.DataFrame, cases: list[dict], d: Path, plt) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    wide = w.pivot(index="label", columns="case", values="extra_pct").loc[w["label"].drop_duplicates(), [c["id"] for c in cases]]
    v = wide.to_numpy()
    other = (w["our_glass"] != w["best_glass"]).groupby([w["label"], w["case"]]).first().unstack().loc[wide.index, wide.columns].to_numpy()
    fig, ax = plt.subplots(figsize=(0.82 * v.shape[1] + 2.6, 0.36 * v.shape[0] + 1.6))
    top = max(EXTRA_MAX_PCT, float(v.max()))
    ax.pcolormesh(v, cmap=LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#8fbcf0", "#1c5fae"]), vmin=0, vmax=top, edgecolor="white", linewidth=2)
    for (i, j), x in np.ndenumerate(v):
        ax.text(j + 0.5, i + 0.5, f"{x:.2f}{'*' if other[i, j] else ''}", ha="center", va="center", fontsize=8,
                color="white" if x > 0.6 * top else INK, fontweight="bold" if x > EXTRA_MAX_PCT else "normal")
    ax.set_xticks(np.arange(v.shape[1]) + 0.5, [case_name(c) for c in cases], rotation=35, ha="right")
    ax.set_yticks(np.arange(v.shape[0]) + 0.5, wide.index)
    ax.invert_yaxis()
    ax.tick_params(length=0, colors=INK2, labelsize=8)
    ax.spines[:].set_visible(False)
    ax.set_title("Extra life-cycle cost (%) of keeping the recommended design")
    fig.text(0.5, -0.0, f"* another glass would be the best one. Accepted limit: {EXTRA_MAX_PCT:g} %.", ha="center", va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, d, "changed_assumptions", plt)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: figures of the results")
    ap.add_argument("--dev", action="store_true", help="from the dev outputs (never a result)")
    a = ap.parse_args(argv)
    from optimiser.verify import ERROR_MAX_PCT
    tag = "_dev" if a.dev else ""
    designs = pd.read_csv(OUT / f"verify{tag}" / "designs.csv")
    w = pd.read_csv(OUT / f"what_if{tag}" / "what_if.csv")
    have = set(designs["case"])
    cases = [c for c in load_study()["cases"] if c["id"] in have]
    main_cases = [c for c in cases if "free_windows" not in c and c["path"] == "ettv"]
    lists = {c["id"]: pd.read_csv(OUT / f"search{tag}" / c["id"] / "list.csv") for c in main_cases}
    d, plt = OUT / f"figures{tag}", _plt()
    tradeoff(designs, lists, main_cases, d, plt)
    electricity_savings(designs, main_cases, d, plt)
    model_vs_energyplus(designs, ERROR_MAX_PCT, d, plt)
    changed_assumptions(w[w["case"].isin(have)], cases, d, plt)
    print(f"4 figures (PNG and PDF) -> {d.relative_to(PROJECT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
