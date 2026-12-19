"""
uncertainty_figures.py - figures for 3T.5 (prediction ranges), drawn from the saved tables only.

    coverage_per_station   share of designs whose EnergyPlus value lies inside the 90 % range, per station,
                           for the known-station range and the new-site range (chosen form)
    width_per_station      median width of the range as % of the prediction, same layout

Static images (PNG + PDF) for the thesis: colour per target from the validated categorical palette
(slots 1-4, fixed order) plus a marker shape per target, so identity never rests on colour alone; the
report's tables are the table view. Labels are descriptive (no internal step numbers or codes).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from surrogate.uncertainty import BAND, LEVEL, SHORT, TARGETS  # noqa: E402

COLORS = dict(zip(TARGETS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))   # palette slots 1-4 (light)
MARKERS = dict(zip(TARGETS, ["o", "s", "^", "D"]))
INK, INK2, AXIS, GRID, BAND_FILL = "#191919", "#666666", "#8a8a85", "#e4e3dd", "#ececea"
PANELS = [("standard", "Known station, new design"),
          ("new_site", "New site (station left out of training)")]
PRETTY = {"nuwara_eliya": "Nuwara Eliya", "trincomalee": "Trincomalee", "hambantota": "Hambantota",
          "batticaloa": "Batticaloa", "jaffna": "Jaffna", "colombo": "Colombo", "galle": "Galle",
          "ratnapura": "Ratnapura", "kandy": "Kandy", "diyatalawa": "Diyatalawa"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def station_order(ps: pd.DataFrame) -> list[str]:
    """Hottest to coolest (training data, AC-hour degree-hours above 25 °C)."""
    from surrogate import benchmark as B
    order = B.station_heat_order()
    present = set(ps["climate_key"])
    return [s for s in order if s in present]


def _dot_panels(ps: pd.DataFrame, value: str, ylabel: str, ylim, band: bool, name: str, d: Path) -> Path:
    sub = ps[ps["chosen"] & ps["range_type"].isin([p for p, _ in PANELS])]
    order = station_order(sub)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True,
                             gridspec_kw={"width_ratios": [10, 9]})
    offs = {t: (i - (len(TARGETS) - 1) / 2) * 0.16 for i, t in enumerate(TARGETS)}
    for ax, (rt, title) in zip(axes, PANELS):
        _style(ax)
        g = sub[sub["range_type"] == rt]
        stations = [s for s in order if s in set(g["climate_key"])]
        if band:
            ax.axhspan(BAND[0], BAND[1], color=BAND_FILL, zorder=0, linewidth=0)
            ax.axhline(LEVEL, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        for t in TARGETS:
            r = g[g["target"] == t].set_index("climate_key").reindex(stations)
            x = [i + offs[t] for i in range(len(stations))]
            ax.scatter(x, r[value], s=34, marker=MARKERS[t], color=COLORS[t], edgecolor="white",
                       linewidth=1.2, zorder=3, label=SHORT[t])
        ax.set_xticks(range(len(stations)), [PRETTY.get(s, s) for s in stations], rotation=35, ha="right",
                      fontsize=8, color=INK2)
        ax.set_xlim(-0.6, len(stations) - 0.4)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("Stations, hottest → coolest", fontsize=8.5, color=INK2)
    axes[0].set_ylabel(ylabel, fontsize=8.5, color=INK2)
    axes[0].set_ylim(*ylim)
    if band:
        axes[0].text(-0.5, BAND[1] + 0.005, f"target band {BAND[0]:.2f}–{BAND[1]:.2f}", fontsize=7,
                     color=INK2, va="bottom")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(TARGETS), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return d / f"{name}.png"


def make_all(d: Path) -> list[Path]:
    ps = pd.read_csv(d / "coverage_per_station.csv")
    lo = min(0.5, float(ps.loc[ps["chosen"], "coverage"].min()) - 0.05)
    out = [_dot_panels(ps, "coverage", f"Share of designs inside the {LEVEL:.0%} range", (max(lo, 0.0), 1.02),
                       True, "coverage_per_station", d)]
    hi = float(ps.loc[ps["chosen"] & ps["range_type"].isin([p for p, _ in PANELS]), "median_rel_width_pct"].max())
    out.append(_dot_panels(ps, "median_rel_width_pct", "Median range width (% of the prediction)",
                           (0.0, hi * 1.12), False, "width_per_station", d))
    return out
