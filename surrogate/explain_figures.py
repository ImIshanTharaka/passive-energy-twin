"""
explain_figures.py - thesis figures for 3T.6, drawn from the saved tables in outputs/explain only.

Called by `explain.py --stage figures`. Static PNG + PDF; one light mode; labels are descriptive (no internal
step numbers or codes). Colours: targets keep the slots of the prediction-range and learning-curve figures
(1-4); SHAP groups use categorical slots 1-7 in fixed order (validated light mode: no check fails; contrast
WARN for 3 slots -> every stacked segment >= 8 % carries a printed value and explain_report.md holds the same
numbers as tables). Identity is never colour alone: stations have their own markers, main levers are filled
markers and other inputs open ones, reference values are neutral lines.

    fig_edge_test_parity      model change vs EnergyPlus change from the base design, one panel per target
    fig_edge_test_directions  same direction as EnergyPlus? input x (target, station) map
    fig_sweeps                curves when one input is moved min -> max (warm vs cool station)
    fig_shap_groups           share of each input group, final models vs the exploratory random forest
    fig_shap_stations         design-group shares per station (total cooling and peak cooling)
    fig_hardest_designs       error on the 2T.7 largest-error runs, exploratory model vs final models
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2", "lighting_kwh_m2"]
T_LABEL = {"cooling_total_kwh_m2": "Total cooling", "eui_kwh_m2": "Energy use intensity (EUI)",
           "peak_cooling_w_m2": "Peak cooling", "lighting_kwh_m2": "Lighting"}
T_UNIT = {"cooling_total_kwh_m2": "kWh/m²·yr", "eui_kwh_m2": "kWh/m²·yr", "peak_cooling_w_m2": "W/m²",
          "lighting_kwh_m2": "kWh/m²·yr"}
T_COLOR = dict(zip(TARGETS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
T_MARKER = dict(zip(TARGETS, ["o", "s", "^", "D"]))
GROUP_ORDER = ["climate", "geometry", "opaque_envelope", "glazing", "window_area", "shading", "orientation"]
GROUP_COLOR = dict(zip(GROUP_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
GROUP_LABEL = {"climate": "Climate (whole station)", "geometry": "Geometry", "opaque_envelope": "Walls, roof, air leakage",
               "glazing": "Glass type (U, SHGC, VT)", "window_area": "Window area (WWR)", "shading": "Shading",
               "orientation": "Orientation"}
STATION_STYLE = {"colombo": ("#257de0", "o", "Colombo (hot, humid coast)"),
                 "nuwara_eliya": ("#f47230", "s", "Nuwara Eliya (cool upland)")}
STATION_NAME = {"batticaloa": "Batticaloa", "colombo": "Colombo", "diyatalawa": "Diyatalawa", "galle": "Galle",
                "hambantota": "Hambantota", "jaffna": "Jaffna", "kandy": "Kandy", "nuwara_eliya": "Nuwara Eliya",
                "ratnapura": "Ratnapura", "trincomalee": "Trincomalee"}
WARM_TO_COOL = ["trincomalee", "hambantota", "batticaloa", "jaffna", "colombo", "galle", "ratnapura", "kandy",
                "diyatalawa", "nuwara_eliya"]
INPUT_LABEL = {"floor_area": "Floor area", "aspect_ratio": "Aspect ratio", "n_floors": "Storeys",
               "floor_height": "Storey height", "wall_u_value": "Wall U", "roof_u_value": "Roof U",
               "wall_solar_absorptance": "Wall solar absorptance", "roof_solar_absorptance": "Roof solar absorptance",
               "wall_thermal_mass": "Wall thermal mass", "infiltration_q75": "Air leakage",
               "wwr_north": "WWR north", "wwr_east": "WWR east", "wwr_south": "WWR south", "wwr_west": "WWR west",
               "glazing_u": "Glazing U", "glazing_shgc": "Glazing SHGC", "vt_shgc_ratio": "VT/SHGC ratio",
               "overhang_depth_n": "Overhang north", "overhang_depth_e": "Overhang east",
               "overhang_depth_s": "Overhang south", "overhang_depth_w": "Overhang west",
               "sidefin_depth": "Side fins", "orientation": "Orientation"}
INK, INK2, AXIS, GRID, MUTED = "#191919", "#666666", "#8a8a85", "#e4e3dd", "#b5b4ae"
SWEEP_PANELS = [("glazing_shgc", "cooling_total_kwh_m2"), ("roof_solar_absorptance", "cooling_total_kwh_m2"),
                ("wwr_south", "cooling_total_kwh_m2")]
SWEEP_STATIONS = [("colombo", "Colombo (warm)"), ("diyatalawa", "Diyatalawa (cool)")]
SWEEP_SHOWN = 30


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


def _save(fig, d: Path, name: str) -> Path:
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return d / f"{name}.png"


# ── edge test ───────────────────────────────────────────────────────────────────────────────────

def fig_edge_parity(d: Path) -> Path | None:
    p = d / "oat_table.csv"
    if not p.exists():
        return None
    plt = _plt()
    tab = pd.read_csv(p)
    c = tab[tab["counted"]].copy()
    c["ep_pct"] = 100 * c["d_ep"] / c["ep_base"].abs()
    c["model_pct"] = 100 * c["d_model"] / c["ep_base"].abs()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, t in zip(axes, TARGETS):
        g = c[c["target"] == t]
        lim = max(5.0, float(np.nanmax(np.abs(g[["ep_pct", "model_pct"]].to_numpy()))) * 1.08) if len(g) else 5.0
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, zorder=1)
        ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
        ax.axvline(0, color=GRID, linewidth=0.8, zorder=0)
        for st, (col, mk, lab) in STATION_STYLE.items():
            for strong in (True, False):
                h = g[(g["climate_key"] == st) & (g["strong"] == strong)]
                if h.empty:
                    continue
                ax.scatter(h["ep_pct"], h["model_pct"], s=34, marker=mk, linewidths=1.2, zorder=3,
                           facecolor=col if strong else "white", edgecolor=col if strong else col,
                           label=f"{lab}, {'main lever' if strong else 'other input'}")
        miss = g[~g["sign_ok"] & g["strong"]]          # main-lever misses only; all misses are listed in the report
        for _, r in miss.iterrows():
            ax.annotate(INPUT_LABEL.get(r["parameter"], r["parameter"]), (r["ep_pct"], r["model_pct"]),
                        fontsize=7, color=INK, xytext=(4, -10), textcoords="offset points")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        _style(ax, None)
        ax.set_title(T_LABEL[t], loc="left")
        ax.set_xlabel("EnergyPlus change (% of base)", fontsize=8.5)
        n_ok = int(g["sign_ok"].sum())
        ax.text(0.03, 0.97, f"{n_ok}/{len(g)} same direction", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    axes[0].set_ylabel("Model change (% of base)", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("Moving one input to its minimum or maximum: final models vs EnergyPlus "
                 "(changes larger than 2 % of the base design)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, d, "fig_edge_test_parity")


def fig_edge_directions(d: Path) -> Path | None:
    p = d / "oat_table.csv"
    if not p.exists():
        return None
    plt = _plt()
    tab = pd.read_csv(p)
    tab = tab[tab["informative"]]
    cols = [(t, s) for t in TARGETS for s in STATION_STYLE]
    inputs = [i for i in INPUT_LABEL if i in set(tab["parameter"])]
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    for j, (t, s) in enumerate(cols):
        for i, inp in enumerate(inputs):
            g = tab[(tab["parameter"] == inp) & (tab["target"] == t) & (tab["climate_key"] == s)]
            counted = g[g["counted"]]
            if counted.empty:
                ax.text(j, i, "·", ha="center", va="center", color=MUTED, fontsize=10)
                continue
            ok = int(counted["sign_ok"].sum())
            n = len(counted)
            strong = bool(counted["strong"].any())
            col = INK if ok == n else "#ec4647"
            txt = "✓" if ok == n else ("✗" if n == 1 else f"✗ {ok}/{n}")
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=9 if ok == n or n == 1 else 7.5,
                    fontweight="bold" if strong else "normal")
    ax.set_xticks(range(len(cols)))
    short = {"cooling_total_kwh_m2": "Cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak",
             "lighting_kwh_m2": "Lighting"}
    ax.set_xticklabels([f"{short[t]}\n{'Colombo' if s == 'colombo' else 'N. Eliya'}" for t, s in cols], fontsize=7.5)
    ax.set_yticks(range(len(inputs)))
    ax.set_yticklabels([INPUT_LABEL[i] for i in inputs], fontsize=8)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(inputs) - 0.5, -0.5)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    for j in range(1, len(cols), 2):
        ax.axvspan(j - 0.5, j + 0.5, color="#f5f4f0", zorder=0)
    ax.set_title("Does the model move the same way as EnergyPlus?\n✓ same direction at every counted bound, ✗ k/n: k of n "
                 "right,\n· change below 2 % of base (not counted); bold = main design lever", loc="left", fontsize=9, pad=34)
    fig.tight_layout()
    return _save(fig, d, "fig_edge_test_directions")


# ── sweeps ──────────────────────────────────────────────────────────────────────────────────────

def fig_sweeps(d: Path) -> Path | None:
    p = d / "sweep_curves.npz"
    if not p.exists():
        return None
    plt = _plt()
    z = np.load(p, allow_pickle=False)
    stations = z["climate_key"].astype(str)
    present = [(s, lab) for s, lab in SWEEP_STATIONS if (stations == s).any()]
    panels = [(i, t) for i, t in SWEEP_PANELS if f"{i}__{t}" in z.files]
    if not panels or not present:
        return None
    fig, axes = plt.subplots(len(present), len(panels), figsize=(4.1 * len(panels), 3.1 * len(present)),
                             squeeze=False, sharey="row")
    for r, (s, slab) in enumerate(present):
        for c, (inp, t) in enumerate(panels):
            ax = axes[r][c]
            Y = z[f"{inp}__{t}"][stations == s]
            x = z[f"grid__{inp}"]
            for k in range(min(SWEEP_SHOWN, len(Y))):
                ax.plot(x, Y[k], color=T_COLOR[t], alpha=0.28, linewidth=1)
            ax.plot(x, np.median(Y, axis=0), color=INK, linewidth=2, label="median of the designs")
            _style(ax)
            ax.set_title(f"{INPUT_LABEL[inp]} - {slab}", loc="left", fontsize=9)
            ax.set_xlabel(INPUT_LABEL[inp], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{T_LABEL[t]} ({T_UNIT[t]})", fontsize=8.5)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Moving one input from its minimum to its maximum (thin lines: {SWEEP_SHOWN} real designs per "
                 "station; everything else fixed)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, d, "fig_sweeps")


# ── SHAP ────────────────────────────────────────────────────────────────────────────────────────

def _stack(ax, y, shares: dict, height=0.36, label_min=0.08):
    left = 0.0
    for g in GROUP_ORDER:
        v = float(shares.get(g, 0.0))
        if v <= 0:
            continue
        ax.barh(y, v, left=left, height=height, color=GROUP_COLOR[g], edgecolor="white", linewidth=1.5)
        if v >= label_min:
            ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=7, color=INK)
        left += v


def fig_shap_groups(d: Path) -> Path | None:
    p = d / "shap_vs_2t7_groups.csv"
    if not p.exists():
        return None
    plt = _plt()
    g = pd.read_csv(p)
    targets = [t for t in TARGETS if t in set(g["target"])]
    fig, ax = plt.subplots(figsize=(9, 0.95 * len(targets) + 1.4))
    ticks, labels = [], []
    for i, t in enumerate(targets):
        h = g[g["target"] == t].set_index("group")
        y0 = i * 1.0
        _stack(ax, y0 - 0.2, h["share_final"].to_dict())
        _stack(ax, y0 + 0.2, h["share_2t7"].to_dict())
        ticks += [y0 - 0.2, y0 + 0.2]
        labels += [f"{T_LABEL[t]}: final models", "exploratory random forest"]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(ax, "x")
    ax.set_xlabel("Share of mean |SHAP| (how much each group moves the prediction)", fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[k]) for k in GROUP_ORDER]
    ax.legend(handles, [GROUP_LABEL[k] for k in GROUP_ORDER], loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=4, frameon=False, fontsize=8)
    ax.set_title("What drives each prediction: input groups, final models vs the exploratory analysis",
                 loc="left")
    fig.tight_layout()
    return _save(fig, d, "fig_shap_groups")


def fig_shap_stations(d: Path) -> Path | None:
    p = d / "shap_group_share.csv"
    if not p.exists():
        return None
    plt = _plt()
    sh = pd.read_csv(p)
    sh = sh[sh["climate_key"] != "all"]
    targets = [t for t in ("cooling_total_kwh_m2", "peak_cooling_w_m2") if t in set(sh["target"])]
    if not targets:
        return None
    stations = [s for s in WARM_TO_COOL if s in set(sh["climate_key"])]
    fig, axes = plt.subplots(1, len(targets), figsize=(6.2 * len(targets), 0.36 * len(stations) + 1.6), sharey=True,
                             squeeze=False)
    for ax, t in zip(axes[0], targets):
        h = sh[sh["target"] == t].set_index("climate_key")
        for i, s in enumerate(stations):
            _stack(ax, i, {g: h.loc[s, g] for g in GROUP_ORDER if g in h.columns and pd.notna(h.loc[s, g])},
                   height=0.7, label_min=0.10)
        ax.set_yticks(range(len(stations)))
        ax.set_yticklabels([STATION_NAME[s] for s in stations], fontsize=8)
        ax.set_ylim(len(stations) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        _style(ax, "x")
        ax.set_title(f"{T_LABEL[t]}", loc="left")
        ax.set_xlabel("Share of mean |SHAP| among the design inputs", fontsize=8.5)
    groups = [g for g in GROUP_ORDER if g != "climate"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[k]) for k in groups]
    fig.legend(handles, [GROUP_LABEL[k] for k in groups], loc="lower center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Which design choices matter most at each station (stations from warm to cool)", x=0.01,
                 ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, d, "fig_shap_stations")


# ── hardest designs ─────────────────────────────────────────────────────────────────────────────

def fig_hardest(d: Path) -> Path | None:
    p = d / "recheck_hardest.csv"
    if not p.exists():
        return None
    plt = _plt()
    tab = pd.read_csv(p)
    targets = [t for t in TARGETS if t in set(tab["target"])]
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    hi = float(tab[["abs_err_2t7", "abs_err_final"]].max().max()) * 1.3
    lo = max(0.05, float(tab[["abs_err_2t7", "abs_err_final"]].min().min()) / 1.5)
    ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, label="same error")
    for t in targets:
        g = tab[tab["target"] == t]
        ax.scatter(g["abs_err_2t7"], g["abs_err_final"], s=36, marker=T_MARKER[t], color=T_COLOR[t],
                   edgecolor="white", linewidth=0.8, label=f"{T_LABEL[t]} ({T_UNIT[t]})", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    fmt = plt.FuncFormatter(lambda v, _: f"{v:g}")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(fmt)
        a.set_minor_formatter(plt.NullFormatter())
    _style(ax, "both")
    ax.set_xlabel("Error of the exploratory random forest (log scale, target units)", fontsize=8.5)
    ax.set_ylabel("Error of the final model (design not seen in training)", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("The runs the first model got most wrong, predicted again", loc="left")
    fig.tight_layout()
    return _save(fig, d, "fig_hardest_designs")


def make_all(d: Path) -> list[Path]:
    out = []
    for f in (fig_edge_parity, fig_edge_directions, fig_sweeps, fig_shap_groups, fig_shap_stations, fig_hardest):
        p = f(d)
        if p is not None:
            out.append(p)
    return out
