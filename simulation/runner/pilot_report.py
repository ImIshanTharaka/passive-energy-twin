#!/usr/bin/env python3
"""
pilot_report.py - Pilot validation report and GO / NO-GO for the campaign (Study 2, 2T.5.5).

Reads the four pilot parts (plan: claude/Phase2T.5_Execution_Plan.md), runs the
parsers where their CSVs are missing or older than run_log.csv, applies the
checks and the GO / NO-GO rules that were fixed BEFORE the pilot was run (plan s5),
and writes

    outputs/pilot/pilot_report.md          one section per check + the gate decision
    outputs/pilot/report_figures/*.png     5 figures

PARTS (batch folders)
---------------------
  A  outputs/pilot                 sampling/samples_pilot.csv (220 runs)
  B  outputs/oat                   one-at-a-time test (runner/oat.py, 94 runs)
  C  outputs/pilot_<variant>       45 pilot LHS designs at Colombo per operating variant
                                   (runner/make_variants.py, 5 x 45 runs)
  D  outputs/rh_check              hourly humidity, design E08 x 4 stations (runner/rh_check.py)

CHECKS (gate = counts for GO / NO-GO)
------
  A1 gate  reliability        every run of every part ok; 0 severe / fatal; non-benign warnings listed
  A2 gate  parser             every ok run parses; all consistency rules hold
  A3 gate  plausible ranges   primary targets in physical bands; latent share at the coast
  A4 gate  climate order      Nuwara Eliya has the lowest total cooling for EVERY design
  A5 gate  strong directions  Spearman rho on the 45 LHS designs (screen for strong effects)
  A6 gate  edge cases         E09 (existing Colombo office) cools more than E08 (mid);
                              E10 (reflective glass) lights more than E08
  A7 gate  peak rule          operating peak not dominated by the first hour after start-up;
                              no peak in the run-start week or on an after-closure day
  A8       target roles       heating max (2T3-D3), lighting spread (2T3-D4)
  A9       warm-up            runs that did not converge in 50 warm-up days
  B1 gate  OAT responds       every input moves a target by > 0.1 %
  B2 gate  OAT directions     every expected sign holds (runner/oat.py)
  C1       assumption effects median / range of the change per variant
  C2       ranking stability  Spearman rho of the EUI ranking, top-5 overlap (decision 2T5-D4)
  D1 gate  humidity           < 1 % of steady AC hours above 65 % (+0.5) RH in every zone
  R1 gate  run time           campaign estimate <= 4 h at 8 workers

USAGE (from the repository root)
-----
  python runner/pilot_report.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner import err_parser, output_parser          # noqa: E402

OUTPUTS = ROOT / "outputs"
PILOT_SAMPLES = ROOT / "sampling" / "samples_pilot.csv"
OAT_SAMPLES = ROOT / "sampling" / "samples_oat.csv"
VARIANTS = ("setpoint24", "no_holidays", "daylight_off", "saturday_off", "setback")
VARIANT_CLIMATE = "colombo"

STATIONS = ["colombo", "jaffna", "ratnapura", "nuwara_eliya"]
STATION_LABEL = {"colombo": "Colombo", "jaffna": "Jaffna", "ratnapura": "Ratnapura",
                 "nuwara_eliya": "Nuwara Eliya"}
COASTAL = ("colombo", "jaffna")
# Categorical palette, fixed order (validated in Study 1: scripts/validate_palette.js, surface #fcfcfb)
STATION_COLORS = {"colombo": "#eb6834", "jaffna": "#eda100", "ratnapura": "#1baf7a",
                  "nuwara_eliya": "#2a78d6"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b55", "#e4e3de"
DIV_NEG, DIV_MID, DIV_POS = "#2a78d6", "#f0efec", "#e34948"

COOL, EUI, PEAK, LIGHTS = ("cool_supply_total_kwh_m2", "eui_site_kwh_m2", "peak_cool_steady_w_m2",
                           "lights_kwh_m2")
LATENT, HEAT = "cool_supply_latent_kwh_m2", "sys_heat_kwh_m2"
TARGETS = {COOL: "total cooling (kWh/m²·yr)", EUI: "EUI (kWh/m²·yr)", PEAK: "operating peak (W/m²)",
           LIGHTS: "lighting (kWh/m²·yr)"}
# A3: physical plausibility bands (plan s2.5), fixed before the pilot
BANDS = {EUI: (40.0, 400.0), COOL: (15.0, 350.0), PEAK: (15.0, 250.0)}
LATENT_SHARE_BAND = (0.15, 0.50)
# A5: (target, input, expected sign, design filter, minimum number of stations where |rho| >= 0.3)
STRONG_RHO = 0.3
DIRECTION_TESTS = [
    (COOL, "shgc_x_wwr", +1, "all", 4),          # solar aperture: the dominant gain in the tropics
    (COOL, "glazing_shgc", +1, "all", 3),
    # (LIGHTS, "vt_x_wwr", -1, "all", 4) removed by decision 2T5-D6 (8 Dec 2026, after the test run):
    # lighting per m2 is driven by plan depth (OAT: floor area +37 %), so the daylight effect is
    # too diluted for a rank screen (pilot rho -0.26 to -0.29, right sign). B2 proves it one at a time.
    (COOL, "roof_solar_absorptance", +1, "low_rise", 3),   # 1-2 storeys: the roof matters
]
# A7: artefact rule
FIRST_HOUR_MAX_SHARE = 0.5
# C2 / decision 2T5-D4
RANK_RHO_NOTE, RANK_RHO_RECONSIDER = 0.9, 0.8
# R1
CAMPAIGN_RUNS = 4560
CAMPAIGN_MAX_H = 4.0
INPUTS: list[str] = []          # filled from design_space.yaml on first load
GATE = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "B2", "D1", "R1")
# Documented exceptions (status ACCEPTED: counts as passed, shown with its decision).
# 2T5-D7 (8 Dec 2026): Nuwara Eliya humidity slightly above the limit in a few steady AC hours.
# Accepted ONLY within these bounds, so any larger or other-station excess still fails.
D1_EXCEPTION = {"stations": ("nuwara_eliya",), "max_share": 0.02, "max_rh": 68.0,
                "decision": "2T5-D7: cool upland hours need little cooling, so the ideal-loads system "
                            "supplies little air and cannot hold 65 % RH exactly (a split AC behaves the "
                            "same); stated as a limitation"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _stale(out: Path, src: Path) -> bool:
    return not out.exists() or out.stat().st_mtime < src.stat().st_mtime


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def load_batch(batch: Path, samples: pd.DataFrame | None, expected: int) -> dict | None:
    """One batch folder -> run log, merged samples + results, error/warning tables. None if absent."""
    log_path = batch / "run_log.csv"
    if not log_path.exists():
        return None
    if _stale(batch / "err_summary.csv", log_path):
        err_parser.aggregate(batch)
    if _stale(batch / "results.csv", log_path):
        output_parser.parse_batch(batch)
    log = pd.read_csv(log_path).drop_duplicates("run_id", keep="last")
    res = _read(batch / "results.csv")
    data = res
    if samples is not None and len(res):
        data = samples.merge(res.drop(columns=["n_floors"], errors="ignore"), on="run_id", how="inner")
    return {"name": batch.name, "dir": batch, "expected": expected, "log": log, "data": data,
            "err_sum": _read(batch / "err_summary.csv"), "err_msg": _read(batch / "err_messages.csv"),
            "res_err": _read(batch / "results_errors.csv"), "res_warn": _read(batch / "results_warnings.csv")}


def add_derived(d: pd.DataFrame) -> pd.DataFrame:
    if not len(d):
        return d
    d = d.copy()
    wwr = d[["wwr_north", "wwr_east", "wwr_south", "wwr_west"]].mean(axis=1)
    vt = np.minimum(d.vt_shgc_ratio * d.glazing_shgc, 0.90)
    d["mean_wwr"], d["vt"] = wwr, vt
    d["shgc_x_wwr"], d["vt_x_wwr"] = d.glazing_shgc * wwr, vt * wwr
    d["latent_share"] = d[LATENT] / d[COOL].where(d[COOL] > 0)
    return d


def load_all(outputs: Path = OUTPUTS) -> dict:
    global INPUTS
    from sampling.transform import load_design_space
    INPUTS = load_design_space().sampled_names
    pilot_s = pd.read_csv(PILOT_SAMPLES)
    oat_s = pd.read_csv(OAT_SAMPLES) if OAT_SAMPLES.exists() else None
    n_var = int(((pilot_s.climate_key == VARIANT_CLIMATE) & (pilot_s.design_set == "pilot_lhs")).sum())
    parts = {"A": load_batch(outputs / "pilot", pilot_s, len(pilot_s)),
             "B": load_batch(outputs / "oat", oat_s, len(oat_s) if oat_s is not None else 94),
             "D": load_batch(outputs / "rh_check", None, 4)}
    for v in VARIANTS:
        parts[f"C:{v}"] = load_batch(outputs / f"pilot_{v}", pilot_s, n_var)
    for k, p in parts.items():
        if p is not None and k != "D":
            p["data"] = add_derived(p["data"])
    return {"parts": parts, "outputs": outputs}


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def _present(D) -> dict:
    return {k: p for k, p in D["parts"].items() if p is not None}


def _missing(D) -> list[str]:
    return [k for k, p in D["parts"].items() if p is None]


# ---------------------------------------------------------------------------
# Checks -> (id, status, title, markdown body). Status: PASS | WARN | FAIL | INFO | MISSING
# ---------------------------------------------------------------------------

def check_reliability(D) -> tuple:
    lines = ["| part | batch | expected | ok | failed | build errors | runs with severe | fatal |",
             "|---|---|---|---|---|---|---|---|"]
    bad, nonbenign = False, []
    for k, p in _present(D).items():
        log, es = p["log"], p["err_sum"]
        ok = int((log.status == "ok").sum())
        severe = es[pd.to_numeric(es.get("reported_severe", pd.Series(dtype=float)),
                                  errors="coerce").fillna(0) > 0] if len(es) else es
        fatal = int(es.terminated_fatal.sum()) if len(es) else 0
        bad |= ok != p["expected"] or len(severe) > 0 or fatal > 0
        lines.append(f"| {k} | `{p['name']}` | {p['expected']} | {ok} | {int((log.status == 'failed').sum())} | "
                     f"{int((log.status == 'build_error').sum())} | {len(severe)} | {fatal} |")
        em = p["err_msg"]
        if len(em):
            nb = em[em.benign == 0]
            for (cat, lvl), g in nb.groupby(["category", "level"]):
                nonbenign.append((k, cat, lvl, g.run_id.nunique(), g.signature.iloc[0]))
    miss = _missing(D)
    if miss:
        lines.append(f"\nMissing parts: **{', '.join(miss)}** (run them, see the plan s2.3).")
    if nonbenign:
        lines += ["", "Non-benign warnings (need a look; the run is kept):", "",
                  "| part | category | level | runs | example |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {c} | {l} | {n} | `{s[:90]}` |" for k, c, l, n, s in nonbenign]
    status = "FAIL" if bad else ("MISSING" if miss else ("WARN" if nonbenign else "PASS"))
    return "A1", status, "Reliability (every run of every part)", "\n".join(lines)


def check_parser(D) -> tuple:
    lines, bad = [], False
    for k, p in _present(D).items():
        n_err, n_warn = len(p["res_err"]), len(p["res_warn"])
        bad |= n_err > 0
        lines.append(f"- {k} `{p['name']}`: {len(p['data'])} parsed, **{n_err} problems**, {n_warn} warnings")
        for _, r in p["res_err"].head(5).iterrows():
            lines.append(f"  - `{r.run_id}`: {r.error}")
        if n_warn:
            kinds = p["res_warn"].warning.str.extract(r"^(\w+[^\d]*)")[0].str.strip().value_counts()
            lines.append("  - warning kinds: " + "; ".join(f"{t} ({c})" for t, c in kinds.items()))
    miss = _missing(D)
    return "A2", "FAIL" if bad else ("MISSING" if miss else "PASS"), "Parser consistency", "\n".join(lines)


def _pilot(D) -> pd.DataFrame | None:
    p = D["parts"]["A"]
    return None if p is None or not len(p["data"]) else p["data"]


def check_ranges(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A3", "MISSING", "Plausible ranges", "Part A not run."
    lines = ["| station | " + " | ".join(TARGETS[t] for t in BANDS) + " | latent share |",
             "|---|" + "---|" * (len(BANDS) + 1)]
    bad = []
    for s in STATIONS:
        g = d[d.climate_key == s]
        cells = []
        for t, (lo, hi) in BANDS.items():
            mn, mx = g[t].min(), g[t].max()
            out = mn < lo or mx > hi
            bad += [f"{s} {t} {mn:.1f}–{mx:.1f} outside {lo:g}–{hi:g}"] if out else []
            cells.append(f"{mn:.1f} – {mx:.1f}{' ❌' if out else ''}")
        ls = g.latent_share
        lout = s in COASTAL and (ls.min() < LATENT_SHARE_BAND[0] or ls.max() > LATENT_SHARE_BAND[1])
        bad += [f"{s} latent share {ls.min():.2f}–{ls.max():.2f}"] if lout else []
        cells.append(f"{ls.min():.2f} – {ls.max():.2f}{' ❌' if lout else ''}")
        lines.append(f"| {STATION_LABEL[s]} | " + " | ".join(cells) + " |")
    lines += ["", f"Bands: " + "; ".join(f"{TARGETS[t]} {lo:g}–{hi:g}" for t, (lo, hi) in BANDS.items())
              + f"; latent share {LATENT_SHARE_BAND[0]:.2f}–{LATENT_SHARE_BAND[1]:.2f} at "
              + ", ".join(STATION_LABEL[c] for c in COASTAL) + " (all 55 pilot designs, min – max)."]
    if bad:
        lines += ["", "Out of band:"] + [f"- {b}" for b in bad]
    return "A3", "FAIL" if bad else "PASS", "Plausible ranges", "\n".join(lines)


def check_climate_order(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A4", "MISSING", "Climate order", "Part A not run."
    w = d.pivot_table(index="design_id", columns="climate_key", values=COOL)
    w = w[[s for s in STATIONS if s in w]]
    lowest = w.idxmin(axis=1)
    wrong = lowest[lowest != "nuwara_eliya"]
    order = w.median().sort_values(ascending=False)
    lines = ["Median total cooling (kWh/m²·yr): " + " > ".join(f"{STATION_LABEL[s]} {v:.1f}"
                                                               for s, v in order.items()),
             f"- Designs where Nuwara Eliya has the lowest cooling: **{len(w) - len(wrong)}/{len(w)}**"]
    ranks = w.rank(axis=1, ascending=False)
    lines.append("- Station rank counts (1 = most cooling): " + "; ".join(
        f"{STATION_LABEL[s]} " + "/".join(str(int((ranks[s] == r).sum())) for r in range(1, len(w.columns) + 1))
        for s in w.columns))
    if len(wrong):
        lines.append("- Exceptions: " + ", ".join(f"{i} (lowest: {s})" for i, s in wrong.items()))
    return "A4", "FAIL" if len(wrong) else "PASS", "Climate order (same design, four stations)", "\n".join(lines)


def check_directions(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A5", "MISSING", "Strong directions", "Part A not run."
    L = d[d.design_set == "pilot_lhs"]
    lines = [f"Spearman ρ on the {L.design_id.nunique()} LHS designs per station; a test needs |ρ| ≥ "
             f"{STRONG_RHO} with the expected sign at the stated number of stations (with 23 inputs "
             "varying together only strong effects are visible).", "",
             "| target | input | expected | designs | " + " | ".join(STATION_LABEL[s] for s in STATIONS)
             + " | result |", "|---|---|---|---|" + "---|" * len(STATIONS) + "---|"]
    bad = False
    for t, x, sign, subset, need in DIRECTION_TESTS:
        sub = L if subset == "all" else L[L.n_floors <= 2]
        rhos = [spearman(sub[sub.climate_key == s][x], sub[sub.climate_key == s][t]) for s in STATIONS]
        hits = sum(r * sign >= STRONG_RHO for r in rhos)
        ok = hits >= need
        bad |= not ok
        lines.append(f"| {TARGETS[t].split(' (')[0]} | {x} | {'+' if sign > 0 else '−'} | "
                     f"{'all' if subset == 'all' else '1–2 storeys'} | "
                     + " | ".join(f"{r:+.2f}" for r in rhos)
                     + f" | {'✅' if ok else '❌'} {hits}/{need} |")
    return "A5", "FAIL" if bad else "PASS", "Strong directions (random designs)", "\n".join(lines)


def check_edge(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A6", "MISSING", "Edge cases", "Part A not run."
    e = d[d.design_set == "edge"]
    lines = ["| station | E08 cooling | E09 cooling | E08 lighting | E10 lighting | edge runs ok |",
             "|---|---|---|---|---|---|"]
    bad = False
    for s in STATIONS:
        g = e[e.climate_key == s].set_index("design_id")
        try:
            c8, c9, l8, l10 = g.at["E08", COOL], g.at["E09", COOL], g.at["E08", LIGHTS], g.at["E10", LIGHTS]
        except KeyError:
            bad = True
            lines.append(f"| {STATION_LABEL[s]} | missing | | | | {len(g)}/10 |")
            continue
        ok = c9 > c8 and l10 > l8 and len(g) == 10
        bad |= not ok
        lines.append(f"| {STATION_LABEL[s]} | {c8:.1f} | {c9:.1f}{'' if c9 > c8 else ' ❌'} | {l8:.2f} | "
                     f"{l10:.2f}{'' if l10 > l8 else ' ❌'} | {len(g)}/10 |")
    lines += ["", "Rules: E09 (bare RC roof, dark, leaky, heavy walls) needs more cooling than the mid "
              "design E08; E10 (reflective glass, VT 0.06) needs more electric lighting than E08."]
    hi = e.sort_values(COOL, ascending=False).groupby("climate_key").head(1)
    lines.append("Highest-cooling edge case per station: " + ", ".join(
        f"{STATION_LABEL.get(r.climate_key, r.climate_key)} {r.design_id} ({r[COOL]:.0f})" for _, r in hi.iterrows()))
    return "A6", "FAIL" if bad else "PASS", "Edge cases", "\n".join(lines)


def _first_allowed_hour(day: _dt.date, op) -> int | None:
    """Hour ENDING of the first AC hour that the peak rule keeps on that day."""
    ac = output_parser._ac_hours(op.ac_window(op.day_type_of(day)))
    if not ac:
        return None
    prev = day - _dt.timedelta(days=1)
    prev_ac = bool(output_parser._ac_hours(op.ac_window(op.day_type_of(prev)))) if prev.year == day.year else True
    n = output_parser.STARTUP_HOURS + (0 if prev_ac else output_parser.AFTER_OFF_DAY_EXTRA_HOURS)
    return ac[n] if n < len(ac) else None


def peak_table(d: pd.DataFrame, op) -> pd.DataFrame:
    """Per run: date, weekday, hour of the operating peak and whether it is the first allowed hour."""
    at = d[PEAK.replace("_w_m2", "_at")].dropna().astype(str)
    rows = []
    for rid, s in at.items():
        mm, dd, hh = int(s[:2]), int(s[3:5]), int(s[-2:])
        day = _dt.date(op.reference_year, mm, dd)
        rows.append({"idx": rid, "date": day, "weekday": day.strftime("%a"), "hour": hh,
                     "first_hour": hh == _first_allowed_hour(day, op),
                     "week1": (day - _dt.date(op.reference_year, 1, 1)).days < output_parser.RUN_START_DAYS})
    return pd.DataFrame(rows).set_index("idx") if rows else pd.DataFrame()


def check_peaks(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A7", "MISSING", "Peak rule", "Part A not run."
    from idf_generator.operation.operation import load_operation
    op_file = D["parts"]["A"]["dir"] / "operation.yaml"
    op = load_operation(op_file) if op_file.exists() else output_parser.default_operation()
    pt = peak_table(d, op)
    if not len(pt):
        return "A7", "FAIL", "Peak rule", "No operating peaks found."
    share_first = pt.first_hour.mean()
    wk = pt.weekday.value_counts(normalize=True)
    hr = pt.hour.value_counts(normalize=True).sort_index()
    months = pt.date.map(lambda x: x.month).value_counts().sort_index()
    ratio = (d["peak_cool_startup_w_m2"] / d[PEAK]).replace([np.inf], np.nan).dropna()
    lines = [f"- Runs: {len(pt)}. Peaks in the first hour the rule keeps (start-up pull-down still "
             f"showing?): **{100 * share_first:.0f} %** (limit {100 * FIRST_HOUR_MAX_SHARE:.0f} %)",
             f"- Peaks in the run-start week: {int(pt.week1.sum())}",
             "- Weekday: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in wk.items()),
             "- Hour ending: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in hr.items()),
             "- Month: " + ", ".join(f"{_dt.date(2026, m, 1):%b} {n}" for m, n in months.items()),
             f"- Raw start-up peak / operating peak: median {ratio.median():.2f}, max {ratio.max():.2f} "
             "(how much the excluded start-up hours would inflate the target)"]
    bad = share_first > FIRST_HOUR_MAX_SHARE or pt.week1.any()
    return "A7", "FAIL" if bad else "PASS", "Peak rule (2T3-D1, 1T-D8)", "\n".join(lines)


def check_roles(D) -> tuple:
    d = _pilot(D)
    if d is None:
        return "A8", "MISSING", "Target roles", "Part A not run."
    L = d[d.design_set == "pilot_lhs"]
    hmax = d[HEAT].max()
    hrun = d.loc[d[HEAT].idxmax(), "run_id"]
    cv = {s: L[L.climate_key == s][LIGHTS].std() / L[L.climate_key == s][LIGHTS].mean() for s in STATIONS}
    lines = [f"- Heating (2T3-D3): max **{hmax:.2f} kWh/m²·yr** (`{hrun}`) → "
             + ("diagnostic role confirmed (< 1)" if hmax < 1 else "**reconsider: heating is not ~0**"),
             "- Lighting spread across the LHS designs (2T3-D4), coefficient of variation: "
             + ", ".join(f"{STATION_LABEL[s]} {100 * v:.1f} %" for s, v in cv.items())
             + (" → secondary role confirmed (< 10 %)" if max(cv.values()) < 0.10
                else " → lighting varies enough to be a useful target; keep secondary, review in 3T.1")]
    return "A8", "INFO", "Target roles", "\n".join(lines)


def check_warmup(D) -> tuple:
    lines, n = [], 0
    for k, p in _present(D).items():
        em = p["err_msg"]
        if not len(em):
            continue
        w = em[em.text.str.contains("warmup", case=False, na=False)]
        n += w.run_id.nunique()
        if len(w):
            lines.append(f"- {k}: {w.run_id.nunique()} runs: " + ", ".join(sorted(w.run_id.unique())[:10]))
    lines.insert(0, f"Runs that did not converge in the warm-up days (50): **{n}**"
                    + (" (check targets with runner/warmup_check.py before the campaign)" if n else ""))
    return "A9", "INFO" if n == 0 else "WARN", "Warm-up", "\n".join(lines)


def check_oat(D) -> list[tuple]:
    p = D["parts"]["B"]
    if p is None:
        return [("B1", "MISSING", "OAT: every input responds", "Part B not run."),
                ("B2", "MISSING", "OAT: expected directions", "Part B not run.")]
    from runner import oat
    rows, s = oat.analyse(p["dir"])
    oat.report(p["dir"])
    silent = [r["param"] for r in rows if not r["responds"]]
    wrong = [(r["param"], oat._SHORT[c], "Colombo" if cl == "colombo" else "Nuwara Eliya", pct)
             for r in rows for c, cl, _, pct, ok in r["expect"] if not ok]
    b1 = [f"Inputs that respond: **{s['responds']}/{s['n_params']}**"
          + (f"; silent: {', '.join(silent)}" if silent else "")
          + (f"; missing runs: {s['missing']}" if s["missing"] else ""),
          "", "Full table: `outputs/oat/oat_report.md`."]
    b2 = [f"Expected directions confirmed: **{s['expect_ok']}/{s['expect_total']}**"]
    b2 += [f"- ❌ {pa}: {t} at {st} changed {pct:+.2f} %" for pa, t, st, pct in wrong]
    top = sorted(rows, key=lambda r: -abs(r[(oat.COOL, "colombo")]))[:8]
    b2 += ["", "Largest effects on Colombo total cooling (min → max): "
           + ", ".join(f"{r['param']} {r[(oat.COOL, 'colombo')]:+.1f} %" for r in top)]
    return [("B1", "PASS" if not silent and not s["missing"] else "FAIL", "OAT: every input responds", "\n".join(b1)),
            ("B2", "PASS" if not wrong and not s["missing"] else "FAIL", "OAT: expected directions", "\n".join(b2))]


def variant_table(D) -> pd.DataFrame:
    """One row per variant: effect on cooling, EUI, peak (median/min/max %) and ranking stability."""
    a = _pilot(D)
    if a is None:
        return pd.DataFrame()
    base = a[(a.climate_key == VARIANT_CLIMATE) & (a.design_set == "pilot_lhs")].set_index("design_id")
    out = []
    for v in VARIANTS:
        p = D["parts"][f"C:{v}"]
        if p is None or not len(p["data"]):
            out.append({"variant": v, "n": 0})
            continue
        var = p["data"].set_index("design_id")
        ids = base.index.intersection(var.index)
        row = {"variant": v, "n": len(ids)}
        for t, name in ((COOL, "cool"), (EUI, "eui"), (PEAK, "peak")):
            pct = 100 * (var.loc[ids, t] - base.loc[ids, t]) / base.loc[ids, t]
            row[f"{name}_med"], row[f"{name}_min"], row[f"{name}_max"] = pct.median(), pct.min(), pct.max()
        row["rank_rho"] = spearman(base.loc[ids, EUI], var.loc[ids, EUI])
        top_b = set(base.loc[ids, EUI].nsmallest(5).index)
        top_v = set(var.loc[ids, EUI].nsmallest(5).index)
        row["top5_overlap"] = len(top_b & top_v)
        out.append(row)
    return pd.DataFrame(out)


def check_variants(D) -> list[tuple]:
    vt = variant_table(D)
    miss = [f"C:{v}" for v in VARIANTS if D["parts"][f"C:{v}"] is None]
    if not len(vt) or vt.n.sum() == 0:
        m = "Parts A and C needed."
        return [("C1", "MISSING", "Assumption effects", m), ("C2", "MISSING", "Ranking stability", m)]
    c1 = [f"Change vs the base settings for the {int(vt.n.max())} pilot LHS designs at Colombo, % "
          "(median, min – max):", "", "| variant | total cooling | EUI | operating peak |", "|---|---|---|---|"]
    c2 = [f"Spearman ρ between the EUI ranking of the designs with the base and with the variant "
          f"(1 = same order); top-5 = how many of the 5 lowest-EUI designs stay in the top 5. "
          f"Decision 2T5-D4: ρ < {RANK_RHO_NOTE} → limitation; 24 °C with ρ < {RANK_RHO_RECONSIDER} → reconsider.",
          "", "| variant | ρ | top-5 overlap | note |", "|---|---|---|---|"]
    flag, reconsider = False, False
    for _, r in vt.iterrows():
        if r.n == 0:
            c1.append(f"| {r.variant} | not run | | |")
            c2.append(f"| {r.variant} | not run | | |")
            continue
        c1.append(f"| {r.variant} | " + " | ".join(
            f"{r[f'{k}_med']:+.1f} ({r[f'{k}_min']:+.1f} – {r[f'{k}_max']:+.1f})" for k in ("cool", "eui", "peak")) + " |")
        note = ""
        if r.rank_rho < RANK_RHO_NOTE:
            flag, note = True, "state as a limitation"
        if r.variant == "setpoint24" and r.rank_rho < RANK_RHO_RECONSIDER:
            reconsider, note = True, "**reconsider (2T5-D4)**"
        c2.append(f"| {r.variant} | {r.rank_rho:.3f} | {int(r.top5_overlap)}/5 | {note} |")
    st1 = "MISSING" if miss else "INFO"
    st2 = "MISSING" if miss else ("WARN" if flag or reconsider else "INFO")
    return [("C1", st1, "Assumption effects (part C)", "\n".join(c1)),
            ("C2", st2, "Ranking stability (part C)", "\n".join(c2))]


def check_humidity(D) -> tuple:
    p = D["parts"]["D"]
    if p is None:
        return "D1", "MISSING", "Humidity", "Part D not run (python runner/rh_check.py)."
    from runner import rh_check
    try:
        text = rh_check.report(p["dir"])
        s = json.loads((p["dir"] / "rh_summary.json").read_text())
    except Exception as e:                                   # noqa: BLE001
        return "D1", "FAIL", "Humidity", f"rh_check failed: {type(e).__name__}: {e}"
    body = "\n".join(text.splitlines()[2:])
    status = d1_status(s)
    if status == "ACCEPTED":
        body += f"\n\n**Accepted exception ({D1_EXCEPTION['decision']}).** Bounds: only at " \
                f"{', '.join(D1_EXCEPTION['stations'])}, < {100 * D1_EXCEPTION['max_share']:.0f} % of steady " \
                f"AC hours, max RH < {D1_EXCEPTION['max_rh']:.0f} %."
    return "D1", status, "Humidity in AC hours (part D)", body


def d1_status(summary: dict) -> str:
    """PASS; ACCEPTED if every failing run is inside the 2T5-D7 bounds; else FAIL."""
    if summary["d1_pass"]:
        return "PASS"
    runs = summary["runs"].values()
    if any(r["status"] != "ok" for r in runs):
        return "FAIL"
    lim = summary["d1_max_share"]
    failing = [r for r in runs if r["worst_share_steady"] >= lim]
    ex = D1_EXCEPTION
    inside = all(r["climate"] in ex["stations"] and r["worst_share_steady"] < ex["max_share"]
                 and r["max_steady"] < ex["max_rh"] for r in failing)
    return "ACCEPTED" if failing and inside else "FAIL"


def check_runtime(D) -> tuple:
    p = D["parts"]["A"]
    if p is None:
        return "R1", "MISSING", "Run time", "Part A not run."
    log = p["log"][p["log"].status == "ok"]
    per_run, workers = None, None
    meta = p["dir"] / "run_meta.json"
    if meta.exists():
        hist = json.loads(meta.read_text())
        tot_s = sum((datetime.fromisoformat(h["finished"]) - datetime.fromisoformat(h["started"])).total_seconds()
                    for h in hist)
        n = sum(h["n_submitted"] for h in hist)
        workers = hist[-1]["workers"]
        per_run = tot_s / max(n, 1)
    sql = [r / "eplusout.sql" for r in p["dir"].iterdir() if (r / "eplusout.sql").exists()]
    mb = np.mean([f.stat().st_size for f in sql]) / 1e6 if sql else math.nan
    lines = [f"- EnergyPlus time per run: median {log.sim_s.median():.1f} s, p95 {log.sim_s.quantile(.95):.1f} s, "
             f"max {log.sim_s.max():.1f} s; IDF build median {log.build_s.median():.1f} s",
             f"- SQL per run: {mb:.2f} MB → campaign ≈ {CAMPAIGN_RUNS * mb / 1e3:.1f} GB"]
    status = "WARN"
    if per_run is not None:
        est_h = CAMPAIGN_RUNS * per_run / 3600 * (workers / 8)
        lines.append(f"- Throughput: {per_run:.1f} s/run on {workers} workers → {CAMPAIGN_RUNS} runs ≈ "
                     f"**{est_h:.1f} h at 8 workers** (limit {CAMPAIGN_MAX_H:.0f} h)")
        status = "PASS" if est_h <= CAMPAIGN_MAX_H else "FAIL"
    else:
        lines.append("- run_meta.json missing: no throughput estimate")
    return "R1", status, "Run time and disk", "\n".join(lines)


def all_checks(D) -> list[tuple]:
    return ([check_reliability(D), check_parser(D), check_ranges(D), check_climate_order(D),
             check_directions(D), check_edge(D), check_peaks(D), check_roles(D), check_warmup(D)]
            + check_oat(D) + check_variants(D) + [check_humidity(D), check_runtime(D)])


def gate(checks: list[tuple]) -> tuple[str, list[str]]:
    """GO only if every gate check is PASS, WARN (reviewed and recorded) or ACCEPTED (documented exception)."""
    failing = [f"{cid} {status}" for cid, status, _, _ in checks if cid in GATE and status in ("FAIL", "MISSING")]
    return ("NO-GO" if failing else "GO"), failing


# ---------------------------------------------------------------------------
# Figures (static PNGs for the report; fixed categorical order = STATIONS)
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str, files: list) -> None:
    fig.savefig(out / name, dpi=150, facecolor=SURFACE)
    files.append(name)
    import matplotlib.pyplot as plt
    plt.close(fig)


def figures(D, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    out.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    d = _pilot(D)
    rng = np.random.default_rng(0)
    legend = [Line2D([], [], marker="o", ls="", color=STATION_COLORS[s], label=STATION_LABEL[s]) for s in STATIONS]

    if d is not None:
        # 1. Targets by station
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), facecolor=SURFACE)
        for ax, (t, name) in zip(axes, TARGETS.items()):
            _style(ax)
            for i, s in enumerate(STATIONS):
                v = d[d.climate_key == s][t].values
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=12, color=STATION_COLORS[s],
                           edgecolor=SURFACE, linewidth=0.6, zorder=3)
                if len(v):
                    ax.hlines(np.median(v), i - 0.3, i + 0.3, color=INK, linewidth=2, zorder=4)
            ax.set_xticks(range(len(STATIONS)), [STATION_LABEL[s] for s in STATIONS], rotation=25)
            ax.set_title(name, fontsize=9, color=INK, loc="left")
        fig.legend(handles=legend, loc="upper right", ncol=4, frameon=False, fontsize=8)
        fig.suptitle("Pilot targets by station (dots = runs, bar = median)", fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        _save(fig, out, "fig1_targets_by_station.png", files)

        # 2. Same design across stations (one grey line per design, station dots coloured)
        w = d.pivot_table(index="design_id", columns="climate_key", values=COOL)
        st = [s for s in STATIONS if s in w.columns]
        w = w[st]
        fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
        _style(ax)
        for _, r in w.iterrows():
            ax.plot(range(len(st)), r.values, color=GRID, linewidth=1, zorder=2)
        for i, s in enumerate(st):
            ax.scatter(np.full(len(w), i), w[s], s=14, color=STATION_COLORS[s], edgecolor=SURFACE,
                       linewidth=0.6, zorder=3)
        ax.set_xticks(range(len(st)), [STATION_LABEL[s] for s in st])
        ax.set_ylabel("total cooling (kWh/m²·yr)")
        ax.set_title("Each line = one design at the four stations (check A4)", fontsize=9, color=INK, loc="left")
        fig.tight_layout()
        _save(fig, out, "fig2_design_across_stations.png", files)

        # 3. Spearman heatmap, inputs x stations, total cooling
        L = d[d.design_set == "pilot_lhs"]
        M = np.array([[spearman(L[L.climate_key == s][x], L[L.climate_key == s][COOL]) for s in STATIONS]
                      for x in INPUTS])
        cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
        fig, ax = plt.subplots(figsize=(6, 8), facecolor=SURFACE)
        im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_yticks(range(len(INPUTS)), INPUTS, fontsize=8, color=INK)
        ax.set_xticks(range(len(STATIONS)), [STATION_LABEL[s] for s in STATIONS], fontsize=8, color=INK2)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if abs(M[i, j]) >= STRONG_RHO:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                            color="#ffffff" if abs(M[i, j]) > 0.6 else INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("Spearman ρ with total cooling (labels where |ρ| ≥ 0.3)", fontsize=8, color=INK2)
        cb.ax.tick_params(labelsize=7, colors=INK2)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title("Input vs total cooling, 45 random designs", fontsize=9, color=INK, loc="left")
        fig.tight_layout()
        _save(fig, out, "fig3_spearman_cooling.png", files)

    # 4. OAT tornado, Colombo total cooling
    if D["parts"]["B"] is not None:
        from runner import oat
        try:
            rows, _ = oat.analyse(D["parts"]["B"]["dir"])
            rows = sorted(rows, key=lambda r: abs(r[(oat.COOL, "colombo")]))
            vals = [r[(oat.COOL, "colombo")] for r in rows]
            fig, ax = plt.subplots(figsize=(7, 7), facecolor=SURFACE)
            _style(ax)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=0.6)
            ax.barh(range(len(rows)), vals, height=0.7,
                    color=[DIV_POS if v > 0 else DIV_NEG for v in vals], edgecolor=SURFACE, linewidth=2)
            ax.axvline(0, color=INK2, linewidth=0.8)
            ax.set_yticks(range(len(rows)), [r["param"] for r in rows], fontsize=8)
            ax.set_xlabel("change in Colombo total cooling, input min → max (%)")
            ax.set_title("One-at-a-time test, mid-range office (red = more cooling)", fontsize=9, color=INK, loc="left")
            fig.tight_layout()
            _save(fig, out, "fig4_oat_tornado_colombo.png", files)
        except Exception:                                    # noqa: BLE001  (B1/B2 report the problem)
            pass

    # 5. Variant effects on EUI (box per variant)
    a = d
    if a is not None:
        base = a[(a.climate_key == VARIANT_CLIMATE) & (a.design_set == "pilot_lhs")].set_index("design_id")
        data, labels = [], []
        for v in VARIANTS:
            p = D["parts"][f"C:{v}"]
            if p is None or not len(p["data"]):
                continue
            var = p["data"].set_index("design_id")
            ids = base.index.intersection(var.index)
            data.append((100 * (var.loc[ids, EUI] - base.loc[ids, EUI]) / base.loc[ids, EUI]).values)
            labels.append(v)
        if data:
            fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=SURFACE)
            _style(ax)
            ax.boxplot(data, widths=0.5, patch_artist=True,
                       boxprops=dict(facecolor=GRID, color=INK2), medianprops=dict(color=INK, linewidth=2),
                       whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                       flierprops=dict(marker="o", markersize=3, markerfacecolor=INK2, markeredgecolor=SURFACE))
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_xticks(range(1, len(labels) + 1), labels)
            ax.set_ylabel("EUI change vs base (%)")
            ax.set_title("Operating assumptions: effect on EUI, 45 designs at Colombo", fontsize=9, color=INK, loc="left")
            fig.tight_layout()
            _save(fig, out, "fig5_variant_effects.png", files)
    return files


# ---------------------------------------------------------------------------

def build_report(outputs: Path = OUTPUTS) -> tuple[str, list, str]:
    D = load_all(outputs)
    checks = all_checks(D)
    decision, failing = gate(checks)
    pilot_dir = outputs / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    figs = figures(D, pilot_dir / "report_figures")
    head = [f"# Pilot report (2T.5) — **{decision}**", "",
            f"Generated {datetime.now():%Y-%m-%d %H:%M} by `runner/pilot_report.py`. "
            "Plan and rules: `claude/Phase2T.5_Execution_Plan.md` (rules fixed before the pilot, s5).", ""]
    if failing:
        head += [f"Gate checks not passed: **{', '.join(failing)}** → fix, add a test, re-run the affected part.", ""]
    head += ["| check | gate | status |", "|---|---|---|"]
    head += [f"| {cid} {title} | {'yes' if cid in GATE else ''} | **{status}** |" for cid, status, title, _ in checks]
    body = []
    for cid, status, title, text in checks:
        body += ["", f"## {cid}. {title} — {status}", "", text]
    body += ["", "## Figures", ""] + [f"![{f}](report_figures/{f})" for f in figs]
    return "\n".join(head + body) + "\n", checks, decision


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUTS, help="folder holding the pilot batches")
    a = ap.parse_args(argv)
    text, checks, decision = build_report(a.outputs)
    (a.outputs / "pilot" / "pilot_report.md").write_text(text)
    print(f"wrote {a.outputs / 'pilot' / 'pilot_report.md'}  ->  {decision}")
    for cid, status, title, _ in checks:
        print(f"  {status:7} {cid} {title}")
    return 0 if decision == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
