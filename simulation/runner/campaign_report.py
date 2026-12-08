#!/usr/bin/env python3
"""
campaign_report.py - QA report for the Study 2 simulation campaign (Sub-task 2T.6).

Reads the campaign batch folders (outputs/main, outputs/holdout), checks every run and
writes outputs/campaign_report.md + outputs/campaign_figures/. Plan and rules:
claude/Phase2T.6_Execution_Plan.md (decisions 2T6-D1...D5, fixed before the campaign).

Stations, their roles and climate values come from climate/climate_metadata.csv, never
from a fixed list. Shared pieces (derived inputs, peak table, plausibility bands, plot
style) are imported from runner/pilot_report.py, so the pilot and the campaign judge
runs the same way.

CHECKS -> (status, title, markdown); status PASS | WARN | FAIL | INFO
  C  completeness     every sample row ok and parsed; the 9 targets finite and >= 0;
                      per-batch and per-station floors (2T6-D1); failures not clustered
  A  anchors          all anchors at every training station; holdout_ood anchors are the
                      same designs (all inputs equal) at every held-out station
  V  versions         one operation file (base, no variant), one git commit, no
                      uncommitted simulation code, one EnergyPlus version, samples = manifest
  R  reliability      fatal / severe / non-benign messages vs the Study 2 pilot; accepted
                      exceptions; warm-up warnings; unmet cooling hours
  P  physics          plausibility bands; coldest station lowest cooling for every anchor;
                      anchor cooling vs CDD10; heating diagnostic ~0; per-station summary
  D  directions       Spearman per training station, tier 1 (required) / tier 2 (sign)
  K  peak rule        start-up pull-down not driving the operating peak; none in week 1
  H  test sets        how far the three holdout batches sit from the training data
  M  diagnostics      latent share, humidity, cooling outside AC hours, dimming, unmet h
  S  reproducibility  re-simulated campaign runs (runner/repro_check.py) identical
  T  runtime          throughput and storage (thesis methods)

Gate 2T.6 -> 2T.7: GO if no FAIL and no WARN, REVIEW if WARN only, NO-GO if any FAIL.
Exit code 1 on any FAIL.

USAGE (from the simulation folder)
-----
  python runner/campaign_report.py                  # outputs/main + outputs/holdout
  python runner/campaign_report.py --partial        # smoke / mid-run: only rows already attempted
  python runner/campaign_report.py --set pilot sampling/samples_pilot.csv outputs/pilot --out /tmp/rep
"""

from __future__ import annotations

import argparse
import hashlib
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

from runner import err_parser, output_parser                         # noqa: E402
from runner import pilot_report as PR                                # noqa: E402

LOG = "run_log.csv"
METADATA = ROOT / "climate" / "climate_metadata.csv"
OPERATION = ROOT / "config" / "operation.yaml"
MANIFEST = ROOT / "sampling" / "samples_manifest.json"
OUTPUTS = ROOT / "outputs"
DEFAULT_SETS = [("main", ROOT / "sampling" / "samples_main.csv", OUTPUTS / "main"),
                ("holdout", ROOT / "sampling" / "samples_holdout.csv", OUTPUTS / "holdout")]
PILOT_MESSAGES = OUTPUTS / "pilot" / "err_messages.csv"       # Study 2 baseline categories
# Runs whose severe / non-benign messages were investigated and shown not to affect the
# targets (run_id, category, evidence). Listed in R; they do not FAIL or WARN it.
ACCEPTED = OUTPUTS / "accepted_exceptions.csv"
REPRO_DIR = OUTPUTS / "repro"                                 # written by runner/repro_check.py

# --- targets -----------------------------------------------------------------------------
TARGETS = {col: name for name, col in output_parser.TARGETS.items()}    # parser column -> dataset name
COOL, EUI, PEAK, LIGHTS = PR.COOL, PR.EUI, PR.PEAK, PR.LIGHTS
LATENT, HEAT = PR.LATENT, PR.HEAT
PRIMARY = {COOL: "total cooling", EUI: "EUI", PEAK: "operating peak"}
UNITS = {COOL: "kWh/m²·yr", EUI: "kWh/m²·yr", PEAK: "W/m²"}
ZONE_GROUPS = output_parser.ZONE_GROUPS
FACADE = {"north": "n", "east": "e", "south": "s", "west": "w"}

# --- rules fixed before the campaign (plan section 2 and 4, decisions 2T6-D1, 2T6-D2) ------
# C: minimum parsed runs per batch (total) and per station; other batches: 99 % of expected.
FLOORS = {"main": {"total": 3960, "per_station": 390},
          "holdout_id": {"total": 198, "per_station": None},
          "holdout_ood": {"total": 297, "per_station": 97},
          "holdout_both": {"total": 59, "per_station": None}}
GENERIC_SHARE = 0.99
CLUSTER_SHARE, CLUSTER_MIN = 0.01, 3      # > 1 % and >= 3 failed runs in one batch x station = clustered
# P
BANDS = PR.BANDS                           # EUI 40-400, cooling 15-350, peak 15-250 (pilot A3)
LATENT_SHARE_BAND = PR.LATENT_SHARE_BAND   # 0.15-0.50 at the lowland stations
# Documented exceptions to BANDS (counted as passed, listed with their decision). Bounded, so any
# other or larger excess still fails.
# 2T6-D6 (8 Dec 2026, after the campaign): 2 of 4,560 runs at 11.9-12.0 kWh/m2 total cooling -
# single-storey designs with the lightest roofs and low-SHGC glass at the coolest station; the
# anchor among them falls smoothly from Jaffna 125 to Diyatalawa 25 to Nuwara Eliya 12; no unmet
# hours, RH 62-64 %. The 15 kWh/m2 band came from the 45 pilot designs (lowest 19) and never
# reached this best-case corner. Kept in the dataset.
BAND_EXCEPTIONS = [{"target": COOL, "stations": ("nuwara_eliya",), "max_floors": 1, "min": 10.0,
                    "decision": "2T6-D6: best-case single-storey designs at the coolest station "
                                "(light roof, low-SHGC glass); real physics, kept in the dataset"}]
LOWLAND_DBT = 27.0                         # mean dry-bulb >= 27 C = hot lowland station
ANCHOR_CDD_RHO_MIN = 0.8                   # median Spearman(cooling, CDD10) over the anchors (WARN)
HEAT_MAX = 1.0                             # heating stays a diagnostic (2T3-D3) below this (WARN)
UNMET_MAX_H = 300.0                        # ASHRAE 90.1 limit on unmet occupied hours (WARN)
# D: (target, input, sign, design subset, station rule or None). Tier 1: expected sign and
# |rho| >= STRONG_RHO at every training station (FAIL). Tier 2: WARN only when the sign is
# significantly wrong (|rho| >= 2 standard errors). Tiers set from the pilot (plan 2.3).
STRONG_RHO = PR.STRONG_RHO
MIN_N_DIRECTIONS = 30
HOT = ("mean_dbt", LOWLAND_DBT)
STRONG_TESTS = ([(COOL, "shgc_x_wwr", +1, "all", None),
                 (PEAK, "shgc_x_wwr", +1, "all", None),
                 (EUI, "shgc_x_wwr", +1, "all", None),
                 (COOL, "glazing_shgc", +1, "all", None)]
                + [(f"zone_cool_supply_{g}_kwh_m2", f"wwr_{g}", +1, "all", None) for g in FACADE]
                + [(COOL, "roof_solar_absorptance", +1, "low_rise", None)])
SIGN_TESTS = [(LIGHTS, "vt_x_wwr", -1, "all", None),
              (LATENT, "infiltration_q75", +1, "all", None),
              (COOL, "wall_solar_absorptance", +1, "all", None),
              (COOL, "mean_overhang", -1, "all", None),
              (COOL, "roof_u_value", +1, "low_rise", HOT)]
LOW_RISE_MAX_FLOORS = 2
# K
FIRST_HOUR_MAX_SHARE = PR.FIRST_HOUR_MAX_SHARE
# S
REPRO_N = 10
REPRO_RTOL = 1e-9

# --- figure style (categorical pair validated: scripts/validate_palette.js, all checks pass) --
SURFACE, INK, INK2, GRID = PR.SURFACE, PR.INK, PR.INK2, PR.GRID
DOT, ACCENT = "#2a78d6", "#eb6834"          # training stations / held-out stations

spearman = PR.spearman


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _refresh(batch: Path) -> None:
    log_path = batch / LOG
    if PR._stale(batch / "err_summary.csv", log_path):
        err_parser.aggregate(batch)
    if PR._stale(batch / "results.csv", log_path):
        output_parser.parse_batch(batch)


def label(k: str, meta: pd.DataFrame | None = None) -> str:
    """Station name for tables and figures (metadata 'city', else the key title-cased)."""
    if meta is not None and k in meta.index and isinstance(meta.loc[k, "city"], str):
        return meta.loc[k, "city"]
    return k.replace("_", " ").title()


def add_derived(d: pd.DataFrame) -> pd.DataFrame:
    if not len(d):
        return d
    d = PR.add_derived(d)
    d["mean_overhang"] = d[[f"overhang_depth_{c}" for c in FACADE.values()]].mean(axis=1)
    return d


def load(sets, partial: bool = False) -> dict:
    """sets = [(name, samples_csv, batch_dir)]. Returns the frames every check uses."""
    if not PR.INPUTS:
        from sampling.transform import load_design_space
        PR.INPUTS = load_design_space().sampled_names
    meta = pd.read_csv(METADATA).set_index("key")
    S, logs, res, es, em, rerr, rwarn, batches = [], [], [], [], [], [], [], []
    for name, samples, batch in sets:
        samples, batch = Path(samples), Path(batch)
        s = pd.read_csv(samples)
        s.insert(0, "set", name)
        if not (batch / LOG).exists():
            if not partial:
                S.append(s)
            batches.append({"name": name, "samples": samples, "dir": batch, "ran": False})
            continue
        _refresh(batch)
        log = pd.read_csv(batch / LOG).drop_duplicates("run_id", keep="last")
        if partial:
            s = s[s.run_id.isin(log.run_id)]
        S.append(s)
        logs.append(log)
        res.append(_read(batch / "results.csv"))
        es.append(_read(batch / "err_summary.csv"))
        em.append(_read(batch / "err_messages.csv"))
        rerr.append(_read(batch / "results_errors.csv"))
        rwarn.append(_read(batch / "results_warnings.csv"))
        batches.append({"name": name, "samples": samples, "dir": batch, "ran": True})
    if not logs:
        raise SystemExit("no batch has been run yet (no run_log.csv found)")

    def cat(xs):
        xs = [x for x in xs if len(x)]
        return pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()

    S, log, R = cat(S), cat(logs), cat(res)
    feats = meta.reset_index().rename(columns={"key": "climate_key"})
    keep = ["climate_key", "role", "cdd10", "mean_dbt", "hdd18"]
    d = pd.DataFrame()
    if len(R):
        d = S.merge(R.drop(columns=["n_floors"], errors="ignore"), on="run_id", how="inner")
        d = add_derived(d.merge(feats[keep], on="climate_key", how="left"))
    keys = sorted(set(S.climate_key))
    order = meta.loc[keys].sort_values("cdd10", ascending=False).index.tolist()
    return {"samples": S, "log": log, "data": d, "err_sum": cat(es), "err_msg": cat(em),
            "res_err": cat(rerr), "res_warn": cat(rwarn), "meta": meta, "order": order,
            "training": [k for k in order if meta.loc[k, "role"] == "training"],
            "holdout_stations": [k for k in order if meta.loc[k, "role"] == "holdout"],
            "all_training": meta[meta.role == "training"].sort_values("cdd10", ascending=False).index.tolist(),
            "batches": batches, "partial": partial,
            "base_operation_sha": _sha256(OPERATION),
            "manifest": json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {},
            "repro": _read(REPRO_DIR / "results.csv")}


def _fmt(x, nd: int = 2) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def _worst(statuses) -> str:
    rank = {"PASS": 0, "INFO": 0, "WARN": 1, "FAIL": 2}
    return max(statuses, key=lambda s: rank[s]) if statuses else "PASS"


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_completeness(D) -> tuple:
    S, log, d = D["samples"], D["log"], D["data"]
    status_of = log.set_index("run_id").status if len(log) else pd.Series(dtype=object)
    parsed = set(d.run_id) if len(d) else set()
    S = S.assign(status=S.run_id.map(status_of).fillna("not run"), parsed=S.run_id.isin(parsed))
    T = list(TARGETS)
    bad = pd.DataFrame()
    if len(d):
        v = d[T].astype(float)
        mask = ~np.isfinite(v) | (v < 0)
        bad = d.loc[mask.any(axis=1), ["run_id", *[t for t in T if mask[t].any()]]]
    order = {k: i for i, k in enumerate(D["order"])}
    lines = ["| batch | station | expected | ok | parsed | failed | build error | not run |",
             "|---|---|---|---|---|---|---|---|"]
    for (b, k), x in sorted(S.groupby(["batch", "climate_key"]), key=lambda kv: (kv[0][0], order[kv[0][1]])):
        lines.append(f"| {b} | {label(k, D['meta'])} | {len(x)} | {(x.status == 'ok').sum()} | "
                     f"{int(x.parsed.sum())} | {(x.status == 'failed').sum()} | "
                     f"{(x.status == 'build_error').sum()} | {(x.status == 'not run').sum()} |")
    statuses, floor_lines = [], []
    for b, x in S.groupby("batch"):
        n, p = len(x), int(x.parsed.sum())
        fl = FLOORS.get(b, {"total": math.floor(GENERIC_SHARE * n), "per_station": None})
        tot_ok = p >= fl["total"]
        per = x.groupby("climate_key").parsed.sum()
        low = [k for k, v in per.items() if fl["per_station"] is not None and v < fl["per_station"]]
        txt = f"- {b}: {p}/{n} parsed (floor {fl['total']}"
        txt += f", ≥ {fl['per_station']} per station)" if fl["per_station"] else ")"
        if low:
            txt += " — **below the station floor: " + ", ".join(f"{label(k, D['meta'])} {int(per[k])}"
                                                               for k in low) + "**"
        floor_lines.append(txt)
        statuses.append("PASS" if p == n else ("WARN" if tot_ok and not low else "FAIL"))
    # failures clustered in one batch x station?
    fails = S[S.status.isin(["failed", "build_error"])]
    clustered = []
    for (b, k), x in S.groupby(["batch", "climate_key"]):
        nf = int(x.status.isin(["failed", "build_error"]).sum())
        if nf >= CLUSTER_MIN and nf / len(x) > CLUSTER_SHARE:
            clustered.append(f"{b} × {label(k, D['meta'])}: {nf}/{len(x)}")
    if len(fails):
        lines += ["", "Failed runs by design set: " + ", ".join(
            f"{s} {n}" for s, n in fails.design_set.value_counts().items())]
    if clustered:
        lines += ["", "**Clustered failures** (> 1 % and ≥ 3 runs in one batch and station — "
                  "suspect a generator problem): " + "; ".join(clustered)]
    lines += ["", "Floors (decision 2T6-D1):"] + floor_lines
    nok = S[~S.status.isin(["ok", "not run"])]
    if len(nok):
        msg = log.set_index("run_id").message
        lines += ["", "Runs not ok:"] + [f"- `{r}` ({st}): {str(msg.get(r, ''))[:120]}"
                                         for r, st in zip(nok.run_id[:25], nok.status[:25])]
        if len(nok) > 25:
            lines.append(f"- … {len(nok) - 25} more")
    if len(D["res_err"]):
        lines += ["", f"**Parser problems: {len(D['res_err'])}** — "
                  + ", ".join(D["res_err"].run_id.astype(str)[:10])]
    if len(bad):
        lines += ["", f"**Runs with NaN/inf/negative targets: {len(bad)}** — "
                  + ", ".join(bad.run_id.astype(str)[:15])]
    for b in D["batches"]:
        if not b["ran"]:
            lines.append(f"\n`{b['dir']}` has not been run.")
    if len(bad) or len(D["res_err"]) or clustered:
        status = "FAIL"
    elif D["partial"]:
        status = "INFO"
    else:
        status = _worst(statuses)
    return status, "C. Completeness and target validity", "\n".join(lines)


def check_anchors(D) -> tuple:
    S, d, m = D["samples"], D["data"], D["meta"]
    A = S[S.design_set == "anchor"]
    if A.empty:
        return "INFO", "A. Anchor integrity", "No anchor designs in these batches."
    lines, status = [], "PASS"
    got = (d[d.design_set == "anchor"].groupby("design_id").climate_key.agg(set) if len(d)
           else pd.Series(dtype=object))
    for role, keys in (("training", D["all_training"]),
                       ("held-out", m[m.role == "holdout"].index.tolist())):
        sub = A[A.climate_key.isin(keys)]
        if sub.empty:
            continue
        expected = sub.groupby("design_id").climate_key.agg(set)
        missing = {g: sorted(e - got.get(g, set())) for g, e in expected.items() if e - got.get(g, set())}
        n_cl = expected.map(len)
        lines.append(f"- {role} stations: {len(expected)} anchors, {n_cl.min()}–{n_cl.max()} stations each; "
                     f"complete: **{len(expected) - len(missing)}/{len(expected)}**")
        if missing:
            status = "WARN"
            lines += [f"  - {g}: missing " + ", ".join(label(k, m) for k in v)
                      for g, v in list(missing.items())[:20]]
    # the same anchor must be the same building everywhere (inputs identical)
    inputs = [c for c in PR.INPUTS if c in A.columns]
    spread = A.groupby("design_id")[inputs].nunique()
    differ = spread[(spread > 1).any(axis=1)]
    lines.append(f"- Anchors whose inputs differ between stations: **{len(differ)}**")
    if len(differ):
        status = "FAIL"
        lines += [f"  - {g}: " + ", ".join(c for c in inputs if row[c] > 1) for g, row in differ.head(20).iterrows()]
    lines.append("\nIncomplete anchors stay in the data (cross-validation by `design_id` copes with gaps); "
                 "an anchor that is not the same design everywhere would break the new-station test.")
    return status, "A. Anchor integrity", "\n".join(lines)


def check_versions(D) -> tuple:
    """Every run made with the base operation file, one code version, one EnergyPlus."""
    lines, problems = [], []
    base = D["base_operation_sha"]
    commits, eplus, dirty, unrecorded = set(), set(), [], []
    sample_sha = {k: v.get("sha256") for k, v in D["manifest"].get("outputs", {}).items()}
    lines += ["| batch | sessions | operation file | git commit | EnergyPlus | samples = manifest |",
              "|---|---|---|---|---|---|"]
    for b in D["batches"]:
        if not b["ran"]:
            continue
        op = _sha256(b["dir"] / "operation.yaml")
        op_ok = op == base
        if not op_ok:
            problems.append(f"{b['name']}: batch operation.yaml {op[:12] or 'missing'} ≠ config/operation.yaml {base[:12]}")
        meta_path = b["dir"] / "run_meta.json"
        hist = json.loads(meta_path.read_text()) if meta_path.exists() else []
        cm = set()
        for i, h in enumerate(hist):
            if not h.get("git_commit"):
                unrecorded.append(f"{b['name']} session {i + 1}")
            else:
                cm.add(h["git_commit"])
            if h.get("git_dirty_paths") or h.get("allow_dirty"):
                dirty.append(f"{b['name']} session {i + 1}: " + ", ".join(h.get("git_dirty_paths") or ["--allow-dirty"]))
            eplus.add(h.get("energyplus"))
            if h.get("operation_sha256") and h["operation_sha256"] != base:
                problems.append(f"{b['name']} session {i + 1}: operation {h['operation_sha256'][:12]} ≠ base")
        commits |= cm
        sm = {Path(h.get("samples", "")).name: h.get("samples_sha256") for h in hist}
        s_ok = all(sample_sha.get(n) in (None, s) for n, s in sm.items())
        if not s_ok:
            problems.append(f"{b['name']}: samples file differs from samples_manifest.json")
        lines.append(f"| {b['name']} | {len(hist)} | {'base' if op_ok else '**different**'} | "
                     f"{', '.join(c[:9] for c in sorted(cm)) or '—'} | "
                     f"{', '.join(Path(e).parent.name for e in {h.get('energyplus') for h in hist} if e) or '—'} | "
                     f"{'yes' if s_ok else '**no**'} |")
    d = D["data"]
    if len(d) and "operation_sha256" in d:
        wrong = d[d.operation_sha256 != base]
        lines.append(f"\n- Runs parsed with another operation file: **{len(wrong)}**")
        if len(wrong):
            problems.append(f"{len(wrong)} runs have another operation_sha256 (e.g. {wrong.run_id.iloc[0]})")
        v = set(d.ep_version.astype(str)) if "ep_version" in d else set()
        lines.append(f"- EnergyPlus version in the results: {', '.join(sorted(v)) or '—'}")
        if len(v) > 1:
            problems.append(f"{len(v)} EnergyPlus versions in the results")
    if len(commits) > 1:
        problems.append(f"{len(commits)} git commits across sessions: " + ", ".join(c[:9] for c in sorted(commits)))
    if unrecorded:
        problems.append("code version not recorded (run with the 2T.6 batch runner): " + ", ".join(unrecorded[:6]))
    if dirty:
        problems.append("uncommitted simulation code: " + "; ".join(dirty[:6]))
    if len({e for e in eplus if e}) > 1:
        problems.append("more than one EnergyPlus executable: " + ", ".join(sorted(e for e in eplus if e)))
    lines += ["", "Problems:" if problems else "No problems: one operation file, one code version, one EnergyPlus."]
    lines += [f"- {p}" for p in problems]
    return ("FAIL" if problems else "PASS"), "V. Version consistency", "\n".join(lines)


def _baseline_categories() -> set:
    em = _read(PILOT_MESSAGES)
    return set(em.category) if len(em) else {"unused_construction"}


def _accepted() -> set:
    a = _read(ACCEPTED)
    return set(zip(a.run_id, a.category)) if len(a) else set()


def check_reliability(D, accepted: set | None = None) -> tuple:
    es, em, S, log, m = D["err_sum"], D["err_msg"], D["samples"], D["log"], D["meta"]
    base = _baseline_categories()
    accepted = _accepted() if accepted is None else accepted
    fatal = int(es.terminated_fatal.sum()) if len(es) else 0
    sev = (es[pd.to_numeric(es.reported_severe, errors="coerce").fillna(0) > 0].run_id.tolist()
           if len(es) else [])
    retried = int((log.attempts > 1).sum()) if "attempts" in log else 0
    lines = [f"- .err files parsed: {len(es)}; clean (no severe, only benign warnings): "
             f"{int(es.clean.sum()) if len(es) else 0}",
             f"- Fatal: **{fatal}**; runs with severe errors: **{len(sev)}**"
             + (f" ({', '.join(sev[:15])}{' …' if len(sev) > 15 else ''})" if sev else ""),
             f"- Runs that needed a retry: {retried}",
             f"- Baseline (Study 2 pilot) message categories: {', '.join(sorted(base))}"]
    if len(em):
        acc_mask = pd.Series([(r, c) in accepted for r, c in zip(em.run_id, em.category)], index=em.index)
    else:
        acc_mask = pd.Series(dtype=bool)
    acc_runs = set(em[acc_mask].run_id) if len(em) else set()
    def _severe_accepted(r: str) -> bool:
        rows = em[(em.run_id == r) & (em.level == "Severe")] if len(em) else em
        return len(rows) > 0 and all((r, c) in accepted for c in rows.category)
    open_sev = [r for r in sev if not _severe_accepted(r)]
    if acc_runs:
        lines.append(f"- Reviewed and accepted (`{ACCEPTED.name}`): {', '.join(sorted(acc_runs))}")
    status = "FAIL" if fatal or open_sev else "PASS"
    if len(em):
        em = em[~acc_mask]
        em = em.assign(climate_key=em.run_id.map(S.set_index("run_id").climate_key), new=~em.category.isin(base))
        for c, g in em[(em.benign == 1) & em.new].groupby("category"):
            per = g.groupby("climate_key").run_id.nunique()
            lines.append(f"- New benign category `{c}` (reviewed in err_parser): "
                         + ", ".join(f"{label(k, m)} {n}" for k, n in per.items()) + " runs")
        warm = em[em.text.astype(str).str.contains("warmup", case=False, na=False)]
        if len(warm):
            status = "WARN" if status == "PASS" else status
            lines.append(f"- **Warm-up not converged (50 days)**: {warm.run_id.nunique()} runs — check them with "
                         "`runner/warmup_check.py` and list them in the accepted file if the targets do not move")
        flagged = em[em.benign == 0]
        if len(flagged):
            status = "WARN" if status == "PASS" else status
            cols = [k for k in D["order"] if k in set(flagged.climate_key)]
            piv = flagged.groupby(["category", "level", "climate_key"]).run_id.nunique().unstack(fill_value=0)
            lines += ["", "Non-benign categories (runs per station):", "",
                      "| category | level | new | " + " | ".join(label(k, m) for k in cols) + " |",
                      "|---|---|---|" + "---|" * len(cols)]
            for (c, lvl), row in piv.iterrows():
                lines.append(f"| {c} | {lvl} | {'yes' if c not in base else ''} | "
                             + " | ".join(str(int(row.get(k, 0)) or "") for k in cols) + " |")
            lines += ["", "Signatures:"] + [f"- `{s}` ({n}×)" for s, n in
                                            flagged.signature.value_counts().head(15).items()]
    d = D["data"]
    if len(d) and "unmet_cool_h" in d:
        u = d.unmet_cool_h
        over = d[u > UNMET_MAX_H]
        lines.append(f"- Unmet cooling (occupied hours): median {u.median():.1f}, max {u.max():.1f} "
                     f"(`{d.loc[u.idxmax(), 'run_id']}`); runs > 10 h: {(u > 10).sum()}; "
                     f"runs > {UNMET_MAX_H:.0f} h (ASHRAE 90.1 limit): **{len(over)}**")
        if len(over):
            status = "WARN" if status == "PASS" else status
    return status, "R. Reliability (EnergyPlus messages)", "\n".join(lines)


def check_physics(D) -> tuple:
    d, m, order = D["data"], D["meta"], D["order"]
    if d.empty:
        return "INFO", "P. Physics by station", "No parsed runs."
    status, lines = "PASS", []
    # 1. plausibility bands (every run) and latent share at the hot lowland stations
    out, accepted = [], []
    for t, (lo, hi) in BANDS.items():
        bad = d[(d[t] < lo) | (d[t] > hi)]
        for ex in (e for e in BAND_EXCEPTIONS if e["target"] == t):
            ok = (bad.climate_key.isin(ex["stations"]) & (bad.n_floors <= ex["max_floors"])
                  & (bad[t] >= ex["min"]) & (bad[t] < lo))
            if ok.any():
                accepted.append(f"{PRIMARY[t]}: {int(ok.sum())} runs between {ex['min']:g} and {lo:g} accepted "
                                f"({', '.join(f'`{r}` {v:.1f}' for r, v in zip(bad[ok].run_id, bad[ok][t]))}) — "
                                f"{ex['decision']}")
            bad = bad[~ok]
        if len(bad):
            out.append(f"{PRIMARY[t]}: {len(bad)} runs outside {lo:g}–{hi:g} "
                       f"(e.g. `{bad.run_id.iloc[0]}` {bad[t].iloc[0]:.1f})")
    hot = d[d.mean_dbt >= LOWLAND_DBT]
    ls = hot.latent_share.dropna()
    lbad = hot[(hot.latent_share < LATENT_SHARE_BAND[0]) | (hot.latent_share > LATENT_SHARE_BAND[1])]
    if len(lbad):
        out.append(f"latent share at hot lowland stations: {len(lbad)} runs outside "
                   f"{LATENT_SHARE_BAND[0]:.2f}–{LATENT_SHARE_BAND[1]:.2f}")
    lines.append("- Plausibility bands (all runs): " + ("**FAIL** — " + "; ".join(out) if out else
                 ("all inside, except the accepted runs below: " if accepted else "all inside ")
                 + "; ".join(f"{PRIMARY[t]} {lo:g}–{hi:g}" for t, (lo, hi) in BANDS.items())
                 + (f"; latent share {ls.min():.2f}–{ls.max():.2f} at stations with mean dry-bulb ≥ "
                    f"{LOWLAND_DBT:g} °C" if len(ls) else "")))
    lines += [f"- **Accepted exception:** {a}" for a in accepted]
    if out:
        status = "FAIL"
    # 2. coldest training station has the lowest cooling for every anchor
    tr = d[d.climate_key.isin(D["training"]) & (d.design_set == "anchor")]
    w = tr.pivot_table(index="design_id", columns="climate_key", values=COOL)
    if w.shape[1] >= 2 and len(w):
        coldest = min(w.columns, key=lambda k: m.loc[k, "cdd10"])
        lowest = w.idxmin(axis=1)
        wrong = lowest[lowest != coldest]
        lines.append(f"- {label(coldest, m)} (lowest CDD10) has the lowest total cooling for "
                     f"**{len(w) - len(wrong)}/{len(w)}** anchors"
                     + (": exceptions " + ", ".join(f"{i} ({label(s, m)})" for i, s in wrong.head(10).items())
                        if len(wrong) else ""))
        if len(wrong):
            status = "FAIL"
        # 3. anchor screen: cooling rises with CDD10 across stations
        if w.shape[1] >= 4:
            cdd = m.loc[w.columns, "cdd10"]
            rho = w.apply(lambda r: spearman(r.dropna(), cdd[r.dropna().index]), axis=1).dropna()
            lines.append(f"- Anchors, total cooling vs CDD10 across stations: median ρ {rho.median():+.2f}, "
                         f"min {rho.min():+.2f} (screen: median ≥ {ANCHOR_CDD_RHO_MIN})")
            med = w.median().sort_values(ascending=False)
            lines.append("- Median anchor cooling by station: " + " > ".join(
                f"{label(k, m)} {v:.0f}" for k, v in med.items()))
            if rho.median() < ANCHOR_CDD_RHO_MIN:
                status = "WARN" if status == "PASS" else status
    # 4. heating diagnostic
    if HEAT in d:
        hmax = d[HEAT].max()
        lines.append(f"- Heating (diagnostic): max {hmax:.2f} kWh/m²·yr (`{d.loc[d[HEAT].idxmax(), 'run_id']}`; "
                     f"limit {HEAT_MAX:g})")
        if hmax >= HEAT_MAX:
            status = "WARN" if status == "PASS" else status
    # 5. per-station summary
    lines += ["", "Median [5th–95th percentile] per station (ordered by CDD10, hottest first):", "",
              "| station | role | n | " + " | ".join(f"{n} ({UNITS[t]})" for t, n in PRIMARY.items())
              + " | lighting (kWh/m²·yr) |", "|---|---|---|" + "---|" * (len(PRIMARY) + 1)]
    for k in order:
        g = d[d.climate_key == k]
        if g.empty:
            continue
        cells = [f"{g[t].median():.1f} [{g[t].quantile(.05):.1f}–{g[t].quantile(.95):.1f}]"
                 for t in [*PRIMARY, LIGHTS]]
        lines.append(f"| {label(k, m)} | {m.loc[k, 'role']} | {len(g)} | " + " | ".join(cells) + " |")
    return status, "P. Physics by station", "\n".join(lines)


def _direction_frame(D) -> pd.DataFrame:
    d = D["data"]
    if d.empty:
        return d
    tr = d[d.climate_key.isin(D["training"]) & (d.design_set != "edge")]     # edge = pilot extremes
    main = tr[tr.batch == "main"]
    return main if len(main) else tr


def _subset(g: pd.DataFrame, subset: str) -> pd.DataFrame:
    return g[g.n_floors <= LOW_RISE_MAX_FLOORS] if subset == "low_rise" else g


def _name(col: str) -> str:
    if col.startswith("zone_cool_supply_"):
        return f"{col.split('_')[3]} zone cooling"
    return {COOL: "total cooling", EUI: "EUI", PEAK: "operating peak", LIGHTS: "lighting",
            LATENT: "latent cooling"}.get(col, col)


def check_directions(D) -> tuple:
    L, m = _direction_frame(D), D["meta"]
    if L.empty:
        return "INFO", "D. Direction of effects", "No training-station runs."
    n = L.groupby("climate_key").size()
    cl = [k for k in D["training"] if n.get(k, 0) >= MIN_N_DIRECTIONS]
    if not cl:
        return "INFO", "D. Direction of effects", (f"Too few runs per station (max {n.max()}, "
                                                    f"need {MIN_N_DIRECTIONS}).")
    lines = [f"Spearman ρ per training station on {'the main batch' if (L.batch == 'main').any() else 'these runs'} "
             f"(n = {n[cl].min()}–{n[cl].max()} per station; 1–2-storey subset ≈ 40 %). "
             f"**Bold** = tier 1, required at every station: expected sign and |ρ| ≥ {STRONG_RHO} (FAIL). "
             "*Italic* = tier 2: WARN only if the sign is significantly wrong (|ρ| ≥ 2 standard errors, ✗); "
             "✓ = expected sign and significant. Plain = rule does not apply at that station; 'n = …' = "
             f"fewer than {MIN_N_DIRECTIONS} runs in the subset, not judged.", "",
             "| target | input | exp. | designs | " + " | ".join(label(k, m) for k in cl) + " |",
             "|---|---|---|---|" + "---|" * len(cl)]
    status, results = "PASS", []
    for tier, tests in ((1, STRONG_TESTS), (2, SIGN_TESTS)):
        for t, x, sign, subset, rule in tests:
            cells = []
            for k in cl:
                g = _subset(L[L.climate_key == k], subset)
                rho = spearman(g[t], g[x]) if len(g) >= MIN_N_DIRECTIONS else float("nan")
                applies = rule is None or float(m.loc[k, rule[0]]) >= rule[1]
                if applies and len(g) < MIN_N_DIRECTIONS:          # too few runs to judge (e.g. the pilot)
                    cells.append(f"n = {len(g)}")
                    results.append({"tier": tier, "target": t, "input": x, "station": k, "rho": rho,
                                    "applies": False, "ok": False, "wrong": False})
                    continue
                thr = STRONG_RHO if tier == 1 else 2 / np.sqrt(max(len(g) - 1, 1))
                ok = not np.isnan(rho) and np.sign(rho) == sign and abs(rho) >= thr
                wrong = not np.isnan(rho) and np.sign(rho) == -sign and abs(rho) >= thr
                txt = _fmt(rho)
                if tier == 1:
                    if applies and not ok:
                        status = "FAIL"
                    cells.append(f"**{txt}**" + ("" if ok or not applies else " ❌") if applies else txt)
                else:
                    if applies and wrong and status == "PASS":
                        status = "WARN"
                    mark = " ✗" if wrong else (" ✓" if ok else "")
                    cells.append(f"*{txt}*{mark}" if applies else txt)
                results.append({"tier": tier, "target": t, "input": x, "station": k, "rho": rho,
                                "applies": applies, "ok": ok, "wrong": wrong})
            desc = "1–2 storeys" if subset == "low_rise" else "all"
            if rule:
                desc += f", mean DBT ≥ {rule[1]:g} °C"
            lines.append(f"| {_name(t)} | {x} | {'+' if sign > 0 else '−'} | {desc} | " + " | ".join(cells) + " |")
    D["direction_results"] = pd.DataFrame(results)
    lines.append("\nInputs without a fixed physical direction (floor area, storeys, orientation, thermal mass, "
                 "glazing U, …) are shown in the heatmap figure, not judged.")
    return status, "D. Direction of effects", "\n".join(lines)


def _operation():
    from idf_generator.operation.operation import load_operation
    return load_operation(OPERATION)


def check_peaks(D) -> tuple:
    d, m = D["data"], D["meta"]
    if d.empty:
        return "INFO", "K. Peak rule", "No parsed runs."
    op = _operation()
    pt = PR.peak_table(d, op)
    if not len(pt):
        return "FAIL", "K. Peak rule", "No operating peaks found."
    pt = pt.join(d[["climate_key"]])
    share = pt.first_hour.mean()
    per = pt.groupby("climate_key").first_hour.mean()
    wk = pt.weekday.value_counts(normalize=True)
    hr = pt.hour.value_counts(normalize=True).sort_index()
    months = pt.date.map(lambda x: x.month).value_counts().sort_index()
    ratio = (d["peak_cool_startup_w_m2"] / d[PEAK]).replace([np.inf], np.nan).dropna()
    lines = [f"- Runs: {len(pt)}. Peaks in the first hour the rule keeps (start-up pull-down still showing?): "
             f"**{100 * share:.0f} %** (limit {100 * FIRST_HOUR_MAX_SHARE:.0f} %); per station "
             + ", ".join(f"{label(k, m)} {100 * v:.0f} %" for k, v in per.reindex(D['order']).dropna().items()),
             f"- Peaks in the run-start week: **{int(pt.week1.sum())}**",
             "- Weekday: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in wk.items()),
             "- Hour ending: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in hr.items()),
             "- Month: " + ", ".join(f"{datetime(2026, mm, 1):%b} {n}" for mm, n in months.items()),
             f"- Raw start-up peak / operating peak: median {ratio.median():.2f}, max {ratio.max():.2f}"]
    bad = share > FIRST_HOUR_MAX_SHARE or pt.week1.any()
    D["peak_table"] = pt
    return ("FAIL" if bad else "PASS"), "K. Peak rule", "\n".join(lines)


def check_test_sets(D) -> tuple:
    d, m = D["data"], D["meta"]
    if d.empty:
        return "INFO", "H. Test-set coverage", "No parsed runs."
    lines = []
    main = d[d.batch == "main"]
    T = [COOL, EUI, PEAK, LIGHTS]
    hid = d[d.batch == "holdout_id"]
    if len(hid) and len(main):
        rng = main.groupby("climate_key")[T].agg(["min", "max"])
        lines += ["**New designs at training stations** (`holdout_id`): share of runs inside the training "
                  "range of the same station:", "", "| target | inside |", "|---|---|"]
        for t in T:
            lo, hi = hid.climate_key.map(rng[(t, "min")]), hid.climate_key.map(rng[(t, "max")])
            lines.append(f"| {_name(t)} | {hid[t].between(lo, hi).mean():.1%} |")
        lines.append("")
    tr = m[m.role == "training"]
    from climate.climate_features import CONTINUOUS_FEATURES, TROPICAL_CANDIDATES
    feats = [f for f in dict.fromkeys([*CONTINUOUS_FEATURES, *TROPICAL_CANDIDATES]) if f in m.columns]
    ho = [k for k in D["holdout_stations"]]
    if ho:
        lines += ["**Held-out stations**: climate values vs the training range (climate indices are "
                  "chosen in 3T.2; all candidates shown):", "",
                  "| value | training min | training max | " + " | ".join(label(k, m) for k in ho) + " |",
                  "|---|---|---|" + "---|" * len(ho)]
        for f in feats:
            lo, hi = tr[f].min(), tr[f].max()
            cells = []
            for k in ho:
                v = m.loc[k, f]
                cells.append(f"{v:g} **below**" if v < lo else (f"{v:g} **above**" if v > hi else f"{v:g}"))
            lines.append(f"| {f} | {lo:g} | {hi:g} | " + " | ".join(cells) + " |")
        lines.append("")
    ood = d[d.batch == "holdout_ood"]
    A = main[main.design_set == "anchor"] if len(ood) and len(main) else main.iloc[0:0]
    if len(A):
        rng = A.groupby("design_id")[T].agg(["min", "max"])
        lines += ["**Anchors at held-out stations** (`holdout_ood`): share of runs inside the same design's "
                  "range over the training stations:", "",
                  "| station | " + " | ".join(_name(t) for t in T) + " |", "|---|" + "---|" * len(T)]
        for k, g in ood.groupby("climate_key"):
            cells = [f"{g[t].between(g.design_id.map(rng[(t, 'min')]), g.design_id.map(rng[(t, 'max')])).mean():.0%}"
                     for t in T]
            lines.append(f"| {label(k, m)} | " + " | ".join(cells) + " |")
        lines.append("")
    both = d[d.batch == "holdout_both"]
    if len(both) and len(main):
        lines += ["**New designs at held-out stations** (`holdout_both`): share inside the pooled training range: "
                  + ", ".join(f"{_name(t)} {both[t].between(main[t].min(), main[t].max()).mean():.0%}"
                              for t in T), ""]
    if not lines:
        lines = ["No holdout runs in these batches."]
    lines.append("Values outside the training range make that part of the test an extrapolation; Phase 3T "
                 "reports the three test sets separately (RQ1).")
    return "INFO", "H. Test-set coverage", "\n".join(lines)


def check_diagnostics(D) -> tuple:
    d, m = D["data"], D["meta"]
    if d.empty:
        return "INFO", "M. Diagnostics", "No parsed runs."
    lines = ["| station | latent share (median) | RH mean % (median) | cooling outside AC hours (max %) | "
             "dimming multiplier (median) | lighting variation | unmet cooling h (median / max) |",
             "|---|---|---|---|---|---|---|"]
    for k in D["order"]:
        g = d[d.climate_key == k]
        if g.empty:
            continue
        cv = g[LIGHTS].std() / g[LIGHTS].mean() if len(g) > 1 else float("nan")
        lines.append(f"| {label(k, m)} | {g.latent_share.median():.2f} | {g.rh_mean_pct.median():.1f} | "
                     f"{100 * g.cool_outside_ac_frac.max():.3f} | {g.dl_power_mult_mean.median():.2f} | "
                     f"{100 * cv:.1f} % | {g.unmet_cool_h.median():.1f} / {g.unmet_cool_h.max():.1f} |")
    return "INFO", "M. Diagnostics", "\n".join(lines)


def check_repro(D) -> tuple:
    rep, d = D["repro"], D["data"]
    title = "S. Reproducibility"
    if rep is None or not len(rep):
        return ("INFO" if D["partial"] else "FAIL"), title, (
            "No re-simulated runs found (`outputs/repro/results.csv`): run `python runner/repro_check.py`.")
    both = d.merge(rep, on="run_id", suffixes=("", "__rep")) if len(d) else pd.DataFrame()
    cols = [c for c in output_parser.COLUMNS
            if c in rep.columns and pd.api.types.is_numeric_dtype(rep[c]) and c in d.columns]
    if both.empty:
        return "FAIL", title, "None of the re-simulated runs is in the campaign results."
    worst, where = 0.0, ""
    for c in cols:
        a, b = both[c].astype(float), both[f"{c}__rep"].astype(float)
        rel = ((a - b).abs() / a.abs().clip(lower=1e-12)).where(~(a.isna() & b.isna()), 0.0).fillna(np.inf)
        if rel.max() > worst:
            worst, where = float(rel.max()), f"{c} in `{both.run_id[rel.idxmax()]}`"
    tag_cols = [c for c in output_parser.COLUMNS if c.endswith("_at") and c in rep.columns]
    # empty peak times (no heating peak) are equal on both sides: compare as text with "" for missing
    tags_differ = sum(int((both[c].fillna("").astype(str) != both[f"{c}__rep"].fillna("").astype(str)).sum())
                      for c in tag_cols)
    lines = [f"- Re-simulated runs compared: **{len(both)}** (needed {REPRO_N}); columns compared: "
             f"{len(cols)} numeric + {len(tag_cols)} peak times",
             f"- Largest relative difference: **{worst:.2e}**" + (f" ({where})" if worst else "")
             + f" (limit {REPRO_RTOL:g}); peak times that differ: {tags_differ}",
             "- Runs: " + ", ".join(f"`{r}`" for r in both.run_id)]
    ok = worst <= REPRO_RTOL and tags_differ == 0 and len(both) >= REPRO_N
    return ("PASS" if ok else "FAIL"), title, "\n".join(lines)


def check_runtime(D) -> tuple:
    lines = ["| batch | runs on disk | GB | MB/run | EnergyPlus s/run (median / p90 / max) | wall h | "
             "s/run throughput |", "|---|---|---|---|---|---|---|"]
    for b in D["batches"]:
        if not b["ran"]:
            continue
        batch = b["dir"]
        log = pd.read_csv(batch / LOG).drop_duplicates("run_id", keep="last")
        ids = set(log.run_id)
        size = nd = 0
        for p in batch.iterdir():
            if p.is_dir() and p.name in ids:
                nd += 1
                size += sum(f.stat().st_size for f in p.iterdir() if f.is_file())
        wall = sub = 0.0
        meta = batch / "run_meta.json"
        if meta.exists():
            for h in json.loads(meta.read_text()):
                if h.get("finished"):
                    wall += (datetime.fromisoformat(h["finished"]) - datetime.fromisoformat(h["started"])).total_seconds()
                    sub += h.get("n_submitted", 0)
        ok = log[log.status == "ok"]
        lines.append(f"| {b['name']} | {nd} | {size / 1e9:.2f} | {size / max(nd, 1) / 1e6:.2f} | "
                     f"{ok.sim_s.median():.1f} / {ok.sim_s.quantile(.9):.1f} / {ok.sim_s.max():.1f} | "
                     f"{wall / 3600:.2f} | {wall / sub if sub else float('nan'):.1f} |")
    return "INFO", "T. Runtime and disk", "\n".join(lines)


CHECKS = [check_completeness, check_anchors, check_versions, check_reliability, check_physics,
          check_directions, check_peaks, check_test_sets, check_diagnostics, check_repro, check_runtime]


def gate(checks) -> str:
    st = [c[0] for c in checks]
    return "NO-GO" if "FAIL" in st else ("REVIEW" if "WARN" in st else "GO")


# ---------------------------------------------------------------------------
# Figures (static PNGs for the markdown report; labels use station names and plain
# target names only - no internal step or decision codes)
# ---------------------------------------------------------------------------

def figures(D, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    d, m = D["data"], D["meta"]
    if d.empty:
        return []
    out.mkdir(parents=True, exist_ok=True)
    order = [k for k in D["order"] if k in set(d.climate_key)]
    hold = set(D["holdout_stations"])
    files, rng = [], np.random.default_rng(0)
    col = lambda k: ACCENT if k in hold else DOT                                         # noqa: E731
    legend = [Line2D([], [], marker="o", ls="", color=DOT, label="training station"),
              Line2D([], [], marker="o", ls="", color=ACCENT, label="held-out station"),
              Line2D([], [], color=INK, lw=2, label="median")]

    def save(fig, name):
        fig.savefig(out / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        files.append(name)

    # 1. primary targets by station
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), facecolor=SURFACE)
    for ax, (t, name) in zip(axes, PRIMARY.items()):
        PR._style(ax)
        for i, k in enumerate(order):
            v = d[d.climate_key == k][t].values
            med = np.median(v)
            if len(v) > 150:
                v = rng.choice(v, 150, replace=False)
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=9, color=col(k), alpha=0.5,
                       edgecolor="none", zorder=3)
            ax.hlines(med, i - 0.32, i + 0.32, color=INK, linewidth=2, zorder=4)
        ax.set_xticks(range(len(order)), [label(k, m) for k in order], rotation=60, fontsize=7.5)
        ax.set_title(f"{name[0].upper() + name[1:]} ({UNITS[t]})", fontsize=9.5, color=INK, loc="left")
    axes[-1].legend(handles=legend, fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle("Simulated results by weather station, hottest (most cooling degree-days) on the left; "
                 "up to 150 runs shown per station", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig1_targets_by_station.png")

    # 2. anchor designs at every station: one row per station (ordered by CDD10), median and middle half
    A = d[d.design_set == "anchor"]
    if len(A) and A.climate_key.nunique() >= 2:
        rows = [k for k in order if k in set(A.climate_key)]
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.4), facecolor=SURFACE)
        PR._style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        for i, k in enumerate(rows):
            v = A[A.climate_key == k][COOL]
            ax.hlines(i, v.quantile(.25), v.quantile(.75), color=col(k), linewidth=3, zorder=3)
            ax.scatter([v.median()], [i], s=48, color=col(k), edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.set_yticks(range(len(rows)), [f"{label(k, m)}  ({m.loc[k, 'cdd10']:,.0f})" for k in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Total cooling (kWh/m²·yr)", fontsize=8.5)
        ax.set_title(f"The same {A.design_id.nunique()} designs at every station: median (dot) and middle half "
                     "(bar) of total cooling;\nstations ordered by cooling degree-days, base 10 °C (in brackets)",
                     fontsize=9.5, color=INK, loc="left")
        ax.legend(handles=legend[:2], fontsize=7.5, frameon=False, loc="lower right")
        save(fig, "fig2_anchor_cooling_by_station.png")

    # 3. rank-correlation heatmap: inputs x training stations, three targets
    L = _direction_frame(D)
    cl = [k for k in D["training"] if (L.climate_key == k).sum() >= MIN_N_DIRECTIONS] if len(L) else []
    if cl:
        cmap = LinearSegmentedColormap.from_list("div", [PR.DIV_NEG, PR.DIV_MID, PR.DIV_POS])
        X = list(PR.INPUTS)
        fig, axes = plt.subplots(1, 3, figsize=(15, 8), facecolor=SURFACE, sharey=True)
        for ax, t in zip(axes, PRIMARY):
            M = np.array([[spearman(L[L.climate_key == k][x], L[L.climate_key == k][t]) for k in cl] for x in X])
            im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            ax.set_yticks(range(len(X)), [x.replace("_", " ") for x in X], fontsize=7.5, color=INK)
            ax.set_xticks(range(len(cl)), [label(k, m) for k in cl], rotation=60, fontsize=7.5, color=INK2)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if abs(M[i, j]) >= STRONG_RHO:
                        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                                color="#ffffff" if abs(M[i, j]) > 0.6 else INK)
            ax.set_title(PRIMARY[t][0].upper() + PRIMARY[t][1:], fontsize=10, color=INK, loc="left")
            for s_ in ax.spines.values():
                s_.set_visible(False)
        cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
        cb.set_label("Spearman rank correlation (labelled where |ρ| ≥ 0.3)", fontsize=8, color=INK2)
        cb.ax.tick_params(labelsize=7, colors=INK2)
        fig.suptitle("How strongly each design input moves each result, per training station",
                     fontsize=10, color=INK, x=0.01, ha="left")
        save(fig, "fig3_input_effects_heatmap.png")

    # 4. when the operating peak happens
    pt = D.get("peak_table")
    if pt is None:
        pt = PR.peak_table(d, _operation())
    if len(pt):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [2.2, 1]})
        PR._style(axes[0])
        hrs = pt.hour.value_counts().sort_index()
        axes[0].bar(hrs.index, hrs.values, width=0.7, color=DOT, zorder=3)
        axes[0].set_xticks(range(8, 19))
        axes[0].set_xlim(7.5, 18.5)
        axes[0].set_xlabel("Hour ending (office AC hours)", fontsize=8.5)
        axes[0].set_title("Hour of the operating peak (number of runs)", fontsize=9.5, color=INK, loc="left")
        PR._style(axes[1])
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        wk = pt.weekday.value_counts().reindex(days, fill_value=0)
        axes[1].bar(range(len(days)), wk.values, width=0.7, color=DOT, zorder=3)
        axes[1].set_xticks(range(len(days)), days)
        axes[1].set_title("Weekday of the operating peak", fontsize=9.5, color=INK, loc="left")
        fig.tight_layout()
        save(fig, "fig4_peak_timing.png")
    return files


# ---------------------------------------------------------------------------

def build_report(sets, out_dir: Path, partial: bool = False, with_figures: bool = True) -> tuple[str, list, dict]:
    D = load(sets, partial)
    checks = [c(D) for c in CHECKS]
    figs = figures(D, out_dir / "campaign_figures") if with_figures else []
    g = gate(checks)
    src = ", ".join(f"`{b['samples'].name}` → `{b['dir'].name}/`" for b in D["batches"] if b["ran"])
    head = [f"# Campaign QA report (Study 2){' — PARTIAL' if partial else ''}", "",
            f"Generated {datetime.now():%Y-%m-%d %H:%M} by `runner/campaign_report.py` from {src}. "
            f"Stations (hottest first): {', '.join(label(k, D['meta']) for k in D['order'])}. "
            "Rules: `claude/Phase2T.6_Execution_Plan.md`.", "",
            f"**Gate 2T.6 → 2T.7: {g}**" + (" (partial run — gate not applicable)" if partial else ""), "",
            "| check | status |", "|---|---|"]
    head += [f"| {title} | **{status}** |" for status, title, _ in checks]
    body = []
    for status, title, text in checks:
        body += ["", f"## {title} — {status}", "", text]
    if figs:
        body += ["", "## Figures", ""] + [f"![{f}](campaign_figures/{f})" for f in figs]
    return "\n".join(head + body) + "\n", checks, D


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", nargs=3, action="append", metavar=("NAME", "SAMPLES", "BATCH"),
                    help="a (name, samples csv, batch dir) triple; repeatable. Default: main + holdout")
    ap.add_argument("--out", type=Path, default=OUTPUTS, help="folder for the report and figures")
    ap.add_argument("--partial", action="store_true", help="only rows already attempted (smoke / mid-run)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    sets = [(n, Path(s), Path(b)) for n, s, b in a.set] if a.set else DEFAULT_SETS
    text, checks, _ = build_report(sets, a.out, a.partial, not a.no_figures)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "campaign_report.md"
    path.write_text(text)
    print(f"wrote {path}")
    for status, title, _ in checks:
        print(f"  {status:5} {title}")
    print(f"Gate: {gate(checks)}")
    return 0 if all(s != "FAIL" for s, _, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
