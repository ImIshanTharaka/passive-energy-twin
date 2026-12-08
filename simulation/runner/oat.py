#!/usr/bin/env python3
"""
oat.py - One-at-a-time (OAT) parameter response test (Study 2, 2T.5 part B).

PURPOSE
-------
The pilot's random designs (pilot_report check A5) can only confirm STRONG
effects: with 45 designs and 23 inputs varying together, |rho| < ~0.3 is noise.
This test proves that EVERY input reaches EnergyPlus and moves the results in
the physically expected direction, by changing one input at a time.
Plan: claude/Phase2T.5_Execution_Plan.md s2.2 (decision 2T5-D1).

DESIGN
------
  baseline   every input at the middle of its range (n_floors = 3)
  P_lo/P_hi  input P at its minimum / maximum, all others at baseline
             (orientation: 0 vs 90 deg - 0 vs 180 gives a near-mirror building)
  stations   colombo (hot, humid coast), nuwara_eliya (cool upland): opposite
             climates expose sign flips (e.g. wall U)
  -> (1 + 2 x 23) designs x 2 stations = 94 runs, base config/operation.yaml

CHECKS (report)
---------------
  R  responds   (hi - lo) changes at least one target by > RESPOND_PCT % of baseline
  E  expected   sign of (hi - lo) matches physics for the listed (target, station) pairs
  Inputs whose sign physics does not fix (geometry, mass, glazing U, orientation)
  are "respond only": reported with their size, not judged.

USAGE (from the repository root)
-----
  python runner/oat.py --build                         -> sampling/samples_oat.csv
  python runner/batch_runner.py --samples sampling/samples_oat.csv --workers 8
  python runner/oat.py --report [--batch outputs/oat]  -> outputs/oat/oat_report.md
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sampling.transform import load_design_space        # noqa: E402  (no scipy needed)

ID_COLUMNS = ("run_id", "batch", "design_set", "design_id", "climate_key")   # = sampler.ID_COLUMNS
CLIMATES = ("colombo", "nuwara_eliya")
BATCH = "oat"
SAMPLES = ROOT / "sampling" / "samples_oat.csv"
LEVEL_OVERRIDE = {"orientation": (0.0, 90.0)}
RESPOND_PCT = 0.1

# Parser columns (runner/output_parser.py, schema 2)
COOL = "cool_supply_total_kwh_m2"          # primary: total (supply-side) cooling
LATENT = "cool_supply_latent_kwh_m2"
EUI = "eui_site_kwh_m2"                    # primary
PEAK = "peak_cool_steady_w_m2"             # primary: operating peak
LIGHTS = "lights_kwh_m2"                   # secondary
GROUPS = ("core", "south", "east", "north", "west")
ZONE = {g: f"zone_cool_supply_{g}_kwh_m2" for g in GROUPS}
FACADE = {"n": "north", "e": "east", "s": "south", "w": "west"}

# Expected sign of (value at max - value at min), per (target column, station).
_C, _N = "colombo", "nuwara_eliya"
EXPECT: dict[str, list[tuple[str, str, int]]] = {
    "wall_solar_absorptance": [(COOL, _C, +1), (COOL, _N, +1)],
    "roof_solar_absorptance": [(COOL, _C, +1), (COOL, _N, +1)],
    "glazing_shgc":           [(COOL, _C, +1), (COOL, _N, +1)],
    "vt_shgc_ratio":          [(LIGHTS, _C, -1), (LIGHTS, _N, -1),     # more daylight, dimmer lamps
                               (COOL, _C, -1), (COOL, _N, -1)],        # less lamp heat
    "roof_u_value":           [(COOL, _C, +1)],
    "wall_u_value":           [(COOL, _C, +1), (COOL, _N, -1)],        # heat escapes to cool air
    "infiltration_q75":       [(COOL, _C, +1), (LATENT, _C, +1)],      # humid outdoor air
    "sidefin_depth":          [(COOL, _C, -1)],
    "floor_height":           [(COOL, _C, +1)],                        # more wall and glass per m2
    **{f"wwr_{f}": [(ZONE[f], _C, +1), (ZONE[f], _N, +1)] for f in FACADE.values()},
    **{f"overhang_depth_{k}": [(ZONE[f], _C, -1), (ZONE[f], _N, -1)] for k, f in FACADE.items()},
}
RESPOND_ONLY = ("floor_area", "aspect_ratio", "n_floors", "wall_thermal_mass", "glazing_u", "orientation")
# Targets used for the "responds" check and shown in the report
RESPOND_TARGETS = [COOL, EUI, PEAK, LIGHTS] + list(ZONE.values())
REPORT_TARGETS = RESPOND_TARGETS + [LATENT]


def designs(space=None) -> list[tuple[str, str, dict]]:
    """[(design_id, varied parameter or '', full idf parameter dict)]."""
    space = space or load_design_space()
    base = space.midpoint()
    out = [("BASE", "", space.from_values(base))]
    for p in space.params:
        lo, hi = LEVEL_OVERRIDE.get(p.name, (p.lo, p.hi))
        for tag, v in (("lo", lo), ("hi", hi)):
            vals = dict(base)
            vals[p.name] = v
            out.append((f"{p.name}__{tag}", p.name, space.from_values(vals)))
    return out


def _fmt(space, name, value) -> str:
    src = dict(space.derived).get(name, name)
    p = space.spec(src)
    return str(int(value)) if p.is_integer else f"{float(value):.{p.decimals}f}"


def build(path: Path = SAMPLES) -> int:
    space = load_design_space()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(ID_COLUMNS) + space.idf_names)
    n = 0
    for climate in CLIMATES:
        for did, _, params in designs(space):
            w.writerow([f"{BATCH}_{did}_{climate}", BATCH, "oat", did, climate]
                       + [_fmt(space, k, params[k]) for k in space.idf_names])
            n += 1
    path.write_text(buf.getvalue())
    return n


def _pct(hi: float, lo: float, base: float) -> float:
    return 100.0 * (hi - lo) / max(abs(base), 0.05)


def analyse(batch: Path) -> tuple[list[dict], dict]:
    """Per input: % change (hi - lo) / baseline for each target and station, and checks."""
    from runner import output_parser
    log = batch / "run_log.csv"
    res = batch / "results.csv"
    if not res.exists() or (log.exists() and res.stat().st_mtime < log.stat().st_mtime):
        output_parser.parse_batch(batch)
    with res.open(newline="") as fh:
        r = {row["run_id"]: row for row in csv.DictReader(fh)}

    def val(did, climate, col):
        v = r[f"{BATCH}_{did}_{climate}"][col]
        return float(v) if v != "" else math.nan

    space = load_design_space()
    rows, summary = [], {"n_params": 0, "responds": 0, "expect_total": 0, "expect_ok": 0, "missing": []}
    for p in space.params:
        summary["n_params"] += 1
        try:
            row = {"param": p.name}
            biggest = 0.0
            for climate in CLIMATES:
                for col in REPORT_TARGETS:
                    pct = _pct(val(f"{p.name}__hi", climate, col), val(f"{p.name}__lo", climate, col),
                               val("BASE", climate, col))
                    row[(col, climate)] = pct
                    if col in RESPOND_TARGETS and not math.isnan(pct):
                        biggest = max(biggest, abs(pct))
            row["max_abs_pct"] = biggest
            row["responds"] = biggest > RESPOND_PCT
            summary["responds"] += row["responds"]
            row["expect"] = []
            for col, climate, sign in EXPECT.get(p.name, []):
                pct = row[(col, climate)]
                ok = (not math.isnan(pct)) and pct * sign > 0
                row["expect"].append((col, climate, sign, pct, ok))
                summary["expect_total"] += 1
                summary["expect_ok"] += ok
            rows.append(row)
        except KeyError as e:
            summary["missing"].append(f"{p.name}: {e}")
    return rows, summary


def passed(summary: dict) -> bool:
    return (summary["responds"] == summary["n_params"] and summary["expect_ok"] == summary["expect_total"]
            and not summary["missing"])


_SHORT = {COOL: "cooling", LATENT: "latent", EUI: "EUI", PEAK: "peak", LIGHTS: "lighting",
          **{v: f"{g} zone" for g, v in ZONE.items()}}


def report(batch: Path) -> str:
    rows, s = analyse(batch)
    status = "PASS" if passed(s) else "FAIL"
    lines = [f"# One-at-a-time parameter response test (2T.5 part B) — {status}", "",
             "Baseline = every input at mid-range (n_floors 3); each row changes ONE input "
             "min → max (orientation 0 → 90°). Values: (max − min) / baseline, %. "
             "Stations: Colombo (hot, humid), Nuwara Eliya (cool upland).", "",
             f"- Inputs that respond (> {RESPOND_PCT} % on cooling, EUI, peak, lighting or a zone "
             f"group): **{s['responds']}/{s['n_params']}** (check B1)",
             f"- Expected directions confirmed: **{s['expect_ok']}/{s['expect_total']}** (check B2)"]
    if s["missing"]:
        lines.append(f"- Missing runs: {s['missing']}")
    lines += ["", "| input | cooling Col | cooling NE | EUI Col | peak Col | lighting Col | max | "
              "expected direction |", "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        exp = "; ".join(f"{'✅' if ok else '❌'} {_SHORT[c]} {'Col' if cl == _C else 'NE'} "
                        f"{'↓' if sg < 0 else '↑'} ({pct:+.2f}%)" for c, cl, sg, pct, ok in row["expect"])
        lines.append(
            f"| {row['param']} | {row[(COOL, _C)]:+.2f} | {row[(COOL, _N)]:+.2f} | "
            f"{row[(EUI, _C)]:+.2f} | {row[(PEAK, _C)]:+.2f} | {row[(LIGHTS, _C)]:+.2f} | "
            f"{row['max_abs_pct']:.2f}{'' if row['responds'] else ' ❌'} | {exp or '— (respond only)'} |")
    text = "\n".join(lines) + "\n"
    (batch / "oat_report.md").write_text(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--batch", type=Path, default=ROOT / "outputs" / BATCH)
    a = ap.parse_args(argv)
    if a.build:
        n = build()
        print(f"wrote {SAMPLES} ({n} runs)")
        return 0
    text = report(a.batch)
    print(text)
    return 0 if "— PASS" in text.splitlines()[0] else 1


if __name__ == "__main__":
    sys.exit(main())
