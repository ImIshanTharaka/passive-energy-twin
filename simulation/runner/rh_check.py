#!/usr/bin/env python3
"""
rh_check.py - Humidity check for the 2T.5 pilot (part D, check D1).

Does the 65 % RH humidistat (operation.yaml humidity.dehumidify_above_rh) really
keep the rooms dry while the AC runs? The campaign keeps hourly outputs off to
keep SQL files small, so this script runs the mid-range edge design E08 at the
4 pilot stations with HOURLY zone relative humidity added, then reports, per
zone, the share of AC hours above the limit.

    hours counted   AC hours from config/operation.yaml, labelled with the parser's
                    own classify_hours (so the definition is the one the peak rule uses)
    steady          'ac' hours only (start-up hours and the run-start week excluded:
                    the humidistat needs the first hour to pull the room down)
    gate D1         steady share above (limit + RH_TOL) < D1_MAX_SHARE in every zone

USAGE (from the repository root)
-----
    python runner/rh_check.py [--workers 4]       run (resumes) + report
    python runner/rh_check.py --report            report only
Output: outputs/rh_check/ (run folders, results.csv, rh_report.md, rh_summary.json)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "rh_check"
DESIGN_ID = "E08"                       # every input mid-range (sampling edge case)
RH_VAR = "Zone Air Relative Humidity"
RH_TOL = 0.5                            # % RH: control tolerance of the ideal-loads humidistat
D1_MAX_SHARE = 0.01                     # gate D1: < 1 % of steady AC hours above the limit


def rh_build(params: dict, idd: str, operation: str | None = None) -> str:
    """Batch-runner builder: the standard IDF + hourly zone relative humidity."""
    from idf_generator import build_idf
    from runner.batch_runner import _operation
    idf = build_idf(params, idd, _operation(operation) if operation else None)
    idf.newidfobject("OUTPUT:VARIABLE", Key_Value="*", Variable_Name=RH_VAR,
                     Reporting_Frequency="Hourly")
    idf.outputtype = "nocomment"
    return idf.idfstr()


def hourly_rh(sql: Path) -> dict[str, list[tuple[int, int, int, str, float]]]:
    """{ZONE: [(month, day, hour_ending, day_type, %RH)]} for every zone, warm-up excluded."""
    con = sqlite3.connect(f"file:{sql}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT d.KeyValue, t.Month, t.Day, t.Hour, t.DayType, r.Value FROM ReportData r "
            "JOIN ReportDataDictionary d ON r.ReportDataDictionaryIndex = d.ReportDataDictionaryIndex "
            "JOIN Time t ON r.TimeIndex = t.TimeIndex "
            "WHERE d.Name = ? AND d.ReportingFrequency = 'Hourly' AND COALESCE(t.WarmupFlag, 0) = 0 "
            "ORDER BY d.KeyValue, r.TimeIndex", (RH_VAR,)).fetchall()
    finally:
        con.close()
    out: dict[str, list] = defaultdict(list)
    for key, m, d, h, dt, v in rows:
        out[key.upper()].append((m, d, h, dt, v))
    if not out:
        raise ValueError(f"{sql}: no hourly '{RH_VAR}' (run built without rh_build?)")
    return dict(out)


def zone_stats(series, operation, limit: float) -> dict:
    """Share of AC hours above limit + RH_TOL, all AC hours and steady ('ac') hours."""
    from runner.output_parser import classify_hours
    labels = classify_hours(series, operation)
    ac = [v for (_, _, _, _, v), lab in zip(series, labels) if lab != "off"]
    steady = [v for (_, _, _, _, v), lab in zip(series, labels) if lab == "ac"]
    thr = limit + RH_TOL

    def share(vals):
        return sum(v > thr for v in vals) / len(vals) if vals else float("nan")
    return {"ac_hours": len(ac), "steady_hours": len(steady),
            "share_above_ac": share(ac), "share_above_steady": share(steady),
            "max_steady": max(steady) if steady else float("nan"),
            "mean_steady": sum(steady) / len(steady) if steady else float("nan")}


def analyse(out: Path = OUT) -> dict:
    from idf_generator.operation.operation import load_operation
    from runner.batch_runner import LOG_NAME, OPERATION_NAME, read_log
    op = load_operation(out / OPERATION_NAME)
    limit = op.dehumidify_above_rh
    runs = {}
    for rid, r in sorted(read_log(out / LOG_NAME).items()):
        if r["status"] != "ok":
            runs[rid] = {"status": r["status"]}
            continue
        zones = {z: zone_stats(s, op, limit) for z, s in hourly_rh(out / rid / "eplusout.sql").items()}
        worst = max(zones.values(), key=lambda z: z["share_above_steady"])
        runs[rid] = {"status": "ok", "climate": r["climate_key"], "zones": zones,
                     "worst_share_steady": worst["share_above_steady"],
                     "max_steady": max(z["max_steady"] for z in zones.values())}
    ok = [v for v in runs.values() if v["status"] == "ok"]
    gate = bool(ok) and len(ok) == len(runs) and all(v["worst_share_steady"] < D1_MAX_SHARE for v in ok)
    return {"limit_rh": limit, "tolerance_rh": RH_TOL, "d1_max_share": D1_MAX_SHARE,
            "runs": runs, "d1_pass": gate}


def report(out: Path = OUT) -> str:
    s = analyse(out)
    thr = s["limit_rh"] + s["tolerance_rh"]
    lines = [f"# Humidity check (2T.5 part D) — {'PASS' if s['d1_pass'] else 'FAIL'}", "",
             f"Design {DESIGN_ID} (every input mid-range). Hourly zone RH in AC hours "
             f"(config/operation.yaml). Limit {s['limit_rh']:.0f} % + {s['tolerance_rh']} % control "
             f"tolerance = {thr:.1f} %. Steady = AC hours without start-up / run-start hours. "
             f"Gate D1: < {100 * s['d1_max_share']:.0f} % of steady AC hours above {thr:.1f} % in every zone.", "",
             "| Run | Station | Worst zone: steady hours above | All AC hours above (worst zone) | "
             "Max steady RH | Mean steady RH (all zones) |", "|---|---|---|---|---|---|"]
    for rid, v in s["runs"].items():
        if v["status"] != "ok":
            lines.append(f"| {rid} | — | run {v['status']} | | | |")
            continue
        z = v["zones"].values()
        lines.append(f"| {rid} | {v['climate']} | {100 * v['worst_share_steady']:.2f} % | "
                     f"{100 * max(x['share_above_ac'] for x in z):.2f} % | {v['max_steady']:.1f} % | "
                     f"{sum(x['mean_steady'] for x in z) / len(z):.1f} % |")
    text = "\n".join(lines) + "\n"
    (out / "rh_report.md").write_text(text)
    (out / "rh_summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    return text


def run(workers: int, out: Path = OUT) -> int:
    from climate.climate_features import load_climate_registry
    from runner import batch_runner as B
    from runner.output_parser import parse_batch
    from sampling.sampler import PILOT_CSV, SAMPLING_DIR, idf_params, load_samples, resolve_idd
    from sampling.transform import load_design_space

    space = load_design_space()
    rows = [dict(r, batch="rh_check", run_id=f"rh_{DESIGN_ID}_{r['climate_key']}")
            for r in load_samples(SAMPLING_DIR / PILOT_CSV, space) if r["design_id"] == DESIGN_ID]
    if len(rows) != 4:
        raise SystemExit(f"expected {DESIGN_ID} at 4 pilot stations, found {len(rows)}")
    registry = load_climate_registry()
    cfg = B.RunnerConfig(energyplus=B.energyplus_exe(), idd=resolve_idd(), out_dir=str(out.resolve()),
                         epw_paths={k: str(v.epw_path) for k, v in registry.items()},
                         builder="runner.rh_check:rh_build")
    err = B.stage_operation(out, "")
    if err:
        raise SystemExit(err)
    todo, skipped = B.select_rows(rows, B.read_log(out / B.LOG_NAME))
    print(f"rh_check: {len(todo)} to run, {skipped} already done -> {out}")
    if todo:
        print(B.summarise(B.run_batch(todo, lambda r: idf_params(r, space), cfg, workers=workers)))
    results, errors = parse_batch(out)            # the extra hourly variable must not disturb parsing
    print(f"parsed {len(results)} runs, {len(errors)} parser problems")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="2T.5 part D: hourly humidity in AC hours.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true", help="report only (no runs)")
    a = ap.parse_args(argv)
    if not a.report:
        run(a.workers)
    text = report()
    print(text)
    return 0 if text.splitlines()[0].endswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
