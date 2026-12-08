"""
test_pilot_report.py - Checks for runner/pilot_report.py and runner/rh_check.py (Study 2, 2T.5).

Unit checks on the decision logic with small synthetic frames: every gate check is
shown to FAIL on a broken input and PASS on a good one. Plus an end-to-end build
on the real outputs/ folders when they exist (parts may be missing: MISSING, not crash).

Run:  python runner/test_pilot_report.py
"""

from __future__ import annotations

import datetime as _dt
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner import output_parser as OP        # noqa: E402
from runner import pilot_report as P          # noqa: E402
from runner import rh_check as RH             # noqa: E402

OPER = OP.default_operation()
STATIONS = P.STATIONS


def _D(data: pd.DataFrame, **extra) -> dict:
    parts = {k: None for k in ["A", "B", "D"] + [f"C:{v}" for v in P.VARIANTS]}
    parts["A"] = {"name": "pilot", "dir": Path(tempfile.mkdtemp()), "expected": len(data), "data": data}
    parts.update(extra)
    return {"parts": parts, "outputs": Path(".")}


def _pilot_frame(n_designs=12, seed=0) -> pd.DataFrame:
    """Synthetic pilot: cooling driven by solar aperture and roof absorptance; NE lowest."""
    rng = np.random.default_rng(seed)
    base = {"colombo": 120, "jaffna": 130, "ratnapura": 110, "nuwara_eliya": 45}
    rows = []
    designs = []
    for i in range(n_designs):
        designs.append({"design_id": f"P{i + 1:02d}", "design_set": "pilot_lhs",
                        "glazing_shgc": rng.uniform(.15, .85), "vt_shgc_ratio": rng.uniform(.4, 2.2),
                        "roof_solar_absorptance": rng.uniform(.2, .9), "n_floors": int(rng.integers(1, 6)),
                        **{f"wwr_{f}": rng.uniform(.1, .8) for f in ("north", "east", "south", "west")}})
    for e in range(1, 11):
        designs.append({"design_id": f"E{e:02d}", "design_set": "edge", "glazing_shgc": .5,
                        "vt_shgc_ratio": 1.3, "roof_solar_absorptance": .55, "n_floors": 3,
                        **{f"wwr_{f}": .45 for f in ("north", "east", "south", "west")}})
    for s, b in base.items():
        for d in designs:
            wwr = np.mean([d[f"wwr_{f}"] for f in ("north", "east", "south", "west")])
            cool = b * (0.6 + d["glazing_shgc"] * wwr + 0.8 * d["roof_solar_absorptance"] / d["n_floors"])
            vt = min(d["vt_shgc_ratio"] * d["glazing_shgc"], .9)
            light = 16 - 6 * vt * wwr
            if d["design_id"] == "E09":
                cool *= 1.3
            if d["design_id"] == "E10":
                light = 16.5
            rows.append({**d, "run_id": f"pilot_{d['design_id']}_{s}", "climate_key": s,
                         P.COOL: cool, P.EUI: cool + 45, P.PEAK: cool / 2, P.LIGHTS: light,
                         P.LATENT: 0.3 * cool, P.HEAT: 0.0,
                         "peak_cool_steady_at": "04-14 15", "peak_cool_startup_w_m2": cool / 1.5})
    return P.add_derived(pd.DataFrame(rows))


def check_spearman():
    a = pd.Series([1, 2, 3, 4, 5])
    assert abs(P.spearman(a, a ** 3) - 1) < 1e-12 and abs(P.spearman(a, -a) + 1) < 1e-12


def check_gate_rules():
    ok = [(c, "PASS", "", "") for c in P.GATE] + [("A8", "INFO", "", ""), ("C2", "WARN", "", "")]
    assert P.gate(ok) == ("GO", [])
    assert P.gate(ok[:-2] + [("A9", "WARN", "", "")])[0] == "GO", "WARN is reviewed, not blocking"
    for bad in ("FAIL", "MISSING"):
        dec, failing = P.gate([(c, bad if c == "A4" else "PASS", "", "") for c in P.GATE])
        assert dec == "NO-GO" and failing == [f"A4 {bad}"], (bad, failing)
    assert P.gate([("C1", "FAIL", "", "")] + ok[:len(P.GATE)])[0] == "GO", "C checks never block"


def check_first_allowed_hour():
    # AC 08:00-17:30 -> hours ending 9..18. Start-up = 1 hour, +1 after a day without AC.
    assert P._first_allowed_hour(_dt.date(2026, 1, 13), OPER) == 10      # Tuesday
    assert P._first_allowed_hour(_dt.date(2026, 1, 12), OPER) == 11      # Monday (Sunday off)
    assert P._first_allowed_hour(_dt.date(2026, 1, 16), OPER) == 11      # Friday after Thai Pongal
    assert P._first_allowed_hour(_dt.date(2026, 1, 11), OPER) is None    # Sunday
    assert P._first_allowed_hour(_dt.date(2026, 1, 15), OPER) is None    # holiday


def check_ranges_and_climate_order():
    d = _pilot_frame()
    assert P.check_ranges(_D(d))[1] == "PASS"
    assert P.check_climate_order(_D(d))[1] == "PASS"
    bad = d.copy()
    bad.loc[bad.run_id == "pilot_P03_colombo", P.EUI] = 900.0
    assert P.check_ranges(_D(bad))[1] == "FAIL"
    bad = d.copy()
    bad.loc[bad.run_id == "pilot_P03_nuwara_eliya", P.COOL] = 500.0
    st = P.check_climate_order(_D(bad))
    assert st[1] == "FAIL" and "P03" in st[3]
    bad = d.copy()
    bad.loc[bad.run_id == "pilot_P03_jaffna", "latent_share"] = 0.05
    assert P.check_ranges(_D(bad))[1] == "FAIL", "coastal latent share band"
    bad = d.copy()
    bad.loc[bad.run_id == "pilot_P03_ratnapura", "latent_share"] = 0.05
    assert P.check_ranges(_D(bad))[1] == "PASS", "latent band applies to the coast only"


def check_directions_detect_wrong_physics():
    d = _pilot_frame(n_designs=30)
    st = P.check_directions(_D(d))
    assert st[1] == "PASS", st[3]
    flipped = d.copy()
    flipped[P.COOL] = 500 - flipped[P.COOL]                  # solar gains now LOWER cooling
    assert P.check_directions(_D(flipped))[1] == "FAIL"


def check_edge_rules():
    d = _pilot_frame()
    assert P.check_edge(_D(d))[1] == "PASS"
    bad = d.copy()
    bad.loc[bad.run_id == "pilot_E09_colombo", P.COOL] = 1.0
    assert P.check_edge(_D(bad))[1] == "FAIL"
    bad = d[d.run_id != "pilot_E10_jaffna"]
    assert P.check_edge(_D(bad))[1] == "FAIL", "missing edge run"


def check_peak_rule_artefact_detected():
    d = _pilot_frame()
    assert P.check_peaks(_D(d))[1] == "PASS"                 # all peaks Tue 14 Apr, hour 15
    bad = d.copy()
    bad["peak_cool_steady_at"] = "01-13 10"                  # first allowed hour on a Tuesday...
    st = P.check_peaks(_D(bad))
    assert st[1] == "FAIL", "...and inside the run-start week"
    bad["peak_cool_steady_at"] = "03-10 10"                  # Tuesday, first allowed hour, every run
    st = P.check_peaks(_D(bad))
    assert st[1] == "FAIL" and "100 %" in st[3], st[3]


def check_roles_and_variants():
    d = _pilot_frame()
    st = P.check_roles(_D(d))
    assert st[1] == "INFO" and "confirmed" in st[3]
    base = d[(d.climate_key == "colombo") & (d.design_set == "pilot_lhs")]
    same = {"name": "x", "data": base.copy(), "dir": Path(".")}
    shuffled = base.copy()
    shuffled[P.EUI] = shuffled[P.EUI].values[::-1]           # ranking reversed
    shuffled[P.COOL] = shuffled[P.COOL] * 0.9
    extra = {f"C:{v}": same for v in P.VARIANTS}
    extra["C:setpoint24"] = {"name": "y", "data": shuffled, "dir": Path(".")}
    vt = P.variant_table(_D(d, **extra)).set_index("variant")
    assert abs(vt.at["no_holidays", "rank_rho"] - 1) < 1e-12 and vt.at["no_holidays", "top5_overlap"] == 5
    assert abs(vt.at["setpoint24", "cool_med"] + 10) < 1e-9 and vt.at["setpoint24", "rank_rho"] < 0
    c = {cid: (st, body) for cid, st, _, body in P.check_variants(_D(d, **extra))}
    assert c["C2"][0] == "WARN" and "reconsider" in c["C2"][1]
    assert c["C1"][0] == "INFO"


def check_missing_parts_reported_not_crashing():
    D = {"parts": {k: None for k in ["A", "B", "D"] + [f"C:{v}" for v in P.VARIANTS]}, "outputs": Path(".")}
    checks = P.all_checks(D)
    ids = [c[0] for c in checks]
    assert ids == ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "B1", "B2", "C1", "C2", "D1", "R1"], ids
    assert P.gate(checks)[0] == "NO-GO"


def check_d1_exception_bounds():
    """2T5-D7: the Nuwara Eliya excess is ACCEPTED only inside its bounds."""
    def summ(rows):
        runs = {f"r{i}": {"status": "ok", "climate": c, "worst_share_steady": sh, "max_steady": mx}
                for i, (c, sh, mx) in enumerate(rows)}
        return {"d1_pass": all(sh < 0.01 for _, sh, _ in rows), "d1_max_share": 0.01, "runs": runs}
    ok = [("colombo", 0.0, 58.0), ("jaffna", 0.0, 60.0)]
    assert P.d1_status(summ(ok)) == "PASS"
    assert P.d1_status(summ(ok + [("nuwara_eliya", 0.0115, 66.9)])) == "ACCEPTED"   # the pilot result
    assert P.d1_status(summ(ok + [("nuwara_eliya", 0.03, 66.9)])) == "FAIL"         # more hours
    assert P.d1_status(summ(ok + [("nuwara_eliya", 0.0115, 70.0)])) == "FAIL"       # wetter
    assert P.d1_status(summ([("colombo", 0.015, 66.0)])) == "FAIL"                  # other station
    s = summ(ok + [("nuwara_eliya", 0.0115, 66.9)])
    s["runs"]["r0"]["status"] = "failed"
    assert P.d1_status(s) == "FAIL"
    assert P.gate([(c, "ACCEPTED" if c == "D1" else "PASS", "", "") for c in P.GATE])[0] == "GO"


def check_lighting_screen_removed_by_d6():
    assert all(t != P.LIGHTS for t, *_ in P.DIRECTION_TESTS), "2T5-D6: lighting not in the A5 screen"
    assert len(P.DIRECTION_TESTS) == 3


def _rh_series(value_fn):
    """A year of hourly (month, day, hour, daytype, RH) with EnergyPlus day types."""
    out = []
    hol = set(OPER.holiday_dates)
    d = _dt.date(2026, 1, 1)
    while d.year == 2026:
        dt = "Holiday" if d in hol else d.strftime("%A")
        for h in range(1, 25):
            out.append((d.month, d.day, h, dt, value_fn(d, h)))
        d += _dt.timedelta(days=1)
    return out


def check_rh_stats():
    lim = OPER.dehumidify_above_rh
    s = RH.zone_stats(_rh_series(lambda d, h: 60.0), OPER, lim)
    assert s["share_above_steady"] == 0 and s["steady_hours"] > 2000
    # too humid in the first AC hour only (start-up): steady share stays 0, all-AC share > 0
    s = RH.zone_stats(_rh_series(lambda d, h: 70.0 if h == 9 else 60.0), OPER, lim)
    assert s["share_above_steady"] == 0 and s["share_above_ac"] > 0.05
    # too humid every afternoon: steady share large
    s = RH.zone_stats(_rh_series(lambda d, h: 70.0 if h >= 14 else 60.0), OPER, lim)
    assert s["share_above_steady"] > 0.3
    # inside the control tolerance is not counted
    s = RH.zone_stats(_rh_series(lambda d, h: lim + RH.RH_TOL - 0.01), OPER, lim)
    assert s["share_above_steady"] == 0


def check_end_to_end_on_outputs():
    """Real outputs, if any part has been run: report builds, every check has a valid status."""
    if not any((P.OUTPUTS / b / "run_log.csv").exists() for b in ("pilot", "oat", "rh_check")):
        return
    import shutil
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        for b in ["pilot", "oat", "rh_check"] + [f"pilot_{v}" for v in P.VARIANTS]:
            if (P.OUTPUTS / b / "run_log.csv").exists():
                shutil.copytree(P.OUTPUTS / b, out / b,
                                ignore=shutil.ignore_patterns("report_figures", "pilot_report.md"))
        text, checks, decision = P.build_report(out)
        assert decision in ("GO", "NO-GO")
        assert all(c[1] in ("PASS", "WARN", "FAIL", "INFO", "MISSING", "ACCEPTED") for c in checks)
        assert text.startswith("# Pilot report (2T.5)")


ALL_CHECKS = [check_spearman, check_gate_rules, check_first_allowed_hour, check_ranges_and_climate_order,
              check_directions_detect_wrong_physics, check_edge_rules, check_peak_rule_artefact_detected,
              check_roles_and_variants, check_missing_parts_reported_not_crashing, check_rh_stats,
              check_d1_exception_bounds, check_lighting_screen_removed_by_d6,
              check_end_to_end_on_outputs]


def main():
    total = failed = 0
    print("=" * 72)
    print("PILOT REPORT + RH CHECK (2T.5) - CHECKS")
    print("=" * 72)
    for chk in ALL_CHECKS:
        total += 1
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {chk.__name__}: {e}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"  ERROR {chk.__name__}: {type(e).__name__}: {e}")
    print("=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
