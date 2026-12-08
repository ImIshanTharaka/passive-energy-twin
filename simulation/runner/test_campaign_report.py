"""
test_campaign_report.py - Checks for runner/campaign_report.py and runner/repro_check.py (2T.6).

Every check of the report is shown to FAIL (or WARN) on a deliberately broken input, on
small synthetic frames that use the real Study 2 station metadata. An end-to-end build on a
copy of outputs/pilot (when present) must reproduce the pilot report's direction values.

Run:  python runner/test_campaign_report.py
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner import campaign_report as C        # noqa: E402
from runner import output_parser as O          # noqa: E402
from runner import repro_check as RC           # noqa: E402

if not C.PR.INPUTS:
    from sampling.transform import load_design_space
    C.PR.INPUTS = load_design_space().sampled_names
INPUTS = list(C.PR.INPUTS)
T = list(C.TARGETS)
META = pd.read_csv(C.METADATA).set_index("key")
TRAIN = META[META.role == "training"].sort_values("cdd10", ascending=False).index.tolist()
HELD = META[META.role == "holdout"].sort_values("cdd10", ascending=False).index.tolist()
SHA = C._sha256(C.OPERATION)


def _D(**kw):
    base = {"samples": pd.DataFrame(), "log": pd.DataFrame(), "data": pd.DataFrame(),
            "err_sum": pd.DataFrame(), "err_msg": pd.DataFrame(), "res_err": pd.DataFrame(),
            "res_warn": pd.DataFrame(), "meta": META, "order": TRAIN + HELD, "training": TRAIN,
            "holdout_stations": HELD, "all_training": TRAIN, "batches": [], "partial": False,
            "base_operation_sha": SHA, "manifest": {}, "repro": pd.DataFrame()}
    base.update(kw)
    return base


# ---------------------------------------------------------------------------
# C completeness
# ---------------------------------------------------------------------------

def _campaign_frames(batch: str, per_station: int, stations, status_of=None):
    """status_of(run_id, station, i) -> ok | failed | not run (not logged)."""
    rows, logs = [], []
    for k in stations:
        for i in range(per_station):
            rid = f"{batch}_{k}_{i:03d}"
            rows.append({"run_id": rid, "batch": batch, "climate_key": k, "design_set": "x", "design_id": f"D{i}"})
            st = status_of(rid, k, i) if status_of else "ok"
            if st != "not run":
                logs.append({"run_id": rid, "status": st, "message": "", "attempts": 1})
    S, log = pd.DataFrame(rows), pd.DataFrame(logs)
    ok = log[log.status == "ok"].run_id
    d = pd.DataFrame({"run_id": ok.values, **{t: 1.0 for t in T}})
    return S, log, d


def check_completeness_logic():
    S, log, d = _campaign_frames("main", 400, TRAIN)
    assert C.check_completeness(_D(samples=S, log=log, data=d))[0] == "PASS"
    # 2 scattered failures: above the floors -> WARN (listed, not blocking by itself)
    S, log, d = _campaign_frames("main", 400, TRAIN, lambda r, k, i: "failed" if i == 7 and k in TRAIN[:2] else "ok")
    st, _, txt = C.check_completeness(_D(samples=S, log=log, data=d))
    assert st == "WARN" and "3998/4000" in txt, (st, txt[-400:])
    # NaN target -> FAIL
    S, log, d = _campaign_frames("main", 400, TRAIN)
    d.loc[5, T[0]] = np.nan
    assert C.check_completeness(_D(samples=S, log=log, data=d))[0] == "FAIL"
    # parser problem -> FAIL
    S, log, d = _campaign_frames("main", 400, TRAIN)
    assert C.check_completeness(_D(samples=S, log=log, data=d, res_err=pd.DataFrame({"run_id": ["x"]})))[0] == "FAIL"
    # partial (smoke) -> INFO even if most rows are missing
    S, log, d = _campaign_frames("main", 400, TRAIN, lambda r, k, i: "ok" if i < 3 else "not run")
    assert C.check_completeness(_D(samples=S, log=log, data=d, partial=True))[0] == "INFO"


def check_station_floors_and_clusters():
    # one held-out station with 4 runs never logged: total 296 < 297 and station 96 < 97 -> FAIL
    S, log, d = _campaign_frames("holdout_ood", 100, HELD,
                                 lambda r, k, i: "not run" if k == HELD[0] and i < 4 else "ok")
    st, _, txt = C.check_completeness(_D(samples=S, log=log, data=d))
    assert st == "FAIL" and "below the station floor" in txt, (st, txt)
    # main: 12 runs missing at one station -> total 3988 fine, station 388 < 390 -> FAIL
    S, log, d = _campaign_frames("main", 400, TRAIN, lambda r, k, i: "not run" if k == TRAIN[3] and i < 12 else "ok")
    st, _, txt = C.check_completeness(_D(samples=S, log=log, data=d))
    assert st == "FAIL" and "below the station floor" in txt, st
    # 3 failures at one station (> 1 % of 100, >= 3 runs): clustered -> FAIL
    S, log, d = _campaign_frames("holdout_ood", 100, HELD, lambda r, k, i: "failed" if k == HELD[1] and i < 3 else "ok")
    st, _, txt = C.check_completeness(_D(samples=S, log=log, data=d))
    assert st == "FAIL" and "Clustered failures" in txt, (st, txt)
    # 2 failures at one station: not clustered, floors met -> WARN
    S, log, d = _campaign_frames("holdout_ood", 100, HELD, lambda r, k, i: "failed" if k == HELD[1] and i < 2 else "ok")
    assert C.check_completeness(_D(samples=S, log=log, data=d))[0] == "WARN"


# ---------------------------------------------------------------------------
# A anchors, V versions
# ---------------------------------------------------------------------------

def _anchor_frames():
    r = np.random.default_rng(1)
    designs = {f"A{i:03d}": {x: float(r.uniform()) for x in INPUTS} for i in range(3)}
    rows = [{"run_id": f"{k}_{g}", "batch": "main" if k in TRAIN else "holdout_ood", "design_set": "anchor",
             "design_id": g, "climate_key": k, **v} for g, v in designs.items() for k in TRAIN + HELD]
    S = pd.DataFrame(rows)
    return S, S.copy()


def check_anchor_logic():
    S, d = _anchor_frames()
    st, _, txt = C.check_anchors(_D(samples=S, data=d))
    assert st == "PASS" and "complete: **3/3**" in txt, (st, txt)
    st, _, txt = C.check_anchors(_D(samples=S, data=d[d.run_id != f"{HELD[2]}_A001"]))
    assert st == "WARN" and "A001" in txt and C.label(HELD[2], META) in txt, (st, txt)
    S2 = S.copy()
    S2.loc[S2.run_id == f"{HELD[0]}_A002", "glazing_shgc"] += 0.1          # not the same building
    st, _, txt = C.check_anchors(_D(samples=S2, data=d))
    assert st == "FAIL" and "glazing_shgc" in txt, (st, txt)


def _version_case(tmp: Path, sessions, op_bytes=None, d_sha=SHA):
    b = tmp / "main"
    b.mkdir(exist_ok=True)
    (b / "operation.yaml").write_bytes(op_bytes if op_bytes is not None else C.OPERATION.read_bytes())
    base = {"samples": "sampling/samples_main.csv", "samples_sha256": "s1", "energyplus": "/ep/energyplus",
            "operation_sha256": SHA, "git_commit": "c" * 40, "git_dirty_paths": [], "allow_dirty": False}
    (b / "run_meta.json").write_text(json.dumps([{**base, **s} for s in sessions]))
    d = pd.DataFrame({"run_id": ["r1", "r2"], "operation_sha256": [SHA, d_sha], "ep_version": "24.1.0"})
    D = _D(data=d, batches=[{"name": "main", "samples": Path("samples_main.csv"), "dir": b, "ran": True}],
           manifest={"outputs": {"samples_main.csv": {"sha256": "s1"}}})
    return C.check_versions(D)


def check_version_logic():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        assert _version_case(t, [{}, {}])[0] == "PASS"
        st, _, txt = _version_case(t, [{}, {"git_commit": "d" * 40}])
        assert st == "FAIL" and "2 git commits" in txt, txt
        assert _version_case(t, [{}, {"git_dirty_paths": ["idf_generator/x.py"]}])[0] == "FAIL"
        assert _version_case(t, [{"allow_dirty": True}])[0] == "FAIL"
        st, _, txt = _version_case(t, [{"git_commit": None}])
        assert st == "FAIL" and "not recorded" in txt
        assert _version_case(t, [{}], d_sha="f" * 64)[0] == "FAIL", "one run parsed with a variant"
        assert _version_case(t, [{}], op_bytes=b"variant: 1\n")[0] == "FAIL", "variant operation.yaml in batch"
        assert _version_case(t, [{"samples_sha256": "other"}])[0] == "FAIL", "samples differ from manifest"
        assert _version_case(t, [{}, {"energyplus": "/other/energyplus"}])[0] == "FAIL"


# ---------------------------------------------------------------------------
# R reliability
# ---------------------------------------------------------------------------

def _rel_D(em_rows, unmet=(2.0, 3.0)):
    es = pd.DataFrame({"run_id": ["r1", "r2"], "terminated_fatal": [0, 0],
                       "reported_severe": [int(any(r["level"] == "Severe" for r in em_rows)), 0], "clean": [0, 1]})
    em = pd.DataFrame(em_rows, columns=["run_id", "level", "category", "benign", "signature", "text"])
    S = pd.DataFrame({"run_id": ["r1", "r2"], "climate_key": ["colombo", "colombo"]})
    log = pd.DataFrame({"run_id": ["r1", "r2"], "attempts": [1, 1]})
    d = pd.DataFrame({"run_id": ["r1", "r2"], "unmet_cool_h": list(unmet)})
    return _D(err_sum=es, err_msg=em, samples=S, log=log, data=d)


def check_reliability_logic():
    sev = [{"run_id": "r1", "level": "Severe", "category": "convergence", "benign": 0,
            "signature": "CheckWarmupConvergence ...", "text": "CheckWarmupConvergence: did not converge"}]
    assert C.check_reliability(_rel_D(sev), accepted=set())[0] == "FAIL"
    st, _, txt = C.check_reliability(_rel_D(sev), accepted={("r1", "convergence")})
    assert st == "PASS" and "accepted" in txt, (st, txt)
    assert C.check_reliability(_rel_D(sev), accepted={("r1", "other")})[0] == "FAIL", "category must match"
    D = _rel_D(sev)
    D["err_sum"].loc[0, "terminated_fatal"] = 1
    assert C.check_reliability(D, accepted={("r1", "convergence")})[0] == "FAIL", "fatal is never accepted"
    new = [{"run_id": "r1", "level": "Warning", "category": "brand_new", "benign": 0,
            "signature": "Something odd", "text": "Something odd"}]
    st, _, txt = C.check_reliability(_rel_D(new), accepted=set())
    assert st == "WARN" and "brand_new" in txt, (st, txt)
    warm = [{"run_id": "r1", "level": "Warning", "category": "unused_construction", "benign": 1,
             "signature": "x", "text": "Warmup did not converge"}]
    assert C.check_reliability(_rel_D(warm), accepted=set())[0] == "WARN", "warm-up warning"
    assert C.check_reliability(_rel_D([], unmet=(2.0, 301.0)), accepted=set())[0] == "WARN", "unmet > 300 h"
    assert C.check_reliability(_rel_D([]), accepted=set())[0] == "PASS"


# ---------------------------------------------------------------------------
# P physics
# ---------------------------------------------------------------------------

def _physics_data(n_anchor=20):
    rows = []
    for k in TRAIN:
        for i in range(n_anchor):
            c = META.loc[k, "cdd10"] / 50 + i                                  # cooling rises with CDD10
            rows.append({"run_id": f"{k}_{i}", "climate_key": k, "design_set": "anchor", "design_id": f"A{i}",
                         C.COOL: c, C.EUI: c + 50, C.PEAK: 60.0, C.LIGHTS: 12.0, C.HEAT: 0.1, "n_floors": 1,
                         "latent_share": 0.3, "mean_dbt": META.loc[k, "mean_dbt"]})
    return pd.DataFrame(rows)


def check_physics_logic():
    d = _physics_data()
    st, _, txt = C.check_physics(_D(data=d))
    assert st == "PASS" and "20/20" in txt, (st, txt)
    bad = d.copy()
    bad.loc[0, C.EUI] = 450.0
    assert C.check_physics(_D(data=bad))[0] == "FAIL", "EUI out of band"
    bad = d.copy()
    cold = min(TRAIN, key=lambda k: META.loc[k, "cdd10"])
    bad.loc[(bad.climate_key == cold) & (bad.design_id == "A3"), C.COOL] = 500 / 3   # not the lowest any more
    bad.loc[(bad.climate_key == cold) & (bad.design_id == "A3"), C.EUI] = 200
    st, _, txt = C.check_physics(_D(data=bad))
    assert st == "FAIL" and "A3" in txt, (st, txt)
    bad = d.copy()
    bad.loc[3, C.HEAT] = 1.5
    assert C.check_physics(_D(data=bad))[0] == "WARN", "heating no longer ~0"
    # 2T6-D6 exception: low cooling at Nuwara Eliya, single storey, >= 10 -> accepted; anything else fails
    ne = (d.climate_key == "nuwara_eliya") & (d.design_id == "A0")
    ok = d.copy()
    ok.loc[ne, C.COOL] = 11.9
    st, _, txt = C.check_physics(_D(data=ok))
    assert st == "PASS" and "Accepted exception" in txt and "11.9" in txt, (st, txt)
    for col, val, why in (("n_floors", 2, "two storeys"), (C.COOL, 9.5, "below the exception floor")):
        bad = ok.copy()
        bad.loc[ne, col] = val
        assert C.check_physics(_D(data=bad))[0] == "FAIL", why
    bad = d.copy()
    bad.loc[(bad.climate_key == TRAIN[0]) & (bad.design_id == "A0"), C.COOL] = 11.9
    assert C.check_physics(_D(data=bad))[0] == "FAIL", "exception is for Nuwara Eliya only"
    bad = d.copy()
    bad.loc[bad.mean_dbt >= C.LOWLAND_DBT, "latent_share"] = 0.6
    assert C.check_physics(_D(data=bad))[0] == "FAIL", "latent share out of band at hot stations"


# ---------------------------------------------------------------------------
# D directions
# ---------------------------------------------------------------------------

def _direction_data(n=300, seed=0, break_cool=False, wrong_latent=False, roof_u_sign=None):
    """roof_u_sign = {station: +1/-1}: sign of the roof-U effect on cooling (1-2 storeys)."""
    r = np.random.default_rng(seed)
    frames = []
    for k in (TRAIN[0], "nuwara_eliya"):
        f = pd.DataFrame({x: r.uniform(0, 1, n) for x in INPUTS})
        f["n_floors"] = r.integers(1, 6, n)
        f["shgc_x_wwr"], f["vt_x_wwr"], f["mean_overhang"] = r.uniform(0, 1, (3, n))
        low = (f.n_floors <= 2).astype(float)
        s = (roof_u_sign or {}).get(k, 0)
        f[C.COOL] = (r.uniform(0, 1, n) if break_cool else
                     f.shgc_x_wwr + f.glazing_shgc + 1.5 * low * f.roof_solar_absorptance
                     + 0.05 * f.wall_solar_absorptance - 0.05 * f.mean_overhang
                     + 1.0 * s * low * f.roof_u_value + 0.3 * r.uniform(0, 1, n))
        f[C.PEAK] = f.shgc_x_wwr + 0.3 * r.uniform(0, 1, n)
        f[C.LIGHTS] = -f.vt_x_wwr + 0.3 * r.uniform(0, 1, n)
        f[C.EUI] = f[C.COOL] + 0.2 * f[C.LIGHTS]
        f[C.LATENT] = (-1 if wrong_latent else 1) * f.infiltration_q75 + 0.5 * r.uniform(0, 1, n)
        for g in C.FACADE:
            f[f"zone_cool_supply_{g}_kwh_m2"] = f[f"wwr_{g}"] + 0.3 * r.uniform(0, 1, n)
        frames.append(f.assign(climate_key=k, design_set="specific", batch="main"))
    return _D(data=pd.concat(frames, ignore_index=True), training=[TRAIN[0], "nuwara_eliya"])


def check_direction_logic():
    st, _, txt = C.check_directions(_direction_data())
    assert st == "PASS", txt
    assert C.check_directions(_direction_data(break_cool=True))[0] == "FAIL", "tier-1 effect missing"
    st, _, txt = C.check_directions(_direction_data(wrong_latent=True))
    assert st == "WARN" and "✗" in txt, (st, txt)
    # roof U: wrong sign at the cool upland station is allowed (rule: mean DBT >= 27 C) ...
    assert META.loc["nuwara_eliya", "mean_dbt"] < C.LOWLAND_DBT <= META.loc[TRAIN[0], "mean_dbt"]
    assert C.check_directions(_direction_data(roof_u_sign={"nuwara_eliya": -1}))[0] == "PASS"
    # ... but not at a hot lowland station
    assert C.check_directions(_direction_data(roof_u_sign={TRAIN[0]: -1}))[0] == "WARN"
    # too few runs: not judged
    assert C.check_directions(_direction_data(n=20))[0] == "INFO"


# ---------------------------------------------------------------------------
# K peaks, H test sets, S reproducibility, gate
# ---------------------------------------------------------------------------

def _peak_data(n=20, first=0, week1=0):
    """Wednesday 4 Mar 2026: hour ending 10 is the first hour the rule keeps; 15 is a normal peak."""
    op = O.default_operation()
    from runner.pilot_report import _first_allowed_hour
    assert _first_allowed_hour(dt.date(2026, 3, 4), op) == 10
    at = ["03-04 10"] * first + ["01-02 15"] * week1 + ["03-04 15"] * (n - first - week1)
    return _D(data=pd.DataFrame({"run_id": [f"r{i}" for i in range(n)], "climate_key": "colombo",
                                 C.PEAK: 60.0, "peak_cool_steady_at": at, "peak_cool_startup_w_m2": 90.0}))


def check_peak_logic():
    assert C.check_peaks(_peak_data(first=5))[0] == "PASS"
    st, _, txt = C.check_peaks(_peak_data(first=12))
    assert st == "FAIL" and "60 %" in txt, (st, txt)
    assert C.check_peaks(_peak_data(week1=1))[0] == "FAIL", "a peak in the run-start week"


def check_test_set_coverage():
    meta = META.copy()
    meta.loc["testville"] = meta.loc[HELD[0]]
    meta.loc["testville", ["cdd10", "role", "city"]] = [99999.0, "holdout", "Testville"]
    st, _, txt = C.check_test_sets(_D(meta=meta, holdout_stations=["testville"],
                                      data=pd.DataFrame({"run_id": ["x"], "batch": ["main"]})))
    row = [ln for ln in txt.splitlines() if ln.startswith("| cdd10")][0]
    assert st == "INFO" and "**above**" in row, row


def check_repro_logic():
    d = pd.DataFrame({"run_id": [f"r{i}" for i in range(12)], "cool_supply_total_kwh_m2": np.linspace(50, 150, 12),
                      "eui_site_kwh_m2": 100.0, "peak_cool_steady_at": "04-20 15",
                      "peak_heat_steady_at": [np.nan] * 6 + ["01-05 09"] * 6})
    rep = d.iloc[:10].copy()
    st, _, txt = C.check_repro(_D(data=d, repro=rep))
    assert st == "PASS", txt                     # missing peak times (no heating) on both sides are equal
    rep2 = rep.copy()
    rep2.loc[3, "cool_supply_total_kwh_m2"] *= 1 + 1e-6
    st, _, txt = C.check_repro(_D(data=d, repro=rep2))
    assert st == "FAIL" and "r3" in txt, (st, txt)
    rep3 = rep.copy()
    rep3.loc[0, "peak_cool_steady_at"] = "04-21 15"
    assert C.check_repro(_D(data=d, repro=rep3))[0] == "FAIL", "peak time changed"
    assert C.check_repro(_D(data=d, repro=rep.iloc[:5]))[0] == "FAIL", "too few re-simulated runs"
    assert C.check_repro(_D(data=d))[0] == "FAIL"
    assert C.check_repro(_D(data=d, partial=True))[0] == "INFO"


def check_repro_pick():
    with tempfile.TemporaryDirectory() as t:
        sets = []
        for b, ks in (("main", TRAIN), ("holdout", HELD)):
            folder = Path(t) / b
            folder.mkdir()
            ids = [(f"{b}_{k}_{i}", k) for k in ks for i in range(5)]
            pd.DataFrame({"run_id": [r for r, _ in ids], "batch": b, "climate_key": [k for _, k in ids],
                          "status": ["ok"] * (len(ids) - 1) + ["failed"]}).to_csv(folder / "run_log.csv", index=False)
            sets.append((b, Path(t) / f"samples_{b}.csv", folder))
        a = RC.pick(sets, n=10)
        assert a == RC.pick(sets, n=10), "deterministic"
        ids = [r for v in a.values() for r in v]
        assert len(ids) == 10 and len(set(ids)) == 10
        assert sum("holdout" in r for r in ids) >= 3, "every batch represented"
        assert f"holdout_{HELD[-1]}_4" not in ids, "failed runs are not picked"


def check_station_list():
    src = Path(C.__file__).read_text()
    for k in ("minneapolis", "london", "chicago", "phoenix", "hdd18 >=", "infiltration_ach", "r_value"):
        assert k not in src, f"Study 1 leftover in campaign_report.py: {k}"
    assert len(TRAIN) == 10 and len(HELD) == 3
    assert C.label("nuwara_eliya", META) == "Nuwara Eliya"


def check_figure_labels_have_no_internal_codes():
    tree = ast.parse(inspect.getsource(C.figures))
    texts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    code = re.compile(r"\b2T\.?\d|\b2T\d-D\d|\b[A-Z]\d\b|\bD\d\b|\bRQ\d|\bphase\b", re.I)
    bad = [s for s in texts if code.search(s) and not s.endswith(".png")]
    assert not bad, bad


def check_gate():
    assert C.gate([("PASS", "", ""), ("INFO", "", "")]) == "GO"
    assert C.gate([("PASS", "", ""), ("WARN", "", "")]) == "REVIEW"
    assert C.gate([("WARN", "", ""), ("FAIL", "", "")]) == "NO-GO"


def check_end_to_end_on_pilot():
    batch = ROOT / "outputs" / "pilot"
    if not (batch / "run_log.csv").exists():
        return
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / "pilot"
        shutil.copytree(batch, copy, ignore=shutil.ignore_patterns("report_figures", "*.md"))
        text, checks, _ = C.build_report([("pilot", ROOT / "sampling" / "samples_pilot.csv", copy)], Path(t) / "rep")
        ids = [c[1][0] for c in checks]
        assert ids == list("CAVRPDKHMST"), ids
        # the pilot predates code-version recording and has no re-simulation: V and S fail by design
        st = {c[1][0]: c[0] for c in checks}
        assert all(s != "FAIL" for k, s in st.items() if k not in "VS"), st
        assert st["D"] == "PASS" and st["K"] == "PASS" and st["P"] == "PASS", st
        cool = [ln for ln in text.splitlines() if ln.startswith("| total cooling | shgc_x_wwr")][0]
        for v in ("+0.44", "+0.46", "+0.47", "+0.49"):          # = pilot report A5
            assert f"**{v}**" in cool, cool
        assert len(list((Path(t) / "rep" / "campaign_figures").glob("*.png"))) == 3   # no anchors -> no fig 2


ALL_CHECKS = [check_completeness_logic, check_station_floors_and_clusters, check_anchor_logic,
              check_version_logic, check_reliability_logic, check_physics_logic, check_direction_logic,
              check_peak_logic, check_test_set_coverage, check_repro_logic, check_repro_pick,
              check_station_list, check_figure_labels_have_no_internal_codes, check_gate,
              check_end_to_end_on_pilot]


def main():
    total = failed = 0
    print("=" * 72)
    print("CAMPAIGN REPORT (2T.6) - CHECKS")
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
