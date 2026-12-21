"""
test_final_test.py - checks for surrogate/final_test.py and surrogate/timing.py (3T.7; Study 1 version at tag
study1-final).

Key checks: the final_test_3t7 block agrees with the deployed set and reads the gate marks fixed on 11 Dec unchanged,
and everything above it in config.yaml is unchanged; the model manifest and range file match the hashes in config and
a changed file is refused; the write-once rules (result file, lock file, dirty or unknown git, lock created once);
the official run needs --confirm and the dev run never reads the holdout; predict() = FinalModels.predict; the
holdout batch checks; S3 / S4 / S7 / the Badulla rule / the gate rule / S8 on synthetic tables; the tool path uses
the domain checker's range type. Training split only - the holdout file is never opened.

Run:  ./venv/bin/python surrogate/tests/test_final_test.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import explain as X
from surrogate import features as FE
from surrogate import final_test as FT
from surrogate import timing as T
from surrogate import uncertainty as U
from surrogate.config import CONFIG, CONFIG_PATH

_CACHE: dict = {}
MD5_BEFORE_3T7 = "0e4ac3d2d856fee954cc2e382c52871e"            # whole config.yaml after 3T.6 (commit ee58a60)
BLOCK_HEADER = "\n# ── Added 21 Dec 2026 (3T.7,"


def _training() -> pd.DataFrame:
    if "df" not in _CACHE:
        from surrogate import cv
        _CACHE["df"], _ = cv.load_training()
    return _CACHE["df"]


def _fm() -> X.FinalModels:
    if "fm" not in _CACHE:
        _CACHE["fm"] = X.FinalModels.load(FT.models_dir())
    return _CACHE["fm"]


def _lf(rows: list[dict]) -> pd.DataFrame:
    """Synthetic long frame: each dict gives batch, station, target, y array, yhat array, covered array."""
    parts = []
    for r in rows:
        n = len(r["y"])
        parts.append(pd.DataFrame({"run_id": [f"{r['station']}_{r['target']}_{i}" for i in range(n)],
                                   "design_id": [f"d{i}" for i in range(n)], "climate_key": r["station"],
                                   "batch": r["batch"], "target": r["target"], "y": r["y"], "yhat": r["yhat"],
                                   "range_type": r.get("range_type", FT.BATCHES[r["batch"]]["range_type"]),
                                   "lo": 0.0, "hi": 1.0, "covered": r.get("covered", np.ones(n, bool))}))
    return pd.concat(parts, ignore_index=True)


# ── config ──────────────────────────────────────────────────────────────────────────────────────

def check_config_block_and_gate_marks():
    text = Path(CONFIG_PATH).read_text(encoding="utf-8")
    i = text.index(BLOCK_HEADER)
    assert hashlib.md5(text[:i].encode("utf-8")).hexdigest() == MD5_BEFORE_3T7, "config.yaml above the 3T.7 block changed"
    assert FT.TARGETS == ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2", "lighting_kwh_m2"]
    assert sorted(FT.TARGETS) == sorted(X.TARGETS) == sorted(U.TARGETS)
    assert FT.JUDGED_PRIMARY == ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"]
    assert (FT.S3_SKILL_MIN, FT.S3_MAX_DROP) == (0.88, 0.03)
    assert FT.S4_MAPE_MAX == {"cooling_total_kwh_m2": 10.0, "eui_kwh_m2": 10.0, "peak_cooling_w_m2": 15.0}
    assert FT.S4_RHO_MIN == 0.90 and FT.S7_BAND == (0.85, 0.95)
    assert FT.S3_FLAG == {"lighting_kwh_m2": 0.85} == {"lighting_kwh_m2": CONFIG["gate"]["S2"]["design_skill_min"]}
    assert float(T.S8["single_design_ms_max"]) == 50 and float(T.S8["batch_designs_per_s_min"]) == 10000
    assert FT.HELD_OUT == ["badulla", "kurunegala", "mannar"]
    assert [b["rows"] for b in FT.BATCHES.values()] == [200, 300, 60]
    assert FT.BATCHES["holdout_id"]["range_type"] == "standard"
    assert FT.BATCHES["holdout_ood"]["range_type"] == FT.BATCHES["holdout_both"]["range_type"] == "new_site"
    kandy = pd.read_csv(U.out_dir(False) / "domain_stations.csv").set_index("climate_key").at["kandy", "ac_cool_dh25"]
    assert abs(FT._BR["caution_if_triggered"]["ac_cool_dh25_threshold"] - kandy) < 1e-6
    assert FT._BR["coverage_min"] == 0.85 and FT._BR["targets"] == ["cooling_total_kwh_m2", "eui_kwh_m2"]


def check_input_hashes_and_tamper_refused():
    got = FT.check_input_hashes()
    assert got["ranges"] == FT._IN["ranges"]["sha256"]
    saved = dict(FT._IN["ranges"])
    try:
        FT._IN["ranges"]["sha256"] = "0" * 64
        try:
            FT.check_input_hashes()
            raise AssertionError("a changed range file was not refused")
        except FT.FinalTestRefused:
            pass
    finally:
        FT._IN["ranges"].clear()
        FT._IN["ranges"].update(saved)
    R = FT.load_ranges()
    assert sorted(R.models) == sorted(FT.TARGETS)


# ── write-once ──────────────────────────────────────────────────────────────────────────────────

def check_write_once_rules():
    clean = {"commit": "abc", "modified_tracked": []}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        FT.check_write_once(d, clean)                                   # empty folder, clean tree: allowed
        for git in ({"commit": "abc", "modified_tracked": ["surrogate/x.py"]}, {"commit": None, "error": "no git"}):
            try:
                FT.check_write_once(d, git)
                raise AssertionError(f"not refused: {git}")
            except FT.FinalTestRefused:
                pass
        FT.write_lock(d, {"x": 1})
        try:
            FT.write_lock(d, {"x": 2})
            raise AssertionError("second lock written")
        except FileExistsError:
            pass
        try:
            FT.check_write_once(d, clean)
            raise AssertionError("existing lock not refused")
        except FT.FinalTestRefused:
            pass
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / FT.RESULT).write_text("{}")
        try:
            FT.check_write_once(d, clean)
            raise AssertionError("existing result not refused")
        except FT.FinalTestRefused:
            pass


def check_official_needs_confirm_and_dev_never_reads_holdout():
    for dev, confirm in ((False, False), (True, True)):
        try:
            FT.stage_score(dev, confirm, log=lambda m: None)
            raise AssertionError(f"not refused: dev={dev} confirm={confirm}")
        except FT.FinalTestRefused:
            pass
    orig = FT.load_holdout

    def boom():
        raise AssertionError("dev run tried to read the holdout")
    FT.load_holdout = boom
    try:
        res = FT.stage_score(True, False, log=lambda m: None)
    finally:
        FT.load_holdout = orig
    d = FT.out_dir(True)
    assert d.name == "final_test_dev" and res["official"] is False
    for f in ("predictions.csv.gz", "s3_new_designs.csv", "s4_new_stations.csv", "s7_coverage.csv", FT.RESULT):
        assert (d / f).exists(), f
    assert not (d / FT.LOCK).exists(), "dev run wrote the lock"
    assert res["rows"] == {"holdout_id": 200, "holdout_ood": 300, "holdout_both": 60}


# ── prediction path ─────────────────────────────────────────────────────────────────────────────

def check_predict_equals_final_models():
    df = _training().sample(500, random_state=3)
    raw = df[["climate_key", *FE.RAW_INPUTS]]
    a = FT.predict(_fm(), raw)
    b = _fm().predict(raw)
    assert list(a.columns) == FT.TARGETS and a.index.equals(raw.index)
    assert np.array_equal(a.to_numpy(), b[FT.TARGETS].to_numpy())


def check_tool_path_uses_domain_range_type():
    df = _training().sample(30, random_state=5)
    raw = df[["climate_key", *FE.RAW_INPUTS]].copy()
    tool = FT.ToolPath(_fm(), U.DomainChecker.from_training(), FT.load_ranges())
    pred, rng, flags = tool(raw)
    assert (flags["range_type"] == "standard").all()
    q = FT.load_ranges().models["cooling_total_kwh_m2"]["standard"]
    lo, hi = q.interval(pred["cooling_total_kwh_m2"].to_numpy(float))
    assert np.allclose(rng["cooling_total_kwh_m2_lo"], lo) and np.allclose(rng["cooling_total_kwh_m2_hi"], hi)
    # a climate between the stations (a new site) gets the wider new-site range
    raw2 = raw.copy()
    for c in FE.CLIMATE_INPUTS:
        raw2[c] = float(U.DomainChecker.from_training().stations.loc[["colombo", "kandy"], c].mean())
    _, rng2, flags2 = tool(raw2)
    assert (flags2["range_type"] == "new_site").all()
    assert (rng2["cooling_total_kwh_m2_width"] > rng["cooling_total_kwh_m2_width"].max() - 1e-9).all()


# ── holdout structure ───────────────────────────────────────────────────────────────────────────

def _fake_holdout() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Training rows relabelled into the holdout layout (structure test only)."""
    df = _training()
    stations = sorted(df["climate_key"].astype(str).unique())
    rng = np.random.default_rng(0)
    parts = []
    for c in stations:
        g = df[df.climate_key == c]
        parts.append(g.loc[rng.choice(g.index, 20, replace=False)].assign(batch="holdout_id"))
    fake_new = ["galle", "kandy", "jaffna"]
    for c in fake_new:
        g = df[df.climate_key == c]
        idx = rng.permutation(g.index)
        parts.append(g.loc[idx[:100]].assign(batch="holdout_ood"))
        both = g.loc[idx[100:120]].assign(batch="holdout_both")
        parts.append(both.assign(design_id="new_" + both["design_id"].astype(str)))
    return pd.concat(parts, ignore_index=True), fake_new, stations


def check_split_batches_counts():
    h, new, stations = _fake_holdout()
    out = FT.split_batches(h, new, stations)
    assert [len(out[b]) for b in FT.BATCH_ORDER] == [200, 300, 60]
    bad = h.drop(h.index[h.batch == "holdout_both"][:1])
    for frame, held in ((bad, new), (h, ["galle", "kandy", "mannar"])):
        try:
            FT.split_batches(frame, held, stations)
            raise AssertionError("wrong holdout layout not refused")
        except AssertionError as e:
            if "not refused" in str(e):
                raise


# ── gate rules on synthetic tables ──────────────────────────────────────────────────────────────

def _station_rows(batch, stations, target, noise, n=20, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for k, s in enumerate(stations):
        y = 100 + 10 * k + rng.normal(0, 5, n)
        out.append({"batch": batch, "station": s, "target": target, "y": y,
                    "yhat": y * (1 + shift) + rng.normal(0, noise, n)})
    return out


def check_s3_rule():
    st = ["a", "b", "c", "d"]
    cv = pd.DataFrame({"target": FT.TARGETS, "design_skill": 0.99, "r2": 0.995}).set_index("target")
    good = _lf(sum((_station_rows("holdout_id", st, t, 0.5) for t in FT.TARGETS), []))
    tab, s = FT.evaluate_s3(good, cv)
    assert s["status"] == "PASS" and tab.ok.all()
    # poor peak cooling -> FAIL; poor lighting alone -> flag only
    rows = [r for t in FT.TARGETS for r in _station_rows("holdout_id", st, t, 4.0 if t == "peak_cooling_w_m2" else 0.5)]
    tab, s = FT.evaluate_s3(_lf(rows), cv)
    assert s["status"] == "FAIL" and s["failed"] == ["peak_cooling_w_m2"]
    rows = [r for t in FT.TARGETS for r in _station_rows("holdout_id", st, t, 4.0 if t == "lighting_kwh_m2" else 0.5)]
    tab, s = FT.evaluate_s3(_lf(rows), cv)
    assert s["status"] == "PASS" and s["flags"] == ["lighting_kwh_m2"]
    # high skill but pooled R2 drop > 0.03 -> FAIL
    cv2 = cv.copy()
    cv2["r2"] = 1.5
    _, s = FT.evaluate_s3(good, cv2)
    assert s["status"] == "FAIL"


def check_s4_rule_per_station():
    held = ["badulla", "kurunegala", "mannar"]
    rows = []
    for t in FT.TARGETS:
        for b, n in (("holdout_ood", 100), ("holdout_both", 20)):
            for k, s in enumerate(held):
                rng = np.random.default_rng(k)
                y = 100 + rng.normal(0, 10, n)
                shift = 0.12 if (s == "badulla" and t == "cooling_total_kwh_m2") else 0.0
                rows.append({"batch": b, "station": s, "target": t, "y": y, "yhat": y * (1 + shift)})
    tab, s = FT.evaluate_s4(_lf(rows), held)
    assert s["status"] == "WARN" and s["misses"] == ["badulla/Total cooling"], s
    assert (tab.n == 120).all()
    assert tab[(tab.station == "badulla") & (tab.target == "cooling_total_kwh_m2")].mape_pct.iloc[0] > 10
    assert tab[tab.target == "lighting_kwh_m2"].ok.isna().all()


def check_s7_verdicts_and_badulla_rule():
    st = ["a", "b"]

    def rows_cov(cov):
        out = []
        for t in FT.TARGETS:
            for s in st:
                n = 100
                c = np.zeros(n, bool)
                c[: int(round(cov[t] * n))] = True
                out.append({"batch": "holdout_id", "station": s, "target": t, "y": np.arange(n) + 1.0,
                            "yhat": np.arange(n) + 1.0, "covered": c})
        return _lf(out)
    cov = {"cooling_total_kwh_m2": 0.90, "eui_kwh_m2": 0.80, "peak_cooling_w_m2": 0.97, "lighting_kwh_m2": 0.95}
    tab, s = FT.evaluate_s7(rows_cov(cov))
    v = tab.set_index("target").verdict
    assert v["cooling_total_kwh_m2"] == "in band" and v["eui_kwh_m2"] == "too narrow"
    assert v["peak_cooling_w_m2"] == "conservative" and v["lighting_kwh_m2"] == "in band"
    assert s["status"] == "WARN"

    def badulla(cov_cool, cov_eui, cov_peak):
        out = []
        for t, c in (("cooling_total_kwh_m2", cov_cool), ("eui_kwh_m2", cov_eui), ("peak_cooling_w_m2", cov_peak)):
            for b, n in (("holdout_ood", 100), ("holdout_both", 20)):
                cc = np.zeros(n, bool)
                cc[: int(round(c * n))] = True
                out.append({"batch": b, "station": "badulla", "target": t, "y": np.ones(n), "yhat": np.ones(n),
                            "covered": cc})
        return FT.badulla_rule(_lf(out), "badulla")
    assert not badulla(0.85, 0.90, 0.10)["triggered"]                    # peak never triggers it
    r = badulla(0.90, 0.80, 1.0)
    assert r["triggered"] and r["triggered_by"] == ["eui_kwh_m2"] and r["n"]["eui_kwh_m2"] == 120
    assert r["action_for_3T8"]["ac_cool_dh25_threshold"] == FT._BR["caution_if_triggered"]["ac_cool_dh25_threshold"]


def check_gate_rule_and_s8():
    assert FT.gate_decision({"S3": "PASS", "S4": "PASS", "S7": "PASS", "S8": "PASS"}) == "GO"
    assert FT.gate_decision({"S3": "PASS", "S4": "WARN", "S7": "PASS", "S8": "PASS"}) == "REVIEW"
    assert FT.gate_decision({"S3": "FAIL", "S4": "WARN", "S7": "PASS", "S8": "PASS"}) == "NO-GO"
    assert FT.gate_decision({"S3": "PASS", "S4": "PASS", "S7": "PASS", "S8": "PENDING"}) == "INCOMPLETE"
    assert T.evaluate_s8(50.0, 10000.0, 100000)["status"] == "PASS"
    assert T.evaluate_s8(50.1, 1e6, 100000)["status"] == "FAIL"
    assert T.evaluate_s8(1.0, 9999.0, 100000)["status"] == "FAIL"


ALL_CHECKS = [check_config_block_and_gate_marks, check_input_hashes_and_tamper_refused, check_write_once_rules,
              check_official_needs_confirm_and_dev_never_reads_holdout, check_predict_equals_final_models,
              check_tool_path_uses_domain_range_type, check_split_batches_counts, check_s3_rule,
              check_s4_rule_per_station, check_s7_verdicts_and_badulla_rule, check_gate_rule_and_s8]


def main():
    total = failed = 0
    print("=" * 72)
    print("FINAL HOLDOUT TEST AND SPEED (3T.7) - CHECKS")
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
