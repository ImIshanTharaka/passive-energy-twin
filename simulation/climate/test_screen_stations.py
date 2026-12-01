"""
test_screen_stations.py - Checks for the Phase 2T.1 station screen.

Tests verify:
  1. Envelope rule S2: inside / outside / near-edge, the physical-floor
     exception (HDD18 = 0), only Sri Lankan passed stations are judged,
     unknown or rejected training keys are refused
  2. Near-duplicate rule S3 finds an identical pair and nothing else
  3. The common version is read from the download provenance
  4. On the real candidate files (skipped if not downloaded): the recorded
     screening result of 30 Nov 2026 (34 pass; Mullaittivu, Kochi and
     Cameron Highlands fail Q4 only)
  5. Rule Q7 (reality check >= 500 m): pass, fail, fail-kept for Sri Lankan
     stations, not checked; every published mean has a source; on the real
     files Ooty and Wamena fail Q7 only, Nuwara Eliya is kept, Addis passes

Run:  python climate/test_screen_stations.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import screen_stations as S   # type: ignore

N_IDX = len(S.ALL_INDICES)

FIRST_SCREEN = {
    "colombo", "colombo_ratmalana", "colombo_katunayake", "galle", "hambantota", "kandy",
    "nuwara_eliya", "batticaloa", "trincomalee", "pottuvil", "anuradhapura",
    "maha_illuppallama", "jaffna", "mannar", "mullaittivu", "vavuniya", "kurunegala",
    "puttalam", "ratnapura", "badulla", "diyatalawa", "chennai", "kochi", "mumbai", "dhaka",
    "male", "bangkok", "ho_chi_minh", "singapore", "kuala_lumpur", "jakarta", "manila",
    "bengaluru", "bandung", "baguio", "cameron_highlands", "nairobi",
}


def row(key: str, value: float | list[float], group: str = "sri_lanka",
        passed: bool = True) -> S.Screened:
    vals = value if isinstance(value, list) else [float(value)] * N_IDX
    return S.Screened(key=key, entry={"group": group, "eebc_zone": "tbd", "city": key},
                      passed=passed, values=dict(zip(S.ALL_INDICES, vals)))


def check_envelope_inside_is_clean():
    rows = [row("lo", 0.0), row("hi", 10.0), row("mid", 5.0)]
    assert S.envelope_check(rows, ["lo", "hi"]) == []


def check_envelope_outside_reported():
    rows = [row("lo", 1.0), row("hi", 10.0), row("cold", 0.5)]
    issues = S.envelope_check(rows, ["lo", "hi"])
    assert len(issues) == N_IDX and all(i["status"] == "OUTSIDE" for i in issues)


def check_envelope_near_edge_flagged():
    rows = [row("lo", 1.0), row("hi", 11.0), row("edge", 10.7)]       # 3 % of range from the top
    issues = S.envelope_check(rows, ["lo", "hi"])
    assert issues and all(i["status"] == "near edge" for i in issues)


def check_physical_floor_not_an_edge():
    rows = [row("lo", 0.0), row("hi", 10.0), row("zero", 0.0)]
    assert S.envelope_check(rows, ["lo", "hi"]) == []


def check_only_passed_sri_lankan_stations_judged():
    rows = [row("lo", 1.0), row("hi", 10.0),
            row("abroad", 50.0, group="regional"), row("bad", 50.0, passed=False)]
    assert S.envelope_check(rows, ["lo", "hi"]) == []


def check_rejected_training_key_refused():
    rows = [row("lo", 1.0), row("hi", 10.0), row("bad", 5.0, passed=False)]
    try:
        S.envelope_check(rows, ["lo", "bad"])
    except ValueError as e:
        assert "bad" in str(e)
        return
    raise AssertionError("a rejected station was accepted for training")


def check_near_duplicate_pair_found():
    rows = [row("a", list(range(N_IDX))), row("a_twin", list(range(N_IDX))),
            row("b", [x * 3.0 for x in range(N_IDX)]), row("c", [-x * 2.0 for x in range(N_IDX)]),
            row("d", [10.0 - x for x in range(N_IDX)])]
    pairs = S.near_duplicates(rows)
    assert [(p[0], p[1]) for p in pairs] == [("a", "a_twin")], pairs


def check_common_vintage_from_provenance():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "epw_provenance.json"
        p.write_text(json.dumps({"vintage": "TMYx.2011-2025", "files": []}))
        assert S.common_vintage(p) == "2011-2025"


def check_real_screen_result():
    if not (S.CANDIDATE_DIR / "epw_provenance.json").exists():
        print("        (skipped: candidate files not downloaded)")
        return
    # The 37 stations of the first screen (30 Nov 2026). Candidates added later
    # are judged by their own record once downloaded, not by this check.
    downloaded = {r["key"] for r in json.loads(
        (S.CANDIDATE_DIR / "epw_provenance.json").read_text())["files"]}
    rows = [r for r in S.screen_all() if r.key in FIRST_SCREEN and r.key in downloaded]
    rejected = {r.key: r.reasons for r in rows if not r.passed}
    assert len(rows) == 37, len(rows)
    assert set(rejected) == {"mullaittivu", "kochi", "cameron_highlands"}, rejected
    assert all(len(v) == 1 and v[0].startswith("Q4") for v in rejected.values()), rejected


# ---------------------------------------------------------------------------
# Rule Q7 (reality check for stations at or above 500 m)
# ---------------------------------------------------------------------------

NORMALS = {"hill": {"published_mean_c": 16.0}}


def check_q7_not_applied_below_500_m():
    assert S.q7_check("hill", "highland", 499.0, 30.0, NORMALS) == ("n/a", None, None)


def check_q7_pass_within_2_degrees():
    status, bias, reason = S.q7_check("hill", "highland", 1800.0, 18.0, NORMALS)
    assert (status, bias, reason) == ("pass", 2.0, None), (status, bias, reason)


def check_q7_rejects_unrealistic_analogue():
    status, bias, reason = S.q7_check("hill", "highland", 1800.0, 18.2, NORMALS)
    assert status == "fail" and bias == 2.2 and reason.startswith("Q7"), (status, bias, reason)


def check_q7_too_cold_also_fails():
    status, _, reason = S.q7_check("hill", "regional", 1800.0, 13.5, NORMALS)
    assert status == "fail" and reason is not None


def check_q7_keeps_sri_lankan_station_and_reports_bias():
    status, bias, reason = S.q7_check("hill", "sri_lanka", 1800.0, 18.8, NORMALS)
    assert (status, bias, reason) == ("fail-kept", 2.8, None), (status, bias, reason)


def check_q7_without_a_published_mean_is_not_checked():
    assert S.q7_check("other", "highland", 1800.0, 18.0, NORMALS)[0] == "not checked"


def check_every_published_normal_has_a_source():
    normals = S.load_normals()
    assert normals, "published_normals.csv missing or empty"
    for key, r in normals.items():
        assert r["source"] and r["url"].startswith("http"), key
        assert 5.0 < r["published_mean_c"] < 35.0, key


def check_real_q7_result():
    if not (S.CANDIDATE_DIR / "epw_provenance.json").exists():
        print("        (skipped: candidate files not downloaded)")
        return
    rows = {r.key: r for r in S.screen_all()}
    for key in ("udhagamandalam", "wamena"):
        if key in rows:
            reasons = rows[key].reasons
            assert len(reasons) == 1 and reasons[0].startswith("Q7"), (key, reasons)
    ne = rows["nuwara_eliya"]
    assert ne.passed and ne.info["q7_status"] == "fail-kept", ne.info
    assert rows["addis_ababa"].passed and rows["addis_ababa"].info["q7_status"] == "pass"


ALL_CHECKS = [
    check_q7_not_applied_below_500_m,
    check_q7_pass_within_2_degrees,
    check_q7_rejects_unrealistic_analogue,
    check_q7_too_cold_also_fails,
    check_q7_keeps_sri_lankan_station_and_reports_bias,
    check_q7_without_a_published_mean_is_not_checked,
    check_every_published_normal_has_a_source,
    check_real_q7_result,
    check_envelope_inside_is_clean,
    check_envelope_outside_reported,
    check_envelope_near_edge_flagged,
    check_physical_floor_not_an_edge,
    check_only_passed_sri_lankan_stations_judged,
    check_rejected_training_key_refused,
    check_near_duplicate_pair_found,
    check_common_vintage_from_provenance,
    check_real_screen_result,
]


def main():
    total = failed = 0
    print("=" * 72)
    print("STATION SCREEN - CHECKS")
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
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
