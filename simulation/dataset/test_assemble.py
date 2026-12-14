"""
test_assemble.py - Checks for dataset/assemble.py (Study 2, Sub-task 2T.7).

Join and check logic on small synthetic Study 2 sources (every FAIL path is provoked once),
the Phase 3T loader's tamper detection and batch filter, plus an end-to-end build of the real
dataset when outputs/main and outputs/holdout exist (written to a temp folder, never to
outputs/dataset).

Run:  python dataset/test_assemble.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from climate.climate_features import load_climate_registry   # noqa: E402
from dataset import assemble as A        # noqa: E402

INPUTS = ["floor_area", "n_floors", "wwr_south"]
BOUNDS = {"floor_area": (500.0, 5000.0), "n_floors": (1.0, 5.0), "wwr_south": (0.1, 0.8)}
CI = A.CLIMATE_INPUTS
OP = "op" * 32
STATIONS = [("jaffna", "training", "warm-dry", "0A", 6688.0), ("colombo", "training", "warm-humid", "0A", 6527.0),
            ("nuwara_eliya", "training", "upland", "3A", 3156.0), ("badulla", "holdout", "mixed", "2A", 4889.0),
            ("mannar", "holdout", "warm-dry", "0A", 6617.0)]
COOL_BY_STATION = {"jaffna": 150.0, "colombo": 140.0, "nuwara_eliya": 47.0, "badulla": 90.0, "mannar": 145.0}
CAMPAIGN_GO = "# Campaign QA report (Study 2)\n\n**Gate 2T.6 → 2T.7: GO**\n"


def _climate():
    rows = []
    for i, (k, role, ez, az, cdd) in enumerate(STATIONS):
        row = {"key": k, "role": role, "eebc_zone": ez, "ashrae_zone": az}
        row.update({f: float(i * 100 + j) for j, f in enumerate(CI)})
        row[A.WARMTH_INDEX] = cdd                  # hottest-first order and T2 follow the station warmth
        row[A.LOAD_INDEX] = cdd * 10
        rows.append(row)
    return pd.DataFrame(rows)


def _results(samples):
    r = pd.DataFrame({"run_id": samples.run_id.values})
    for c in A.RESULT_COLUMNS[1:]:
        r[c] = 1.0
    r["n_floors"] = samples.n_floors.values
    r["n_zones"] = 5 * samples.n_floors.values
    r["cond_area_m2"] = samples.floor_area.values * samples.n_floors.values
    r["ep_version"] = "24.1.0"
    r["operation_sha256"] = OP
    for c in [c for c in A.RESULT_COLUMNS if c.endswith("_at")]:
        r[c] = "04-20 15"
    # a design effect so the outlier/physics checks see variation; balances hold exactly
    cool = samples.climate_key.map(COOL_BY_STATION).values + 10 * samples.wwr_south.values
    r["cool_supply_total_kwh_m2"] = cool
    r["sys_cool_kwh_m2"] = cool
    r["sys_heat_kwh_m2"] = 0.0
    r["lights_kwh_m2"] = 12.5
    r["equip_kwh_m2"] = 31.0
    r["elec_kwh_m2"] = 43.5
    r["eui_site_kwh_m2"] = 43.5 + cool
    r["peak_cool_steady_w_m2"] = cool / 2.5
    return r.reset_index(drop=True)


def _samples(batch, design_set, ids, climates):
    rows = []
    for i, (d, k) in enumerate((d, k) for d in ids for k in climates):
        rows.append({"run_id": f"{batch}_{d}_{k}", "batch": batch, "design_set": design_set, "design_id": d,
                     "climate_key": k, "floor_area": 1000.0 + 100 * i, "n_floors": 1 + i % 5,
                     "wwr_south": 0.2 + 0.05 * (i % 10)})
    return pd.DataFrame(rows)


def _split(name, samples, sha="s"):
    log = pd.DataFrame({"run_id": samples.run_id, "status": "ok"})
    err = pd.DataFrame({"run_id": samples.run_id, "clean": 1, "reported_warnings": 0, "reported_severe": 0,
                        "terminated_fatal": 0, "categories": np.nan})
    sf, bd, _ = A.SPLITS[name]
    meta = [{"samples_sha256": sha, "operation_sha256": OP, "git_commit": "abc1234def", "git_dirty_paths": [],
             "allow_dirty": False}]
    warn = pd.DataFrame({"run_id": [samples.run_id.iloc[0]], "warning": ["cooling set-point not met 11.5 h"]})
    return A.SplitSource(name=name, samples_file=sf, batch_dir=bd, samples=samples, results=_results(samples),
                         run_log=log, err_summary=err, run_meta=meta, samples_sha=sha,
                         expected_samples_sha=sha, results_fresh=True, operation_sha=OP, warnings=warn)


TRAINING = ["jaffna", "colombo", "nuwara_eliya"]
HELD_OUT = ["badulla", "mannar"]


def _src():
    anchors = _samples("main", "anchor", ["A001", "A002", "A003", "A004"], TRAINING)
    spec = pd.concat([_samples("main", "specific", [f"B{i:03d}_{k}"], [k]).assign(design_id=f"B{i:03d}")
                      for i, k in enumerate(TRAINING * 2)], ignore_index=True)
    spec["run_id"] = "main_" + spec.design_id + "_" + spec.climate_key
    tr = pd.concat([anchors, spec], ignore_index=True)
    hid = _samples("holdout_id", "holdout", ["C001", "C002"], TRAINING)
    ood = _samples("holdout_ood", "anchor", ["A001", "A002"], HELD_OUT)
    both = _samples("holdout_both", "holdout_both", ["D01", "D02"], HELD_OUT)
    ho = pd.concat([hid, ood, both], ignore_index=True)
    return A.Sources(splits={"training": _split("training", tr), "holdout": _split("holdout", ho, "h")},
                     climate=_climate(), inputs=INPUTS, bounds=BOUNDS,
                     input_units={n: "u" for n in INPUTS}, integer_inputs={"n_floors"}, accepted={},
                     climate_sha="c", expected_climate_sha="c", operation_sha=OP, campaign_report=CAMPAIGN_GO,
                     band_exceptions=[{"target": "cool_supply_total_kwh_m2", "stations": ("nuwara_eliya",),
                                       "max_floors": 1, "min": 10.0, "decision": "2T6-D6: test"}],
                     bands={"cool_supply_total_kwh_m2": (15.0, 350.0)},
                     file_hashes={A.CAMPAIGN_REPORT: "f" * 64})


def _build(src):
    return A.build(src, expected_rows=None)


def _status(b, cid):
    return next(c for c in b.checks if c.id == cid).status


# ---------------------------------------------------------------------------

def check_column_order_and_roles():
    cols = A.column_order(INPUTS)
    assert cols[:7] == A.ID_COLUMNS + ["eebc_zone", "ashrae_zone"]
    assert cols[7:10] == INPUTS and cols[10:14] == CI and cols[14:] == A.TARGET_NAMES
    assert CI == ["ac_enth_excess", "ac_cool_dh25", "ac_ghi", "ac_mean_wind"], "schema 3 climate inputs (3T2-D3)"
    assert A.SCHEMA_VERSION == 3 and set(A.CLIMATE_UNITS) == set(CI)
    assert len(A.TARGET_NAMES) == 9 and A.PRIMARY_TARGETS == ["cooling_total_kwh_m2", "eui_kwh_m2",
                                                              "peak_cooling_w_m2"]
    assert len(A.SECONDARY_TARGETS) == 6 and "glazing_vt" not in cols
    assert not any("heat" in t for t in A.TARGET_NAMES), "heating is a diagnostic, not a target (2T3-D3)"
    r = A.roles(INPUTS)
    assert r["inputs"] == INPUTS + CI and r["group"] == "design_id"


def check_climate_frame_and_indices():
    """Schema 3 (3T2-D3): climate columns come from ac_indices; a station without indices is refused;
    the AC-hour weights follow operation.yaml (2,586.5 h in 2026, Thursday start, holidays off)."""
    class R:                                                     # minimal registry record
        def __init__(self, role, ez, az):
            self.role, self.eebc_zone = role, ez
            self.features = type("F", (), {"ashrae_zone": az})()
    reg = {"colombo": R("training", "warm-humid", "0A"), "badulla": R("holdout", "mixed", "2A")}
    idx = pd.DataFrame({c: [1.0 + j, 2.0 + j] for j, c in enumerate(A.AC.INDEX_COLUMNS)},
                       index=["colombo", "badulla"])
    f = A.climate_frame(reg, idx)
    assert list(f.columns) == ["key", "role", "eebc_zone", "ashrae_zone"] + CI
    assert f.set_index("key").loc["badulla", "ac_cool_dh25"] == 3.0
    try:
        A.climate_frame(reg, idx.drop(index="badulla"))
        raise AssertionError("station without indices accepted")
    except A.AssemblyError:
        pass
    from idf_generator.operation.operation import load_operation
    w = A.AC.ac_weights(load_operation(ROOT / A.OPERATION))
    assert abs(w.sum() - 2586.5) < 1e-9 and set(np.unique(w)) <= {0.0, 0.5, 1.0}
    day = w.reshape(365, 24)
    assert day[0].sum() == 9.5, "Thu 1 Jan 2026: working day 08:00-17:30"
    assert day[0, 7] == 0.0 and day[0, 8] == 1.0 and day[0, 16] == 1.0 and day[0, 17] == 0.5 and day[0, 18] == 0.0, \
        "hour-ending weights: 07-08 off, 08-09 on, 17-18 half"
    assert day[2].sum() == 0.0 and day[3].sum() == 0.0, "Sat 3 Jan (Poya holiday) and Sun 4 Jan: no AC"
    assert day[9].sum() == 5.0, "Sat 10 Jan: half day 08:00-13:00"


def check_clean_build_is_go():
    b = _build(_src())
    bad = [(c.id, c.detail) for c in b.checks if c.status in (A.FAIL, A.WARN)]
    assert b.gate == "GO", bad
    assert len(b.data["training"]) == 18 and len(b.data["holdout"]) == 14
    d = b.diagnostics
    assert len(d) == 32 and {"sim_n_floors", "git_commit", "parser_warnings", "band_exception"} <= set(d.columns)
    assert not set(A.TARGET_NAMES) & set(d.columns), "diagnostics never carry model targets (DS3)"


def check_join_values():
    b = _build(_src())
    tr = b.data["training"].set_index("run_id")
    row = tr.loc["main_A001_nuwara_eliya"]
    assert row.eebc_zone == "upland" and row.ashrae_zone == "3A"
    assert row.ac_cool_dh25 == 3156.0 and row.cooling_total_kwh_m2 == 47.0 + 10 * row.wwr_south
    assert row.eui_kwh_m2 == row.cooling_total_kwh_m2 + 43.5
    assert "sys_heat_kwh_m2" not in tr.columns and "operation_sha256" not in tr.columns


def check_missing_result_fails():
    src = _src()
    src.splits["training"].results = src.splits["training"].results.iloc[1:]
    b = _build(src)
    assert _status(b, "C1") == A.FAIL and _status(b, "S1") == A.FAIL and b.gate == "NO-GO"


def check_extra_and_duplicate_results_fail():
    src = _src()
    r = src.splits["training"].results
    extra = r.iloc[[0]].assign(run_id="main_Z999_colombo")
    src.splits["training"].results = pd.concat([r, r.iloc[[1]], extra], ignore_index=True)
    c = A.check_completeness(src)
    assert c.status == A.FAIL and "duplicate" in c.detail and "not in samples" in c.detail, c.detail


def check_failed_run_fails():
    src = _src()
    src.splits["holdout"].run_log.loc[0, "status"] = "failed"
    assert A.check_completeness(src).status == A.FAIL


def check_provenance_fails():
    src = _src()
    src.splits["training"].run_meta.append({"samples_sha256": "other"})
    assert A.check_provenance(src).status == A.FAIL
    src = _src()
    src.splits["holdout"].results_fresh = False
    assert "older" in A.check_provenance(src).detail
    src = _src()
    src.climate_sha = "changed"
    assert A.check_provenance(src).status == A.FAIL


def check_operation_fails():
    src = _src()
    src.splits["training"].results.loc[3, "operation_sha256"] = "x" * 64
    c = A.check_operation(src)
    assert c.status == A.FAIL and "1 runs" in c.detail, c.detail
    src = _src()
    src.splits["holdout"].operation_sha = "y" * 64              # batch copy differs from config
    assert A.check_operation(src).status == A.FAIL
    src = _src()
    src.operation_sha = "z" * 64                                 # config changed after the campaign
    assert A.check_operation(src).status == A.FAIL
    src = _src()
    src.splits["holdout"].operation_sha = None
    assert "missing" in A.check_operation(src).detail


def check_code_version_fails():
    src = _src()
    src.splits["holdout"].run_meta[0]["git_commit"] = "fff0000aaa"
    c = A.check_code_version(src)
    assert c.status == A.FAIL and "2 code versions" in c.detail, c.detail
    src = _src()
    src.splits["training"].run_meta[0]["git_dirty_paths"] = ["idf_generator/generator.py"]
    assert A.check_code_version(src).status == A.FAIL
    src = _src()
    src.splits["training"].run_meta[0]["allow_dirty"] = True
    assert A.check_code_version(src).status == A.FAIL


def check_campaign_gate_fails():
    src = _src()
    src.campaign_report = CAMPAIGN_GO.replace(": GO", ": NO-GO")
    assert A.check_campaign_gate(src).status == A.FAIL
    src.campaign_report = ""
    assert "missing" in A.check_campaign_gate(src).detail
    assert A.campaign_gate(CAMPAIGN_GO) == "GO"


def check_leakage_fails():
    src = _src()                                                 # held-out station in training
    s = src.splits["training"].samples
    s.loc[0, "climate_key"] = "badulla"
    src.splits["training"].results = _results(s)
    assert _status(_build(src), "L1") == A.FAIL
    src = _src()                                                 # a training design inside holdout_id
    s = src.splits["holdout"].samples
    s.loc[0, "design_id"] = "A003"
    assert A.check_split_isolation(src, _build(src).data).status == A.FAIL
    src = _src()                                                 # holdout_both re-uses a holdout_id design
    s = src.splits["holdout"].samples
    s.loc[s.batch == "holdout_both", "design_id"] = "C001"
    c = A.check_split_isolation(src, _build(src).data)
    assert c.status == A.FAIL and "holdout_both" in c.detail, c.detail
    src = _src()                                                 # holdout_ood at a training station
    s = src.splits["holdout"].samples
    i = s.index[s.batch == "holdout_ood"][0]
    s.loc[i, "climate_key"] = "colombo"
    src.splits["holdout"].results = _results(s)
    assert _status(_build(src), "L1") == A.FAIL
    src = _src()                                                 # holdout_ood design is not an anchor
    s = src.splits["holdout"].samples
    s.loc[s.batch == "holdout_ood", "design_id"] = "B000"
    assert "anchors" in A.check_split_isolation(src, _build(src).data).detail


def check_row_counts():
    b = _build(_src())
    ok = {"main": 18, "holdout_id": 6, "holdout_ood": 4, "holdout_both": 4}
    assert A.check_row_counts(b.data, ok).status == A.PASS
    assert A.check_row_counts(b.data, {**ok, "main": 4000}).status == A.FAIL
    assert A.EXPECTED_ROWS == {"main": 4000, "holdout_id": 200, "holdout_ood": 300, "holdout_both": 60}


def check_input_bounds_fail():
    src = _src()
    src.splits["training"].samples.loc[2, "wwr_south"] = 0.95
    assert _status(_build(src), "I1") == A.FAIL
    src = _src()
    src.splits["training"].samples["n_floors"] = src.splits["training"].samples["n_floors"].astype(float)
    src.splits["training"].samples.loc[0, "n_floors"] = 2.5
    assert _status(_build(src), "I1") == A.FAIL


def check_geometry_fails():
    src = _src()
    src.splits["training"].results.loc[3, "cond_area_m2"] *= 1.01
    assert _status(_build(src), "G1") == A.FAIL
    src = _src()
    src.splits["holdout"].results.loc[0, "n_floors"] += 1
    assert _status(_build(src), "G1") == A.FAIL


def check_bad_targets_fail():
    src = _src()
    src.splits["training"].results.loc[0, "lights_kwh_m2"] = -0.5
    assert _status(_build(src), "T1") == A.FAIL
    src = _src()
    src.splits["training"].results.loc[0, "peak_cool_steady_w_m2"] = 0.0
    c = next(c for c in _build(src).checks if c.id == "T1")
    assert c.status == A.FAIL and "not positive" in c.detail
    src = _src()
    src.splits["training"].results.loc[0, "peak_cool_steady_w_m2"] = np.nan
    assert _status(_build(src), "S1") == A.FAIL


def check_energy_balance_fails():
    src = _src()
    src.splits["training"].results.loc[2, "eui_site_kwh_m2"] += 5.0
    c = A.check_energy_balance(src)
    assert c.status == A.FAIL and "eui" in c.detail, c.detail
    src = _src()
    src.splits["holdout"].results.loc[1, "sys_cool_kwh_m2"] *= 1.02
    assert A.check_energy_balance(src).status == A.FAIL
    src = _src()
    src.splits["holdout"].results.loc[1, "elec_kwh_m2"] += 2.0
    assert "elec" in A.check_energy_balance(src).detail


def check_simulation_quality():
    src = _src()
    src.splits["training"].err_summary.loc[0, ["clean", "reported_severe"]] = [0, 1]
    assert A.check_simulation_quality(src).status == A.FAIL
    src.accepted = {src.splits["training"].err_summary.run_id[0]: "convergence"}
    c = A.check_simulation_quality(src)
    assert c.status == A.PASS and "exceptions kept" in c.detail, c.detail


def check_physics_warns():
    src = _src()                                                 # Nuwara Eliya no longer the coolest
    tr = src.splits["training"]
    hot = tr.samples.climate_key == "nuwara_eliya"
    for c in ("cool_supply_total_kwh_m2", "sys_cool_kwh_m2"):
        tr.results.loc[hot.values, c] = 300.0
    tr.results.loc[hot.values, "eui_site_kwh_m2"] = 343.5
    b = _build(src)
    assert _status(b, "T2") == A.WARN and b.gate == "REVIEW"
    src = _src()                                                 # heating no longer ~0
    src.splits["holdout"].results.loc[0, "sys_heat_kwh_m2"] = 3.0
    src.splits["holdout"].results.loc[0, "eui_site_kwh_m2"] += 3.0
    c = A.check_physics(src, _build(src).data)
    assert c.status == A.WARN and "heating" in c.detail, c.detail


def check_outlier_and_band_flags():
    df = pd.DataFrame({"climate_key": ["x"] * 30, **{t: [1.0] * 30 for t in A.TARGET_NAMES}})
    df.loc[:28, "eui_kwh_m2"] = np.linspace(99, 101, 29)
    df.loc[29, "eui_kwh_m2"] = 1000.0
    f = A.outlier_flags(df)
    assert f[29] == "eui_kwh_m2" and (f[:29] == "").all(), f.tolist()
    data = pd.DataFrame({"climate_key": ["nuwara_eliya", "nuwara_eliya", "nuwara_eliya", "colombo"],
                         "n_floors": [1, 2, 1, 1], "cooling_total_kwh_m2": [12.0, 12.0, 9.0, 12.0]})
    src = _src()
    g = A.band_exception_flags(data, src.bands, src.band_exceptions)
    assert g.tolist() == ["2T6-D6", "", "", ""], g.tolist()


def check_gate_logic():
    C = A.Check
    assert A.gate([C("a", "", A.PASS, ""), C("b", "", A.INFO, "")]) == "GO"
    assert A.gate([C("a", "", A.PASS, ""), C("b", "", A.WARN, "")]) == "REVIEW"
    assert A.gate([C("a", "", A.WARN, ""), C("b", "", A.FAIL, "")]) == "NO-GO"


def check_write_loader_batch_and_tampering():
    src = _src()
    b = _build(src)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        m = A.write_outputs(src, b, out)
        assert m["gate"] == "GO" and m["columns"]["group"] == "design_id" and m["schema_version"] == 3
        assert m["climate_indices"]["stations"]["colombo"]["ac_cool_dh25"] == 6527.0
        assert len(m["columns"]["inputs"]) == len(INPUTS) + 4 and m["target_roles"]["eui_kwh_m2"] == "primary"
        assert m["operation_sha256"] == OP
        df, cols = A.load_dataset("training", out)
        assert list(df.columns) == cols["all"] and df.design_id.iloc[0] == "A001"
        pd.testing.assert_frame_equal(df, b.data["training"], check_dtype=False)
        both, _ = A.load_dataset("holdout", out, batch="holdout_both")
        assert len(both) == 4 and set(both.batch) == {"holdout_both"}
        try:
            A.load_dataset("holdout", out, batch="holdout_xx")
            raise AssertionError("unknown batch accepted")
        except A.AssemblyError:
            pass
        sha1 = m["files"]["training"]["sha256"]
        A.write_outputs(src, b, out)
        assert json.loads((out / A.MANIFEST_NAME).read_text())["files"]["training"]["sha256"] == sha1, \
            "CSV output must be byte-deterministic (DS6)"
        p = out / "dataset_training.csv"
        p.write_text(p.read_text().replace("A001", "A00X", 1))
        try:
            A.load_dataset("training", out)
            raise AssertionError("tampered file loaded")
        except A.AssemblyError:
            pass
        assert A.verify(out) == 1


def check_end_to_end_on_campaign():
    if not ((ROOT / "outputs/main/results.csv").exists() and (ROOT / "outputs/holdout/results.csv").exists()):
        print("        (skipped: campaign outputs not present)")
        return
    src = A.load_sources()
    b = A.build(src)
    bad = [f"{c.id} {c.detail}" for c in b.checks if c.status == A.FAIL]
    assert not bad, bad
    tr, ho = b.data["training"], b.data["holdout"]
    assert len(tr) == 4000 and len(ho) == 560
    assert tr.shape[1] == 5 + 2 + 23 + 4 + 9 == 43
    # climate columns = a fresh computation from the EPWs and operation.yaml, constant per station
    fresh = A.climate_indices(load_climate_registry(check_files=False), ROOT)[0]
    for k, g in tr.groupby("climate_key"):
        for c in A.CLIMATE_INPUTS:
            assert g[c].nunique() == 1 and g[c].iloc[0] == fresh.loc[k, c], (k, c)
    assert sum(f"climate/epw_files/{k}.epw" in src.file_hashes for k in fresh.index) == 13
    assert tr.groupby("climate_key").size().eq(400).all() and tr.climate_key.nunique() == 10
    assert ho.batch.value_counts().to_dict() == {"holdout_ood": 300, "holdout_id": 200, "holdout_both": 60}
    assert set(ho.loc[ho.batch != "holdout_id", "climate_key"]) == {"badulla", "kurunegala", "mannar"}
    # values are the source values, untouched (DS6)
    r = src.splits["training"].results.set_index("run_id")
    s = src.splits["training"].samples.set_index("run_id")
    t = tr.set_index("run_id")
    for rid in ["main_A001_colombo", tr.run_id.iloc[-1], tr.run_id.iloc[1234]]:
        for k, v in A.TARGETS.items():
            assert t.loc[rid, k] == r.loc[rid, v], (rid, k)
        for n in src.inputs:
            assert t.loc[rid, n] == s.loc[rid, n], (rid, n)
    with tempfile.TemporaryDirectory() as tmp:
        A.write_outputs(src, b, Path(tmp))
        df, cols = A.load_dataset("holdout", Path(tmp), batch="holdout_ood")
        assert len(df) == 300 and len(cols["inputs"]) == 27 and len(cols["targets"]) == 9


ALL_CHECKS = [check_column_order_and_roles, check_climate_frame_and_indices, check_clean_build_is_go, check_join_values, check_missing_result_fails,
              check_extra_and_duplicate_results_fail, check_failed_run_fails, check_provenance_fails,
              check_operation_fails, check_code_version_fails, check_campaign_gate_fails, check_leakage_fails,
              check_row_counts, check_input_bounds_fail, check_geometry_fails, check_bad_targets_fail,
              check_energy_balance_fails, check_simulation_quality, check_physics_warns,
              check_outlier_and_band_flags, check_gate_logic, check_write_loader_batch_and_tampering,
              check_end_to_end_on_campaign]


def main():
    total = failed = 0
    print("=" * 72)
    print("DATASET ASSEMBLY (2T.7, Study 2) - CHECKS")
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
