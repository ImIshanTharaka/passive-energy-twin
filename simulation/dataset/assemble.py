#!/usr/bin/env python3
"""
assemble.py - Build the surrogate-model dataset from the 2T.6 campaign (Study 2, Sub-task 2T.7).

Joins, for every simulated run,
    sampling/samples_<main|holdout>.csv      what the building was   (23 design inputs)
    climate/climate_metadata.csv             where it was simulated  (station role, EEBC/ASHRAE zone)
    climate/epw_files/<station>.epw          + climate/ac_indices.py -> 4 AC-hour climate indices
      + config/operation.yaml                  (AC hours, set-point; schema 3, 3T2-D3)
    outputs/<main|holdout>/results.csv       how it performed        (9 TARGETS, schema 2)
on run_id / climate_key, validates the result, and writes

    outputs/dataset/dataset_training.csv     4,000 rows  (batch main: 10 training stations)
    outputs/dataset/dataset_holdout.csv        560 rows  (holdout_id 200 + holdout_ood 300 + holdout_both 60)
    outputs/dataset/dataset_diagnostics.csv  4,560 rows  (non-target results + simulation QA, per run_id)
    outputs/dataset/dataset_manifest.json    column roles, units, target roles, sources + sha256, checks
    outputs/dataset/data_quality_report.md   checks, counts, per-station target summary, gate

Column order of both dataset files (fixed; recorded in the manifest), 43 columns:
    id       run_id, batch, design_set, design_id, climate_key
    meta     eebc_zone, ashrae_zone                      (NOT model inputs)
    design   samples_manifest.json -> parameters.model_inputs (23)
    climate  ac_indices.INPUT_COLUMNS (4): ac_enth_excess, ac_cool_dh25, ac_ghi, ac_mean_wind
    target   output_parser.TARGETS keys (9): 3 primary, 6 secondary (TARGET_ROLES)

Decisions (claude/Phase2T.7_Execution_Plan.md; DS1-DS6 carried over from Study 1, 2.7):
    DS1  nothing is dropped or imputed: any missing, failed or non-finite run is a FAIL
    DS2  no feature engineering here - the dataset is the raw record; Phase 3T owns transforms
    DS3  diagnostics live in a separate file so they can never be mistaken for inputs
    DS4  outliers (> 4 sigma from the station mean) are flagged, never removed
    DS5  group column for cross-validation = design_id (anchors repeat across stations)
    DS6  values are written exactly as read (no rounding); CSVs are byte-deterministic
    2T7-D1  (schema 2, superseded) the 12 annual candidate indices were the climate columns
    3T2-D3  (schema 3, 13 Dec 2026) the climate columns are the 4 AC-hour indices of climate/ac_indices.py
            (AC hours of config/operation.yaml, room = cooling set-point / 55 % RH); computed from the EPW
            files at assembly time, so they always match the operation file of the campaign
    2T7-D2  one holdout file with three batches; load_dataset("holdout", batch=...) selects one

USAGE (from simulation/)
    python dataset/assemble.py            # check, and write outputs/dataset/ unless the gate is NO-GO
    python dataset/assemble.py --check    # checks + report to stdout only, write nothing
    python dataset/assemble.py --verify   # re-hash written files against dataset_manifest.json

Phase 3T loads data with load_dataset() - it verifies the file hash and column order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from climate import ac_indices as AC                                       # noqa: E402
from climate.climate_features import load_climate_registry                 # noqa: E402
from climate.epw_parser import parse_epw                                   # noqa: E402
from idf_generator.operation.operation import load_operation               # noqa: E402
from runner.output_parser import COLUMNS as RESULT_COLUMNS                 # noqa: E402
from runner.output_parser import TARGET_ROLES, TARGETS                     # noqa: E402

SCHEMA_VERSION = 3                               # 3: 4 AC-hour climate indices (3T2-D3); 2: 12 annual
OUTPUTS = ROOT / "outputs"
OUT_DIR = OUTPUTS / "dataset"
MANIFEST_NAME = "dataset_manifest.json"
REPORT_NAME = "data_quality_report.md"
DIAGNOSTICS_NAME = "dataset_diagnostics.csv"
CAMPAIGN_REPORT = "outputs/campaign_report.md"
OPERATION = "config/operation.yaml"

# split -> (samples file, batch output folder, dataset file)
SPLITS: dict[str, tuple[str, str, str]] = {
    "training": ("samples_main.csv", "main", "dataset_training.csv"),
    "holdout": ("samples_holdout.csv", "holdout", "dataset_holdout.csv"),
}
# batch values allowed in each split, and the station role each batch must use
SPLIT_BATCHES = {"training": {"main": "training"},
                 "holdout": {"holdout_id": "training", "holdout_ood": "holdout", "holdout_both": "holdout"}}
EXPECTED_ROWS = {"main": 4000, "holdout_id": 200, "holdout_ood": 300, "holdout_both": 60}

ID_COLUMNS = ["run_id", "batch", "design_set", "design_id", "climate_key"]
META_COLUMNS = ["eebc_zone", "ashrae_zone"]
CLIMATE_INPUTS = list(AC.INPUT_COLUMNS)
GROUP_COLUMN = "design_id"
TARGET_NAMES = list(TARGETS)
TARGET_SOURCES = list(TARGETS.values())
PRIMARY_TARGETS = [t for t in TARGET_NAMES if TARGET_ROLES[t] == "primary"]
SECONDARY_TARGETS = [t for t in TARGET_NAMES if TARGET_ROLES[t] == "secondary"]
COOL, EUI, PEAK = "cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2"
POSITIVE_TARGETS = (COOL, EUI, PEAK)

CLIMATE_UNITS = {c: AC.UNITS[c] for c in CLIMATE_INPUTS}
WARMTH_INDEX = "ac_cool_dh25"                    # station order "hottest first" (tables, figures)
LOAD_INDEX = "ac_enth_excess"                    # T2: station median cooling must follow it
TARGET_UNITS = {t: ("W/m²" if t.startswith("peak_") else "kWh/m²·yr") for t in TARGET_NAMES}

COLDEST = "nuwara_eliya"                         # lowest median cooling expected (T2)
LOAD_RHO_MIN = 0.8                               # station median cooling vs ac_enth_excess (T2, WARN)
HEATING_MAX = 1.0                                # kWh/m2, largest diagnostic heating (T2, WARN; 2T3-D3)
OUTLIER_SIGMA = 4.0
AREA_TOL = 0.001                                 # cond_area vs floor_area * n_floors
EUI_TOL, COOL_TOL, ELEC_TOL = 0.005, 0.005, 0.01  # X1 relative tolerances
SUMMARY_TARGETS = PRIMARY_TARGETS + ["lighting_kwh_m2"]

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


class AssemblyError(Exception):
    pass


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SplitSource:
    name: str
    samples_file: str
    batch_dir: str
    samples: pd.DataFrame
    results: pd.DataFrame
    run_log: pd.DataFrame
    err_summary: pd.DataFrame
    run_meta: list = field(default_factory=list)
    samples_sha: str = ""
    expected_samples_sha: str | None = None
    results_fresh: bool = True
    operation_sha: str | None = None               # sha256 of outputs/<batch>/operation.yaml
    warnings: pd.DataFrame | None = None           # outputs/<batch>/results_warnings.csv


@dataclass
class Sources:
    splits: dict[str, SplitSource]
    climate: pd.DataFrame                          # key, role, meta, 4 climate inputs (ac_indices)
    inputs: list[str]                              # the 23 design inputs, manifest order
    bounds: dict[str, tuple[float, float]]
    input_units: dict[str, str]
    integer_inputs: set[str]
    accepted: dict[str, str]                       # run_id -> category
    climate_sha: str = ""
    expected_climate_sha: str | None = None
    operation_sha: str = ""                        # sha256 of config/operation.yaml
    campaign_report: str = ""                      # text of outputs/campaign_report.md
    band_exceptions: list = field(default_factory=list)
    bands: dict = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def training_climates(self) -> list[str]:
        return sorted(self.climate.loc[self.climate.role == "training", "key"])

    @property
    def holdout_climates(self) -> list[str]:
        return sorted(self.climate.loc[self.climate.role == "holdout", "key"])


def climate_frame(registry, indices: pd.DataFrame) -> pd.DataFrame:
    """One row per registered station: key, role, meta (EEBC / ASHRAE zone) and the 4 AC-hour indices."""
    missing = sorted(set(registry) - set(indices.index))
    if missing:
        raise AssemblyError(f"no AC-hour climate indices for {missing}")
    rows = []
    for k, r in sorted(registry.items()):
        rows.append({"key": k, "role": r.role, "eebc_zone": r.eebc_zone, "ashrae_zone": r.features.ashrae_zone,
                     **{n: float(indices.loc[k, n]) for n in CLIMATE_INPUTS}})
    return pd.DataFrame(rows)


def climate_indices(registry, root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """AC-hour indices for every registered station from its EPW and config/operation.yaml (3T2-D3),
    plus the sha256 of each EPW read."""
    op = load_operation(root / OPERATION)
    epw_dir = root / "climate" / "epw_files"
    rows, hashes = {}, {}
    for k, r in sorted(registry.items()):
        path = epw_dir / r.epw_filename
        if not path.exists():
            raise AssemblyError(f"missing weather file: {path}")
        rows[k] = AC.indices_from_epw(parse_epw(path), op)
        hashes[_rel(path, root)] = sha256_file(path)
    return pd.DataFrame.from_dict(rows, orient="index")[AC.INDEX_COLUMNS], hashes


def _rel(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def load_sources(root: Path = ROOT) -> Sources:
    """Read every input file. Pure I/O - all judgement is in the checks."""
    root = Path(root)
    smanifest = json.loads((root / "sampling" / "samples_manifest.json").read_text())
    inputs = list(smanifest["parameters"]["model_inputs"])
    space = yaml.safe_load((root / "config" / "design_space.yaml").read_text())["continuous_parameters"]
    missing = [n for n in inputs if n not in space]
    if missing:
        raise AssemblyError(f"model inputs not in design_space.yaml: {missing}")
    bounds = {n: (float(space[n]["min"]), float(space[n]["max"])) for n in inputs}
    units = {n: str(space[n].get("unit", "")) for n in inputs}
    ints = {n for n in inputs if space[n].get("type") == "integer"}

    meta_csv = root / "climate" / "climate_metadata.csv"
    registry = load_climate_registry(meta_csv, root / "climate" / "epw_files")
    indices, hashes = climate_indices(registry, root)

    splits = {}
    for name, (sfile, bdir, _) in SPLITS.items():
        spath, bpath = root / "sampling" / sfile, root / "outputs" / bdir
        rpath, lpath = bpath / "results.csv", bpath / "run_log.csv"
        epath, mpath, opath = bpath / "err_summary.csv", bpath / "run_meta.json", bpath / "operation.yaml"
        wpath = bpath / "results_warnings.csv"
        for p in (spath, rpath, lpath, epath):
            if not p.exists():
                raise AssemblyError(f"missing input: {p}")
            hashes[_rel(p, root)] = sha256_file(p)
        meta = json.loads(mpath.read_text()) if mpath.exists() else []
        op_sha = sha256_file(opath) if opath.exists() else None
        if op_sha:
            hashes[_rel(opath, root)] = op_sha
        splits[name] = SplitSource(
            name=name, samples_file=sfile, batch_dir=bdir,
            samples=pd.read_csv(spath, dtype={c: str for c in ID_COLUMNS}),
            results=pd.read_csv(rpath, dtype={"run_id": str}),
            run_log=pd.read_csv(lpath, dtype={"run_id": str}),
            err_summary=pd.read_csv(epath, dtype={"run_id": str}),
            run_meta=meta if isinstance(meta, list) else [meta],
            samples_sha=hashes[_rel(spath, root)],
            expected_samples_sha=smanifest.get("outputs", {}).get(sfile, {}).get("sha256"),
            results_fresh=rpath.stat().st_mtime >= lpath.stat().st_mtime,
            operation_sha=op_sha,
            warnings=pd.read_csv(wpath, dtype=str) if wpath.exists() else None,
        )

    accepted = {}
    apath = root / "outputs" / "accepted_exceptions.csv"
    if apath.exists():
        a = pd.read_csv(apath, dtype=str)
        accepted = dict(zip(a.run_id, a.category))
        hashes[_rel(apath, root)] = sha256_file(apath)
    crep = root / CAMPAIGN_REPORT
    campaign = crep.read_text(encoding="utf-8") if crep.exists() else ""
    if crep.exists():
        hashes[CAMPAIGN_REPORT] = sha256_file(crep)
    op = root / OPERATION
    for p in (meta_csv, root / "config" / "design_space.yaml", root / "sampling" / "samples_manifest.json", op):
        hashes[_rel(p, root)] = sha256_file(p)

    from runner import campaign_report as CR       # BANDS + documented band exceptions (2T6-D6)

    return Sources(splits=splits, climate=climate_frame(registry, indices), inputs=inputs, bounds=bounds,
                   input_units=units, integer_inputs=ints, accepted=accepted,
                   climate_sha=hashes[_rel(meta_csv, root)],
                   expected_climate_sha=smanifest.get("inputs_sha256", {}).get("climate/climate_metadata.csv"),
                   operation_sha=hashes[OPERATION], campaign_report=campaign,
                   band_exceptions=list(CR.BAND_EXCEPTIONS), bands=dict(CR.BANDS),
                   file_hashes=hashes)


# ---------------------------------------------------------------------------
# Join
# ---------------------------------------------------------------------------

def column_order(inputs: list[str]) -> list[str]:
    return ID_COLUMNS + META_COLUMNS + list(inputs) + CLIMATE_INPUTS + TARGET_NAMES


def join_split(samples: pd.DataFrame, results: pd.DataFrame, climate: pd.DataFrame,
               inputs: list[str]) -> pd.DataFrame:
    """samples (left) + climate (on climate_key) + targets (on run_id). Left joins, so a
    missing climate or result shows up as NaN for the checks instead of a silently lost row."""
    s = samples[ID_COLUMNS + list(inputs)].copy()
    c = climate[["key", *META_COLUMNS, *CLIMATE_INPUTS]].rename(columns={"key": "climate_key"})
    r = results[["run_id", *TARGET_SOURCES]].drop_duplicates("run_id")
    r = r.rename(columns={v: k for k, v in TARGETS.items()})
    out = s.merge(c, on="climate_key", how="left", validate="many_to_one")
    out = out.merge(r, on="run_id", how="left", validate="one_to_one")
    return out[column_order(inputs)].reset_index(drop=True)


def outlier_flags(df: pd.DataFrame, sigma: float = OUTLIER_SIGMA) -> pd.Series:
    """Per row, the targets more than `sigma` standard deviations from their station mean (DS4)."""
    flags = pd.Series([""] * len(df), index=df.index, dtype=object)
    for _, g in df.groupby("climate_key"):
        for t in TARGET_NAMES:
            x = g[t].astype(float)
            sd = x.std(ddof=1)
            if not np.isfinite(sd) or sd == 0 or len(x) < 3:
                continue
            hit = ((x - x.mean()).abs() / sd) > sigma
            for i in hit[hit].index:
                flags[i] = f"{flags[i]};{t}" if flags[i] else t
    return flags


def band_exception_flags(data: pd.DataFrame, bands: dict, exceptions: list) -> pd.Series:
    """Rows that pass the 2T.6 plausibility band only through a documented exception (e.g. 2T6-D6)."""
    out = pd.Series([""] * len(data), index=data.index, dtype=object)
    src_to_name = {v: k for k, v in TARGETS.items()}
    for ex in exceptions:
        t = src_to_name.get(ex["target"])
        if t is None or ex["target"] not in bands:
            continue
        lo = bands[ex["target"]][0]
        hit = (data.climate_key.isin(ex["stations"]) & (data.n_floors.astype(float) <= ex["max_floors"])
               & (data[t].astype(float) < lo) & (data[t].astype(float) >= ex["min"]))
        out[hit] = ex["decision"].split(":")[0]
    return out


def diagnostics_frame(split: SplitSource, data: pd.DataFrame, accepted: dict[str, str],
                      bands: dict | None = None, exceptions: list | None = None) -> pd.DataFrame:
    """Everything about a run that is NOT a model column (DS3)."""
    keep = [c for c in RESULT_COLUMNS if c not in TARGET_SOURCES and c != "run_id"]
    r = split.results[["run_id", *[c for c in keep if c in split.results.columns]]]
    r = r.rename(columns={"n_floors": "sim_n_floors"})
    e = split.err_summary[["run_id", "clean", "reported_warnings", "reported_severe", "categories"]]
    e = e.rename(columns={"clean": "err_clean", "reported_warnings": "err_warnings",
                          "reported_severe": "err_severe", "categories": "err_categories"})
    d = data[["run_id", "batch", "climate_key"]].merge(r, on="run_id", how="left").merge(e, on="run_id", how="left")
    commits = sorted({str(m.get("git_commit", "")) for m in split.run_meta})
    d["git_commit"] = ";".join(commits)
    if split.warnings is not None and len(split.warnings):
        w = split.warnings.groupby("run_id")["warning"].apply(lambda s: "; ".join(s))
        d["parser_warnings"] = d.run_id.map(w).fillna("")
    else:
        d["parser_warnings"] = ""
    d["accepted_exception"] = d.run_id.map(accepted).fillna("")
    d["band_exception"] = band_exception_flags(data, bands or {}, exceptions or []).values
    d["outlier_targets"] = outlier_flags(data).values
    return d


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

@dataclass
class Check:
    id: str
    name: str
    status: str
    detail: str


def _fmt_list(xs, n=5) -> str:
    xs = list(xs)
    return ", ".join(map(str, xs[:n])) + (f" (+{len(xs) - n} more)" if len(xs) > n else "")


def check_provenance(src: Sources) -> Check:
    problems = []
    if src.expected_climate_sha and src.climate_sha != src.expected_climate_sha:
        problems.append("climate_metadata.csv differs from the version the samples were built with")
    for sp in src.splits.values():
        if sp.expected_samples_sha and sp.samples_sha != sp.expected_samples_sha:
            problems.append(f"{sp.samples_file} sha256 != samples_manifest")
        run_shas = {m.get("samples_sha256") for m in sp.run_meta}
        if not sp.run_meta:
            problems.append(f"outputs/{sp.batch_dir}/run_meta.json missing")
        elif run_shas != {sp.samples_sha}:
            problems.append(f"outputs/{sp.batch_dir} was run from a different {sp.samples_file}")
        if not sp.results_fresh:
            problems.append(f"outputs/{sp.batch_dir}/results.csv older than run_log.csv - re-run output_parser.py")
    if problems:
        return Check("P1", "provenance", FAIL, "; ".join(problems))
    return Check("P1", "provenance", PASS,
                 "samples sha256 = samples_manifest; every run_meta entry ran these samples; "
                 "climate_metadata unchanged since sampling; results.csv newer than run_log.csv")


def check_operation(src: Sources) -> Check:
    """P2: every run was simulated with the operating assumptions now in config/operation.yaml."""
    problems = []
    for sp in src.splits.values():
        if sp.operation_sha is None:
            problems.append(f"outputs/{sp.batch_dir}/operation.yaml missing")
        elif sp.operation_sha != src.operation_sha:
            problems.append(f"outputs/{sp.batch_dir}/operation.yaml differs from {OPERATION}")
        if "operation_sha256" not in sp.results.columns:
            problems.append(f"{sp.name}: results.csv has no operation_sha256 column")
            continue
        shas = set(sp.results.operation_sha256.astype(str))
        if shas != {src.operation_sha}:
            bad = sp.results.run_id[sp.results.operation_sha256.astype(str) != src.operation_sha]
            problems.append(f"{sp.name}: {len(bad)} runs with another operation_sha256 ({_fmt_list(bad)})")
        meta_shas = {m.get("operation_sha256") for m in sp.run_meta}
        if meta_shas != {src.operation_sha}:
            problems.append(f"outputs/{sp.batch_dir}/run_meta.json names another operation_sha256")
    if problems:
        return Check("P2", "same operating assumptions", FAIL, "; ".join(problems))
    return Check("P2", "same operating assumptions", PASS,
                 f"every run, both batch copies and run_meta = {OPERATION} (sha256 {src.operation_sha[:12]}…)")


def check_code_version(src: Sources) -> Check:
    """P3: one code version (git commit, clean tree) for every batch-runner session (2T6-D3)."""
    commits, problems = set(), []
    for sp in src.splits.values():
        for m in sp.run_meta:
            c = m.get("git_commit")
            if not c:
                problems.append(f"outputs/{sp.batch_dir}/run_meta.json entry without git_commit")
            commits.add(c)
            if m.get("git_dirty_paths"):
                problems.append(f"outputs/{sp.batch_dir}: uncommitted changes {m['git_dirty_paths']}")
            if m.get("allow_dirty"):
                problems.append(f"outputs/{sp.batch_dir}: session run with --allow-dirty")
    commits.discard(None)
    if len(commits) > 1:
        problems.append(f"{len(commits)} code versions: {sorted(c[:7] for c in commits)}")
    if problems:
        return Check("P3", "same code version", FAIL, "; ".join(problems))
    c = next(iter(commits), "")
    n = sum(len(sp.run_meta) for sp in src.splits.values())
    return Check("P3", "same code version", PASS, f"all {n} batch-runner sessions at commit {c[:7]}, clean tree")


def campaign_gate(text: str) -> str | None:
    m = re.search(r"Gate 2T\.6\s*→\s*2T\.7:\s*([A-Z-]+)", text)
    return m.group(1) if m else None


def check_campaign_gate(src: Sources) -> Check:
    """P4: the 2T.6 campaign report (physics directions, peak rule, reproducibility) said GO."""
    if not src.campaign_report:
        return Check("P4", "campaign gate 2T.6", FAIL, f"{CAMPAIGN_REPORT} missing")
    g = campaign_gate(src.campaign_report)
    if g != "GO":
        return Check("P4", "campaign gate 2T.6", FAIL, f"{CAMPAIGN_REPORT} gate is {g!r}, not GO")
    return Check("P4", "campaign gate 2T.6", PASS,
                 f"{CAMPAIGN_REPORT} GO (sha256 {src.file_hashes.get(CAMPAIGN_REPORT, '')[:12]}…); "
                 "physics directions (D), peak rule (K), reproducibility (S) are taken from it (2T7-D4)")


def check_completeness(src: Sources) -> Check:
    problems, parts = [], []
    for sp in src.splits.values():
        ids = sp.samples.run_id
        sset = set(ids)
        if ids.duplicated().any():
            problems.append(f"{sp.name}: duplicate run_id in samples")
        log = sp.run_log
        if log.run_id.duplicated().any():
            problems.append(f"{sp.name}: duplicate run_id in run_log ({_fmt_list(log.run_id[log.run_id.duplicated()])})")
        not_ok = log.loc[log.run_id.isin(sset) & (log.status != "ok"), "run_id"]
        if len(not_ok):
            problems.append(f"{sp.name}: {len(not_ok)} runs not ok ({_fmt_list(not_ok)})")
        no_log = sset - set(log.run_id)
        if no_log:
            problems.append(f"{sp.name}: {len(no_log)} runs never logged ({_fmt_list(sorted(no_log))})")
        res = sp.results.run_id
        if res.duplicated().any():
            problems.append(f"{sp.name}: duplicate run_id in results ({_fmt_list(res[res.duplicated()])})")
        missing = sset - set(res)
        extra = set(res) - sset
        if missing:
            problems.append(f"{sp.name}: {len(missing)} runs without results ({_fmt_list(sorted(missing))})")
        if extra:
            problems.append(f"{sp.name}: {len(extra)} results not in samples ({_fmt_list(sorted(extra))})")
        parts.append(f"{sp.name} {len(sset)}")
    if problems:
        return Check("C1", "completeness", FAIL, "; ".join(problems))
    return Check("C1", "completeness", PASS,
                 "every sampled run logged ok once and parsed once; no extra results (" + ", ".join(parts) + ")")


def check_schema(src: Sources, data: dict[str, pd.DataFrame]) -> Check:
    want = column_order(src.inputs)
    problems = []
    if "glazing_vt" in want:
        problems.append("glazing_vt is a model column (S2)")
    leaked = set(want) & (set(RESULT_COLUMNS) - {"run_id", "n_floors"})
    if leaked:
        problems.append(f"results diagnostics among model columns: {sorted(leaked)}")
    if len(set(want)) != len(want):
        problems.append("duplicate column names")
    for name, df in data.items():
        if list(df.columns) != want:
            problems.append(f"{name}: column order differs from the schema")
            continue
        if df.run_id.duplicated().any():
            problems.append(f"{name}: duplicate run_id")
        num = df[list(src.inputs) + CLIMATE_INPUTS + TARGET_NAMES].apply(pd.to_numeric, errors="coerce")
        bad = ~np.isfinite(num.to_numpy(dtype=float))
        if bad.any():
            cols = sorted({num.columns[j] for j in np.where(bad)[1]})
            problems.append(f"{name}: {int(bad.sum())} missing/non-finite values in {_fmt_list(cols)}")
        if df[ID_COLUMNS + META_COLUMNS].isna().any().any():
            problems.append(f"{name}: missing id/meta values (unknown climate_key?)")
    if problems:
        return Check("S1", "schema", FAIL, "; ".join(problems))
    n = len(want)
    return Check("S1", "schema", PASS,
                 f"{n} columns = {len(ID_COLUMNS)} id + {len(META_COLUMNS)} meta + {len(src.inputs)} design + "
                 f"{len(CLIMATE_INPUTS)} climate + {len(TARGET_NAMES)} targets; no glazing_vt, no diagnostics; "
                 "all values finite")


def check_split_isolation(src: Sources, data: dict[str, pd.DataFrame]) -> Check:
    problems, notes = [], []
    roles = dict(zip(src.climate.key, src.climate.role))
    for name, df in data.items():
        allowed = SPLIT_BATCHES[name]
        bad_batch = set(df.batch) - set(allowed)
        if bad_batch:
            problems.append(f"{name}: unexpected batch {sorted(bad_batch)}")
        for batch, role in allowed.items():
            ck = set(df.loc[df.batch == batch, "climate_key"])
            wrong = sorted(k for k in ck if roles.get(k) != role)
            if wrong:
                problems.append(f"{name}/{batch}: stations {wrong} are not '{role}' stations")
    if "training" in data and "holdout" in data:
        tr, ho = data["training"], data["holdout"]
        tr_designs = set(tr.design_id)
        hid = set(ho.loc[ho.batch == "holdout_id", "design_id"])
        both = set(ho.loc[ho.batch == "holdout_both", "design_id"])
        if hid & tr_designs:
            problems.append(f"holdout_id designs also in training: {_fmt_list(sorted(hid & tr_designs))}")
        if both & (tr_designs | hid):
            problems.append(f"holdout_both designs not new: {_fmt_list(sorted(both & (tr_designs | hid)))}")
        if set(tr.run_id) & set(ho.run_id):
            problems.append("run_id in both files")
        ood = set(ho.loc[ho.batch == "holdout_ood", "design_id"])
        anchors = set(tr.loc[tr.design_set == "anchor", "design_id"])
        if ood and not ood <= anchors:
            problems.append("holdout_ood designs are not the training anchors")
        elif ood:
            notes.append(f"holdout_ood reuses the {len(ood)} anchors by design - new stations, seen designs")
        if set(tr.climate_key) & set(src.holdout_climates):
            problems.append("held-out station rows in training")
    if problems:
        return Check("L1", "split isolation", FAIL, "; ".join(problems))
    return Check("L1", "split isolation", PASS,
                 "training = main at training stations only; holdout_id designs new, at training stations; "
                 "holdout_both designs new, at held-out stations; " + " ".join(notes))


def check_row_counts(data: dict[str, pd.DataFrame], expected: dict[str, int] = EXPECTED_ROWS) -> Check:
    got = {b: int(n) for df in data.values() for b, n in df.batch.value_counts().items()}
    if got != expected:
        return Check("N1", "rows per batch", FAIL, f"expected {expected}, got {got}")
    return Check("N1", "rows per batch", PASS, ", ".join(f"{b} {n}" for b, n in expected.items()))


def check_input_bounds(src: Sources, data: dict[str, pd.DataFrame]) -> Check:
    problems = []
    for name, df in data.items():
        for n in src.inputs:
            lo, hi = src.bounds[n]
            x = pd.to_numeric(df[n], errors="coerce")
            out = df.run_id[(x < lo) | (x > hi)]
            if len(out):
                problems.append(f"{name}.{n}: {len(out)} outside [{lo:g}, {hi:g}]")
            if n in src.integer_inputs and ((x % 1) != 0).any():
                problems.append(f"{name}.{n}: non-integer values")
    if problems:
        return Check("I1", "input bounds", FAIL, "; ".join(problems))
    return Check("I1", "input bounds", PASS,
                 f"all {len(src.inputs)} design inputs inside design_space.yaml bounds; integers integral")


def check_geometry(src: Sources, data: dict[str, pd.DataFrame]) -> Check:
    """The simulated building is the sampled building: n_floors, zones, conditioned area."""
    problems, worst = [], 0.0
    for name, df in data.items():
        r = src.splits[name].results.drop_duplicates("run_id").set_index("run_id")
        d = df.set_index("run_id")
        common = d.index.intersection(r.index)
        if len(common) == 0:
            continue
        nf_s, nf_r = d.loc[common, "n_floors"].astype(int), r.loc[common, "n_floors"].astype(int)
        if (nf_s != nf_r).any():
            problems.append(f"{name}: n_floors differs for {_fmt_list(common[nf_s != nf_r])}")
        if (r.loc[common, "n_zones"].astype(int) != 5 * nf_s).any():
            problems.append(f"{name}: n_zones != 5 x n_floors")
        expect = d.loc[common, "floor_area"].astype(float) * nf_s
        rel = (r.loc[common, "cond_area_m2"].astype(float) / expect - 1).abs()
        worst = max(worst, float(rel.max()))
        if (rel > AREA_TOL).any():
            problems.append(f"{name}: conditioned area != floor_area x n_floors for {_fmt_list(common[rel > AREA_TOL])}")
    if problems:
        return Check("G1", "geometry consistency", FAIL, "; ".join(problems))
    return Check("G1", "geometry consistency", PASS,
                 f"simulated n_floors = sampled; n_zones = 5 x n_floors; conditioned area = floor_area x n_floors "
                 f"(max deviation {worst * 100:.3f} %)")


def check_simulation_quality(src: Sources) -> Check:
    problems, accepted_used = [], []
    for sp in src.splits.values():
        e = sp.err_summary[sp.err_summary.run_id.isin(set(sp.samples.run_id))]
        missing = set(sp.samples.run_id) - set(e.run_id)
        if missing:
            problems.append(f"{sp.name}: {len(missing)} runs without err_summary")
        fatal = e["terminated_fatal"] if "terminated_fatal" in e.columns else 0
        bad = e[(e.clean != 1) | (e.reported_severe > 0) | (fatal != 0)]
        for rid in bad.run_id:
            (accepted_used if rid in src.accepted else problems).append(rid)
    if problems:
        return Check("Q1", "simulation quality", FAIL,
                     f"runs with severe/non-benign messages not in accepted_exceptions.csv: {_fmt_list(problems)}")
    n = sum(len(sp.samples) for sp in src.splits.values())
    txt = f"{n - len(accepted_used)}/{n} runs clean (only benign warnings)"
    if accepted_used:
        txt += f"; {len(accepted_used)} reviewed exceptions kept: {_fmt_list(accepted_used)}"
    return Check("Q1", "simulation quality", PASS, txt)


def check_targets_valid(data: dict[str, pd.DataFrame]) -> Check:
    problems = []
    for name, df in data.items():
        for t in TARGET_NAMES:
            x = pd.to_numeric(df[t], errors="coerce")
            if (x < 0).any():
                problems.append(f"{name}.{t}: {int((x < 0).sum())} negative")
            if t in POSITIVE_TARGETS and (x <= 0).any():
                problems.append(f"{name}.{t}: {int((x <= 0).sum())} not positive")
    if problems:
        return Check("T1", "targets valid", FAIL, "; ".join(problems))
    return Check("T1", "targets valid", PASS,
                 f"all {len(TARGET_NAMES)} targets >= 0; {', '.join(POSITIVE_TARGETS)} > 0 in every row")


def check_energy_balance(src: Sources) -> Check:
    """X1: the targets add up through the EnergyPlus meters (the join cannot have mixed rows)."""
    problems, worst = [], {"eui": 0.0, "cool": 0.0, "elec": 0.0}
    for sp in src.splits.values():
        r = sp.results
        need = {"eui_site_kwh_m2", "elec_kwh_m2", "sys_cool_kwh_m2", "sys_heat_kwh_m2",
                "cool_supply_total_kwh_m2", "lights_kwh_m2", "equip_kwh_m2"}
        if not need <= set(r.columns):
            problems.append(f"{sp.name}: results lack {sorted(need - set(r.columns))}")
            continue
        parts = {
            "eui": ((r.eui_site_kwh_m2 - (r.elec_kwh_m2 + r.sys_cool_kwh_m2 + r.sys_heat_kwh_m2)).abs()
                    / r.eui_site_kwh_m2.abs().clip(lower=1.0), EUI_TOL),
            "cool": ((r.cool_supply_total_kwh_m2 - r.sys_cool_kwh_m2).abs()
                     / r.sys_cool_kwh_m2.abs().clip(lower=1.0), COOL_TOL),
            "elec": ((r.elec_kwh_m2 - r.lights_kwh_m2 - r.equip_kwh_m2).abs()
                     / r.elec_kwh_m2.abs().clip(lower=1.0), ELEC_TOL),
        }
        for k, (rel, tol) in parts.items():
            worst[k] = max(worst[k], float(rel.max()))
            bad = r.run_id[rel > tol]
            if len(bad):
                problems.append(f"{sp.name}: {k} balance off by > {tol:.1%} for {len(bad)} runs ({_fmt_list(bad)})")
    if problems:
        return Check("X1", "energy balance", FAIL, "; ".join(problems))
    return Check("X1", "energy balance", PASS,
                 "EUI = electricity + district cooling + district heating (max {:.3%}); total cooling = district "
                 "cooling meter (max {:.3%}); electricity = lights + equipment (max {:.3%})".format(
                     worst["eui"], worst["cool"], worst["elec"]))


def check_physics(src: Sources, data: dict[str, pd.DataFrame]) -> Check:
    """T2: station-level sense checks on the training set (WARN: they test physics, not plumbing)."""
    df = data.get("training")
    if df is None or df.empty:
        return Check("T2", "station physics", INFO, "no training data")
    med = df.groupby("climate_key").agg(cool=(COOL, "median"), load=(LOAD_INDEX, "first"))
    problems, facts = [], []
    rho = float(med.cool.rank().corr(med.load.rank())) if len(med) > 2 else float("nan")
    facts.append(f"Spearman(station median total cooling, {LOAD_INDEX}) = {rho:.2f}")
    if not rho >= LOAD_RHO_MIN:
        problems.append(f"station cooling does not follow {LOAD_INDEX} (rho {rho:.2f} < {LOAD_RHO_MIN})")
    low = med.cool.idxmin()
    facts.append(f"lowest median cooling {low} ({med.cool.min():.1f}); highest {med.cool.idxmax()} "
                 f"({med.cool.max():.1f}) kWh/m²·yr")
    if COLDEST in med.index and low != COLDEST:
        problems.append(f"lowest median cooling is {low}, not {COLDEST}")
    heat = pd.concat([src.splits[n].results[["run_id", "sys_heat_kwh_m2"]] for n in data if n in src.splits]) \
        if all("sys_heat_kwh_m2" in src.splits[n].results.columns for n in data) else None
    if heat is not None and len(heat):
        hmax = float(heat.sys_heat_kwh_m2.max())
        facts.append(f"largest diagnostic heating {hmax:.2f} kWh/m²")
        if hmax > HEATING_MAX:
            problems.append(f"diagnostic heating up to {hmax:.2f} kWh/m² (> {HEATING_MAX}; 2T3-D3 assumes ~0)")
    if problems:
        return Check("T2", "station physics", WARN, "; ".join(problems) + ". " + "; ".join(facts))
    return Check("T2", "station physics", PASS, "; ".join(facts))


def check_eui_range(data: dict[str, pd.DataFrame]) -> Check:
    parts = []
    for name, df in data.items():
        x = df[EUI].astype(float)
        parts.append(f"{name}: {x.min():.1f}–{x.max():.1f} (median {x.median():.1f})")
    return Check("T3", "EUI range", INFO,
                 "; ".join(parts) + " kWh/m²·yr. Ideal-loads site EUI (district cooling as delivered thermal "
                 "energy, no chiller efficiency) - not directly comparable to metered office EUI")


def check_outliers(diag: pd.DataFrame) -> Check:
    flagged = diag[diag.outlier_targets != ""]
    band = diag[diag.band_exception != ""]
    extra = f"; {len(band)} runs inside the documented band exception {sorted(set(band.band_exception))}: " \
            f"{_fmt_list(band.run_id)}" if len(band) else ""
    if flagged.empty:
        return Check("T4", f"outliers > {OUTLIER_SIGMA:g} sigma", INFO, "none" + extra)
    counts = pd.Series([t for s in flagged.outlier_targets for t in s.split(";")]).value_counts()
    return Check("T4", f"outliers > {OUTLIER_SIGMA:g} sigma", INFO,
                 f"{len(flagged)} runs flagged, kept (DS4); by target: "
                 + ", ".join(f"{k} {v}" for k, v in counts.items()) + " - see dataset_diagnostics.csv" + extra)


def gate(checks: list[Check]) -> str:
    statuses = {c.status for c in checks}
    return "NO-GO" if FAIL in statuses else "REVIEW" if WARN in statuses else "GO"


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

@dataclass
class Build:
    data: dict[str, pd.DataFrame]
    diagnostics: pd.DataFrame
    checks: list[Check]
    gate: str


def build(src: Sources, expected_rows: dict[str, int] | None = EXPECTED_ROWS) -> Build:
    data = {name: join_split(sp.samples, sp.results, src.climate, src.inputs) for name, sp in src.splits.items()}
    diag = pd.concat([diagnostics_frame(src.splits[n], d, src.accepted, src.bands, src.band_exceptions)
                      for n, d in data.items()], ignore_index=True)
    checks = [check_provenance(src), check_operation(src), check_code_version(src), check_campaign_gate(src),
              check_completeness(src), check_schema(src, data), check_split_isolation(src, data)]
    if expected_rows is not None:
        checks.append(check_row_counts(data, expected_rows))
    checks += [check_input_bounds(src, data), check_geometry(src, data), check_simulation_quality(src),
               check_targets_valid(data), check_energy_balance(src), check_physics(src, data),
               check_eui_range(data), check_outliers(diag)]
    return Build(data=data, diagnostics=diag, checks=checks, gate=gate(checks))


def _write_csv(df: pd.DataFrame, path: Path) -> str:
    path.write_text(df.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    return sha256_file(path)


def roles(inputs: list[str]) -> dict:
    return {"id": ID_COLUMNS, "meta": META_COLUMNS, "design_inputs": list(inputs),
            "climate_inputs": CLIMATE_INPUTS, "inputs": list(inputs) + CLIMATE_INPUTS,
            "targets": TARGET_NAMES, "primary_targets": PRIMARY_TARGETS, "secondary_targets": SECONDARY_TARGETS,
            "group": GROUP_COLUMN, "all": column_order(inputs)}


def station_order(climate: pd.DataFrame) -> list[str]:
    """Stations hottest first (AC-hour degree-hours above 25 °C, descending) - the order of every table."""
    return list(climate.sort_values(WARMTH_INDEX, ascending=False).key)


def manifest_dict(src: Sources, b: Build, outputs: dict[str, dict]) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "study": 2,
        "generated_by": "dataset/assemble.py",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate": b.gate,
        "columns": roles(src.inputs),
        "target_roles": {t: TARGET_ROLES[t] for t in TARGET_NAMES},
        "units": {**{n: src.input_units[n] for n in src.inputs}, **CLIMATE_UNITS, **TARGET_UNITS},
        "target_sources": {k: f"outputs/<batch>/results.csv:{v}" for k, v in TARGETS.items()},
        "splits": {name: {"rows": len(df),
                          "by_batch": df.batch.value_counts().sort_index().to_dict(),
                          "by_design_set": df.design_set.value_counts().sort_index().to_dict(),
                          "stations": sorted(df.climate_key.unique()),
                          "n_designs": int(df.design_id.nunique())} for name, df in b.data.items()},
        "files": outputs,
        "operation_sha256": src.operation_sha,
        "climate_indices": {"module": "climate/ac_indices.py", "decision": "3T2-D1..D3",
                            "room_rh": AC.RH_ROOM, "inputs": CLIMATE_INPUTS,
                            "stations": {r.key: {"role": r.role, **{c: float(getattr(r, c)) for c in CLIMATE_INPUTS}}
                                         for r in src.climate.itertuples()}},
        "sources_sha256": src.file_hashes,
        "checks": [c.__dict__ for c in b.checks],
        "notes": {
            "cv": "split and cross-validate by design_id (GroupKFold): the 100 anchors appear at all 10 training "
                  "stations",
            "holdout": "three batches, scored separately in 3T.7: holdout_id (new designs, training stations), "
                       "holdout_ood (training anchors at the held-out stations), holdout_both (new designs at the "
                       "held-out stations). Select with load_dataset('holdout', batch=...)",
            "climate_inputs": "4 AC-hour indices (3T2-D3, schema 3) from climate/ac_indices.py: summed over "
                              "the AC hours of config/operation.yaml (2,586.5 h in 2026) against room air at "
                              f"the cooling set-point and {AC.RH_ROOM:.0%} RH; recomputed from the EPW files "
                              "at every assembly",
            "meta": "eebc_zone and ashrae_zone are metadata only, never model inputs",
            "heating": "diagnostic only (2T3-D3): sys_heat_kwh_m2 etc. in dataset_diagnostics.csv",
            "glazing_vt": "not a sampled input; visible transmittance = vt_shgc_ratio x glazing_shgc (capped)",
        },
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
    }


def report_md(src: Sources, b: Build) -> str:
    L = ["# Phase 2T.7 — Data Quality Report (Study 2)", "",
         f"Generated by `dataset/assemble.py` · {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · "
         f"**Part A gate (assembly): {b.gate}** · rules: `claude/Phase2T.7_Execution_Plan.md` §3", "",
         "## Checks", "", "| ID | Check | Status | Detail |", "|---|---|---|---|"]
    L += [f"| {c.id} | {c.name} | {c.status} | {c.detail} |" for c in b.checks]
    order = station_order(src.climate)
    L += ["", f"## Rows per station (stations hottest first, by {WARMTH_INDEX})", ""]
    frames = []
    for name, df in b.data.items():
        t = df.groupby(["climate_key", "batch", "design_set"]).size().rename("rows").reset_index()
        frames.append(t)
    counts = pd.concat(frames)
    pv = counts.pivot_table(index="climate_key", columns=["batch", "design_set"], values="rows",
                            fill_value=0, aggfunc="sum")
    pv = pv.reindex([k for k in order if k in pv.index])
    hdr = ["station"] + [f"{bt}/{ds}" for bt, ds in pv.columns] + ["total"]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for k, row in pv.iterrows():
        L.append(f"| {k} | " + " | ".join(str(int(v)) for v in row) + f" | {int(row.sum())} |")
    L.append("| **total** | " + " | ".join(str(int(v)) for v in pv.sum()) + f" | {int(pv.values.sum())} |")
    for name, df in b.data.items():
        L += ["", f"## Target summary — {name} (median [min – max] per station)", "",
              "| station | " + " | ".join(SUMMARY_TARGETS) + " |", "|" + "---|" * (len(SUMMARY_TARGETS) + 1)]
        g = dict(tuple(df.groupby("climate_key")))
        for k in [k for k in order if k in g]:
            cells = [f"{g[k][t].median():.1f} [{g[k][t].min():.1f} – {g[k][t].max():.1f}]" for t in SUMMARY_TARGETS]
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Column dictionary", "", "| # | column | role | unit |", "|---|---|---|---|"]
    r = roles(src.inputs)
    role_of = {**{c: "id" for c in r["id"]}, **{c: "meta (not an input)" for c in r["meta"]},
               **{c: "design input" for c in r["design_inputs"]},
               **{c: "climate input" for c in r["climate_inputs"]},
               **{c: f"target ({TARGET_ROLES[c]})" for c in r["targets"]}}
    units = {**src.input_units, **CLIMATE_UNITS, **TARGET_UNITS}
    for i, c in enumerate(r["all"], 1):
        L.append(f"| {i} | `{c}` | {role_of[c]} | {units.get(c, '')} |")
    L += ["", "Diagnostics (non-target results columns incl. heating, unmet hours and peak times; EnergyPlus "
          "message counts; parser warnings; code version; accepted and band exceptions; outlier flags) are in "
          "`dataset_diagnostics.csv`, keyed by `run_id`.", ""]
    return "\n".join(L)


def write_outputs(src: Sources, b: Build, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, df in b.data.items():
        fname = SPLITS[name][2]
        files[name] = {"path": fname, "rows": len(df), "sha256": _write_csv(df, out_dir / fname)}
    files["diagnostics"] = {"path": DIAGNOSTICS_NAME, "rows": len(b.diagnostics),
                            "sha256": _write_csv(b.diagnostics, out_dir / DIAGNOSTICS_NAME)}
    (out_dir / REPORT_NAME).write_text(report_md(src, b), encoding="utf-8")
    manifest = manifest_dict(src, b, files)
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Consumer interface (Phase 3T)
# ---------------------------------------------------------------------------

def load_dataset(split: str = "training", out_dir: str | Path = OUT_DIR, verify: bool = True,
                 batch: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Load dataset_<split>.csv; returns (frame, column roles).

    roles: id, meta, design_inputs (23), climate_inputs (4), inputs (27), targets (9),
    primary_targets (3), secondary_targets (6), group ('design_id'), all.
    batch: for the holdout, one of 'holdout_id', 'holdout_ood', 'holdout_both' (2T7-D2).
    With verify=True the file must match the sha256 and column order in dataset_manifest.json, so a
    stale or hand-edited file can never be trained on silently.
        df, cols = load_dataset("training")
        X, y, groups = df[cols["inputs"]], df[cols["primary_targets"]], df[cols["group"]]
    """
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if split not in manifest["files"]:
        raise AssemblyError(f"unknown split {split!r}; have {sorted(manifest['files'])}")
    entry = manifest["files"][split]
    path = out_dir / entry["path"]
    if verify and sha256_file(path) != entry["sha256"]:
        raise AssemblyError(f"{path.name} does not match dataset_manifest.json - rebuild with dataset/assemble.py")
    df = pd.read_csv(path, dtype={c: str for c in ID_COLUMNS + META_COLUMNS})
    if split != "diagnostics" and list(df.columns) != manifest["columns"]["all"]:
        raise AssemblyError(f"{path.name}: columns differ from the manifest")
    if batch is not None:
        have = set(df.batch)
        if batch not in have:
            raise AssemblyError(f"batch {batch!r} not in {path.name}; have {sorted(have)}")
        df = df[df.batch == batch].reset_index(drop=True)
    return df, manifest["columns"]


def verify(out_dir: Path = OUT_DIR) -> int:
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    ok = True
    for name, e in manifest["files"].items():
        good = sha256_file(out_dir / e["path"]) == e["sha256"]
        ok &= good
        print(f"  {'OK ' if good else 'BAD'}  {e['path']}  ({e['rows']} rows)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check", action="store_true", help="run checks only; write nothing")
    ap.add_argument("--verify", action="store_true", help="re-hash written files against the manifest")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    if a.verify:
        return verify(a.out)
    src = load_sources()
    b = build(src)
    for c in b.checks:
        print(f"  {c.status:5} {c.id:3} {c.name:27} {c.detail}")
    for name, df in b.data.items():
        print(f"  {name}: {len(df)} rows x {df.shape[1]} columns")
    print(f"GATE 2T.7 Part A (assembly): {b.gate}")
    if a.check:
        return 0 if b.gate != "NO-GO" else 1
    if b.gate == "NO-GO":
        print("Nothing written (NO-GO).")
        return 1
    m = write_outputs(src, b, a.out)
    print(f"Wrote {a.out}/: " + ", ".join(f"{v['path']} ({v['rows']})" for v in m["files"].values())
          + f", {REPORT_NAME}, {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
