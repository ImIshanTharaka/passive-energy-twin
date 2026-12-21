"""
final_test.py - Phase 3T.7: the final holdout test (gates S3, S4, S7) - scored ONCE.

Plan: claude/Phase3T.7_Execution_Plan.md (decisions 3T7-D1..D7, approved by Ishan 21 Dec 2026). Every setting is
read from config.yaml block `final_test_3t7` (appended 21 Dec 2026, before any 3T.7 run); the pass marks come
from block `gate` (fixed 11 Dec 2026). Study 1 version at tag study1-final.

In plain words
    The two deployed models saved in 3T.6 (neural network: cooling, EUI, lighting; XGBoost: peak cooling) predict
    the 560 sealed holdout runs once. Nothing is refitted, re-tuned or re-calibrated. Three exam parts:
        holdout_id    200 new designs at the 10 training stations         -> S3 (FAIL-level), S7 (WARN)
        holdout_ood   300 = the 100 anchor designs at 3 new stations       -> S4 (WARN), new-site ranges
        holdout_both  60 new designs at the 3 new stations (the tool's real use)
    S4 is judged per held-out station (Badulla, Kurunegala, Mannar; 120 rows each). The Badulla rule (3T5-D7) is
    applied by the code. Speed (S8) is measured by timing.py, which never reads the holdout.

    ./venv/bin/python surrogate/final_test.py --stage score --dev        # code check: training rows pose as holdout
    ./venv/bin/python surrogate/final_test.py --stage score --confirm    # THE run: once only
    ./venv/bin/python surrogate/final_test.py --stage figures [--dev]
    ./venv/bin/python surrogate/final_test.py --stage report [--dev]     # gate table S0-S8 + Phase 4 decision

Write-once (3T7-D1): `score --confirm` refuses unless the git tree is clean under surrogate/ and simulation/, no
RUN_STARTED or result file exists in outputs/final_test/, the model manifest and the range file match the hashes
in config.yaml, and the models load (each file checked against manifest.json). RUN_STARTED is written BEFORE the
holdout is read and no code removes it: after a crash past that point the holdout has been seen, and any re-run
is a deliberate, recorded decision (move the folder to _archive/ by hand and record why in the plan). Result
files are made read-only.

Dev (`--dev`): 20 training designs per station pose as holdout_id; Kandy, Colombo and Jaffna pose as the 3 new
stations (100 + 20 rows each). The models were fitted on these rows, so the numbers are optimistic and are never
results; output goes to outputs/final_test_dev/ (overwritten freely).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import explain as X
from surrogate import features as FE
from surrogate import metrics as M
from surrogate import uncertainty as U
from surrogate.config import CONFIG, CONFIG_PATH, DATASET_SHA256, PRIMARY_TARGETS
from surrogate.paths import OUT, PROJECT_ROOT

# ── settings: config.yaml block final_test_3t7 (appended 21 Dec 2026, before any 3T.7 run) ───────────

CFG = CONFIG["final_test_3t7"]
GATE = CONFIG["gate"]
_W, _IN, _H = CFG["write_once"], CFG["inputs"], CFG["holdout"]
_S3, _S4, _S7, _BR, _DEV = CFG["s3"], CFG["s4"], CFG["s7"], CFG["badulla_rule"], CFG["dev"]

TARGETS: list[str] = list(CFG["targets"])
JUDGED_PRIMARY: list[str] = [t for t in PRIMARY_TARGETS if t in TARGETS]
BATCHES: dict[str, dict] = {k: dict(v) for k, v in _H["batches"].items()}
BATCH_ORDER = ("holdout_id", "holdout_ood", "holdout_both")
HELD_OUT: list[str] = list(_H["held_out_stations"])
NEW_SITE_BATCHES: list[str] = list(_S4["batches"])
LOCK, RESULT = _W["lock_file"], _W["result_file"]
S3_SKILL_MIN = float(GATE["S3"]["design_skill_min"])
S3_MAX_DROP = float(GATE["S3"]["pooled_r2_max_drop"])
S3_FLAG: dict[str, float] = {t: float(v) for t, v in _S3["flag_targets"].items()}
S4_MAPE = {"cooling_eui": float(GATE["S4"]["cooling_eui_mape_max_pct"]), "peak": float(GATE["S4"]["peak_mape_max_pct"])}
S4_MAPE_MAX: dict[str, float] = {t: S4_MAPE[k] for t, k in _S4["mape_targets"].items()}
S4_RHO_MIN = float(GATE["S4"]["spearman_min"])
S7_BAND = (float(GATE["S7"]["coverage_min"]), float(GATE["S7"]["coverage_max"]))
SHORT = U.SHORT
UNIT = U.UNIT
BATCH_LABEL = {"holdout_id": "new designs, known stations", "holdout_ood": "known designs, new stations",
               "holdout_both": "new designs, new stations"}

if sorted(TARGETS) != sorted(X.TARGETS) or sorted(TARGETS) != sorted(U.TARGETS):
    raise RuntimeError("final_test_3t7.targets must equal the deployed set of 3T.5/3T.6")
if tuple(BATCHES) != BATCH_ORDER:
    raise RuntimeError(f"holdout batches {tuple(BATCHES)} differ from {BATCH_ORDER}")
if _S4["judged"] != "per_station" or _S4["spearman_targets"] != "primary" or _S7["targets"] != "all_deployed":
    raise RuntimeError("final_test_3t7: unsupported s4/s7 setting")
if sorted(S4_MAPE_MAX) != sorted(JUDGED_PRIMARY) or _S3["judged_targets"] != "primary":
    raise RuntimeError("final_test_3t7: S3/S4 must judge the 3 primary targets")


class FinalTestRefused(RuntimeError):
    """The write-once rules (3T7-D1) do not allow this run."""


# ── paths, hashes, bookkeeping ──────────────────────────────────────────────────────────────────

def out_dir(dev: bool) -> Path:
    return OUT / ("final_test_dev" if dev else "final_test")


def sha256(path: Path) -> str:
    return X.sha256(Path(path))


def md5_text(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _clean(o):
    """JSON-safe copy (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_clean(obj), indent=2, default=_json_default), encoding="utf-8")


def git_state(paths=tuple(_W["clean_tree_paths"])) -> dict:
    """Commit and modified tracked files under `paths` (None values if git is unavailable)."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout
    try:
        commit = run("rev-parse", "HEAD").strip()
        dirty = [ln[3:] for ln in run("status", "--porcelain", "--untracked-files=no", "--", *paths).splitlines()
                 if ln.strip()]
        return {"commit": commit, "modified_tracked": dirty}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": None, "modified_tracked": None, "error": str(e)}


def check_write_once(d: Path, git: dict) -> None:
    """3T7-D1 preconditions for the official run (pure apart from the folder listing)."""
    if (d / RESULT).exists():
        raise FinalTestRefused(f"{d / RESULT} exists: the holdout has been scored. It is scored once only.")
    if (d / LOCK).exists():
        raise FinalTestRefused(f"{d / LOCK} exists: an earlier run started (the holdout may have been read). "
                               "A re-run is a deliberate decision: move the folder to _archive/ by hand and "
                               "record why in claude/Phase3T.7_Execution_Plan.md.")
    if git.get("commit") is None:
        raise FinalTestRefused(f"git state unknown ({git.get('error')}): the run must be tied to a commit")
    if git["modified_tracked"]:
        raise FinalTestRefused("commit first - modified tracked files: " + ", ".join(git["modified_tracked"][:8]))


def write_lock(d: Path, info: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    fd = os.open(d / LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(_clean(info), fh, indent=2, default=_json_default)


def make_read_only(d: Path) -> None:
    for p in d.iterdir():
        if p.is_file():
            p.chmod(0o444)


def environment() -> dict:
    import sklearn
    import xgboost
    from surrogate.mlp import _torch
    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "torch": _torch().__version__}


# ── inputs: models, ranges, domain, CV reference (all from training files) ─────────────────────────

def models_dir() -> Path:
    return PROJECT_ROOT / _IN["models_dir"]


def ranges_path() -> Path:
    return PROJECT_ROOT / _IN["ranges"]["file"]


def check_input_hashes() -> dict:
    """The 3T.6 model manifest and the 3T.5 range file must be the ones named in config.yaml."""
    man, rng = models_dir() / "manifest.json", ranges_path()
    got = {"models_manifest": sha256(man), "ranges": sha256(rng)}
    want = {"models_manifest": _IN["models_manifest_sha256"], "ranges": _IN["ranges"]["sha256"]}
    bad = [k for k in got if got[k] != want[k]]
    if bad:
        raise FinalTestRefused(f"{', '.join(bad)} differ from config.yaml final_test_3t7.inputs "
                               "(changed after the plan was fixed?)")
    return got


def load_ranges() -> U.DeployedRanges:
    R = U.DeployedRanges.load(ranges_path())
    if sorted(R.models) != sorted(TARGETS) or any(sorted(v) != ["new_site", "standard"] for v in R.models.values()):
        raise AssertionError("quantiles.json does not hold standard + new_site ranges for the 4 deployed targets")
    return R


def predict(fm: X.FinalModels, raw: pd.DataFrame) -> pd.DataFrame:
    """4 deployed targets for raw rows (climate_key optional + the 27 inputs); features engineered once per chunk
    and shared by both models (= FinalModels.predict, checked in test_final_test). Index kept."""
    parts = []
    for i in range(0, len(raw), X.CHUNK):
        Xm = X.model_matrix(raw.iloc[i:i + X.CHUNK])
        parts.append(pd.concat([fm._predict_chunk(n, Xm) for n in X.OBJECTS], axis=1))
    out = pd.concat(parts, ignore_index=True)[TARGETS] if parts else pd.DataFrame(columns=TARGETS)
    out.index = raw.index
    return out


class ToolPath:
    """What the web tool and the optimiser run for a design (3T7-D6): domain check -> features -> both models ->
    90 % ranges. Returns (predictions, ranges, domain flags)."""

    def __init__(self, fm: X.FinalModels, dom: U.DomainChecker, R: U.DeployedRanges):
        self.fm, self.dom, self.R = fm, dom, R

    def __call__(self, raw: pd.DataFrame):
        flags = self.dom.check(raw[FE.DESIGN_INPUTS], raw[FE.CLIMATE_INPUTS])
        pred = predict(self.fm, raw)
        return pred, self.R.ranges(pred, flags["range_type"]), flags


def cv_long() -> pd.DataFrame:
    """Grouped out-of-fold predictions of the deployed models (3T.3 / 3T.5 files), 4 targets, long form."""
    return pd.concat([U.errors_frame(t, "grouped", dev=False).assign(target=t) for t in TARGETS], ignore_index=True)


def loco_long() -> pd.DataFrame:
    return pd.concat([U.errors_frame(t, "loco", dev=False).assign(target=t) for t in TARGETS], ignore_index=True)


def site_metrics(g: pd.DataFrame) -> dict:
    y, yh = g["y"].to_numpy(float), g["yhat"].to_numpy(float)
    reg = M.regression_metrics(y, yh)
    return {"n": int(len(g)), "mean_y": float(y.mean()), "bias_pct": M.bias_pct(y, yh), "mape_pct": M.mape_pct(y, yh),
            "mae": reg["mae"], "rmse": reg["rmse"], "r2": reg["r2"], "spearman": M.spearman(y, yh),
            "top_hit": M.top_hit_rate(y, yh)}


def per_station(lf: pd.DataFrame, by=("target", "climate_key")) -> pd.DataFrame:
    rows = []
    for key, g in lf.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key), **site_metrics(g))
        if "covered" in g.columns:
            r["coverage"] = float(g["covered"].mean())
            r["range_type"] = ",".join(sorted(set(g["range_type"])))
        rows.append(r)
    return pd.DataFrame(rows)


def cv_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per target, LOCO per training station) of the deployed models - same metric code as the holdout."""
    summ, _ = M.summarise(cv_long())
    loco = per_station(loco_long())
    loco["subset"] = loco["climate_key"].map(M.loco_subset)
    return summ.set_index("target"), loco


def preflight(log=print) -> dict:
    """Everything that does not need the holdout, done BEFORE the lock (official) - any failure here leaves the
    holdout unread."""
    hashes = check_input_hashes()
    fm = X.FinalModels.load(models_dir())            # each model file checked against manifest.json
    R = load_ranges()
    dom = U.DomainChecker.from_training()
    cv_summary, loco = cv_reference()
    log(f"preflight: models {', '.join(X.OBJECTS)} loaded (hashes ok); ranges {hashes['ranges'][:12]}…; "
        f"CV reference {len(cv_summary)} targets; LOCO reference {loco['climate_key'].nunique()} stations")
    return {"fm": fm, "R": R, "dom": dom, "cv_summary": cv_summary, "loco": loco, "hashes": hashes}


# ── holdout data ────────────────────────────────────────────────────────────────────────────────

def load_holdout() -> tuple[pd.DataFrame, str]:
    """The 560 holdout rows via the verified 2T.7 loader. Called only by the confirmed official run, after the lock."""
    from eda import eda_lib as L
    df, _, sha = L.load_split("holdout")
    if sha != DATASET_SHA256["holdout"]:
        raise RuntimeError(f"holdout sha256 {sha[:12]}… differs from config.yaml dataset_revision")
    return df, sha


def split_batches(df: pd.DataFrame, held_out: list[str], training_stations: list[str]) -> dict[str, pd.DataFrame]:
    """{batch: rows} with the counts the protocol fixes (2T.4 design, config final_test_3t7.holdout)."""
    out = {}
    have = set(df["batch"].astype(str))
    if have != set(BATCH_ORDER):
        raise AssertionError(f"holdout batches {sorted(have)}")
    for b, spec in BATCHES.items():
        g = df[df["batch"].astype(str) == b].reset_index(drop=True)
        stations = training_stations if spec["stations"] == "training" else held_out
        per = g.groupby("climate_key").size()
        if len(g) != int(spec["rows"]) or set(per.index.astype(str)) != set(stations) \
                or (per != int(spec["per_station"])).any():
            raise AssertionError(f"{b}: {len(g)} rows, per station {per.to_dict()}")
        if g.groupby("climate_key")["design_id"].apply(lambda s: s.duplicated().any()).any():
            raise AssertionError(f"{b}: a design appears twice at one station")
        out[b] = g
    if set(out["holdout_both"]["design_id"]) & set(out["holdout_ood"]["design_id"]):
        raise AssertionError("holdout_both shares designs with holdout_ood")
    return out


def dev_batches(log=print) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Training rows posing as the 3 batches (code check only)."""
    from surrogate import cv
    df, _ = cv.load_training()
    rng = np.random.default_rng(int(_DEV["seed"]))
    pose = list(_DEV["pose_new_sites"])
    parts = []
    for c, g in df.groupby("climate_key"):
        idx = rng.choice(g.index.to_numpy(), int(BATCHES["holdout_id"]["per_station"]), replace=False)
        parts.append(df.loc[np.sort(idx)])
    hid = pd.concat(parts).assign(batch="holdout_id")
    ood, both = [], []
    n_ood, n_both = int(BATCHES["holdout_ood"]["per_station"]), int(BATCHES["holdout_both"]["per_station"])
    for c in pose:
        idx = rng.permutation(df.index[df["climate_key"] == c].to_numpy())
        ood.append(df.loc[np.sort(idx[:n_ood])])
        both.append(df.loc[np.sort(idx[n_ood:n_ood + n_both])])
    out = {"holdout_id": hid.reset_index(drop=True),
           "holdout_ood": pd.concat(ood).assign(batch="holdout_ood").reset_index(drop=True),
           "holdout_both": pd.concat(both).assign(batch="holdout_both").reset_index(drop=True)}
    log(f"  DEV: training rows pose as the holdout - {', '.join(f'{b} {len(g)}' for b, g in out.items())}; "
        f"{', '.join(pose)} pose as the new stations")
    return out, pose


# ── scoring ─────────────────────────────────────────────────────────────────────────────────────

def long_frame(rows: pd.DataFrame, pred: pd.DataFrame, rng: pd.DataFrame, batch: str, range_type: str) -> pd.DataFrame:
    parts = []
    for t in TARGETS:
        y = rows[t].to_numpy(float)
        lo, hi = rng[f"{t}_lo"].to_numpy(float), rng[f"{t}_hi"].to_numpy(float)
        parts.append(pd.DataFrame({"run_id": rows["run_id"].to_numpy(), "design_id": rows["design_id"].astype(str).to_numpy(),
                                   "climate_key": rows["climate_key"].astype(str).to_numpy(), "batch": batch,
                                   "target": t, "y": y, "yhat": pred[t].to_numpy(float), "range_type": range_type,
                                   "lo": lo, "hi": hi, "covered": (y >= lo) & (y <= hi)}))
    return pd.concat(parts, ignore_index=True)


def score_batches(fm: X.FinalModels, R: U.DeployedRanges, dom: U.DomainChecker,
                  batches: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long predictions with ranges, domain table). Range type per batch is fixed by the plan (3T7-D5)."""
    lfs, doms = [], []
    for b, rows in batches.items():
        raw = rows[["climate_key", *FE.RAW_INPUTS]]
        pred = predict(fm, raw)
        rt = BATCHES[b]["range_type"]
        lfs.append(long_frame(rows, pred, R.ranges(pred, rt), b, rt))
        flags = dom.check(rows[FE.DESIGN_INPUTS], rows[FE.CLIMATE_INPUTS])
        doms.append(flags.assign(batch=b, climate_key=rows["climate_key"].astype(str).to_numpy(),
                                 run_id=rows["run_id"].to_numpy(), expected_level=BATCHES[b]["domain"]))
    return pd.concat(lfs, ignore_index=True), pd.concat(doms, ignore_index=True)


def domain_summary(dt: pd.DataFrame) -> pd.DataFrame:
    g = dt.groupby(["batch", "climate_key", "expected_level", "climate_level"], sort=False)
    out = g.agg(n=("run_id", "size"), designs_outside=("design_in_domain", lambda s: int((~s).sum()))).reset_index()
    out["as_expected"] = out["climate_level"] == out["expected_level"]
    return out


def batch_summary(lf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b, g in lf.groupby("batch", sort=False):
        summ, _ = M.summarise(g[["run_id", "climate_key", "target", "y", "yhat"]])
        cov = g.groupby("target")["covered"].mean()
        s = summ.set_index("target")
        for t in TARGETS:
            gt = g[g.target == t]
            rows.append({"batch": b, "target": t, "n": int(len(gt)), "design_skill": float(s.at[t, "design_skill"]),
                         "r2": float(s.at[t, "r2"]), "mae": float(s.at[t, "mae"]), "rmse": float(s.at[t, "rmse"]),
                         "bias_pct": M.bias_pct(gt["y"], gt["yhat"]), "mape_pct": M.mape_pct(gt["y"], gt["yhat"]),
                         "spearman_median": float(s.at[t, "spearman_median"]), "coverage": float(cov[t]),
                         "range_type": BATCHES[b]["range_type"]})
    return pd.DataFrame(rows)


def evaluate_s3(lf: pd.DataFrame, cv_summary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """3T7-D3: holdout_id vs grouped CV of the same models. FAIL-level on the primary targets; lighting flag only."""
    g = lf[lf.batch == _S3["batch"]]
    summ, _ = M.summarise(g[["run_id", "climate_key", "target", "y", "yhat"]])
    s = summ.set_index("target")
    rows = []
    for t in TARGETS:
        skill, r2 = float(s.at[t, "design_skill"]), float(s.at[t, "r2"])
        cv_skill, cv_r2 = float(cv_summary.at[t, "design_skill"]), float(cv_summary.at[t, "r2"])
        drop = cv_r2 - r2
        if t in JUDGED_PRIMARY:
            ok = skill >= S3_SKILL_MIN and drop <= S3_MAX_DROP
            role, mark = "judged", f"skill ≥ {S3_SKILL_MIN} and R² drop ≤ {S3_MAX_DROP}"
        else:
            ok = skill >= S3_FLAG[t]
            role, mark = "flag", f"skill ≥ {S3_FLAG[t]}"
        rows.append({"target": t, "role": role, "holdout_design_skill": skill, "cv_design_skill": cv_skill,
                     "skill_change": skill - cv_skill, "holdout_r2": r2, "cv_r2": cv_r2, "r2_drop": drop,
                     "within_r2_min": float(s.at[t, "within_r2_min"]), "worst_station": s.at[t, "worst_station"],
                     "mark": mark, "ok": bool(ok)})
    tab = pd.DataFrame(rows)
    judged = tab[tab.role == "judged"]
    status = "PASS" if judged["ok"].all() else "FAIL"
    flags = tab[(tab.role == "flag") & ~tab.ok]["target"].tolist()
    return tab, {"status": status, "severity": GATE["S3"]["severity"], "failed": judged[~judged.ok]["target"].tolist(),
                 "flags": flags}


def evaluate_s4(lf: pd.DataFrame, held_out: list[str]) -> tuple[pd.DataFrame, dict]:
    """3T7-D4: each held-out station on its 120 rows (holdout_ood + holdout_both)."""
    g = lf[lf.batch.isin(NEW_SITE_BATCHES)]
    rows = []
    for st in held_out:
        for t in TARGETS:
            gt = g[(g.climate_key == st) & (g.target == t)]
            m = site_metrics(gt)
            judged = t in JUDGED_PRIMARY
            mape_ok = (m["mape_pct"] <= S4_MAPE_MAX[t]) if judged else None
            rho_ok = (m["spearman"] >= S4_RHO_MIN) if judged else None
            rows.append({"station": st, "target": t, "role": "judged" if judged else "reported", **m,
                         "mape_max": S4_MAPE_MAX.get(t), "spearman_min": S4_RHO_MIN if judged else None,
                         "mape_ok": mape_ok, "spearman_ok": rho_ok,
                         "ok": (bool(mape_ok and rho_ok) if judged else None),
                         "coverage_new_site": float(gt["covered"].mean())})
    tab = pd.DataFrame(rows)
    j = tab[tab.role == "judged"]
    misses = [f"{r.station}/{SHORT[r.target]}" for r in j.itertuples() if not r.ok]
    return tab, {"status": "PASS" if not misses else "WARN", "severity": GATE["S4"]["severity"], "misses": misses}


def evaluate_s7(lf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """3T7-D5: known-station ranges on holdout_id, 4 targets, band from gate.S7."""
    g = lf[lf.batch == _S7["batch"]]
    if set(g["range_type"]) != {_S7["range_type"]}:
        raise AssertionError("S7 must be read on the known-station ranges")
    rows = []
    lo, hi = S7_BAND
    for t in TARGETS:
        gt = g[g.target == t]
        c = float(gt["covered"].mean())
        verdict = "in band" if lo <= c <= hi else ("too narrow" if c < lo else _S7["above_band_label"])
        per = gt.groupby("climate_key")["covered"].mean()
        rows.append({"target": t, "n": int(len(gt)), "coverage": c, "verdict": verdict,
                     "station_min": float(per.min()), "station_min_at": str(per.idxmin()),
                     "mean_width": float((gt["hi"] - gt["lo"]).mean())})
    tab = pd.DataFrame(rows)
    out = tab[tab.verdict != "in band"]
    return tab, {"status": "PASS" if out.empty else "WARN", "severity": GATE["S7"]["severity"],
                 "outside_band": {r.target: r.verdict for r in out.itertuples()}}


def badulla_rule(lf: pd.DataFrame, station: str) -> dict:
    """3T5-D7, applied as written: triggered if new-site coverage at Badulla < 0.85 for cooling OR EUI."""
    g = lf[lf.batch.isin(_BR["batches"]) & (lf.climate_key == station)]
    if set(g["range_type"]) != {_BR["range_type"]}:
        raise AssertionError("Badulla rule must be read on the new-site ranges")
    cov = {t: float(g[g.target == t]["covered"].mean()) for t in _BR["targets"]}
    n = {t: int((g.target == t).sum()) for t in _BR["targets"]}
    trig = [t for t, c in cov.items() if c < float(_BR["coverage_min"])]
    res = {"station": station, "coverage": cov, "n": n, "coverage_min": float(_BR["coverage_min"]),
           "triggered": bool(trig), "triggered_by": trig}
    if trig:
        res["action_for_3T8"] = dict(_BR["caution_if_triggered"])
    else:
        res["action_for_3T8"] = "none; the Diyatalawa miss (3T.5) stays a stated limitation"
    return res


def gate_decision(statuses: dict[str, str]) -> str:
    """NO-GO on any FAIL, REVIEW on any WARN, else GO (gate G-E rule, 3T1-D6)."""
    vals = set(statuses.values())
    if "FAIL" in vals:
        return "NO-GO"
    if "PENDING" in vals:
        return "INCOMPLETE"
    if "WARN" in vals:
        return "REVIEW"
    return "GO"


def stage_score(dev: bool, confirm: bool, log=print) -> dict:
    if not dev and not confirm:
        raise FinalTestRefused("the official run needs --confirm (it reads the holdout, once only); use --dev to "
                               "check the code")
    if dev and confirm:
        raise FinalTestRefused("--dev and --confirm together make no sense")
    d = out_dir(dev)
    git = git_state()
    if not dev:
        check_write_once(d, git)
    t_start = time.perf_counter()
    ctx = preflight(log)
    fm, R, dom = ctx["fm"], ctx["R"], ctx["dom"]
    training_stations = sorted(dom.stations.index.astype(str))
    info = {"started_utc": datetime.now(timezone.utc).isoformat(), "dev": dev, "git": git,
            "config_md5": md5_text(CONFIG_PATH), "inputs": ctx["hashes"],
            "models": {k: v["sha256"] for k, v in fm.manifest["objects"].items()}}
    if dev:
        d.mkdir(parents=True, exist_ok=True)
        batches, held_out = dev_batches(log)
        holdout_sha = "dev (training rows)"
    else:
        write_lock(d, info)                                   # BEFORE the holdout is read
        log(f"  {LOCK} written; reading the holdout now (once)")
        df, holdout_sha = load_holdout()
        held_out = HELD_OUT
        batches = split_batches(df, held_out, training_stations)
    lf, dt = score_batches(fm, R, dom, batches)
    dsum = domain_summary(dt)
    bsum = batch_summary(lf)
    s3_tab, s3 = evaluate_s3(lf, ctx["cv_summary"])
    s4_tab, s4 = evaluate_s4(lf, held_out)
    s7_tab, s7 = evaluate_s7(lf)
    station_tab = per_station(lf, by=("batch", "target", "climate_key"))
    br = badulla_rule(lf, held_out[0] if dev else _BR["station"])
    loco = ctx["loco"]
    elapsed = time.perf_counter() - t_start

    # tables
    lf.to_csv(d / "predictions.csv.gz", index=False)
    dsum.to_csv(d / "domain_summary.csv", index=False)
    bsum.to_csv(d / "batch_summary.csv", index=False)
    s3_tab.to_csv(d / "s3_new_designs.csv", index=False)
    s4_tab.to_csv(d / "s4_new_stations.csv", index=False)
    s7_tab.to_csv(d / "s7_coverage.csv", index=False)
    station_tab.to_csv(d / "per_station.csv", index=False)
    loco.to_csv(d / "loco_reference.csv", index=False)
    ctx["cv_summary"].reset_index().to_csv(d / "cv_reference.csv", index=False)

    result = {**info, "finished_utc": datetime.now(timezone.utc).isoformat(), "official": not dev,
              "holdout_sha256": holdout_sha, "held_out_stations": held_out, "environment": environment(),
              "seconds": round(elapsed, 2), "rows": {b: int(len(g)) for b, g in batches.items()},
              "domain": {"all_as_expected": bool(dsum["as_expected"].all()),
                         "designs_outside": int(dsum["designs_outside"].sum())},
              "s3": s3, "s4": s4, "s7": s7, "badulla_rule": br}
    write_json(d / RESULT, result)
    if not dev:
        make_read_only(d)
    log(f"S3 {s3['status']}: " + ", ".join(f"{SHORT[r.target]} {r.holdout_design_skill:.3f} (CV {r.cv_design_skill:.3f}, "
                                          f"R² drop {r.r2_drop:+.3f})" for r in s3_tab.itertuples()))
    log(f"S4 {s4['status']}: " + ", ".join(f"{r.station}/{SHORT[r.target]} MAPE {r.mape_pct:.1f} % ρ {r.spearman:.3f}"
                                          for r in s4_tab.itertuples() if r.role == "judged"))
    log(f"S7 {s7['status']}: " + ", ".join(f"{SHORT[r.target]} {r.coverage:.2f} ({r.verdict})" for r in s7_tab.itertuples()))
    log(f"Badulla rule: coverage " + ", ".join(f"{SHORT[t]} {c:.2f}" for t, c in br["coverage"].items())
        + f" -> {'TRIGGERED' if br['triggered'] else 'not triggered'}")
    log(f"domain: all rows at the expected level: {result['domain']['all_as_expected']}; "
        f"designs outside the design space: {result['domain']['designs_outside']}")
    log(f"done in {elapsed:.1f} s -> {d}")
    return result


# ── report ──────────────────────────────────────────────────────────────────────────────────────

def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}"


EARLIER = [("S0", "2T.7 forest reproduced through the surrogate code", "PASS", "3T.1 / schema 3 revision (Δ 0.000000)"),
           ("S1", "Primary targets, design skill ≥ 0.90 (practice tests)", "PASS", "3T.3–3T.4: 0.994 / 0.993 / 0.972"),
           ("S1c", "Cooler stations, lowest within-station R² ≥ 0.80", "PASS", "3T.3: 0.94–0.98"),
           ("S2", "Secondary targets, design skill ≥ 0.85", "PASS", "3T.3/3T.5: lighting 0.983"),
           ("S5", "One-at-a-time directions vs EnergyPlus", "PASS", "3T.6: 160/160, main levers 64/64"),
           ("S6", "Sweeps: wrong-way moves ≤ 1 % of designs", "PASS", "3T.6: ≤ 0.50 % (judged cases)")]


def gate_statuses(dev: bool) -> tuple[dict[str, str], dict, dict | None]:
    res = json.loads((out_dir(dev) / RESULT).read_text(encoding="utf-8"))
    from surrogate import timing as T
    tp = T.out_dir(dev) / "timing_result.json"
    tim = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
    st = {k: s for k, _, s, _ in EARLIER}
    st.update({"S3": res["s3"]["status"], "S4": res["s4"]["status"], "S7": res["s7"]["status"],
               "S8": tim["s8"]["status"] if tim else "PENDING"})
    return st, res, tim


def write_report(dev: bool) -> Path:
    d = out_dir(dev)
    st, res, tim = gate_statuses(dev)
    s3 = pd.read_csv(d / "s3_new_designs.csv")
    s4 = pd.read_csv(d / "s4_new_stations.csv")
    s7 = pd.read_csv(d / "s7_coverage.csv")
    bs = pd.read_csv(d / "batch_summary.csv")
    loco = pd.read_csv(d / "loco_reference.csv")
    ds = pd.read_csv(d / "domain_summary.csv")
    dec = gate_decision(st)
    L = [f"# Final holdout test and speed (3T.7){' — DEV (code check only, numbers not meaningful)' if dev else ''}", "",
         f"Scored {res['finished_utc']} · commit `{(res['git'] or {}).get('commit')}` · config MD5 `{res['config_md5'][:8]}…` · "
         f"holdout `{str(res['holdout_sha256'])[:12]}…` · {res['seconds']} s · rows "
         + ", ".join(f"{b} {n}" for b, n in res["rows"].items()), "",
         f"## Gate G-E: **{dec}**", "",
         "| Check | What | Status | Evidence |", "|---|---|---|---|"]
    for k, what, s, ev in EARLIER:
        L.append(f"| {k} | {what} | {s} | {ev} |")
    s3j = s3[s3.role == "judged"]
    L.append(f"| S3 | New designs at known stations: skill ≥ {S3_SKILL_MIN}, R² drop ≤ {S3_MAX_DROP} | **{st['S3']}** | "
             + ", ".join(f"{SHORT[r.target]} {r.holdout_design_skill:.3f}" for r in s3j.itertuples()) + " |")
    L.append(f"| S4 | Each new station: MAPE ≤ 10 % (cooling, EUI) / 15 % (peak), ranking ρ ≥ {S4_RHO_MIN} | **{st['S4']}** | "
             + ("misses: " + ", ".join(res["s4"]["misses"]) if res["s4"]["misses"] else "all met") + " |")
    L.append(f"| S7 | 90 % known-station ranges on new designs: coverage {S7_BAND[0]}–{S7_BAND[1]} | **{st['S7']}** | "
             + ", ".join(f"{SHORT[r.target]} {r.coverage:.2f}" for r in s7.itertuples()) + " |")
    if tim:
        s8 = tim["s8"]
        L.append(f"| S8 | Speed: one design ≤ 50 ms, batch ≥ 10,000 designs/s | **{st['S8']}** | "
                 f"{s8['single_median_ms']:.1f} ms; {s8['batch_designs_per_s']:,.0f} designs/s |")
    else:
        L.append("| S8 | Speed | PENDING | run timing.py |")
    L += ["", "Rule: NO-GO on any FAIL, REVIEW on any WARN, else GO. Responses fixed before the run (3T7-D7): "
          "S3 FAIL → stop and report to the supervisor; S4 WARN → report, new-site range and climate note in the tool; "
          "S7 outside the band → report, ranges not re-tuned (above the band = conservative, expected); S8 FAIL → speed "
          "up in 3T.8 and re-time.", "",
          "## S3 — new designs at known stations vs practice tests (grouped CV of the same models)", "",
          "| Target | Role | Exam design skill | Practice design skill | Exam R² | Practice R² | R² drop | Lowest station R² | OK |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in s3.itertuples():
        L.append(f"| {SHORT[r.target]} | {r.role} | {r.holdout_design_skill:.3f} | {r.cv_design_skill:.3f} | {r.holdout_r2:.4f} | "
                 f"{r.cv_r2:.4f} | {r.r2_drop:+.4f} | {r.within_r2_min:.3f} ({r.worst_station}) | {'yes' if r.ok else 'NO'} |")
    L += ["", "## S4 — new stations (each judged on its 120 designs)", "",
          "| Station | Target | Bias % | MAPE % (mark) | ρ (mark) | MAE | R² | Top-10 % hit | New-site range coverage | OK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s4.itertuples():
        mark = f" (≤ {r.mape_max:.0f})" if r.role == "judged" else ""
        rmk = f" (≥ {S4_RHO_MIN})" if r.role == "judged" else ""
        ok = "—" if r.role != "judged" else ("yes" if r.ok else "NO")
        L.append(f"| {r.station} | {SHORT[r.target]} | {r.bias_pct:+.1f} | {r.mape_pct:.1f}{mark} | {r.spearman:.3f}{rmk} | "
                 f"{r.mae:.2f} | {r.r2:.3f} | {r.top_hit:.2f} | {r.coverage_new_site:.2f} | {ok} |")
    li = loco[loco.subset == "interpolation"]
    L += ["", "Same models, each training station left out in turn (3T.3/3T.4, 9 interpolation stations), for comparison:", "",
          "| Target | Median |bias| % | MAPE % range | Lowest ρ |", "|---|---|---|---|"]
    for t in TARGETS:
        g = li[li.target == t]
        L.append(f"| {SHORT[t]} | {g['bias_pct'].abs().median():.1f} | {g['mape_pct'].min():.1f}–{g['mape_pct'].max():.1f} | "
                 f"{g['spearman'].min():.3f} |")
    L += ["", "## S7 — 90 % ranges", "", "| Target | Coverage | Verdict | Lowest station | Mean width |", "|---|---|---|---|---|"]
    for r in s7.itertuples():
        L.append(f"| {SHORT[r.target]} | {r.coverage:.3f} | {r.verdict} | {r.station_min:.2f} ({r.station_min_at}) | "
                 f"{r.mean_width:.2f} {UNIT[r.target]} |")
    br = res["badulla_rule"]
    L += ["", f"**Badulla rule (3T5-D7):** new-site range coverage at {br['station']} — "
          + ", ".join(f"{SHORT[t]} {c:.2f}" for t, c in br["coverage"].items())
          + f" (mark {br['coverage_min']}) → **{'TRIGGERED' if br['triggered'] else 'not triggered'}**. "
          + (f"Action for 3T.8: caution for {br['action_for_3T8']['applies_to']} "
             f"(ac_cool_dh25 < {br['action_for_3T8']['ac_cool_dh25_threshold']}): new-site range + note "
             f"\"{br['action_for_3T8']['note']}\"; no new model." if br["triggered"] else f"Action: {br['action_for_3T8']}."),
          "", "## All three exam parts", "",
          "| Exam part | Target | Design skill | R² | MAE | Bias % | MAPE % | Median ρ | Range coverage (type) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in bs.itertuples():
        L.append(f"| {BATCH_LABEL[r.batch]} | {SHORT[r.target]} | {_fmt(r.design_skill)} | {_fmt(r.r2, 4)} | {_fmt(r.mae, 2)} | "
                 f"{r.bias_pct:+.1f} | {_fmt(r.mape_pct, 1)} | {_fmt(r.spearman_median)} | {r.coverage:.2f} ({r.range_type}) |")
    L += ["", "## Domain check", "", f"All rows at the expected level: **{res['domain']['all_as_expected']}**; designs "
          f"outside the design space: {res['domain']['designs_outside']}.", "",
          "| Exam part | Station | Expected | Found | Rows |", "|---|---|---|---|---|"]
    for r in ds.itertuples():
        L.append(f"| {BATCH_LABEL[r.batch]} | {r.climate_key} | {r.expected_level} | {r.climate_level} | {r.n} |")
    if tim:
        sp = tim["speedup"]
        L += ["", "## Speed (timing.py)", "",
              f"One design through the full tool path (domain check → features → both models → ranges): median "
              f"{tim['s8']['single_median_ms']:.1f} ms (p95 {tim['single']['p95_ms']:.1f} ms). Batch of "
              f"{tim['s8']['batch_size']:,}: {tim['s8']['batch_designs_per_s']:,.0f} designs/s. Model load "
              f"{tim['load_s']['models']:.2f} s. About {sp['single_vs_energyplus_run']:,.0f}× faster than one EnergyPlus "
              f"run for one design; {sp['batch_vs_campaign_throughput']:,.0f}× the parallel campaign throughput in batch."]
    p = d / "final_test_report.md"
    if p.exists():
        p.chmod(0o644)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def stage_report(dev: bool, log=print) -> Path:
    p = write_report(dev)
    st, _, _ = gate_statuses(dev)
    log(f"report: {p}  gate G-E {gate_decision(st)} ({', '.join(f'{k} {v}' for k, v in st.items())})")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3T.7 final holdout test (gates S3, S4, S7) - once only")
    ap.add_argument("--stage", required=True, choices=["score", "figures", "report"])
    ap.add_argument("--dev", action="store_true", help="code check: training rows pose as the holdout")
    ap.add_argument("--confirm", action="store_true", help="official scoring of the holdout (once only)")
    a = ap.parse_args(argv)
    try:
        if a.stage == "score":
            stage_score(a.dev, a.confirm)
        elif a.stage == "figures":
            from surrogate import final_figures as FF
            FF.make_all(a.dev)
        else:
            stage_report(a.dev)
    except FinalTestRefused as e:
        print(f"REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
