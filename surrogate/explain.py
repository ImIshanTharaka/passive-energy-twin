#!/usr/bin/env python3
"""
explain.py - 3T.6: final models, physics checks against EnergyPlus, sweeps and SHAP explanations
(claude/Phase3T.6_Execution_Plan.md, decisions 3T6-D1...D7, approved by Ishan 21 Dec 2026).

Every setting is read from config.yaml block `explain_3t6` (appended 21 Dec 2026, before any 3T.6 run).
Study 1's version (4 model objects, heating, zone sum) is kept at tag study1-final.

In plain words
    fit      The two deployed models (3T5-D1) are trained ONCE on all 4,000 training runs with the 3T.3
             settings and the same training recipe as in the tests, and saved with SHA-256 fingerprints:
                 network   one 9-output neural network on F-D -> total cooling, EUI, lighting
                 peak      XGBoost on F-D                     -> peak cooling
             Pipeline check first (official runs): the same code fitted on grouped fold 0 must reproduce the
             saved out-of-fold predictions, so the shipped model is the tested model. Then save, reload,
             compare. 3T.7 tests these files; 3T.8 packages them.
    oat      Edge test (gate S5): the 2T.5 one-at-a-time EnergyPlus runs (base design + each input at its
             minimum / maximum, Colombo and Nuwara Eliya). Does the model change the same way as EnergyPlus?
    sweeps   Gate S6: slide one input over 21 values on 200 training designs per station; a move against
             physics larger than the model's grouped-CV RMSE is a reversal.
    shap     Permutation SHAP in the 23 design inputs + the climate as ONE block (the 4 AC-hour indices of a
             whole station), original units; group shares overall and per station; comparison with 2T.7.
             `--probe` first: timing guard (fallback to 50 rows per station if the run would exceed 2 h).
    recheck  The 2T.7 largest-error runs: random-forest error then vs the deployed models' saved grouped
             out-of-fold error now (no new fit).
    timing   Seconds to explain one design in the tool (climate fixed, both models).

    ./venv/bin/python surrogate/explain.py --stage fit
    ./venv/bin/python surrogate/explain.py --stage oat
    ./venv/bin/python surrogate/explain.py --stage sweeps
    ./venv/bin/python surrogate/explain.py --stage shap --probe
    ./venv/bin/python surrogate/explain.py --stage shap
    ./venv/bin/python surrogate/explain.py --stage recheck
    ./venv/bin/python surrogate/explain.py --stage timing
    ./venv/bin/python surrogate/explain.py --stage figures
    ./venv/bin/python surrogate/explain.py --stage report
    ./venv/bin/python surrogate/explain.py --stage all          # every stage above, in this order
    add --dev: 25 % of designs, small models -> outputs/explain_dev/, outputs/models_dev/ (NOT results)

Guards: only training rows are fitted or explained (eda_lib.HoldoutLeakError); only the 10 training stations
can be predicted here (the 3 held-out stations belong to 3T.7: KeyError); dev never writes official folders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import features as FE
from surrogate import models
from surrogate.config import ALL_TARGETS, CONFIG, DATASET_SHA256, STATION_GROUPS
from surrogate.paths import OUT, SIM_ROOT

# ── settings: config.yaml block explain_3t6 (appended 21 Dec 2026, before any 3T.6 run) ───────────

CFG = CONFIG["explain_3t6"]
_FM = CFG["final_models"]
NET_SPEC, PEAK_SPEC = dict(_FM["network"]), dict(_FM["peak"])
FEATURE_SET = NET_SPEC["feature_set"]
if PEAK_SPEC["feature_set"] != FEATURE_SET:
    raise RuntimeError("both deployed models use the same feature set (F-D)")
NET_TARGETS: list[str] = list(NET_SPEC["targets"])
PEAK_TARGETS: list[str] = list(PEAK_SPEC["targets"])
TARGETS: list[str] = ["cooling_total_kwh_m2", "eui_kwh_m2", "peak_cooling_w_m2", "lighting_kwh_m2"]
if sorted(TARGETS) != sorted(NET_TARGETS + PEAK_TARGETS):
    raise RuntimeError("explain_3t6.final_models must cover the 4 deployed targets exactly once")
TARGET_OBJECT = {**{t: "network" for t in NET_TARGETS}, **{t: "peak" for t in PEAK_TARGETS}}
OBJECTS = ("network", "peak")
CHUNK = int(_FM["predict_chunk_rows"])
PIPE = dict(_FM["pipeline_check"])

_O = CFG["oat"]
OAT_STATIONS = tuple(_O["stations"])
OAT_TARGETS = list(_O["targets"])
OAT_REL = float(_O["counted_if_abs_delta_ep_gt_share_of_base"])
MIN_SIGN_SHARE = float(_O["min_share_sign_correct"])
STRONG_SET: dict[str, list[str]] = {k: list(v) for k, v in _O["strong_set"].items()}
ZERO_REL = float(_O["zero_response_rel"])

_S = CFG["sweeps"]
SWEEP_N, SWEEP_SEED, SWEEP_POINTS = int(_S["designs_per_station"]), int(_S["seed"]), int(_S["n_points"])
EXPECTATIONS: list[tuple[str, str, str, str]] = [tuple(e) for e in _S["expectations"]]
MAX_REVERSING = float(_S["max_share_reversing"])
JUDGED_AT = {"all": None, "warm": tuple(STATION_GROUPS["warm"])}      # None = every training station

_H = CFG["shap"]
MAX_EVALS, SHAP_SEED = int(_H["max_evals"]), int(_H["seed"])
ADD_TOL = float(_H["additivity_rel_tol"])
GUARD = dict(_H["runtime_guard"])
TOP_K = int(_H["compare_2t7"]["top_k"])

_R = CFG["recheck"]
RECHECK_X = float(_R["still_wrong_if_abs_err_gt_rmse_times"])
_T = CFG["timing"]

DEV_SHAP = {"rows_per_station": 2, "background": 8, "max_evals": 60}
DEV_SWEEP_N = 10
DEV_TIMING = {"designs": 2, "background": 6}
CLIMATE_PLAYER = "climate"
SHORT = {"cooling_total_kwh_m2": "Total cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak cooling",
         "lighting_kwh_m2": "Lighting"}

for _inp, _t, _d, _w in EXPECTATIONS:
    if _inp not in FE.DESIGN_INPUTS or _t not in TARGETS or _d not in ("up", "down") or _w not in JUDGED_AT:
        raise RuntimeError(f"bad sweep expectation {(_inp, _t, _d, _w)}")
for _inp, _ts in STRONG_SET.items():
    if _inp not in FE.DESIGN_INPUTS or set(_ts) - set(OAT_TARGETS):
        raise RuntimeError(f"bad strong-set entry {_inp}: {_ts}")


# ── paths, bookkeeping ──────────────────────────────────────────────────────────────────────────

def out_dir(dev: bool) -> Path:
    d = OUT / ("explain_dev" if dev else "explain")
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir(dev: bool) -> Path:
    d = OUT / ("models_dev" if dev else "models")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def record_stage(d: Path, stage: str, info: dict, dev: bool):
    from surrogate import benchmark as B
    path = d / "explain_result.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    data["stages"][stage] = {"official": not dev, "dev": dev, "created_utc": datetime.now(timezone.utc).isoformat(),
                             "dataset_sha256_training": DATASET_SHA256["training"], "config_md5": B.config_md5(),
                             "environment": B.environment(), **info}
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def read_result(dev: bool) -> dict:
    path = out_dir(dev) / "explain_result.json"
    return json.loads(path.read_text(encoding="utf-8"))["stages"] if path.exists() else {}


# ── data ────────────────────────────────────────────────────────────────────────────────────────

def load(dev: bool) -> pd.DataFrame:
    """Training rows (dev: benchmark.load's fixed 25 % design sample, all its stations)."""
    from surrogate import benchmark as B
    df, _ = B.load(dev)
    return df


_TABLES: dict = {}


def station_table() -> pd.DataFrame:
    """The 4 AC-hour climate inputs of the 10 training stations (from the full training rows)."""
    if "stations" not in _TABLES:
        from surrogate import cv
        df, _ = cv.load_training()
        g = df.groupby("climate_key")[FE.CLIMATE_INPUTS]
        if (g.nunique() > 1).any().any():
            raise AssertionError("a station has more than one value of a climate input")
        _TABLES["stations"] = g.first()
    return _TABLES["stations"]


def raw_frame(designs: pd.DataFrame, station_keys) -> pd.DataFrame:
    """23 design inputs + a training station per row -> climate_key + the 27 raw inputs.

    Refuses a station that is not one of the 10 training stations (held-out stations: 3T.7 only)."""
    tab = station_table()
    keys = np.asarray(station_keys).astype(str)
    if keys.shape == ():
        keys = np.full(len(designs), str(keys))
    bad = sorted(set(keys) - set(tab.index))
    if bad:
        raise KeyError(f"not a training station: {bad} (held-out stations are scored only in 3T.7)")
    out = pd.DataFrame({"climate_key": keys}, index=designs.index)
    for c in FE.DESIGN_INPUTS:
        out[c] = designs[c].to_numpy(dtype=float)
    vals = tab.loc[keys, FE.CLIMATE_INPUTS].to_numpy(dtype=float)
    for j, c in enumerate(FE.CLIMATE_INPUTS):
        out[c] = vals[:, j]
    return out


def model_matrix(raw: pd.DataFrame) -> pd.DataFrame:
    """Model inputs (feature set F-D, 73 columns), reset index - the one path used by training and prediction."""
    return FE.engineer(raw.reset_index(drop=True))[FE.feature_set(FEATURE_SET)]


# ── 1. final models (3T6-D1) ────────────────────────────────────────────────────────────────────

def model_params(dev: bool) -> dict[str, dict]:
    """3T.3 tuned settings, unchanged (dev: shrunk copies). {"network": params, "peak": params}."""
    from surrogate import benchmark as B
    from surrogate.config import PRIMARY_TARGETS
    if NET_SPEC["study"] != "mlp__all" or NET_SPEC["outputs"] != "all":
        raise ValueError("explain_3t6 network must be the 3T.3 9-output network (mlp__all, outputs all)")
    net = B.tuned_params_for("mlp", PRIMARY_TARGETS, dev, allow_missing=dev, feature_set=FEATURE_SET)[None]
    peak = B.tuned_params_for("xgb", PEAK_TARGETS, dev, allow_missing=dev, feature_set=FEATURE_SET)[PEAK_TARGETS[0]]
    if dev:
        net, peak = B.dev_params("mlp", net, True), B.dev_params("xgb", peak, True)
    return {"network": dict(net), "peak": dict(peak)}


def fit_objects(df: pd.DataFrame, params: dict[str, dict], log=print) -> tuple[dict, dict]:
    """Fit both deployed models on the given training rows with the CV recipe (cv.cross_val_predict[_multi])."""
    from eda import eda_lib as L
    L.require_training(df)
    df = df.reset_index(drop=True)
    X = model_matrix(df[["climate_key", *FE.RAW_INPUTS]])
    objects, info = {}, {}
    t0 = time.perf_counter()
    net = models.make_multi("mlp", params["network"])()
    net.fit(X, df[ALL_TARGETS].to_numpy(dtype=float, copy=True), groups=df["design_id"].astype(str).to_numpy())
    objects["network"] = net
    info["network"] = {"model": "mlp", "feature_set": FEATURE_SET, "outputs": list(ALL_TARGETS),
                       "targets": NET_TARGETS, "params": params["network"], "fit_s": round(time.perf_counter() - t0, 2),
                       "best_epoch": int(net.best_epoch_), "n_epochs": int(net.n_epochs_)}
    log(f"  fitted network ({', '.join(NET_TARGETS)}) in {info['network']['fit_s']:.1f} s, "
        f"best epoch {net.best_epoch_} of {net.n_epochs_}")
    t0 = time.perf_counter()
    peak = models.make("xgb", params["peak"])(PEAK_TARGETS[0])
    peak.fit(X, df[PEAK_TARGETS[0]].to_numpy(dtype=float, copy=True))
    objects["peak"] = peak
    info["peak"] = {"model": "xgb", "feature_set": FEATURE_SET, "targets": PEAK_TARGETS, "params": params["peak"],
                    "fit_s": round(time.perf_counter() - t0, 2)}
    log(f"  fitted peak    ({PEAK_TARGETS[0]}) in {info['peak']['fit_s']:.1f} s")
    return objects, info


class FinalModels:
    """The two fitted models; predict() maps raw inputs (training station) to the 4 deployed targets."""

    def __init__(self, objects: dict, manifest: dict | None = None):
        missing = sorted(set(OBJECTS) - set(objects))
        if missing:
            raise ValueError(f"missing fitted objects {missing}")
        self.objects = objects
        self.manifest = manifest or {}

    def _predict_chunk(self, name: str, X: pd.DataFrame) -> pd.DataFrame:
        if list(X.columns) != FE.feature_set(FEATURE_SET):
            raise AssertionError("model matrix columns differ from feature set F-D")
        est = self.objects[name]
        if name == "network":
            out = pd.DataFrame(np.asarray(est.predict(X), dtype=float).reshape(len(X), -1), columns=ALL_TARGETS)
            return out[NET_TARGETS]
        return pd.DataFrame({PEAK_TARGETS[0]: np.asarray(est.predict(X), dtype=float)})

    def predict_object(self, name: str, raw: pd.DataFrame) -> pd.DataFrame:
        """Targets of one model for raw rows (climate_key optional + the 27 inputs), chunked, index kept."""
        parts = [self._predict_chunk(name, model_matrix(raw.iloc[i:i + CHUNK])) for i in range(0, len(raw), CHUNK)]
        cols = NET_TARGETS if name == "network" else PEAK_TARGETS
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
        out.index = raw.index
        return out

    def predict(self, raw: pd.DataFrame, targets: list[str] | None = None) -> pd.DataFrame:
        targets = list(targets or TARGETS)
        names = list(dict.fromkeys(TARGET_OBJECT[t] for t in targets))
        return pd.concat([self.predict_object(n, raw) for n in names], axis=1)[targets]

    def predict_designs(self, designs: pd.DataFrame, station_keys, targets=None) -> pd.DataFrame:
        return self.predict(raw_frame(designs, station_keys), targets)

    # persistence ------------------------------------------------------------------------------
    def save(self, d: Path, info: dict) -> dict:
        from surrogate import benchmark as B
        files = {}
        for name, est in self.objects.items():
            path = d / f"{name}.pkl"
            with open(path, "wb") as fh:
                pickle.dump(est, fh, protocol=pickle.HIGHEST_PROTOCOL)
            files[name] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size, **info.get(name, {})}
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "dataset_sha256_training": DATASET_SHA256["training"], "config_block": "explain_3t6.final_models",
                    "config_md5": B.config_md5(), "feature_set": FEATURE_SET,
                    "feature_columns": FE.feature_set(FEATURE_SET), "target_object": TARGET_OBJECT,
                    "environment": B.environment(), "objects": files}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
        self.manifest = manifest
        return manifest

    @classmethod
    def load(cls, d: Path) -> "FinalModels":
        mpath = d / "manifest.json"
        if not mpath.exists():
            raise SystemExit(f"no fitted models in {d}: run `explain.py --stage fit` first")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest["dataset_sha256_training"] != DATASET_SHA256["training"]:
            raise RuntimeError("saved models were fitted on another dataset")
        if manifest.get("feature_columns") != FE.feature_set(FEATURE_SET):
            raise RuntimeError("saved models use other feature columns than features.feature_set('F-D')")
        objects = {}
        for name, rec in manifest["objects"].items():
            path = d / rec["file"]
            if sha256(path) != rec["sha256"]:
                raise RuntimeError(f"{path.name}: SHA-256 differs from manifest.json (file changed?)")
            if name == "network":
                from surrogate.mlp import _torch
                _torch()                                     # safe OpenMP import order before unpickling
            with open(path, "rb") as fh:
                objects[name] = pickle.load(fh)
        return cls(objects, manifest)


def saved_oof(target: str, scheme: str = "grouped") -> pd.DataFrame:
    """Saved OFFICIAL out-of-fold predictions of the deployed model (3T.3 benchmark / 3T.5 r1 files)."""
    from surrogate import uncertainty as U
    return U.errors_frame(target, scheme, dev=False)


def pipeline_check(df: pd.DataFrame, params: dict[str, dict], log=print) -> dict:
    """The final-fit code, run on grouped fold PIPE['fold'], must reproduce the saved out-of-fold predictions."""
    from surrogate import cv
    folds = {f.name: f for f in cv.grouped_folds(df)}
    f = folds[str(PIPE["fold"])]
    objects, _ = fit_objects(df.iloc[f.train], params, log=lambda m: None)
    fm = FinalModels(objects)
    test = df.iloc[f.test].reset_index(drop=True)
    pred = fm.predict(test[["climate_key", *FE.RAW_INPUTS]])
    res = {}
    for src, targets in PIPE["compare"].items():
        for t in targets:
            saved = saved_oof(t).set_index("run_id")["yhat"]
            new = pd.Series(pred[t].to_numpy(), index=test["run_id"].to_numpy())
            ref = saved.reindex(new.index)
            if ref.isna().any():
                raise RuntimeError(f"pipeline check {t}: saved predictions miss fold-{f.name} rows")
            rel = float(((new - ref).abs() / ref.abs().clip(lower=1e-12)).max())
            res[t] = {"source": src, "max_rel_diff": rel, "ok": bool(rel <= float(PIPE["rtol"])), "n": int(len(new))}
            log(f"  pipeline check fold {f.name} {t:22s} max rel diff {rel:.1e} -> {'ok' if res[t]['ok'] else 'NO'}")
    return res


def stage_fit(dev: bool, log=print) -> FinalModels:
    df = load(dev)
    log(f"fit: {len(df)} training rows, {df['climate_key'].nunique()} stations, feature set {FEATURE_SET}")
    params = model_params(dev)
    if dev:
        pipe = {"skipped": "dev (saved predictions are official full-data fits)"}
    else:
        pipe = pipeline_check(df, params, log)
        bad = [t for t, r in pipe.items() if not r["ok"]]
        if bad:
            raise SystemExit(f"pipeline check failed for {bad}: the final-fit code does not reproduce the tested "
                             "models. STOP and report (nothing saved).")
    objects, info = fit_objects(df, params, log)
    fm = FinalModels(objects)
    d = models_dir(dev)
    manifest = fm.save(d, info)
    back = FinalModels.load(d)
    raw = df[["climate_key", *FE.RAW_INPUTS]]
    a, b = fm.predict(raw), back.predict(raw)
    if not np.array_equal(a.to_numpy(), b.to_numpy()):
        raise AssertionError("saved -> loaded models predict differently")
    insample = {}
    for t in TARGETS:
        e = a[t].to_numpy() - df[t].to_numpy(dtype=float)
        insample[t] = {"model": TARGET_OBJECT[t], "in_sample_rmse": float(np.sqrt(np.mean(e ** 2))),
                       "in_sample_mae": float(np.mean(np.abs(e)))}
    record_stage(out_dir(dev), "fit", {
        "models_dir": str(d.relative_to(OUT.parent.parent)), "n_rows": int(len(df)), "pipeline_check": pipe,
        "objects": {k: {kk: v[kk] for kk in ("file", "sha256", "bytes", "fit_s")} for k, v in manifest["objects"].items()},
        "network_epochs": {"best": info["network"]["best_epoch"], "run": info["network"]["n_epochs"]},
        "reload_identical": True, "in_sample": insample}, dev)
    log(f"  saved to {d} (manifest.json; reload predicts identically on all {len(df)} rows)")
    for t, r in insample.items():
        log(f"  in-sample {t:22s} RMSE {r['in_sample_rmse']:.3f}")
    return fm


def final_models(dev: bool) -> FinalModels:
    return FinalModels.load(models_dir(dev))


# ── 2. edge test against the 2T.5 one-at-a-time runs (3T6-D2, gate S5) ───────────────────────────

def load_oat() -> pd.DataFrame:
    """2T.5 one-at-a-time runs: run_id, design_id, climate_key, parameter, bound, 23 design inputs, 4 targets."""
    from runner.output_parser import TARGETS as SOURCES
    samples = pd.read_csv(SIM_ROOT / _O["samples"].split("simulation/", 1)[1])
    results = pd.read_csv(SIM_ROOT / _O["results"].split("simulation/", 1)[1])
    src = {t: SOURCES[t] for t in OAT_TARGETS}
    r = results[["run_id", *src.values()]].rename(columns={v: k for k, v in src.items()})
    oat = samples.merge(r, on="run_id", how="inner", validate="one_to_one")
    if len(oat) != len(samples) or oat[OAT_TARGETS].isna().any().any():
        raise AssertionError(f"one-at-a-time: {len(oat)} of {len(samples)} runs have results")
    if set(oat["climate_key"]) != set(OAT_STATIONS):
        raise AssertionError(f"one-at-a-time stations {sorted(set(oat['climate_key']))} != {OAT_STATIONS}")
    split = oat["design_id"].astype(str).str.split("__", n=1, expand=True)
    oat["parameter"] = split[0]
    oat["bound"] = split[1] if split.shape[1] > 1 else None
    oat.loc[oat["design_id"] == "BASE", ["parameter", "bound"]] = ["BASE", "base"]
    if set(oat["parameter"]) - {"BASE"} != set(FE.DESIGN_INPUTS):
        raise AssertionError("one-at-a-time runs do not cover the 23 design inputs")
    return oat


def oat_table(fm: FinalModels, oat: pd.DataFrame) -> pd.DataFrame:
    """One row per (parameter, bound, station, target): EnergyPlus and model change from the base design."""
    pred = fm.predict(raw_frame(oat, oat["climate_key"]), OAT_TARGETS)
    rows = []
    for c in OAT_STATIONS:
        g = oat[oat["climate_key"] == c]
        base = g[g["design_id"] == "BASE"]
        if len(base) != 1:
            raise AssertionError(f"one-at-a-time {c}: {len(base)} base runs")
        b = base.index[0]
        base_x = oat.loc[b, FE.DESIGN_INPUTS].to_numpy(dtype=float)
        for i in g.index[g["design_id"] != "BASE"]:
            same = bool(np.allclose(oat.loc[i, FE.DESIGN_INPUTS].to_numpy(dtype=float), base_x, rtol=0, atol=1e-9))
            for t in OAT_TARGETS:
                ep_b, ep_r = float(oat.loc[b, t]), float(oat.loc[i, t])
                s_b, s_r = float(pred.loc[b, t]), float(pred.loc[i, t])
                rows.append({"parameter": oat.loc[i, "parameter"], "bound": oat.loc[i, "bound"], "climate_key": c,
                             "target": t, "duplicate_of_base": same, "ep_base": ep_b, "ep_run": ep_r,
                             "d_ep": ep_r - ep_b, "model_base": s_b, "model_run": s_r, "d_model": s_r - s_b})
    return classify_oat(pd.DataFrame(rows))


def classify_oat(tab: pd.DataFrame) -> pd.DataFrame:
    """3T6-D2 counting rules (a pure function of the changes; tested on synthetic tables)."""
    tab = tab.copy()
    tab["informative"] = ~tab["duplicate_of_base"].astype(bool)
    tab["rel_ep"] = tab["d_ep"] / tab["ep_base"].abs().where(tab["ep_base"].abs() > 0)
    tab["counted"] = tab["informative"] & (tab["d_ep"].abs() > OAT_REL * tab["ep_base"].abs())
    tab["sign_ok"] = np.sign(tab["d_model"]) == np.sign(tab["d_ep"])
    tab["strong"] = [t in STRONG_SET.get(p, []) for p, t in zip(tab["parameter"], tab["target"])]
    tab["zero_response"] = tab["d_model"].abs() <= ZERO_REL * tab["model_base"].abs().clip(lower=1e-12)
    tab["abs_err"] = (tab["d_model"] - tab["d_ep"]).abs()
    tab["ratio"] = tab["d_model"] / tab["d_ep"].where(tab["d_ep"] != 0)
    return tab


def s5(tab: pd.DataFrame) -> dict:
    """Gate S5: (a) every counted main-lever change sign-correct; (b) >= 90 % of all counted changes."""
    c = tab[tab["counted"]]
    strong = c[c["strong"]]
    share = float(c["sign_ok"].mean()) if len(c) else float("nan")
    ok_a = bool(strong["sign_ok"].all()) and len(strong) > 0
    ok_b = bool(share >= MIN_SIGN_SHARE)
    ss_res = float(((c["d_model"] - c["d_ep"]) ** 2).sum())
    ss_tot = float(((c["d_ep"] - c["d_ep"].mean()) ** 2).sum())
    cols = ["parameter", "bound", "climate_key", "target", "d_ep", "d_model", "rel_ep"]
    return {"status": "PASS" if ok_a and ok_b else "FAIL", "strong_all_sign_correct": ok_a, "share_ok": ok_b,
            "n_pairs_informative": int(tab.loc[tab["informative"], ["parameter", "bound"]].drop_duplicates().shape[0]),
            "n_dropped_duplicate_pairs": int(tab.loc[~tab["informative"], ["parameter", "bound"]]
                                             .drop_duplicates().shape[0]),
            "n_changes": int(tab["informative"].sum()), "n_counted": int(len(c)),
            "n_counted_strong": int(len(strong)), "n_strong_sign_correct": int(strong["sign_ok"].sum()),
            "share_sign_correct": share, "threshold_share": MIN_SIGN_SHARE,
            "r2_change": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "median_abs_err_rel_base": float((c["abs_err"] / c["ep_base"].abs()).median()) if len(c) else float("nan"),
            "median_ratio": float(c["ratio"].median()) if len(c) else float("nan"),
            "strong_misses": strong.loc[~strong["sign_ok"], cols].to_dict("records"),
            "other_misses": c.loc[~c["sign_ok"] & ~c["strong"], cols].to_dict("records"),
            "zero_responses": tab.loc[tab["counted"] & tab["zero_response"],
                                      ["parameter", "bound", "climate_key", "target", "d_ep"]].to_dict("records"),
            "by_target": c.groupby("target")["sign_ok"].agg(["sum", "count"]).astype(int)
                          .rename(columns={"sum": "correct", "count": "counted"}).to_dict("index")}


def stage_oat(dev: bool, log=print) -> dict:
    fm = final_models(dev)
    tab = oat_table(fm, load_oat())
    d = out_dir(dev)
    tab.to_csv(d / "oat_table.csv", index=False)
    res = s5(tab)
    (d / "oat_summary.json").write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    record_stage(d, "oat", {"S5": res["status"], "share_sign_correct": res["share_sign_correct"],
                            "n_counted": res["n_counted"], "n_counted_strong": res["n_counted_strong"],
                            "n_strong_misses": len(res["strong_misses"]), "r2_change": res["r2_change"]}, dev)
    log(f"oat: {res['n_pairs_informative']} informative (input, bound) pairs ({res['n_dropped_duplicate_pairs']} "
        f"duplicate of base dropped); {res['n_counted']} counted changes, {res['share_sign_correct']:.1%} same "
        f"direction as EnergyPlus; main levers {res['n_strong_sign_correct']}/{res['n_counted_strong']}; "
        f"R2(change) {res['r2_change']:.3f} -> S5 {res['status']}")
    return res


# ── 3. sweeps (3T6-D3, gate S6) ─────────────────────────────────────────────────────────────────

def sweep_starts(df: pd.DataFrame, n_per_station: int, seed: int = SWEEP_SEED) -> pd.DataFrame:
    """n random training designs per station (one RNG, stations in sorted order)."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in sorted(df["climate_key"].astype(str).unique()):
        g = df[df["climate_key"].astype(str) == c]
        idx = rng.choice(len(g), size=min(n_per_station, len(g)), replace=False)
        parts.append(g.iloc[np.sort(idx)])
    return pd.concat(parts).reset_index(drop=True)


def reversal_size(Y: np.ndarray, direction: str) -> np.ndarray:
    """Largest move against the expected direction along each row of Y (n_designs, n_points).

    up:   max over i < j of (y_i - y_j) - the deepest dip below an earlier value (0 if never falling)
    down: max over i < j of (y_j - y_i)."""
    Y = np.asarray(Y, dtype=float)
    if direction == "down":
        Y = -Y
    elif direction != "up":
        raise ValueError(direction)
    return np.max(np.maximum.accumulate(Y, axis=1) - Y, axis=1)


def deployed_rmse() -> dict[str, float]:
    """Pooled grouped-CV RMSE of each deployed model (saved official out-of-fold predictions, original units)."""
    out = {}
    for t in TARGETS:
        f = saved_oof(t)
        out[t] = float(np.sqrt(np.mean((f["y"] - f["yhat"]) ** 2)))
    return out


def sweep_grid(inp: str) -> np.ndarray:
    from surrogate.uncertainty import design_bounds
    b = design_bounds().loc[inp]
    if bool(b["integer"]):
        raise ValueError(f"{inp} is an integer input and is not swept")
    return np.linspace(float(b["min"]), float(b["max"]), SWEEP_POINTS)


def sweep_predictions(fm: FinalModels, starts: pd.DataFrame, inp: str, targets: list[str]) -> dict[str, np.ndarray]:
    """{target: (n_starts, n_points)} predictions with `inp` moved over its grid, all else fixed."""
    grid = sweep_grid(inp)
    n, k = len(starts), len(grid)
    rep = starts.loc[starts.index.repeat(k), ["climate_key", *FE.DESIGN_INPUTS]].reset_index(drop=True)
    rep[inp] = np.tile(grid, n)
    pred = fm.predict(raw_frame(rep, rep["climate_key"]), targets)
    return {t: pred[t].to_numpy().reshape(n, k) for t in targets}


def judged_mask(stations: np.ndarray, where: str) -> np.ndarray:
    keep = JUDGED_AT[where]
    return np.ones(len(stations), bool) if keep is None else np.isin(stations.astype(str), keep)


def run_sweeps(fm: FinalModels, starts: pd.DataFrame, rmse: dict) -> tuple[pd.DataFrame, dict]:
    """Long table (one row per expectation and start design) + the curves (for the figures)."""
    rows, curves = [], {}
    for inp in dict.fromkeys(e[0] for e in EXPECTATIONS):
        exps = [e for e in EXPECTATIONS if e[0] == inp]
        P = sweep_predictions(fm, starts, inp, list(dict.fromkeys(e[1] for e in exps)))
        for _, t, direction, where in exps:
            Y = P[t]
            curves[(inp, t)] = Y
            rev = reversal_size(Y, direction)
            sign = 1.0 if direction == "up" else -1.0
            rows.append(pd.DataFrame({"input": inp, "target": t, "direction": direction, "judged_at": where,
                                      "run_id": starts["run_id"].to_numpy(),
                                      "climate_key": starts["climate_key"].to_numpy(),
                                      "judged": judged_mask(starts["climate_key"].to_numpy(), where),
                                      "y_first": Y[:, 0], "y_last": Y[:, -1], "net_change": (Y[:, -1] - Y[:, 0]) * sign,
                                      "reversal": rev, "rmse": rmse[t], "reverses": rev > rmse[t]}))
    return pd.concat(rows, ignore_index=True), curves


def s6(sw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Gate S6 on the judged stations (pooled per input and target); the per-station table covers all stations."""
    j = sw[sw["judged"]]
    pooled = (j.groupby(["input", "target", "direction", "judged_at"], sort=False)
              .agg(n=("reverses", "size"), n_reversing=("reverses", "sum"), share_reversing=("reverses", "mean"),
                   max_reversal=("reversal", "max"), rmse=("rmse", "first"),
                   share_net_wrong=("net_change", lambda v: float((v < 0).mean())))
              .reset_index())
    pooled["warn"] = pooled["share_reversing"] > MAX_REVERSING
    per_s = (sw.groupby(["input", "target", "climate_key"], sort=False)
             .agg(judged=("judged", "first"), n=("reverses", "size"), share_reversing=("reverses", "mean"),
                  max_reversal=("reversal", "max"), share_net_wrong=("net_change", lambda v: float((v < 0).mean())))
             .reset_index())
    flagged = pooled.loc[pooled["warn"], ["input", "target", "share_reversing"]].to_dict("records")
    return pooled, per_s, {"status": "WARN" if flagged else "OK", "flagged": flagged, "threshold": MAX_REVERSING}


def stage_sweeps(dev: bool, log=print) -> dict:
    fm = final_models(dev)
    df = load(dev)
    starts = sweep_starts(df, DEV_SWEEP_N if dev else SWEEP_N)
    rmse = deployed_rmse()
    t0 = time.time()
    sw, curves = run_sweeps(fm, starts, rmse)
    pooled, per_s, res = s6(sw)
    d = out_dir(dev)
    sw.to_csv(d / "sweeps.csv.gz", index=False)
    pooled.to_csv(d / "sweep_summary.csv", index=False)
    per_s.to_csv(d / "sweep_per_station.csv", index=False)
    np.savez_compressed(d / "sweep_curves.npz", run_id=starts["run_id"].to_numpy().astype(str),
                        climate_key=starts["climate_key"].to_numpy().astype(str),
                        **{f"{i}__{t}": Y for (i, t), Y in curves.items()},
                        **{f"grid__{i}": sweep_grid(i) for i in dict.fromkeys(e[0] for e in EXPECTATIONS)})
    record_stage(d, "sweeps", {"S6": res["status"], "flagged": res["flagged"], "n_starts": int(len(starts)),
                               "rmse_threshold": rmse, "seconds": round(time.time() - t0, 1),
                               "summary": pooled.to_dict("records")}, dev)
    log(f"sweeps: {len(starts)} start designs x {SWEEP_POINTS} points, {time.time() - t0:.0f} s")
    for _, r in pooled.iterrows():
        log(f"  {r['input']:22s} -> {r['target']:22s} {r['direction']:4s} ({r['judged_at']:4s}) reversing "
            f"{r['share_reversing']:6.2%} (largest {r['max_reversal']:.3f} vs RMSE {r['rmse']:.3f})")
    log(f"  -> S6 {res['status']}" + (f" (EnergyPlus check needed, 3T6-D5: {res['flagged']})" if res["flagged"] else ""))
    return res


# ── 4. SHAP in user inputs (3T6-D4) ─────────────────────────────────────────────────────────────

def design_groups() -> dict[str, list[str]]:
    from eda import eda_lib as L
    g = {k: list(v) for k, v in L.FEATURE_GROUPS.items() if k != "climate"}
    flat = [c for v in g.values() for c in v]
    if sorted(flat) != sorted(FE.DESIGN_INPUTS):
        raise AssertionError("eda_lib design groups do not cover the 23 design inputs exactly once")
    if sorted(L.FEATURE_GROUPS["climate"]) != sorted(FE.CLIMATE_INPUTS):
        raise AssertionError("eda_lib climate group differs from the 4 AC-hour climate inputs")
    return g


def shap_settings(dev: bool, fallback: bool) -> dict:
    if dev:
        return dict(DEV_SHAP)
    s = {"rows_per_station": int(_H["rows_per_station"]), "background": int(_H["background"]), "max_evals": MAX_EVALS}
    if fallback:
        s.update({k: int(v) for k, v in GUARD["fallback"].items()})
    return s


def sample_rows(df: pd.DataFrame, n_per_station: int, seed: int) -> pd.DataFrame:
    """Stratified random training rows (stations in sorted order, one RNG)."""
    return sweep_starts(df, n_per_station, seed)


def sample_background(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return df.iloc[np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False))].reset_index(drop=True)


class OverallModel:
    """f(Z) for the overall view: Z = 23 design inputs + one station code (index into `stations`).

    Swapping the climate player swaps the whole station (its 4 AC-hour indices) - never a mixed climate."""

    def __init__(self, fm: FinalModels, name: str, stations: list[str]):
        self.fm, self.name, self.stations = fm, name, list(stations)
        self.targets = NET_TARGETS if name == "network" else PEAK_TARGETS

    def codes_to_keys(self, codes) -> np.ndarray:
        codes = np.asarray(codes, dtype=float)
        idx = np.rint(codes).astype(int)
        if (np.abs(codes - idx) > 1e-9).any() or idx.min() < 0 or idx.max() >= len(self.stations):
            raise AssertionError("climate player received a value that is not a training-station code")
        return np.asarray(self.stations)[idx]

    def frame(self, Z) -> pd.DataFrame:
        Z = np.asarray(Z, dtype=float)
        designs = pd.DataFrame(Z[:, :len(FE.DESIGN_INPUTS)], columns=FE.DESIGN_INPUTS)
        return raw_frame(designs, self.codes_to_keys(Z[:, -1]))

    def __call__(self, Z):
        return self.fm.predict_object(self.name, self.frame(Z)).to_numpy()

    def encode(self, rows: pd.DataFrame) -> np.ndarray:
        code = {c: i for i, c in enumerate(self.stations)}
        return np.column_stack([rows[FE.DESIGN_INPUTS].to_numpy(dtype=float),
                                rows["climate_key"].astype(str).map(code).to_numpy(dtype=float)])


class StationModel:
    """f(Z) with the station fixed: Z = 23 design inputs (what the tool explains for one user's site)."""

    def __init__(self, fm: FinalModels, name: str, station: str):
        self.fm, self.name, self.station = fm, name, station
        self.targets = NET_TARGETS if name == "network" else PEAK_TARGETS

    def __call__(self, Z):
        designs = pd.DataFrame(np.asarray(Z, dtype=float), columns=FE.DESIGN_INPUTS)
        return self.fm.predict_object(self.name, raw_frame(designs, self.station)).to_numpy()

    @staticmethod
    def encode(rows: pd.DataFrame) -> np.ndarray:
        return rows[FE.DESIGN_INPUTS].to_numpy(dtype=float)


def permutation_shap(f, X_explain: np.ndarray, background: np.ndarray, max_evals: int, seed: int = SHAP_SEED):
    """shap.PermutationExplainer with an independent background masker -> (values (n, M, k), base (n, k))."""
    import shap
    masker = shap.maskers.Independent(background, max_samples=len(background))
    expl = shap.PermutationExplainer(f, masker, seed=seed)
    ex = expl(X_explain, max_evals=max_evals, silent=True)
    vals = np.asarray(ex.values, dtype=float)
    base = np.asarray(ex.base_values, dtype=float)
    if vals.ndim == 2:
        vals, base = vals[:, :, None], base.reshape(-1, 1)
    return vals, base.reshape(len(X_explain), -1)


def check_additivity(vals, base, pred) -> float:
    """Largest relative gap |base + sum(SHAP) - prediction| / max(|prediction|, 1)."""
    gap = np.abs(base + vals.sum(axis=1) - pred) / np.maximum(np.abs(pred), 1.0)
    return float(gap.max())


def explain_object(fm: FinalModels, name: str, df: pd.DataFrame, s: dict,
                   n_per_station: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Overall-view SHAP for one model -> long frame (run_id, climate_key, target, 24 players, base, prediction)."""
    stations = sorted(df["climate_key"].astype(str).unique())
    rows = sample_rows(df, n_per_station if n_per_station is not None else s["rows_per_station"], SHAP_SEED)
    f = OverallModel(fm, name, stations)
    bg = sample_background(df, s["background"], SHAP_SEED)
    t0 = time.perf_counter()
    Xe = f.encode(rows)
    vals, base = permutation_shap(f, Xe, f.encode(bg), s["max_evals"])
    secs = time.perf_counter() - t0
    pred = f(Xe)
    worst = check_additivity(vals, base, pred)
    players = FE.DESIGN_INPUTS + [CLIMATE_PLAYER]
    out = []
    for k, t in enumerate(f.targets):
        v = pd.DataFrame(vals[:, :, k], columns=players)
        v["run_id"], v["climate_key"] = rows["run_id"].to_numpy(), rows["climate_key"].astype(str).to_numpy()
        v["target"], v["base"], v["prediction"] = t, base[:, k], pred[:, k]
        out.append(v)
    info = {"model": name, "n_rows": int(len(rows)), "seconds": round(secs, 2), "seconds_per_row": secs / max(len(rows), 1),
            "additivity_max_rel_gap": worst}
    if worst > ADD_TOL:
        raise AssertionError(f"SHAP additivity {name}: max relative gap {worst:.2e} > {ADD_TOL}")
    return pd.concat(out, ignore_index=True), info


def stage_shap_probe(dev: bool, log=print) -> dict:
    """Runtime guard: time `probe_rows` rows per model, project the full run, decide the fallback."""
    fm = final_models(dev)
    df = load(dev)
    s = shap_settings(dev, fallback=False)
    n_st = df["climate_key"].nunique()
    probe_n = 1 if dev else max(1, int(GUARD["probe_rows"]) // n_st)
    proj, total_h = [], 0.0
    for name in OBJECTS:
        _, info = explain_object(fm, name, df, s, n_per_station=probe_n)
        rows = s["rows_per_station"] * n_st
        info["projected_hours"] = info["seconds_per_row"] * rows / 3600.0
        total_h += info["projected_hours"]
        proj.append(info)
        log(f"  probe {name:8s} {info['n_rows']:3d} rows, {info['seconds_per_row']:.2f} s/row "
            f"-> {info['projected_hours']:.2f} h for {rows} rows")
    fallback = (not dev) and total_h > float(GUARD["max_hours_total"])
    res = {"fallback": bool(fallback), "projected_hours_total": total_h, "projection": proj,
           "rule": f"fallback if the full run would take more than {GUARD['max_hours_total']} h",
           "settings_used": shap_settings(dev, fallback)}
    d = out_dir(dev)
    (d / "shap_timing.json").write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
    record_stage(d, "shap_probe", {"fallback": res["fallback"], "projected_hours_total": total_h}, dev)
    log(f"  -> fallback {'YES' if fallback else 'no'} (projected {total_h:.2f} h); settings {res['settings_used']}")
    return res


def group_values(frame: pd.DataFrame, with_climate: bool) -> pd.DataFrame:
    groups = design_groups()
    if with_climate:
        groups = {CLIMATE_PLAYER: [CLIMATE_PLAYER], **groups}
    return pd.DataFrame({g: frame[cols].sum(axis=1) for g, cols in groups.items()}, index=frame.index)


def group_shares(frame: pd.DataFrame, by: list[str], with_climate: bool) -> pd.DataFrame:
    """Share of mean |group SHAP| per group (group value = sum of its players per row), as 2T.7."""
    gv = group_values(frame, with_climate)
    cols = list(gv.columns)
    gv[by] = frame[by].to_numpy()
    imp = gv.groupby(by)[cols].apply(lambda x: x.abs().mean())
    return imp.div(imp.sum(axis=1), axis=0).reset_index()


def importance(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    players = FE.DESIGN_INPUTS + [CLIMATE_PLAYER]
    return frame.groupby(by)[players].apply(lambda x: x.abs().mean()).reset_index()


def eda_reference() -> dict:
    return json.loads((SIM_ROOT / "outputs" / "eda" / "eda_metrics.json").read_text(encoding="utf-8"))


def compare_2t7(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(i) rank agreement of the 23 design inputs; (ii) overall group shares; (iii) design-group shares per
    station - each against the 2T.7 random-forest SHAP (simulation/outputs/eda/eda_metrics.json)."""
    from scipy.stats import spearmanr
    ref = eda_reference()
    imp = importance(frame, ["target"]).set_index("target")
    rank_rows = []
    for t in imp.index:
        ours = imp.loc[t, FE.DESIGN_INPUTS].astype(float)
        theirs = pd.Series(ref["shap_importance"][t])[FE.DESIGN_INPUTS].astype(float)
        rank_rows.append({"target": t, "spearman_23_design_inputs": float(spearmanr(ours, theirs).statistic),
                          "top_final": ", ".join(ours.nlargest(TOP_K).index),
                          "top_2t7": ", ".join(theirs.nlargest(TOP_K).index),
                          "top_overlap": len(set(ours.nlargest(TOP_K).index) & set(theirs.nlargest(TOP_K).index)),
                          "top1_same": bool(ours.idxmax() == theirs.idxmax())})
    ov = group_shares(frame, ["target"], with_climate=True)
    grp_rows = []
    for _, r in ov.iterrows():
        old = ref["shap_group_share"].get(r["target"], {})
        for g in [CLIMATE_PLAYER, *design_groups()]:
            if g in old:
                grp_rows.append({"target": r["target"], "group": g, "share_final": float(r[g]),
                                 "share_2t7": float(old[g]), "difference": float(r[g]) - float(old[g])})
    ps = group_shares(frame, ["target", "climate_key"], with_climate=False)
    st_rows = []
    for _, r in ps.iterrows():
        old = ref["shap_design_share_by_station"].get(r["target"], {}).get(r["climate_key"])
        if old is None:
            continue
        for g in design_groups():
            st_rows.append({"target": r["target"], "climate_key": r["climate_key"], "group": g,
                            "share_final": float(r[g]), "share_2t7": float(old[g]),
                            "difference": float(r[g]) - float(old[g])})
    return pd.DataFrame(rank_rows), pd.DataFrame(grp_rows), pd.DataFrame(st_rows)


def stage_shap(dev: bool, log=print):
    d = out_dir(dev)
    tpath = d / "shap_timing.json"
    if not tpath.exists():
        raise SystemExit("run `explain.py --stage shap --probe` first (runtime guard)")
    timing = json.loads(tpath.read_text(encoding="utf-8"))
    s = shap_settings(dev, bool(timing["fallback"]))
    fm = final_models(dev)
    df = load(dev)
    frames, infos = [], []
    for name in OBJECTS:
        fr, info = explain_object(fm, name, df, s)
        frames.append(fr)
        infos.append(info)
        log(f"  shap {name:8s} {info['n_rows']:5d} rows {info['seconds']:8.1f} s "
            f"(additivity gap {info['additivity_max_rel_gap']:.1e})")
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(d / "shap_values.csv.gz", index=False)
    importance(frame, ["target"]).to_csv(d / "shap_importance.csv", index=False)
    importance(frame, ["target", "climate_key"]).to_csv(d / "shap_importance_by_station.csv", index=False)
    shares = pd.concat([group_shares(frame, ["target"], True).assign(climate_key="all"),
                        group_shares(frame, ["target", "climate_key"], False)], ignore_index=True)
    shares.to_csv(d / "shap_group_share.csv", index=False)
    ranks, groups_cmp, station_cmp = compare_2t7(frame)
    ranks.to_csv(d / "shap_vs_2t7_inputs.csv", index=False)
    groups_cmp.to_csv(d / "shap_vs_2t7_groups.csv", index=False)
    station_cmp.to_csv(d / "shap_vs_2t7_stations.csv", index=False)
    timing["runs"] = infos
    tpath.write_text(json.dumps(timing, indent=2, default=_json_default), encoding="utf-8")
    record_stage(d, "shap", {"settings": s, "fallback": bool(timing["fallback"]), "runs": infos,
                             "spearman_vs_2t7": ranks.set_index("target")["spearman_23_design_inputs"].to_dict(),
                             "top1_same_as_2t7": ranks.set_index("target")["top1_same"].to_dict(),
                             "max_abs_station_share_difference": float(station_cmp["difference"].abs().max())
                             if len(station_cmp) else None}, dev)
    for _, r in ranks.iterrows():
        log(f"  vs 2T.7 {r['target']:22s} Spearman {r['spearman_23_design_inputs']:.2f}, "
            f"top-{TOP_K} overlap {r['top_overlap']}, same top input: {r['top1_same']}")
    return ranks


# ── 5. re-check of the 2T.7 largest-error runs (3T6-D6) ─────────────────────────────────────────

def recheck_table() -> pd.DataFrame:
    """One row per 2T.7 worst (run, target): random-forest error then vs deployed grouped OOF error now."""
    src = pd.read_csv(SIM_ROOT / _R["source"].split("simulation/", 1)[1])
    src = src[src["target"].isin(TARGETS)].copy()
    rmse = deployed_rmse()
    parts = []
    for t, g in src.groupby("target", sort=False):
        oof = saved_oof(t).set_index("run_id")
        miss = sorted(set(g["run_id"]) - set(oof.index))
        if miss:
            raise RuntimeError(f"recheck {t}: saved predictions lack {miss}")
        y_new = oof.loc[g["run_id"], "y"].to_numpy()
        if not np.allclose(y_new, g["y"].to_numpy(dtype=float), rtol=1e-6, atol=1e-3):
            raise AssertionError(f"recheck {t}: EnergyPlus values differ from the 2T.7 file (other dataset?)")
        yhat = oof.loc[g["run_id"], "yhat"].to_numpy()
        parts.append(pd.DataFrame({
            "run_id": g["run_id"].to_numpy(), "climate_key": g["climate_key"].to_numpy(), "target": t,
            "y": g["y"].to_numpy(dtype=float), "yhat_2t7": g["yhat"].to_numpy(dtype=float),
            "abs_err_2t7": g["abs_err"].to_numpy(dtype=float), "yhat_final": yhat, "abs_err_final": np.abs(yhat - y_new),
            "rmse_final": rmse[t], "n_floors": g["sim_n_floors"].to_numpy(),
            "unmet_cool_h": g["unmet_cool_h"].to_numpy(dtype=float),
            "parser_warnings": g["parser_warnings"].fillna("").astype(str).to_numpy()}))
    tab = pd.concat(parts, ignore_index=True)
    tab["error_ratio_final_vs_2t7"] = tab["abs_err_final"] / tab["abs_err_2t7"]
    tab["still_wrong"] = tab["abs_err_final"] > RECHECK_X * tab["rmse_final"]
    tab["likely_cause"] = np.where(tab["still_wrong"] & (tab["unmet_cool_h"] > 0),
                                   "cooling set-point not met in EnergyPlus (unmet hours)",
                                   np.where(tab["still_wrong"], "to inspect", ""))
    return tab


def recheck_summary(tab: pd.DataFrame) -> dict:
    by_t = tab.groupby("target").agg(n=("run_id", "size"), median_err_2t7=("abs_err_2t7", "median"),
                                     median_err_final=("abs_err_final", "median"),
                                     max_err_final=("abs_err_final", "max"), rmse_final=("rmse_final", "first"),
                                     n_still_wrong=("still_wrong", "sum"))
    return {"n_rows": int(len(tab)), "n_runs": int(tab["run_id"].nunique()),
            "n_still_wrong": int(tab["still_wrong"].sum()),
            "median_error_reduction": float(1.0 - tab["error_ratio_final_vs_2t7"].median()),
            "by_target": by_t.reset_index().to_dict("records"),
            "still_wrong": tab.loc[tab["still_wrong"], ["run_id", "target", "y", "yhat_final", "abs_err_final",
                                                        "rmse_final", "likely_cause"]].to_dict("records")}


def stage_recheck(dev: bool, log=print) -> dict:
    tab = recheck_table()
    res = recheck_summary(tab)
    d = out_dir(dev)
    tab.to_csv(d / "recheck_hardest.csv", index=False)
    record_stage(d, "recheck", res, dev)
    log(f"recheck: {res['n_runs']} runs ({res['n_rows']} run-target rows); median error "
        f"{res['median_error_reduction']:.0%} lower than the 2T.7 random forest; still > {RECHECK_X:g}x RMSE: "
        f"{res['n_still_wrong']}")
    for r in res["by_target"]:
        log(f"  {r['target']:22s} median error {r['median_err_2t7']:.1f} -> {r['median_err_final']:.1f} "
            f"(model RMSE {r['rmse_final']:.2f}); still wrong {int(r['n_still_wrong'])}")
    return res


# ── 6. explanation speed for the tool (3T6-D7) ──────────────────────────────────────────────────

def stage_timing(dev: bool, log=print) -> dict:
    fm = final_models(dev)
    df = load(dev)
    n_designs = DEV_TIMING["designs"] if dev else int(_T["designs"])
    n_bg = DEV_TIMING["background"] if dev else int(_T["background"])
    max_evals = DEV_SHAP["max_evals"] if dev else MAX_EVALS
    rng = np.random.default_rng(SHAP_SEED + 99)
    rows = df.iloc[np.sort(rng.choice(len(df), size=min(n_designs, len(df)), replace=False))]
    times = []
    for _, r in rows.iterrows():
        c = str(r["climate_key"])
        bg = sample_background(df[df["climate_key"].astype(str) == c], n_bg, SHAP_SEED)
        t0 = time.perf_counter()
        for name in OBJECTS:
            f = StationModel(fm, name, c)
            permutation_shap(f, f.encode(r.to_frame().T), f.encode(bg), max_evals)
        times.append(time.perf_counter() - t0)
    res = {"designs": len(times), "background": n_bg, "max_evals": max_evals, "view": _T["view"],
           "seconds_per_design_median": float(np.median(times)), "seconds_per_design_max": float(np.max(times))}
    record_stage(out_dir(dev), "timing", res, dev)
    log(f"timing: one design, 4 targets, climate fixed: median {res['seconds_per_design_median']:.2f} s "
        f"(max {res['seconds_per_design_max']:.2f} s, {len(times)} designs)")
    return res


# ── report ──────────────────────────────────────────────────────────────────────────────────────

def write_report(dev: bool) -> Path:
    d = out_dir(dev)
    st = read_result(dev)
    L = [f"# 3T.6 - final models, physics checks and explanations{' (DEV - NOT results)' if dev else ''}", "",
         "Plan: `claude/Phase3T.6_Execution_Plan.md` (decisions 3T6-D1...D7). Config block `explain_3t6`.", ""]
    if "fit" in st:
        f = st["fit"]
        L += ["## Final models (3T6-D1)", "", f"Fitted once on {f['n_rows']} training runs; files in "
              f"`{f['models_dir']}` (reload identical: {f['reload_identical']}).", ""]
        pc = f["pipeline_check"]
        if "skipped" in pc:
            L += [f"Pipeline check: skipped ({pc['skipped']}).", ""]
        else:
            L += ["Pipeline check (grouped fold 0 refitted with the final-fit code vs the saved test predictions):", "",
                  "| Target | Saved file | Max relative difference | OK |", "|---|---|---|---|"]
            L += [f"| {t} | {r['source']} | {r['max_rel_diff']:.1e} | {'yes' if r['ok'] else 'NO'} |" for t, r in pc.items()]
            L += [""]
        L += ["| Model | SHA-256 (first 12) | Fit s |", "|---|---|---|"]
        L += [f"| {k} | {v['sha256'][:12]} | {v['fit_s']} |" for k, v in f["objects"].items()]
        L += ["", "| Target | In-sample RMSE |", "|---|---|"]
        L += [f"| {t} | {r['in_sample_rmse']:.3f} |" for t, r in f["in_sample"].items()]
        L += [""]
    if (d / "oat_summary.json").exists():
        r = json.loads((d / "oat_summary.json").read_text(encoding="utf-8"))
        L += ["## Edge test against EnergyPlus one-at-a-time runs (gate S5)", "",
              f"**S5 {r['status']}** - {r['n_pairs_informative']} informative (input, bound) pairs "
              f"({r['n_dropped_duplicate_pairs']} duplicate of base dropped) x 2 stations x 4 targets; "
              f"{r['n_counted']} counted changes (EnergyPlus change > {OAT_REL:.0%} of base); same direction "
              f"{r['share_sign_correct']:.1%} (needs >= {MIN_SIGN_SHARE:.0%}); main levers "
              f"{r['n_strong_sign_correct']}/{r['n_counted_strong']}; R2 of model change vs EnergyPlus change "
              f"{r['r2_change']:.3f}; median model/EnergyPlus change ratio {r['median_ratio']:.2f}.", "",
              "| Target | Correct / counted |", "|---|---|"]
        L += [f"| {t} | {v['correct']} / {v['counted']} |" for t, v in r["by_target"].items()]
        for key, title in (("strong_misses", "Main-lever misses"), ("other_misses", "Other misses"),
                           ("zero_responses", "No model response to a counted change")):
            L += ["", f"{title}: {len(r[key])}"]
            L += [f"- {m['parameter']} {m.get('bound', '')} / {m['climate_key']} / {m['target']}: EnergyPlus "
                  f"{m['d_ep']:+.3f}" + (f", model {m['d_model']:+.3f}" if "d_model" in m else "") for m in r[key]]
        L += [""]
    if (d / "sweep_summary.csv").exists():
        s = pd.read_csv(d / "sweep_summary.csv")
        L += ["## Sweeps (gate S6)", "", f"**S6 {st.get('sweeps', {}).get('S6', '?')}** (WARN if more than "
              f"{MAX_REVERSING:.0%} of designs at the judged stations move against physics by more than the model's "
              "grouped-CV RMSE). Window ratio is judged at the 6 warm stations only (3T6-D3).", "",
              "| Input | Target | Expected | Judged at | Designs | Share reversing | Largest reversal | CV RMSE |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.input} | {r.target} | {r.direction} | {r.judged_at} | {r.n} | {r.share_reversing:.2%} | "
              f"{r.max_reversal:.3f} | {r.rmse:.3f} |" for r in s.itertuples()]
        ps = pd.read_csv(d / "sweep_per_station.csv")
        rep = ps[~ps["judged"]]
        if len(rep):
            L += ["", "Reported only (cool stations, window ratio):", "",
                  "| Input | Station | Share reversing | Share with net decrease |", "|---|---|---|---|"]
            L += [f"| {r.input} | {r.climate_key} | {r.share_reversing:.1%} | {r.share_net_wrong:.1%} |"
                  for r in rep.itertuples()]
        L += [""]
    if (d / "shap_vs_2t7_inputs.csv").exists():
        r = pd.read_csv(d / "shap_vs_2t7_inputs.csv")
        g = pd.read_csv(d / "shap_vs_2t7_groups.csv")
        L += ["## SHAP in user inputs (3T6-D4)", "", "Share of mean |SHAP| per group, final models vs the 2T.7 "
              "random forest (climate = the whole station as one block):", "",
              "| Target | Group | Final | 2T.7 | Difference |", "|---|---|---|---|---|"]
        L += [f"| {x.target} | {x.group} | {x.share_final:.1%} | {x.share_2t7:.1%} | {x.difference:+.1%} |"
              for x in g.itertuples()]
        L += ["", "Ranking of the 23 design inputs vs 2T.7:", "",
              f"| Target | Spearman | Top-{TOP_K} overlap | Same top input | Top {TOP_K} (final) | Top {TOP_K} (2T.7) |",
              "|---|---|---|---|---|---|"]
        L += [f"| {x.target} | {x.spearman_23_design_inputs:.2f} | {x.top_overlap} | {'yes' if x.top1_same else 'no'} | "
              f"{x.top_final} | {x.top_2t7} |" for x in r.itertuples()]
        if "shap" in st:
            L += ["", f"Largest per-station design-group share difference vs 2T.7: "
                      f"{st['shap']['max_abs_station_share_difference']:.1%}. Settings: {st['shap']['settings']}."]
        L += [""]
    if "recheck" in st:
        rc = st["recheck"]
        L += ["## Largest-error runs of 2T.7, re-checked (3T6-D6)", "",
              f"{rc['n_runs']} runs ({rc['n_rows']} run-target rows); median error {rc['median_error_reduction']:.0%} "
              f"lower than the 2T.7 random forest; still wrong by more than {RECHECK_X:g}x the model RMSE: "
              f"{rc['n_still_wrong']}.", "",
              "| Target | Rows | Median error 2T.7 | Median error final | Largest final | Model RMSE | Still wrong |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {x['target']} | {x['n']} | {x['median_err_2t7']:.2f} | {x['median_err_final']:.2f} | "
              f"{x['max_err_final']:.2f} | {x['rmse_final']:.2f} | {int(x['n_still_wrong'])} |" for x in rc["by_target"]]
        L += [f"- {x['run_id']} / {x['target']}: EnergyPlus {x['y']:.1f}, model {x['yhat_final']:.1f} "
              f"({x['likely_cause']})" for x in rc["still_wrong"]]
        L += [""]
    if "timing" in st:
        t = st["timing"]
        L += ["## Explanation speed for the tool (3T6-D7)", "",
              f"One design, 4 targets, climate fixed, {t['background']} background rows, {t['max_evals']} evaluations: "
              f"median {t['seconds_per_design_median']:.2f} s (max {t['seconds_per_design_max']:.2f} s, "
              f"{t['designs']} designs).", ""]
    path = d / "explain_report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────────

STAGES = ("fit", "oat", "sweeps", "shap", "recheck", "timing", "figures", "report", "all")


def run_stage(stage: str, dev: bool, probe: bool, log=print):
    if stage == "fit":
        stage_fit(dev, log)
    elif stage == "oat":
        stage_oat(dev, log)
    elif stage == "sweeps":
        stage_sweeps(dev, log)
    elif stage == "shap":
        stage_shap_probe(dev, log) if probe else stage_shap(dev, log)
    elif stage == "recheck":
        stage_recheck(dev, log)
    elif stage == "timing":
        stage_timing(dev, log)
    elif stage == "figures":
        from surrogate import explain_figures
        for p in explain_figures.make_all(out_dir(dev)):
            log(f"  wrote {p.name}")
    if stage != "figures":
        write_report(dev)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3T.6: final models, physics checks, SHAP explanations")
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--dev", action="store_true", help="25 %% of designs, small models -> *_dev folders (not results)")
    ap.add_argument("--probe", action="store_true", help="with --stage shap: timing probe only (runtime guard)")
    a = ap.parse_args(argv)
    if a.dev:
        print("[DEV] small data and models; numbers are NOT results", flush=True)
    t0 = time.time()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.stage == "all":
        for s, p in (("fit", False), ("oat", False), ("sweeps", False), ("shap", True), ("shap", False),
                     ("recheck", False), ("timing", False), ("figures", False), ("report", False)):
            log(f"\n=== {s}{' --probe' if p else ''} ===")
            run_stage(s, a.dev, p, log)
    else:
        run_stage(a.stage, a.dev, a.probe, log)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
