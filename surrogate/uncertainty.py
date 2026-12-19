#!/usr/bin/env python3
"""
uncertainty.py - 3T.5: prediction ranges and the applicability (domain) check
(claude/Phase3T.5_Execution_Plan.md Rev 1.1, decisions 3T5-D1...D6; config block `uncertainty_3t5`).

Study 2 rewrite. The Study 1 module (normalised conformal with a LightGBM difficulty model, GPR native
intervals, climate distance) is kept at git tag study1-final; Study 1 finding 6 (plain ranges as well
calibrated and narrower at new sites) is why this version is plain.

Deployed models (3T5-D1): the 3T.3 tuned 9-output neural network (F-D) for total cooling, EUI and lighting;
XGBoost (F-D) for peak cooling. Zone cooling is not deployed.

Prediction ranges (plain split-conformal, 3T5-D2, D3)
    Error score per calibration row:  absolute  s = |y - yhat|          range  yhat +/- q
                                      relative  s = |y - yhat| / yhat   range  yhat * (1 +/- q)
    q = the ceil((n + 1) * level)-th smallest of the n scores (finite-sample split-conformal quantile;
    infinite when that index exceeds n). Lower end clipped at 0 (every target is an energy or a load).
    The form (absolute / relative) is chosen per target and range type by the pre-registered rule:
    fewest stations with coverage outside the S7 band, then smaller median width, then absolute.

Two range types (3T5-D4) and honest testing (3T5-D5)
    standard   errors = grouped-CV out-of-fold (new designs, known stations), all 10 stations;
               tested nested by fold (calibrate on 4 folds, score the 5th).
    new_site   errors = leave-one-station-out (LOCO) out-of-fold, the 9 interpolation stations
               (Nuwara Eliya excluded, 3T1-D4); tested nested by station (calibrate on 8, score the 9th).
    A scored row never enters its own calibration (checked in tests/test_uncertainty.py).

Applicability check (3T5-D6)
    design: each of the 23 design inputs inside design_space.yaml [min, max] (tolerance = half the last
    kept decimal; n_floors integer). climate, on the 4 AC-hour indices, in this order:
        training  equal to one of the 10 training stations (Nuwara Eliya included) -> standard range
        new_site  each index inside min-max of the 9 interpolation stations           -> new-site range
        outside   otherwise (e.g. a new site colder than Diyatalawa)                  -> new-site range + warning

Library use (3T.8 builds the API on this):
    from surrogate import uncertainty as U
    cal = U.Conformal("relative").fit(y_cal, yhat_cal)
    lo, hi = cal.interval(yhat_new)
    dom = U.DomainChecker.from_training()
    flags = dom.check(designs, climate)           # design_in_domain, design_violations, climate_level, ...
    R = U.DeployedRanges.load()                   # quantiles.json written by --stage calibrate
    R.ranges(preds, flags["range_type"])          # lo/hi/width per deployed target

CLI (training split only; --dev -> outputs/uncertainty_dev/, a fixed 25 % of designs, numbers not meaningful):
    ./venv/bin/python surrogate/uncertainty.py --stage r1          # gap run: network OOF incl. lighting (~7 min)
    ./venv/bin/python surrogate/uncertainty.py --stage calibrate   # nested coverage, form rule, deployed q
    ./venv/bin/python surrogate/uncertainty.py --stage domain      # bounds, climate box, 13 station levels
    ./venv/bin/python surrogate/uncertainty.py --stage figures     # figures from the saved tables
    ./venv/bin/python surrogate/uncertainty.py --stage report      # uncertainty_report.md
    ./venv/bin/python surrogate/uncertainty.py --stage all         # all five in order
Writes surrogate/outputs/uncertainty/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from surrogate import features as FE
from surrogate.config import ALL_TARGETS, CONFIG, DATASET_SHA256, EXTRAPOLATION_STATIONS
from surrogate.paths import DATASET_DIR, DESIGN_SPACE, OUT

# ── settings: config.yaml block uncertainty_3t5 (appended 18 Dec 2026, before any 3T.5 run) ─────────

CFG = CONFIG["uncertainty_3t5"]
DEPLOYED: dict[str, dict] = {t: dict(v) for t, v in CFG["deployed"].items()}
TARGETS: list[str] = list(DEPLOYED)                         # cooling, EUI, peak cooling, lighting
NETWORK = dict(CFG["network"])
LEVEL = float(CFG["level"])
LOWER_BOUND = float(CFG["lower_bound"])
FORMS: tuple[str, ...] = tuple(CFG["forms"])
BAND: tuple[float, float] = tuple(float(v) for v in CFG["form_rule"]["band"])
RANGE_TYPES: dict[str, dict] = {k: dict(v) for k, v in CFG["range_types"].items()}
R1_CFG = dict(CFG["r1"])
DOM_CFG = dict(CFG["domain"])
CLIMATE_INPUTS: list[str] = list(FE.CLIMATE_INPUTS)        # the 4 AC-hour indices

SHORT = {"cooling_total_kwh_m2": "Total cooling", "eui_kwh_m2": "EUI", "peak_cooling_w_m2": "Peak cooling",
         "lighting_kwh_m2": "Lighting"}
UNIT = {"cooling_total_kwh_m2": "kWh/m²", "eui_kwh_m2": "kWh/m²", "peak_cooling_w_m2": "W/m²",
        "lighting_kwh_m2": "kWh/m²"}
RANGE_LABEL = {"standard": "known station, new design", "new_site": "new site (station left out)",
               "standard_at_new_site": "known-station range used at a new site",
               "new_site_at_extrapolation": "new-site range at Nuwara Eliya (beyond the tested climates)"}

if set(TARGETS) - set(ALL_TARGETS):
    raise RuntimeError(f"deployed targets {sorted(set(TARGETS) - set(ALL_TARGETS))} are not dataset targets")
if set(FORMS) - {"absolute", "relative"}:
    raise RuntimeError(f"unknown range forms {FORMS}")


# ════════════════════════════════════════════════════════════════════════════════════════════
# Prediction ranges
# ════════════════════════════════════════════════════════════════════════════════════════════

def conformal_quantile(scores, level: float = LEVEL) -> float:
    """The ceil((n + 1) * level)-th smallest score (1-based); inf when that index exceeds n."""
    s = np.asarray(scores, dtype=float).ravel()
    if s.size == 0 or not np.all(np.isfinite(s)):
        raise ValueError("conformal scores must be a non-empty array of finite numbers")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    k = math.ceil((s.size + 1) * level - 1e-12)        # guard against float noise at exact integers
    if k > s.size:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def error_scores(y, yhat, form: str) -> np.ndarray:
    """Absolute |y - yhat| or relative |y - yhat| / yhat (relative needs yhat > 0)."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    if y.shape != yhat.shape:
        raise ValueError(f"y {y.shape} and yhat {yhat.shape} differ in shape")
    err = np.abs(y - yhat)
    if form == "absolute":
        return err
    if form == "relative":
        if np.any(yhat <= 0):
            raise ValueError("relative scores need yhat > 0 for every calibration row")
        return err / yhat
    raise ValueError(f"unknown form {form!r}")


@dataclass
class Conformal:
    """Plain split-conformal range for one target: fit on calibration errors, apply to new predictions."""
    form: str = "absolute"
    level: float = LEVEL
    q: float | None = None
    n: int = 0

    def __post_init__(self):
        if self.form not in ("absolute", "relative"):
            raise ValueError(f"unknown form {self.form!r}")

    def fit(self, y, yhat) -> "Conformal":
        s = error_scores(y, yhat, self.form)
        self.q, self.n = conformal_quantile(s, self.level), int(s.size)
        return self

    def interval(self, yhat) -> tuple[np.ndarray, np.ndarray]:
        if self.q is None:
            raise RuntimeError("Conformal.fit() first")
        yhat = np.asarray(yhat, dtype=float)
        if self.form == "absolute":
            lo, hi = yhat - self.q, yhat + self.q
        else:
            lo, hi = yhat * (1.0 - self.q), yhat * (1.0 + self.q)
        return np.maximum(lo, LOWER_BOUND), hi

    def to_dict(self) -> dict:
        return {"form": self.form, "level": self.level, "q": self.q, "n": self.n}

    @classmethod
    def from_dict(cls, d: dict) -> "Conformal":
        return cls(form=d["form"], level=float(d["level"]), q=float(d["q"]), n=int(d["n"]))


def transfer_intervals(cal: pd.DataFrame, test: pd.DataFrame, outer: str, form: str,
                       level: float = LEVEL) -> pd.DataFrame:
    """Score `test` rows group by group (column `outer`); each group's range is calibrated on the `cal`
    rows whose `outer` value differs. With cal = test this is the nested evaluation (3T5-D5)."""
    for f, name in ((cal, "cal"), (test, "test")):
        missing = {"y", "yhat", outer} - set(f.columns)
        if missing:
            raise KeyError(f"{name} frame lacks {sorted(missing)}")
    parts = []
    cal_key = cal[outer].astype(str).to_numpy()
    for v, g in test.groupby(test[outer].astype(str), sort=True):
        c = cal[cal_key != v]
        if c.empty:
            raise ValueError(f"no calibration rows outside {outer} = {v}")
        m = Conformal(form, level).fit(c["y"], c["yhat"])
        lo, hi = m.interval(g["yhat"])
        parts.append(g.assign(lo=lo, hi=hi, q=m.q, calib_n=m.n, calib_excluded=v))
    out = pd.concat(parts).sort_index()
    out["covered"] = (out["y"] >= out["lo"]) & (out["y"] <= out["hi"])
    out["width"] = out["hi"] - out["lo"]
    out["rel_width_pct"] = 100.0 * out["width"] / out["yhat"].where(out["yhat"] > 0)
    out["form"] = form
    return out


def nested_intervals(frame: pd.DataFrame, outer: str, form: str, level: float = LEVEL) -> pd.DataFrame:
    return transfer_intervals(frame, frame, outer, form, level)


def coverage_by_station(iv: pd.DataFrame) -> pd.DataFrame:
    g = iv.groupby("climate_key")
    out = pd.DataFrame({"n": g.size(), "coverage": g["covered"].mean(), "median_width": g["width"].median(),
                        "median_rel_width_pct": g["rel_width_pct"].median(),
                        "mean_signed_error_pct": g.apply(lambda x: 100.0 * (x["yhat"] - x["y"]).mean() / x["y"].mean(),
                                                         include_groups=False)})
    out["outside_band"] = (out["coverage"] < BAND[0]) | (out["coverage"] > BAND[1])
    return out.reset_index()


def overall(iv: pd.DataFrame, per_station: pd.DataFrame) -> dict:
    return {"n": int(len(iv)), "coverage": float(iv["covered"].mean()),
            "median_width": float(iv["width"].median()), "median_rel_width_pct": float(iv["rel_width_pct"].median()),
            "n_stations": int(len(per_station)), "n_stations_outside_band": int(per_station["outside_band"].sum()),
            "stations_outside_band": ",".join(per_station.loc[per_station["outside_band"], "climate_key"])}


def choose_form(summaries: dict[str, dict]) -> tuple[str, str]:
    """Pre-registered rule (3T5-D3): fewest stations outside the band; then smaller median width;
    then absolute. summaries: {form: overall(...)}. Returns (form, reason)."""
    if set(summaries) != set(FORMS):
        raise ValueError(f"need one summary per form {FORMS}, got {sorted(summaries)}")
    a, r = summaries["absolute"], summaries["relative"]
    if a["n_stations_outside_band"] != r["n_stations_outside_band"]:
        win = "absolute" if a["n_stations_outside_band"] < r["n_stations_outside_band"] else "relative"
        return win, "fewer stations outside the coverage band"
    if not math.isclose(a["median_width"], r["median_width"], rel_tol=1e-9):
        win = "absolute" if a["median_width"] < r["median_width"] else "relative"
        return win, "same stations outside the band; smaller median width"
    return "absolute", "tie on both criteria; absolute by rule"


@dataclass
class DeployedRanges:
    """The deployed quantiles (quantiles.json): one Conformal per target and range type."""
    models: dict[str, dict[str, Conformal]]

    @classmethod
    def load(cls, path: Path | None = None, dev: bool = False) -> "DeployedRanges":
        path = path or out_dir(dev) / "quantiles.json"
        d = json.loads(Path(path).read_text(encoding="utf-8"))["targets"]
        return cls({t: {rt: Conformal.from_dict(v) for rt, v in d[t].items()} for t in d})

    def ranges(self, preds: pd.DataFrame, range_type) -> pd.DataFrame:
        """preds: one column per deployed target. range_type: 'standard' / 'new_site' (str or per-row
        Series, e.g. DomainChecker.check()['range_type']). Returns <t>_lo, <t>_hi, <t>_width per target."""
        rt = pd.Series(range_type, index=preds.index) if np.isscalar(range_type) else pd.Series(range_type).set_axis(preds.index)
        bad = set(rt.unique()) - set(RANGE_TYPES)
        if bad:
            raise ValueError(f"unknown range types {sorted(bad)}")
        out = pd.DataFrame(index=preds.index)
        for t, by_type in self.models.items():
            if t not in preds.columns:
                continue
            lo = np.full(len(preds), np.nan)
            hi = np.full(len(preds), np.nan)
            for name, m in by_type.items():
                sel = (rt == name).to_numpy()
                if sel.any():
                    lo[sel], hi[sel] = m.interval(preds.loc[sel, t].to_numpy(float))
            out[f"{t}_lo"], out[f"{t}_hi"], out[f"{t}_width"] = lo, hi, hi - lo
        return out


# ════════════════════════════════════════════════════════════════════════════════════════════
# Applicability (domain) check
# ════════════════════════════════════════════════════════════════════════════════════════════

class DomainError(ValueError):
    """A design outside design_space.yaml (refused by the strict API)."""


def design_bounds(path=DESIGN_SPACE) -> pd.DataFrame:
    """min, max, tolerance (half the last kept decimal), integer flag per design input, FE.DESIGN_INPUTS order."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["continuous_parameters"]
    missing = [c for c in FE.DESIGN_INPUTS if c not in spec]
    if missing:
        raise KeyError(f"design_space.yaml lacks {missing}")
    if DOM_CFG["design_tolerance"] != "half_last_decimal":
        raise ValueError(f"unknown design tolerance rule {DOM_CFG['design_tolerance']!r}")
    rows = [{"input": c, "min": float(spec[c]["min"]), "max": float(spec[c]["max"]),
             "tol": 0.5 * 10.0 ** (-int(spec[c]["decimals"])), "integer": spec[c].get("type") == "integer"}
            for c in FE.DESIGN_INPUTS]
    return pd.DataFrame(rows).set_index("input")


@dataclass
class DomainChecker:
    bounds: pd.DataFrame                   # design_bounds()
    stations: pd.DataFrame                 # index climate_key, the 4 climate inputs (10 training stations)
    box_stations: tuple[str, ...]          # stations whose min-max forms the climate box (9 interpolation)

    @classmethod
    def from_training(cls) -> "DomainChecker":
        from surrogate import cv
        df, _ = cv.load_training()
        return cls.from_frame(df)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "DomainChecker":
        g = df.groupby("climate_key")[CLIMATE_INPUTS]
        if (g.nunique() > 1).any().any():
            raise AssertionError("a station has more than one value of a climate input")
        stations = g.first().astype(float)
        if DOM_CFG["box_stations"] != "interpolation":
            raise ValueError(f"unknown box rule {DOM_CFG['box_stations']!r}")
        box = tuple(s for s in stations.index.astype(str) if s not in EXTRAPOLATION_STATIONS)
        return cls(design_bounds(), stations, box)

    @property
    def box(self) -> pd.DataFrame:
        b = self.stations.loc[list(self.box_stations), CLIMATE_INPUTS]
        return pd.DataFrame({"min": b.min(), "max": b.max(),
                             "min_station": b.idxmin(), "max_station": b.idxmax()})

    # -- design --
    def design_violations(self, designs: pd.DataFrame) -> pd.Series:
        """Per row: comma-separated inputs outside design_space.yaml ('' if inside)."""
        D = pd.DataFrame(designs)
        missing = [c for c in FE.DESIGN_INPUTS if c not in D.columns]
        if missing:
            raise KeyError(f"design inputs missing: {missing}")
        bad = pd.DataFrame(False, index=D.index, columns=FE.DESIGN_INPUTS)
        for c, b in self.bounds.iterrows():
            v = pd.to_numeric(D[c], errors="coerce").astype(float)
            out = ~np.isfinite(v) | (v < b["min"] - b["tol"]) | (v > b["max"] + b["tol"])
            if b["integer"]:
                out |= (v - np.round(v)).abs() > 1e-9
            bad[c] = out
        return bad.apply(lambda r: ",".join(r.index[r.to_numpy()]), axis=1)

    def require_in_domain(self, designs: pd.DataFrame) -> None:
        v = self.design_violations(designs)
        if (v != "").any():
            first = v[v != ""]
            raise DomainError(f"{len(first)} design(s) outside design_space.yaml, e.g. row "
                              f"{first.index[0]}: {first.iloc[0]}")

    # -- climate --
    def training_match(self, C: pd.DataFrame) -> pd.Series:
        """Training station whose 4 indices equal the row's (relative tolerance), else ''."""
        rtol = float(DOM_CFG["training_match_rtol"])
        X = C[CLIMATE_INPUTS].to_numpy(float)
        S = self.stations[CLIMATE_INPUTS].to_numpy(float)
        close = np.all(np.abs(X[:, None, :] - S[None, :, :]) <= rtol * np.abs(S[None, :, :]) + 1e-12, axis=2)
        keys = self.stations.index.astype(str).to_numpy()
        return pd.Series([keys[r.argmax()] if r.any() else "" for r in close], index=C.index)

    def climate_outside(self, C: pd.DataFrame) -> pd.Series:
        """Per row: comma-separated climate inputs outside the box ('' if inside)."""
        b = self.box
        bad = pd.DataFrame({c: (C[c].astype(float) < b.at[c, "min"]) | (C[c].astype(float) > b.at[c, "max"])
                            for c in CLIMATE_INPUTS}, index=C.index)
        return bad.apply(lambda r: ",".join(r.index[r.to_numpy()]), axis=1)

    def check(self, designs: pd.DataFrame, climate=None) -> pd.DataFrame:
        """One row per design: design_in_domain, design_violations, climate_level (training / new_site /
        outside), training_station, climate_outside (inputs outside the box), range_type (standard /
        new_site), warning (True for an outside climate).

        climate: dict / Series (one site for every row) or a DataFrame aligned with `designs`, holding the
        4 AC-hour indices. If None, taken from `designs`."""
        D = pd.DataFrame(designs)
        if climate is None:
            C = D
        elif isinstance(climate, pd.DataFrame):
            if len(climate) != len(D):
                raise ValueError("climate frame must have one row per design")
            C = climate.set_axis(D.index)
        else:
            C = pd.DataFrame([dict(climate)] * len(D), index=D.index)
        missing = [c for c in CLIMATE_INPUTS if c not in C.columns]
        if missing:
            raise KeyError(f"climate inputs missing: {missing}")
        viol = self.design_violations(D)
        match = self.training_match(C)
        outside = self.climate_outside(C)
        level = np.where(match != "", "training", np.where(outside == "", "new_site", "outside"))
        rtype = np.where(level == "training", "standard", "new_site")
        return pd.DataFrame({"design_in_domain": viol == "", "design_violations": viol, "climate_level": level,
                             "training_station": match, "climate_outside": outside.where(level != "training", ""),
                             "range_type": rtype, "warning": level == "outside"}, index=D.index)

    # -- persistence (3T.8) --
    def to_dict(self) -> dict:
        return {"bounds": self.bounds.reset_index().to_dict(orient="records"),
                "stations": self.stations.reset_index().to_dict(orient="records"),
                "box_stations": list(self.box_stations), "climate_inputs": CLIMATE_INPUTS,
                "box": self.box.reset_index(names="input").to_dict(orient="records")}

    @classmethod
    def from_dict(cls, d: dict) -> "DomainChecker":
        return cls(pd.DataFrame(d["bounds"]).set_index("input"),
                   pd.DataFrame(d["stations"]).set_index("climate_key")[CLIMATE_INPUTS],
                   tuple(d["box_stations"]))


# ════════════════════════════════════════════════════════════════════════════════════════════
# CLI stages
# ════════════════════════════════════════════════════════════════════════════════════════════

R1_FILE = "oof_r1_{scheme}.csv.gz"
OOF_COLS = ["run_id", "design_id", "climate_key", "fold", "y", "yhat"]


def out_dir(dev: bool) -> Path:
    d = OUT / ("uncertainty_dev" if dev else "uncertainty")
    d.mkdir(parents=True, exist_ok=True)
    return d


def record_stage(d: Path, stage: str, info: dict, dev: bool):
    from surrogate import benchmark as B
    path = d / "uncertainty_result.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    data["stages"][stage] = {"official": not dev, "dev": dev, "created_utc": datetime.now(timezone.utc).isoformat(),
                             "dataset_sha256_training": DATASET_SHA256["training"], "config_md5": B.config_md5(),
                             "environment": B.environment(), **info}
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def interpolation_stations(df: pd.DataFrame) -> list[str]:
    return sorted(s for s in df["climate_key"].astype(str).unique() if s not in EXTRAPOLATION_STATIONS)


# ── stage r1: gap run ─────────────────────────────────────────────────────────────────────────

def network_params(dev: bool) -> dict:
    """The 3T.3 tuned settings of the 9-output network (study mlp__all, F-D). Dev without tuned settings:
    the dev defaults of benchmark.py (numbers not meaningful)."""
    from surrogate import benchmark as B
    if NETWORK["outputs"] != "all" or NETWORK["study"] != "mlp__all":
        raise ValueError("uncertainty_3t5.network must be the 3T.3 9-output network (mlp__all, outputs all)")
    from surrogate.config import PRIMARY_TARGETS
    return B.tuned_params_for("mlp", PRIMARY_TARGETS, dev, allow_missing=dev, feature_set=NETWORK["feature_set"])[None]


def reproduction_check(new: pd.DataFrame, saved: pd.DataFrame, targets: list[str], rtol: float) -> dict:
    """Max relative difference between the new and the saved yhat of `targets` (matched on run_id)."""
    res = {}
    for t in targets:
        a = new[new.target == t].set_index("run_id")["yhat"]
        b = saved[saved.target == t].set_index("run_id")["yhat"]
        if len(a) != len(b) or set(a.index) != set(b.index):
            res[t] = {"ok": False, "reason": f"row sets differ ({len(a)} new vs {len(b)} saved)"}
            continue
        rel = (a - b.reindex(a.index)).abs() / b.reindex(a.index).abs().clip(lower=1e-12)
        res[t] = {"ok": bool(rel.max() <= rtol), "max_rel_diff": float(rel.max()), "n": int(len(a))}
    return res


def stage_r1(dev: bool, log=print) -> dict:
    from surrogate import benchmark as B, cv
    df, F = B.load(dev)
    X = F[FE.feature_set(NETWORK["feature_set"])]
    params = network_params(dev)
    d = out_dir(dev)
    folds = {"grouped": cv.grouped_folds(df), "loco": cv.loco_folds(df)}
    info = {"params": params, "feature_set": NETWORK["feature_set"], "n_inputs": int(X.shape[1]), "schemes": {}}
    for scheme in R1_CFG["schemes"]:
        t0 = time.time()
        oof = B.oof_for("mlp", {None: params}, df, X, ALL_TARGETS, folds[scheme], scheme)
        oof = oof.assign(model="mlp", feature_set=NETWORK["feature_set"])
        oof.to_csv(d / R1_FILE.format(scheme=scheme), index=False)
        rec = {"seconds": round(time.time() - t0, 1), "rows": int(len(oof))}
        if dev:
            rec["reproduction"] = "skipped in dev (saved 3T.3 predictions are official full-data fits)"
        else:
            saved = pd.read_csv(OUT / "benchmark" / f"oof_selected_{scheme}.csv.gz")
            saved = saved[(saved.model == "mlp") & (saved.feature_set == NETWORK["feature_set"])]
            rec["reproduction"] = reproduction_check(oof, saved, list(R1_CFG["reproduce"]), float(R1_CFG["rtol"]))
        from surrogate import metrics as M
        lt = oof[oof.target == "lighting_kwh_m2"]
        if scheme == "grouped":
            s, _ = M.summarise(lt)
            rec["lighting_design_skill"] = float(s["design_skill"].iloc[0])
        else:
            rec["lighting_station_bias_pct"] = {k: M.bias_pct(g["y"], g["yhat"]) for k, g in lt.groupby("climate_key")}
        info["schemes"][scheme] = rec
        log(f"  r1 {scheme:7s} {rec['seconds']:6.0f} s  {len(oof)} rows"
            + (f"  lighting design skill {rec['lighting_design_skill']:.3f}" if "lighting_design_skill" in rec else ""))
        if not dev:
            for t, r in rec["reproduction"].items():
                log(f"     reproduces {t}: {'yes' if r['ok'] else 'NO'}  {r}")
    record_stage(d, "r1", info, dev)
    if not dev:
        failed = [f"{s}/{t}" for s, r in info["schemes"].items() for t, v in r["reproduction"].items() if not v["ok"]]
        if failed:
            raise SystemExit(f"R1 does not reproduce the saved 3T.3 predictions for {failed}: STOP and report "
                             "(the network would not be the deployed model).")
    return info


# ── stage calibrate ───────────────────────────────────────────────────────────────────────────

def errors_frame(target: str, scheme: str, dev: bool, runs: set | None = None) -> pd.DataFrame:
    """Out-of-fold predictions of the DEPLOYED model for one target and scheme (grouped / loco)."""
    spec = DEPLOYED[target]
    if spec["oof"] == "benchmark":
        path = OUT / "benchmark" / f"oof_selected_{scheme}.csv.gz"        # official 3T.3 file, also in dev
    elif spec["oof"] == "r1":
        path = out_dir(dev) / R1_FILE.format(scheme=scheme)
    else:
        raise ValueError(f"{target}: unknown oof source {spec['oof']!r}")
    if not path.exists():
        raise SystemExit(f"missing {path}" + (" - run --stage r1 first" if spec["oof"] == "r1" else ""))
    f = pd.read_csv(path)
    f = f[(f.target == target) & (f.model == spec["model"]) & (f.feature_set == spec["feature_set"])]
    if runs is not None:
        f = f[f["run_id"].isin(runs)]
    f = f[OOF_COLS].copy()
    f["fold"] = f["fold"].astype(str)
    f["climate_key"] = f["climate_key"].astype(str)
    if f.empty or f["run_id"].duplicated().any():
        raise RuntimeError(f"{target}/{scheme}: {len(f)} rows, duplicates {int(f['run_id'].duplicated().sum())}")
    if runs is not None and set(f["run_id"]) != set(runs):
        raise RuntimeError(f"{target}/{scheme}: {len(f)} rows do not cover the {len(runs)} training rows")
    return f.reset_index(drop=True)


def _per_station_rows(iv: pd.DataFrame, target: str, range_type: str, form: str, chosen: bool) -> pd.DataFrame:
    ps = coverage_by_station(iv)
    return ps.assign(target=target, range_type=range_type, form=form, chosen=chosen)


def stage_calibrate(dev: bool, log=print) -> dict:
    from surrogate import benchmark as B
    df, _ = B.load(dev)
    runs = set(df["run_id"])
    interp = interpolation_stations(df)
    extrap = sorted(set(df["climate_key"].astype(str)) - set(interp))
    d = out_dir(dev)
    per_station, table, ivs, quantiles, choice = [], [], [], {}, {}
    for t in TARGETS:
        G = errors_frame(t, "grouped", dev, runs)
        Lall = errors_frame(t, "loco", dev, runs)
        Li = Lall[Lall["climate_key"].isin(interp)].reset_index(drop=True)
        Lx = Lall[Lall["climate_key"].isin(extrap)].reset_index(drop=True)
        frames = {"standard": (G, RANGE_TYPES["standard"]["nested_outer"]),
                  "new_site": (Li, RANGE_TYPES["new_site"]["nested_outer"])}
        quantiles[t], choice[t] = {}, {}
        for rt, (fr, outer) in frames.items():
            evals = {}
            for form in FORMS:
                iv = nested_intervals(fr, outer, form)
                ps = coverage_by_station(iv)
                evals[form] = (iv, ps, overall(iv, ps))
            form, reason = choose_form({f: e[2] for f, e in evals.items()})
            choice[t][rt] = {"form": form, "reason": reason,
                             "candidates": {f: e[2] for f, e in evals.items()}}
            for f, (iv, ps, ov) in evals.items():
                per_station.append(_per_station_rows(iv, t, rt, f, f == form))
                table.append({"target": t, "range_type": rt, "form": f, "chosen": f == form, **ov})
            ivs.append(evals[form][0].assign(target=t, range_type=rt))
            quantiles[t][rt] = Conformal(form).fit(fr["y"], fr["yhat"]).to_dict()      # deployed: all rows
        # reports (no effect on any choice)
        reps = {}
        if CFG["reports"].get("standard_at_new_site"):
            reps["standard_at_new_site"] = transfer_intervals(G, Li, "climate_key", choice[t]["standard"]["form"])
        if CFG["reports"].get("new_site_at_extrapolation") and len(Lx):
            m = Conformal(choice[t]["new_site"]["form"]).fit(Li["y"], Li["yhat"])
            lo, hi = m.interval(Lx["yhat"])
            iv = Lx.assign(lo=lo, hi=hi, q=m.q, calib_n=m.n, calib_excluded="")
            iv["covered"] = (iv["y"] >= iv["lo"]) & (iv["y"] <= iv["hi"])
            iv["width"] = iv["hi"] - iv["lo"]
            iv["rel_width_pct"] = 100.0 * iv["width"] / iv["yhat"].where(iv["yhat"] > 0)
            iv["form"] = m.form
            reps["new_site_at_extrapolation"] = iv
        for rt, iv in reps.items():
            ps = coverage_by_station(iv)
            per_station.append(_per_station_rows(iv, t, rt, str(iv["form"].iloc[0]), True))
            table.append({"target": t, "range_type": rt, "form": str(iv["form"].iloc[0]), "chosen": True,
                          **overall(iv, ps)})
            ivs.append(iv.assign(target=t, range_type=rt))
        std = next(r for r in table if r["target"] == t and r["range_type"] == "standard" and r["chosen"])
        new = next(r for r in table if r["target"] == t and r["range_type"] == "new_site" and r["chosen"])
        log(f"  {SHORT[t]:13s} standard {choice[t]['standard']['form']:8s} coverage {std['coverage']:.3f} "
            f"width {std['median_rel_width_pct']:5.1f}% ({std['n_stations_outside_band']} stations outside)   "
            f"new site {choice[t]['new_site']['form']:8s} coverage {new['coverage']:.3f} "
            f"width {new['median_rel_width_pct']:5.1f}% ({new['n_stations_outside_band']} outside)")
    pd.concat(per_station, ignore_index=True).to_csv(d / "coverage_per_station.csv", index=False)
    pd.DataFrame(table).to_csv(d / "coverage_table.csv", index=False)
    keep = ["target", "range_type", "form", "run_id", "design_id", "climate_key", "fold", "y", "yhat", "lo", "hi",
            "covered", "width", "rel_width_pct", "calib_n"]
    pd.concat(ivs, ignore_index=True)[keep].to_csv(d / "intervals_nested.csv.gz", index=False)
    band = tuple(CFG["s7_preview"]["band"])
    s7 = {t: {"coverage": next(r["coverage"] for r in table if r["target"] == t and r["range_type"] == "standard"
                               and r["chosen"])} for t in TARGETS}
    for v in s7.values():
        v["inside_band"] = band[0] <= v["coverage"] <= band[1]
    qjson = {"level": LEVEL, "lower_bound": LOWER_BOUND, "deployed": DEPLOYED, "targets": quantiles,
             "interpolation_stations": interp, "created_utc": datetime.now(timezone.utc).isoformat(), "dev": dev}
    (d / "quantiles.json").write_text(json.dumps(qjson, indent=2, default=float), encoding="utf-8")
    record_stage(d, "calibrate", {"choice": choice, "quantiles": quantiles, "s7_preview": s7,
                                  "interpolation_stations": interp, "extrapolation_stations": extrap}, dev)
    return {"choice": choice, "quantiles": quantiles, "s7_preview": s7}


# ── stage domain ──────────────────────────────────────────────────────────────────────────────

def heldout_station_climates() -> pd.DataFrame:
    """Climate inputs of the held-out stations: ONLY climate_key and the 4 indices are read from the
    holdout file (no design inputs, no results; the holdout is scored once, in 3T.7)."""
    from surrogate import cv
    h = pd.read_csv(DATASET_DIR / "dataset_holdout.csv", usecols=["climate_key", *CLIMATE_INPUTS])
    df, _ = cv.load_training()
    h = h[~h["climate_key"].isin(set(df["climate_key"]))]
    return h.groupby("climate_key")[CLIMATE_INPUTS].first()


def stage_domain(dev: bool, log=print) -> dict:
    from surrogate import benchmark as B
    df, _ = B.load(dev)
    dom = DomainChecker.from_frame(df)
    viol = dom.design_violations(df[FE.DESIGN_INPUTS])
    n_out = int((viol != "").sum())
    if n_out:
        raise AssertionError(f"{n_out} training designs fall outside design_space.yaml, e.g. {viol[viol != ''].iloc[0]}")
    sites = pd.concat([dom.stations.assign(role="training"),
                       heldout_station_climates().assign(role="held-out")])
    sites.index.name = "climate_key"
    dummy = pd.DataFrame([df[FE.DESIGN_INPUTS].iloc[0]] * len(sites), index=sites.index)
    chk = dom.check(dummy, sites[CLIMATE_INPUTS])
    table = sites.join(chk[["climate_level", "training_station", "climate_outside", "range_type", "warning"]])
    # what each station would be if it were a NEW site (its own training row not counted)
    outside_box = dom.climate_outside(sites[CLIMATE_INPUTS])
    table["level_as_new_site"] = np.where(outside_box == "", "new_site", "outside")
    table["climate_outside"] = outside_box.to_numpy()          # shown for training stations too (Nuwara Eliya)
    d = out_dir(dev)
    table.reset_index().to_csv(d / "domain_stations.csv", index=False)
    out = {"checker": dom.to_dict(), "training_designs_outside": n_out,
           "stations": table.reset_index()[["climate_key", "role", "climate_level", "level_as_new_site",
                                            "climate_outside"]].to_dict(orient="records")}
    (d / "domain.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    record_stage(d, "domain", {"box": dom.box.reset_index(names="input").to_dict(orient="records"),
                               "stations": out["stations"]}, dev)
    for k, r in table.iterrows():
        log(f"  {k:13s} {r['role']:9s} level {r['climate_level']:9s} as a new site: {r['level_as_new_site']:9s}"
            f"{'  outside on ' + r['climate_outside'] if r['climate_outside'] else ''}")
    return out


# ── stage report ──────────────────────────────────────────────────────────────────────────────

def _fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def write_report(dev: bool) -> Path:
    d = out_dir(dev)
    res = json.loads((d / "uncertainty_result.json").read_text(encoding="utf-8"))["stages"]
    tab = pd.read_csv(d / "coverage_table.csv")
    ps = pd.read_csv(d / "coverage_per_station.csv")
    dom = pd.read_csv(d / "domain_stations.csv")
    q = json.loads((d / "quantiles.json").read_text(encoding="utf-8"))
    L = [f"# Prediction ranges and applicability check (3T.5){' — DEV, numbers not meaningful' if dev else ''}", "",
         f"Built {datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC, dataset sha256 "
         f"`{DATASET_SHA256['training'][:12]}…`, config MD5 `{res['calibrate']['config_md5'][:8]}…`. "
         f"Level {LEVEL:.0%}; plain split-conformal; coverage band {BAND[0]:.2f}–{BAND[1]:.2f} (gate S7, judged in 3T.7).", ""]
    if "r1" in res:
        r1 = res["r1"]["schemes"]
        L += ["## 1. Gap run (network out-of-fold predictions incl. lighting)", ""]
        for s, r in r1.items():
            L.append(f"- {s}: {r['rows']} rows, {r['seconds']:.0f} s; reproduction: "
                     + (r["reproduction"] if isinstance(r["reproduction"], str)
                        else ", ".join(f"{k} {'yes' if v['ok'] else 'NO'} (max rel. diff {v.get('max_rel_diff', float('nan')):.1e})"
                                       for k, v in r["reproduction"].items())))
        if "lighting_design_skill" in r1.get("grouped", {}):
            L.append(f"- Lighting, grouped design skill: {r1['grouped']['lighting_design_skill']:.3f}")
        L.append("")
    L += ["## 2. Chosen form and deployed quantiles", "",
          "| Target | Range type | Form (reason) | q | Coverage (nested) | Median width | Stations outside band |",
          "|---|---|---|---|---|---|---|"]
    ch = res["calibrate"]["choice"]
    for t in TARGETS:
        for rt in RANGE_TYPES:
            r = tab[(tab.target == t) & (tab.range_type == rt) & tab.chosen].iloc[0]
            qq = q["targets"][t][rt]
            qtxt = f"± {qq['q']:.1%}" if qq["form"] == "relative" else f"± {qq['q']:.2f} {UNIT[t]}"
            L.append(f"| {SHORT[t]} | {RANGE_LABEL[rt]} | {r['form']} ({ch[t][rt]['reason']}) | {qtxt} | "
                     f"{r['coverage']:.3f} | {r['median_width']:.2f} {UNIT[t]} ({r['median_rel_width_pct']:.1f} %) | "
                     f"{int(r['n_stations_outside_band'])}/{int(r['n_stations'])}"
                     f"{' (' + r['stations_outside_band'] + ')' if isinstance(r['stations_outside_band'], str) and r['stations_outside_band'] else ''} |")
    L += ["", "## 3. Both forms (nested evaluation)", "",
          "| Target | Range type | Form | Coverage | Median width | Median width % | Stations outside band |",
          "|---|---|---|---|---|---|---|"]
    for _, r in tab[tab.range_type.isin(list(RANGE_TYPES))].iterrows():
        L.append(f"| {SHORT[r['target']]} | {RANGE_LABEL[r['range_type']]} | {r['form']}{' ✓' if r['chosen'] else ''} | "
                 f"{r['coverage']:.3f} | {r['median_width']:.2f} | {r['median_rel_width_pct']:.1f} | "
                 f"{int(r['n_stations_outside_band'])}/{int(r['n_stations'])} |")
    L += ["", "## 4. Coverage per station (chosen form)", ""]
    for rt in [*RANGE_TYPES, "standard_at_new_site", "new_site_at_extrapolation"]:
        sub = ps[(ps.range_type == rt) & ps.chosen]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="climate_key", columns="target", values="coverage")
        piv = piv[[t for t in TARGETS if t in piv.columns]]
        L += [f"**{RANGE_LABEL[rt]}**", "", "| Station | " + " | ".join(SHORT[t] for t in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
        for k, row in piv.iterrows():
            L.append(f"| {k} | " + " | ".join(_fmt(v) for v in row) + " |")
        L.append("")
    s7 = res["calibrate"]["s7_preview"]
    L += ["## 5. S7 preview (CV stage; binding test on the holdout in 3T.7)", ""]
    for t, v in s7.items():
        L.append(f"- {SHORT[t]}: standard-range coverage {v['coverage']:.3f} → "
                 f"{'inside' if v['inside_band'] else 'OUTSIDE'} {BAND[0]:.2f}–{BAND[1]:.2f}")
    L += ["", "## 6. Applicability check", "", "| Station | Role | Level | Level as a new site | Outside the box on |",
          "|---|---|---|---|---|"]
    for _, r in dom.iterrows():
        L.append(f"| {r['climate_key']} | {r['role']} | {r['climate_level']} | {r['level_as_new_site']} | "
                 f"{r['climate_outside'] if isinstance(r['climate_outside'], str) else ''} |")
    path = d / "uncertainty_report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ── main ──────────────────────────────────────────────────────────────────────────────────────

STAGES = ("r1", "calibrate", "domain", "figures", "report")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    ap.add_argument("--dev", action="store_true", help="25 %% of designs, small network; numbers not meaningful")
    a = ap.parse_args(argv)
    stages = STAGES if a.stage == "all" else (a.stage,)
    for s in stages:
        t0 = time.time()
        print(f"[3T.5] stage {s}{' (DEV)' if a.dev else ''}", flush=True)
        if s == "r1":
            stage_r1(a.dev)
        elif s == "calibrate":
            stage_calibrate(a.dev)
        elif s == "domain":
            stage_domain(a.dev)
        elif s == "figures":
            from surrogate import uncertainty_figures as UF
            for p in UF.make_all(out_dir(a.dev)):
                print(f"  wrote {p.name}")
        elif s == "report":
            print(f"  wrote {write_report(a.dev)}")
        print(f"  done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
