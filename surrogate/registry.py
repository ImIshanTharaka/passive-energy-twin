#!/usr/bin/env python3
"""
registry.py - 3T.8: the deployed surrogate behind one front door
(claude/Phase3T.8_Execution_Plan.md, decisions 3T8-D1...D6, approved by Ishan 22 Dec 2026).
Study 1's version (4 model objects, 10 targets) is kept at tag study1-final.

In plain words
    Phase 4 (optimiser) and Phase 5 (web service) use only this module:

        from surrogate.registry import Surrogate, Site
        s = Surrogate.load()                                # checks the SHA-256 of both model files
        res = s.predict(designs, "colombo")                 # 4 outputs + 90 % ranges + flags + messages
        res = s.predict(designs, Site.from_epw("x.epw"))    # any other site, from its weather file
        Y = s.predict_values(designs, "colombo")            # fast path for the optimiser: NumPy array n x 4

    Nothing is fitted here. The two 3T.6 models, the 3T.5 ranges and the 3T.5 domain check are packaged exactly
    as tested in 3T.7 (test_registry compares them with final_test.ToolPath).
        design outside design_space.yaml      refused (DesignError); strict=False predicts and flags
        climate outside the tested box        warned, new-site ranges
        weather file from outside Sri Lanka   warned

CLI (official on the Mac; --dev writes outputs/registry_dev/, never a result)
    ./venv/bin/python surrogate/registry.py --stage build [--dev]   # writes registry.json
    ./venv/bin/python surrogate/registry.py --stage check [--dev]   # self-checks + speed -> registry_report.md

Guards: no research script is imported at module level or by load / predict; no dataset split is read except the
training designs used as timing input by `check`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import features as FE
from surrogate import uncertainty as U
from surrogate.config import CONFIG, CONFIG_PATH, DATASET_SHA256
from surrogate.paths import OUT, PROJECT_ROOT

# ── settings: config.yaml block registry_3t8 ────────────────────────────────────────────────────

CFG = CONFIG["registry_3t8"]
TARGETS: list[str] = list(CFG["targets"])
OBJECTS: tuple[str, ...] = tuple(CFG["objects"])
LEVEL = float(CFG["range_level"])
CHUNK = int(CFG["predict_chunk_rows"])
STRICT = bool(CFG["strict_default"])
COUNTRY = str(CFG["country_code"])
UNITS = {t: U.UNIT[t] for t in TARGETS}
REGISTRY_PATH = PROJECT_ROOT / CFG["registry_file"]
MODELS_DIR = REGISTRY_PATH.parent
TESTED = CONFIG["final_test_3t7"]["inputs"]                 # hashes of the files tested in 3T.7
S8 = CONFIG["gate"]["S8"]

if sorted(TARGETS) != sorted(U.TARGETS) or LEVEL != U.LEVEL:
    raise RuntimeError("registry_3t8 must list the 4 deployed targets and the calibrated range level")


class RegistryError(RuntimeError):
    """A registry file is missing, changed or inconsistent."""


class DesignError(U.DomainError):
    """A design outside design_space.yaml (strict mode); the message is the agreed user text."""


# ── small helpers ───────────────────────────────────────────────────────────────────────────────

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment() -> dict:
    import importlib
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for name, mod in (("numpy", "numpy"), ("pandas", "pandas"), ("scikit-learn", "sklearn"),
                      ("xgboost", "xgboost"), ("torch", "torch")):
        env[name] = importlib.import_module(mod).__version__
    return env


def git_state() -> dict:
    def run(*args) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.rstrip("\n") if r.returncode == 0 else None
    status = run("status", "--porcelain", "--", "surrogate", "simulation")
    changed = None if status is None else [ln[3:] for ln in status.splitlines()
                                           if ln and not ln[3:].startswith("surrogate/outputs/")]
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_code": changed}


def _check_versions(recorded: dict) -> None:
    """Saved models depend on library versions: warn if they differ from the build."""
    now = environment()
    diff = {k: (v, now[k]) for k, v in recorded.items()
            if k in now and k not in ("python", "platform") and v.split("+")[0] != now[k].split("+")[0]}
    if diff:
        warnings.warn(f"library versions differ from the registry build {diff}: predictions may change",
                      RuntimeWarning, stacklevel=3)


# ── site ────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Site:
    """One place: the 4 AC-hour climate inputs and, if known, the country code of its weather file."""
    name: str
    climate: dict
    country: str | None = None
    source: str = "values"                                   # station | epw_file | values

    def __post_init__(self):
        missing = [c for c in FE.CLIMATE_INPUTS if c not in self.climate]
        if missing:
            raise KeyError(f"site {self.name!r}: climate inputs missing {missing}")
        vals = {c: float(self.climate[c]) for c in FE.CLIMATE_INPUTS}
        if not all(np.isfinite(v) for v in vals.values()):
            raise ValueError(f"site {self.name!r}: non-finite climate input")
        object.__setattr__(self, "climate", vals)

    @classmethod
    def from_epw(cls, path: str | Path, name: str | None = None) -> "Site":
        """Any site from its weather file, with the same code that built the training data. Refuses a file the
        parser rejects or one that declares holidays / daylight saving."""
        from climate.ac_indices import indices_from_epw
        from climate.epw_parser import parse_epw
        epw = parse_epw(Path(path))
        return cls(name=name or epw.location.city, climate=indices_from_epw(epw),
                   country=epw.location.country, source="epw_file")


# ── result ──────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Prediction:
    """What Surrogate.predict returns; tables have one row per design and one column per target."""
    values: pd.DataFrame
    lower: pd.DataFrame                                      # 90 % range, never below 0
    upper: pd.DataFrame
    flags: pd.DataFrame                                      # design_in_domain, design_violations
    site: dict                                               # name, level, range_type, warning, ...
    messages: list[str]                                      # agreed user texts for this site
    level: float = LEVEL
    units: dict = field(default_factory=lambda: dict(UNITS))

    def to_frame(self) -> pd.DataFrame:
        """One table: <target>, <target>_lo, <target>_hi, then the design flags."""
        cols = {}
        for t in self.values.columns:
            cols[t], cols[f"{t}_lo"], cols[f"{t}_hi"] = self.values[t], self.lower[t], self.upper[t]
        return pd.concat([pd.DataFrame(cols, index=self.values.index), self.flags], axis=1)

    def to_dict(self) -> dict:
        """JSON-ready (Phase 5 response body)."""
        return {"level": self.level, "units": self.units, "site": self.site, "messages": self.messages,
                "designs": json.loads(self.to_frame().to_json(orient="records", double_precision=10))}


# ── the surrogate ───────────────────────────────────────────────────────────────────────────────

class Surrogate:
    """The deployed surrogate. Create it with Surrogate.load()."""

    TARGETS = TARGETS

    def __init__(self, objects: dict, info: dict):
        self.objects, self.registry = objects, info
        self.ranges = U.DeployedRanges({t: {rt: U.Conformal.from_dict(v) for rt, v in d.items()}
                                        for t, d in info["ranges"].items()})
        self.checker = U.DomainChecker.from_dict(info["domain"])
        self.stations = pd.DataFrame(info["stations"]).set_index("climate_key")
        self.columns: list[str] = list(info["feature_columns"])
        self.messages: dict = info["messages"]
        self.readable: dict = info["readable_names"]

    @classmethod
    def load(cls, registry_path: str | Path | None = None) -> "Surrogate":
        """Read registry.json and the two model files beside it (SHA-256 checked). No dataset or EPW is read."""
        path = Path(registry_path or REGISTRY_PATH)
        if not path.exists():
            raise RegistryError(f"{path} not found: run `registry.py --stage build`")
        info = json.loads(path.read_text(encoding="utf-8"))
        if info["feature_columns"] != FE.feature_set(info["feature_set"]):
            raise RegistryError("features.py builds other columns than the packaged models use")
        from surrogate.mlp import _torch
        _torch()                                             # safe OpenMP import order before unpickling
        objects = {}
        for name, rec in info["files"].items():
            blob_path = path.parent / rec["file"]
            if not blob_path.exists():
                raise RegistryError(f"{rec['file']} is missing")
            blob = blob_path.read_bytes()
            if hashlib.sha256(blob).hexdigest() != rec["sha256"]:
                raise RegistryError(f"{rec['file']} differs from {path.name} (SHA-256): file changed?")
            objects[name] = pickle.loads(blob)
        _check_versions(info["environment"])
        return cls(objects, info)

    # -- sites ----------------------------------------------------------------------------------
    @property
    def site_names(self) -> dict[str, str]:
        """key -> display name of the 13 stations."""
        return self.stations["name"].to_dict()

    def site(self, key: str) -> Site:
        if key not in self.stations.index:
            raise KeyError(f"unknown station {key!r}; have {sorted(self.stations.index)}. "
                           "Use Site.from_epw(path) for any other site")
        row = self.stations.loc[key]
        return Site(name=row["name"], climate=row[FE.CLIMATE_INPUTS].to_dict(), country=COUNTRY, source="station")

    def site_status(self, site: Site | str) -> dict:
        """Level (training / new_site / outside), range type, warning flag and the agreed messages."""
        site = self.site(site) if isinstance(site, str) else site
        C = pd.DataFrame([site.climate])
        station = self.checker.training_match(C).iloc[0]
        outside = [] if station else [c for c in self.checker.climate_outside(C).iloc[0].split(",") if c]
        level = "training" if station else ("outside" if outside else "new_site")
        foreign = site.country is not None and site.country.upper() != COUNTRY
        msg = [self.messages["foreign"]] if foreign else []
        if level == "training":
            msg.append(self.messages["known_station"])
        else:
            text = self.messages[level]
            if outside:
                text = text.format(inputs=", ".join(self.readable[c] for c in outside))
            msg += [text, self.messages["peak_note"]]
        return {"name": site.name, "source": site.source, "country": site.country, "level": level,
                "range_type": "standard" if level == "training" else "new_site",
                "training_station": station or None, "climate_outside": outside, "foreign": foreign,
                "warning": foreign or level == "outside", "climate": dict(site.climate), "messages": msg}

    # -- designs --------------------------------------------------------------------------------
    def bounds(self) -> pd.DataFrame:
        """The 23 design inputs: min, max, integer (design_space.yaml) - the optimiser's search box."""
        return self.checker.bounds.loc[FE.DESIGN_INPUTS, ["min", "max", "integer"]].copy()

    @staticmethod
    def designs_frame(designs) -> pd.DataFrame:
        """One dict / Series, a list of dicts or a DataFrame -> the 23 design inputs (float), index kept."""
        if isinstance(designs, pd.DataFrame):
            D = designs
        elif isinstance(designs, (dict, pd.Series)):
            D = pd.DataFrame([dict(designs)])
        else:
            D = pd.DataFrame([dict(d) for d in designs])
        if len(D) == 0:
            raise ValueError("no designs given")
        missing = [c for c in FE.DESIGN_INPUTS if c not in D.columns]
        if missing:
            raise KeyError(f"design inputs missing: {missing}")
        try:
            return D[FE.DESIGN_INPUTS].astype(float)
        except (TypeError, ValueError) as e:
            raise ValueError(f"design inputs must be numbers: {e}") from None

    def _refusal(self, D: pd.DataFrame, viol: pd.Series) -> str:
        i = int(np.flatnonzero((viol != "").to_numpy())[0])
        parts = []
        for col in viol.iloc[i].split(","):
            b = self.checker.bounds.loc[col]
            text = self.messages["design_refused_integer" if b["integer"] else "design_refused"]
            parts.append(text.format(input=col, value=f"{D[col].iloc[i]:g}", min=f"{b['min']:g}", max=f"{b['max']:g}"))
        n = int((viol != "").sum())
        more = f" ({n} of {len(D)} designs refused; first shown: number {i + 1})" if len(D) > 1 else ""
        return " ".join(parts) + more

    def _checked(self, designs, strict: bool | None) -> tuple[pd.DataFrame, pd.Series]:
        D = self.designs_frame(designs)
        viol = self.checker.design_violations(D)
        if (STRICT if strict is None else strict) and (viol != "").any():
            raise DesignError(self._refusal(D, viol))
        return D, viol

    # -- prediction -----------------------------------------------------------------------------
    def _values(self, D: pd.DataFrame, site: Site) -> pd.DataFrame:
        """Features once per chunk, shared by both models (same chunks as tested in 3T.7)."""
        parts = []
        for i in range(0, len(D), CHUNK):
            raw = D.iloc[i:i + CHUNK].reset_index(drop=True).assign(**site.climate)
            Xm = FE.engineer(raw)[self.columns]
            out = {}
            for name, est in self.objects.items():
                rec = self.registry["files"][name]
                Y = np.asarray(est.predict(Xm), dtype=float).reshape(len(Xm), -1)
                if Y.shape[1] != len(rec["outputs"]):
                    raise RegistryError(f"{name}: {Y.shape[1]} outputs, registry lists {len(rec['outputs'])}")
                out.update({t: Y[:, rec["outputs"].index(t)] for t in rec["targets"]})
            parts.append(pd.DataFrame(out)[TARGETS])
        return pd.concat(parts, ignore_index=True)

    def predict_values(self, designs, site: Site | str, strict: bool | None = None) -> np.ndarray:
        """Fast path (Phase 4): the 4 outputs as a NumPy array, n x 4, columns in Surrogate.TARGETS order."""
        site = self.site(site) if isinstance(site, str) else site
        D, _ = self._checked(designs, strict)
        return self._values(D, site).to_numpy()

    def predict(self, designs, site: Site | str, strict: bool | None = None) -> Prediction:
        """The 4 outputs with 90 % ranges, the design flags, the site status and the user messages."""
        site = self.site(site) if isinstance(site, str) else site
        D, viol = self._checked(designs, strict)
        status = self.site_status(site)
        messages = status.pop("messages")
        val = self._values(D, site)
        rng = self.ranges.ranges(val, status["range_type"])
        pick = lambda end: rng[[f"{t}_{end}" for t in TARGETS]].set_axis(TARGETS, axis=1).set_axis(D.index)  # noqa: E731
        return Prediction(values=val.set_axis(D.index), lower=pick("lo"), upper=pick("hi"),
                          flags=pd.DataFrame({"design_in_domain": viol == "", "design_violations": viol}),
                          site=status, messages=messages)

    def info(self) -> dict:
        """What is deployed: registry.json without the bulky tables."""
        return {k: v for k, v in self.registry.items() if k not in ("stations", "domain", "feature_columns")}


# ════════════════════════════════════════════════════════════════════════════════════════════
# Build
# ════════════════════════════════════════════════════════════════════════════════════════════

def station_records() -> list[dict]:
    """The 13 stations: key, display name, role and the 4 climate inputs (3T.5 domain_stations.csv)."""
    from climate.climate_features import load_climate_registry
    spec = CFG["sites"]
    tab = pd.read_csv(PROJECT_ROOT / spec["source"], keep_default_na=False, float_precision="round_trip")
    wrong = [r["climate_key"] for _, r in tab.iterrows() if spec["expected_level"].get(r["role"]) != r["climate_level"]]
    if wrong:
        raise RegistryError(f"unexpected role / climate level for {wrong}")
    cities = {k: v.city for k, v in load_climate_registry(check_files=False).items()}
    return [{"climate_key": r["climate_key"], "name": cities[r["climate_key"]], "role": r["role"],
             **{c: float(r[c]) for c in FE.CLIMATE_INPUTS}} for _, r in tab.iterrows()]


def make_registry(dev: bool) -> dict:
    """registry.json content. Refuses files other than those tested in 3T.7."""
    man_path, q_path = MODELS_DIR / "manifest.json", PROJECT_ROOT / TESTED["ranges"]["file"]
    for path, want in ((man_path, TESTED["models_manifest_sha256"]), (q_path, TESTED["ranges"]["sha256"])):
        if sha256(path) != want:
            raise RegistryError(f"{path.name} is not the file tested in 3T.7 (SHA-256)")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man["dataset_sha256_training"] != DATASET_SHA256["training"]:
        raise RegistryError("models were fitted on another dataset")
    files = {}
    for name in OBJECTS:
        rec = man["objects"][name]
        if sha256(MODELS_DIR / rec["file"]) != rec["sha256"]:
            raise RegistryError(f"{rec['file']} differs from manifest.json (SHA-256)")
        files[name] = {"file": rec["file"], "sha256": rec["sha256"], "bytes": rec["bytes"], "model": rec["model"],
                       "targets": rec["targets"], "outputs": rec.get("outputs", rec["targets"])}
    if sorted(t for f in files.values() for t in f["targets"]) != sorted(TARGETS):
        raise RegistryError("the model files do not cover the 4 targets exactly once")
    ranges = json.loads(q_path.read_text(encoding="utf-8"))["targets"]
    domain = json.loads((OUT / "uncertainty" / "domain.json").read_text(encoding="utf-8"))["checker"]
    fresh = U.design_bounds()
    kept = U.DomainChecker.from_dict(domain).bounds
    if not np.array_equal(fresh.loc[FE.DESIGN_INPUTS, ["min", "max", "tol"]].to_numpy(float),
                          kept.loc[FE.DESIGN_INPUTS, ["min", "max", "tol"]].to_numpy(float)):
        raise RegistryError("domain.json limits differ from design_space.yaml")
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "official": not dev,
            "plan": "claude/Phase3T.8_Execution_Plan.md", "git": git_state(),
            "config_md5": hashlib.md5(CONFIG_PATH.read_bytes()).hexdigest(),
            "dataset_sha256_training": man["dataset_sha256_training"], "targets": TARGETS, "units": UNITS,
            "feature_set": man["feature_set"], "feature_columns": man["feature_columns"], "files": files,
            "range_level": LEVEL, "ranges": {t: ranges[t] for t in TARGETS}, "stations": station_records(),
            "domain": domain, "country_code": COUNTRY, "readable_names": dict(CFG["readable_names"]),
            "messages": dict(CFG["messages"]), "environment": man["environment"]}


def build(dev: bool, target_dir: Path | None = None, log=print) -> Path:
    """Write registry.json (dev / tests: into another folder, with copies of the model files)."""
    info = make_registry(dev)
    if not dev and info["git"]["uncommitted_code"] != []:
        raise RegistryError(f"commit the code before the official build: {info['git']['uncommitted_code']}")
    d = target_dir or (OUT / "registry_dev" if dev else MODELS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    if d.resolve() != MODELS_DIR.resolve():
        for rec in info["files"].values():
            (d / rec["file"]).write_bytes((MODELS_DIR / rec["file"]).read_bytes())
    path = d / REGISTRY_PATH.name
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  wrote {path.relative_to(PROJECT_ROOT)}: {len(info['files'])} models, {len(TARGETS)} outputs, "
        f"{len(info['stations'])} stations")
    return path


# ════════════════════════════════════════════════════════════════════════════════════════════
# Check (speed + self-checks) and report
# ════════════════════════════════════════════════════════════════════════════════════════════

def timing_settings(dev: bool) -> dict:
    t = CONFIG["final_test_3t7"]["timing"]
    s = {k: t[k] for k in ("warmup_calls", "single_calls", "batch_sizes", "batch_repeats")}
    return {**s, **CFG["dev"]} if dev else s


def _speed(fn, pool: pd.DataFrame, s: dict) -> dict:
    """Same rows and protocol as the 3T.7 speed test, one call per station (the API takes one site per call)."""
    seed = int(CONFIG["protocol"]["seed"])
    order = np.random.default_rng(seed).permutation(len(pool))
    ms = []
    for k in range(s["warmup_calls"] + s["single_calls"]):
        row = pool.iloc[[order[k % len(pool)]]]
        D, key = row[FE.DESIGN_INPUTS], row["climate_key"].iat[0]
        t0 = time.perf_counter()
        fn(D, key)
        ms.append(1e3 * (time.perf_counter() - t0))
    ms = ms[s["warmup_calls"]:]
    batches = []
    for size in s["batch_sizes"]:
        rows = pool.iloc[np.random.default_rng(seed + size).integers(0, len(pool), size)].reset_index(drop=True)
        groups = [(k, g[FE.DESIGN_INPUTS]) for k, g in rows.groupby("climate_key", sort=True)]
        secs = []
        for _ in range(s["batch_repeats"]):
            t0 = time.perf_counter()
            for key, D in groups:
                fn(D, key)
            secs.append(time.perf_counter() - t0)
        batches.append({"designs": size, "designs_per_s": size / float(np.median(secs))})
    return {"single_median_ms": float(np.median(ms)), "single_p95_ms": float(np.percentile(ms, 95)),
            "batches": batches}


def check(dev: bool, log=print) -> dict:
    d = OUT / ("registry_dev" if dev else "registry")
    d.mkdir(parents=True, exist_ok=True)
    s = timing_settings(dev)
    t0 = time.perf_counter()
    sur = Surrogate.load(d / REGISTRY_PATH.name if dev else None)
    load_s = time.perf_counter() - t0
    from surrogate import cv
    pool = cv.load_training()[0][["climate_key", *FE.DESIGN_INPUTS]].reset_index(drop=True)
    speed = {"values_only": _speed(sur.predict_values, pool, s), "full": _speed(sur.predict, pool, s)}

    probe = pool[FE.DESIGN_INPUTS].iloc[:200]
    levels, ordered, same = {}, True, True
    for key in sur.stations.index:
        r = sur.predict(probe, key)
        levels[key] = r.site["level"]
        ordered &= bool(((r.lower <= r.values) & (r.values <= r.upper)).all().all())
        same &= bool(np.array_equal(r.values.to_numpy(), sur.predict_values(probe, key)))
    want = {k: CFG["sites"]["expected_level"][v] for k, v in sur.stations["role"].items()}
    checks = {"13 stations at the expected level": levels == want and len(want) == 13,
              "every value inside its range": ordered, "values-only path gives the same numbers": same}
    full = speed["full"]
    checks[f"one design <= {S8['single_design_ms_max']} ms"] = full["single_median_ms"] <= S8["single_design_ms_max"]
    checks[f"largest batch >= {S8['batch_designs_per_s_min']:,} designs/s"] = (
        full["batches"][-1]["designs_per_s"] >= S8["batch_designs_per_s_min"])
    res = {"official": not dev, "created_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
           "environment": environment(), "load_s": load_s, "timing_settings": s, "speed": speed,
           "checks": checks, "status": "PASS" if all(checks.values()) else "FAIL"}
    (d / "registry_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(d, sur, res)
    log(f"  {res['status']}: load {load_s:.2f} s; one design {full['single_median_ms']:.1f} ms; "
        f"{full['batches'][-1]['designs']:,} designs at {full['batches'][-1]['designs_per_s']:,.0f}/s")
    for name, ok in checks.items():
        log(f"    {'ok  ' if ok else 'FAIL'} {name}")
    return res


def write_report(d: Path, sur: Surrogate, res: dict) -> Path:
    reg = sur.registry
    L = [f"# Deployed surrogate{'' if res['official'] else ' - DEV (code check only, not a result)'}", "",
         f"Registry built {reg['created_utc']} from commit `{reg['git']['commit']}`. **{res['status']}**", "",
         "| Output | Unit | Model file | SHA-256 | 90 % range, training station (±) | 90 % range, new site (±) |",
         "|---|---|---|---|---|---|"]
    for t in TARGETS:
        f = next(f for f in reg["files"].values() if t in f["targets"])
        q = reg["ranges"][t]
        L.append(f"| {U.SHORT[t]} | {UNITS[t]} | `{f['file']}` ({f['bytes'] / 1e6:.1f} MB) | {f['sha256'][:12]}… | "
                 f"{q['standard']['q']:.2f} | {q['new_site']['q']:.2f} |")
    L += ["", "| Check | Result |", "|---|---|"] + [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in res["checks"].items()]
    L += ["", f"Load time {res['load_s']:.2f} s.", "",
          "| Call | One design, median (ms) | p95 (ms) | " +
          " | ".join(f"{b['designs']:,} designs (designs/s)" for b in res["speed"]["full"]["batches"]) + " |",
          "|---|---|---|" + "---|" * len(res["speed"]["full"]["batches"])]
    for key, label in (("full", "values + ranges + flags + messages"), ("values_only", "values only (optimiser)")):
        v = res["speed"][key]
        L.append(f"| {label} | {v['single_median_ms']:.1f} | {v['single_p95_ms']:.1f} | " +
                 " | ".join(f"{b['designs_per_s']:,.0f}" for b in v["batches"]) + " |")
    path = d / "registry_report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3T.8: package and check the deployed surrogate")
    ap.add_argument("--stage", required=True, choices=["build", "check"])
    ap.add_argument("--dev", action="store_true", help="write to outputs/registry_dev (never a result)")
    a = ap.parse_args(argv)
    print(f"registry.py --stage {a.stage}{' --dev' if a.dev else ''}")
    if a.stage == "build":
        build(a.dev)
        return 0
    return 0 if check(a.dev)["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
