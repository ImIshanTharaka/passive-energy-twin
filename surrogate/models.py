"""
models.py - model factories for the Study 2 benchmark (3T.3; claude/Phase3T.3_Execution_Plan.md).

One place that knows how to build every model family, so tuning (3T.3), unseen-station tests (3T.4),
uncertainty (3T.5), the final fit (3T.7) and Phase 4 all build models the same way.

    from surrogate import models
    p = models.default_params("lgbm")              # untuned settings frozen in config.yaml
    p = models.suggest(trial, "lgbm")              # one Optuna trial's settings (config search space)
    f = models.make("lgbm", p)                     # factory(target) -> fresh unfitted estimator
    oof = cv.run_grouped(df, X, targets, f)

    g = models.make_multi("mlp", models.default_params("mlp"))   # factory() -> one net for all targets
    oof = cv.cross_val_predict_multi(df, X, targets, g, cv.grouped_folds(df), "grouped")

    models.feature_set_for_target("lighting_kwh_m2")             # "F"  (3T3-D1; primary targets: "F-D")

Families: rf (scikit-learn RandomForestRegressor), xgb (XGBRegressor), lgbm (LGBMRegressor),
gpr (StandardScaler -> optional in-fold feature selection -> GaussianProcessRegressor, 3T3-D4),
mlp (surrogate.mlp.MLPRegressor, PyTorch, one multi-output network for all 9 targets, 3T3-D5).

Every setting comes from config.yaml `benchmark_3t3` (frozen 14 Dec 2026, before any 3T.3 run):
untuned defaults (`defaults`), always-set values (`fixed`) and Optuna ranges (`search_spaces`).
Study 1's target forms (log1p, ratio to HDD15 + 50, decomposed EUI) are not carried over: they
depend on heating indices that Study 2 does not have. 3T.4 adds the Study 2 target forms here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from surrogate.config import CONFIG, PRIMARY_TARGETS, SECONDARY_TARGETS

CFG = CONFIG["benchmark_3t3"]
MODELS: tuple[str, ...] = tuple(CFG["models"])                 # rf, xgb, lgbm, gpr, mlp
TUNABLE: tuple[str, ...] = tuple(m for m in MODELS if CFG["tuning"]["trials"].get(m, 0) > 0)
MULTI_OUTPUT: tuple[str, ...] = ("mlp",)
LABEL = {"rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM", "gpr": "Gaussian process",
         "mlp": "Neural network (MLP)"}
GPR_ALWAYS = tuple(CFG["gpr_fallback"]["always_include"])     # the 4 AC-hour climate indices (3T3-D4)


def _check(model: str) -> None:
    if model not in MODELS:
        raise KeyError(f"unknown model {model!r}; expected one of {MODELS}")


# ── feature set per target role (3T3-D1) ─────────────────────────────────────────────────────

def feature_set_for_target(target: str) -> str:
    """'F-D' for the 3 primary targets, 'F' for lighting and the 5 zone targets."""
    if target in PRIMARY_TARGETS:
        return CFG["feature_sets"]["primary"]
    if target in SECONDARY_TARGETS:
        return CFG["feature_sets"]["secondary"]
    raise KeyError(f"{target!r} is not a Study 2 target")


# ── settings ────────────────────────────────────────────────────────────────────────────────

def _resolve(ref: str) -> dict:
    """'dataset_revision.reference' -> its rf_params; 'ablation_3t2' -> its lgbm_params."""
    if ref == "dataset_revision.reference":
        return dict(CONFIG["dataset_revision"]["reference"]["rf_params"])
    if ref == "ablation_3t2":
        return dict(CONFIG["ablation_3t2"]["lgbm_params"])
    raise KeyError(f"unknown settings reference {ref!r} in benchmark_3t3.defaults")


def default_params(model: str) -> dict:
    """Untuned settings (3T3-D2), exactly as frozen in config.yaml."""
    _check(model)
    d = CFG["defaults"][model]
    return _resolve(d) if isinstance(d, str) else dict(d)


def search_space(model: str) -> dict:
    _check(model)
    if model not in CFG["search_spaces"]:
        raise KeyError(f"{model} has no Optuna search space (3T3-D4: the GPR uses maximum likelihood)")
    return CFG["search_spaces"][model]


def suggest(trial, model: str) -> dict:
    """One trial's settings from the frozen search space, merged with the always-set values."""
    params = {}
    for name, spec in search_space(model).items():
        kind = spec["type"]
        if kind == "fixed":
            params[name] = spec["value"]
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"{model}.{name}: unknown search-space type {kind!r}")
    return tuned_params(model, params)


def tuned_params(model: str, params: dict) -> dict:
    """Searched settings + fixed values of the space + the model's always-set values (seeds, threads)."""
    out = {n: s["value"] for n, s in search_space(model).items() if s["type"] == "fixed"}
    out.update(params)
    clash = set(CFG.get("fixed", {}).get(model, {})) & set(params)
    if clash:
        raise ValueError(f"{model}: {sorted(clash)} are fixed in config and cannot be tuned")
    out.update(CFG.get("fixed", {}).get(model, {}))
    return out


def gpr_params(top_k: int | None) -> dict:
    """GPR defaults with the 3T3-D4 fallback applied (top_k + the 4 climate indices), or all inputs."""
    p = default_params("gpr")
    if top_k:
        p["top_k"] = int(top_k)
        p["always_include"] = list(GPR_ALWAYS)
    return p


# ── factories ───────────────────────────────────────────────────────────────────────────────

def make(model: str, params: dict):
    """factory(target) -> fresh unfitted single-target estimator (fit/predict)."""
    _check(model)
    params = dict(params)
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        RandomForestRegressor(**params)                         # fail early on a bad key
        return lambda target: RandomForestRegressor(**params)
    if model == "lgbm":
        from lightgbm import LGBMRegressor
        return lambda target: LGBMRegressor(**params)
    if model == "xgb":
        from xgboost import XGBRegressor
        return lambda target: XGBRegressor(**params)
    if model == "gpr":
        GPR(**params)
        return lambda target: GPR(**params)
    return make_multi(model, params)                            # mlp: also works for one target


def make_multi(model: str, params: dict):
    """factory() -> fresh unfitted multi-output estimator: fit(X, Y[n, k], groups=...) / predict -> (n, k)."""
    _check(model)
    if model not in MULTI_OUTPUT:
        raise ValueError(f"{model} is single-output; use make()")
    from surrogate.mlp import MLPRegressor
    kw = {**dict(CFG["mlp_fixed"]), **params}
    MLPRegressor(**kw)
    return lambda *_: MLPRegressor(**kw)


# ── Gaussian process (3T3-D4) ───────────────────────────────────────────────────────────────

class GPR(BaseEstimator, RegressorMixin):
    """Standardised inputs -> optional feature selection -> GP with ARD Matérn + white noise.

    The kernel settings (one length scale per input, signal variance, noise; start: sqrt(d)) are fitted by
    maximising the marginal likelihood on the training rows only - this is the GPR's own tuning.
    Fallback (3T3-D4): `top_k` keeps the k inputs with the highest LightGBM gain importance,
    ranked on the training rows of the fold (no leakage), and `always_include` adds named inputs
    (the 4 AC-hour climate indices) whatever their rank, so a GPR never loses the climate.
    predict(X, return_std=True) gives the native predictive standard deviation (3T.5).
    """

    def __init__(self, nu=2.5, length_scale_init="sqrt_d", length_scale_bounds=(0.01, 1000.0), constant_init=1.0,
                 constant_bounds=(0.001, 1000.0), noise_init=0.01, noise_bounds=(1e-6, 10.0), normalize_y=True,
                 n_restarts_optimizer=0, random_state=42, top_k=None, always_include=()):
        self.nu = nu
        self.length_scale_init = length_scale_init
        self.length_scale_bounds = length_scale_bounds
        self.constant_init = constant_init
        self.constant_bounds = constant_bounds
        self.noise_init = noise_init
        self.noise_bounds = noise_bounds
        self.normalize_y = normalize_y
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state
        self.top_k = top_k
        self.always_include = always_include

    def _select(self, Z: np.ndarray, y: np.ndarray) -> np.ndarray:
        if not self.top_k or self.top_k >= Z.shape[1]:
            return np.arange(Z.shape[1])
        forced = []
        if self.always_include:
            if self.feature_names_in_ is None:
                raise ValueError("always_include needs X as a DataFrame with named columns")
            missing = [c for c in self.always_include if c not in self.feature_names_in_]
            if missing:
                raise ValueError(f"always_include columns not in X: {missing}")
            forced = [self.feature_names_in_.index(c) for c in self.always_include]
        from lightgbm import LGBMRegressor
        ranker = LGBMRegressor(**default_params("lgbm"), importance_type="gain").fit(Z, y)
        order = np.argsort(-ranker.feature_importances_, kind="stable")
        self.gain_ranking_ = order
        return np.array(sorted(set(order[: int(self.top_k)].tolist()) | set(forced)), dtype=int)

    def fit(self, X, y):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        from sklearn.preprocessing import StandardScaler
        self.feature_names_in_ = [str(c) for c in X.columns] if isinstance(X, pd.DataFrame) else None
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.selected_ = self._select(Z, y)
        Z = Z[:, self.selected_]
        d = Z.shape[1]
        self.length_scale_start_ = self._start(d)
        kernel = (ConstantKernel(self.constant_init, tuple(self.constant_bounds))
                  * Matern(length_scale=np.full(d, self.length_scale_start_),
                           length_scale_bounds=tuple(self.length_scale_bounds), nu=self.nu)
                  + WhiteKernel(self.noise_init, tuple(self.noise_bounds)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.gp_ = GaussianProcessRegressor(kernel=kernel, normalize_y=self.normalize_y,
                                                n_restarts_optimizer=self.n_restarts_optimizer,
                                                random_state=self.random_state).fit(Z, y)
        # A length scale at its upper bound = that input switched off (ARD: expected, not a fault);
        # noise at its lower bound = near-deterministic simulator output. Kept for the report.
        self.bound_warnings_ = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        self.length_scales_ = np.atleast_1d(self.gp_.kernel_.k1.k2.length_scale)
        self.noise_level_ = float(self.gp_.kernel_.k2.noise_level)
        return self

    def _start(self, d: int) -> float:
        """Starting length scale: 'sqrt_d' = sqrt(number of GP inputs) (config benchmark_3t3, 15 Dec 2026), or a number.
        On standardised inputs the typical distance between two designs grows like sqrt(2 d); starting at 1.0
        with 73 inputs leaves every pair 'unrelated', the likelihood flat and the optimiser at its start."""
        if isinstance(self.length_scale_init, str):
            if self.length_scale_init != "sqrt_d":
                raise ValueError(f"length_scale_init must be a number or 'sqrt_d', not {self.length_scale_init!r}")
            return float(np.sqrt(d))
        return float(self.length_scale_init)

    def _z(self, X):
        return self.scaler_.transform(np.asarray(X, dtype=float))[:, self.selected_]

    def predict(self, X, return_std: bool = False):
        return self.gp_.predict(self._z(X), return_std=return_std)

    @property
    def selected_features_(self) -> list | None:
        if self.feature_names_in_ is None:
            return None
        return [self.feature_names_in_[i] for i in self.selected_]
