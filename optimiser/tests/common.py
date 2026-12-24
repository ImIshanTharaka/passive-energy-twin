"""common.py - shared by the optimiser tests: the surrogate, sample candidates, and the PASS / FAIL runner."""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

from optimiser.problem import DesignProblem
from optimiser.settings import Settings, load_study
from surrogate.registry import Surrogate


@lru_cache(maxsize=1)
def surrogate() -> Surrogate:
    return Surrogate.load()


def problem(site="colombo", mode="new", settings: Settings | None = None, building: dict | None = None, **kw) -> DesignProblem:
    return DesignProblem(surrogate(), site, {**load_study()["building"], **(building or {})}, mode, settings, **kw)


def candidates(p: DesignProblem, n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, p.n_variables))


def raises(exc, fn) -> str:
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"{exc.__name__} not raised")


def run(title: str, checks: list) -> None:
    failed = 0
    print("=" * 72 + f"\n{title} - CHECKS\n" + "=" * 72)
    for chk in checks:
        try:
            chk()
            print(f"  PASS  {chk.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {chk.__name__}: {e}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"  ERROR {chk.__name__}: {type(e).__name__}: {e}")
    print("=" * 72 + f"\nRESULTS: {len(checks) - failed}/{len(checks)} passed, {failed} failed")
    sys.exit(1 if failed else 0)
