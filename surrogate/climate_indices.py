"""
climate_indices.py - surrogate-side access to the AC-hour climate indices (3T.2, 3T2-D1..D3).

The 4 climate inputs of the Study 2 dataset (schema 3) are computed by simulation/climate/ac_indices.py
when the dataset is assembled: ac_enth_excess, ac_cool_dh25, ac_ghi, ac_mean_wind (summed over the AC
hours of config/operation.yaml against a 25 degC / 55 % RH room). This module adds what the surrogate
needs on top:

    indices_for_key(key)        one registered station; refuses the 3 held-out stations (Badulla,
                                Kurunegala, Mannar) unless allow_holdout=True (only final_test.py, 3T.7)
    training_indices()          table for the 10 training stations
    indices_from_epw(epw)       a NEW site from its EPW file (Phase 4 optimiser, Phase 5 API; no guard)
    check_against_dataset(df)   the dataset's climate columns equal a fresh computation from the EPWs
                                (catches a stale dataset or a changed operation.yaml)

Run:  ./venv/bin/python surrogate/climate_indices.py          # table for the 10 training stations
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from climate import ac_indices as AC
from climate.climate_features import holdout_keys, load_climate_registry, training_keys

INPUT_COLUMNS = AC.INPUT_COLUMNS
DIAGNOSTIC_COLUMNS = AC.DIAGNOSTIC_COLUMNS
INDEX_COLUMNS = AC.INDEX_COLUMNS
indices_from_epw = AC.indices_from_epw
ac_weights = AC.ac_weights
REL_TOL = 1e-9


class HoldoutStationError(RuntimeError):
    """Raised when a held-out station is requested outside the final test (3T.7)."""


def _guard(keys: list[str], allow_holdout: bool) -> None:
    registry = load_climate_registry(check_files=False)
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise KeyError(f"unknown station(s) {unknown}")
    held = sorted(set(keys) & set(holdout_keys(registry)))
    if held and not allow_holdout:
        raise HoldoutStationError(f"{held}: held-out station(s); their indices are used only inside "
                                  "final_test.py (3T.7)")


def station_indices(keys: list[str], allow_holdout: bool = False) -> pd.DataFrame:
    _guard(list(keys), allow_holdout)
    return AC.station_table(list(keys))


def indices_for_key(key: str, allow_holdout: bool = False) -> dict[str, float]:
    return station_indices([key], allow_holdout).iloc[0].to_dict()


_CACHE: dict = {}


def training_indices() -> pd.DataFrame:
    """Index table for the 10 training stations (index = climate_key, columns = INDEX_COLUMNS)."""
    if "t" not in _CACHE:
        _CACHE["t"] = station_indices(training_keys(load_climate_registry(check_files=False)))
    return _CACHE["t"].copy()


def check_against_dataset(df: pd.DataFrame) -> None:
    """Raise if the dataset's climate input columns differ from the EPW computation (training stations)."""
    fresh = training_indices()
    got = df.groupby("climate_key")[INPUT_COLUMNS].agg(["min", "max"])
    for k in got.index:
        for c in INPUT_COLUMNS:
            lo, hi, ref = got.loc[k, (c, "min")], got.loc[k, (c, "max")], fresh.loc[k, c]
            if lo != hi:
                raise RuntimeError(f"{k}: {c} is not constant within the station")
            if not np.isclose(lo, ref, rtol=REL_TOL, atol=0.0):
                raise RuntimeError(f"{k}: dataset {c} = {lo!r}, EPW computation {ref!r} - rebuild the dataset")


def main() -> int:
    t = training_indices()
    pd.set_option("display.width", 160)
    print(f"AC-hour climate indices - 10 training stations ({ac_weights().sum():.1f} AC h/yr, "
          f"room 25 degC / {AC.RH_ROOM:.0%} RH)\n")
    print(t.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
