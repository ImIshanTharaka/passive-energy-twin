"""
test_climate_indices.py - checks for the AC-hour climate indices (Study 2, 3T.2; decisions 3T2-D1..D3).

Covers simulation/climate/ac_indices.py through the surrogate wrapper surrogate/climate_indices.py:
psychrometrics against ASHRAE table values, the AC-hour weights against config/operation.yaml,
a known answer on a synthetic weather year, the holdout guard, refusals, and that the dataset's
climate columns equal a fresh computation from the EPW files (a planted change is caught).
Only training stations are read.

Run:  ./venv/bin/python surrogate/tests/test_climate_indices.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

from climate import ac_indices as AC
from climate.climate_features import load_climate_registry, training_keys
from climate.epw_parser import parse_epw
from idf_generator.operation.operation import default_operation
from surrogate import climate_indices as CI, cv
from surrogate.paths import EPW_DIR


def _epw(key="colombo"):
    reg = load_climate_registry(check_files=False)
    return parse_epw(EPW_DIR / reg[key].epw_filename)


def check_psychrometrics_against_ashrae_tables():
    # ASHRAE Fundamentals 2017 ch. 1 Table 3: saturation pressure 0.6112 kPa at 0 degC, 3.1699 kPa at 25 degC
    assert abs(CI.AC.saturation_pressure(0.0) - 611.2) < 0.5
    assert abs(CI.AC.saturation_pressure(25.0) - 3169.9) < 1.0
    # Table 2: saturated air at 25 degC, 101.325 kPa: W = 0.020170 kg/kg, h = 76.471 kJ/kg (the table includes
    # the small enhancement factor, ~0.45 % on W; eq. (20) without it is what the indices use)
    ws = AC.humidity_ratio(AC.saturation_pressure(25.0), 101325.0)
    pw = float(AC.saturation_pressure(25.0))
    assert abs(ws - 0.621945 * pw / (101325.0 - pw)) < 1e-15 and abs(ws / 0.020170 - 1) < 0.006, ws
    assert abs(AC.enthalpy(25.0, 0.020170) - 76.47) < 0.1
    assert abs(AC.enthalpy(25.0, 0.0) - 25.15) < 1e-9          # dry air: 1.006 x 25


def check_ac_weights_follow_operation_yaml():
    op = default_operation()
    w = CI.ac_weights(op)
    assert len(w) == 8760 and abs(w.sum() - 2586.5) < 1e-9 and set(np.unique(w)) <= {0.0, 0.5, 1.0}
    day = w.reshape(365, 24)
    assert op.reference_year == 2026 and day[0].sum() == 9.5               # Thu 1 Jan 2026
    assert day[0, 7] == 0 and day[0, 8] == 1 and day[0, 17] == 0.5 and day[0, 18] == 0
    assert day[2].sum() == 0 and day[3].sum() == 0 and day[9].sum() == 5.0  # Poya Saturday, Sunday, Saturday
    assert day[(np.datetime64("2026-04-14") - np.datetime64("2026-01-01")).astype(int)].sum() == 0   # New Year
    off = dataclasses.replace(op, saturday_mode="off")
    assert abs(CI.ac_weights(off).sum() - (2586.5 - 48 * 5)) < 1e-9, "Saturday-off mode"


def check_known_answer_on_synthetic_year():
    n = 8760
    e = dataclasses.replace(_epw(), dry_bulb=np.full(n, 30.0), dew_point=np.full(n, 24.0),
                            glob_horiz_rad=np.full(n, 1000.0), wind_speed=np.full(n, 2.0),
                            atm_pressure=np.full(n, 101325.0))
    got = CI.indices_from_epw(e)
    h = 2586.5
    w_out = AC.humidity_ratio(AC.saturation_pressure(24.0), 101325.0)
    w_room = AC.humidity_ratio(0.55 * AC.saturation_pressure(25.0), 101325.0)
    exp_enth = (AC.enthalpy(30.0, w_out) - AC.enthalpy(25.0, w_room)) * h
    assert abs(got["ac_cool_dh25"] - 5.0 * h) < 1e-6 and abs(got["ac_ghi"] - h) < 1e-9
    assert abs(got["ac_mean_wind"] - 2.0) < 1e-12 and abs(got["night_mean_dbt"] - 30.0) < 1e-12
    assert abs(got["ac_enth_excess"] - exp_enth) < 1e-6 * exp_enth
    assert abs(got["ac_latent_excess"] - (w_out - w_room) * 2501 * h) < 1e-6
    e = dataclasses.replace(e, dry_bulb=np.full(n, 20.0), dew_point=np.full(n, 10.0))
    cold = CI.indices_from_epw(e)
    assert cold["ac_cool_dh25"] == 0 and cold["ac_enth_excess"] == 0 and cold["ac_latent_excess"] == 0


def check_refusals():
    e = _epw()
    text = Path(e.path).read_text(encoding="latin-1").splitlines()
    i = next(k for k, line in enumerate(text) if line.upper().startswith("HOLIDAYS/DAYLIGHT SAVINGS"))
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "dst.epw"
        text2 = list(text)
        text2[i] = "HOLIDAYS/DAYLIGHT SAVINGS,Yes,0,0,0"
        bad.write_text("\n".join(text2) + "\n", encoding="latin-1")
        try:
            CI.indices_from_epw(dataclasses.replace(e, path=str(bad)))
            raise AssertionError("EPW with holidays/DST accepted")
        except ValueError:
            pass
    e = _epw()
    n = 8784
    long = dataclasses.replace(e, **{f: np.resize(getattr(e, f), n) for f in
                                     ("dry_bulb", "dew_point", "atm_pressure", "glob_horiz_rad", "wind_speed")})
    try:
        CI.indices_from_epw(long)
        raise AssertionError("8,784-hour file accepted")
    except ValueError:
        pass


def check_holdout_guard():
    for key in ("badulla", "kurunegala", "mannar"):
        try:
            CI.indices_for_key(key)
            raise AssertionError(f"held-out station {key} served")
        except CI.HoldoutStationError:
            pass
    try:
        CI.station_indices(["colombo", "mannar"])
        raise AssertionError("mixed list with a held-out station served")
    except CI.HoldoutStationError:
        pass
    try:
        CI.indices_for_key("london")
        raise AssertionError("unknown station accepted")
    except KeyError:
        pass
    t = CI.training_indices()
    assert list(t.index) == training_keys(load_climate_registry(check_files=False)) and len(t) == 10
    assert list(t.columns) == CI.INDEX_COLUMNS


def check_dataset_columns_equal_fresh_computation():
    df, cols = cv.load_training()
    assert cols["climate_inputs"] == CI.INPUT_COLUMNS
    CI.check_against_dataset(df)
    t = CI.training_indices()
    assert t.loc["nuwara_eliya", "ac_cool_dh25"] < t.loc["kandy", "ac_cool_dh25"] < t.loc["colombo", "ac_cool_dh25"]
    bad = df.copy()
    bad.loc[bad.climate_key == "kandy", "ac_enth_excess"] *= 1.001
    try:
        CI.check_against_dataset(bad)
        raise AssertionError("stale climate column accepted")
    except RuntimeError:
        pass


ALL_CHECKS = [check_psychrometrics_against_ashrae_tables, check_ac_weights_follow_operation_yaml,
              check_known_answer_on_synthetic_year, check_refusals, check_holdout_guard,
              check_dataset_columns_equal_fresh_computation]


def main():
    total = failed = 0
    print("=" * 72)
    print("AC-HOUR CLIMATE INDICES (Study 2, 3T.2) - CHECKS")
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
