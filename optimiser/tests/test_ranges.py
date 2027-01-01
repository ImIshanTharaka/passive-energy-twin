"""test_ranges.py - the likely range of electricity (step 5.2).
Run:  ./venv/bin/python optimiser/tests/test_ranges.py"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                      # noqa: E402
from common import run, surrogate                                       # noqa: E402

from optimiser import ranges as R                                       # noqa: E402

RANGE = R.ElectricityRange.load()


def check_file_matches_the_saved_predictions():
    for kind, n in (("standard", 4000), ("new_site", 3600)):
        t = R.saved_predictions(kind)
        errors = np.column_stack([t["y_cooling"] - t["yhat_cooling"], t["y_eui"] - t["yhat_eui"]])
        assert RANGE.errors[kind].shape == (n, 2) and np.allclose(RANGE.errors[kind], errors, atol=1e-6)


def check_cop_1_gives_the_range_of_eui():
    """With COP 1 electricity is the EUI, whose range was fixed in 3T.5."""
    for kind in RANGE.errors:
        assert abs(RANGE.half_width(kind, 1) - surrogate().ranges.models["eui_kwh_m2"][kind].q) < 1e-5


def check_size_by_hand():
    """Count the errors instead of using the conformal function."""
    for cop in (2.5, 3, 7):
        e = np.sort([abs(eui - cool + cool / cop) for cool, eui in RANGE.errors["standard"]])
        assert abs(RANGE.half_width("standard", cop) - e[math.ceil(0.9 * 4001) - 1]) < 1e-12


def check_behaviour():
    wide = [RANGE.half_width("standard", c) for c in (1, 2, 3, 4, 6, 10)]
    assert wide == sorted(wide, reverse=True) and wide[-1] > 0.3, "the error of lights and equipment stays"
    assert all(RANGE.half_width("new_site", c) > RANGE.half_width("standard", c) for c in (1, 3, 10))


def check_coverage_on_unseen_designs():
    """The locked test designs of 3T.7: at least 85 % inside at known and at new stations."""
    t = R.unseen_test_designs()
    assert t.groupby("range_type").size().to_dict() == {"standard": 200, "new_site": 360}
    for cop in (2, 3, 4, 10):
        for kind, g in t.groupby("range_type"):
            e = R.as_electricity(g, cop)
            share = ((e["y"] - e["yhat"]).abs() <= RANGE.half_width(kind, cop)).mean()
            assert share >= 0.85, (kind, cop, share)


if __name__ == "__main__":
    run("LIKELY RANGE OF ELECTRICITY", [check_file_matches_the_saved_predictions, check_cop_1_gives_the_range_of_eui, check_size_by_hand,
                                        check_behaviour, check_coverage_on_unseen_designs])
