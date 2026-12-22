"""
test_registry.py - checks for surrogate/registry.py (3T.8; Study 1 version at tag study1-final).

Key checks: the config block was appended without touching anything above it; the packaged tool gives the same
values, ranges and flags as the path tested in 3T.7 (final_test.ToolPath) at all 13 stations; the values-only path
is identical; a site built from its weather file equals the station by name; a changed or missing model file is
refused; designs outside the limits are refused with the agreed text; site warnings (colder than Diyatalawa,
weather file from another country); messages carry no internal codes; loading reads no dataset, weather file or
research script. Training designs only - the holdout file is never opened.

Run:  ./venv/bin/python surrogate/tests/test_registry.py   (or all suites: surrogate/run_tests.py)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surrogate import features as FE
from surrogate import registry as R
from surrogate.config import CONFIG_PATH
from surrogate.paths import EPW_DIR, OUT, PROJECT_ROOT
from surrogate.registry import DesignError, Site, Surrogate

_CACHE: dict = {}
MD5_BEFORE_3T8 = "75b3fdf98413b5fa2e030b50ecc57ed2"            # whole config.yaml after 3T.7 (commit 0e0d6bf)
BLOCK_HEADER = "\n# ── Added 22 Dec 2026 (3T.8,"
HELD_OUT = ("badulla", "kurunegala", "mannar")


def _dir() -> Path:
    if "dir" not in _CACHE:
        parent = OUT / "registry_dev"
        parent.mkdir(parents=True, exist_ok=True)
        _CACHE["tmp"] = tempfile.TemporaryDirectory(prefix="test_", dir=parent)
        _CACHE["dir"] = Path(_CACHE["tmp"].name)
        R.build(dev=True, target_dir=_CACHE["dir"], log=lambda *_: None)
    return _CACHE["dir"]


def _sur() -> Surrogate:
    if "sur" not in _CACHE:
        _CACHE["sur"] = Surrogate.load(_dir() / "registry.json")
    return _CACHE["sur"]


def _designs(n: int = 300) -> pd.DataFrame:
    """n training designs, original (non-default) index kept."""
    if "df" not in _CACHE:
        from surrogate import cv
        _CACHE["df"] = cv.load_training()[0]
    return _CACHE["df"][FE.DESIGN_INPUTS].sample(n, random_state=3)


def _raises(exc, fn) -> str:
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"{exc.__name__} not raised")


def check_config_block_appended_only():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert text.count(BLOCK_HEADER) == 1
    before = text[:text.index(BLOCK_HEADER)]
    assert hashlib.md5(before.encode()).hexdigest() == MD5_BEFORE_3T8, "text above the 3T.8 block changed"


def check_same_as_tested_path_at_13_stations():
    from surrogate import explain as X
    from surrogate import final_test as FT
    from surrogate import uncertainty as U
    tool = FT.ToolPath(X.FinalModels.load(FT.models_dir()), U.DomainChecker.from_training(), FT.load_ranges())
    s, D = _sur(), _designs()
    assert len(s.site_names) == 13
    for key in s.site_names:
        site = s.site(key)
        pred, rng, flags = tool(D.assign(**site.climate))
        r = s.predict(D, key)
        assert list(r.values.index) == list(D.index)
        for t in s.TARGETS:
            tol = 1e-10 if t == "peak_cooling_w_m2" else 1e-5
            for got, want in ((r.values[t], pred[t]), (r.lower[t], rng[f"{t}_lo"]), (r.upper[t], rng[f"{t}_hi"])):
                assert np.allclose(got, want, rtol=tol, atol=0), (key, t)
        assert flags["range_type"].unique().tolist() == [r.site["range_type"]], key
        assert flags["climate_level"].unique().tolist() == [r.site["level"]], key
        assert (flags["design_in_domain"] == r.flags["design_in_domain"]).all()
        assert r.site["level"] == ("new_site" if key in HELD_OUT else "training"), key


def check_all_training_rows_match_final_models():
    """Every one of the 4,000 training rows, station by station (more than one row block for the networks)."""
    from surrogate import explain as X
    from surrogate import final_test as FT
    _designs()
    df, s = _CACHE["df"], _sur()
    want = X.FinalModels.load(FT.models_dir()).predict(df)
    for key, g in df.groupby("climate_key"):
        assert np.allclose(s.predict_values(g, key), want.loc[g.index, s.TARGETS], rtol=1e-5, atol=0), key


def check_values_path_and_chunking():
    s, D = _sur(), _designs()
    Y = s.predict_values(D, "colombo")
    assert Y.shape == (300, 4) and np.array_equal(Y, s.predict(D, "colombo").values.to_numpy())
    big = pd.concat([D] * 40)                                  # 12,000 rows with a repeated index: two chunks
    assert len(big) > R.CHUNK
    r = s.predict(big, "colombo")
    assert np.allclose(r.values.to_numpy(), np.tile(Y, (40, 1)), rtol=1e-5, atol=0)
    assert np.allclose(s.predict_values(D.iloc[[7]], "colombo"), Y[[7]], rtol=1e-5, atol=0)


def check_epw_site_equals_station():
    s, D = _sur(), _designs(50)
    for key in s.site_names:
        a, b = s.site(key), Site.from_epw(EPW_DIR / f"{key}.epw")
        assert b.country == "LKA" and b.source == "epw_file"
        for c in FE.CLIMATE_INPUTS:
            assert np.isclose(a.climate[c], b.climate[c], rtol=1e-9, atol=0), (key, c)
        ra, rb = s.predict(D, a), s.predict(D, b)
        assert np.allclose(ra.values, rb.values, rtol=1e-5, atol=0)
        assert ra.site["level"] == rb.site["level"] and ra.messages == rb.messages


def check_changed_or_missing_file_refused():
    import shutil
    with tempfile.TemporaryDirectory(dir=_dir().parent) as tmp:
        d = Path(tmp)
        for f in ("registry.json", "network.pkl", "peak.pkl"):
            shutil.copy(_dir() / f, d / f)
        Surrogate.load(d / "registry.json")
        blob = bytearray((d / "peak.pkl").read_bytes())
        blob[len(blob) // 2] ^= 1
        (d / "peak.pkl").write_bytes(blob)
        assert "peak.pkl differs" in _raises(R.RegistryError, lambda: Surrogate.load(d / "registry.json"))
        (d / "peak.pkl").rename(d / "gone")
        assert "missing" in _raises(R.RegistryError, lambda: Surrogate.load(d / "registry.json"))
    assert "--stage build" in _raises(R.RegistryError, lambda: Surrogate.load(_dir() / "none.json"))


def check_design_refusal_and_flags():
    s, D = _sur(), _designs(3)
    one = D.iloc[0].to_dict()
    assert _raises(DesignError, lambda: s.predict({**one, "floor_area": 20000}, "colombo")) == \
        "floor_area = 20000 is outside the allowed range 500 to 5000."
    assert "whole number from 1 to 5" in _raises(DesignError, lambda: s.predict({**one, "n_floors": 2.5}, "colombo"))
    bad = D.copy()
    bad.iloc[1, bad.columns.get_loc("glazing_shgc")] = 0.95
    for fn in (s.predict, s.predict_values):
        msg = _raises(DesignError, lambda: fn(bad, "colombo"))
        assert "glazing_shgc = 0.95" in msg and "1 of 3 designs refused; first shown: number 2" in msg
    r = s.predict(bad, "colombo", strict=False)
    assert r.flags["design_in_domain"].tolist() == [True, False, True]
    assert r.flags["design_violations"].tolist() == ["", "glazing_shgc", ""]
    _raises(DesignError, lambda: s.predict({**one, "wall_u_value": float("nan")}, "colombo"))
    b = s.bounds()
    assert list(b.index) == FE.DESIGN_INPUTS and len(b) == 23
    lo = b["min"].to_dict()
    hi = b["max"].to_dict()
    s.predict([lo, hi], "galle")                               # the corners of the box are allowed


def check_input_forms():
    s, D = _sur(), _designs(4)
    want = s.predict_values(D, "kandy")
    shuffled = D[D.columns[::-1]].assign(extra="ignored")
    assert np.array_equal(s.predict_values(shuffled, "kandy"), want)
    assert np.array_equal(s.predict_values(D.to_dict("records"), "kandy"), want)
    assert np.allclose(s.predict_values(D.iloc[0], "kandy"), want[:1], rtol=1e-5)
    assert np.allclose(s.predict_values(D.iloc[0].to_dict(), "kandy"), want[:1], rtol=1e-5)
    _raises(KeyError, lambda: s.predict(D.drop(columns="orientation"), "kandy"))
    _raises(ValueError, lambda: s.predict([], "kandy"))
    _raises(ValueError, lambda: s.predict(D.astype(object).assign(floor_area="big"), "kandy"))
    _raises(KeyError, lambda: s.predict(D, "london"))
    _raises(KeyError, lambda: Site("x", {"ac_ghi": 1300.0}))


def check_site_warnings_and_messages():
    s, D = _sur(), _designs(5)
    m = s.messages
    assert s.predict(D, "colombo").messages == [m["known_station"]]
    assert s.predict(D, "nuwara_eliya").messages == [m["known_station"]]          # a training station
    assert s.predict(D, "kurunegala").messages == [m["new_site"], m["peak_note"]]
    dy = s.site("diyatalawa").climate
    cold = s.predict(D, Site("Cold hill", {**dy, "ac_cool_dh25": 300.0, "ac_enth_excess": 5000.0}))
    assert cold.site["level"] == "outside" and cold.site["warning"] and cold.site["range_type"] == "new_site"
    assert "outdoor heat and moisture" in cold.messages[0] and "outdoor temperature" in cold.messages[0]
    # a foreign weather file whose climate lies inside the box: warned by its country code
    src = (EPW_DIR / "kurunegala.epw").read_text(encoding="latin-1")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "foreign.epw"
        p.write_text(src.replace(",LKA,", ",IND,", 1), encoding="latin-1")
        r = s.predict(D, Site.from_epw(p, name="Foreign"))
    assert r.site["foreign"] and r.site["warning"] and r.site["level"] == "new_site"
    assert r.messages == [m["foreign"], m["new_site"], m["peak_note"]]
    for key in s.site_names:
        assert not s.site_status(key)["warning"], key
    for text in [v for v in m.values() if isinstance(v, str)]:
        assert not re.search(r"3T|S\d|\bD\d|ac_|F-D", text), text


def check_result_object_json():
    s, D = _sur(), _designs(3)
    r = s.predict(D, "badulla")
    assert (r.lower.to_numpy() >= 0).all() and (r.lower <= r.values).all().all() and (r.values <= r.upper).all().all()
    f = r.to_frame()
    assert f.shape == (3, 14) and list(f.index) == list(D.index)
    d = json.loads(json.dumps(r.to_dict()))
    assert len(d["designs"]) == 3 and d["level"] == 0.9 and d["site"]["name"] == "Badulla" and len(d["messages"]) == 2
    assert np.isclose(d["designs"][0]["eui_kwh_m2"], r.values["eui_kwh_m2"].iloc[0], rtol=1e-8)
    assert set(s.info()["files"]) == {"network", "peak"}


def check_load_reads_only_the_package():
    """A fresh process loads and predicts while every CSV and EPW is off limits; no research script is imported."""
    code = (
        "import sys, json\n"
        "seen=[]\n"
        "sys.addaudithook(lambda e,a: seen.append(str(a[0])) if e=='open' else None)\n"
        "from surrogate.registry import Surrogate\n"
        f"s=Surrogate.load({str(_dir() / 'registry.json')!r})\n"
        "b=s.bounds(); s.predict({**b['min'].to_dict()}, 'colombo')\n"
        "print(json.dumps({'data':[p for p in seen if p.endswith(('.csv','.epw','.gz')) and 'site-packages' not in p],"
        "'mods':[m for m in sys.modules if m.startswith('surrogate.')]}))\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert p.returncode == 0, p.stderr[-400:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["data"] == [], out["data"]
    research = {f"surrogate.{m}" for m in ("explain", "final_test", "timing", "benchmark", "tune", "cv", "ablation")}
    assert not research & set(out["mods"]), research & set(out["mods"])
    assert "dataset_holdout" not in Path(R.__file__).read_text(encoding="utf-8")


def check_official_registry_matches_if_built():
    """After the official build: same content as a fresh build (times, git state and official mark aside)."""
    if not R.REGISTRY_PATH.exists():
        return
    old = json.loads(R.REGISTRY_PATH.read_text(encoding="utf-8"))
    if "feature_columns" not in old:
        raise AssertionError("registry.json is not a 3T.8 registry")
    new = json.loads((_dir() / "registry.json").read_text(encoding="utf-8"))
    skip = {"created_utc", "git", "official", "config_md5"}
    assert old["official"] is True
    assert {k: v for k, v in old.items() if k not in skip} == {k: v for k, v in new.items() if k not in skip}
    Surrogate.load()


ALL_CHECKS = [check_config_block_appended_only, check_same_as_tested_path_at_13_stations,
              check_all_training_rows_match_final_models, check_values_path_and_chunking,
              check_epw_site_equals_station, check_changed_or_missing_file_refused, check_design_refusal_and_flags,
              check_input_forms, check_site_warnings_and_messages, check_result_object_json,
              check_load_reads_only_the_package, check_official_registry_matches_if_built]


def main():
    total = failed = 0
    print("=" * 72)
    print("DEPLOYED SURROGATE (3T.8) - CHECKS")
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
    if "tmp" in _CACHE:
        _CACHE["tmp"].cleanup()
    print("=" * 72)
    print(f"RESULTS: {total - failed}/{total} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
