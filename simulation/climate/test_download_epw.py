"""
test_download_epw.py - Offline checks for the EPW downloader (Phase 2T.1).

No network: every HTTP call is replaced by an in-memory fake, so these
checks run anywhere, including the cloud session.

Tests verify:
  1. Output paths: defaults unchanged; --out-dir puts epw/, stat/ and the
     provenance file under one folder
  2. Version rule (Study 1 decision D1): the newest version offered by ALL
     stations is chosen; versions are never mixed; no common version -> stop
  3. Resolution by WMO number from a directory listing
  4. A download writes the EPW and STAT to the chosen folder and records
     size, row count and SHA-256
  5. The Study 2 candidate config is well formed (keys, names, WMO numbers,
     roles, groups)
  6. A dry run with the candidate config downloads nothing

Run:  python climate/test_download_epw.py
"""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))

import download_epw as D   # type: ignore

CANDIDATES = D.REPO_ROOT / "config" / "climate_candidates.yaml"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_epw_text(wmo: str = "434660", n_rows: int = 8760) -> str:
    header = [
        f"LOCATION,Test Station,-,LKA,SRC-TMYx,{wmo},6.90,79.87,5.5,7.0",
        "DESIGN CONDITIONS,0", "TYPICAL/EXTREME PERIODS,0", "GROUND TEMPERATURES,0",
        "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0", "COMMENTS 1,test", "COMMENTS 2,test",
        "DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31",
    ]
    rows = ["2015,1,1,1,0,?,27.0,23.0,80,101000,0,0,400,0,0,0,0,0,0,0,180,2.0"] * n_rows
    return "\n".join(header + rows) + "\n"


def make_zip(epw_text: str, with_stat: bool = True) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("station.epw", epw_text)
        if with_stat:
            z.writestr("station.stat", "Climate type \"0A\"\n")
    return buf.getvalue()


LISTING = """
<a href="LKA_EP_Colombo.434660_TMYx.zip">x</a>
<a href="LKA_EP_Colombo.434660_TMYx.2009-2023.zip">x</a>
<a href="LKA_EP_Colombo.434660_TMYx.2011-2025.zip">x</a>
<a href="LKA_EP_Colombo-Ratmalana.AP.434670_TMYx.2011-2025.zip">x</a>
"""


class FakeFetch:
    """Replaces D._fetch; records every URL asked for."""

    def __init__(self, listing: str = LISTING, payload: bytes | None = None):
        self.listing = listing
        self.payload = payload if payload is not None else make_zip(make_epw_text())
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if url.endswith(".zip"):
            return self.payload
        return self.listing.encode()


def with_fake_fetch(fake, fn):
    original = D._fetch
    D._fetch = fake
    try:
        return fn()
    finally:
        D._fetch = original


# ---------------------------------------------------------------------------
# 1. Output paths
# ---------------------------------------------------------------------------

def check_default_paths_unchanged():
    epw, stat, prov = D.output_paths(None)
    assert epw == D.REPO_ROOT / "climate" / "epw_files", epw
    assert stat == D.REPO_ROOT / "climate" / "epw_stat", stat
    assert prov == D.REPO_ROOT / "climate" / "epw_provenance.json", prov


def check_out_dir_relative_to_repo():
    epw, stat, prov = D.output_paths(Path("climate/epw_candidates"))
    base = D.REPO_ROOT / "climate" / "epw_candidates"
    assert (epw, stat, prov) == (base / "epw", base / "stat", base / "epw_provenance.json")


def check_out_dir_absolute_kept():
    with tempfile.TemporaryDirectory() as td:
        epw, _, prov = D.output_paths(Path(td))
        assert epw == Path(td) / "epw" and prov == Path(td) / "epw_provenance.json"


# ---------------------------------------------------------------------------
# 2. Version rule
# ---------------------------------------------------------------------------

def check_newest_common_version_chosen():
    available = {"a": {"2011-2025": "u", "2009-2023": "u"},
                 "b": {"2011-2025": "u", "2009-2023": "u"}}
    assert D.select_common_vintage(available, ["2011-2025", "2009-2023"]) == "2011-2025"


def check_whole_set_moves_to_older_version():
    available = {"a": {"2011-2025": "u", "2009-2023": "u"},
                 "b": {"2009-2023": "u"}}
    assert D.select_common_vintage(available, ["2011-2025", "2009-2023"]) == "2009-2023"


def check_no_common_version_stops():
    available = {"a": {"2011-2025": "u"}, "b": {"2009-2023": "u"}}
    try:
        D.select_common_vintage(available, ["2011-2025", "2009-2023"])
    except SystemExit as e:
        assert "no single TMYx vintage" in str(e)
        return
    raise AssertionError("mixed versions were accepted")


def check_undated_file_never_counts_as_common():
    available = {"a": {"all-years": "u"}, "b": {"all-years": "u"}}
    try:
        D.select_common_vintage(available, ["2011-2025"])
    except SystemExit:
        return
    raise AssertionError("'all-years' was accepted as a common version")


# ---------------------------------------------------------------------------
# 3. Resolution
# ---------------------------------------------------------------------------

def check_resolves_by_wmo_only():
    fake = FakeFetch()
    found = with_fake_fetch(fake, lambda: D.list_station_vintages("X/Y", "434660"))
    assert set(found) == {"all-years", "2009-2023", "2011-2025"}, found
    assert found["2011-2025"].endswith("/X/Y/LKA_EP_Colombo.434660_TMYx.2011-2025.zip")


def check_similar_name_other_wmo_not_matched():
    fake = FakeFetch()
    found = with_fake_fetch(fake, lambda: D.list_station_vintages("X/Y", "434670"))
    assert set(found) == {"2011-2025"}, found
    assert "Ratmalana" in found["2011-2025"]


# ---------------------------------------------------------------------------
# 4. Download
# ---------------------------------------------------------------------------

ENTRY = {"city": "Colombo", "role": "candidate", "group": "sri_lanka",
         "ashrae_zone": None, "wmo": "434660", "epw_filename": "colombo.epw"}


def check_download_writes_to_chosen_folder():
    epw_text = make_epw_text()
    fake = FakeFetch(payload=make_zip(epw_text))
    with tempfile.TemporaryDirectory() as td:
        epw_dir, stat_dir = Path(td) / "epw", Path(td) / "stat"
        rec = with_fake_fetch(fake, lambda: D.download_climate(
            "colombo", ENTRY, "https://h/x.zip", False, epw_dir, stat_dir))
        assert (epw_dir / "colombo.epw").exists()
        assert (stat_dir / "colombo.stat").exists()
        assert rec["status"] == "downloaded" and rec["n_data_rows"] == 8760
        assert rec["group"] == "sri_lanka" and rec["ashrae_zone"] is None
        assert rec["sha256"] == hashlib.sha256(epw_text.encode("latin-1")).hexdigest()


def check_existing_file_skipped_without_force():
    fake = FakeFetch()
    with tempfile.TemporaryDirectory() as td:
        epw_dir = Path(td) / "epw"
        epw_dir.mkdir()
        (epw_dir / "colombo.epw").write_text("old")
        rec = with_fake_fetch(fake, lambda: D.download_climate(
            "colombo", ENTRY, "https://h/x.zip", False, epw_dir, Path(td) / "stat"))
        assert rec["status"] == "skipped" and fake.urls == []
        assert (epw_dir / "colombo.epw").read_text() == "old"


def check_short_file_rejected():
    fake = FakeFetch(payload=make_zip(make_epw_text(n_rows=8000)))
    with tempfile.TemporaryDirectory() as td:
        try:
            with_fake_fetch(fake, lambda: D.download_climate(
                "colombo", ENTRY, "https://h/x.zip", False, Path(td) / "e", Path(td) / "s"))
        except ValueError as e:
            assert "8760" in str(e)
            assert not (Path(td) / "e" / "colombo.epw").exists()
            return
    raise AssertionError("a file with 8,000 rows was accepted")


# ---------------------------------------------------------------------------
# 5. Candidate config
# ---------------------------------------------------------------------------

def _candidates() -> dict:
    return yaml.safe_load(CANDIDATES.read_text())["climates"]


def check_candidate_config_well_formed():
    climates = _candidates()
    required = ("city", "country", "group", "role", "eebc_zone", "wmo",
                "onebuilding_dir", "epw_filename")
    for key, e in climates.items():
        missing = [r for r in required if r not in e]
        assert not missing, f"{key}: missing {missing}"
        assert e["epw_filename"] == f"{key}.epw", key
        assert isinstance(e["wmo"], str) and len(e["wmo"]) == 6 and e["wmo"].isdigit(), key
        assert e["role"] in ("candidate", "excluded"), key
        assert e["group"] in ("sri_lanka", "regional", "highland"), key
        assert e["onebuilding_dir"].startswith("WMO_Region_"), key
        if e["group"] != "sri_lanka":
            assert e["eebc_zone"] == "n/a", f"{key}: EEBC zone only applies in Sri Lanka"


def check_candidate_wmo_unique():
    wmos = [e["wmo"] for e in _candidates().values()]
    assert len(wmos) == len(set(wmos)), "duplicate WMO number"


def check_candidate_groups_cover_plan():
    climates = _candidates()
    active = [e for e in climates.values() if e["role"] == "candidate"]
    groups = {g: sum(e["group"] == g for e in active) for g in ("sri_lanka", "regional", "highland")}
    assert groups["sri_lanka"] >= 8, groups       # at least 2 per EEBC zone possible
    assert groups["highland"] >= 2, groups        # Nuwara Eliya must be bracketed
    for must in ("colombo", "nuwara_eliya", "chennai"):
        assert climates[must]["role"] == "candidate", must


# ---------------------------------------------------------------------------
# 6. Dry run
# ---------------------------------------------------------------------------

def check_dry_run_downloads_nothing():
    # Every listing offers 2011-2025 for every WMO in the config.
    climates = _candidates()
    listing = "\n".join(
        f'<a href="X.{e["wmo"]}_TMYx.2011-2025.zip">x</a>' for e in climates.values())
    fake = FakeFetch(listing=listing)
    with tempfile.TemporaryDirectory() as td:
        argv = sys.argv
        sys.argv = ["download_epw.py", "--config", str(CANDIDATES),
                    "--out-dir", td, "--dry-run"]
        try:
            code = with_fake_fetch(fake, D.main)
        finally:
            sys.argv = argv
        assert code == 0, code
        assert not any(u.endswith(".zip") for u in fake.urls), "a file was downloaded"
        assert not any(Path(td).iterdir()), "dry run wrote files"


ALL_CHECKS = [
    check_default_paths_unchanged,
    check_out_dir_relative_to_repo,
    check_out_dir_absolute_kept,
    check_newest_common_version_chosen,
    check_whole_set_moves_to_older_version,
    check_no_common_version_stops,
    check_undated_file_never_counts_as_common,
    check_resolves_by_wmo_only,
    check_similar_name_other_wmo_not_matched,
    check_download_writes_to_chosen_folder,
    check_existing_file_skipped_without_force,
    check_short_file_rejected,
    check_candidate_config_well_formed,
    check_candidate_wmo_unique,
    check_candidate_groups_cover_plan,
    check_dry_run_downloads_nothing,
]


def main():
    total = failed = 0
    print("=" * 72)
    print("EPW DOWNLOADER - OFFLINE CHECKS")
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
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
