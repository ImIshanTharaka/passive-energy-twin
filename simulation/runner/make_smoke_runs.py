#!/usr/bin/env python3
"""
make_smoke_runs.py - Build and run the EnergyPlus smoke runs that the parser
tests read (Phase 2T.3, item E). Generator v2, config/operation.yaml as committed.

Runs (outputs/smoke_2T3/<name>/eplusout.sql), one mid-range office each:
    colombo_o000      Colombo, orientation 0 deg      (pinned values, peak rule)
    colombo_o090      Colombo, orientation 90 deg     (facade split moves, totals do not)
    nuwara_eliya      Nuwara Eliya, orientation 0 deg (cool edge of the climate set)
    colombo_nodl      Colombo, daylighting switched off (daylighting columns blank)

The design is the generator test default (test_generator._default_params, copied
here so this script does not depend on a test module).

Usage (from simulation/, ~30 s):
    python runner/make_smoke_runs.py            # all four, skip those already done
    python runner/make_smoke_runs.py --force    # rebuild all
EnergyPlus: $ENERGYPLUS_EXE, else energyplus_path.txt (as batch_runner).
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner.batch_runner import energyplus_exe          # noqa: E402

OUT = ROOT / "outputs" / "smoke_2T3"
EPW_DIR = ROOT / "climate" / "epw_files"

MID_DESIGN = {
    "floor_area": 5000.0, "aspect_ratio": 1.5, "n_floors": 2, "floor_height": 3.5,
    "wall_u_value": 1.0, "roof_u_value": 0.8,
    "wall_solar_absorptance": 0.6, "roof_solar_absorptance": 0.4,
    "wall_thermal_mass": 200.0, "infiltration_q75": 17.0,
    "wwr_north": 0.3, "wwr_east": 0.4, "wwr_south": 0.5, "wwr_west": 0.6,
    "glazing_u": 2.5, "glazing_shgc": 0.4, "vt_shgc_ratio": 1.5,
    "overhang_depth_n": 0.0, "overhang_depth_e": 0.5, "overhang_depth_s": 1.0,
    "overhang_depth_w": 1.5, "sidefin_depth": 0.5, "orientation": 0.0,
}

# name -> (climate key, design overrides, daylighting enabled)
RUNS = {
    "colombo_o000": ("colombo", {}, True),
    "colombo_o090": ("colombo", {"orientation": 90.0}, True),
    "nuwara_eliya": ("nuwara_eliya", {}, True),
    "colombo_nodl": ("colombo", {}, False),
}


def build(name: str, idd: str) -> Path:
    from idf_generator import build_idf
    from idf_generator.operation.operation import default_operation
    clim, over, daylight = RUNS[name]
    op = default_operation()
    if not daylight:
        op = dataclasses.replace(op, daylight_enabled=False)
    run_dir = OUT / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    idf = build_idf({**MID_DESIGN, **over}, idd, operation=op)
    idf.outputtype = "nocomment"
    (run_dir / "in.idf").write_text(idf.idfstr())
    return run_dir


def run(name: str, run_dir: Path, exe: str) -> tuple[str, int]:
    epw = EPW_DIR / f"{RUNS[name][0]}.epw"
    r = subprocess.run([exe, "-x", "-w", str(epw), "-d", str(run_dir), str(run_dir / "in.idf")],
                       capture_output=True, text=True, cwd=run_dir)   # ExpandObjects writes to cwd
    return name, r.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generator v2 smoke runs for the parser tests")
    ap.add_argument("--force", action="store_true", help="rebuild runs that already exist")
    a = ap.parse_args(argv)
    exe = energyplus_exe()
    idd = str(Path(exe).parent / "Energy+.idd")
    todo = [n for n in RUNS if a.force or not (OUT / n / "eplusout.sql").exists()]
    if not todo:
        print(f"all smoke runs present in {OUT} (use --force to rebuild)")
        return 0
    dirs = {n: build(n, idd) for n in todo}                   # eppy is not thread-safe: build serially
    with ThreadPoolExecutor(max_workers=len(todo)) as ex:
        results = list(ex.map(lambda n: run(n, dirs[n], exe), todo))
    bad = 0
    for name, rc in results:
        f = OUT / name / "eplusout.err"
        err = f.read_text(errors="replace") if f.exists() else ""
        last = [ln for ln in err.splitlines() if "EnergyPlus Completed" in ln or "Terminated" in ln]
        print(f"  {name:14} rc={rc}  {last[-1].strip() if last else 'no end line'}")
        bad += rc != 0 or not (OUT / name / "eplusout.sql").exists() or "0 Severe Errors" not in err
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
