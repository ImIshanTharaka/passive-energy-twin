#!/usr/bin/env python3
"""
repro_check.py - Re-simulate a few campaign runs and keep them for comparison (2T.6, decision 2T6-D4).

Picks REPRO_N runs that finished ok in the campaign (fixed seed; spread over the batches
and stations), runs them again through runner/batch_runner.py into outputs/repro/, and
parses them. runner/campaign_report.py (check S) then compares every result column with
the campaign values: a reproducible pipeline gives identical numbers.

USAGE (from the simulation folder, after the campaign)
-----
  python runner/repro_check.py                 # 10 runs, 8 workers
  python runner/repro_check.py --dry-run       # show which runs would be re-simulated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner import batch_runner, output_parser                  # noqa: E402
from runner.campaign_report import DEFAULT_SETS, REPRO_DIR, REPRO_N  # noqa: E402

REPRO_SEED = 20261208


def pick(sets=DEFAULT_SETS, n: int = REPRO_N, seed: int = REPRO_SEED) -> dict[Path, list[str]]:
    """{samples csv: [run_id]} - n ok runs, at most one per (batch, station), spread over batches."""
    pool = []
    for _, samples, batch in sets:
        log_path = Path(batch) / batch_runner.LOG_NAME
        if not log_path.exists():
            continue
        log = pd.read_csv(log_path).drop_duplicates("run_id", keep="last")
        ok = log[log.status == "ok"][["run_id", "batch", "climate_key"]].assign(samples=str(samples))
        pool.append(ok)
    if not pool:
        raise SystemExit("no campaign batch has been run yet")
    P = pd.concat(pool, ignore_index=True).sort_values("run_id", ignore_index=True)
    one_each = P.sample(frac=1.0, random_state=seed).drop_duplicates(["batch", "climate_key"])
    # round-robin over batches so every batch is represented before any gets a second run
    one_each = one_each.assign(k=one_each.groupby("batch").cumcount()).sort_values(["k", "batch"])
    chosen = one_each.head(n)
    return {Path(s): sorted(g.run_id) for s, g in chosen.groupby("samples")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=REPRO_N)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=REPRO_DIR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    chosen = pick(n=a.n)
    for s, ids in chosen.items():
        print(f"{s.name}: {', '.join(ids)}")
    if a.dry_run:
        return 0
    rc = 0
    for s, ids in chosen.items():
        rc |= batch_runner.main(["--samples", str(s), "--out", str(a.out), "--workers", str(a.workers),
                                 "--run-ids", *ids])
    if rc:
        print("a re-simulation did not finish ok - see the run log in", a.out)
        return rc
    output_parser.parse_batch(a.out)
    print(f"parsed -> {a.out / 'results.csv'}; now run: python runner/campaign_report.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
