#!/usr/bin/env python3
"""
run_tests.py - runs every test suite of the web backend (web/backend/tests/test_*.py), each in its own interpreter.

    ./venv/bin/python web/backend/run_tests.py          # all suites
    ./venv/bin/python web/backend/run_tests.py api      # suites whose name contains "api"
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = sorted((ROOT / "web" / "backend" / "tests").glob("test_*.py"))


def main() -> int:
    suites = [s for s in SUITES if not sys.argv[1:] or any(w in s.name for w in sys.argv[1:])]
    failed = 0
    for suite in suites:
        t = time.time()
        p = subprocess.run([sys.executable, str(suite)], cwd=ROOT, capture_output=True, text=True)
        result = re.search(r"RESULTS:\s*(\d+/\d+) passed", p.stdout)
        ok = p.returncode == 0 and result is not None
        failed += not ok
        print(f"{'web/backend/tests/' + suite.name:44}{result[1] if result else 'CRASH':>8} {'pass' if ok else 'FAIL'}{time.time() - t:8.1f}s")
        if not ok:
            print("\n".join(ln for ln in p.stdout.splitlines() if "PASS " not in ln) + p.stderr[-3000:])
    print("ALL SUITES PASSED" if suites and not failed else "SOME SUITES FAILED")
    return 1 if failed or not suites else 0


if __name__ == "__main__":
    sys.exit(main())
