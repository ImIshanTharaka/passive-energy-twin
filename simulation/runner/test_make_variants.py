"""
test_make_variants.py - Checks for runner/make_variants.py (2T.5 part C).

  1. every variant loads (full operation.yaml validation)
  2. every variant differs from config/operation.yaml in exactly its one key
  3. the files on disk are exactly what a fresh build gives (no hand edits, no stale base)
  4. the one-key guard catches an extra change
  5. each variant actually changes what it claims (via OperationConfig)

Run:  python runner/test_make_variants.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from idf_generator.operation.operation import default_operation, load_operation   # noqa: E402
from runner import make_variants as V                                             # noqa: E402


def _path(name: str) -> Path:
    p = V.VARIANT_DIR / f"{name}.yaml"
    if not p.exists():
        raise AssertionError(f"{p} missing - run python runner/make_variants.py")
    return p


def check_all_five_variants_defined():
    assert set(V.VARIANTS) == {"setpoint24", "no_holidays", "daylight_off", "saturday_off", "setback"}


def check_variants_load_and_differ_in_one_key():
    for name in V.VARIANTS:
        assert V.check_variant(_path(name)) == [], name


def check_files_match_fresh_build():
    for fname, text in V.build_all().items():
        assert (V.VARIANT_DIR / fname).read_text(encoding="utf-8") == text, \
            f"{fname} stale or edited - run python runner/make_variants.py"


def check_extra_change_is_caught():
    text = _path("setpoint24").read_text().replace("heating_c: 20.0", "heating_c: 19.0", 1)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "setpoint24.yaml"
        p.write_text(text)
        probs = V.check_variant(p)
        assert probs and "setpoints.heating_c" in probs[0], probs


def check_each_variant_changes_what_it_claims():
    base = default_operation()
    ops = {n: load_operation(_path(n)) for n in V.VARIANTS}
    assert base.cooling_c == 25.0 and ops["setpoint24"].cooling_c == 24.0
    assert len(base.holidays) == 18 and ops["no_holidays"].holidays == ()
    assert base.daylight_enabled and not ops["daylight_off"].daylight_enabled
    assert base.ac_window("saturday") is not None and ops["saturday_off"].ac_window("saturday") is None
    assert base.unoccupied_hvac == "off" and ops["setback"].unoccupied_hvac == "setback"
    for n, op in ops.items():                                 # everything else unchanged
        assert op.ac_window("weekday") == base.ac_window("weekday"), n
        assert op.dehumidify_above_rh == base.dehumidify_above_rh, n
        assert op.sha256 != base.sha256, n


ALL_CHECKS = [
    check_all_five_variants_defined,
    check_variants_load_and_differ_in_one_key,
    check_files_match_fresh_build,
    check_extra_change_is_caught,
    check_each_variant_changes_what_it_claims,
]


def main():
    total = failed = 0
    print("=" * 72)
    print("OPERATION VARIANTS (2T.5) - CHECKS")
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
