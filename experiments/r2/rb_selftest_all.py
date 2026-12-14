"""P9-B: run every rb_* script's selftest (constructed tables only; no
archive file and no data table is opened). Exit 0 only if all pass.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_selftest_all.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import builtins
import importlib
from pathlib import Path

MODULES = ["rb_common", "rb_q95_rebound", "rb_a1_recovery", "rb_a2_stability",
           "rb_a3_leakage", "rb_controls"]

# Guard: during the selftests no file under results/, data/ or the R0 tree
# (synthetic tables) may be opened in this process.
_FORBIDDEN = (rc.CODE_ROOT / "results", rc.CODE_ROOT / "data",
              rc.CODE_ROOT.parent / "project_sni_R0")
_opened: list[str] = []
_real_open = builtins.open


def _guarded_open(file, *a, **k):
    try:
        p = Path(file).resolve()
        if any(p == f or f in p.parents for f in _FORBIDDEN):
            _opened.append(str(p))
            raise PermissionError(f"selftest tried to open archive path {p}")
    except TypeError:
        pass
    return _real_open(file, *a, **k)


def main() -> int:
    builtins.open = _guarded_open
    import io as _io
    _io.open = _guarded_open
    results = {}
    try:
        for name in MODULES:
            mod = importlib.import_module(name)
            print(f"---- {name}", flush=True)
            results[name] = bool(mod.selftest())
    finally:
        builtins.open = _real_open
        _io.open = _real_open
    print("---- summary", flush=True)
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}", flush=True)
    print(f"archive paths opened during selftests: {len(_opened)}", flush=True)
    allok = all(results.values()) and not _opened and len(results) == len(MODULES)
    print("[SELFTEST " + ("PASS]" if allok else "FAIL]"), flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
