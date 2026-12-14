"""P9-A: run every readout script's selftest (constructed matrices only; no
archive file is opened). Exit 0 only if all pass.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/selftest_all.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import builtins
import importlib
from pathlib import Path

MODULES = ["r2common", "tap_compute", "ra1_row_entropy", "ra2_proxy_rank",
           "ra3_stability", "ra4_avg_rank", "ra5_lambda", "ra6_case",
           "va7_tap_threads", "va9_rewrites", "controls"]

# Guard: during the selftests no file under results/ or data/ may be opened.
_FORBIDDEN = (rc.CODE_ROOT / "results", rc.CODE_ROOT / "data")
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
