"""P9-B ruling 3 (a): calibration thresholds for one object through the
unchanged t42_leakage._calib_q95, in a process of its own.

t42_leakage._calib_q95 (t42_leakage.py:630-650) loops over the module
constant OBJECTS (:73-74). In THIS process only, that module attribute is
rebound to [--object]; the file t42_leakage.py is not changed and no other
process sees the rebinding. --base is a directory laid out like the archive
(base/runs/<tag>/scores.json with a "target_scores" field), holding one number
per feature for each calibration run of t42_leakage.plan(). Prints one line
"Q95JSON [[object, dataset, feature, q95], ...]".

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_q95_rebound.py --base DIR --object NAME
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import json
from pathlib import Path


def rebound_q95(base: Path, obj: str) -> dict:
    import t42_leakage as t42
    t42.OBJECTS = [obj]                       # this process only (ruling 3 a)
    return t42._calib_q95(Path(base), t42.plan())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--object", required=True)
    a = ap.parse_args()
    q = rebound_q95(Path(a.base), a.object)
    print("Q95JSON " + json.dumps([[o, ds, f, v] for (o, ds, f), v in sorted(q.items())]),
          flush=True)
    return 0


def selftest() -> bool:
    """Constructed calibration scores in a temporary tree; the child's
    thresholds must equal numpy.quantile(.., 0.95) computed here; a missing
    calibration run, or a pool under 20, must make the child fail."""
    import tempfile

    import numpy as np

    import rb_common as rb
    import t42_leakage as t42
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_q95_rebound: " + msg, flush=True)
        ok = ok and bool(cond)

    calib = [(tag, ds) for (tag, ds, s, kind, *_x) in t42.plan() if kind == "calib"]
    g = np.random.default_rng(3)
    scores, pool = {}, {}
    for tag, ds in calib:
        ts = {f: float(g.standard_normal()) for f in ("fa", "fb")}
        scores[tag] = {"obj-x": ts, "obj-y": {"fa": 1e9}}
        for f, v in ts.items():
            pool.setdefault((ds, f), []).append(v)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "tree"
        n = rb.write_scores_tree(base, scores)
        q = rb.q95_in_child(base, "obj-x")
        exp = {("obj-x", ds, f): float(np.quantile(v, 0.95)) for (ds, f), v in pool.items()}
        check(n == 42 and q == exp,
              f"42 calibration runs; child thresholds equal numpy.quantile(.., 0.95) "
              f"({len(q)} keys); the other object in the files is ignored")
        try:
            rb.write_scores_tree(base, scores)
            check(False, "an existing tree is refused")
        except rc.Refuse:
            check(True, "an existing tree is refused")
        short = {k: v for k, v in list(scores.items())[:-3]}
        base2 = Path(td) / "short"
        rb.write_scores_tree(base2, short)
        try:
            rb.q95_in_child(base2, "obj-x")
            check(False, "a missing calibration run makes the child fail")
        except rc.StopReport:
            check(True, "a missing calibration run makes the child fail")
        thin = {k: dict(v) for k, v in scores.items()}
        for tag, ds in [c for c in calib if c[1] == "MIMIC"][:2]:
            thin[tag]["obj-x"] = {"fa": thin[tag]["obj-x"]["fa"]}
        base3 = Path(td) / "thin"
        rb.write_scores_tree(base3, thin)
        try:
            rb.q95_in_child(base3, "obj-x")
            check(False, "a pool of 19 (< 20) makes the child fail")
        except rc.StopReport as e:
            check("n=19 < 20" in str(e), "a pool of 19 (< 20) makes the child fail (t42_leakage.py:646-648)")
    check(t42.OBJECTS[0] == "SNI-D" and len(t42.OBJECTS) == 6,
          "OBJECTS in the parent process is untouched")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
