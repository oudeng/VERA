"""P9-A: TAP_0 per main-grid setting, for RA1 and RA3 (rulings 1 and 4).

For every archived main-grid setting except MIMIC / eICU MAR 30% (whose TAP is
the archived T2g_prior_attribution/P_{ds}_seed1_cpu_t2.csv, §4 RA1), call
`prior_attribution.compute_P` on exactly the missing table and mask that the
main-grid SNI run read: `run_grid.load_case` (run_grid.py:120-187), the same
loader the grid used, with the grid's defaults (tables data/derived_shuffled,
masks data/masks/clinical_v1_shuffled; real pattern data/masks/real_pattern).

Declared reading 4: one TAP per setting with seed argument 1 (the five seeds of
a setting share one mask); CDC2022 real pattern per seed, with that seed's mask
and that seed as argument.

Only feature x feature matrices are written (§1.5 as corrected by ruling 4,
supplement 3). The table is dropped as soon as P is computed.

K5 uses `compute_cell_tap` for MIMIC / eICU MAR 30% (controls.py), so the
control exercises this exact path.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/tap_compute.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import time

import numpy as np
import pandas as pd


def compute_cell_tap(ds: str, mech: str, rate_tag: str | None, seed: int) -> tuple[pd.DataFrame, dict]:
    """compute_P on the (table, mask) run_grid.load_case gives for this cell."""
    import run_grid
    from prior_attribution import compute_P

    t0 = time.time()
    complete, missing, mask_df, schema, feats, mask_md5 = run_grid.load_case(
        ds, mech, rc.rate_value(rate_tag), seed, rc.TABLES, rc.MASKS)
    info = {"dataset": ds, "mechanism": mech, "rate_tag": rate_tag,
            "seed_argument": seed, "mask_md5": mask_md5,
            "n_rows": int(len(complete)), "d": len(feats),
            "table_sha256": rc.sha256_file(rc.TABLES / f"{ds}_complete.csv")}
    P = compute_P(schema.categorical_vars, schema.continuous_vars, seed,
                  missing, mask_df)
    del complete, missing, mask_df                 # no row-level data kept
    info["feature_order_equals_schema"] = list(P.index) == list(feats)
    info["seconds"] = round(time.time() - t0, 3)
    return P, info


def planned() -> list[tuple[str, str, str | None, int]]:
    """(ds, mech, rate_tag, seed_argument) for every computed TAP: 57 settings
    minus MIMIC/eICU MAR 30%, real pattern split per seed -> 59."""
    out = []
    for ds, mech, rt in rc.grid_cells():
        if mech == "MAR" and rt == "30per" and ds in rc.ARCHIVED_TAP:
            continue
        if mech == rc.REAL:
            out += [(ds, mech, None, s) for s in rc.SEEDS]
        else:
            out.append((ds, mech, rt, 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    if a.out_suffix:
        rc.TAP_DIR = rc.OUT / f"tap_{a.out_suffix}"
    if rc.TAP_DIR.exists() and any(p.name.startswith("P_") and "K5control" not in p.name
                                   for p in rc.TAP_DIR.iterdir()):
        raise rc.Refuse(f"{rc.TAP_DIR} already holds computed TAP files")
    rc.TAP_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    recs, problems = [], []
    for ds, mech, rt, s in planned():
        P, info = compute_cell_tap(ds, mech, rt, s)
        fp = rc.tap_file(ds, mech, rt, s if mech == rc.REAL else None)
        rc.write_csv(P, fp, prov, index=True)
        back = rc.read_exact(fp)
        info["file"] = fp.name
        info["file_roundtrip_exact"] = bool(np.array_equal(back.to_numpy(), P.to_numpy())
                                            and list(back.index) == list(P.index))
        info["format_problems"] = rc.format_problems(P)
        info["rows_all_equal_offdiag"] = rc.rows_all_equal_offdiag(P)
        if info["format_problems"] or not info["file_roundtrip_exact"]:
            problems.append((fp.name, info["format_problems"], info["file_roundtrip_exact"]))
        recs.append(info)
        print(f"[ok] {fp.name} d={info['d']} rows={info['n_rows']} "
              f"{info['seconds']}s format={'pass' if not info['format_problems'] else info['format_problems']} "
              f"all_equal_rows={len(info['rows_all_equal_offdiag'])}", flush=True)
    rc.write_json({"n_files": len(recs), "total_seconds": round(time.time() - t_all, 1),
                   "cells": recs}, rc.TAP_DIR / "tap_manifest.json", prov)
    if problems:
        raise rc.StopReport("5", f"TAP format / round-trip problems: {problems}")
    print(f"TAP files: {len(recs)}; total {time.time() - t_all:.1f}s", flush=True)
    return 0


def selftest() -> bool:
    """compute_P on a tiny constructed table (no archive file is read)."""
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "tap_compute: " + msg, flush=True)
        ok = ok and bool(cond)

    from prior_attribution import compute_P
    rng = np.random.default_rng(0)
    n = 60
    x1 = rng.standard_normal(n)
    df = pd.DataFrame({"c1": (x1 > 0).astype(int).astype(str),
                       "x1": x1, "x2": 0.8 * x1 + 0.2 * rng.standard_normal(n),
                       "x3": rng.standard_normal(n)})
    mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    mask.loc[rng.choice(n, 12, replace=False), "x2"] = True
    mask.loc[rng.choice(n, 9, replace=False), "x3"] = True
    missing = df.mask(mask)
    P1 = compute_P(["c1"], ["x1", "x2", "x3"], 1, missing, mask)
    P2 = compute_P(["c1"], ["x1", "x2", "x3"], 7, missing, mask)
    check(rc.format_problems(P1) == [], "constructed TAP passes the K6 format check")
    check(P1.loc["x2", "x1"] > P1.loc["x2", "x3"],
          "TAP row of x2 puts more weight on its correlate x1 than on noise x3")
    check(np.array_equal(P1.to_numpy(), P2.to_numpy()),
          "seed argument does not change P (no posterior sampling / random order)")
    check(len(planned()) == 59, "59 computed TAP files planned (54 settings + 5 real-pattern seeds)")
    check(not any(c[0] in rc.ARCHIVED_TAP and c[1] == "MAR" and c[2] == "30per"
                  for c in planned()),
          "MIMIC/eICU MAR 30% use the archived TAP, not a computed one")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
