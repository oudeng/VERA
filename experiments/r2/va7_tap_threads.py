"""P9-A VA7 -- how far the archived TAP of the thread / device arms is from the
seed file.

§4 VA7: each of P_MIMIC_perturb_{cpu_t1,cpu_t8,cpu_t24,cuda}.csv against
P_MIMIC_seed1_cpu_t2.csv (results/T2g_prior_attribution): byte-identical or
not; number of differing cells; largest absolute difference; largest relative
difference (CrossCheck ruler 3 item 5: denominator = the seed file's cell, on
cells where it is non-zero). Values are read bit-exactly. Measurement only.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/va7_tap_threads.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse

import numpy as np
import pandas as pd

ARMS = ["cpu_t1", "cpu_t8", "cpu_t24", "cuda"]


def compare(ref: pd.DataFrame, other: pd.DataFrame) -> dict:
    if list(ref.index) != list(other.index) or list(ref.columns) != list(other.columns):
        raise rc.StopReport("5", "labels differ between the arm file and the seed file")
    A, B = ref.to_numpy(float), other.to_numpy(float)
    diff = A != B
    absd = np.abs(B - A)
    nz = A != 0
    rel = np.where(nz, absd / np.where(nz, np.abs(A), 1.0), 0.0)
    return {"n_cells": int(A.size), "n_cells_differ": int(diff.sum()),
            "max_abs_diff": float(absd.max()),
            "max_rel_diff": float(rel[nz].max()) if nz.any() else 0.0,
            "n_cells_rel_denominator": int(nz.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] VA7 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("va7", a.out_suffix)
    ref_f = rc.T2G / "P_MIMIC_seed1_cpu_t2.csv"
    ref = rc.read_exact(ref_f)
    ref_bytes = ref_f.read_bytes()
    rows = []
    for arm in ARMS:
        f = rc.T2G / f"P_MIMIC_perturb_{arm}.csv"
        if not f.exists():
            raise rc.StopReport("5", f"missing input {f}")
        rows.append({"arm": arm, "file": f.name, "reference": ref_f.name,
                     "byte_identical": f.read_bytes() == ref_bytes,
                     **compare(ref, rc.read_exact(f))})
    rc.write_csv(pd.DataFrame(rows), od / "va7_tap_arms.csv", prov)
    print(f"[done] VA7 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "va7: " + msg, flush=True)
        ok = ok and bool(cond)

    R = rc._uniform(4)
    S = R.copy()
    S.iloc[0, 1] = R.iloc[0, 1] + 1e-12
    S.iloc[2, 3] = R.iloc[2, 3] * 1.5
    c = compare(R, S)
    check(c["n_cells_differ"] == 2 and c["n_cells_rel_denominator"] == 12,
          "two differing cells; diagonal (zero) excluded from the relative denominator")
    check(abs(c["max_abs_diff"] - R.iloc[2, 3] * 0.5) < 1e-15 and abs(c["max_rel_diff"] - 0.5) < 1e-12,
          "largest absolute and relative differences")
    check(compare(R, R.copy())["n_cells_differ"] == 0, "identical matrices: 0 differing cells")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
