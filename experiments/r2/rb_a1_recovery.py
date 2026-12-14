"""P9-B A1 -- structure recovery of MICE-coef on the 15 synthetic cells (§4.3 A1).

Input: project_sni_R0/sni/data/synth_s5, MAR 30% table and mask, through
pilot_r21.load_cell; each cell fitted with its own seed (pilot_r21.SEEDS,
:78; the seed the other objects used), so 15 fits.

Scoring (ruling 4 (a)): pilot_r21.score unchanged. The paired readout is
t51_cluster_stats.fam_recovery's loop body (t51:172-199) rewritten with the
object as a parameter: archived pilot matrices and P_synth read and reindexed
exactly as :183-185 / :195-196, the pilot common rows by measured_rows over
the four pilot objects (:186-188), and the row set for every number here =
pilot common AND the object's own rows. The statistics are t_final._family
(K2 checks it, and checks that this rewrite with SNI-D in the object's place
gives fam_recovery(False)'s blocks exactly).

Ruling 4 supplement 2: after all 15 fits and before score() is called, every
row of the pilot common set must be a row MICE-coef estimates; otherwise stop
(§6.5) naming the cells, the rows and the step kind, without any score.

Readouts: per cell x seed (the published recovery table's columns); per
regime, five-seed means (AUROC, AUPRC, P@K at 3 places, SHD at 1,
table_recovery.py:309-312); paired MICE-coef minus TAP and MICE-coef minus D
(T, 95% CI, exact p, and how many of the 15 cells are above).

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_a1_recovery.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse

import numpy as np
import pandas as pd

import rb_common as rb

REGIMES = ["linear_gaussian", "nonlinear_mixed", "interaction_xor"]   # t51:179
SSEEDS = [2025, 2026, 2027, 2028, 2029]                                # t51:180
METRICS = ["auroc", "auprc", "prec_at_k", "shd"]


# --------------------------------------------------------------------------- #
# archived inputs, read as fam_recovery reads them
# --------------------------------------------------------------------------- #
def pilot_mats(regime: str, s: int, cols: list) -> dict:
    """t51_cluster_stats.py:183-185."""
    from t43_noprior_synth import PILOT, PILOT_METHODS
    return {m: pd.read_csv(PILOT / f"D_{regime}_s{s}_{m}.csv", index_col=0).reindex(
        index=cols, columns=cols).fillna(0.0) for m in PILOT_METHODS}


def tap_mat(regime: str, s: int, cols: list) -> pd.DataFrame:
    """t51_cluster_stats.py:195-196."""
    return pd.read_csv(rc.T2G / f"P_synth_{regime}_s{s}.csv", index_col=0
                       ).reindex(index=cols, columns=cols).fillna(0.0)


def common_rows(mats: dict) -> np.ndarray:
    """t51_cluster_stats.py:186-188."""
    from pilot_r21 import measured_rows
    common = None
    for M in mats.values():
        m = measured_rows(M)
        common = m.copy() if common is None else (common & m)
    return common


def as_scored(M: pd.DataFrame, cols: list) -> pd.DataFrame:
    """An object matrix in the form fam_recovery scores (reindex, fillna 0)."""
    return M.reindex(index=cols, columns=cols).fillna(0.0)


# --------------------------------------------------------------------------- #
# ruling 4 supplement 2
# --------------------------------------------------------------------------- #
def coverage_gaps(common: np.ndarray, O: pd.DataFrame, cols: list, row_kind: dict) -> list:
    """Rows in the pilot common set that the object does not estimate, with
    the kind of the step that left them out ('unvisited' when MICE did not
    visit the column)."""
    from pilot_r21 import measured_rows
    gap = common & ~measured_rows(O)
    return [{"row": cols[i], "step_kind": row_kind.get(cols[i], "unvisited")}
            for i in np.flatnonzero(gap)]


# --------------------------------------------------------------------------- #
# fam_recovery's loop body with the object as a parameter
# --------------------------------------------------------------------------- #
def cell_scores(O: pd.DataFrame, D: pd.DataFrame, P: pd.DataFrame, G: pd.DataFrame,
                common: np.ndarray) -> dict:
    """Row set = pilot common AND the object's rows; score() unchanged
    (pilot_r21.py:321-355). Returns the object's metrics and the two AUROC
    differences fam_recovery forms (:197-198)."""
    from pilot_r21 import measured_rows, score
    keep = common & measured_rows(O)
    so, sd_, sp = score(O, G, keep=keep), score(D, G, keep=keep), score(P, G, keep=keep)
    return {"keep": keep, "obj": so,
            "d_vs_tap": float(so["auroc"]) - float(sp["auroc"]),
            "d_vs_d": float(so["auroc"]) - float(sd_["auroc"]),
            "auroc_tap": float(sp["auroc"]), "auroc_D": float(sd_["auroc"])}


def recovery(obj_mats: dict, method: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """obj_mats[(regime, s)] = the object's matrix (any NaN rows). Returns
    (cells, pairs, blocks vs TAP, blocks vs D), blocks keyed by synthetic seed
    in fam_recovery's order (regimes within a seed)."""
    from pilot_r21 import load_cell
    by_tap = {s: [] for s in SSEEDS}
    by_d = {s: [] for s in SSEEDS}
    cells, pairs = [], []
    for regime in REGIMES:
        for s in SSEEDS:
            complete, *_rest = load_cell(regime, s)           # t51:181-182
            G = _rest[2]
            cols = list(complete.columns)
            mats = pilot_mats(regime, s, cols)
            common = common_rows(mats)
            O = as_scored(obj_mats[(regime, s)], cols)
            r = cell_scores(O, mats["SNI-D"], tap_mat(regime, s, cols), G, common)
            by_tap[s].append(r["d_vs_tap"])
            by_d[s].append(r["d_vs_d"])
            cells.append({"regime": regime, "seed": s, "method": method,
                          "n_rows_common": int(r["keep"].sum()), **r["obj"]})
            pairs.append({"regime": regime, "seed": s, "rows": ";".join(
                c for c, k in zip(cols, r["keep"]) if k), "auroc_obj": r["obj"]["auroc"],
                "auroc_TAP": r["auroc_tap"], "auroc_D": r["auroc_D"],
                "obj_minus_TAP": r["d_vs_tap"], "obj_minus_D": r["d_vs_d"]})
    return (pd.DataFrame(cells), pd.DataFrame(pairs),
            {s: np.array(v) for s, v in by_tap.items()},
            {s: np.array(v) for s, v in by_d.items()})


def paired(blocks: dict) -> dict:
    """t_final._family unchanged, plus the count of cells above zero."""
    from t_final import _family
    fam = _family(blocks)
    allv = np.concatenate([np.asarray(v, float) for v in blocks.values()])
    fam.update({"n_cells": int(allv.size), "n_cells_above": int((allv > 0).sum()),
                "printed": {"T": f"{fam['T']:+.3f}",
                            "ci95_T": [f"{x:+.3f}" for x in fam["ci95_T"]],
                            "p_exact": f"{fam['p_exact']:.3f}"}})
    return fam


def by_regime(cells: pd.DataFrame) -> pd.DataFrame:
    """table_recovery.py:304-312: five-seed means, 3 places (SHD 1)."""
    rows = []
    for regime in REGIMES:
        g = cells[cells.regime == regime]
        if len(g) != len(SSEEDS):
            raise rc.StopReport("5", f"{regime}: {len(g)} cells, expected {len(SSEEDS)}")
        rec = {"regime": regime, "method": cells.method.iloc[0], "n_seeds": int(len(g))}
        for m in METRICS:
            v = pd.to_numeric(g[m], errors="coerce").mean()
            rec[m] = float(v)
            rec[f"{m}_printed"] = f"{v:.3f}" if m != "shd" else f"{v:.1f}"
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def fit_all() -> tuple[dict, list, dict]:
    from pilot_r21 import load_cell
    mats, facts, kinds = {}, [], {}
    for regime in REGIMES:
        for s in SSEEDS:
            complete, missing, mask, G, cat, cont, _ = load_cell(regime, s)
            cols = list(complete.columns)
            M, f = rb.fit_coef(missing, cat, cont, seed=s, labels=cols)
            mats[(regime, s)] = M
            kinds[(regime, s)] = f["row_kind"]
            facts.append(rb.facts_row("A1", f"{regime}|s{s}", f))
            print(f"[fit] {regime} s{s}: visited {f['n_visited']}, undefined "
                  f"{f['n_undefined']}, uniform {f['n_uniform']}, kinds "
                  f"{f['kinds_of_taken_steps']}", flush=True)
    return mats, facts, kinds


def check_coverage(mats: dict, kinds: dict) -> list:
    from pilot_r21 import load_cell
    gaps = []
    for regime in REGIMES:
        for s in SSEEDS:
            complete, *_r = load_cell(regime, s)
            cols = list(complete.columns)
            common = common_rows(pilot_mats(regime, s, cols))
            for gp in coverage_gaps(common, as_scored(mats[(regime, s)], cols), cols,
                                    kinds[(regime, s)]):
                gaps.append({"regime": regime, "seed": s, **gp})
    return gaps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    od = rc.out_dir("rb/a1", a.out_suffix)
    print(f"[start] A1 first fit at {rc.now_iso()} commit {commit}", flush=True)
    mats, facts, kinds = fit_all()
    gaps = check_coverage(mats, kinds)
    if gaps:          # ruling 4 supplement 2: cells, rows and step kinds only
        rc.write_csv(pd.DataFrame(gaps), od / "a1_coverage_gaps.csv", prov)
        raise rc.StopReport("5", f"ruling 4 supplement 2: MICE-coef lacks {len(gaps)} row(s) "
                                 f"of the pilot common set: {gaps}")
    print("[coverage] every pilot common row is estimated by MICE-coef (15 cells)", flush=True)
    rc.write_csv(pd.DataFrame(facts), od / "a1_object_facts.csv", prov)
    for (regime, s), M in mats.items():
        rc.write_csv(M, od / "M" / f"M_MICE-coef_{regime}_s{s}.csv", prov, index=True)
    cells, pairs, b_tap, b_d = recovery(mats, rb.OBJ)
    res = {"vs_TAP": paired(b_tap), "vs_D": paired(b_d),
           "blocks_vs_TAP": {str(k): v.tolist() for k, v in b_tap.items()},
           "blocks_vs_D": {str(k): v.tolist() for k, v in b_d.items()},
           "note": "object added after the fact at R2 (unit 3-5); scoring as "
                   "published; row set = pilot common AND MICE-coef rows"}
    rc.write_csv(cells, od / "a1_cells.csv", prov)
    rc.write_csv(pairs, od / "a1_pairs_cells.csv", prov)
    rc.write_csv(by_regime(cells), od / "a1_by_regime.csv", prov)
    rc.write_json(res, od / "a1_paired.json", prov)
    print(f"[done] A1 -> {od}: vs TAP T {res['vs_TAP']['printed']['T']}, vs D T "
          f"{res['vs_D']['printed']['T']}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_a1: " + msg, flush=True)
        ok = ok and bool(cond)

    cols = ["a", "b", "c", "d"]

    def mat(rows):
        return pd.DataFrame(rows, index=cols, columns=cols, dtype=float)

    full = mat([[0, .5, .3, .2], [.1, 0, .6, .3], [.3, .3, 0, .4], [.2, .2, .6, 0]])
    nob = full.copy()
    nob.loc["b"] = 0.0
    nod = full.copy()
    nod.loc["d"] = 0.0
    common = common_rows({"x": full, "y": nob, "z": nod})
    check(common.tolist() == [True, False, True, False], "pilot common = AND of measured rows")
    raw = full.copy()
    raw.loc["c"] = np.nan
    gaps = coverage_gaps(common, as_scored(raw, cols), cols, {"a": "pmm", "c": "const"})
    check(gaps == [{"row": "c", "step_kind": "const"}], "a common row the object lacks is named with its step kind")
    raw.loc["a"] = np.nan
    gaps = coverage_gaps(common, as_scored(raw, cols), cols, {"c": "const"})
    check(gaps == [{"row": "a", "step_kind": "unvisited"}, {"row": "c", "step_kind": "const"}],
          "an unvisited column is reported as 'unvisited'")
    G = mat([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
    r = cell_scores(full, nod, full, G, np.array([True, True, True, True]))
    check(r["d_vs_tap"] == 0.0 and r["keep"].all(), "object equal to TAP gives a zero difference")
    r = cell_scores(nob, full, full, G, np.array([True, True, True, True]))
    check(r["keep"].tolist() == [True, False, True, True],
          "the row set is pilot common AND the object's own rows")
    blocks = {s: np.array([0.1, -0.05, 0.2]) for s in SSEEDS}
    pr = paired(blocks)
    check(pr["n_cells"] == 15 and pr["n_cells_above"] == 10 and pr["printed"]["T"] == "+0.100"
          and pr["n_seeds"] == 5, "paired readout: _family plus the count above zero")
    cells = pd.DataFrame([{"regime": rg, "seed": s, "method": "X", "auroc": 0.5 + i / 100,
                           "auprc": 0.4, "prec_at_k": 0.3, "shd": 7 + i}
                          for rg in REGIMES for i, s in enumerate(SSEEDS)])
    br = by_regime(cells)
    check(list(br.auroc_printed) == ["0.520"] * 3 and list(br.shd_printed) == ["9.0"] * 3,
          "per-regime five-seed means printed as the recovery table prints them")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
