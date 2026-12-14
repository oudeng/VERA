"""P9-B A2 -- seed stability of MICE-coef on MIMIC and eICU (§4.3 A2).

Input: prior_attribution.load_real_case(ds) (the stability batch's reader:
derived table, MAR 30% mask, schema), seeds 1, 2, 3, 5, 8; one fit per seed.

Statistics (five_way_stability.py, functions imported unchanged):
  * rows = the object's own rows: rows not all NaN in the first seed's
    matrix, and every seed must cover the same rows (:145-150; else §6.5);
    matrices fillna(0.0) and passed to _pairs_rows (:107-128, :158), which
    keeps 4 places; mean and min of the 10 pair rho and the mean of J@3 from
    those 4-place values, rounded to 4 as :213-221 does.
  * agreement with TAP (ruling 5 (b)): the statement at :169-172 rewritten --
    round(spearmanr(_vec(M.fillna(0.0), keep), _vec(P, keep)).statistic, 4),
    _vec imported unchanged; P = archived P_{ds}_seed1_cpu_t2.csv reindexed to
    the stability features; 5-seed mean rounded to 4. K3 checks this rewrite
    for MissForest-importance against fiveway_agreement_with_P.csv.
  * unrounded pair rho / J@3 and TAP rho by the same expressions without
    round(), for the record only.
  * SNI-D restricted to MICE-coef's rows: the same functions on the archived
    T2f D (five_way_stability.py:136), with keep = MICE-coef's rows.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_a2_stability.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

import rb_common as rb

DATASETS = ["MIMIC", "eICU"]
SEEDS = [1, 2, 3, 5, 8]
STAB = rc.RESULTS / "T2f_d_stability"


def own_rows(raw: dict) -> np.ndarray:
    """five_way_stability.py:145-150 for one object: rows not all NaN in the
    first seed; every seed must cover the same rows."""
    first = raw[SEEDS[0]]
    keep = ~first.isna().all(axis=1).to_numpy()
    for s in SEEDS:
        got = ~raw[s].isna().all(axis=1).to_numpy()
        if not (got == keep).all():
            raise rc.StopReport("5", f"row coverage differs between seed {SEEDS[0]} and seed {s}")
    return keep


def stability_rows(raw: dict, group: str) -> tuple[np.ndarray, dict, list]:
    """(keep, filled matrices, _pairs_rows output) for an object's own rows."""
    from five_way_stability import _pairs_rows
    keep = own_rows(raw)
    mats = {s: raw[s].fillna(0.0) for s in SEEDS}
    return keep, mats, _pairs_rows(mats, keep, group, f"rows{int(keep.sum())}")


def pairs_unrounded(mats: dict, keep: np.ndarray, group: str) -> list:
    """five_way_stability.py:113-127 without round(): record only."""
    from scipy.stats import spearmanr
    rows = []
    for a, b in combinations(sorted(mats), 2):
        A, B = mats[a].to_numpy(float), mats[b].to_numpy(float)
        d = len(A)
        off = ~np.eye(d, dtype=bool)
        sel = off & keep[:, None]
        rec = {"group": group, "a": a, "b": b,
               "spearman_unrounded": float(spearmanr(A[sel], B[sel]).statistic)}
        for k in (3, 5):
            ta = {(i, j) for i in range(d) if keep[i] for j in np.argsort(-A[i] * off[i])[:k]}
            tb = {(i, j) for i in range(d) if keep[i] for j in np.argsort(-B[i] * off[i])[:k]}
            rec[f"top{k}_jaccard_unrounded"] = len(ta & tb) / max(len(ta | tb), 1)
        rows.append(rec)
    return rows


def tap_rho(M: pd.DataFrame, P: pd.DataFrame, keep: np.ndarray, rounded: bool = True) -> float:
    """five_way_stability.py:169-172, rewritten (ruling 5 (b))."""
    from five_way_stability import _vec
    from scipy.stats import spearmanr
    r = spearmanr(_vec(M.fillna(0.0), keep), _vec(P, keep))
    return round(float(r.statistic), 4) if rounded else float(r.statistic)


def summary4(pair_rows: list, rhos: list) -> dict:
    """five_way_stability.py:213-221 on one object's rows."""
    g = pd.DataFrame(pair_rows)
    return {"stability_mean": round(float(g.spearman.mean()), 4),
            "stability_min": round(float(g.spearman.min()), 4),
            "top3_jaccard_mean": round(float(g.top3_jaccard.mean()), 4),
            "rho_with_P_mean": round(float(pd.Series(rhos).astype(float).mean()), 4),
            "n_pairs": int(len(g))}


def archived_inputs(ds: str) -> tuple[dict, list, pd.DataFrame]:
    """five_way_stability.py:136-140: archived SNI-D (T2f) and P."""
    D = {s: pd.read_csv(STAB / f"D_{ds}_seed{s}_cpu_t2.csv", index_col=0) for s in SEEDS}
    feats = list(D[SEEDS[0]].index)
    P = pd.read_csv(rc.archived_tap_file(ds), index_col=0).reindex(index=feats, columns=feats)
    return D, feats, P


def readout(ds: str, raw: dict, D: dict, feats: list, P: pd.DataFrame) -> dict:
    keep, mats, prs = stability_rows(raw, f"{ds}|{rb.OBJ}")
    rhos = [tap_rho(raw[s], P, keep) for s in SEEDS]
    rhos_u = [tap_rho(raw[s], P, keep, rounded=False) for s in SEEDS]
    from five_way_stability import _pairs_rows
    n = int(keep.sum())
    d_prs = _pairs_rows(D, keep, f"{ds}|SNI-D", f"rows{n}_of_{rb.OBJ}")
    d_rhos = [tap_rho(D[s], P, keep) for s in SEEDS]
    return {"keep": keep, "rows": [f for f, k in zip(feats, keep) if k],
            "pairs": prs, "pairs_unrounded": pairs_unrounded(mats, keep, f"{ds}|{rb.OBJ}"),
            "rho": rhos, "rho_unrounded": rhos_u,
            "summary": summary4(prs, rhos),
            "sni_d_pairs": d_prs, "sni_d_rho": d_rhos,
            "sni_d_summary": summary4(d_prs, d_rhos)}


def main() -> int:
    from prior_attribution import load_real_case
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    od = rc.out_dir("rb/a2", a.out_suffix)
    print(f"[start] A2 first fit at {rc.now_iso()} commit {commit}", flush=True)
    facts, pairs, pairs_u, rho_rows, summ, d_pairs = [], [], [], [], [], []
    for ds in DATASETS:
        D, feats, P = archived_inputs(ds)
        missing, mask_df, cat, cont = load_real_case(ds)
        if sorted(missing.columns) != sorted(feats):
            raise rc.StopReport("5", f"{ds}: input features differ from the stability features")
        raw = {}
        for s in SEEDS:
            M, f = rb.fit_coef(missing, cat, cont, seed=s)
            raw[s] = M.reindex(index=feats, columns=feats)
            facts.append(rb.facts_row("A2", f"{ds}|s{s}", f))
            print(f"[fit] {ds} s{s}: visited {f['n_visited']}, undefined {f['n_undefined']}, "
                  f"uniform {f['n_uniform']}, kinds {f['kinds_of_taken_steps']}", flush=True)
        r = readout(ds, raw, D, feats, P)
        for s in SEEDS:
            rc.write_csv(raw[s], od / "M" / f"M_MICE-coef_{ds}_seed{s}.csv", prov, index=True)
        pairs += r["pairs"]
        pairs_u += r["pairs_unrounded"]
        d_pairs += r["sni_d_pairs"]
        for s, v, vu, dv in zip(SEEDS, r["rho"], r["rho_unrounded"], r["sni_d_rho"]):
            rho_rows.append({"dataset": ds, "seed": s, "rows": f"rows{len(r['rows'])}",
                             "MICE-coef_rho_with_P": v, "MICE-coef_rho_with_P_unrounded": vu,
                             "SNI-D_same_rows_rho_with_P": dv})
        summ.append({"dataset": ds, "object": rb.OBJ, "n_rows": len(r["rows"]),
                     "rows": ";".join(r["rows"]), **r["summary"]})
        summ.append({"dataset": ds, "object": "SNI-D on MICE-coef's rows",
                     "n_rows": len(r["rows"]), "rows": ";".join(r["rows"]), **r["sni_d_summary"]})
    rc.write_csv(pd.DataFrame(facts), od / "a2_object_facts.csv", prov)
    rc.write_csv(pd.DataFrame(pairs), od / "a2_pairs.csv", prov)
    rc.write_csv(pd.DataFrame(pairs_u), od / "a2_pairs_unrounded_record_only.csv", prov)
    rc.write_csv(pd.DataFrame(d_pairs), od / "a2_sni_d_same_rows_pairs.csv", prov)
    rc.write_csv(pd.DataFrame(rho_rows), od / "a2_rho_with_P.csv", prov)
    rc.write_csv(pd.DataFrame(summ), od / "a2_summary.csv", prov)
    print(f"[done] A2 -> {od}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_a2: " + msg, flush=True)
        ok = ok and bool(cond)

    g = np.random.default_rng(5)
    feats = list("abcdef")
    base = np.abs(g.standard_normal((6, 6)))
    raw = {}
    for s in SEEDS:
        A = base + 0.05 * np.abs(g.standard_normal((6, 6)))
        np.fill_diagonal(A, 0.0)
        M = pd.DataFrame(A / A.sum(axis=1, keepdims=True), index=feats, columns=feats)
        M.loc["b"] = np.nan
        raw[s] = M
    keep, mats, prs = stability_rows(raw, "T|X")
    check(keep.tolist() == [True, False, True, True, True, True] and len(prs) == 10
          and prs[0]["rows"] == "rows5", "own rows exclude the all-NaN row; 10 pairs")
    pu = pairs_unrounded(mats, keep, "T|X")
    check(all(abs(p["spearman"] - round(u["spearman_unrounded"], 4)) == 0.0
              and p["top3_jaccard"] == round(u["top3_jaccard_unrounded"], 4)
              for p, u in zip(prs, pu)), "rounded pairs = round(unrounded, 4)")
    bad = dict(raw)
    bad[SEEDS[2]] = raw[SEEDS[2]].copy()
    bad[SEEDS[2]].loc["c"] = np.nan
    try:
        own_rows(bad)
        check(False, "coverage that differs between seeds stops")
    except rc.StopReport as e:
        check(e.clause == "5", "coverage that differs between seeds stops (§6.5)")
    P = raw[SEEDS[0]].fillna(0.0)
    check(tap_rho(raw[SEEDS[0]], P, keep) == 1.0, "TAP rho of a matrix with itself on its rows is 1")
    s4 = summary4([{"spearman": 0.1234, "top3_jaccard": 0.5}, {"spearman": 0.2, "top3_jaccard": 1.0}],
                  [0.3, 0.4])
    check(s4 == {"stability_mean": 0.1617, "stability_min": 0.1234, "top3_jaccard_mean": 0.75,
                 "rho_with_P_mean": 0.35, "n_pairs": 2}, "summary rounds as the published pipeline")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
