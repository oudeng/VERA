"""P9-A RA3 -- cross-seed stability of D on all seven datasets (unit 3-9).

§4 RA3 with ruling 3 (and its supplement) and ruling 4:
  * per seed pair: Spearman rho over all off-diagonal cells of the d rows, and
    top-3 Jaccard -- computed by calling five_way_stability._pairs_rows, the
    function behind the published table (:107-128), with every row kept;
  * per seed: Spearman of D with TAP_0, exactly as five_way_stability.py:165-172
    (spearmanr(_vec(D.fillna(0), keep), _vec(P, keep)), P reindexed to D's
    labels as at :139-140);
  * reported values are the published pipeline's 4-decimal values; means and
    minima are taken over those (ruling 3). Unrounded pair and seed values are
    stored alongside under *_unrounded_record_only (supplement), and are not
    used for any reported number.

main: 7 datasets, MAR 30%, seeds 1,2,3,5,8 (10 pairs): rho mean, rho min, J@3
mean, TAP-correlation mean over 5 seeds, with d and the table's row count.
secondary: CDC2022 MCAR 30% and real pattern; the other 8 settings of the other
six datasets. TAP as in RA1 (archived for MIMIC/eICU MAR 30%, else computed;
real pattern per seed and annotated, ruling 4 supplement 4). No fit or test of
any trend with dimension.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra3_stability.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd

from five_way_stability import _pairs_rows, _vec
from ra1_row_entropy import REAL_NOTE, grid_D, grid_tap


def pairs_unrounded(mats: dict, keep_rows: np.ndarray) -> list[dict]:
    """_pairs_rows (five_way_stability.py:107-128) line for line, without the
    round(..., 4) calls. Record only (ruling 3 supplement)."""
    from scipy.stats import spearmanr
    rows = []
    for a, b in combinations(sorted(mats), 2):
        A, B = mats[a].to_numpy(float), mats[b].to_numpy(float)
        d = len(A)
        off = ~np.eye(d, dtype=bool)
        sel = off & keep_rows[:, None]
        r = spearmanr(A[sel], B[sel])
        rec = {"a": a, "b": b, "spearman": float(r.statistic)}
        for k in (3,):
            ta = {(i, j) for i in range(d) if keep_rows[i]
                  for j in np.argsort(-A[i] * off[i])[:k]}
            tb = {(i, j) for i in range(d) if keep_rows[i]
                  for j in np.argsort(-B[i] * off[i])[:k]}
            rec[f"top{k}_jaccard"] = len(ta & tb) / max(len(ta | tb), 1)
        rows.append(rec)
    return rows


def stability_cell(Ds: dict, taps) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ds: seed -> D (same label order). taps: one TAP or seed -> TAP.
    Returns (pairs, per-seed TAP correlation), each with 4-decimal reported
    values and *_unrounded_record_only columns."""
    from scipy.stats import spearmanr
    seeds = sorted(Ds)
    labels = list(Ds[seeds[0]].index)
    for s in seeds:
        if list(Ds[s].index) != labels or list(Ds[s].columns) != labels:
            raise rc.StopReport("5", f"D labels differ between seeds {seeds[0]} and {s}")
    d = len(labels)
    keep = np.ones(d, dtype=bool)
    pub = _pairs_rows(Ds, keep, "r2", f"own{d}")
    raw = pairs_unrounded(Ds, keep)
    prs = []
    for p, u in zip(pub, raw):
        assert (p["a"], p["b"]) == (u["a"], u["b"])
        if round(u["spearman"], 4) != p["spearman"] or round(u["top3_jaccard"], 4) != p["top3_jaccard"]:
            raise rc.StopReport("6", f"unrounded record disagrees with _pairs_rows for pair {p['a']}-{p['b']}")
        prs.append({"a": p["a"], "b": p["b"], "spearman": p["spearman"],
                    "top3_jaccard": p["top3_jaccard"],
                    "spearman_unrounded_record_only": u["spearman"],
                    "top3_jaccard_unrounded_record_only": u["top3_jaccard"]})
    ag = []
    for s in seeds:
        P = taps[s] if isinstance(taps, dict) else taps
        if set(map(str, P.index)) != set(labels):
            raise rc.StopReport("5", f"TAP labels differ from D's (seed {s})")
        P = P.reindex(index=labels, columns=labels)
        r = spearmanr(_vec(Ds[s].fillna(0.0), keep), _vec(P, keep))
        ag.append({"seed": s, "rho_with_tap": round(float(r.statistic), 4),
                   "rho_with_tap_unrounded_record_only": float(r.statistic)})
    return pd.DataFrame(prs), pd.DataFrame(ag)


def cell_summary(pairs: pd.DataFrame, ag: pd.DataFrame) -> dict:
    """Means and minima of the 4-decimal values (ruling 3)."""
    return {"n_pairs": int(len(pairs)), "rho_mean": float(pairs.spearman.mean()),
            "rho_min": float(pairs.spearman.min()),
            "j3_mean": float(pairs.top3_jaccard.mean()),
            "tapcorr_mean": float(ag.rho_with_tap.mean()), "n_seeds": int(len(ag))}


def table_rows() -> dict:
    """Row count of each dataset's table, from the TAP manifest (written by
    tap_compute.py inside its compute_P calls, ruling 4 supplement 3)."""
    man = json.loads((rc.TAP_DIR / "tap_manifest.json").read_text())
    out: dict = {}
    for c in man["cells"]:
        out.setdefault(c["dataset"], set()).add(c["n_rows"])
    bad = {k: v for k, v in out.items() if len(v) != 1}
    if bad or set(out) != set(rc.DATASETS7):
        raise rc.StopReport("5", f"table row counts not unique per dataset: {out}")
    return {k: v.pop() for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA3 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra3", a.out_suffix)
    nrows = table_rows()
    all_pairs, all_ag, summ = [], [], []
    for ds, mech, rt in rc.grid_cells():
        setting = rc.cell_name(ds, mech, rt)[len(ds) + 1:]
        readout = "main" if (mech == "MAR" and rt == "30per") else "secondary"
        Ds = grid_D(ds, mech, rt)
        taps, src = grid_tap(ds, mech, rt)
        pairs, ag = stability_cell(Ds, taps)
        key = {"readout": readout, "dataset": ds, "setting": setting}
        all_pairs += [{**key, **r} for r in pairs.to_dict("records")]
        all_ag += [{**key, **r} for r in ag.to_dict("records")]
        summ.append({**key, "d": len(Ds[rc.SEEDS[0]]), "n_rows_table": nrows[ds],
                     **cell_summary(pairs, ag), "tap_source": src,
                     "note": REAL_NOTE if mech == rc.REAL else ""})
        print(f"[ok] {readout} {ds} {setting}", flush=True)
    sdf = pd.DataFrame(summ)
    if (sdf.readout == "main").sum() != 7 or (sdf.readout == "secondary").sum() != 50:
        raise rc.StopReport("5", "RA3 row counts are not 7 / 50")
    rc.write_csv(sdf, od / "ra3_summary.csv", prov)
    rc.write_csv(pd.DataFrame(all_pairs), od / "ra3_pairs.csv", prov)
    rc.write_csv(pd.DataFrame(all_ag), od / "ra3_tapcorr.csv", prov)
    print(f"[done] RA3 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra3: " + msg, flush=True)
        ok = ok and bool(cond)

    rng = np.random.default_rng(3)
    labels = [f"v{i}" for i in range(6)]

    def rand_D():
        A = rng.random((6, 6))
        np.fill_diagonal(A, 0.0)
        A = A / A.sum(axis=1, keepdims=True)
        return pd.DataFrame(A, index=labels, columns=labels)

    D0 = rand_D()
    pairs, ag = stability_cell({1: D0, 2: D0.copy(), 3: D0.copy()}, D0)
    check(len(pairs) == 3 and (pairs.spearman == 1.0).all()
          and (pairs.top3_jaccard == 1.0).all(), "identical D: rho = 1, J@3 = 1 on every pair")
    check((ag.rho_with_tap == 1.0).all(), "D equal to TAP: correlation 1")
    Ds = {s: rand_D() for s in (1, 2, 3, 5, 8)}
    pairs, ag = stability_cell(Ds, rand_D())
    check(len(pairs) == 10 and list(zip(pairs.a, pairs.b))[:2] == [(1, 2), (1, 3)],
          "five seeds give the 10 pairs in sorted order")
    check(all(round(u, 4) == r for u, r in zip(pairs.spearman_unrounded_record_only,
                                               pairs.spearman))
          and not all(u == r for u, r in zip(pairs.spearman_unrounded_record_only,
                                             pairs.spearman)),
          "reported rho = round(unrounded, 4); unrounded kept as record")
    s = cell_summary(pairs, ag)
    check(s["rho_mean"] == float(pairs.spearman.mean()) and s["n_pairs"] == 10,
          "mean over the 4-decimal values (ruling 3)")
    # J@3 by hand: rows with known top 3
    A = pd.DataFrame(0.0, index=labels, columns=labels)
    B = pd.DataFrame(0.0, index=labels, columns=labels)
    for i in range(6):
        others = [j for j in range(6) if j != i]
        b_vals = [5, 4, 1, 3, 2] if i == 0 else [5, 4, 3, 2, 1]
        for r_, j in enumerate(others):
            A.iloc[i, j] = 5 - r_                      # top 3 = others[0:3]
            B.iloc[i, j] = b_vals[r_]                  # row 0: others[0,1,3]
    p2, _ = stability_cell({1: A, 2: B}, A)
    # 18 (row, col) pairs each; one swapped in row 0 -> 17 / (18 + 18 - 17)
    check(abs(p2.top3_jaccard_unrounded_record_only[0] - 17 / 19) < 1e-15,
          "J@3 = |inter| / |union| over (row, col) sets: 17/19 when one top-3 cell swaps")
    shuffled = D0.reindex(index=labels[::-1], columns=labels[::-1])
    _, ag2 = stability_cell({1: D0, 2: D0.copy()}, shuffled)
    check((ag2.rho_with_tap == 1.0).all(), "TAP reindexed to D's labels before correlating")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
