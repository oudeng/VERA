"""P9-A RA4 -- sensitivity of the average-rank table to the method set (unit 3-10).

§4 RA4, declared reading 7 and ruling 7 (reports/P9_A/CrossCheck_P9A_rulings.md).
The algorithm is the published one, reporting/table_avg_rank_r1.build_table,
unchanged:
  (i)  nine methods: build_table(load_runs(grid)) -- also control K3;
  (ii) without GAIN and TabCSDI: runs filtered to the seven methods first, then
       build_table(..., expected=SEVEN) (CrossCheck ruler 3 item 4: changing
       `expected` alone skips every setting).
Also reported, per average-rank column (five metrics and Overall):
  * whether the seven methods come in the same order in (i) and (ii);
  * SNI's position in (i) (of 9) and in (ii) (of 7), 1 = lowest mean rank.
Neg.-R^2 is per method and is only checked to be identical in (i) and (ii).

Ties (ruling 7, set after RA4's first run stopped on a tie in the R^2 column;
it replaces reading 7's "a tie stops"): methods whose average ranks are exactly
equal are tied and share a position band (e.g. 5-6), in all six columns. The
order comparison treats a tied group as one position. Exactness: every rank
record is a multiple of 1/2 (rank(method="average")) and every method in a
column has the same number n of records, so the rank sum S is recovered from
build_table's mean v as S = round(2 v n) / 2, checked by |2 v n - 2 S| < 1e-6
and float(S / n) == v (a failed check stops, §6.6); ties are equal fractions
S / n.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra4_avg_rank.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
from fractions import Fraction

import numpy as np
import pandas as pd

from reporting.table_avg_rank_r1 import EXPECTED_METHODS, build_table
from stats.aggregate_grid import load_runs

SEVEN = [m for m in EXPECTED_METHODS if m not in ("GAIN", "TabCSDI")]
RANK_COLS = ["NRMSE", "MAE", "$R^2$", "Accuracy", "Macro-F1", "Overall"]
NEG = "Neg.-$R^2$"


def both_tables(runs: pd.DataFrame):
    t9, d9 = build_table(runs)
    runs7 = runs[runs.method.isin(SEVEN)]
    t7, d7 = build_table(runs7, expected=SEVEN)
    return t9, d9, t7, d7


def exact_mean(v: float, n: int) -> Fraction:
    """The exact average rank S/n behind build_table's float mean v (ruling 7,
    supplement 2). S is a multiple of 1/2."""
    s2 = round(v * n * 2)
    if abs(v * n * 2 - s2) >= 1e-6 or float(Fraction(s2, 2 * n)) != v:
        raise rc.StopReport("6", f"average rank {v!r} over n={n} is not a half-integer sum / n")
    return Fraction(s2, 2 * n)


def n_records(diag: dict) -> dict:
    spm = diag["settings_per_metric"]
    out = {c: int(spm[c]) for c in RANK_COLS if c != "Overall"}
    out["Overall"] = int(sum(spm.values()))
    return out


def exact_table(t: pd.DataFrame, diag: dict) -> dict:
    n = n_records(diag)
    return {c: {m: exact_mean(float(t.loc[m, c]), n[c]) for m in t.index} for c in RANK_COLS}


def tie_groups(vals: dict, methods: list[str]) -> list[list[str]]:
    """Methods grouped by exactly equal value, groups ascending; within a group
    the methods keep the table's order."""
    return [[m for m in methods if vals[m] == v] for v in sorted({vals[m] for m in methods})]


def band(groups: list[list[str]], m: str) -> str:
    start = 1
    for g in groups:
        if m in g:
            return str(start) if len(g) == 1 else f"{start}-{start + len(g) - 1}"
        start += len(g)
    raise KeyError(m)


def order_str(groups: list[list[str]]) -> str:
    return " < ".join(g[0] if len(g) == 1 else "{" + " = ".join(g) + "}" for g in groups)


def ties_str(groups: list[list[str]]) -> str:
    return "; ".join(" = ".join(g) for g in groups if len(g) > 1)


def compare(t9: pd.DataFrame, d9: dict, t7: pd.DataFrame, d7: dict):
    if d9["n_cells_skipped_partial"] or d7["n_cells_skipped_partial"]:
        raise rc.StopReport("5", f"partial settings skipped: (i) {d9['n_cells_skipped_partial']}, "
                            f"(ii) {d7['n_cells_skipped_partial']}")
    if d9.get("settings_per_metric") != d7.get("settings_per_metric"):
        raise rc.StopReport("5", "the two method sets rank different settings: "
                            f"{d9.get('settings_per_metric')} vs {d7.get('settings_per_metric')}")
    if list(t9.columns) != RANK_COLS + [NEG] or list(t7.columns) != RANK_COLS + [NEG]:
        raise rc.StopReport("5", f"unexpected columns {list(t9.columns)} / {list(t7.columns)}")
    neg9, neg7 = t9[NEG].reindex(SEVEN), t7[NEG].reindex(SEVEN)
    if not np.array_equal(neg9.to_numpy(), neg7.to_numpy()):
        raise rc.StopReport("5", "Neg.-R^2 differs between (i) and (ii)")
    for name, t in (("(i)", t9), ("(ii)", t7)):
        if t[RANK_COLS].isna().any().any():
            raise rc.StopReport("5", f"{name}: missing values")
    x9, x7 = exact_table(t9, d9), exact_table(t7, d7)
    n9, n7 = n_records(d9), n_records(d7)
    rows, sums = [], []
    for c in RANK_COLS:
        g9 = tie_groups(x9[c], list(t9.index))
        g9_7 = tie_groups(x9[c], [m for m in t9.index if m in SEVEN])
        g7 = tie_groups(x7[c], list(t7.index))
        rows.append({"column": c,
                     "same_order_of_7": [set(g) for g in g9_7] == [set(g) for g in g7],
                     "order_7_in_i": order_str(g9_7), "order_7_in_ii": order_str(g7),
                     "SNI_position_in_i_of_9": band(g9, "SNI"),
                     "SNI_position_in_ii_of_7": band(g7, "SNI"),
                     "ties_in_i": ties_str(g9), "ties_in_ii": ties_str(g7)})
        for name, x, n in (("(i)", x9, n9), ("(ii)", x7, n7)):
            for m, f in x[c].items():
                sums.append({"set": name, "column": c, "method": m, "n_records": n[c],
                             "rank_sum": float(f * n[c]),
                             "average_rank_exact": f"{f.numerator}/{f.denominator}"})
    return pd.DataFrame(rows), pd.DataFrame(sums)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA4 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra4", a.out_suffix)
    runs = load_runs(rc.GRID)
    t9, d9, t7, d7 = both_tables(runs)
    cmp_, sums = compare(t9, d9, t7, d7)
    rc.write_csv(t9.reset_index().rename(columns={"index": "method"}),
                 od / "ra4_table_i_9methods.csv", prov)
    rc.write_csv(t7.reset_index().rename(columns={"index": "method"}),
                 od / "ra4_table_ii_7methods.csv", prov)
    rc.write_csv(cmp_, od / "ra4_order_comparison.csv", prov)
    rc.write_csv(sums, od / "ra4_rank_sums_exact.csv", prov)
    rc.write_json({"n_runs_loaded": int(len(runs)),
                   "n_runs_7methods": int(runs.method.isin(SEVEN).sum()),
                   "tie_rule": "ruling 7 (set after RA4's first run stopped on a tie)",
                   "diag_i": {k: v for k, v in d9.items() if k != "skipped_examples"},
                   "diag_ii": {k: v for k, v in d7.items() if k != "skipped_examples"}},
                  od / "ra4_diag.json", prov)
    print(f"[done] RA4 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra4: " + msg, flush=True)
        ok = ok and bool(cond)

    # fixture: 9 methods, 3 cells; method k has error k
    def fixture(edit=None):
        rows = []
        for ci, ds in enumerate(("X", "Y", "Z")):
            for s in (1, 2):
                for k, m in enumerate(EXPECTED_METHODS):
                    e = 0.1 * (k + 1)
                    if edit:
                        e = edit(ds, m, e)
                    rows.append({"dataset": ds, "mechanism": "MAR", "rate": 0.3, "seed": s,
                                 "method": m, "cont_NRMSE": e, "cont_MAE": e,
                                 "cont_R2": 1 - e - 0.001 * ci, "cat_Accuracy": 1 - e,
                                 "cat_Macro-F1": 1 - e})
        return pd.DataFrame(rows)

    runs = fixture()
    t9, d9, t7, d7 = both_tables(runs)
    check(d7["n_cells_skipped_partial"] == 0 and len(t7) == 7,
          "filtering runs to the 7 methods first ranks every setting")
    t_bad, d_bad = build_table(runs, expected=SEVEN)
    check(d_bad["n_cells_skipped_partial"] > 0 and t_bad.empty,
          "expected=7 without filtering skips every setting (CrossCheck ruler 3.4)")
    cmp_, sums = compare(t9, d9, t7, d7)
    check(cmp_.same_order_of_7.all() and (cmp_.ties_in_i == "").all(),
          "monotone fixture: same order of the 7, no ties")
    check((cmp_.SNI_position_in_i_of_9 == "9").all() and (cmp_.SNI_position_in_ii_of_7 == "7").all(),
          "SNI position counted from the lowest mean rank (1 = best)")
    # exact means: ranks (1, 2, 2) over n = 3 -> 5/3, a float that is not exact
    v = float(pd.Series([1.0, 2.0, 2.0]).mean())
    check(exact_mean(v, 3) == Fraction(5, 3) and exact_mean(292 / 57, 57) == Fraction(292, 57),
          "exact average rank recovered from the float mean (5/3, 292/57)")
    try:
        exact_mean(0.123, 3)
        check(False, "non-half-integer sum stops")
    except rc.StopReport:
        check(True, "a mean that is not (half-integer sum)/n stops")

    # KNN tied with MeanMode on NRMSE / MAE in every cell -> both 1.5
    tie = fixture(lambda ds, m, e: 0.1 if m == "KNN" else e)
    cmp2, _ = compare(*both_tables(tie))
    r = cmp2.set_index("column").loc["NRMSE"]
    check(r.ties_in_i == "MeanMode = KNN" and r.order_7_in_i.startswith("{MeanMode = KNN} < MICE")
          and r.same_order_of_7, "a tie is reported, shares a position, and is one position in the order")
    # SNI tied with TabCSDI in (i) only: band 8-9 of 9; alone in (ii): 7 of 7
    tie2 = fixture(lambda ds, m, e: 0.8 if m == "SNI" else e)
    cmp3, _ = compare(*both_tables(tie2))
    r = cmp3.set_index("column").loc["MAE"]
    check(r.SNI_position_in_i_of_9 == "8-9" and r.SNI_position_in_ii_of_7 == "7"
          and r.same_order_of_7 and r.ties_in_ii == "",
          "SNI in a tie: position band; a tie with a dropped method vanishes in the 7-method order")
    # different weak orders are detected
    g_a = tie_groups({"a": Fraction(1), "b": Fraction(1), "c": Fraction(2)}, ["a", "b", "c"])
    g_b = tie_groups({"a": Fraction(1), "b": Fraction(2), "c": Fraction(2)}, ["a", "b", "c"])
    check([set(g) for g in g_a] != [set(g) for g in g_b] and band(g_a, "c") == "3"
          and band(g_b, "b") == "2-3", "weak orders compared as sequences of tied groups")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
