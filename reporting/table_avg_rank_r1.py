"""R4.1 -- Table 1 (average rank + divergence) for the R1 grid.

The most important table in the paper, so (P4-D) it does not first-run on the
complete grid: `--selftest` exercises the rank machinery on fixtures with
known answers, and any run on an incomplete grid is forced into a scratch
path under a PARTIAL_DO_NOT_USE_ name with a banner caption -- a table built
from 30% of the cells looks entirely plausible, which is exactly what makes
it dangerous. `--final` (the only way to write into reporting/out) refuses
unless every expected run is present and no cell was skipped.

Differences from the R0 exemplar (table_avg_rank.py), each ruled:
  * seed MEDIAN per cell before ranking (A-10), not the mean;
  * a divergence column (share of runs with R^2 < 0), MeanMode flagged as
    the definitional reference (aggregate_grid.REFERENCE_METHODS);
  * a (cell, metric) is ranked only if EVERY expected method has a value --
    partial cells are counted and reported, never silently ranked.

    PYTHONHASHSEED=2025 python reporting/table_avg_rank_r1.py --selftest
    PYTHONHASHSEED=2025 python reporting/table_avg_rank_r1.py \
        --grid results/P2_main_grid --scratch <dir>     # partial dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                    # noqa: E402
from reporting.latex import TableStyle, dataframe_to_tex, write_tex  # noqa: E402
from stats.aggregate_grid import REFERENCE_METHODS, load_runs   # noqa: E402

EXPECTED_METHODS = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE",
                    "HyperImpute", "TabCSDI", "SNI"]
DISPLAY = {"MeanMode": "Mean/Mode"}
METRICS = [("cont_NRMSE", "NRMSE", False), ("cont_MAE", "MAE", False),
           ("cont_R2", "$R^2$", True), ("cat_Accuracy", "Accuracy", True),
           ("cat_Macro-F1", "Macro-F1", True)]
EXPECTED_TOTAL_RUNS = 2565
R2C = CODE_ROOT / "results" / "R2_checks"
R1_PATH = R2C / "R1_hyperimpute_sensitivity.json"
R2_PATH = R2C / "R2_fallback_and_runtime.json"
NEG_COL = "Neg.-$R^2$"
_CAP_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def _run_name(r: dict) -> str:
    return (f"{r['dataset']}_{r['mechanism']}_{round(100 * float(r['rate']))}per_"
            f"{r['method']}_s{int(r['seed'])}")


def _printed(col: str, v: float) -> str:
    return rf"{100 * v:.0f}\%" if col == NEG_COL else f"{v:.2f}"


def _order(vals: pd.Series) -> list:
    """Methods in increasing order of value, exact ties grouped."""
    out = []
    for v in sorted(set(vals.tolist())):
        out.append(sorted(vals.index[vals == v].tolist()))
    return out


def fallback_sentence(table: pd.DataFrame, runs: pd.DataFrame,
                      r1: dict, r2: dict) -> str:
    """The note sentence on the two HyperImpute runs that returned a
    mean/mode fill. The count and the 285 come from readout R2 and are
    checked against this table's own runs; "changes no ordering in this
    table" is asserted on every column: the rank columns through readout R1
    (whose panel (i) must print exactly this table), the negative-R2 column
    by recomputing it here without the two runs."""
    fb = sorted(r2["facts"]["fallback_runs"]["value"])
    removed = r1["facts"]["removed"]["value"]
    if sorted(_run_name(r) for r in removed) != fb:
        raise ValueError(f"readouts R1 and R2 name different runs: {fb}")
    n_hi = int(r2["facts"]["hyperimpute_compared"]["value"])
    own = int((runs.method == "HyperImpute").sum())
    if n_hi != own or n_hi != int(r2["tables"]["per_method"]["HyperImpute"]
                                  ["compared"]):
        raise ValueError(f"HyperImpute runs: readout {n_hi}, grid {own}")
    if int(r2["tables"]["per_method"]["HyperImpute"]["equal"]) != len(fb):
        raise ValueError("readout R2: fallback count and per-method count "
                         "differ")
    cells = [c for c in r1["tables"]["cells"] if c["panel"] == "i"]
    want = {(m, c): _printed(c, float(table.loc[m, c]))
            for m in table.index for c in table.columns}
    got = {(c["method"], c["column"]): c["printed_now"] for c in cells}
    if got != want:
        raise ValueError("readout R1 panel (i) does not print this table")
    orders = [o for o in r1["tables"]["orders"] if o["panel"] == "i"]
    rank_cols = [c for c in table.columns if c != NEG_COL]
    if sorted(o["column"] for o in orders) != sorted(rank_cols) or not all(
            o["same"] and o["order_now"] == o["order_new"] for o in orders):
        raise ValueError("readout R1: an ordering of a rank column changes")
    drop = pd.Series(False, index=runs.index)
    for r in removed:
        drop |= ((runs.dataset == r["dataset"])
                 & (runs.mechanism == r["mechanism"])
                 & (runs.rate == float(r["rate"]))
                 & (runs.method == r["method"])
                 & (runs.seed == int(r["seed"])))
    if int(drop.sum()) != len(fb):
        raise ValueError("the fallback runs are not all in the grid")
    r2v = pd.to_numeric(runs.cont_R2, errors="coerce")

    def neg_share(mask):
        sub = runs[mask].assign(_neg=r2v[mask] < 0, _has=r2v[mask].notna())
        s = sub.groupby("method")[["_neg", "_has"]].sum()
        return (s._neg / s._has).reindex(table.index)
    now = neg_share(pd.Series(True, index=runs.index))
    new = neg_share(~drop)
    if not np.allclose(now.values, table[NEG_COL].values):
        raise ValueError("negative-R2 column not reproduced")
    if _order(now) != _order(new):
        raise ValueError("removing the fallback runs changes the order of "
                         "the negative-R2 column")
    if len(fb) not in _CAP_WORDS:
        raise ValueError(f"{len(fb)} runs: no number word")
    return (rf"{_CAP_WORDS[len(fb)]} of the {n_hi} HyperImpute runs returned "
            r"a mean/mode fill (Online Resource~1); they are included as "
            r"executed, and removing them changes no ordering in this table.")


def build_table(runs: pd.DataFrame, expected=EXPECTED_METHODS):
    """Pure core: (ranks table, diagnostics). Injectable for the selftest."""
    runs = runs.copy()
    runs["cellkey"] = (runs.dataset.astype(str) + "|" + runs.mechanism.astype(str)
                       + "|" + runs.rate.fillna(-1).astype(str))
    records = []            # one row per (cell, metric, method) rank record
    skipped_partial = []    # (cell, metric) with a value-holding method subset
    for (cell, mcol, label, hib) in [
            (c, m, l, h) for c in runs.cellkey.unique()
            for (m, l, h) in METRICS]:
        g = runs[runs.cellkey == cell]
        med = (g.groupby("method")[mcol]
               .apply(lambda v: pd.to_numeric(v, errors="coerce").median())
               .dropna())
        if not len(med):
            continue                       # metric undefined on this cell
        if set(med.index) != set(expected):
            skipped_partial.append((cell, label, sorted(set(expected)
                                                        - set(med.index))))
            continue                       # never rank a partial cell
        ranks = med.rank(ascending=not hib, method="average")
        for meth, r in ranks.items():
            records.append({"cell": cell, "metric": label, "method": meth,
                            "rank": float(r)})
    rec = pd.DataFrame(records)
    diag = {"n_rank_records": len(rec),
            "n_cells_skipped_partial": len(skipped_partial),
            "skipped_examples": skipped_partial[:5]}
    if not len(rec):
        return pd.DataFrame(), diag

    table = (rec.groupby(["method", "metric"])["rank"].mean()
             .unstack("metric").reindex(expected)
             [[l for (_, l, _) in METRICS if l in rec.metric.unique()]])
    table["Overall"] = rec.groupby("method")["rank"].mean().reindex(expected)

    r2 = pd.to_numeric(runs.cont_R2, errors="coerce")
    div = (runs.assign(_neg=r2 < 0, _has=r2.notna())
           .groupby("method")[["_neg", "_has"]].sum())
    table["Neg.-$R^2$"] = (div._neg / div._has).reindex(expected)
    diag["settings_per_metric"] = (rec.groupby("metric")["cell"].nunique()
                                   .to_dict())
    return table, diag


def emit(table: pd.DataFrame, diag: dict, out_path: Path, *,
         partial_banner: str | None, grid_path: str,
         fallback_note: str | None = None) -> Path:
    body = table.reset_index().rename(columns={"index": "method"})
    body["method"] = body["method"].map(
        lambda m: DISPLAY.get(m, m) + (r"$^{\dagger}$"
                                       if m in REFERENCE_METHODS else ""))
    for c in body.columns[1:]:
        if c == "Neg.-$R^2$":
            body[c] = body[c].map(lambda v: rf"{100*v:.0f}\%"
                                  if pd.notna(v) else "---")
        else:
            body[c] = body[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "---")
    caption = (r"Average rank across settings (seed medians; lower is "
               r"better) with the proportion of each method's runs that have "
               r"a negative $R^2$.")
    if partial_banner:
        caption = (r"\textbf{" + partial_banner + r"} " + caption)
    style = TableStyle(environment="table*", notes=(
        r"\textit{Protocol:} within each dataset $\times$ mechanism $\times$ "
        r"rate setting, the five seeds are reduced to their median before "
        r"ranking (every method and metric alike); a setting enters a "
        r"metric's ranking only when all nine methods report it. The Overall "
        r"column pools every (setting, metric) rank record. Neg.-$R^2$ is the "
        r"share of a method's runs with $R^2<0$; $^{\dagger}$ marks the "
        r"reference method for which a near-1 rate is definitional rather "
        r"than a failure."
        + (" " + fallback_note if fallback_note else ""),))
    up, down = r"$\uparrow$", r"$\downarrow$"
    metric_heads = [f"{l} {up if h else down}" for (_, l, h) in METRICS
                    if l in table.columns]
    tex = dataframe_to_tex(
        body, caption=caption, label="tab:avg_rank_r1",
        header=["Method"] + metric_heads + ["Overall", "Neg.-$R^2$"],
        style=style, escape_data=False)
    return write_tex(out_path, tex, provenance={
        "generator": "reporting/table_avg_rank_r1.py",
        "input": grid_path, "code_SNI commit": runconfig.git_commit(),
        **({"note inputs": f"{R1_PATH.relative_to(CODE_ROOT)}, "
                           f"{R2_PATH.relative_to(CODE_ROOT)}"}
           if fallback_note else {}),
        **{k: str(v) for k, v in diag.items()}})


def _selftest() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    meths = ["A", "B", "C", "D"]
    rows = []
    for ds in ("X", "Y"):
        for s in (1, 2):
            for m in meths:
                rows.append({"dataset": ds, "mechanism": "MAR", "rate": 0.3,
                             "seed": s, "method": m,
                             "cont_NRMSE": 0.5, "cont_MAE": 0.4,
                             "cont_R2": 0.2, "cat_Accuracy": np.nan,
                             "cat_Macro-F1": np.nan})
    t, d = build_table(pd.DataFrame(rows), expected=meths)
    check(np.allclose(t["NRMSE"], 2.5), "all-tied ranks = (m+1)/2 = 2.5")
    check(d["n_cells_skipped_partial"] == 0 and d["n_rank_records"] == 24,
          "tie case: 2 cells x 3 defined metrics x 4 methods = 24 records")
    check("Accuracy" not in t.columns, "all-NaN metric dropped, not ranked")

    rows2 = [dict(r) for r in rows]
    for r in rows2:                       # A dominates; direction-aware
        if r["method"] == "A":
            r.update(cont_NRMSE=0.1, cont_MAE=0.1, cont_R2=0.9)
    t2, _ = build_table(pd.DataFrame(rows2), expected=meths)
    check(t2.loc["A", "Overall"] == 1.0, "dominant method Overall rank 1.0")
    check(t2.loc["A", "$R^2$"] == 1.0,
          "higher-is-better direction respected for R2")

    rows3 = [r for r in rows2 if not (r["dataset"] == "Y"
                                      and r["method"] == "D")]
    t3, d3 = build_table(pd.DataFrame(rows3), expected=meths)
    check(d3["n_cells_skipped_partial"] == 3
          and d3["n_rank_records"] == 12,
          "missing-method cell skipped per metric (3 skips), never ranked")
    check(t3.loc["A", "Overall"] == 1.0, "ranks from complete cells only")

    rows4 = [dict(r) for r in rows]
    for i, r in enumerate(rows4):
        if r["method"] == "B":
            r["cont_R2"] = -0.5 if r["seed"] == 1 else 0.5
    t4, _ = build_table(pd.DataFrame(rows4), expected=meths)
    check(abs(t4.loc["B", "Neg.-$R^2$"] - 0.5) < 1e-12,
          "divergence rate = share of runs with R2<0 (0.5)")
    check(abs(t4.loc["A", "Neg.-$R^2$"] - 0.0) < 1e-12, "clean method Neg.-R2 0")

    # the fallback sentence (PA103): fixtures with two HyperImpute runs that
    # returned a mean/mode fill on CDC2022, MCAR 30%, seeds 3 and 5
    import copy
    import tempfile
    fm = ["MeanMode", "HyperImpute", "KNN"]

    def fixture(knn_neg: int):
        rows5 = []
        for ds in ("CDC2022", "X"):
            for s in (1, 2, 3, 5, 8):
                for m in fm:
                    fb = (m == "HyperImpute" and ds == "CDC2022"
                          and s in (3, 5))
                    r2v = (-0.01 if m == "MeanMode" or fb else
                           -0.1 if (m == "KNN" and ds == "X"
                                    and s in (1, 2, 3)[:knn_neg]) else
                           0.3 if m == "HyperImpute" else 0.2)
                    rows5.append({"dataset": ds, "mechanism": "MCAR",
                                  "rate": 0.3, "seed": s, "method": m,
                                  "cont_NRMSE": {"MeanMode": 0.9,
                                                 "HyperImpute": 0.5,
                                                 "KNN": 0.6}[m],
                                  "cont_MAE": 0.4, "cont_R2": r2v,
                                  "cat_Accuracy": np.nan,
                                  "cat_Macro-F1": np.nan})
        runs5 = pd.DataFrame(rows5)
        t5, _ = build_table(runs5, expected=fm)
        r1 = {"facts": {"removed": {"value": [
                  {"dataset": "CDC2022", "mechanism": "MCAR", "rate": 0.3,
                   "method": "HyperImpute", "seed": s} for s in (3, 5)]}},
              "tables": {"cells": [
                  {"panel": "i", "method": m, "column": c,
                   "printed_now": _printed(c, float(t5.loc[m, c]))}
                  for m in t5.index for c in t5.columns],
                  "orders": [{"panel": "i", "column": c, "order_now": [["x"]],
                              "order_new": [["x"]], "same": True}
                             for c in t5.columns if c != NEG_COL]}}
        r2 = {"facts": {"fallback_runs": {"value": [
                  "CDC2022_MCAR_30per_HyperImpute_s3",
                  "CDC2022_MCAR_30per_HyperImpute_s5"]},
                  "hyperimpute_compared": {"value": 10}},
              "tables": {"per_method": {"HyperImpute": {"compared": 10,
                                                        "equal": 2}}}}
        return t5, runs5, r1, r2

    t5, runs5, r1, r2 = fixture(knn_neg=3)
    sent = fallback_sentence(t5, runs5, r1, r2)
    check(sent == "Two of the 10 HyperImpute runs returned a mean/mode fill "
                  "(Online Resource~1); they are included as executed, and "
                  "removing them changes no ordering in this table.",
          "fallback sentence: count word, run total, no ordering change")
    with tempfile.TemporaryDirectory() as td:
        txt = emit(t5, {}, Path(td) / "t.tex", partial_banner=None,
                   grid_path="fixture", fallback_note=sent).read_text()
    check("rather than a failure. Two of the 10 HyperImpute runs" in txt
          and "that have a negative $R^2$." in txt,
          "the sentence follows the note; caption names the negative-R2 "
          "proportion")

    def refused(name, args):
        try:
            fallback_sentence(*args)
            check(False, f"{name} must refuse")
        except ValueError:
            check(True, f"{name} refused")
    bad = copy.deepcopy(r1)
    bad["tables"]["cells"][0]["printed_now"] = "9.99"
    refused("readout R1 printing another table", (t5, runs5, bad, r2))
    bad = copy.deepcopy(r1)
    bad["tables"]["orders"][0]["same"] = False
    refused("a rank-column order change in readout R1", (t5, runs5, bad, r2))
    bad = copy.deepcopy(r2)
    bad["facts"]["hyperimpute_compared"]["value"] = 11
    refused("a run total that differs from the grid", (t5, runs5, r1, bad))
    t6, runs6, r16, r26 = fixture(knn_neg=1)
    refused("a negative-R2 order change", (t6, runs6, r16, r26))

    print("[SELFTEST " + ("PASS]" if ok else "FAIL]"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(CODE_ROOT / "results" / "P2_main_grid"))
    ap.add_argument("--scratch", default=None,
                    help="REQUIRED for partial grids; output goes here with a "
                         "PARTIAL_DO_NOT_USE_ prefix")
    ap.add_argument("--final", action="store_true",
                    help="write reporting/out/tab_avg_rank_r1.tex; refuses "
                         "unless the grid is complete and nothing was skipped")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()

    runs = load_runs(Path(a.grid))
    n = len(runs)
    complete = n >= EXPECTED_TOTAL_RUNS
    table, diag = build_table(runs)
    diag["n_runs_loaded"] = n

    if a.final:
        if not complete or diag["n_cells_skipped_partial"]:
            print(f"REFUSING --final: runs {n}/{EXPECTED_TOTAL_RUNS}, "
                  f"skipped cells {diag['n_cells_skipped_partial']}. A "
                  f"partial Table 1 looks plausible; that is why this flag "
                  f"exists.", file=sys.stderr)
            return 2
        note = fallback_sentence(table, runs,
                                 json.loads(R1_PATH.read_text()),
                                 json.loads(R2_PATH.read_text()))
        out = emit(table, diag, CODE_ROOT / "reporting" / "out"
                   / "tab_avg_rank_r1.tex", partial_banner=None,
                   grid_path=a.grid, fallback_note=note)
    else:
        if not a.scratch:
            print("REFUSING: partial run without --scratch. Never write a "
                  "partial Table 1 anywhere it could be mistaken for real.",
                  file=sys.stderr)
            return 2
        pct = 100 * n / EXPECTED_TOTAL_RUNS
        out = emit(table, diag, Path(a.scratch)
                   / "PARTIAL_DO_NOT_USE_tab_avg_rank_r1.tex",
                   partial_banner=(f"PARTIAL GRID ({n}/{EXPECTED_TOTAL_RUNS} "
                                   f"runs, {pct:.0f}\\%) -- NOT FOR "
                                   f"PUBLICATION."),
                   grid_path=a.grid)
    print(f"[OK] wrote {out}")
    print({k: diag[k] for k in ("n_runs_loaded", "n_rank_records",
                                "n_cells_skipped_partial")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
