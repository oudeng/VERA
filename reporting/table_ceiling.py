"""T4H.1 -- reliability-ceiling table for the ESM (self-attack analysis).

Input: results/T4_ceiling/ceiling_analysis.json. Guard: every attainment MUST
carry its bootstrap CI -- the ceiling is two divisions and a square root away
from noisy inputs, and a bare point estimate here would be exactly the
overclaim this analysis exists to prevent (P4-H: 'no naked point estimates').

The note compares this table with the main faithfulness table, so it also
reads that table's inputs (results/T5_stats/t_final.json and
results/T3_faithfulness/faithfulness_summary.json, as
reporting/table_faithfulness.py reads them) and asserts what it says: the
three MissForest rows print the same rho(X, A) in both tables; the
matrix-level summary moves every object-table cell, and the cells it raises
are named with their two attainments; the attention matrix's attainment
range covers both summaries. "five" (the seeds of experiments/t4h_ceiling.py)
and "fifteen" (the seeds of the main table) are stated constants.

    PYTHONHASHSEED=2025 python reporting/table_ceiling.py
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                    # noqa: E402
from reporting.latex import TableStyle, dataframe_to_tex, write_tex  # noqa: E402

CEIL = CODE_ROOT / "results" / "T4_ceiling"
T_FINAL = CODE_ROOT / "results" / "T5_stats" / "t_final.json"
FAITH_SUMMARY = (CODE_ROOT / "results" / "T3_faithfulness"
                 / "faithfulness_summary.json")
DATASETS = ["MIMIC", "eICU"]
OBJECTS = ["SNI-D", "P", "MissForest-importance", "SHAP-on-MissForest",
           "Permutation-on-MissForest"]
DISPLAY = {"P": r"\TAP{}", "MissForest-importance": "MF importance",
           "SHAP-on-MissForest": "SHAP-on-MF",
           "Permutation-on-MissForest": "Permutation-on-MF",
           "SNI-D": r"SNI \Dm{}"}


MF_OBJECTS = ["MissForest-importance", "SHAP-on-MissForest",
              "Permutation-on-MissForest"]
_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
          6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _pct(x: float) -> str:
    """Whole percent, decimal ROUND_HALF_UP; must agree with the '.0f' the
    table cells and this note already use for the same value."""
    s = str(Decimal(str(100 * x)).quantize(Decimal("1"),
                                           rounding=ROUND_HALF_UP))
    if s != f"{100 * x:.0f}":
        raise ValueError(f"{x}: {s}% differs from the printed "
                         f"{100 * x:.0f}%")
    return s


def note_facts(d: dict, dm: dict, tf: dict, summary: dict) -> dict:
    """Everything the note states about the data, asserted.

    d, dm: the row- and matrix-level blocks of ceiling_analysis.json;
    tf, summary: the inputs of the main faithfulness table."""
    rho15 = tf["faithfulness_rho_medians_15seed"]
    same, cmp_d = [], []
    for ds in DATASETS:
        for o in MF_OBJECTS:                 # "the same in both"
            here = f"{d[ds][o]['rho_XA']:.3f}"
            main = f"{summary[ds][o]['rho_median']:.3f}"
            if here != main:
                raise ValueError(f"{ds}/{o}: rho(X,A) {here} here, {main} in "
                                 f"the main table")
            same.append((ds, o, here))
        for o, key in (("SNI-D", "SNI-D"), ("P", "TAP")):
            here, main = d[ds][o]["rho_XA"], rho15[ds][key]["rho_median"]
            cmp_d.append({"dataset": ds, "object": o, "five_seed": here,
                          "fifteen_seed": main, "equal": here == main,
                          "difference": round(here - main, 4)})
    up, down = [], []
    for ds in DATASETS:
        for o in OBJECTS:
            a_r, a_m = d[ds][o]["attainment"], dm[ds][o]["attainment"]
            if a_m == a_r:
                raise ValueError(f"{ds}/{o}: matrix-level attainment equals "
                                 f"the row-level one; the note says every "
                                 f"cell moves")
            (up if a_m > a_r else down).append((ds, o, a_r, a_m))
    n_cells = len(DATASETS) * len(OBJECTS)
    if not up or not down or len(up) + len(down) != n_cells:
        raise ValueError(f"raised {len(up)}, lowered {len(down)} of "
                         f"{n_cells}: not the sentence's shape")
    for n in (len(down), n_cells, len(up)):
        if n not in _WORDS:
            raise ValueError(f"{n} has no number word here")
    att_d = [blk[ds]["SNI-D"]["attainment"] for blk in (d, dm)
             for ds in DATASETS]
    return {"same_mf": same, "d_tap_vs_main": cmp_d,
            "lowered": _WORDS[len(down)], "cells": _WORDS[n_cells],
            "raised": _WORDS[len(up)],
            "raised_cells": "; ".join(
                f"{DISPLAY.get(o, o)} on {ds}, {_pct(a_r)}\\% to {_pct(a_m)}\\%"
                for ds, o, a_r, a_m in up),
            "d_lo": _pct(min(att_d)), "d_hi": _pct(max(att_d))}


def build(out_path: Path, ceil_path: Path = CEIL / "ceiling_analysis.json",
          tfinal_path: Path = T_FINAL,
          summary_path: Path = FAITH_SUMMARY) -> Path:
    dd = json.loads(ceil_path.read_text())
    d = {ds: dd[ds]["row"] for ds in DATASETS}       # PRIMARY: Table-5 caliber
    dm = {ds: dd[ds]["matrix"] for ds in DATASETS}   # secondary: robustness
    for ds in DATASETS:                       # the no-naked-point guard
        for blk in (d[ds], dm[ds]):
            if "ceiling_ci95" not in blk:
                raise ValueError(f"{ds}: ceiling lacks a CI; refusing a bare "
                                 f"point estimate (P4-H).")
            for o in OBJECTS:
                if "attainment_ci95" not in blk[o]:
                    raise ValueError(f"{ds}/{o}: attainment lacks a CI.")
    nf = note_facts(d, dm, json.loads(tfinal_path.read_text()),
                    json.loads(summary_path.read_text()))

    rows = []
    for o in OBJECTS:
        row = {"obj": DISPLAY.get(o, o)}
        for ds in DATASETS:
            x = d[ds][o]
            lo, hi = x["attainment_ci95"]
            row[f"{ds}_rho"] = f"{x['rho_XA']:.3f}"
            row[f"{ds}_att"] = (rf"{100*x['attainment']:.0f}\% "
                                rf"[{100*lo:.0f}, {100*hi:.0f}]")
        rows.append(row)
    rows.append({"obj": "Permutation-on-SNI",
                 **{f"{ds}_rho": r"$\equiv 1$" for ds in DATASETS},
                 **{f"{ds}_att": "(circular; excluded)" for ds in DATASETS}})
    body = pd.DataFrame(rows)

    hdrbits = []
    for ds in DATASETS:
        b = d[ds]
        clo, chi = b["ceiling_ci95"]
        hdrbits.append(
            rf"{ds}: $r_{{xx}}={b['r_xx']:.2f}$, "
            rf"$\rho_{{AA}}={b['rho_AA']:.2f}$, ceiling "
            rf"$=\sqrt{{\rho_{{AA}}/r_{{xx}}}}={b['ceiling']:.2f}$ "
            rf"[{clo:.2f}, {chi:.2f}]")
    mm = "; ".join(
        rf"{ds}: ceiling {dm[ds]['ceiling']:.2f}, SNI \Dm{{}} "
        rf"{100*dm[ds]['SNI-D']['attainment']:.0f}\% "
        rf"[{100*dm[ds]['SNI-D']['attainment_ci95'][0]:.0f}, "
        rf"{100*dm[ds]['SNI-D']['attainment_ci95'][1]:.0f}]"
        for ds in DATASETS)
    style = TableStyle(environment="table", notes=(
        r"\textit{Setup:} " + "; ".join(hdrbits) + r". "
        r"Attainment $=\rho(X,A)/\sqrt{\rho_{AA}}$, the fraction of the "
        r"seed-invariant-artifact ceiling an object reaches; bootstrap 95\% "
        r"CIs resample the five seeds. \textit{Unit of analysis:} every "
        r"quantity here is row-level -- per-target row correlations pooled, "
        r"then the median -- which is the unit and aggregation of the main "
        r"faithfulness table. The seeds differ for two rows: this table uses "
        r"the five seeds on which the reliability terms were estimated, so "
        r"its $\rho(X,A)$ values for SNI \Dm{} and \TAP{} are five-seed "
        r"values rather than the fifteen-seed medians of the main table; the "
        r"three MissForest rows are the same in both. Each attainment printed "
        r"can be re-derived by dividing $\rho(X,A)$ by $\sqrt{\rho_{AA}}$. "
        r"The matrix-level summary (flattened target rows) is kept as a "
        rf"robustness check. It lowers the attainment in {nf['lowered']} of "
        rf"the {nf['cells']} object--table cells and raises it in "
        rf"{nf['raised']} ({nf['raised_cells']}): " + mm + r". "
        r"\textit{Approximation stated:} classical disattenuation assumes "
        r"additive independent error in a Pearson framework and is applied "
        r"here to Spearman correlations. Under either summary the reading is "
        r"the same: the host's limited reproducibility lowers the ceiling, "
        r"and under this approximation the attention matrix reaches "
        rf"{nf['d_lo']}\% to {nf['d_hi']}\% of it, so the unreliability of "
        r"the reference does not account for the gap. No post-hoc readout "
        r"is uniformly best across datasets under either summary. "
        r"\textit{Provenance:} this ceiling analysis was specified after "
        r"the primary results were known. It interprets the prospectively specified "
        r"verdict rather than testing it, and no verdict in this paper "
        r"depends on it.",))
    tex = dataframe_to_tex(
        body,
        caption=(r"Reliability ceiling for faithfulness, and each object's "
                 r"attainment of it."),
        label="tab:ceiling",
        column_format="lcccc",
        header=["Audit object", r"MIMIC $\rho(X,A)$", r"attain.\ [CI]",
                r"eICU $\rho(X,A)$", r"attain.\ [CI]"],
        style=style, escape_data=False)
    return write_tex(out_path, tex, provenance={
        "generator": "reporting/table_ceiling.py",
        "input": f"{ceil_path} + {tfinal_path} + {summary_path}",
        "code_SNI commit": runconfig.git_commit()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CODE_ROOT / "reporting" / "out"
                                         / "tab_ceiling.tex"))
    a = ap.parse_args()
    out = build(Path(a.out))
    print(f"[OK] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
