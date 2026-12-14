"""ESM section: additional descriptive readouts (ten tables, one fragment).

Single source: results/R2_readouts/, checked against its MANIFEST.sha256
before anything is read; the generator refuses to run on any mismatch (a
file changed, missing or not listed). The numbers are read from the readout
files and only rounded and typeset here: nothing is recomputed. The one
average taken here is the five-seed mean of the comparator AUROCs beside the
MICE recovery panel, which is the published recovery table's own arithmetic
and is checked against that table outside this script.

Captions, notes and the section introduction are the approved wording,
character for character, kept in TEXT below with the common closing sentence
as the marker "[S]". The only edits are the macro replacements and the
approved additions in REPLACE, applied by _text(); a replacement that does
not find its text exactly the declared number of times stops the build.

    env PYTHONHASHSEED=2025 python -B reporting/esm_descriptive_readouts.py
    env PYTHONHASHSEED=2025 python -B reporting/esm_descriptive_readouts.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                    # noqa: E402
from reporting import termmap                                   # noqa: E402
from reporting.latex import (CAPTION_RULE_GAP, NOTE_RULE_GAP,   # noqa: E402
                             code_cell, display_name, refuse_repr, signed,
                             write_tex)
from reporting.table_leakage import DISPLAY, OBJECTS            # noqa: E402

SRC = CODE_ROOT / "results" / "R2_readouts"
OUT = CODE_ROOT / "reporting" / "out" / "sec_esm_descriptive.tex"
MANIFEST = "MANIFEST.sha256"

#: The order the manuscript's dataset table uses.
DATASETS = ["MIMIC", "eICU", "NHANES", "CDC2022", "AutoMPG", "ComCri",
            "Concrete"]
CLINICAL = ["MIMIC", "eICU"]
REGIMES = ["linear_gaussian", "nonlinear_mixed", "interaction_xor"]

#: Leakage conditions in table order, as raw data keys. The zero-increment
#: control is the one key the terminology registry maps to a display term;
#: it is found that way rather than spelled here (facts_gate layer 2).
CONDS = termmap.condition_order()
_MAPPED = [c for c in CONDS if termmap.data_display(c) != c]
if len(_MAPPED) != 1:
    raise RuntimeError(f"expected one mapped condition key, got {_MAPPED}")
ZERO_INC = _MAPPED[0]
COND_LABEL = {c: c for c in CONDS}
COND_LABEL[ZERO_INC] = "discrepancy control"

#: Which readout files each table reads (relative to SRC).
INPUTS = {
    "t1": ["ra1/ra1_summary.csv"],
    "t2": ["ra2/ra2_injection_spec.csv"],
    "t3": ["ra2/ra2_summary.csv"],
    "t4": ["ra3/ra3_summary.csv"],
    "t5": ["ra4/ra4_table_i_9methods.csv", "ra4/ra4_table_ii_7methods.csv",
           "ra4/ra4_order_comparison.csv"],
    "t6": ["ra5/ra5_by_dataset.csv", "ra5/ra5_by_setting.csv",
           "ra5/ra5_global.json"],
    "t7": ["ra6/ra6_objects.csv", "ra6/ra6_case.json"],
    "t8": ["rb/a1/a1_by_regime.csv", "rb/a1/a1_pairs_cells.csv",
           "rb/a1/a1_paired.json"],
    "t9": ["rb/a2/a2_summary.csv"],
    "t10": ["rb/a3/a3_detection_counts.csv", "rb/a3/a3_rank_summary.csv"],
}

# ---------------------------------------------------------------------------
# Wording: verbatim, then the declared replacements.
# ---------------------------------------------------------------------------
SECTION_TITLE = "Additional descriptive readouts"
S = ("Descriptive readout, not prespecified; its definition was fixed "
     "before computation.")
TEXT = {
    "section_intro": (
        r"This section collects descriptive readouts that are not part of "
        r"the prespecified analyses. Each was defined in writing, and the "
        r"hash of that definition recorded, before it was computed. Each "
        r"uses archived runs only: no neural network was retrained, and the "
        r"one new fit is of MICE, for the object defined below. None enters "
        r"a decision rule."),
    "t1_title": (
        r"Row concentration of the attention matrix D and of TAP$_0$. (A) "
        r"The seven benchmark tables, MAR 30\%, five seeds. (B) The two "
        r"clinical tables with and without the prior, 15 seeds per arm."),
    "t1_note": (
        r"$h$ is the entropy of a row over its $d-1$ off-diagonal entries "
        r"divided by $\ln(d-1)$, so that $h = 1$ is a uniform row; for D it "
        r"is averaged over seeds before it is summarized across target rows. "
        r"$N = \exp(H)$ is the effective number of sources. The last column "
        r"of (A) counts the target rows in which D is closer to uniform than "
        r"TAP$_0$. [S]"),
    "t2_title": (
        r"Injection specification of the leakage axis: the attacked target "
        r"column for each table and host seed, and the partner column of the "
        r"interaction proxy and of the discrepancy control."),
    "t2_note": (
        r"Duplicate, noisy-duplicate and consequence proxies are built from "
        r"the target column itself; the interaction proxy and the discrepancy control "
        r"also use the partner shown. "
        r"Configuration metadata only. [S]"),
    "t3_title": (
        r"Rank of the injected proxy within its target row (16 candidate "
        r"sources), by proxy class and audit object. Each cell gives the "
        r"number of runs in which the proxy ranked first, the number in which "
        r"it ranked among the first three, and its median rank."),
    "t3_note": (
        r"Rank 1 is the largest score in the target row. Ranking first is a "
        r"different readout from detection against the calibrated threshold "
        r"reported in the main text. The permuted and random-proxy rows give "
        r"the empirical chance level. The same-host probe's column is a "
        r"descriptive positive-control result, not a comparison on equal "
        r"information: that probe's error signal reads the values withheld "
        r"from the imputer, which no other object in this table can read. "
        r"[S]"),
    "t4_title": (
        r"Cross-seed stability of D and its agreement with TAP$_0$ on the "
        r"seven benchmark tables (MAR 30\%, five seeds, ten seed pairs)."),
    "t4_note": (
        r"Same statistic and arithmetic as the main-text stability table, "
        r"whose MIMIC and eICU values these rows reproduce. The tables differ "
        r"in more than their width, so the rows are not read as an effect of "
        r"dimensionality. [S]"),
    "t5_title": (
        r"Average rank with and without GAIN and TabCSDI. (i) All nine "
        r"methods, as in the main text. (ii) The seven remaining methods."),
    "t5_note": (
        r"The order of the seven methods of panel (ii) is the same in both "
        r"panels in every column. KNN and SNI have exactly equal average rank "
        r"on $R^2$ in both panels. [S]"),
    "t6_title": (
        r"Final values of the gate $\lambda$ in every main-grid run, by "
        r"table."),
    "t6_note": (
        r"285 runs; each value is one attention head of one per-target "
        r"model. The initial value is $\ln 2 \approx 0.693$. Values during "
        r"training were not logged, so no trajectory is shown. [S]"),
    "t7_title": (
        r"One archived interaction-proxy injection as read by six audit "
        r"objects (MIMIC, host seed 5, target hemoglobin\_min, partner "
        r"SpO2\_min)."),
    "t7_note": (
        r"The case is the first injection, in planned order, of the "
        r"confirmatory batch; this rule was fixed before any per-run result "
        r"was read. Each target row has 16 candidate sources, so a "
        r"row-normalized object gives a uniform row the value $1/16 = "
        r"0.0625$. The same-host probe's row is a descriptive positive-control "
        r"result, not a comparison on equal information: that probe's error "
        r"signal reads the values withheld from the imputer, which no other "
        r"object in this table can read. [S]"),
    "t8_title": (
        r"MICE coefficients: structural recovery on the synthetic pilot. (A) "
        r"By regime, mean over five seeds. (B) Paired differences in AUROC."),
    "t8_note": (
        r"Scored with the committed arithmetic of the recovery axis on the "
        r"rows that all objects share. An exact $p$ of 0.0625 is the smallest "
        r"value five seeds can give, so the differences are reported as "
        r"observed and support no inferential claim. The object was defined "
        r"after the results of the other objects were known. [S]"),
    "t9_title": (
        r"MICE coefficients: cross-seed stability on the two clinical tables, "
        r"beside D restricted to the same 12 rows (MAR 30\%, five seeds)."),
    "t9_note": (
        r"Same statistic and arithmetic as the main-text stability table. The "
        r"object covers the 12 columns that have missing entries. [S]"),
    "t10_title": (
        r"MICE coefficients: detection of injected proxies against the "
        r"calibrated threshold, and rank of the proxy within its target row."),
    "t10_note": (
        r"Thresholds are the 0.95 quantile of the object's scores for 21 "
        r"random proxies per table and target row, computed by the function "
        r"used for the other objects. Before fitting, the injected table of "
        r"each run was rebuilt and checked against the archive: the "
        r"comparator matrix recomputed on the rebuilt table is bitwise "
        r"identical to the archived one in all 132 runs. The interaction rows "
        r"contain the nine injections of the frozen construction only (three "
        r"in the original batch, six in the confirmatory batch); six runs of "
        r"the earlier construction could not be rebuilt and are omitted, so "
        r"these counts do not share a denominator with the 6 + 6 injections "
        r"of the other objects. [S]"),
    # The paragraphs that lead into the tables (P9-D Appendix B, B1-B3),
    # character for character; their run-in headings are in HEAD below.
    "b1_1": (
        r"Table~\ref{tab:esm_desc_entropy} reports the normalized entropy of "
        r"the rows of D and of TAP$_0$ on each benchmark table. Panel (B) "
        r"repeats the readout on the two clinical tables with the prior term "
        r"removed: the normalized entropy of every row is then within "
        r"\rdNoPriorDev{} of one."),
    "b1_2": (
        r"Table~\ref{tab:esm_desc_injspec} lists the target and partner "
        r"columns of every injection, and Table~\ref{tab:esm_desc_proxyrank} "
        r"gives the rank of the injected proxy within its target row for each "
        r"audit object. Ranking the proxy first is a different readout from "
        r"detection against the calibrated threshold, which is the readout of "
        r"the leakage axis in the main text."),
    "b1_3": (
        r"Table~\ref{tab:esm_desc_stability7} applies the cross-seed "
        r"stability statistic of the main text to all seven benchmark "
        r"tables."),
    "b1_4": (
        r"Table~\ref{tab:esm_desc_avgrank} repeats the average-rank table of "
        r"the main text and recomputes it over the seven methods that remain "
        r"when GAIN and TabCSDI are excluded."),
    "b1_5": (
        r"Table~\ref{tab:esm_desc_lambda} summarizes the final value of the "
        r"gate $\lambda$ in all \rdLamGridRuns{} main-grid runs. No value "
        r"exceeds $\ln 2$; the largest is \rdLamGridMax{}."),
    "b1_6": (
        r"Table~\ref{tab:esm_desc_case} takes one archived injection and "
        r"shows what each audit object reports for it. The injected column "
        r"is an interaction proxy: it is built to have low marginal Pearson correlation "
        r"with the target, \codeid{hemoglobin\_min}, and to recover its "
        r"sign-resolved value jointly with \codeid{SpO2\_min}. An "
        r"analyst who "
        r"sorted the target row of D would find the injected column in "
        r"position \rdCaseRankD{} of \rdNCand{}, with a score below the "
        r"uniform level, and nothing in that row would direct attention to "
        r"it; TAP$_0$ places it in position \rdCaseRankTap{}. The three "
        r"MissForest-hosted readouts place it first and above their "
        r"detection thresholds. The case illustrates the third working rule "
        r"of the main text: neither an attention row nor a marginal-"
        r"association row surfaces a column with low marginal correlation and a joint "
        r"predictive signal."),
    "b2": (
        r"MICE, as implemented in the benchmark, imputes each incomplete "
        r"column in turn from a regression on all other columns: predictive "
        r"mean matching on a Bayesian linear regression for a numeric column, "
        r"and a logistic regression for a categorical one. A categorical "
        r"predictor enters each regression as a single integer code. For a "
        r"target column $f$ we take the regression fitted in the last "
        r"iteration and its coefficient vector $v$, without the intercept; "
        r"for a categorical target, $v_j$ is the mean absolute coefficient of "
        r"predictor $j$ over the rows of the coefficient matrix. The score of "
        r"predictor $j$ is $s_j = |v_j|\,\mathrm{sd}_j$, where "
        r"$\mathrm{sd}_j$ is the standard deviation of the observed values of "
        r"column $j$, and row $f$ of the object is $s$ divided by its sum, "
        r"with a zero diagonal. A column without missing entries is never "
        r"imputed and has no row, which is why the object has 12 rows on "
        r"each clinical table. Refitting this implementation on the two "
        r"clinical tables (MAR 30\%, one seed each) reproduced the archived "
        r"imputations exactly, so the coefficients read here are those of "
        r"the imputer that was benchmarked. "
        r"Tables~\ref{tab:esm_desc_mice_recovery}--"
        r"\ref{tab:esm_desc_mice_leakage} score the object on structural "
        r"recovery, stability alignment and leakage-risk discrimination with "
        r"the arithmetic used for the other objects."),
    "b3": (
        r"The object is scored on three axes only. No permutation-ablation "
        r"reference was computed for MICE, so it has no faithfulness reading "
        r"against its own host; its concordance with the SNI reference was "
        r"not computed, and its cost was not measured. It inherits the "
        r"single-code treatment of categorical predictors from the MICE "
        r"implementation, so the coefficient of a categorical predictor with "
        r"more than two levels depends on the order of its codes. Its leakage "
        r"readout covers the \rdRebuiltRuns{} runs whose injected table could "
        r"be rebuilt; six interaction runs of the earlier construction "
        r"(gen-2) are omitted. The fallback regression and the constant-fill "
        r"step of the implementation, for which the definition has separate "
        r"rules, did not occur in any fit reported here."),
}

#: Run-in headings of the lead-in paragraphs, set as the ESM sets its other
#: run-in headings (\paragraph), and the table each paragraph precedes;
#: "b3" closes the section after the last table.
HEAD = {"b1_1": "Row concentration.",
        "b1_2": "Rank of the injected proxy.",
        "b1_3": "Stability on all seven tables.",
        "b1_4": "Average rank without GAIN and TabCSDI.",
        "b1_5": "Final gate values.",
        "b1_6": "One injection, as an analyst would read it.",
        "b2": "MICE coefficients as an audit object.",
        "b3": "Limits of this object."}
LEAD = {"t1": "b1_1", "t2": "b1_2", "t4": "b1_3", "t5": "b1_4",
        "t6": "b1_5", "t7": "b1_6", "t8": "b2"}

#: (key, old, new, expected count). Macro typesetting of the approved
#: wording, the cell macro for the two column names, and the additions the
#: first author approved on 2026-12-04 (table 5: the main table's Neg.-R2
#: sentence; table 10: the generation tags and two sentences on the
#: permuted rows).
REPLACE = [
    ("t1_title", "attention matrix D and", r"attention matrix \Dm{} and", 1),
    ("t1_title", "TAP$_0$", r"\TAP{}$_0$", 1),
    ("t1_note", "for D it", r"for \Dm{} it", 1),
    ("t1_note", "which D is closer", r"which \Dm{} is closer", 1),
    ("t1_note", "TAP$_0$", r"\TAP{}$_0$", 1),
    ("t4_title", "stability of D and", r"stability of \Dm{} and", 1),
    ("t4_title", "TAP$_0$", r"\TAP{}$_0$", 1),
    ("t9_title", "beside D restricted", r"beside \Dm{} restricted", 1),
    ("t7_title", r"target hemoglobin\_min,",
     r"target \codeid{hemoglobin\_min},", 1),
    ("t7_title", r"partner SpO2\_min)", r"partner \codeid{SpO2\_min})", 1),
    ("t5_note", "both panels. [S]",
     r"both panels. Neg.-$R^2$ is the share of a method's runs with "
     r"$R^2<0$; $^{\dagger}$ marks the reference method for which a near-1 "
     r"rate is definitional rather than a failure. [S]", 1),
    ("t10_note", "frozen construction only",
     "frozen construction (gen-3) only", 1),
    ("t10_note", "earlier construction could",
     "earlier construction (gen-2) could", 1),
    ("t10_note", "other objects. [S]",
     "other objects. Three of the six omitted runs are permuted runs, which "
     "leaves 39 permuted runs in the original batch. Their detection is "
     "tallied over the batch and their rank by proxy class; a dash marks a "
     "quantity not tallied at that level. [S]", 1),
    ("b1_1", "rows of D and", r"rows of \Dm{} and", 1),
    ("b1_1", "TAP$_0$", r"\TAP{}$_0$", 1),
    ("b1_6", "target row of D would", r"target row of \Dm{} would", 1),
    ("b1_6", "TAP$_0$", r"\TAP{}$_0$", 1),
]


def _text(key: str) -> str:
    t = TEXT[key]
    for k, old, new, n in REPLACE:
        if k != key:
            continue
        if t.count(old) != n:
            raise RuntimeError(f"{key}: replacement {old!r} found "
                               f"{t.count(old)} times, expected {n}")
        t = t.replace(old, new)
    if key.endswith("_note"):
        if t.count("[S]") != 1 or not t.endswith("[S]"):
            raise RuntimeError(f"{key}: the common sentence marker is not "
                               f"the note's ending")
        t = t.replace("[S]", S)
    elif "[S]" in t:
        raise RuntimeError(f"{key}: marker outside a note")
    return t


# ---------------------------------------------------------------------------
# Reading and printing: no arithmetic beyond rounding.
# ---------------------------------------------------------------------------
class ManifestMismatch(RuntimeError):
    pass


def verify_manifest(src: Path) -> str:
    """Refuse unless every file under src matches MANIFEST.sha256 exactly."""
    man = src / MANIFEST
    if not man.is_file():
        raise ManifestMismatch(f"{man} is missing; the readouts are not "
                               f"frozen, refusing to run")
    listed = {}
    for ln in man.read_text().splitlines():
        h, rel = ln.split("  ", 1)
        listed[rel] = h
    disk = {}
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src).as_posix()
            if rel != MANIFEST:
                disk[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    missing = sorted(set(listed) - set(disk))
    unlisted = sorted(set(disk) - set(listed))
    changed = sorted(r for r in listed if r in disk and disk[r] != listed[r])
    if missing or unlisted or changed:
        raise ManifestMismatch(
            f"readout directory does not match {MANIFEST}: missing "
            f"{missing[:5]}, not listed {unlisted[:5]}, changed "
            f"{changed[:5]}; refusing to run")
    return hashlib.sha256(man.read_bytes()).hexdigest()


def _csv(path: Path) -> list:
    lines = [ln for ln in path.read_text().splitlines()
             if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _f(x: str, nd: int) -> str:
    return f"{float(x):.{nd}f}"


def _count(x: str) -> str:
    """A count as stored; a float-typed whole number loses its '.0' only."""
    s = str(x).strip()
    if re.fullmatch(r"\d+", s):
        return s
    if re.fullmatch(r"\d+\.0+", s):
        return s.split(".")[0]
    raise ValueError(f"not a count: {x!r}")


def _med(x: str) -> str:
    """A median rank as stored, without a trailing '.0'."""
    s = str(x).strip()
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        raise ValueError(f"not a median rank: {x!r}")
    return re.sub(r"\.0+$", "", s)


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


DASH = "---"
#: Between the three numbers of a rank cell: thin spaces, so that six object
#: columns fit the text width.
SEP = r"\,/\,"
MIDRULE = object()


def _tabular(colfmt: str, head: list, rows: list, *, panel: str = "",
             label: str = "", colspec: str = "") -> list:
    """One tabular. head: list of header lines (already joined) and rule
    lines; rows: lists of cells, ("group", text) tuples, or MIDRULE."""
    ncol = len(colfmt)
    # colspec, when given, is colfmt with spacing declarations added
    # between columns; colfmt still counts the columns.
    if colspec:
        _need(re.sub(r"!\{\\hspace\{\d+pt\}\}", "", colspec) == colfmt,
              f"{label}: column spec {colspec!r} is not {colfmt!r}")
    out = [rf"\begin{{tabular}}{{{colspec or colfmt}}}"]
    if panel:
        # The panel label sits above the top rule; booktabs puts no air
        # there, and the label's descenders would touch the rule.
        out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{panel}}}}} "
                   r"\\[4pt]")
    out.append(r"\toprule")
    out += head
    out.append(r"\midrule")
    for r in rows:
        if r is MIDRULE:
            out.append(r"\midrule")
        elif isinstance(r, tuple):
            out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{r[1]}}}}} \\")
        else:
            _need(len(r) == ncol, f"{label}: row has {len(r)} cells, "
                                  f"expected {ncol}: {r}")
            out.append(" & ".join(refuse_repr(c, f"{label} cell")
                                  for c in r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return out


def _para(key: str) -> str:
    """A lead-in paragraph with its run-in heading; a blank line ends it."""
    return rf"\paragraph{{{HEAD[key]}}} {_text(key)}" + "\n"


def _table(label: str, key: str, blocks: list, *, colsep: float = 0) -> str:
    lines = [r"\begin{table}[t]", r"\centering"]
    if colsep:
        lines.append(rf"\setlength{{\tabcolsep}}{{{colsep:g}pt}}")
    lines += [r"\scriptsize", rf"\caption{{{_text(key + '_title')}}}",
              rf"\label{{{label}}}", CAPTION_RULE_GAP]
    for i, b in enumerate(blocks):
        if i:
            lines.append(r"\par\vspace{6pt}")
        lines += b
    lines += [NOTE_RULE_GAP, r"\begin{minipage}{\textwidth}", r"\scriptsize",
              _text(key + "_note"), r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _by(rows: list, *keys) -> dict:
    out = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        k = k[0] if len(keys) == 1 else k
        _need(k not in out, f"duplicate key {k}")
        out[k] = r
    return out


# ---------------------------------------------------------------------------
# The ten tables.
# ---------------------------------------------------------------------------
def t1(src: Path) -> str:
    rows = _csv(src / INPUTS["t1"][0])
    main = _by([r for r in rows if r["readout"] == "main"], "dataset")
    s2 = _by([r for r in rows if r["readout"] == "S2"], "dataset", "arm")
    _need(set(main) == set(DATASETS), f"ra1 main datasets {sorted(main)}")
    _need(set(s2) == {(d, a) for d in CLINICAL
                      for a in ("with_prior", "no_prior")},
          f"ra1 S2 keys {sorted(s2)}")
    for r in main.values():
        _need(r["setting"] == "MAR_30per" and r["n_seeds"] == "5",
              "ra1 main is not MAR 30% over five seeds")
    for r in s2.values():
        _need(r["n_seeds"] == "15", "ra1 S2 is not 15 seeds per arm")
    a = []
    for ds in DATASETS:
        r = main[ds]
        a.append([ds, _count(r["d_minus_1"]), _f(r["hbar_min"], 4),
                  _f(r["hbar_median"], 4), _f(r["hbar_max"], 4),
                  _count(r["n_hbar_ge_0.95"]), _count(r["n_hbar_ge_0.99"]),
                  _f(r["Nbar_median"], 3), _f(r["tap_h_min"], 4),
                  _f(r["tap_h_median"], 4), _f(r["tap_h_max"], 4),
                  _count(r["n_D_hbar_gt_tap_h"])])
    head_a = [
        r"Dataset & $d-1$ & \multicolumn{3}{c}{\Dm{}: $\bar h$} & "
        r"\multicolumn{2}{c}{rows with $\bar h \ge$} & \Dm{}: $\bar N$ & "
        r"\multicolumn{3}{c}{\TAP{}$_0$: $h$} & rows with \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}",
        r" & & min & median & max & 0.95 & 0.99 & median & min & median & "
        r"max & $\bar h > h$ \\"]
    arm = {"with_prior": "with prior", "no_prior": "without prior"}
    b = []
    for ds in CLINICAL:
        for k in ("with_prior", "no_prior"):
            r = s2[(ds, k)]
            b.append([ds, arm[k], _f(r["hbar_min"], 4),
                      _f(r["hbar_median"], 4), _f(r["hbar_max"], 4),
                      _count(r["n_hbar_ge_0.95"]),
                      _count(r["n_hbar_ge_0.99"]),
                      _f(r["Nbar_median"], 3)])
    head_b = [
        r"Dataset & Arm & \multicolumn{3}{c}{\Dm{}: $\bar h$} & "
        r"\multicolumn{2}{c}{rows with $\bar h \ge$} & \Dm{}: $\bar N$ \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r" & & min & median & max & 0.95 & 0.99 & median \\"]
    return _table("tab:esm_desc_entropy", "t1", [
        _tabular("l" + "c" * 11, head_a, a, panel="(A)", label="t1A"),
        _tabular("ll" + "c" * 6, head_b, b, panel="(B)", label="t1B")],
        colsep=4)


def t2(src: Path) -> str:
    rows = [r for r in _csv(src / INPUTS["t2"][0]) if r["kind"] == "inj"]
    groups = {}
    for r in rows:
        groups.setdefault((r["batch"], r["dataset"], r["host_seed"]),
                          []).append(r)
    expect = {"original": set(CONDS), "confirmatory": {"interaction"}}
    out = []
    for batch in ("original", "confirmatory"):
        keys = sorted((k for k in groups if k[0] == batch),
                      key=lambda k: (DATASETS.index(k[1]), int(k[2])))
        _need(len(keys) == 6, f"{batch}: {len(keys)} host groups, not 6")
        for k in keys:
            g = groups[k]
            conds = [r["condition"] for r in g]
            _need(sorted(conds) == sorted(expect[batch]),
                  f"{k}: conditions {conds}")
            tgt = {r["target"] for r in g}
            _need(len(tgt) == 1, f"{k}: targets {tgt}")
            by = {r["condition"]: r for r in g}
            inter = by["interaction"]
            gen = inter["construction_generation"]
            _need(gen.startswith("gen2") or gen.startswith("gen3"),
                  f"{k}: generation {gen!r}")
            zi = by.get(ZERO_INC)
            out.append([batch, k[1], k[2], code_cell(tgt.pop()),
                        code_cell(inter["partner"]),
                        code_cell(zi["partner"]) if zi else DASH,
                        "gen-3" if gen.startswith("gen3") else "gen-2"])
    head = [r"Batch & Dataset & Host & Target & Interaction & "
            r"Discrepancy-control & Interaction \\",
            r" & & seed & & partner & partner & construction \\"]
    return _table("tab:esm_desc_injspec", "t2",
                  [_tabular("llcllll", head, out, label="t2")], colsep=4)


#: (batch, kind, conditions, group heading) in table order.
RANK_GROUPS = [
    ("original", "inj", CONDS, "Injected proxy, original batch"),
    ("confirmatory", "inj", ["interaction"],
     "Injected proxy, confirmatory batch"),
    ("original", "null", CONDS, "Permuted proxy, original batch"),
    ("confirmatory", "null", ["interaction"],
     "Permuted proxy, confirmatory batch"),
    ("original", "calib", ["calib"], "Random proxy, original batch"),
]


def _cond_label(c: str) -> str:
    return "calibration" if c == "calib" else COND_LABEL[c]


def _rank_cell(r: dict) -> str:
    return SEP.join((_count(r["n_rank1"]), _count(r["n_top3"]),
                     _med(r["median_rank"])))


def t3(src: Path) -> str:
    rows = _csv(src / INPUTS["t3"][0])
    by = _by(rows, "batch", "kind", "condition", "object")
    want = {(b, k, c) for b, k, cs, _ in RANK_GROUPS for c in cs}
    have = {(b, k, c) for b, k, c, _ in by}
    _need(have == want, f"ra2 groups differ: {sorted(have ^ want)}")
    _need(len(want) == 17, f"{len(want)} groups, not 17")
    out = []
    for b, k, cs, title in RANK_GROUPS:
        out.append(("group", title))
        for c in cs:
            cells = [by[(b, k, c, o)] for o in OBJECTS]
            runs = {r["n_runs"] for r in cells}
            _need(len(runs) == 1, f"{(b, k, c)}: run counts {runs}")
            out.append([_cond_label(c), _count(runs.pop())]
                       + [_rank_cell(r) for r in cells])
    # Six object columns are wider than the text block on one header line;
    # the one label with a space in it takes two lines (bottom-aligned).
    labs = [DISPLAY[o] for o in OBJECTS]
    split = DISPLAY["MissForest-importance"]
    top = [split.split(" ")[0] if lab == split else "" for lab in labs]
    bot = [split.split(" ")[1] if lab == split else lab for lab in labs]
    head = [" & ".join(["", ""] + top) + r" \\",
            " & ".join(["Proxy", "Runs"] + bot) + r" \\"]
    # Air between the SNI D and TAP columns, whose short headers otherwise
    # leave the two columns' entries 4pt apart.
    return _table("tab:esm_desc_proxyrank", "t3",
                  [_tabular("lc" + "c" * 6, head, out, label="t3",
                            colspec="lcc" + r"!{\hspace{6pt}}" + "c" * 5)],
                  colsep=2)


def _stab(mean: str, mn: str) -> str:
    return f"{_f(mean, 3)} ({_f(mn, 3)})"


def t4(src: Path) -> str:
    rows = _by([r for r in _csv(src / INPUTS["t4"][0])
                if r["readout"] == "main"], "dataset")
    _need(set(rows) == set(DATASETS), f"ra3 main datasets {sorted(rows)}")
    out = []
    for ds in DATASETS:
        r = rows[ds]
        _need(r["setting"] == "MAR_30per" and r["n_seeds"] == "5"
              and r["n_pairs"] == "10", f"ra3 {ds}: not MAR 30%, 5 seeds, "
                                        f"10 pairs")
        out.append([ds, _count(r["d"]), _count(r["n_rows_table"]),
                    _stab(r["rho_mean"], r["rho_min"]), _f(r["j3_mean"], 3),
                    _f(r["tapcorr_mean"], 3)])
    head = [r"Dataset & $d$ & $n$ & $\rho$ (min) & J@3 & "
            r"$\rho$ w/ \TAP{} \\"]
    return _table("tab:esm_desc_stability7", "t4",
                  [_tabular("lcccc" + "c", head, out, label="t4")])


RANK_COLS = ["NRMSE", "MAE", "$R^2$", "Accuracy", "Macro-F1", "Overall"]


def t5(src: Path) -> str:
    fi, fii, fo = (src / p for p in INPUTS["t5"])
    out = []
    for path, panel, n in ((fi, "(i)", 9), (fii, "(ii)", 7)):
        rows = _csv(path)
        _need(len(rows) == n, f"{path.name}: {len(rows)} methods, not {n}")
        _need(list(rows[0].keys()) == ["method"] + RANK_COLS
              + ["Neg.-$R^2$"], f"{path.name}: columns {list(rows[0])}")
        out.append(("group", panel))
        for r in rows:
            m = display_name(r["method"])
            if r["method"] == "MeanMode":
                m += r"$^{\dagger}$"
            out.append([m] + [_f(r[c], 2) for c in RANK_COLS]
                       + [f"{100 * float(r['Neg.-$R^2$']):.0f}\\%"])
        knn = _by(rows, "method")["KNN"]["$R^2$"]
        sni = _by(rows, "method")["SNI"]["$R^2$"]
        _need(knn == sni, f"{path.name}: KNN and SNI differ on R2")
    order = _by(_csv(fo), "column")
    _need(set(order) == set(RANK_COLS), f"order columns {sorted(order)}")
    _need(all(r["same_order_of_7"] == "True" for r in order.values()),
          "the order of the seven methods differs between panels")
    _need(order["$R^2$"]["ties_in_i"] == "KNN = SNI"
          and order["$R^2$"]["ties_in_ii"] == "KNN = SNI",
          "the R2 tie is not recorded in both panels")
    head = [r"Method & NRMSE $\downarrow$ & MAE $\downarrow$ & $R^2$ "
            r"$\uparrow$ & Accuracy $\uparrow$ & Macro-F1 $\uparrow$ & "
            r"Overall & Neg.-$R^2$ \\"]
    return _table("tab:esm_desc_avgrank", "t5",
                  [_tabular("l" + "c" * 7, head, out, label="t5")])


def t6(src: Path) -> str:
    fd, fs, fg = (src / p for p in INPUTS["t6"])
    dsr = _by(_csv(fd), "dataset")
    st = _csv(fs)
    g = json.loads(fg.read_text())
    _need(set(dsr) == set(DATASETS), f"ra5 datasets {sorted(dsr)}")
    _need(int(g["n_runs"]) == 285, "ra5_global n_runs is not 285")
    out = []
    for ds in DATASETS:
        r = dsr[ds]
        med = [float(x["median"]) for x in st if x["dataset"] == ds]
        _need(len(med) == int(r["n_settings"]),
              f"{ds}: {len(med)} setting rows vs n_settings {r['n_settings']}")
        out.append([ds, _count(r["n_settings"]), _count(r["n_values"]),
                    _f(r["min"], 3),
                    f"{min(med):.3f}--{max(med):.3f}", _f(r["max"], 3),
                    _count(r["n_gt_ln2"])])
    # The "All" row: the same operation on all setting rows (ruling 4),
    # every count that is also stored elsewhere checked against it.
    _need(sum(int(x["n_runs"]) for x in st) == int(g["n_runs"]),
          "setting n_runs do not sum to ra5_global n_runs")
    _need(sum(int(x["n_values"]) for x in st) == int(g["n_values_total"]),
          "setting n_values do not sum to n_values_total")
    _need(sum(int(x["n_gt_ln2"]) for x in st) == int(g["n_gt_ln2_total"]),
          "setting n_gt_ln2 do not sum to n_gt_ln2_total")
    _need(max(float(x["max"]) for x in st) == float(g["global_max"]),
          "the largest setting max is not global_max")
    _need(len(st) == sum(int(r["n_settings"]) for r in dsr.values()),
          "setting rows do not match the sum of n_settings")
    _need(min(float(x["min"]) for x in st)
          == min(float(r["min"]) for r in dsr.values()),
          "the smallest setting min is not the smallest dataset min")
    meds = [float(x["median"]) for x in st]
    out.append(MIDRULE)
    out.append(["All", str(len(st)), str(int(g["n_values_total"])),
                f"{min(float(x['min']) for x in st):.3f}",
                f"{min(meds):.3f}--{max(meds):.3f}",
                f"{float(g['global_max']):.3f}",
                str(int(g["n_gt_ln2_total"]))])
    head = [r"Dataset & Settings & Values & Min & Range of per-setting "
            r"medians & Max & $>\ln 2$ \\"]
    return _table("tab:esm_desc_lambda", "t6",
                  [_tabular("l" + "c" * 6, head, out, label="t6")])


def t7(src: Path) -> str:
    fo, fc = (src / p for p in INPUTS["t7"])
    rows = _by(_csv(fo), "object")
    _need(set(rows) == set(OBJECTS), f"ra6 objects {sorted(rows)}")
    case = json.loads(fc.read_text())["case"]
    for k, v in (("dataset", "MIMIC"), ("host_seed", 5),
                 ("target", "hemoglobin_min"), ("partner", "SpO2_min"),
                 ("batch", "confirmatory"), ("planned_order_in_batch", 1),
                 ("kind", "inj"), ("condition", "interaction")):
        _need(case.get(k) == v, f"ra6 case {k} = {case.get(k)!r}, not {v!r}")
    yn = {"True": "yes", "False": "no"}
    out = []
    for o in OBJECTS:
        r = rows[o]
        _need(r["n_candidates"] == "16", f"{o}: candidates {r['n_candidates']}")
        out.append([DISPLAY[o], _f(r["proxy_score"], 3),
                    _count(r["proxy_rank"]), _count(r["partner_rank"]),
                    _f(r["q95"], 3), yn[r["detected"]],
                    _count(r["null_proxy_rank"])])
    head = [r"Object & Proxy & Proxy & Partner & & & Proxy rank, \\",
            r" & score & rank & rank & Threshold & Detected & permuted run "
            r"\\"]
    return _table("tab:esm_desc_case", "t7",
                  [_tabular("l" + "c" * 6, head, out, label="t7")])


def t8(src: Path) -> str:
    fr, fc, fp = (src / p for p in INPUTS["t8"])
    reg = _by(_csv(fr), "regime")
    cells = _csv(fc)
    paired = json.loads(fp.read_text())
    _need(set(reg) == set(REGIMES), f"a1 regimes {sorted(reg)}")
    a = []
    for g in REGIMES:
        r = reg[g]
        _need(r["method"] == "MICE-coef" and r["n_seeds"] == "5",
              f"a1 {g}: {r['method']}, {r['n_seeds']} seeds")
        cs = [c for c in cells if c["regime"] == g]
        _need(len(cs) == 5, f"a1 {g}: {len(cs)} seed cells")
        tap = math.fsum(float(c["auroc_TAP"]) for c in cs) / len(cs)
        dd = math.fsum(float(c["auroc_D"]) for c in cs) / len(cs)
        a.append([display_name(g), r["auroc_printed"], r["auprc_printed"],
                  r["prec_at_k_printed"], r["shd_printed"], f"{tap:.3f}",
                  f"{dd:.3f}"])
    head_a = [
        r" & \multicolumn{4}{c}{MICE coefficients} & "
        r"\multicolumn{2}{c}{AUROC $\uparrow$} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
        r"Regime & AUROC $\uparrow$ & AUPRC $\uparrow$ & P@K $\uparrow$ & "
        r"SHD $\downarrow$ & \TAP{} & SNI \Dm{} (archived host) \\"]
    b = []
    for key, lab in (("vs_TAP", r"MICE coefficients $-$ \TAP{}"),
                     ("vs_D", r"MICE coefficients $-$ SNI \Dm{} "
                              r"(archived host)")):
        f = paired[key]
        _need(f["n_seeds"] == 5 and f["n_cells"] == 15
              and float(f["p_exact"]) == 0.0625,
              f"a1 {key}: seeds {f['n_seeds']}, cells {f['n_cells']}, "
              f"p {f['p_exact']}")
        b.append([lab, signed(f["T"]),
                  f"[{signed(f['ci95_T'][0])}, {signed(f['ci95_T'][1])}]",
                  f"{float(f['p_exact']):.4f}",
                  f"{int(f['n_cells_above'])}/{int(f['n_cells'])}"])
    head_b = [r"Paired difference & $T$ & 95\% CI & exact $p$ & "
              r"Cells higher \\"]
    return _table("tab:esm_desc_mice_recovery", "t8", [
        _tabular("l" + "c" * 6, head_a, a, panel="(A)", label="t8A"),
        _tabular("lcccc", head_b, b, panel="(B)", label="t8B")],
        colsep=4)


def t9(src: Path) -> str:
    rows = _csv(src / INPUTS["t9"][0])
    obj = {"MICE-coef": "MICE coefficients",
           "SNI-D on MICE-coef's rows": r"\Dm{} on the same 12 rows"}
    by = _by(rows, "dataset", "object")
    _need(set(by) == {(d, o) for d in CLINICAL for o in obj},
          f"a2 rows {sorted(by)}")
    out = []
    for ds in CLINICAL:
        for o, lab in obj.items():
            r = by[(ds, o)]
            _need(r["n_rows"] == "12" and r["n_pairs"] == "10",
                  f"a2 {ds} {o}: rows {r['n_rows']}, pairs {r['n_pairs']}")
            out.append([ds, lab, _stab(r["stability_mean"],
                                       r["stability_min"]),
                        _f(r["top3_jaccard_mean"], 3),
                        _f(r["rho_with_P_mean"], 3)])
    head = [r"Dataset & Object & $\rho$ (min) & J@3 & "
            r"$\rho$ w/ \TAP{} \\"]
    return _table("tab:esm_desc_mice_stability", "t9",
                  [_tabular("llccc", head, out, label="t9")])


def t10(src: Path) -> str:
    fd, fr = (src / p for p in INPUTS["t10"])
    det = _by(_csv(fd), "batch", "kind", "condition")
    rk = _by(_csv(fr), "batch", "kind", "condition", "object")
    _need({k[3] for k in rk} == {"MICE-coef"}, "a3 ranks: another object")
    rk = {k[:3]: v for k, v in rk.items()}
    want_rk = {(b, k, c) for b, k, cs, _ in RANK_GROUPS for c in cs}
    _need(set(rk) == want_rk, f"a3 rank groups differ: "
                              f"{sorted(set(rk) ^ want_rk)}")
    pooled = "all rebuildable"
    want_det = ({("original", "inj", c) for c in CONDS}
                | {("confirmatory", "inj", "interaction"),
                   ("original", "null", pooled),
                   ("confirmatory", "null", pooled)})
    _need(set(det) == want_det, f"a3 detection groups differ: "
                                f"{sorted(set(det) ^ want_det)}")

    def dcell(r):
        return f"{_count(r['detected'])}/{_count(r['n'])}"

    out = []
    for b, k, cs, title in RANK_GROUPS:
        out.append(("group", title))
        if (b, k) == ("original", "null"):
            d = det[(b, k, pooled)]
            out.append(["whole batch", _count(d["n"]), dcell(d), DASH])
        for c in cs:
            r = rk[(b, k, c)]
            if k == "inj":
                d = det[(b, k, c)]
                _need(d["n"] == r["n_runs"], f"{(b, k, c)}: detection n "
                                             f"{d['n']} vs runs {r['n_runs']}")
                dc = dcell(d)
            elif (b, k) == ("confirmatory", "null"):
                # The confirmatory permuted runs are all of one class, so
                # the batch tally is this row's tally.
                d = det[(b, k, pooled)]
                _need(len(cs) == 1 and d["n"] == r["n_runs"],
                      "confirmatory permuted runs are not one class")
                dc = dcell(d)
            else:
                dc = DASH
            out.append([_cond_label(c), _count(r["n_runs"]), dc,
                        _rank_cell(r)])
    _need(det[("original", "null", pooled)]["n"] == "39",
          "original permuted batch is not 39 runs")
    head = [r"Proxy & Runs & Detected & Ranked first / top three / "
            r"median \\"]
    return _table("tab:esm_desc_mice_leakage", "t10",
                  [_tabular("lccc", head, out, label="t10")])


TABLES = [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10]


def build(src: Path = SRC, out_path: Path = OUT) -> Path:
    man_sha = verify_manifest(src)
    parts = [rf"\section{{{SECTION_TITLE}}}\label{{sec:esm-descriptive}}",
             _text("section_intro"), ""]
    for f in TABLES:
        if f.__name__ in LEAD:
            parts.append(_para(LEAD[f.__name__]))
        parts.append(f(src))
    parts.append(_para("b3"))
    body = "\n".join(parts)
    used = [p for k in INPUTS for p in INPUTS[k]]
    return write_tex(out_path, body, provenance={
        "generator": "reporting/esm_descriptive_readouts.py",
        "input": str(src),
        "readout manifest": f"{MANIFEST} sha256 {man_sha}",
        "inputs read": "; ".join(used),
        "code_SNI commit": runconfig.git_commit()})


# ---------------------------------------------------------------------------
# Self-test on a readout directory constructed here.
# ---------------------------------------------------------------------------
def _write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# constructed by the self-test", ",".join(header)]
    lines += [",".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def _fake_readouts(d: Path) -> None:
    h1 = ["readout", "dataset", "setting", "arm", "d", "d_minus_1",
          "n_targets", "hbar_min", "hbar_median", "hbar_max",
          "n_hbar_ge_0.95", "n_hbar_ge_0.99", "Nbar_median", "n_seeds",
          "tap_h_min", "tap_h_median", "tap_h_max", "tap_n_h_ge_0.95",
          "tap_n_h_ge_0.99", "tap_N_median", "n_D_hbar_gt_tap_h",
          "tap_source", "note"]
    r1 = [["main", ds, "MAR_30per", "main_grid", 8, 7, 8, 0.95123,
           0.97654, 0.99987, 8, 1, 6.54321, 5, 0.8, 0.85, 0.9, 0.0, 0.0,
           5.1, 7.0, "x", ""] for ds in DATASETS]
    r1 += [["S2", ds, "T3_faithfulness", a, 16, 15, 16, 0.99975, 0.99993,
            0.99999, 16, 16, 14.99, 15] + [""] * 9
           for ds in CLINICAL for a in ("with_prior", "no_prior")]
    _write_csv(d / "ra1/ra1_summary.csv", h1, r1)
    h2 = ["batch", "planned_order_in_batch", "tag", "dataset", "host_seed",
          "kind", "condition", "target", "partner",
          "construction_generation"]
    r2, i = [], 0
    for ds in CLINICAL:
        for seed in (1, 2, 3):
            for c in CONDS:
                i += 1
                part = ("p_a" if c == "interaction" else
                        "p_b" if c == ZERO_INC else "")
                gen = "gen2 (x)" if c == "interaction" and seed == 1 else (
                    "gen3-r" if c == "interaction" else "x")
                r2.append(["original", i, "t", ds, seed, "inj", c,
                           f"tgt_{seed}", part, gen])
        for seed in (5, 8, 13):
            i += 1
            r2.append(["confirmatory", i, "t", ds, seed, "inj",
                       "interaction", "gcs", "p_c", "gen3-r"])
    _write_csv(d / "ra2/ra2_injection_spec.csv", h2, r2)
    h3 = ["batch", "kind", "condition", "object", "n_runs", "n_rank1",
          "n_top3", "median_rank"]
    r3 = [[b, k, c, o, 6, 1, 2, 14.5 if k == "null" else 1.0]
          for b, k, cs, _ in RANK_GROUPS for c in cs for o in OBJECTS]
    _write_csv(d / "ra2/ra2_summary.csv", h3, r3)
    h4 = ["readout", "dataset", "setting", "d", "n_rows_table", "n_pairs",
          "rho_mean", "rho_min", "j3_mean", "tapcorr_mean", "n_seeds",
          "tap_source", "note"]
    _write_csv(d / "ra3/ra3_summary.csv", h4,
               [["main", ds, "MAR_30per", 9, 100, 10, 0.94693, 0.9358,
                 0.82982, 0.80198, 5, "x", ""] for ds in DATASETS])
    h5 = ["method"] + RANK_COLS + ["Neg.-$R^2$"]
    meth = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE",
            "HyperImpute", "TabCSDI", "SNI"]
    _write_csv(d / "ra4/ra4_table_i_9methods.csv", h5,
               [[m, 1.234, 2, 5.5, 3, 4, 2.5, 0.6105] for m in meth])
    _write_csv(d / "ra4/ra4_table_ii_7methods.csv", h5,
               [[m, 1.234, 2, 5.5, 3, 4, 2.5, 1.0] for m in meth
                if m not in ("GAIN", "TabCSDI")])
    _write_csv(d / "ra4/ra4_order_comparison.csv",
               ["column", "same_order_of_7", "order_7_in_i",
                "order_7_in_ii", "SNI_position_in_i_of_9",
                "SNI_position_in_ii_of_7", "ties_in_i", "ties_in_ii"],
               [[c, "True", "x", "x", 1, 1,
                 "KNN = SNI" if c == "$R^2$" else "",
                 "KNN = SNI" if c == "$R^2$" else ""] for c in RANK_COLS])
    _write_csv(d / "ra5/ra5_by_dataset.csv",
               ["dataset", "n_settings", "n_values", "min", "max",
                "n_gt_ln2"],
               [[ds, 1, 10, 0.5 + j / 100, 0.6 + j / 100, 0]
                for j, ds in enumerate(DATASETS)])
    _write_csv(d / "ra5/ra5_by_setting.csv",
               ["dataset", "setting", "n_runs", "n_values", "min", "median",
                "max", "n_gt_ln2"],
               [[ds, "s", 5 if j < 6 else 255, 10, 0.5 + j / 100,
                 0.55 + j / 100, 0.6 + j / 100, 0]
                for j, ds in enumerate(DATASETS)])
    (d / "ra5/ra5_global.json").write_text(json.dumps(
        {"n_runs": 285, "global_max": 0.6 + 6 / 100, "n_values_total": 70,
         "n_gt_ln2_total": 0}))
    _write_csv(d / "ra6/ra6_objects.csv",
               ["object", "n_candidates", "proxy_score", "proxy_rank",
                "partner_rank", "q95", "detected", "null_proxy_rank"],
               [[o, 16, 0.12345, 2, 3, 0.05, "True", 15] for o in OBJECTS])
    (d / "ra6/ra6_case.json").write_text(json.dumps({"case": {
        "dataset": "MIMIC", "host_seed": 5, "target": "hemoglobin_min",
        "partner": "SpO2_min", "batch": "confirmatory",
        "planned_order_in_batch": 1, "kind": "inj",
        "condition": "interaction"}}))
    _write_csv(d / "rb/a1/a1_by_regime.csv",
               ["regime", "method", "n_seeds", "auroc", "auroc_printed",
                "auprc", "auprc_printed", "prec_at_k", "prec_at_k_printed",
                "shd", "shd_printed"],
               [[g, "MICE-coef", 5, 0.9, "0.900", 0.7, "0.700", 0.6, "0.600",
                 12.4, "12.4"] for g in REGIMES])
    _write_csv(d / "rb/a1/a1_pairs_cells.csv",
               ["regime", "seed", "rows", "auroc_obj", "auroc_TAP",
                "auroc_D", "obj_minus_TAP", "obj_minus_D"],
               [[g, s, "x", 0.9, 0.7 + s / 1000, 0.6, 0.2, 0.3]
                for g in REGIMES for s in range(1, 6)])
    fam = {"n_seeds": 5, "T": 0.107904, "ci95_T": [0.092662, 0.121856],
           "p_exact": 0.0625, "n_cells": 15, "n_cells_above": 13}
    (d / "rb/a1/a1_paired.json").write_text(json.dumps(
        {"vs_TAP": fam, "vs_D": dict(fam, n_cells_above=15)}))
    _write_csv(d / "rb/a2/a2_summary.csv",
               ["dataset", "object", "n_rows", "rows", "stability_mean",
                "stability_min", "top3_jaccard_mean", "rho_with_P_mean",
                "n_pairs"],
               [[ds, o, 12, "x", 0.8436, 0.8008, 0.6628, 0.6093, 10]
                for ds in CLINICAL
                for o in ("MICE-coef", "SNI-D on MICE-coef's rows")])
    det = [["original", "inj", c, 6, 6] for c in CONDS]
    det += [["confirmatory", "inj", "interaction", 3, 6],
            ["original", "null", "all rebuildable", 2, 39],
            ["confirmatory", "null", "all rebuildable", 0, 6]]
    _write_csv(d / "rb/a3/a3_detection_counts.csv",
               ["batch", "kind", "condition", "detected", "n"], det)
    _write_csv(d / "rb/a3/a3_rank_summary.csv", h3,
               [[b, k, c, "MICE-coef", 6, 0, 0, 11.5]
                for b, k, cs, _ in RANK_GROUPS for c in cs])
    lines = []
    for p in sorted(d.rglob("*")):
        if p.is_file():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
                         f"{p.relative_to(d).as_posix()}")
    (d / MANIFEST).write_text("\n".join(lines) + "\n")


def _selftest() -> int:
    import tempfile
    ok = True

    def check(c, m):
        nonlocal ok
        print(("[PASS] " if c else "[FAIL] ") + m)
        ok = ok and bool(c)

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "readouts"
        _fake_readouts(src)
        out = build(src, Path(td) / "frag.tex")
        txt = out.read_text()
        body = "\n".join(ln for ln in txt.splitlines()
                         if not ln.startswith("%"))
        check(body.count(r"\begin{table}") == 10, "ten tables")
        check(body.count(r"\section{") == 1
              and r"\label{sec:esm-descriptive}" in body, "one section")
        check(body.count(S) == 10, "the common sentence closes every note")
        check(all(_text(k) in body for k in TEXT), "every text present")
        check("[S]" not in body, "no marker left")
        check(r"\codeid{gcs}" in body, "column names set as code")
        check("0.9512" in body and "6.543" in body, "entropy at 4/3 places")
        check("0.947 (0.936)" in body and "0.802" in body,
              "stability printed as the stability table prints it")
        check(r"61\%" in body and r"100\%" in body
              and r"Mean/Mode$^{\dagger}$" in body, "rank table cells")
        check("0.0625" in body and "13/15" in body and "15/15" in body,
              "paired readouts")
        check("whole batch & 39 & 2/39 & ---" in body
              and SEP.join(("0", "0", "11.5")) in body,
              "pooled permuted row marked as the whole batch")
        check("discrepancy control" in body
              and not re.search(r"(?i)" + ZERO_INC, body),
              "the zero-increment control is named, its key is not")
        check(r"14.5" in body and SEP + "1 \\\\" in body,
              "median ranks as stored without '.0'")
        check("All & 7 & 70 & 0.500" in body, "the All row of the gate table")
        # tamper: a changed file must stop the build
        p = src / "ra3/ra3_summary.csv"
        p.write_text(p.read_text() + "\n")
        try:
            build(src, Path(td) / "frag2.tex")
            check(False, "a changed readout file is refused")
        except ManifestMismatch:
            check(not (Path(td) / "frag2.tex").exists(),
                  "a changed readout file is refused")
        p.write_text(p.read_text()[:-1])
        (src / "extra.csv").write_text("x\n")
        try:
            build(src, Path(td) / "frag3.tex")
            check(False, "an unlisted file is refused")
        except ManifestMismatch:
            check(True, "an unlisted file is refused")
        (src / "extra.csv").unlink()
        (src / MANIFEST).unlink()
        try:
            build(src, Path(td) / "frag4.tex")
            check(False, "a missing manifest is refused")
        except ManifestMismatch:
            check(True, "a missing manifest is refused")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        raise SystemExit(_selftest())
    print(f"[OK] wrote {build()}")
    raise SystemExit(0)
