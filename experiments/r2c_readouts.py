#!/usr/bin/env python3
"""Readouts R1-R12: the summary-level facts behind the corrected text, each with its sources.

One document per readout in results/R2_checks/ (R<k>_<name>.json); R4 and R10 also keep a byte copy
of the file they take over (R<k>_<name>_copy_<source name>). After the documents, MANIFEST.sha256 is
written over every file in the directory (it is the one file a later run rewrites). For every fact a
document records the value, the printed form with its rounding rule, the source file(s) and the key or
expression; the sha256 of every file read, or one aggregate hash per file set (AGG_ALGO).

Statements of the form "all", "none", "only", "every" are assertions, and so is every number the approved
text prints: when one fails, the script prints why and exits 1 without writing anything. All requested
readouts are computed before any file is written. Existing documents are never overwritten (the run
refuses); --out-dir writes elsewhere.

What each readout reads (summary-level files only; no imputed table, no row-level table is opened):
  R1  the average-rank tables with CDC2022_MCAR_30per_HyperImpute_s3 and _s5 removed: grid
      metrics_summary.json through stats.aggregate_grid.load_runs and experiments/r2/ra4_avg_rank.py
  R2  fallback runs and run times: grid metrics_summary.json and run_config.json; grid shard logs
  R3  effect of the uniform interface in the de-leak study: results/T1.4_deleak/per_run.csv and
      impact_table.csv (the formulas of aggregate_impact.py, re-stated here); the study's logs, which identify
      the two HyperImpute runs that returned the mean/mode fill (ruling H1-39)
  R4  downstream stand-in check: byte copy of reports/P9_H0c/C3_summary.json, with a note
  R5  GAIN runs whose categorical output collapsed to one class: the distribution lines of the grid CPU
      shard logs
  R6  runs whose records store the number of outer rounds: the JSON records of results/T1.3_equivalence
      and results/T2.0_gate; grid metrics_summary.json
  R7  commit hash, working-tree flag and environment of the grid run records; the cost-benchmark machine:
      grid run_config.json; results/A3_cost_context/*.json; common/runconfig.py read as text
  R8  the two public CDC2022 source files: sha256, rows and columns only (no column name, no row is kept)
  R9  partner retries of the stored leakage injections: results/T4_leakage logs and the metadata of
      results/T4_leakage/runs/*/scores.json
  R10 patient and stay counts of the MIMIC panel: byte copy of reports/P9_G1/F13_patients_stays.md, the
      numbers taken from its tables
  R11 stopping rule and epoch budget: five CSV files (T2b_tabcsdi_budget, T2d_device, T2e_budget_panel),
      the 140 MAR 30% TabCSDI and SNI grid records, the epoch-key scan of results/ (JSON leaves, CSV
      headers; names of row tables and mask files are skipped unread; NOREAD_DIRS are neither listed nor
      opened, ruling H1-40), configs/training_protocol.yaml at tag r2-words, and code lines read as text
      (current tree, commit 7867006, the installed torch); for the folder the scan leaves out, the code that
      wrote it at commit 7dd2cbe, the grid run_config.json of the SNI runs and the sni/imputer.py of the commits
      they record, and docs/T42_leakage_rules.md at tag r2-words (rulings H1-40, H1-41)
  R12 the two entries of the environment table that the run records do not store, queried after the runs
      (rulings H1-50, H1-52): the PRETTY_NAME entry of /etc/os-release; the HyperImpute version from the
      metadata of the installed distribution, checked against the tracked docs/pause_snapshot_20260731/
      pip_freeze.txt; the 14 environment fields of the grid run_config.json (as R7 reads them) against the
      same fields now, which a child process obtains through common/runconfig.py; the date of the query

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 python -B -s experiments/r2c_readouts.py --all
    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 python -B -s experiments/r2c_readouts.py --r2 --r5
    python -B experiments/r2c_readouts.py --selftest            # synthetic files in a temp dir only

R1 needs PYTHONHASHSEED=2025 and SNI_NUM_THREADS=2 (experiments/r2/r2common.py refuses otherwise) and runs
first, before anything imports numpy; no other readout imports numpy (R12 imports the libraries only in a
child process). A real run refuses unless this
script is committed and unchanged, so results are read only by committed code. --cdc-dir (or the
environment variable CDC2022_RAW_DIR) names the folder of the two CDC2022 files; the default is
data_CDC2022 next to the workspace folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = CODE_ROOT.parent
R = CODE_ROOT / "results"
OUT_DEFAULT = R / "R2_checks"
GRID = R / "P2_main_grid"
T14 = R / "T1.4_deleak"
T4L = R / "T4_leakage"
A3 = R / "A3_cost_context"
T2B = R / "T2b_tabcsdi_budget"
T2D = R / "T2d_device"
T2E = R / "T2e_budget_panel"
C3_SRC = WORKSPACE / "reports" / "P9_H0c" / "C3_summary.json"
C3_TOOLS = [WORKSPACE / "reports" / "P9_H0c" / "tools" / n for n in ("c3_summary.py", "c3_downstream_standin.py")]
F13_SRC = WORKSPACE / "reports" / "P9_G1" / "F13_patients_stays.md"
F13_TOOL = WORKSPACE / "reports" / "P9_G1" / "tools" / "f13_patient_overlap.py"
CDC_DEFAULT = WORKSPACE.parent / "data_CDC2022"
ME = "experiments/r2c_readouts.py"

NAMES = {1: "R1_hyperimpute_sensitivity", 2: "R2_fallback_and_runtime", 3: "R3_deleak_effect",
         4: "R4_downstream_standin", 5: "R5_gain_one_class", 6: "R6_outer_rounds", 7: "R7_run_records",
         8: "R8_cdc_files", 9: "R9_injection_retries", 10: "R10_copied_counts",
         11: "R11_stopping_and_budget", 12: "R12_queried_environment"}
AGG_ALGO = ("sha256 of the UTF-8 text made of one line '<sha256>  <path>\\n' per file, path relative to "
            "code_SNI, lines sorted by path")
TOL = 1e-12
SEEDS5 = [1, 2, 3, 5, 8]
TABLES7 = ["NHANES", "eICU", "MIMIC", "Concrete", "AutoMPG", "ComCri", "CDC2022"]
METHODS8 = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE", "HyperImpute", "TabCSDI"]
FALLBACK_RUNS = ("CDC2022_MCAR_30per_HyperImpute_s3", "CDC2022_MCAR_30per_HyperImpute_s5")
RESULT_LINE = re.compile(r"^\[(OK|FAIL)\S* [^\]]*\]\s+(\S+)")
OK_LINE = re.compile(r"^\[OK (\d+)/(\d+)\]\s+(\S+)\s+R2=\s*(\S+)\s+([\d.]+)s\s*$")
WARN_TIMEOUT = "HyperImpute timed out after"
WARN_FAILED = "HyperImpute failed:"
DIST_LINE = "分布:"   # the label of the distribution line the GAIN wrapper prints per categorical column
CDC_FILES = {"heart_2022_with_nans.csv": "9c5be2d641c60b63d395cb374581e4a691dbfe3cf0258dc437535b79e7a30a79",
             "heart_2022_no_nans.csv": "f5eddf47d85170f2f7bc3ba523c275d705ddf22518f95d50aa33ddcfd786a94f"}
ROWLIKE = re.compile(r"^imputed\.csv$|^xfinal|_complete\.csv$|_mask\.(csv|npy)$|pattern_masks", re.I)
EPK = re.compile(r"epoch|patience|multiplier", re.I)
CAPS = {"epochs_cap", "epochs", "epochs_configured"}
# The five completed cases of the stopped no-oracle leakage recompute (docs/T42_leakage_rules.md, addendum
# 2026-08-29b): not read, not used, not reported. No walk of this script lists or opens them (ruling H1-40).
NOREAD_DIRS = [R / "T6_symmetry" / "leakage_recompute_TERMINATED"]
RECOMPUTE_REV = "7dd2cbe"   # the commit that added experiments/t42_noOracle_recompute.py, before it was run


class ReadoutError(Exception):
    """An assertion over the sources failed; nothing is written."""


def check(cond, what: str) -> None:
    if not cond:
        raise ReadoutError(what)


# ---------------------------------------------------------------- numbers and printing
def dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def rhu(x, nd: int) -> str:
    """Decimal half-up rounding to nd decimals (ruling H1-13 point 1)."""
    return str(dec(x).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def bound_up(x, nd: int) -> str:
    """An upper bound printed with nd decimals: half-up, raised by one unit when the rounded value falls
    below the raw value, so that the printed bound holds (ruling H1-13 point 2)."""
    q = Decimal(1).scaleb(-nd)
    r = dec(x).quantize(q, rounding=ROUND_HALF_UP)
    if r < dec(x):
        r += q
    return str(r)


def bound_down(x, nd: int) -> str:
    q = Decimal(1).scaleb(-nd)
    r = dec(x).quantize(q, rounding=ROUND_HALF_UP)
    if r > dec(x):
        r -= q
    return str(r)


def ceil_int(x) -> str:
    return str(dec(x).to_integral_value(rounding=ROUND_CEILING))


def floor_int(x) -> str:
    return str(dec(x).to_integral_value(rounding=ROUND_FLOOR))


def pct(n: int, d: int, nd: int) -> str:
    return rhu(Decimal(n) * 100 / Decimal(d), nd)


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def same_value(a, b, tol: float = TOL) -> bool:
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) < tol


def metric_keys(a: dict, b: dict) -> list:
    return sorted(k for k in a if k.startswith(("cont_", "cat_")) and k in b and is_num(a[k]) and is_num(b[k]))


def key_paths(x, path: str = "") -> set:
    out = set()
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            out.add(p)
            out |= key_paths(v, p)
    elif isinstance(x, list):
        for v in x:
            out |= key_paths(v, path + "[]")
    return out


def string_leaves(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from string_leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from string_leaves(v)
    elif isinstance(x, str):
        yield x


def dig(d: dict, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ---------------------------------------------------------------- reading, with the sha256 of every input
def rel(p) -> str:
    p = Path(p).resolve()
    for base, pre in ((CODE_ROOT, ""), (WORKSPACE, "../")):
        try:
            return pre + p.relative_to(base).as_posix()
        except ValueError:
            pass
    return p.name


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


_BYTES: dict = {}


def _read(p: Path, cache: bool) -> bytes:
    p = Path(p)
    if p in _BYTES:
        return _BYTES[p]
    b = p.read_bytes()
    if cache:
        _BYTES[p] = b
    return b


class Readout:
    def __init__(self, rid: int, title: str):
        self.rid, self.title = rid, title
        self.inputs: dict = {}
        self.aggregates: dict = {}
        self.facts: dict = {}
        self.assertions: list = []
        self.anchors: list = []
        self.notes: list = []
        self.tables: dict = {}
        self.copies: dict = {}

    def read_bytes(self, p, label: str = None, cache: bool = False) -> bytes:
        b = _read(p, cache)
        self.inputs[label or rel(p)] = sha(b)
        return b

    def text(self, p, label: str = None) -> str:
        return self.read_bytes(p, label).decode("utf-8")

    def json(self, p):
        return json.loads(self.read_bytes(p))

    def csv_rows(self, p) -> list:
        return list(csv.DictReader(io.StringIO(self.text(p), newline="")))

    def file_set(self, name: str, paths, cache: bool = False) -> dict:
        """Read a set of files; one aggregate hash is recorded instead of one entry per file."""
        out, lines = {}, []
        for p in sorted(paths, key=rel):
            b = _read(p, cache)
            lines.append(f"{sha(b)}  {rel(p)}\n")
            out[Path(p)] = b
        self.aggregates[name] = {"files": len(lines), "sha256": sha("".join(lines).encode("utf-8")),
                                 "algorithm": AGG_ALGO}
        return out

    def lines(self, path: Path = None, git_rev: str = None, git_path: str = None, label: str = None) -> list:
        if git_rev:
            r = subprocess.run(["git", "-C", str(CODE_ROOT), "show", f"{git_rev}:{git_path}"],
                               capture_output=True)
            check(r.returncode == 0, f"git show {git_rev}:{git_path} failed")
            self.inputs[f"git show {git_rev}:{git_path}"] = sha(r.stdout)
            return r.stdout.decode("utf-8", "replace").splitlines()
        return self.read_bytes(path, label).decode("utf-8", "replace").splitlines()

    # ---- facts and assertions
    def fact(self, fid, value, source, key, printed=None, rule=None, note=None) -> None:
        check(fid not in self.facts, f"duplicate fact id {fid}")
        rec = {"value": value, "source": [source] if isinstance(source, str) else list(source), "key": key}
        if printed is not None:
            rec["printed"] = printed
        if rule:
            rec["rounding"] = rule
        if note:
            rec["note"] = note
        self.facts[fid] = rec

    def holds(self, aid, statement, cond, detail=None) -> None:
        self.assertions.append({"id": aid, "statement": statement, "holds": bool(cond), "detail": detail})
        check(cond, f"R{self.rid} assertion {aid} failed: {statement} ({detail})")

    def expect(self, aid, what, got, approved) -> None:
        """A value the approved text prints: the program's value must equal it."""
        self.holds(aid, f"{what}: the approved text prints {approved}", got == approved,
                   {"got": got, "approved": approved})

    def expect_num(self, aid, what, value, approved: str, nd: int, source, key) -> None:
        got = rhu(value, nd)
        self.fact(aid, value, source, key, printed=got, rule=f"half-up, {nd} decimals")
        self.holds(aid, f"{what}: the approved text prints {approved}", Decimal(got) == Decimal(approved),
                   {"value": value, "rounded": got, "approved": approved})

    def anchor(self, label, lines: list, needle: str, where: str, expect: int = None) -> list:
        hits = [i + 1 for i, s in enumerate(lines) if needle in s]
        self.anchors.append({"label": label, "file": where, "needle": needle, "lines": hits,
                             "expected_count": expect})
        self.holds(f"anchor: {label}", f"{where} contains the line '{needle}'"
                   + (f" exactly {expect} time(s)" if expect else ""),
                   bool(hits) and (expect is None or len(hits) == expect), hits)
        return hits

    def doc(self, head: str) -> dict:
        return {"_doc": (f"Readout R{self.rid}: {self.title}. Written by {ME}; each fact names its source, "
                         "key and printed form; every assertion held when this file was written; sha256 of "
                         "every input under 'inputs' and 'aggregates'."),
                "readout": f"R{self.rid}", "title": self.title,
                "generator": {"script": ME, "code_commit": head},
                "facts": self.facts, "assertions": self.assertions, "anchors": self.anchors,
                "notes": self.notes, "tables": self.tables,
                "inputs": dict(sorted(self.inputs.items())), "aggregates": self.aggregates}


def grid_json(F: Readout, name: str, which: str) -> dict:
    """All grid records of one kind ('metrics_summary.json' or 'run_config.json'), keyed by run name."""
    files = F.file_set(name, sorted(GRID.glob(f"*/{which}")), cache=True)
    return {p.parent.name: json.loads(b) for p, b in files.items()}


# ---------------------------------------------------------------- R1
R1_DROP = {"dataset": "CDC2022", "mechanism": "MCAR", "rate": 0.3, "method": "HyperImpute", "seeds": (3, 5)}


def r1() -> Readout:
    F = Readout(1, "Average-rank tables with the two HyperImpute fallback runs removed")
    for p in (CODE_ROOT / "experiments" / "r2", CODE_ROOT / "experiments", CODE_ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import r2common  # noqa: F401,I001  must precede numpy: pins BLAS threads, checks the environment
    import pandas as pd
    import ra4_avg_rank as ra4
    from reporting.table_avg_rank_r1 import EXPECTED_METHODS
    from stats.aggregate_grid import load_runs

    src = "results/P2_main_grid/*/metrics_summary.json"
    F.file_set("grid metrics_summary.json", sorted(GRID.glob("*/metrics_summary.json")), cache=True)
    runs = load_runs(GRID)
    F.holds("n_runs", "load_runs reads all 2,565 grid runs", len(runs) == 2565, len(runs))
    sel = ((runs.dataset == R1_DROP["dataset"]) & (runs.mechanism == R1_DROP["mechanism"])
           & (runs.rate == R1_DROP["rate"]) & (runs.method == R1_DROP["method"])
           & runs.seed.isin(R1_DROP["seeds"]))
    F.holds("drop_two", "the filter selects exactly the two fallback runs", int(sel.sum()) == 2, int(sel.sum()))
    runs_b, gone = runs[~sel].copy(), runs[sel]
    F.fact("removed", [{"dataset": r.dataset, "mechanism": r.mechanism, "rate": float(r.rate),
                        "method": r.method, "seed": int(r.seed)} for r in gone.itertuples()],
           src, "dataset, mechanism, rate, method, seed")
    cell = runs_b[(runs_b.dataset == "CDC2022") & (runs_b.mechanism == "MCAR") & (runs_b.rate == 0.3)
                  & (runs_b.method == "HyperImpute")]
    left = sorted(int(s) for s in cell.seed)
    F.holds("three_seeds", "with the two runs removed, the cell is summarized over three seeds",
            left == [1, 2, 8], left)

    t9, d9, t7, d7 = ra4.both_tables(runs)
    u9, e9, u7, e7 = ra4.both_tables(runs_b)
    neg = ra4.NEG
    cols = list(ra4.RANK_COLS) + [neg]

    def shown(c, v):
        """As both table generators print: ranks with two decimals, the negative-R2 share as a percentage."""
        return rf"{100 * v:.0f}\%" if c == neg else f"{v:.2f}"

    cells = []
    for panel, a, b in (("i", t9, u9), ("ii", t7, u7)):
        F.holds(f"methods_{panel}", f"panel ({panel}) has the same methods before and after",
                list(a.index) == list(b.index), [list(a.index), list(b.index)])
        for m in a.index:
            for c in cols:
                va, vb = float(a.loc[m, c]), float(b.loc[m, c])
                cells.append({"panel": panel, "method": m, "column": c, "now": va, "new": vb,
                              "printed_now": shown(c, va), "printed_new": shown(c, vb)})
    F.holds("finite", "every table cell is a number", all(math.isfinite(x["now"]) and math.isfinite(x["new"])
                                                          for x in cells))
    F.tables["cells"] = cells
    n_changed = sum(1 for x in cells if x["printed_now"] != x["printed_new"])
    F.fact("n_cells_printed_changes", n_changed, src, "cells whose printed text changes, both panels")
    largest = {}
    for panel in ("i", "ii"):
        ch = [(abs(Decimal(x["printed_new"]) - Decimal(x["printed_now"])), x) for x in cells
              if x["panel"] == panel and x["column"] != neg]
        mx = max(d for d, _ in ch)
        at = [x for d, x in ch if d == mx]
        largest[panel] = (mx, at)
        F.fact(f"largest_printed_change_{panel}", str(mx), src, f"panel ({panel}): max |printed new - printed now| "
               "over the rank columns", printed=str(mx),
               note=[f"{x['method']}, {x['column']}: {x['printed_now']} to {x['printed_new']}" for x in at])
    mx, at = largest["i"]
    F.expect("largest_change", "largest change in a printed value of the table (panel (i), the main-text table)",
             str(mx), "0.07")
    F.expect("largest_change_cell", "where it occurs", [(x["method"], x["column"], x["printed_now"], x["printed_new"])
                                                         for x in at], [("HyperImpute", "Macro-F1", "3.60", "3.53")])
    F.holds("largest_change_ii", "no printed change in panel (ii) is larger", largest["ii"][0] <= mx,
            str(largest["ii"][0]))
    neg_ch = [x for x in cells if x["panel"] == "i" and x["column"] == neg and x["printed_now"] != x["printed_new"]]
    F.expect("neg_column", "printed changes in the negative-R2 column of panel (i)",
             [(x["method"], x["printed_now"], x["printed_new"]) for x in neg_ch], [("HyperImpute", r"25\%", r"24\%")])

    def groups(t, d, methods):
        x = ra4.exact_table(t, d)
        return {c: [sorted(g) for g in ra4.tie_groups(x[c], [m for m in t.index if m in methods])]
                for c in ra4.RANK_COLS}

    orders = []
    for panel, a, da, b, db, meths in (("i", t9, d9, u9, e9, EXPECTED_METHODS), ("ii", t7, d7, u7, e7, ra4.SEVEN)):
        ga, gb = groups(a, da, meths), groups(b, db, meths)
        for c in ra4.RANK_COLS:
            orders.append({"panel": panel, "column": c, "order_now": ga[c], "order_new": gb[c],
                           "same": ga[c] == gb[c]})
    F.tables["orders"] = orders
    F.holds("orders", "the order of the methods (tied groups from the exact averages) is unchanged in every "
            "rank column of both panels", len(orders) == 2 * len(ra4.RANK_COLS) and all(o["same"] for o in orders),
            [(o["panel"], o["column"]) for o in orders if not o["same"]])

    def negr2(r):
        h = r[r.method == "HyperImpute"]
        x = pd.to_numeric(h.cont_R2, errors="coerce")
        return int((x < 0).sum()), int(x.notna().sum())
    n0, d0 = negr2(runs)
    n1, d1 = negr2(runs_b)
    F.fact("hyperimpute_neg_r2_now", [n0, d0], src, "HyperImpute runs with cont_R2 < 0, of runs with cont_R2",
           printed=pct(n0, d0, 0), rule="half-up, whole percent")
    F.fact("hyperimpute_neg_r2_new", [n1, d1], src, "the same with the two runs removed",
           printed=pct(n1, d1, 0), rule="half-up, whole percent")
    F.expect("n_hyperimpute", "HyperImpute runs in the grid", d0, 285)
    F.expect("neg_now", "share of HyperImpute runs with negative R2, now (percent)", pct(n0, d0, 0), "25")
    F.expect("neg_new", "the same with the two runs removed (percent)", pct(n1, d1, 0), "24")
    F.notes.append("Printed forms of table cells follow the two table generators (Python format, two decimals; "
                   "whole percent for the negative-R2 column); the orders are the tied groups of "
                   "ra4_avg_rank.tie_groups on the exact averages.")
    return F


# ---------------------------------------------------------------- R2
def log_blocks(text: str) -> list:
    """(tag, first line, result line, lines) for every result line of a grid shard log; a block runs from
    the line after the previous result line to the result line itself."""
    lines = text.split("\n")
    out, start = [], 0
    for i, ln in enumerate(lines):
        m = RESULT_LINE.match(ln.strip())
        if m:
            out.append((m.group(2), start + 1, i + 1, lines[start:i + 1]))
            start = i + 1
    return out


def fallback_flags(block_lines: list) -> dict:
    t = "\n".join(block_lines)
    return {"timed_out": WARN_TIMEOUT in t, "failed": WARN_FAILED in t,
            "num_class": "Parameter num_class" in t,
            "partial_fill": "Returning partially imputed result with mean/mode fallback" in t,
            "full_fill": "Returning mean/mode fallback imputation" in t}


def r2() -> Readout:
    F = Readout(2, "Fallback runs of HyperImpute and run times over 600 s in the benchmark grid")
    ms = grid_json(F, "grid metrics_summary.json", "metrics_summary.json")
    rc = grid_json(F, "grid run_config.json", "run_config.json")
    logs = F.file_set("grid shard logs", sorted((GRID / "logs").glob("*.log")))
    F.holds("n_records", "2,565 metrics_summary.json and the same 2,565 run_config.json",
            len(ms) == 2565 and set(ms) == set(rc), [len(ms), len(rc)])
    per_method = Counter(d["method"] for d in ms.values())
    F.holds("per_method", "nine methods with 285 runs each", len(per_method) == 9
            and set(per_method.values()) == {285}, dict(per_method))

    rows, flagged, nopartner, maskdiff = [], [], [], []
    pm = defaultdict(lambda: {"compared": 0, "equal": 0})
    for name in sorted(ms):
        a = ms[name]
        method = a["method"]
        if method == "MeanMode":
            continue
        partner = name.replace(f"_{method}_", "_MeanMode_")
        if partner not in ms:
            nopartner.append(name)
            continue
        b = ms[partner]
        if a.get("mask_md5") != b.get("mask_md5"):
            maskdiff.append(name)
            continue
        ks = metric_keys(a, b)
        eq = bool(ks) and all(same_value(a[k], b[k]) for k in ks)
        pm[method]["compared"] += 1
        pm[method]["equal"] += eq
        rows.append({"run": name, "method": method, "n_metrics": len(ks), "all_equal": eq})
        if eq:
            flagged.append(name)
    src = ["results/P2_main_grid/*/metrics_summary.json"]
    F.tables["per_method"] = dict(sorted(pm.items()))
    F.holds("partners", "every run has a MeanMode partner on the same mask (mask_md5)",
            not nopartner and not maskdiff, {"no_partner": nopartner, "mask_differs": maskdiff})
    F.fact("hyperimpute_compared", pm["HyperImpute"]["compared"], src, "HyperImpute runs compared with MeanMode")
    F.fact("fallback_runs", sorted(flagged), src, "runs whose every cont_*/cat_* metric equals the MeanMode run "
           "of the same name and mask (tolerance 1e-12, two NaNs equal)")
    compared = sum(v["compared"] for v in pm.values())
    others_eq = sum(v["equal"] for k, v in pm.items() if k != "HyperImpute")
    F.fact("compared", compared, src, "grid runs of the eight methods other than MeanMode, each compared with the "
           "MeanMode run of the same name and mask (P9-H0b B1)")
    F.fact("equal_other_than_the_two", others_eq, src, "of those, runs of a method other than HyperImpute that equal "
           "MeanMode")
    F.expect("n_hyperimpute", "HyperImpute runs in the grid", pm["HyperImpute"]["compared"], 285)
    F.expect("two_fallbacks", "HyperImpute runs equal to the mean/mode baseline", sorted(flagged),
             sorted(FALLBACK_RUNS))
    F.expect("n_compared", "grid runs compared with the mean/mode baseline", compared, 2280)
    F.expect("no_other_method", "runs of the other methods equal to the mean/mode baseline", others_eq, 0)
    for t, seed in zip(FALLBACK_RUNS, (3, 5)):
        d = ms[t]
        F.holds(f"cell_{seed}", f"{t}: CDC2022, MCAR, rate 0.3, seed {seed}",
                (d.get("dataset"), d.get("mechanism"), fnum(d.get("rate")), d.get("seed")) == ("CDC2022", "MCAR", 0.3, seed),
                [d.get("dataset"), d.get("mechanism"), d.get("rate"), d.get("seed")])

    # what the shard logs say inside the blocks of the two runs; no other block carries a fallback warning
    flags, n_timeout, n_failed = {}, 0, 0
    for p, b in logs.items():
        text = b.decode("utf-8", "replace")
        n_timeout += text.count(WARN_TIMEOUT)
        n_failed += text.count(WARN_FAILED)
        for tag, first, last, blk in log_blocks(text):
            f = fallback_flags(blk)
            if any(f.values()) or tag in FALLBACK_RUNS:
                flags.setdefault(tag, []).append({"log": f"{rel(p)}:{first}-{last}", **f})
    F.tables["fallback_warnings_in_logs"] = flags
    F.fact("warning_lines", {"timed_out": n_timeout, "failed": n_failed}, "results/P2_main_grid/logs/*.log",
           f"occurrences of '{WARN_TIMEOUT}' and of '{WARN_FAILED}'")
    warned = sorted(t for t, v in flags.items() if any(f["timed_out"] or f["failed"] for f in v))
    F.holds("warned_runs", "the only log blocks with a HyperImpute timeout or failure warning are those of the "
            "two runs", warned == sorted(FALLBACK_RUNS), warned)
    s3, s5 = flags[FALLBACK_RUNS[0]], flags[FALLBACK_RUNS[1]]
    F.holds("seed3_limit", "seed 3 reached the limit: its block has the timeout warning and the partial fill",
            any(f["timed_out"] and f["partial_fill"] for f in s3), s3)
    F.holds("seed5_error", "seed 5 failed inside the library: its block has the failure warning (num_class) and "
            "the mean/mode fill", any(f["failed"] and f["num_class"] and f["full_fill"] for f in s5), s5)

    # the run records do not mark a fallback
    ref = "CDC2022_MCAR_30per_HyperImpute_s1"
    mark = []

    def says(rec):
        return sorted({s for s in string_leaves(rec) if "fallback" in s.lower()})
    for t in FALLBACK_RUNS:
        for kind, rec in (("metrics_summary.json", ms), ("run_config.json", rc)):
            mark.append({"run": t, "record": kind, "same_keys_as_seed_1": key_paths(rec[t]) == key_paths(rec[ref]),
                         "keys_or_text_with_fallback": says(rec[t]), "the_same_in_seed_1": says(rec[ref])})
    F.tables["records_of_the_two_runs"] = mark
    F.holds("not_marked", "the records of the two runs have the same keys as seed 1 of the same cell, and mention a "
            "fallback nowhere seed 1 does not", all(m["same_keys_as_seed_1"]
                                                     and m["keys_or_text_with_fallback"] == m["the_same_in_seed_1"]
                                                     for m in mark), mark)

    # run times
    logged = {}
    for p, b in logs.items():
        for i, ln in enumerate(b.decode("utf-8", "replace").split("\n"), 1):
            m = OK_LINE.match(ln.strip())
            if m:
                logged.setdefault(m.group(3), []).append({"log": f"{rel(p)}:{i}", "seconds": float(m.group(5))})
    hyper = sorted(t for t, d in ms.items() if d["method"] == "HyperImpute")
    over = sorted(((float(ms[t]["runtime_sec"]), t) for t in hyper if float(ms[t]["runtime_sec"]) > 600),
                  reverse=True)
    F.tables["hyperimpute_over_600_s"] = [{"run": t, "runtime_sec": s, "logged": logged.get(t, [])}
                                          for s, t in over]
    further = [(s, t) for s, t in over if t not in FALLBACK_RUNS]
    F.holds("limit_run_in_list", "the seed-3 fallback run is among the runs over 600 s",
            FALLBACK_RUNS[0] in [t for _, t in over], [t for _, t in over])
    F.fact("n_over_600_further", len(further), src, "HyperImpute runs with runtime_sec > 600, the two fallback "
           "runs excluded")
    F.expect("n_further", "further HyperImpute runs longer than 600 s that completed", len(further), 15)
    top_s, top_t = further[0]
    F.fact("longest_further", top_s, src, f"max runtime_sec of those runs ({top_t})", printed=ceil_int(top_s),
           rule="raised to the whole second (ruling H1-13 point 3, H1-14)")
    F.expect("longest", "the longest of them, in whole seconds", ceil_int(top_s), "1692")
    F.notes.append("runtime_sec is the imputation call alone (run_grid.py); the seconds of the [OK] log lines, "
                   "listed for information, include loading and scoring.")
    return F


# ---------------------------------------------------------------- R3
T14_METRICS = ["cont_NRMSE", "cont_MAE", "cont_R2", "cat_Accuracy", "cat_Macro-F1"]
T14_PRETTY = {"cont_NRMSE": "NRMSE", "cont_MAE": "MAE", "cont_R2": "R2", "cat_Accuracy": "Accuracy",
              "cat_Macro-F1": "Macro-F1"}
T14_DROP = {("NHANES", "HyperImpute", 2), ("NHANES", "HyperImpute", 5)}
T14_FALLBACK = {("NHANES", "HyperImpute", "deleaked", 2), ("NHANES", "HyperImpute", "legacy", 5)}


def t14_impact(runs: list) -> dict:
    """aggregate_impact.py: seed mean per (dataset, method, mode); delta_pct = 100 (deleaked - legacy) / |legacy|."""
    cell = {}
    for r in runs:
        cell.setdefault((r["dataset"], r["method"], r["mode"]), []).append(r)
    out = {}
    for ds in sorted({k[0] for k in cell}):
        for m in METHODS8:
            leg, dl = cell.get((ds, m, "legacy")), cell.get((ds, m, "deleaked"))
            if not leg or not dl:
                continue
            rec = {"n_seeds": min(len({r["seed"] for r in leg}), len({r["seed"] for r in dl}))}
            for k in T14_METRICS:
                va = [fnum(r[k]) for r in leg if r[k] not in ("", None)]
                vb = [fnum(r[k]) for r in dl if r[k] not in ("", None)]
                a = statistics.fmean(va) if va else float("nan")
                b = statistics.fmean(vb) if vb else float("nan")
                rec[f"{T14_PRETTY[k]}_legacy"] = a
                rec[f"{T14_PRETTY[k]}_deleaked"] = b
                rec[f"{T14_PRETTY[k]}_delta_pct"] = (100.0 * (b - a) / abs(a)
                                                     if a == a and abs(a) > 1e-12 else float("nan"))
            out[(ds, m)] = rec
    return out


T14_WARN_WORDS = ("timed out", "timeout", "failed", "fallback")
B2_WORDS = ("fallback", "timed out", "timeout", "failed", "returning")   # P9-H0b B2's warning-type words
TIMED_OUT = re.compile(r"timed out after (\d+(?:\.\d+)?)\s*s", re.I)
PATHLIKE = re.compile(r"(?<![\w.])/(?:[\w.\-]+/)+[\w.\-]*")
T14_LOG_NAME = re.compile(r"^([A-Za-z0-9]+)_([A-Za-z0-9]+)_(deleaked|legacy)_s(\d+)\.(?:log|out|err)$")


def t14_log_warnings(texts: dict) -> dict:
    """Timeout or failure warnings in the logs of the de-leak study (ruling H1-39 point 1).

    A warning line is a Python warning ('...Warning: ...') that speaks of a timeout, a failure or a fallback, or
    the HyperImpute wrapper's own 'HyperImpute timed out after' / 'HyperImpute failed' message. Every other line
    with one of P9-H0b B2's words (fallback, timed out, timeout, failed, returning) is listed with its shape
    (paths masked, digits as N) and, for the runner's counter lines, the count after 'failed='."""
    warn, other = {}, []
    for name, text in sorted(texts.items()):
        for i, ln in enumerate(text.split("\n"), 1):
            low = ln.lower()
            if ("warning:" in low and any(w in low for w in T14_WARN_WORDS)) or "hyperimpute timed out after" in low \
                    or "hyperimpute failed" in low:
                m = TIMED_OUT.search(ln)
                warn.setdefault(name, []).append({"line": i, "timed_out_after_s": int(float(m.group(1))) if m else None,
                                                  "fallback": "fallback" in low, "failed": "failed" in low})
            elif any(w in low for w in B2_WORDS):
                fc = re.search(r"failed=(\d+)", ln)
                other.append({"file": name, "line": i, "words": [w for w in B2_WORDS if w in low],
                              "failed_count": int(fc.group(1)) if fc else None,
                              "shape": re.sub(r"\d+", "N", PATHLIKE.sub("<path>", ln.strip()))[:120]})
    return {"warnings": warn, "other": other}


def t14_run_of_log(name: str) -> tuple:
    m = T14_LOG_NAME.match(Path(name).name)
    return (m.group(1), m.group(2), m.group(3), int(m.group(4))) if m else (name, "", "", -1)


def t14_equal(a: dict, b: dict, cols: list) -> bool:
    return bool(cols) and all(same_value(fnum(a[c]), fnum(b[c])) for c in cols)


def t14_max_diff(a: dict, b: dict, cols: list) -> float:
    d = [abs(fnum(a[c]) - fnum(b[c])) for c in cols if math.isfinite(fnum(a[c])) and math.isfinite(fnum(b[c]))]
    return max(d) if d else float("nan")


def r3() -> Readout:
    F = Readout(3, "Effect of the uniform interface in the paired de-leak study (MIMIC and NHANES, MAR 30%)")
    rows = F.csv_rows(T14 / "per_run.csv")
    arch_rows = F.csv_rows(T14 / "impact_table.csv")
    src = ["results/T1.4_deleak/per_run.csv"]
    runs = [r for r in rows if r.get("status", "ok") == "ok"]
    F.fact("n_runs_ok", len(runs), src, "rows with status ok")
    arch = {(r["dataset"], r["method"]): r for r in arch_rows}
    imp = t14_impact(runs)
    md, nk, missing = 0.0, 0, sorted(set(imp) ^ set(arch))
    for k, rec in imp.items():
        if k not in arch:
            continue
        for kk, v in rec.items():
            if kk == "n_seeds":
                continue
            a = fnum(arch[k].get(kk))
            if a == a or v == v:
                nk += 1
                md = max(md, abs(a - v) if (a == a and v == v) else float("inf"))
    F.holds("reproduce", "the seed means and delta_pct (aggregate_impact.py) reproduce impact_table.csv",
            not missing and md <= 1e-12, {"rows": len(imp), "values": nk, "max_abs_diff": md, "unmatched": missing})
    F.holds("design", "two tables, the eight baselines on each", sorted({k[0] for k in imp}) == ["MIMIC", "NHANES"]
            and all(sorted(m for d, m in imp if d == ds) == sorted(METHODS8) for ds in ("MIMIC", "NHANES")),
            sorted(imp))
    seeds = {f"{k[0]}|{k[1]}": v["n_seeds"] for k, v in imp.items()}
    F.tables["n_seeds"] = seeds
    F.expect("seeds", "seeds of KNN and of TabCSDI on the two tables (MIMIC, NHANES)",
             [[seeds[f"{d}|{m}"] for d in ("MIMIC", "NHANES")] for m in ("KNN", "TabCSDI")], [[2, 2], [1, 1]])

    # the two runs that returned a mean/mode fill (ruling H1-39): identified by the study's own logs ...
    F.anchor("time limit of the study", F.lines(T14 / "run_impact_study.py"), '"HyperImpute": {"timeout": 1800}',
             "results/T1.4_deleak/run_impact_study.py", 1)
    logs = F.file_set("results/T1.4_deleak logs (*.log, *.out, *.err, every folder)",
                      [p for p in sorted(T14.rglob("*")) if p.is_file() and p.suffix in (".log", ".out", ".err")])
    lw = t14_log_warnings({rel(p): b.decode("utf-8", "replace") for p, b in logs.items()})
    F.tables["timeout_or_failure_warnings"] = lw["warnings"]
    F.tables["other_lines_with_the_p9h0b_b2_words"] = lw["other"]
    F.fact("n_logs", len(logs), "results/T1.4_deleak/**/*.log|out|err", "log files of the study")
    warned = sorted(lw["warnings"])
    runs_warned = sorted(t14_run_of_log(f) for f in warned)
    F.expect("fallback_runs_from_logs", "the runs whose log carries a timeout or failure warning (any log of the "
             "study, run logs and stage logs)", runs_warned, sorted(T14_FALLBACK))
    F.holds("logs_1800", "each of the two logs carries the warning that HyperImpute timed out after 1,800 s and "
            "returned the mean/mode fallback", all(any(w["timed_out_after_s"] == 1800 and w["fallback"]
                                                       for w in lw["warnings"][f]) for f in warned), lw["warnings"])

    # ... and by their content (P9-H0b receipt lines 16 and 43)
    metric_cols = [c for c in rows[0] if c.startswith(("cont_", "cat_"))]
    by = {}
    for r in runs:
        by.setdefault((r["dataset"], r["method"], r["mode"], int(float(r["seed"]))), []).append(r)
    F.holds("unique", "one row per (table, method, mode, seed)", all(len(v) == 1 for v in by.values()))
    by = {k: v[0] for k, v in by.items()}
    same_mode = sorted(k for k, r in by.items() if k[1] != "MeanMode" and (k[0], "MeanMode", k[2], k[3]) in by
                       and t14_equal(r, by[(k[0], "MeanMode", k[2], k[3])], metric_cols))
    F.fact("equal_to_same_mode_meanmode", same_mode, src, "runs equal to the MeanMode run of the same table, mode "
           "and seed on every cont_*/cat_* column (tolerance 1e-12, two empty cells equal)")
    d2, l5 = ("NHANES", "HyperImpute", "deleaked", 2), ("NHANES", "HyperImpute", "legacy", 5)
    F.holds("d2_content", "de-leaked seed 2 equals the MeanMode run of the same mode and seed, metric for metric",
            t14_equal(by[d2], by[("NHANES", "MeanMode", "deleaked", 2)], metric_cols))
    F.holds("l5_content", "legacy seed 5 equals the MeanMode run of the de-leaked mode and the same seed, metric for "
            "metric (the wrapper fills with the observed mean/mode, which is what de-leaked MeanMode does)",
            t14_equal(by[l5], by[("NHANES", "MeanMode", "deleaked", 5)], metric_cols))
    F.fact("l5_vs_legacy_meanmode_max_abs_diff", t14_max_diff(by[l5], by[("NHANES", "MeanMode", "legacy", 5)],
                                                              metric_cols), src,
           "max |difference| over the cont_*/cat_* columns between legacy seed 5 and the legacy MeanMode run of seed "
           "5 (a fact only, ruling H1-39 point 2)")
    secs = {"|".join(map(str, k)): fnum(by[k]["runtime_sec"]) for k in sorted(T14_FALLBACK)}
    F.fact("fallback_runtime_sec", secs, src, "runtime_sec of the two runs (recorded, not asserted: ruling H1-39 "
           "point 3)")

    d0 = {k: v["NRMSE_delta_pct"] for k, v in imp.items() if v["NRMSE_delta_pct"] == v["NRMSE_delta_pct"]}
    F.tables["nrmse_delta_pct_now"] = {f"{k[0]}|{k[1]}": v for k, v in d0.items()}
    six = {k: v for k, v in d0.items() if k[1] not in ("TabCSDI", "GAIN")}
    F.holds("six", "six of the eight baselines remain without TabCSDI and GAIN", sorted({k[1] for k in six})
            == sorted(m for m in METHODS8 if m not in ("TabCSDI", "GAIN")), sorted({k[1] for k in six}))
    k6 = max(six, key=lambda k: abs(six[k]))
    gain = {k: v for k, v in d0.items() if k[1] == "GAIN"}
    kg = max(gain, key=lambda k: abs(gain[k]))
    key = "NRMSE_delta_pct = 100 (deleaked - legacy) / |legacy| of the seed means"
    F.fact("six_max_abs", abs(six[k6]), src, f"max |{key}| over the six ({k6[0]}, {k6[1]})",
           printed=bound_up(abs(six[k6]), 1), rule="upper bound, one decimal (ruling H1-13)")
    F.fact("gain_max_abs", abs(gain[kg]), src, f"max |{key}| for GAIN ({kg[0]})",
           printed=bound_up(abs(gain[kg]), 1), rule="upper bound, one decimal (ruling H1-13)")
    F.expect("six", "at most ... for six of the eight baselines (percent)", bound_up(abs(six[k6]), 1), "1.8")
    F.expect("six_where", "attained by (appendix C)", list(k6), ["NHANES", "MICE"])
    F.expect("gain", "at most ... for GAIN (percent)", bound_up(abs(gain[kg]), 1), "4.2")
    F.expect("gain_where", "attained on (appendix C)", kg[0], "MIMIC")
    tab = [d0[("MIMIC", "TabCSDI")], d0[("NHANES", "TabCSDI")]]
    F.fact("tabcsdi", tab, src, f"{key}, TabCSDI, MIMIC then NHANES", printed=[rhu(v, 0) for v in tab],
           rule="half-up, whole percent")
    F.expect("tabcsdi_printed", "TabCSDI with one seed (percent)", [rhu(v, 0) for v in tab], ["-38", "-73"])
    F.expect("tabcsdi_seeds", "seeds of TabCSDI in the study", imp[("MIMIC", "TabCSDI")]["n_seeds"], 1)
    F.expect("knn_seeds", "seeds of KNN in the study", imp[("MIMIC", "KNN")]["n_seeds"], 2)

    runs_b = [r for r in runs if (r["dataset"], r["method"], int(float(r["seed"]))) not in T14_DROP]
    imp_b = t14_impact(runs_b)
    db = {k: v["NRMSE_delta_pct"] for k, v in imp_b.items() if v["NRMSE_delta_pct"] == v["NRMSE_delta_pct"]}
    F.tables["nrmse_delta_pct_without_the_two"] = {f"{k[0]}|{k[1]}": v for k, v in db.items()}
    F.tables["n_seeds_without_the_two"] = {f"{k[0]}|{k[1]}": v["n_seeds"] for k, v in imp_b.items()}
    hi_now, hi_new = d0[("NHANES", "HyperImpute")], db[("NHANES", "HyperImpute")]
    F.fact("hyperimpute_nhanes", [hi_now, hi_new], src, f"{key}, NHANES HyperImpute: all runs; seeds 2 and 5 "
           "removed in both modes", printed=[rhu(hi_now, 2), rhu(hi_new, 2)], rule="half-up, two decimals")
    F.expect("hyperimpute_printed", "NHANES HyperImpute, with the two runs and without (percent)",
             [rhu(hi_now, 2), rhu(hi_new, 2)], ["-0.56", "-0.07"])
    return F


# ---------------------------------------------------------------- R4
def r4() -> Readout:
    F = Readout(4, "Downstream units of HyperImpute against the wrapper's mean/mode fill (copy of the P9-H0c check)")
    b = F.read_bytes(C3_SRC)
    for t in C3_TOOLS:
        F.read_bytes(t)
    F.copies[f"{NAMES[4]}_copy_{C3_SRC.name}"] = b
    d = json.loads(b)
    s, st = d["summary"], [r for r in d["rows"] if r.get("kind") == "standin"]
    src = rel(C3_SRC)
    F.notes.append(f"Not recomputed. {src} is copied byte for byte (sha256 {sha(b)}); it was written by "
                   f"{rel(C3_TOOLS[0])} from the per-unit output of {rel(C3_TOOLS[1])} (sha256 of both under "
                   "'inputs').")
    F.holds("validation", "the tool reproduced the archived units before the stand-in comparison",
            s.get("validation_reproduces_archive") is True)
    F.holds("both_blocks", "the stand-in ran the wrapper's fill in both blocks of every unit",
            s.get("all_standin_fallback_ran_in_both_blocks") is True)
    F.holds("units", "ten stand-in units, as the summary says", len(st) == s.get("n_standin_units") == 10, len(st))
    F.holds("all_differ", "no unit equals its stand-in", s.get("n_equal_to_standin") == 0
            and not any(r.get("all_within_tol") for r in st), [r.get("unit") for r in st if r.get("all_within_tol")])
    diffs = [float(r["max_abs_diff"]) for r in st]
    F.holds("range_matches", "the range of the per-unit differences matches the summary",
            min(diffs) == s["min_max_abs_diff_standin"] and max(diffs) == s["max_max_abs_diff_standin"])
    F.fact("n_units", len(st), src, "rows with kind standin")
    F.fact("diff_range", [min(diffs), max(diffs)], src, "min and max of max_abs_diff over the ten units",
           printed=[rhu(min(diffs), 3), rhu(max(diffs), 3)], rule="half-up, three decimals (a range, ruling H1-16)")
    over = sorted(r["unit"] for r in st if float(r["archived_total_wall_sec"]) > 600)
    F.fact("units_over_600_s", {r["unit"]: r["archived_total_wall_sec"] for r in st if r["unit"] in over}, src,
           "units whose stored time of the two blocks together (archived_total_wall_sec) exceeds 600 s "
           "(CrossCheck item 3.1)")
    F.fact("units_imputation_over_600_s", sorted(r["unit"] for r in st if float(r["archived_impute_wall_sec"]) > 600),
           src, "the same on archived_impute_wall_sec, for information")
    F.expect("ten", "units compared", len(st), 10)
    F.expect("range", "difference range", [rhu(min(diffs), 3), rhu(max(diffs), 3)], ["0.022", "0.061"])
    F.expect("over_600", "units whose summed time exceeds 600 s", len(over), 2)
    return F


# ---------------------------------------------------------------- R5
def gain_single_label(text: str) -> dict:
    """GAIN runs of one shard log -> the label counts of their distribution lines (P9-H0b log 96)."""
    per, pend = {}, []
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith(DIST_LINE):
            pend.append(len([x for x in s.split(":", 1)[1].split(",") if x.strip()]))
        m = RESULT_LINE.match(s)
        if m:
            if "_GAIN_" in m.group(2):
                per[m.group(2)] = pend
            pend = []
    return per


def r5() -> Readout:
    F = Readout(5, "GAIN runs whose output on a categorical column collapsed to a single class")
    logs = F.file_set("grid CPU shard logs", sorted((GRID / "logs").glob("cpu_shard_*.log")))
    per = {}
    for b in logs.values():
        per.update(gain_single_label(b.decode("utf-8", "replace")))
    c = defaultdict(lambda: [0, 0])
    for t, v in per.items():
        ds = t.split("_")[0]
        c[ds][0] += 1
        c[ds][1] += any(k == 1 for k in v)
    table = {ds: {"gain_runs": n, "runs_with_a_single_class_line": k} for ds, (n, k) in sorted(c.items())}
    F.tables["per_table"] = table
    F.tables["single_class_runs"] = sorted(t for t, v in per.items() if any(k == 1 for k in v))
    src = ["results/P2_main_grid/logs/cpu_shard_*.log"]
    F.fact("per_table", table, src, "GAIN runs; runs with at least one distribution line listing one class "
           "(the comma-separated entries after the label, counted per categorical column)")
    F.holds("all_gain", "the CPU shard logs hold a result line for all 285 GAIN runs", len(per) == 285, len(per))
    F.expect("nhanes", "GAIN runs on NHANES with a single-class column, of its runs",
             [table["NHANES"]["runs_with_a_single_class_line"], table["NHANES"]["gain_runs"]], [28, 45])
    return F


# ---------------------------------------------------------------- R6
def rounds_walk(obj, hits: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl == "convergence_iterations":
                hits["ci"].append(v)
            elif "converge" in kl or "outer_iter" in kl:
                hits["other"].add(str(k))
            if kl == "warning" and v == "did_not_converge":
                hits["warn"] += 1
            rounds_walk(v, hits)
    elif isinstance(obj, list):
        for v in obj:
            rounds_walk(v, hits)


def r6() -> Readout:
    F = Readout(6, "Runs whose records store the number of outer rounds of SNI")
    per = {}
    for d in ("T1.3_equivalence", "T2.0_gate"):
        paths = [p for p in sorted((R / d).rglob("*.json")) if "data_layer" not in p.parts]
        files = F.file_set(f"results/{d} JSON records", paths)
        n_ci, vals, warn, other, bad = 0, Counter(), 0, set(), []
        for p, b in files.items():
            try:
                obj = json.loads(b)
            except ValueError:
                bad.append(rel(p))
                continue
            hits = {"ci": [], "warn": 0, "other": set()}
            rounds_walk(obj, hits)
            n_ci += bool(hits["ci"])
            vals.update(str(v) for v in hits["ci"])
            warn += hits["warn"]
            other |= hits["other"]
        per[d] = {"json_files": len(files), "files_with_convergence_iterations": n_ci, "values": dict(vals),
                  "did_not_converge_warnings": warn, "other_keys": sorted(other), "unparsed": bad}
    ms = grid_json(F, "grid metrics_summary.json", "metrics_summary.json")
    grid_ci = []
    for t, d in ms.items():
        hits = {"ci": [], "warn": 0, "other": set()}
        rounds_walk(d, hits)
        if hits["ci"] or hits["other"]:
            grid_ci.append(t)
    F.tables["per_experiment"] = per
    F.holds("grid", "no grid record stores the number of rounds", not grid_ci, grid_ci[:10])
    n = [per["T1.3_equivalence"]["files_with_convergence_iterations"], per["T2.0_gate"]["files_with_convergence_iterations"]]
    allv = Counter()
    for v in per.values():
        allv.update(v["values"])
    F.fact("runs_with_rounds", n, [f"results/{d}/**/*.json" for d in per], "records carrying convergence_iterations "
           "(sni/metrics.py augment_summary_with_imputer_stats)")
    F.expect("n_runs", "runs of the two check experiments that store the number of rounds", sum(n), 44)
    F.expect("split", "per experiment (T1.3, T2.0)", n, [20, 24])
    F.expect("all_three", "values of convergence_iterations", dict(allv), {"3": 44})
    F.holds("warnings", "each of them carries the did_not_converge warning (all three rounds ran)",
            sum(v["did_not_converge_warnings"] for v in per.values()) == 44)
    F.notes.append("Scope: every JSON file under results/T1.3_equivalence and results/T2.0_gate (the walk of P9-H0 "
                   "Q5, reports/P9_H0/tools/q5_rounds_scan.py), and the 2,565 grid metrics_summary.json. P9-H0 Q5 "
                   "scanned every JSON file of code_SNI/results and found the key only in these two experiments.")
    return F


# ---------------------------------------------------------------- R7
ENV_KEYS = ["environment.python", "environment.platform", "environment.libraries.numpy",
            "environment.libraries.pandas", "environment.libraries.scipy", "environment.libraries.sklearn",
            "environment.libraries.torch", "environment.libraries.statsmodels", "environment.libraries.xgboost",
            "environment.libraries.shap", "environment.libraries.matplotlib", "environment.device.cuda_version",
            "environment.device.torch_version", "environment.libraries.hyperimpute"]
HOSTLIKE = {"host", "hostname", "nodename", "node_name", "processor", "cpu_model", "cpu_name", "uname", "distro",
            "mem_total", "mem_total_gb", "memory_gb", "ram_gb"}


def r7() -> Readout:
    F = Readout(7, "Commit hash, working-tree flag and environment of the grid run records; the cost-benchmark machine")
    rc = grid_json(F, "grid run_config.json", "run_config.json")
    src = ["results/P2_main_grid/*/run_config.json"]
    F.holds("n", "2,565 run records", len(rc) == 2565, len(rc))
    commits = [dig(d, "environment.code_SNI_git_commit") for d in rc.values()]
    dirty = sum(1 for c in commits if isinstance(c, str) and c.endswith("-dirty"))
    heads = {c[:-6] if c.endswith("-dirty") else c for c in commits if isinstance(c, str)}
    F.holds("hashes", "every record carries a 40-digit commit hash",
            all(isinstance(c, str) for c in commits) and all(re.fullmatch(r"[0-9a-f]{40}", h) for h in heads))
    F.fact("n_commits", len(heads), src, "distinct environment.code_SNI_git_commit, '-dirty' removed")
    F.fact("n_dirty", dirty, src, "records whose commit ends with '-dirty'")
    F.expect("commits", "commits the records span", len(heads), 29)
    F.expect("dirty", "records flagging the working tree as modified", dirty, 2565)
    code = F.lines(CODE_ROOT / "common" / "runconfig.py")
    F.anchor("the commit of the record is the head when it is written", code, "rev-parse", "common/runconfig.py")
    por = F.anchor("the working-tree flag", code, "--porcelain", "common/runconfig.py")
    F.holds("untracked", "the flag comes from git status --porcelain without excluding untracked files",
            not any(("-uno" in code[i - 1] or "untracked-files" in code[i - 1]) for i in por)
            and not any("untracked-files=no" in s or " -uno" in s for s in code), por)

    env = {}
    for k in ENV_KEYS:
        vals = Counter(str(dig(d, k)) for d in rc.values())
        env[k] = dict(vals)
    F.tables["environment_values"] = env
    one = {k: next(iter(v)) for k, v in env.items() if len(v) == 1}
    F.fact("environment_one_value", one, src, "environment fields with one value in all records")
    F.fact("environment_several_values", sorted(k for k, v in env.items() if len(v) != 1), src,
           "environment fields with more than one value (counts under tables.environment_values)")
    F.expect("hyperimpute_version", "the records do not store the version of HyperImpute",
             env["environment.libraries.hyperimpute"], {"unknown": 2565})
    by_m = defaultdict(Counter)
    gpu_names = Counter()
    for d in rc.values():
        m = d.get("method")
        by_m[m]["records"] += 1
        by_m[m]["cuda_available"] += dig(d, "environment.device.cuda_available") is True
        by_m[m]["use_gpu_param_true"] += dig(d, "params.use_gpu") is True
        g = dig(d, "environment.device.gpu_name")
        if g is not None:
            by_m[m]["gpu_name"] += 1
            gpu_names[g] += 1
    F.tables["device_by_method"] = {m: dict(v) for m, v in sorted(by_m.items())}
    used = sorted(m for m, v in by_m.items() if v["cuda_available"] or v["gpu_name"])
    F.expect("gpu_methods", "methods whose records show a visible GPU (cuda_available, gpu_name)", used, ["TabCSDI"])
    F.holds("tabcsdi_all", "every TabCSDI record shows the GPU", by_m["TabCSDI"]["cuda_available"]
            == by_m["TabCSDI"]["gpu_name"] == by_m["TabCSDI"]["records"], dict(by_m["TabCSDI"]))
    F.fact("gpu_name", dict(gpu_names), src, "environment.device.gpu_name (TabCSDI records)")
    F.expect("gpu", "GPU name", list(gpu_names), ["NVIDIA RTX A6000"])
    F.expect("tabcsdi_runs", "runs that used the GPU", by_m["TabCSDI"]["records"], 285)

    cost = F.file_set("cost-benchmark records", sorted(A3.glob("*.json")))
    cenv = defaultdict(Counter)
    for b in cost.values():
        e = json.loads(b).get("environment", {})
        for k in ("cpu_model", "nproc_online", "mem_total_gb"):
            cenv[k][json.dumps(e.get(k))] += 1
    F.tables["cost_benchmark_environment"] = {k: dict(v) for k, v in cenv.items()}
    F.holds("cost_one", "the 14 cost-benchmark records agree on the machine", len(cost) == 14
            and all(len(v) == 1 for v in cenv.values()), {k: dict(v) for k, v in cenv.items()})
    cpu = json.loads(next(iter(cenv["cpu_model"])))
    cores = json.loads(next(iter(cenv["nproc_online"])))
    mem = json.loads(next(iter(cenv["mem_total_gb"])))

    keys = set()
    for d in rc.values():
        keys |= {p.split(".")[-1].replace("[]", "").lower() for p in key_paths(d)}
    host = socket.gethostname().lower()
    seen_host = any(host and host in s.lower() for d in rc.values() for s in string_leaves(d))
    seen_cpu = any("13900" in s for d in rc.values() for s in string_leaves(d))
    F.holds("no_machine", "the grid records store neither the CPU model, the memory nor the host name: no such key, "
            "the CPU model of the cost-benchmark records appears in no value, nor does the name of this machine",
            not (keys & HOSTLIKE) and not seen_host and not seen_cpu,
            {"keys": sorted(keys & HOSTLIKE), "host_name_found": seen_host, "cpu_model_found": seen_cpu})
    csrc = ["results/A3_cost_context/*.json"]
    F.fact("cpu_model", cpu, csrc, "environment.cpu_model")
    F.fact("logical_cores", cores, csrc, "environment.nproc_online")
    F.fact("memory_gb", mem, csrc, "environment.mem_total_gb", printed=rhu(mem, 0), rule="half-up, whole GB")
    F.holds("cpu", "the CPU model is an Intel Core i9-13900K", "Intel" in cpu and "i9-13900K" in cpu, cpu)
    F.expect("cores", "logical cores", cores, 32)
    F.expect("memory", "memory (GB)", rhu(mem, 0), "129")
    return F


# ---------------------------------------------------------------- R8
def count_csv(b: bytes) -> dict:
    """Header width, data rows (csv.reader), physical lines and the row widths; no field is kept."""
    n_nl = b.count(b"\n")
    lines = n_nl + (0 if b.endswith(b"\n") else 1)
    rdr = csv.reader(io.StringIO(b.decode("utf-8"), newline=""))
    width = len(next(rdr))
    widths, n = Counter(), 0
    for row in rdr:
        n += 1
        widths[len(row)] += 1
    return {"columns": width, "rows": n, "physical_lines": lines, "row_widths": dict(widths)}


def r8(cdc_dir: Path) -> Readout:
    F = Readout(8, "The two public CDC2022 source files: digest, rows, columns")
    out = {}
    for name, want in CDC_FILES.items():
        b = F.read_bytes(cdc_dir / name, label=f"<CDC2022 folder>/{name}")
        c = count_csv(b)
        c["sha256"], c["bytes"] = sha(b), len(b)
        out[name] = c
        F.holds(f"digest {name}", f"{name} has the digest the first author computed on the Kaggle download",
                c["sha256"] == want, {"got": c["sha256"], "given": want})
        F.holds(f"rows {name}", f"{name}: csv rows equal physical lines minus the header, every row as wide as "
                "the header", c["rows"] == c["physical_lines"] - 1 and c["row_widths"] == {c["columns"]: c["rows"]},
                {k: c[k] for k in ("rows", "physical_lines", "columns", "row_widths")})
        F.fact(f"{name}", {"rows": c["rows"], "columns": c["columns"], "sha256": c["sha256"]},
               f"<CDC2022 folder>/{name}", "data rows (header excluded), columns of the header, sha256 of the bytes",
               printed={"rows": f"{c['rows']:,}", "columns": str(c["columns"]), "sha256": c["sha256"]})
    F.tables["files"] = out
    F.expect("with_nans", "heart_2022_with_nans.csv rows and columns",
             [out["heart_2022_with_nans.csv"]["rows"], out["heart_2022_with_nans.csv"]["columns"]], [445132, 40])
    F.expect("no_nans", "heart_2022_no_nans.csv rows and columns",
             [out["heart_2022_no_nans.csv"]["rows"], out["heart_2022_no_nans.csv"]["columns"]], [246022, 40])
    F.notes.append("The folder is given by --cdc-dir or CDC2022_RAW_DIR (default: data_CDC2022 next to the "
                   "workspace folder); only digests and counts are kept, no column name and no row.")
    return F


# ---------------------------------------------------------------- R9
PF_LINE = re.compile(r"^\[partner-fallback\] (\S+): (\S+) rejected \((.*)\)\s*$")
OK9 = re.compile(r"^\[ok\] (\S+)\s")
FAIL9 = re.compile(r"^\[FAIL (\S+?)\]")
TAG9 = re.compile(r"^(?P<ds>[A-Za-z0-9]+)_s(?P<seed>\d+)_")


def parse_t4_logs(texts: dict) -> list:
    """Attempts of the injection runs, in log order per file: each attempt is the partner rejections logged for a
    tag, closed by that tag's [ok] or [FAIL ...] line."""
    attempts = []
    for name, text in texts.items():
        pend = {}
        for i, ln in enumerate(text.split("\n"), 1):
            s = ln.strip()
            m = PF_LINE.match(s)
            if m:
                pend.setdefault(m.group(1), []).append({"candidate": m.group(2), "reason": m.group(3),
                                                        "line": f"{name}:{i}"})
                continue
            m = OK9.match(s + " ")
            if m:
                attempts.append({"tag": m.group(1), "outcome": "ok", "line": f"{name}:{i}",
                                 "rejected": pend.pop(m.group(1), [])})
                continue
            m = FAIL9.match(s)
            if m:
                attempts.append({"tag": m.group(1), "outcome": "failed", "line": f"{name}:{i}",
                                 "rejected": pend.pop(m.group(1), [])})
        for tag, rej in pend.items():
            attempts.append({"tag": tag, "outcome": "no result line", "line": rej[-1]["line"], "rejected": rej})
    return attempts


def attribute_retries(attempts: list, stored: dict) -> dict:
    """For each stored run that uses a partner: the rejected candidates of the attempt that produced it.

    The metadata field partner_fallback_rejected, where present, is that attempt's own list. Where it is absent
    (runs older than the field), the logged [ok] attempts of the tag must agree on one list, which is then the
    stored run's; with no logged [ok] attempt the run has no recorded retry. Every logged attempt with rejections
    that did not produce a stored run is listed with the reason."""
    out, superseded = {}, []
    by_tag = defaultdict(list)
    for a in attempts:
        by_tag[a["tag"]].append(a)
    for t, meta in sorted(stored.items()):
        oks = [a for a in by_tag.get(t, []) if a["outcome"] == "ok"]
        names = [tuple(x["candidate"] for x in a["rejected"]) for a in oks]
        if "partner_fallback_rejected" in meta:
            lst = [x.get("partner", x.get("candidate")) if isinstance(x, dict) else x
                   for x in meta["partner_fallback_rejected"]]
            check(not oks or tuple(lst) in names, f"{t}: no logged [ok] attempt has the rejections of its metadata")
            out[t] = {"rejected": lst, "record": "metadata"}
        elif oks:
            check(len(set(names)) == 1, f"{t}: logged attempts disagree and the metadata has no retry field: {names}")
            out[t] = {"rejected": list(names[0]), "record": "log"}
        else:
            out[t] = {"rejected": [], "record": "none (no retry field in the metadata, no logged attempt)"}
        check(meta.get("partner") not in out[t]["rejected"], f"{t}: the stored partner is among the rejected")
    for a in attempts:
        if not a["rejected"]:
            continue
        t = a["tag"]
        names = [x["candidate"] for x in a["rejected"]]
        if t in out and out[t]["record"] == "log" and a["outcome"] == "ok" and names == out[t]["rejected"]:
            continue
        if a["outcome"] != "ok":
            why = "the attempt failed: no admissible partner among the candidates tried"
        elif t not in out:
            why = "no stored run has this tag"
        elif out[t]["record"] == "metadata":
            why = "the stored run's metadata lists other rejections, so it comes from another attempt"
        else:
            why = "not the attempt of the stored run"
        superseded.append({**a, "why_not_stored": why})
    return {"stored": out, "not_stored": superseded}


def r9() -> Readout:
    F = Readout(9, "Partner retries of the stored leakage injections")
    paths = sorted((T4L / "logs").glob("*.log")) + sorted(T4L.glob("conf_worker_*.log"))
    logs = F.file_set("leakage run logs", paths)
    attempts = parse_t4_logs({rel(p): b.decode("utf-8", "replace") for p, b in logs.items()})
    scores = F.file_set("stored injection metadata (runs/*/scores.json)", sorted(T4L.glob("runs/*/scores.json")))
    stored, everything = {}, {}
    for p, b in scores.items():
        d = json.loads(b)
        meta = d.get("meta", d) if isinstance(d, dict) else {}
        everything[p.parent.name] = meta
        if isinstance(meta, dict) and meta.get("partner"):
            stored[p.parent.name] = meta
    res = attribute_retries(attempts, stored)
    logged = {a["tag"] for a in attempts if a["rejected"]}
    F.tables["stored_runs_of_tags_with_a_logged_retry"] = {
        t: {**v, "partner": stored[t].get("partner"), "condition": stored[t].get("condition"),
            "kind": stored[t].get("kind"), "construction_generation": stored[t].get("construction_generation")}
        for t, v in res["stored"].items() if t in logged}
    F.tables["where_the_rejections_of_the_stored_runs_come_from"] = dict(Counter(v["record"]
                                                                                for v in res["stored"].values()))
    F.tables["logged_retries_not_stored"] = res["not_stored"]
    F.fact("n_stored_runs", len(everything), "results/T4_leakage/runs/*/scores.json", "stored runs")
    F.fact("n_stored_partner_runs", len(stored), "results/T4_leakage/runs/*/scores.json", "stored runs with a partner")
    retry = {t: v for t, v in res["stored"].items() if v["rejected"]}
    src = ["results/T4_leakage/logs/*.log", "results/T4_leakage/conf_worker_*.log",
           "results/T4_leakage/runs/*/scores.json"]
    F.fact("stored_runs_with_a_retry", {t: v["rejected"] for t, v in retry.items()}, src,
           "rejected candidates of the attempt that produced each stored run")
    cells = sorted({(TAG9.match(t).group("ds"), int(TAG9.match(t).group("seed")), stored[t].get("condition"))
                    for t in retry})
    kinds = sorted(stored[t].get("kind") for t in retry)
    F.expect("one", "stored injection cells with a logged retry (table, host seed, class)", cells,
             [("MIMIC", 1, "interaction")])
    F.expect("both", "the injection and its null", kinds, ["inj", "null"])
    F.holds("first_refused", "in each, the first candidate was refused and the second accepted",
            all(len(v["rejected"]) == 1 for v in retry.values()), {t: v["rejected"] for t, v in retry.items()})
    F.notes.append("A logged retry belongs to a stored injection only when it is in the attempt that produced the "
                   "stored run (see attribute_retries); the retries listed under 'logged_retries_not_stored' were "
                   "logged in attempts whose results are not the stored ones.")
    return F


# ---------------------------------------------------------------- R10
def md_rows(text: str):
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|") and not set(s) <= set("|-: "):
            yield [c.strip() for c in s[1:-1].split("|")]


def as_int(s: str):
    s = s.replace(",", "")
    return int(s) if re.fullmatch(r"\d+", s) else None


def f13_numbers(text: str) -> dict:
    rows = list(md_rows(text))
    stays = [as_int(r[1]) for r in rows if len(r) == 2 and "`stay_id`" in r[0] and as_int(r[1]) is not None]
    pats = [as_int(r[1]) for r in rows if len(r) == 2 and "`subject_id`" in r[0] and as_int(r[1]) is not None]
    split = [r for r in rows if len(r) == 6 and as_int(r[0]) is not None]
    check(len(stays) == 1 and len(pats) == 1, f"stay and patient rows: {stays}, {pats}")
    return {"stays": stays[0], "patients": pats[0],
            "splits": [{"seed": as_int(r[0]), "train": as_int(r[1]), "test": as_int(r[2]),
                        "patients_both": as_int(r[3]), "test_rows_overlap": as_int(r[4]), "share": r[5]}
                       for r in split]}


def r10() -> Readout:
    F = Readout(10, "Stays and patients of the MIMIC downstream panel (copy of P9-G1 F13)")
    b = F.read_bytes(F13_SRC)
    F.read_bytes(F13_TOOL)
    F.copies[f"{NAMES[10]}_copy_{F13_SRC.name}"] = b
    src = rel(F13_SRC)
    F.notes.append(f"Not recomputed: the counts need the extraction output, a row-level table. {src} (sha256 "
                   f"{sha(b)}) is copied byte for byte; it was written from the output of {rel(F13_TOOL)}. The "
                   "numbers below are taken from its tables by program.")
    n = f13_numbers(b.decode("utf-8"))
    sp = n["splits"]
    F.tables["splits"] = sp
    F.holds("seeds", "five splits, seeds 1, 2, 3, 5, 8", [s["seed"] for s in sp] == SEEDS5, [s["seed"] for s in sp])
    F.holds("rows", "every split has train + test = all stays, and the same test size",
            all(s["train"] + s["test"] == n["stays"] for s in sp) and len({s["test"] for s in sp}) == 1)
    F.holds("same_count", "patients with stays on both sides = test stays of such patients, in every split",
            all(s["patients_both"] == s["test_rows_overlap"] for s in sp))
    F.holds("shares", "the printed shares equal the counts over the test size (four decimals)",
            all(s["share"] == rhu(Decimal(s["test_rows_overlap"]) / Decimal(s["test"]), 4) for s in sp))
    lo = min(sp, key=lambda s: s["test_rows_overlap"])
    hi = max(sp, key=lambda s: s["test_rows_overlap"])
    test = sp[0]["test"]
    F.fact("stays", n["stays"], src, "row of distinct stay_id")
    F.fact("patients", n["patients"], src, "row of distinct subject_id")
    F.fact("test_stays", test, src, "test rows per split")
    F.fact("overlap_range", [lo["test_rows_overlap"], hi["test_rows_overlap"]], src,
           "min and max over the five splits of test stays whose patient also has a training stay")
    F.fact("overlap_share_range", [pct(lo["test_rows_overlap"], test, 1), pct(hi["test_rows_overlap"], test, 1)],
           src, "the same over the test size", printed=[pct(lo["test_rows_overlap"], test, 1),
                                                         pct(hi["test_rows_overlap"], test, 1)],
           rule="half-up, one decimal, from the counts (a range, ruling H1-16)")
    F.expect("stays", "stays", n["stays"], 2849)
    F.expect("patients", "patients", n["patients"], 2800)
    F.expect("splits", "splits", len(sp), 5)
    F.expect("range", "test stays of patients with a training stay", [lo["test_rows_overlap"], hi["test_rows_overlap"]],
             [12, 18])
    F.expect("test", "test stays", test, 570)
    F.expect("share", "the same as a share of the test stays (percent)",
             [pct(lo["test_rows_overlap"], test, 1), pct(hi["test_rows_overlap"], test, 1)], ["2.1", "3.2"])
    return F


# ---------------------------------------------------------------- R11
def _ind(s: str) -> int:
    return len(s) - len(s.lstrip(" "))


def loop_order(ls: list, step_ln: int) -> dict:
    """For the scheduler.step() at step_ln: the enclosing loop; every break/continue/return/raise between the loop
    head and step(); and every break/continue/return/raise after step() inside the same loop, with the loop each
    one leaves (the method of the fact table, reports/P9_H1/H1_33_budget_facts.md section 6)."""
    def enclosing(j, stop=0):
        e = _ind(ls[j])
        m = j
        while m > stop:
            m -= 1
            u = ls[m]
            if not u.strip() or u.strip().startswith("#"):
                continue
            if _ind(u) < e:
                if u.strip().startswith(("for ", "while ")):
                    return m + 1
                e = _ind(u)
        return None

    loop_ln = enclosing(step_ln - 1)
    check(loop_ln is not None, f"no loop encloses line {step_ln}")
    li = _ind(ls[loop_ln - 1])
    end = loop_ln
    while end < len(ls) and (not ls[end].strip() or ls[end].strip().startswith("#") or _ind(ls[end]) > li):
        end += 1

    def exits(a, b):
        out = []
        for j in range(a, b):
            t = ls[j].strip()
            if re.match(r"(break|continue|return|raise)\b", t):
                enc = enclosing(j)
                out.append({"line": j + 1, "text": t[:100], "loop_left": enc,
                            "leaves_epoch_loop": t.startswith(("break", "continue")) and enc == loop_ln,
                            "leaves_function": t.startswith(("return", "raise"))})
        return out
    return {"loop_line": loop_ln, "loop_text": ls[loop_ln - 1].strip(), "loop_end_line": end, "step_line": step_ln,
            "before_step": exits(loop_ln, step_ln - 1), "after_step": exits(step_ln, end)}


LOOPS = [  # label, file, revision (None: working tree), which scheduler.step() of the file (0-based), loop line,
    #         step line, the breaks after step() that leave the epoch loop (H1_33_budget_facts.md section 6)
    ("TabCSDI, current", "baselines/TabCSDI_v1.py", None, 0, 438, 484, [495]),
    ("SNI continuous, current", "sni/imputer.py", None, 0, 864, 954, [964]),
    ("SNI categorical, current", "sni/imputer.py", None, 1, 1166, 1233, [1243, 1247]),
    ("TabCSDI, commit 7867006", "baselines/TabCSDI_v1.py", "7867006", 0, 438, 484, [495]),
    ("SNI continuous, commit 7867006", "sni/imputer.py", "7867006", 0, 847, 937, [947]),
    ("SNI categorical, commit 7867006", "sni/imputer.py", "7867006", 1, 1149, 1216, [1226, 1230]),
]


def walk_leaves(x, path: str, out: list) -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            walk_leaves(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(x, list):
        for v in x[:200]:
            walk_leaves(v, f"{path}[]", out)
    else:
        out.append((path, x))


def method_of(relpath: str, leaves: list):
    for k, v in leaves:
        if k.split(".")[-1] in ("method", "method_name", "imputer") and isinstance(v, str):
            return v
    for m in ("TabCSDI", "SNI"):
        if re.search(rf"(^|[_/]){m}([_/.]|$)", relpath, re.I):
            return m
    return None


def _numeric_over(v, limit: float) -> bool:
    if is_num(v):
        return float(v) > limit
    return isinstance(v, str) and re.match(r"^-?\d+(\.\d+)?$", v) is not None and float(v) > limit


def tree_files(root: Path, prune: list) -> list:
    """Every file under root, sorted as Path objects sort. The directories in prune are not entered: they are
    neither listed nor opened. Symbolic links to directories are not followed (as with Path.rglob)."""
    prune = {Path(s).resolve() for s in prune}
    out = []
    for dp, dn, fn in os.walk(root):
        d = Path(dp)
        dn[:] = [x for x in dn if (d / x).resolve() not in prune]
        out.extend(d / f for f in fn)
    return sorted(out)


def epoch_scan(root: Path, skip: list, F: Readout = None, noread: list = None) -> dict:
    """The fact-table (e) method (ruling H1-37 point 3): every JSON file under root (leaves whose key matches
    epoch|patience|multiplier, numeric values; method from a method leaf or from the path) and every CSV file
    (header first; only files with such a column are read, the method column with them). Names of row tables and
    mask files (ROWLIKE) are skipped unread. The directories in skip and in noread (default NOREAD_DIRS) are
    not entered (ruling H1-40). Returns the files where SNI, or an unknown method, has an epoch cap
    (epochs_cap, epochs, epochs_configured) above 200."""
    noread = NOREAD_DIRS if noread is None else noread
    res = {"json_files": 0, "json_unparsed": [], "csv_headers_read": 0, "csv_files_read": {}, "skipped_by_name": 0,
           "json_keys": Counter(), "csv_columns": {}, "beyond_200": []}
    agg = []
    for p in tree_files(root, list(skip) + list(noread)):
        if not p.is_file() or p.suffix not in (".json", ".csv"):
            continue
        rp = rel(p) if F is not None else p.relative_to(root).as_posix()
        if ROWLIKE.search(p.name):
            res["skipped_by_name"] += 1
            continue
        if p.suffix == ".json":
            b = p.read_bytes()
            agg.append(f"{sha(b)}  {rp}\n")
            res["json_files"] += 1
            try:
                d = json.loads(b.decode("utf-8", "replace"))
            except ValueError:
                res["json_unparsed"].append(rp)
                continue
            leaves = []
            walk_leaves(d, "", leaves)
            ep = [(k, v) for k, v in leaves if EPK.search(k.split(".")[-1]) and is_num(v)]
            if not ep:
                continue
            m = method_of(rp, leaves) or "unknown"
            for k, v in ep:
                last = k.split(".")[-1]
                res["json_keys"][f"{m}|{last}"] += 1
                if last in CAPS and m in ("SNI", "unknown") and float(v) > 200:
                    res["beyond_200"].append({"file": rp, "method": m, "key": k, "value": v})
        else:
            res["csv_headers_read"] += 1
            try:
                with open(p, newline="", errors="replace") as fh:
                    head = next(csv.reader(fh))
            except (StopIteration, csv.Error, UnicodeError):
                continue
            ecols = [c for c in head if EPK.search(c)]
            if not ecols:
                continue
            b = p.read_bytes()
            res["csv_files_read"][rp] = sha(b)
            vals = defaultdict(Counter)
            for r in csv.DictReader(io.StringIO(b.decode("utf-8", "replace"), newline="")):
                mm = r.get("method") or method_of(rp, []) or "unknown"
                for c in ecols:
                    vals[(mm, c)][r.get(c)] += 1
            res["csv_columns"][rp] = {f"{a}|{c}": dict(v) for (a, c), v in vals.items()}
            for (mm, c), v in vals.items():
                hi = [x for x in v if c in CAPS and mm in ("SNI", "unknown") and _numeric_over(x, 200)]
                if hi:
                    res["beyond_200"].append({"file": rp, "method": mm, "column": c, "values": sorted(hi)})
    res["json_keys"] = dict(res["json_keys"])
    res["json_aggregate_sha256"] = sha("".join(sorted(agg)).encode("utf-8"))
    return res


ACC_EXIT = "if epoch > self.cfg.min_epochs and acc > 0.98:"


def sni_exits(ls: list) -> dict:
    """Epoch loops of an sni/imputer.py text and the exits of its categorical loop (ruling H1-41 point 2)."""
    loops = [i + 1 for i, s in enumerate(ls) if re.search(r"\bfor\s+epoch\s+in\b", s)]
    ranged = [i + 1 for i, s in enumerate(ls) if s.strip() == "for epoch in range(self.cfg.epochs):"]
    steps = [i + 1 for i, s in enumerate(ls) if "scheduler.step()" in s]
    cat = loop_order(ls, steps[1]) if len(steps) == 2 else None
    return {"epoch_loops": loops, "range_cfg_epochs": ranged,
            "categorical_loop": cat["loop_line"] if cat else None,
            "categorical_breaks": [x["line"] for x in cat["after_step"] if x["leaves_epoch_loop"]] if cat else [],
            "accuracy_exit": [i + 1 for i, s in enumerate(ls) if s.strip() == ACC_EXIT],
            "patience_exits": [i + 1 for i, s in enumerate(ls) if "patience_counter >= self.cfg.early_stopping_patience" in s],
            "cfg_epochs_assignments": [i + 1 for i, s in enumerate(ls) if re.search(r"cfg\.epochs\s*=(?!=)", s)]}


def sni_exit_ok(e: dict) -> bool:
    """Two epoch loops, both range(self.cfg.epochs); cfg.epochs never reassigned; one accuracy exit, whose next line
    is a break that leaves the categorical (second) epoch loop."""
    return (len(e["epoch_loops"]) == 2 and e["range_cfg_epochs"] == e["epoch_loops"] and not e["cfg_epochs_assignments"]
            and e["categorical_loop"] == e["epoch_loops"][1] and len(e["accuracy_exit"]) == 1
            and e["accuracy_exit"][0] + 1 in e["categorical_breaks"])


def recompute_code_basis(F: Readout) -> None:
    """Rulings H1-40 point 3 and H1-41: for the folder the epoch-key scan leaves out, SNI's epochs are taken from
    the code that wrote it, read from git; the folder itself is not opened."""
    import yaml
    rv = RECOMPUTE_REV
    r = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", f"{rv}^{{commit}}"], capture_output=True, text=True)
    check(r.returncode == 0, f"git rev-parse {rv} failed")
    rv_full = r.stdout.strip()
    RS, LK, IM, TP = ("experiments/t42_noOracle_recompute.py", "experiments/t42_leakage.py", "sni/imputer.py",
                      "configs/training_protocol.yaml")
    at = f" at commit {rv}"
    rs, lk, im = (F.lines(git_rev=rv, git_path=p) for p in (RS, LK, IM))
    tp = yaml.safe_load("\n".join(F.lines(git_rev=rv, git_path=TP)))

    # the recompute script: where it writes, and its one training call
    out_l = F.anchor("recompute: every write goes under leakage_noOracle", rs,
                     'OUT = CODE_ROOT / "results" / "T6_symmetry" / "leakage_noOracle"', RS + at, 1)
    call_l = F.anchor("recompute: the training call", rs, "w = run_case(tag, ds, seed, kind, cls, rho,", RS + at, 1)
    kw_l = F.anchor("recompute: the call writes under OUT and emits both signals", rs,
                    "out_root=_contained(OUT), both_signals=True)", RS + at, 1)
    F.holds("recompute_call", "the recompute script trains only through that call (its next line passes out_root and "
            "both_signals) and sets no epoch count of its own",
            kw_l == [call_l[0] + 1] and sum("run_case(" in s for s in rs) == 1 and not any("epoch" in s for s in rs),
            {"call": call_l, "keywords": kw_l})

    # run_case in t42_leakage.py: the SNI epoch count and the patience
    def_l = F.anchor("run_case: the function", lk, "def run_case(", LK + at, 1)
    pf_l = F.anchor("run_case: reads the protocol file", lk, '(CODE_ROOT / "configs" / "training_protocol.yaml"',
                    LK + at, 1)
    ep_l = F.anchor("run_case: the SNI epoch count is protocol.epochs.SNI", lk,
                    'imp.cfg.epochs = int(proto["epochs"]["SNI"])', LK + at, 1)
    pa_l = F.anchor("run_case: the patience is the epoch count plus one", lk,
                    "imp.cfg.early_stopping_patience = imp.cfg.epochs + 1", LK + at, 1)
    tr_l = F.anchor("run_case: the imputer trains after both are set", lk,
                    "X_final = imp.impute(X_missing=missing_i, X_complete=None, mask_df=mask_i)", LK + at, 1)
    nxt = [i + 1 for i, s in enumerate(lk) if s.startswith("def ") and i + 1 > def_l[0]]
    end = nxt[0] if nxt else len(lk) + 1
    F.holds("run_case_order", "inside run_case: the protocol file is read, then the epoch count, then the patience "
            "(next line), then the training call",
            def_l[0] < pf_l[0] < ep_l[0] < tr_l[0] < end and pa_l == [ep_l[0] + 1],
            {"def": def_l, "protocol": pf_l, "epochs": ep_l, "patience": pa_l, "train": tr_l, "next_def": end})
    assigns = [i + 1 for i, s in enumerate(lk) if re.search(r"epochs\s*=(?!=)", s)]
    F.holds("run_case_one_assignment", "t42_leakage.py assigns an epoch count at that line only", assigns == ep_l, assigns)
    cap = tp["protocol"]["epochs"]["SNI"]
    F.expect("recompute_cap", "SNI epoch cap of the recompute (configs/training_protocol.yaml protocol.epochs.SNI at "
             f"commit {rv})", cap, 200)

    # sni/imputer.py at that commit: the loops and the accuracy exit
    e = sni_exits(im)
    F.holds("recompute_loops", "sni/imputer.py at commit 7dd2cbe: two epoch loops, both range(self.cfg.epochs); "
            "cfg.epochs never reassigned; the categorical loop has an exit on accuracy above 0.98 after min_epochs, "
            "a break that leaves the epoch loop", sni_exit_ok(e), e)
    mind = [s.split("#")[0].strip() for s in im if s.strip().startswith("min_epochs:")]
    F.fact("recompute_epochs", {"cap": cap, "patience": "cap + 1", "epoch_loops": "range(self.cfg.epochs)"},
           [f"git show {rv}:{p}" for p in (RS, LK, TP, IM)], "the lines in tables.excluded_folder",
           note=("The recompute trains SNI through run_case with the epoch cap of the protocol file (200) and the "
                 "patience set to the cap plus one, so the loss-based early stop cannot fire within 200 epochs. "
                 f"The categorical heads' loop keeps one more exit (sni/imputer.py line {e['accuracy_exit'][0]}: "
                 f"'{ACC_EXIT}', {mind[0] if mind else 'min_epochs not found'}), so a categorical head may end "
                 "before epoch 200; no loop runs past the cap. The SNI runs of the main grid have the same exit "
                 "(tables.excluded_folder.grid_commits)."))

    # the main grid's SNI runs: the same exit in the sni/imputer.py of every commit their records name
    rcs = F.file_set("grid run_config.json of the SNI runs", sorted(GRID.glob("*_SNI_s*/run_config.json")), cache=True)
    commits = Counter()
    for b in rcs.values():
        c = dig(json.loads(b), "environment.code_SNI_git_commit")
        commits[c[:-6] if isinstance(c, str) and c.endswith("-dirty") else c] += 1
    grid_rows = []
    for c in sorted(commits, key=str):
        g = subprocess.run(["git", "-C", str(CODE_ROOT), "show", f"{c}:{IM}"], capture_output=True)
        row = {"commit": c, "sni_records": commits[c], "in_repository": g.returncode == 0}
        if g.returncode == 0:
            F.inputs[f"git show {c}:{IM}"] = sha(g.stdout)
            row.update(sni_exits(g.stdout.decode("utf-8", "replace").splitlines()))
            row["same_exit"] = sni_exit_ok(row)
        grid_rows.append(row)
    F.holds("grid_sni_records", "285 SNI run records in the grid", len(rcs) == 285, len(rcs))
    F.holds("grid_same_exit", "the sni/imputer.py of every commit the SNI grid records name has the same loops and "
            "the same accuracy exit (the records flag a modified working tree, R7; this is the committed file)",
            all(x.get("same_exit") for x in grid_rows), [(x["commit"], x.get("same_exit")) for x in grid_rows])

    # where the folder name is recorded (ruling H1-41 point 3)
    fold = NOREAD_DIRS[0].relative_to(CODE_ROOT).as_posix()
    doc = F.lines(git_rev="r2-words", git_path="docs/T42_leakage_rules.md")
    arch = F.anchor("rules: the five completed cases are archived in the folder", doc,
                    "The five completed cases are archived at", "docs/T42_leakage_rules.md at tag r2-words", 1)
    name = F.anchor("rules: the folder name", doc, f"`{fold}/`, marked", "docs/T42_leakage_rules.md at tag r2-words", 1)
    lg = subprocess.run(["git", "-C", str(CODE_ROOT), "log", "--reverse", "--format=%H %ad", "--date=iso", "-S",
                         NOREAD_DIRS[0].name, "--", "docs/T42_leakage_rules.md"], capture_output=True, text=True)
    check(lg.returncode == 0 and lg.stdout.strip(), "git log -S of the folder name failed")
    first = lg.stdout.splitlines()[0]
    F.holds("name_after_name", "the rules file names the folder on the line after the one on the archived cases",
            name == [arch[0] + 1], {"archived": arch, "name": name})
    F.fact("folder_correspondence", {"script_output": "results/T6_symmetry/leakage_noOracle/",
                                     "folder": fold + "/",
                                     "rules_lines": [arch[0], name[0]], "rules_commit": first},
           [f"git show {rv}:{RS}", "git show r2-words:docs/T42_leakage_rules.md",
            "git log -S <folder name> -- docs/T42_leakage_rules.md"],
           f"{RS} line {out_l[0]}; docs/T42_leakage_rules.md lines {arch[0]}-{name[0]}; the first commit adding the name",
           note=("The script wrote under leakage_noOracle; the rules file, in the commit that records the stop of the "
                 "recompute, says that its five completed cases are archived in the folder. The change of name is "
                 "not recorded in these sources: the correspondence is inferred from the names and the commits "
                 "(ruling H1-41 point 3)."))
    F.tables["excluded_folder"] = {
        "folder": fold + "/", "listed_or_opened": False,
        "written_by": f"{RS} at {rv_full}",
        "lines": {"output folder": [RS, out_l], "training call": [RS, call_l + kw_l],
                  "epoch count": [LK, ep_l], "patience": [LK, pa_l], "protocol cap": [TP, "protocol.epochs.SNI"],
                  "epoch loops": [IM, e["epoch_loops"]], "accuracy exit": [IM, e["accuracy_exit"]],
                  "patience exits": [IM, e["patience_exits"]]},
        "grid_commits": grid_rows}


def r11() -> Readout:
    F = Readout(11, "Stopping rule and epoch budget: the side-by-side runs, the scan, the panel")
    PROBE, KNEE = T2B / "epoch_probe_TabCSDI.csv", T2B / "knee_scan.csv"
    P12, P24, PANEL = T2D / "protocol_12pairs.csv", T2D / "protocol_pairs.csv", T2E / "panel_TabCSDI.csv"
    probe, knee, p12, p24, panel = (F.csv_rows(p) for p in (PROBE, KNEE, P12, P24, PANEL))
    sp, sk, s12, s24, spn = (rel(p) for p in (PROBE, KNEE, P12, P24, PANEL))

    # ---- probe: the side-by-side TabCSDI runs
    pr = {(r["dataset"], int(r["seed"]), int(r["epochs_cap"]), r["early_stop_disabled"] == "True"): r for r in probe}
    F.holds("probe_rows", "16 probe rows, all TabCSDI, one per (table, seed, cap, rule)",
            len(pr) == len(probe) == 16 and {r["method"] for r in probe} == {"TabCSDI"}, len(probe))
    F.holds("probe_full", "full runs (rule disabled) record cap + 1 steps", all(int(r["epochs_run"]) == k[2] + 1
                                                                            for k, r in pr.items() if k[3]))
    dsp, sdp, cpp = sorted({k[0] for k in pr}), sorted({k[1] for k in pr}), sorted({k[2] for k in pr})
    F.expect("probe_design", "tables, seeds and caps of the side-by-side runs", [dsp, sdp, cpp],
             [["Concrete", "NHANES"], [1, 2], [200, 800]])
    pairs = [(ds, sd, cap, float(pr[(ds, sd, cap, True)]["cont_R2"]) > float(pr[(ds, sd, cap, False)]["cont_R2"]))
             for ds in dsp for sd in sdp for cap in cpp]
    F.expect("eight", "pairs in which disabling the rule raised TabCSDI's R2, of the pairs",
             [sum(p[3] for p in pairs), len(pairs)], [8, 8])
    F.expect("four", "the same at cap 200 (main text: all four)", [sum(p[3] for p in pairs if p[2] == 200),
                                                                   sum(1 for p in pairs if p[2] == 200)], [4, 4])
    n1 = {(k[2], k[3]): r for k, r in pr.items() if k[0] == "NHANES" and k[1] == 1}
    F.expect("stop_135", "cap 200, rule on, NHANES seed 1: epochs trained (steps - 1)",
             int(n1[(200, False)]["epochs_run"]) - 1, 135)
    F.expect("stop_51", "cap 800, rule on, NHANES seed 1: epochs trained (steps - 1)",
             int(n1[(800, False)]["epochs_run"]) - 1, 51)
    points = {1: [(51, "-12.94", 2), (135, "-1.76", 2), (200, "-0.76", 2), (800, "+0.370", 3)],
              2: [(83, "-4.71", 2), (124, "-9.98", 2), (200, "-0.14", 2), (800, "+0.345", 3)]}
    for sd, pts in points.items():
        rr = sorted((int(r["epochs_run"]) - 1, float(r["cont_R2"]), r["early_stop_disabled"])
                    for k, r in pr.items() if k[0] == "NHANES" and k[1] == sd)
        F.expect(f"epochs_s{sd}", f"NHANES seed {sd}: epochs trained, in order", [e for e, _, _ in rr],
                 [e for e, _, _ in pts])
        for (e, v, es), (_, s, nd) in zip(rr, pts):
            F.expect_num(f"r2_s{sd}_{e}", f"NHANES seed {sd}, R2 after {e} epochs", v, s, nd, sp,
                         f"cont_R2 (epochs_run {e + 1}, early_stop_disabled {es})")
        if sd == 1:
            F.holds("rises_s1", "seed 1: R2 rises with the epochs trained", all(rr[i][1] < rr[i + 1][1] for i in range(3)))
        else:
            es2 = [(e, v) for e, v, es in rr if es == "False"]
            F.holds("s2_order", "seed 2: the two early-stopped runs do not follow that order (more epochs, lower R2)",
                    es2[0][0] < es2[1][0] and es2[0][1] > es2[1][1], es2)
            F.holds("s2_full", "seed 2: the two full runs are 200 and 800", [e for e, v, es in rr if es == "True"]
                    == [200, 800])

    # ---- SNI: 12 pairs and their 24 arms
    d12 = [float(r["delta"]) for r in p12]
    F.expect("twelve", "pairs in which disabling the rule lowered SNI's R2, of the pairs",
             [sum(d < 0 for d in d12), len(p12)], [9, 12])
    F.expect("tables4", "tables of the 12 pairs", len({r["dataset"] for r in p12}), 4)
    F.expect("seeds123", "seeds of the 12 pairs", sorted({int(r["seed"]) for r in p12}), [1, 2, 3])
    F.expect_num("mean_delta", "mean delta R2 of the 12 pairs", statistics.fmean(d12), "-0.0219", 4, s12, "mean of delta")
    arms = {(r["dataset"], str(r["seed"]), r["early_stopping_disabled"] in ("True", "true", "1")): r for r in p24}
    tie = [bool(arms.get((r["dataset"], r["seed"], False)) and arms.get((r["dataset"], r["seed"], True))
                and abs(float(arms[(r["dataset"], r["seed"], False)]["cont_R2"]) - float(r["early_stop_R2"])) < 1e-9
                and abs(float(arms[(r["dataset"], r["seed"], True)]["cont_R2"]) - float(r["forced200_R2"])) < 1e-9)
           for r in p12]
    F.holds("arms", "the 12 pairs are the 24 arms of protocol_pairs.csv", len(p24) == 24 and all(tie), len(p24))
    F.expect("cuda", "arms run on the GPU (device cuda), of 24", sum(r["device"] == "cuda" for r in p24), 24)
    import yaml
    tp = yaml.safe_load("\n".join(F.lines(git_rev="r2-words", git_path="configs/training_protocol.yaml")))
    F.expect("cap200", "epoch cap of both arms (training_protocol.yaml protocol.epochs.SNI at tag r2-words)",
             tp["protocol"]["epochs"]["SNI"], 200)
    dp = F.lines(CODE_ROOT / "tests" / "device_placement.py")
    F.anchor("12 pairs: both arms take the SNI epochs of the protocol", dp, 'epochs = int(proto["epochs"]["SNI"])',
             "tests/device_placement.py", 1)
    F.anchor("12 pairs: MAR 30% mask", dp, "_MAR_30per_mask.npy", "tests/device_placement.py", 1)

    # ---- the scan
    kn = {(r["method"], r["dataset"], int(r["epochs_cap"])): r for r in knee}
    F.holds("scan_rows", "18 scan rows, one per (method, table, cap)", len(kn) == len(knee) == 18, len(knee))
    F.expect("scan_seed", "seeds of the scan", sorted({r["seed"] for r in knee}), ["1"])
    F.expect("scan_caps", "caps of the scan", sorted({int(r["epochs_cap"]) for r in knee}), [200, 400, 800])
    F.expect("scan_rule", "rule in the scan (early_stop_disabled)", sorted({r["early_stop_disabled"] for r in knee}),
             ["True"])
    F.holds("scan_steps", "every scan run trained its cap: TabCSDI epochs_run and SNI epochs_per_model are cap + 1",
            all((int(r["epochs_run"]) if m == "TabCSDI" else float(r["epochs_per_model"])) == cap + 1
                for (m, ds, cap), r in kn.items()))
    k3 = ["NHANES", "Concrete", "AutoMPG"]
    F.expect("scan_tables", "tables of the scan", sorted({k[1] for k in kn}), sorted(k3))
    scan = {("TabCSDI", "NHANES"): ("-0.7633", "0.3704"), ("TabCSDI", "Concrete"): ("0.3792", "0.4356"),
            ("TabCSDI", "AutoMPG"): ("0.6802", "0.7002"), ("SNI", "NHANES"): ("0.3484", "0.3440"),
            ("SNI", "Concrete"): ("-0.1439", "-0.0880"), ("SNI", "AutoMPG"): ("0.6911", "0.6951")}
    for (m, d), (a, b) in scan.items():
        F.expect_num(f"scan_{m}_{d}_200", f"scan, {m} on {d} at 200 epochs", float(kn[(m, d, 200)]["cont_R2"]), a, 4,
                     sk, "cont_R2")
        F.expect_num(f"scan_{m}_{d}_800", f"scan, {m} on {d} at 800 epochs", float(kn[(m, d, 800)]["cont_R2"]), b, 4,
                     sk, "cont_R2")
    F.expect_num("scan_SNI_Concrete_400", "scan, SNI on Concrete at 400 epochs",
                 float(kn[("SNI", "Concrete", 400)]["cont_R2"]), "-0.1811", 4, sk, "cont_R2")
    seq = {(m, d): [float(kn[(m, d, c)]["cont_R2"]) for c in (200, 400, 800)] for m in ("TabCSDI", "SNI") for d in k3}
    F.tables["scan_r2"] = {f"{m}|{d}": v for (m, d), v in seq.items()}

    def mono(v):
        return all(v[i] < v[i + 1] for i in range(2)) or all(v[i] > v[i + 1] for i in range(2))
    F.holds("tab_rises", "TabCSDI rises step by step on all three tables",
            all(seq[("TabCSDI", d)][0] < seq[("TabCSDI", d)][1] < seq[("TabCSDI", d)][2] for d in k3))
    F.holds("tab_above", "at 800 epochs TabCSDI is above SNI on all three tables",
            all(seq[("TabCSDI", d)][2] > seq[("SNI", d)][2] for d in k3))
    F.holds("sni_concrete", "SNI is not monotone on Concrete", not mono(seq[("SNI", "Concrete")]))
    F.holds("sni_mono", "SNI is monotone on NHANES and AutoMPG", mono(seq[("SNI", "NHANES")]) and mono(seq[("SNI", "AutoMPG")]))
    prb = F.lines(CODE_ROOT / "tests" / "tabcsdi_epoch_probe.py")
    bs = F.lines(CODE_ROOT / "tests" / "budget_sensitivity.py")
    F.anchor("probe(): SNI and TabCSDI both ask for the GPU", prb, "use_gpu=True", "tests/tabcsdi_epoch_probe.py", 2)
    F.anchor("scan: every run goes through probe()", bs, "r = probe(", "tests/budget_sensitivity.py", 1)
    F.anchor("scan: rule disabled", bs, "disable_early_stop=True", "tests/budget_sensitivity.py", 1)
    F.anchor("probe(): MAR 30% mask", prb, 'stem = f"{dataset}_MAR_30per"', "tests/tabcsdi_epoch_probe.py", 1)
    F.anchor("TabCSDI falls back to the CPU without CUDA", F.lines(CODE_ROOT / "baselines" / "TabCSDI_v1.py"),
             "self.use_gpu = use_gpu and torch.cuda.is_available()", "baselines/TabCSDI_v1.py", 1)

    # ---- panel at 800 epochs against the grid at 200
    pan = {(r["dataset"], int(r["seed"])): r for r in panel}
    F.holds("panel_rows", "35 panel rows, TabCSDI, 800 epochs", len(pan) == len(panel) == 35
            and {r["method"] for r in panel} == {"TabCSDI"} and {r["epochs"] for r in panel} == {"800"}, len(panel))
    bp = F.lines(CODE_ROOT / "experiments" / "budget_panel.py")
    F.anchor("panel: MAR 30% mask", bp, "_MAR_30per_mask.npy", "experiments/budget_panel.py", 1)
    gpaths = [GRID / f"{t}_MAR_30per_{m}_s{sd}" / f for m in ("TabCSDI", "SNI") for t in TABLES7 for sd in SEEDS5
              for f in ("metrics_summary.json", "run_config.json")]
    gf = F.file_set("grid records, TabCSDI and SNI, MAR 30% (140 files)", gpaths, cache=True)
    grid = {}
    for m in ("TabCSDI", "SNI"):
        for t in TABLES7:
            for sd in SEEDS5:
                d = GRID / f"{t}_MAR_30per_{m}_s{sd}"
                ms = json.loads(gf[d / "metrics_summary.json"])
                rc = json.loads(gf[d / "run_config.json"])
                check(ms["method"] == m and ms["dataset"] == t and ms["mechanism"] == "MAR"
                      and abs(float(ms["rate"]) - 0.3) < 1e-12 and ms["seed"] == sd, f"grid record {d.name}")
                grid[(m, t, sd)] = {"R2": ms["cont_R2"], "gpu": dig(rc, "params.use_gpu"),
                                    "n_rows": dig(rc, "inputs.n_rows")}
    F.holds("grid_cells", "all 140 grid records are MAR at rate 0.3, of the method, table and seed in their name", True)
    F.expect("sni_cpu", "SNI MAR 30% grid runs with use_gpu false (the benchmark runs SNI on the CPU), of 35",
             sum(g["gpu"] is False for (m, t, sd), g in grid.items() if m == "SNI"), 35)
    six = [t for t in TABLES7 if t != "CDC2022"]
    same = [(t, sd, float(pan[(t, sd)]["cont_R2"]) > grid[("TabCSDI", t, sd)]["R2"]) for t in six for sd in SEEDS5]
    F.tables["panel_vs_grid"] = [{"table": t, "seed": sd, "panel_800_above_grid_200": s} for t, sd, s in same]
    F.expect("p27", "same-seed pairs on six tables where 800 epochs scored above the grid's 200, of the pairs",
             [sum(s for _, _, s in same), len(same)], [27, 30])
    F.expect("six_tables", "tables compared", len(six), 6)
    F.expect("five_seeds", "seeds", len(SEEDS5), 5)
    rows_cmp = {t: [sorted({int(pan[(t, sd)]["n_rows"]) for sd in SEEDS5}),
                    sorted({grid[("TabCSDI", t, sd)]["n_rows"] for sd in SEEDS5})] for t in TABLES7}
    F.tables["rows_panel_grid"] = rows_cmp
    F.holds("same_rows", "on the six tables the panel and the grid use the same rows",
            all(rows_cmp[t][0] == rows_cmp[t][1] for t in six), rows_cmp)
    F.expect("cdc_rows", "rows of the 800-epoch CDC2022 runs", rows_cmp["CDC2022"][0], [1000])
    F.holds("cdc_not_compared", "the CDC2022 panel rows differ from the grid's", rows_cmp["CDC2022"][0]
            != rows_cmp["CDC2022"][1], rows_cmp["CDC2022"])
    F.expect_num("mimic_tab_200", "MIMIC, TabCSDI five-seed mean R2 at 200 epochs (grid)",
                 statistics.fmean(grid[("TabCSDI", "MIMIC", sd)]["R2"] for sd in SEEDS5), "-0.1029", 4,
                 "results/P2_main_grid/MIMIC_MAR_30per_TabCSDI_s*/metrics_summary.json", "mean cont_R2")
    F.expect_num("mimic_tab_800", "MIMIC, TabCSDI five-seed mean R2 at 800 epochs (panel)",
                 statistics.fmean(float(pan[("MIMIC", sd)]["cont_R2"]) for sd in SEEDS5), "0.1057", 4, spn, "mean cont_R2")
    F.expect_num("mimic_sni_200", "MIMIC, SNI five-seed mean R2 at 200 epochs (grid)",
                 statistics.fmean(grid[("SNI", "MIMIC", sd)]["R2"] for sd in SEEDS5), "-0.0334", 4,
                 "results/P2_main_grid/MIMIC_MAR_30per_SNI_s*/metrics_summary.json", "mean cont_R2")
    F.holds("mar30", "every run quoted uses the MAR 30% masks (the four mask anchors above, and the grid records)",
            all(a["lines"] for a in F.anchors if "MAR 30% mask" in a["label"])
            and sum("MAR 30% mask" in a["label"] for a in F.anchors) == 3)

    # ---- 'SNI was run beyond 200 epochs only in that scan'
    scan_res = epoch_scan(R, [R / "R2_checks", OUT_DIR_RUNTIME[0]] if OUT_DIR_RUNTIME else [R / "R2_checks"], F)
    F.aggregates["epoch-key scan: JSON files of results/"] = {"files": scan_res["json_files"],
                                                             "sha256": scan_res["json_aggregate_sha256"],
                                                             "algorithm": AGG_ALGO}
    for k, v in scan_res["csv_files_read"].items():
        F.inputs[k] = v
    F.tables["epoch_scan"] = {k: v for k, v in scan_res.items() if k not in ("csv_files_read", "json_aggregate_sha256")}
    F.tables["epoch_scan"]["csv_files_read"] = sorted(scan_res["csv_files_read"])
    F.tables["epoch_scan"]["not_listed_not_opened"] = [rel(d) + "/" for d in NOREAD_DIRS]
    files = sorted({b["file"] for b in scan_res["beyond_200"]})
    F.expect("only_scan", "files where SNI (or an unknown method) has an epoch cap above 200", files,
             ["results/T2b_tabcsdi_budget/knee_scan.csv"])
    F.notes.append("Scope of the epoch-key scan: every JSON and CSV file under code_SNI/results except results/R2_checks, "
                   "the folder in tables.epoch_scan.not_listed_not_opened (the five completed cases of the stopped "
                   "no-oracle leakage recompute: never listed, never opened, ruling H1-40; for it, SNI's epochs come "
                   "from the code that wrote it, tables.excluded_folder), and the files named like row tables or mask "
                   "files (skipped unread; their count is in tables.epoch_scan.skipped_by_name); JSON files that do "
                   "not parse are listed in tables.epoch_scan.json_unparsed. The pre-audit tree is not scanned here "
                   "(ruling H1-37 point 3).")
    recompute_code_basis(F)

    # ---- recorded steps and epochs trained
    cnt = F.anchor("probe: the counter wraps CosineAnnealingLR.step", prb, "class _EpochCounter",
                   "tests/tabcsdi_epoch_probe.py", 1)
    inc = F.anchor("probe: one count per step() call", prb, "counter.n += 1", "tests/tabcsdi_epoch_probe.py", 1)
    spec = importlib.util.find_spec("torch")
    check(spec is not None and spec.submodule_search_locations, "torch is not installed")
    tdir = Path(list(spec.submodule_search_locations)[0])
    vtext = F.read_bytes(tdir / "version.py", label="installed torch: torch/version.py").decode("utf-8")
    tver = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", vtext).group(1)
    lr = F.lines(tdir / "optim" / "lr_scheduler.py", label=f"torch {tver}: torch/optim/lr_scheduler.py")
    calls = F.anchor("torch: the constructor calls _initial_step", lr, "self._initial_step()", "torch/optim/lr_scheduler.py")
    defn = F.anchor("torch: _initial_step calls step()", lr, "def _initial_step", "torch/optim/lr_scheduler.py", 1)
    F.expect("torch_version", "installed torch", tver.split("+")[0], "2.9.1")
    F.expect("torch_lines", "lines of the call and of the definition", [141 in calls, defn], [True, [143]])
    loops = []
    for label, path, rev, k, want_loop, want_step, want_breaks in LOOPS:
        ls = F.lines(CODE_ROOT / path) if rev is None else F.lines(git_rev=rev, git_path=path)
        steps = [i + 1 for i, s in enumerate(ls) if "scheduler.step()" in s]
        check(len(steps) == (1 if "TabCSDI" in label else 2), f"{label}: scheduler.step() lines {steps}")
        o = loop_order(ls, steps[k])
        before = [x for x in o["before_step"] if x["leaves_epoch_loop"] or x["text"].startswith("return")]
        breaks = [x["line"] for x in o["after_step"] if x["text"].startswith("break") and x["leaves_epoch_loop"]]
        loops.append({"loop": label, "file": path + (f" at {rev}" if rev else ""), "loop_line": o["loop_line"],
                      "loop_text": o["loop_text"], "step_line": o["step_line"],
                      "leaves_the_epoch_before_step": before, "breaks_after_step": breaks})
        F.holds(f"loop {label}", f"{label}: loop at {want_loop}, step() at {want_step}, nothing leaves the epoch "
                f"before step(), the early-stopping breaks at {want_breaks} come after it",
                o["loop_line"] == want_loop and o["step_line"] == want_step and not before and breaks == want_breaks,
                {"loop": o["loop_line"], "step": o["step_line"], "before": before, "breaks": breaks})
    F.tables["training_loops"] = loops
    F.fact("epochs_trained", "recorded count minus one", [sp, sk],
           "epochs_run (TabCSDI) and epochs_per_model (SNI)",
           note=(f"epochs_run counts calls of CosineAnnealingLR.step(): tests/tabcsdi_epoch_probe.py replaces step "
                 f"with a counting version (class _EpochCounter, line {cnt[0]}; counter.n += 1, line {inc[0]}). The "
                 f"installed torch {tver} calls step() once when the scheduler is built (lr_scheduler.py line "
                 f"{calls[0]} calls _initial_step, defined at line {defn[0]}), and each training loop calls it once "
                 "per epoch. In the six training loops of tables.training_loops nothing leaves the epoch before "
                 "step(), and the early-stopping break comes after it, so a run that stops early has called step() "
                 "in its last epoch as well: for every run, epochs trained = recorded count - 1. Full runs confirm "
                 "it: a cap of 200 records 201, a cap of 800 records 801, and the loops are range(epochs)."))
    return F


# ---------------------------------------------------------------- R12
# The two entries of the environment table that the run records do not store (rulings H1-50, H1-52), queried
# once on the machine that holds the archived results. Recorded: the two values, how each was queried, the date
# of the query, and for the comparison of ruling H1-52 the platform string of this machine now. No host name,
# user name or path outside the workspace is recorded.
OS_RELEASE = Path("/etc/os-release")
OS_KEY = "PRETTY_NAME"
PIP_FREEZE = CODE_ROOT / "docs" / "pause_snapshot_20260731" / "pip_freeze.txt"
PLATFORM_FIELD = "environment.platform"
LIVE_TAG = "R12-JSON "
# Run in a child process (python -I -B, its working folder a new temporary folder, no GPU visible), so that this
# process imports no library: common/runconfig.py is loaded from its file alone, and its library_versions() and
# device_info() give the fields the way they gave them to the run records.
LIVE_CHILD = "\n".join([
    "import importlib.util, json, platform, sys",
    "spec = importlib.util.spec_from_file_location('runconfig_r12', sys.argv[1])",
    "rc = importlib.util.module_from_spec(spec)",
    "spec.loader.exec_module(rc)",
    "lib = rc.library_versions()",
    "dev = rc.device_info()",
    "out = {'environment.python': sys.version.split()[0], 'environment.platform': platform.platform(),",
    "       'environment.device.cuda_version': dev.get('cuda_version'),",
    "       'environment.device.torch_version': dev.get('torch_version')}",
    "out.update({'environment.libraries.' + k: v for k, v in lib.items()})",
    f"print({LIVE_TAG!r} + json.dumps(out, sort_keys=True))",
])


def os_release_value(text: str, key: str) -> str:
    """The value of one entry of an os-release file (KEY=value, the value optionally quoted)."""
    vals = []
    for ln in text.splitlines():
        m = re.fullmatch(r"([A-Z0-9_]+)=(.*)", ln.strip())
        if m and m.group(1) == key:
            v = m.group(2)
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            vals.append(v)
    check(len(vals) == 1, f"os-release: the entry {key} occurs {len(vals)} times")
    return vals[0]


def freeze_version(lines: list, pkg: str) -> tuple:
    """(line number, version) of the one 'pkg==version' line of a pip freeze listing."""
    hits = [(i + 1, s.strip().split("==", 1)[1]) for i, s in enumerate(lines)
            if re.fullmatch(re.escape(pkg) + r"==\S+", s.strip(), re.I)]
    check(len(hits) == 1, f"pip freeze: {len(hits)} lines pin {pkg}")
    return hits[0]


def platform_parts(s: str) -> tuple:
    """A platform.platform() string split into the system, the kernel release, and the machine with C library."""
    m = re.fullmatch(r"([^-]+)-(\d[^ ]*?)-([^-]+-with-[^-]+)", s)
    check(m is not None, "a platform string of an unexpected form")
    return m.groups()


def same_but_kernel(a: str, b: str) -> bool:
    pa, pb = platform_parts(a), platform_parts(b)
    return pa[0] == pb[0] and pa[2] == pb[2]


def live_environment(F: Readout) -> dict:
    """The 14 environment fields as common/runconfig.py gives them now, from a child process."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory(prefix="r12_") as td:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", LIVE_CHILD, str(CODE_ROOT / "common" / "runconfig.py")],
                           cwd=td, env=env, capture_output=True, text=True, timeout=900)
    check(r.returncode == 0, f"the child process that imports the libraries exited with {r.returncode}")
    out = [s for s in r.stdout.splitlines() if s.startswith(LIVE_TAG)]
    check(len(out) == 1, f"the child process printed {len(out)} result lines")
    F.inputs["child process: the environment fields as common/runconfig.py gives them now"] = sha(out[0].encode())
    return json.loads(out[0][len(LIVE_TAG):])


def r12() -> Readout:
    F = Readout(12, "The two entries of the environment table queried after the runs: the HyperImpute version and "
                    "the operating system")
    when = datetime.now().astimezone()
    note = "queried after the runs, on the machine that holds the archived results; not a run-time record"
    F.holds("sni_environment", "the interpreter that runs this readout is that of the conda environment named sni",
            Path(sys.prefix).name == "sni")

    os_name = os_release_value(F.text(OS_RELEASE, label=str(OS_RELEASE)), OS_KEY)
    F.holds("os_not_empty", "the operating-system entry is not empty", bool(os_name.strip()))
    F.fact("operating_system", os_name, [str(OS_RELEASE)], f"the entry {OS_KEY}", note=note)

    hv = str(importlib.metadata.version("hyperimpute"))
    F.holds("hyperimpute_not_empty", "the HyperImpute version is not empty", bool(hv.strip()))
    F.fact("hyperimpute_version", hv, ["importlib.metadata.version('hyperimpute'), run by the interpreter of the "
                                       "conda environment sni"],
           "the version in the metadata of the installed distribution (the package defines no __version__, which "
           "is why the run records store 'unknown')", note=note)
    fz = rel(PIP_FREEZE)
    tracked = subprocess.run(["git", "-C", str(CODE_ROOT), "ls-files", "--error-unmatch", fz],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "-C", str(CODE_ROOT), "diff", "--quiet", "HEAD", "--", fz],
                           capture_output=True).returncode == 0
    F.holds("snapshot_tracked", f"{fz} is tracked and unchanged from HEAD", tracked and clean,
            {"tracked": tracked, "unchanged": clean})
    ln, fv = freeze_version(F.lines(PIP_FREEZE), "hyperimpute")
    F.holds("hyperimpute_snapshot", f"the installed HyperImpute version equals the pinned line of {fz} "
            "(ruling H1-50 point 3)", hv == fv, {"installed": hv, "snapshot": fv, "line": ln})

    rc = grid_json(F, "grid run_config.json", "run_config.json")
    F.holds("n", "2,565 run records", len(rc) == 2565, len(rc))
    rec = {}
    for k in ENV_KEYS:
        vals = Counter(str(dig(d, k)) for d in rc.values())
        F.holds(f"one_value: {k}", f"{k} has one value in all 2,565 records", len(vals) == 1, dict(vals))
        rec[k] = next(iter(vals))
    F.read_bytes(CODE_ROOT / "common" / "runconfig.py")   # the code the child process loads
    live = live_environment(F)
    F.holds("live_fields", "the child process gives the 14 fields", sorted(live) == sorted(ENV_KEYS), sorted(live))
    versions = [k for k in ENV_KEYS if k != PLATFORM_FIELD]
    F.holds("installed_equal_records", "the installed versions equal the one value of the 2,565 records in the 13 "
            "fields other than the platform string (as R7 reads the records; rulings H1-50 point 3, H1-52)",
            all(str(live[k]) == rec[k] for k in versions),
            {k: {"records": rec[k], "installed": str(live[k])} for k in versions})
    plat = str(live[PLATFORM_FIELD])
    F.holds("platform_kernel_only", "the platform string of this machine is that of the records except, at most, "
            "the kernel release (ruling H1-52)", same_but_kernel(rec[PLATFORM_FIELD], plat),
            {"records": rec[PLATFORM_FIELD], "now": plat})
    F.fact("platform_now", plat, ["platform.platform() in the child process"],
           "the platform string of this machine now (ruling H1-52)",
           note=f"kernel release {platform_parts(plat)[1]} now, {platform_parts(rec[PLATFORM_FIELD])[1]} in the records")
    F.fact("query_date", when.strftime("%Y-%m-%d"), ["the clock of this machine when this readout ran"],
           f"local date ({when.strftime('%Z')})")

    host, user, home = socket.gethostname().lower(), Path.home().name.lower(), str(Path.home()).lower()
    blob = json.dumps([F.facts, F.assertions, F.notes, F.tables, sorted(F.inputs), F.aggregates],
                      ensure_ascii=False).lower()
    F.holds("nothing_personal", "no host name, user name or home-folder path in what this readout records",
            not (host and host in blob) and not (user and user in blob) and home not in blob)
    return F


OUT_DIR_RUNTIME: list = []
READOUTS = {1: r1, 2: r2, 3: r3, 4: r4, 5: r5, 6: r6, 7: r7, 8: None, 9: r9, 10: r10, 11: r11, 12: r12}


# ---------------------------------------------------------------- running and writing
def out_files(F: Readout) -> list:
    return [f"{NAMES[F.rid]}.json"] + sorted(F.copies)


def planned_files(ks: list) -> list:
    extra = {4: [f"{NAMES[4]}_copy_{C3_SRC.name}"], 10: [f"{NAMES[10]}_copy_{F13_SRC.name}"]}
    return [n for k in ks for n in [f"{NAMES[k]}.json"] + extra.get(k, [])]


def compute(ks: list, funcs: dict) -> list:
    """Run every requested readout; any failed assertion stops the whole run before a file is written."""
    return [funcs[k]() for k in ks]


def write_all(results: list, out_dir: Path, head: str) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / n for F in results for n in out_files(F)]
    clash = [t for t in targets if t.exists()]
    check(not clash, f"refusing to overwrite {[t.name for t in clash]}")
    written = []
    for F in results:
        p = out_dir / f"{NAMES[F.rid]}.json"
        p.write_text(json.dumps(F.doc(head), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(p)
        for n, b in F.copies.items():
            (out_dir / n).write_bytes(b)
            written.append(out_dir / n)
    man = sorted(f for f in out_dir.iterdir() if f.is_file() and f.name != "MANIFEST.sha256")
    (out_dir / "MANIFEST.sha256").write_text("".join(f"{sha(f.read_bytes())}  {f.name}\n" for f in man),
                                             encoding="utf-8")
    return written


def committed() -> str:
    r = subprocess.run(["git", "-C", str(CODE_ROOT), "ls-files", "--error-unmatch", ME], capture_output=True, text=True)
    if r.returncode:
        return f"{ME} is not committed"
    r = subprocess.run(["git", "-C", str(CODE_ROOT), "diff", "--quiet", "HEAD", "--", ME])
    if r.returncode:
        return f"{ME} differs from HEAD"
    return ""


def head_commit() -> str:
    return subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in range(1, 13):
        ap.add_argument(f"--r{k}", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--cdc-dir", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    ks = [k for k in range(1, 13) if a.all or getattr(a, f"r{k}")]
    if not ks:
        ap.error("name at least one readout (--r1 ... --r12) or --all")
    problem = committed()
    if problem:
        print(f"REFUSING: {problem}; results are read only by committed code", file=sys.stderr)
        return 2
    clash = [n for n in planned_files(ks) if (a.out_dir / n).exists()]
    if clash:
        print(f"REFUSING: {clash} exist in {a.out_dir}; outputs are never overwritten", file=sys.stderr)
        return 2
    cdc = a.cdc_dir or Path(os.environ.get("CDC2022_RAW_DIR", str(CDC_DEFAULT)))
    OUT_DIR_RUNTIME[:] = [a.out_dir]
    funcs = dict(READOUTS)
    funcs[8] = lambda: r8(cdc)
    try:
        results = compute(ks, funcs)
        written = write_all(results, a.out_dir, head_commit())
    except ReadoutError as exc:
        print(f"READOUT ERROR: {exc} -- nothing written", file=sys.stderr)
        return 1
    for F in results:
        print(f"R{F.rid} {NAMES[F.rid]}: {len(F.facts)} facts, {len(F.assertions)} assertions (all hold), "
              f"{len(F.inputs)} inputs, {len(F.aggregates)} file sets")
    print(f"wrote {len(written)} files and MANIFEST.sha256 in {a.out_dir}")
    return 0


# ---------------------------------------------------------------- self-test (synthetic files, temp dir only)
def _selftest() -> int:
    ok = True

    def t(cond, what):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + what)
        ok &= bool(cond)

    def raises(fn):
        try:
            fn()
        except ReadoutError:
            return True
        return False

    t(rhu(0.0045, 3) == "0.005" and rhu(-38.1058, 0) == "-38" and rhu(-0.0650179, 2) == "-0.07",
      "half-up rounding, signs")
    t(bound_up(4.130957, 1) == "4.2" and bound_up(1.780619, 1) == "1.8" and bound_up(0.0141, 3) == "0.015",
      "an upper bound is raised when rounding would break it")
    t(bound_down(0.5951, 2) == "0.59" and bound_down(0.5949, 2) == "0.59", "a lower bound is lowered when needed")
    t(ceil_int(1691.8) == "1692" and floor_int(1691.8) == "1691", "whole seconds, up and down")
    t(pct(71, 285, 0) == "25" and pct(69, 283, 0) == "24" and pct(12, 570, 1) == "2.1" and pct(18, 570, 1) == "3.2",
      "percentages from counts")
    t(same_value(float("nan"), float("nan")) and not same_value(float("nan"), 0.0) and same_value(1.0, 1.0 + 1e-13),
      "metric equality: two NaNs equal, tolerance 1e-12")
    t(metric_keys({"cont_a": 1.0, "cat_b": True, "x": 2.0}, {"cont_a": 1.0, "cat_b": 1.0}) == ["cont_a"],
      "metric keys: numeric cont_/cat_ keys present in both")

    F = Readout(0, "self-test")
    F.fact("x", 1, "a", "b")
    t(raises(lambda: F.fact("x", 1, "a", "b")), "a duplicate fact id raises")
    t(raises(lambda: F.holds("y", "a false statement", False)), "a failed assertion raises")
    t(raises(lambda: F.expect("z", "a number", 3, 4)), "a value that differs from the approved one raises")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        a, b = td / "a.txt", td / "b.txt"
        a.write_bytes(b"one\n")
        b.write_bytes(b"two\n")
        G = Readout(0, "self-test")
        G.file_set("pair", [b, a])
        want = sha("".join(f"{sha(p.read_bytes())}  {rel(p)}\n" for p in sorted([a, b], key=rel)).encode())
        t(G.aggregates["pair"]["sha256"] == want and G.aggregates["pair"]["files"] == 2, "aggregate hash of a file set")

        out = td / "out"

        def good():
            H = Readout(5, "good")
            H.fact("v", 1, "s", "k")
            return H

        def bad():
            H = Readout(6, "bad")
            H.holds("no", "fails", False)
            return H
        try:
            write_all(compute([5, 6], {5: good, 6: bad}), out, "0" * 40)
            t(False, "a failed readout stops the run")
        except ReadoutError:
            t(not out.exists(), "a failed readout stops the run before anything is written")
        w = write_all(compute([5], {5: good}), out, "0" * 40)
        man = (out / "MANIFEST.sha256").read_text().splitlines()
        t(len(w) == 1 and man == [f"{sha(w[0].read_bytes())}  {w[0].name}"], "a clean run writes its file and the manifest")
        t(raises(lambda: write_all(compute([5], {5: good}), out, "0" * 40)), "an existing output is never overwritten")

    log = "\n".join(["[OK 1/3] A_MCAR_30per_HyperImpute_s1   R2=  0.1000   10.0s",
                     "/x/HyperImpute_v1.py:1: RuntimeWarning: HyperImpute timed out after 600s. Returning partially "
                     "imputed result with mean/mode fallback.",
                     "  warnings.warn(",
                     "[OK 2/3] A_MCAR_30per_HyperImpute_s3   R2= -0.1000   601.1s",
                     "[OK 3/3] A_MCAR_30per_HyperImpute_s5   R2=  0.2000   12.0s", ""])
    bl = {tag: fallback_flags(lines) for tag, _, _, lines in log_blocks(log)}
    t(bl["A_MCAR_30per_HyperImpute_s3"]["timed_out"] and bl["A_MCAR_30per_HyperImpute_s3"]["partial_fill"]
      and not any(bl["A_MCAR_30per_HyperImpute_s1"].values()) and not any(bl["A_MCAR_30per_HyperImpute_s5"].values()),
      "a warning belongs to the block that ends with the next result line")
    t(OK_LINE.match("[OK 2/3] A_MCAR_30per_HyperImpute_s3   R2= -0.1000   601.1s").group(5) == "601.1",
      "result line: logged seconds")

    gl = "\n".join([f"  {DIST_LINE} 1.0:5, 2.0:7", "[OK 1/2] T_MAR_30per_GAIN_s1   R2= 0.1   1.0s",
                    f"  {DIST_LINE} 4.0:12", f"  {DIST_LINE} 1.0:3, 0.0:9",
                    "[OK 2/2] T_MAR_30per_GAIN_s2   R2= 0.1   1.0s", f"  {DIST_LINE} 1.0:1",
                    "[OK 3/3] T_MAR_30per_KNN_s1   R2= 0.1   1.0s"])
    g = gain_single_label(gl)
    t(g == {"T_MAR_30per_GAIN_s1": [2], "T_MAR_30per_GAIN_s2": [1, 2]},
      "distribution lines: classes counted per line, attached to the next GAIN result line, reset at every result line")

    logs = {"w0.log": "\n".join(["[partner-fallback] X_s1_interaction_inj: a rejected (corr 0.2)",
                                 "[ok] X_s1_interaction_inj  train=1s total=1s",
                                 "[cached] X_s1_interaction_inj",
                                 "[partner-fallback] X_s3_interaction_inj: c rejected (corr 0.3)",
                                 "[partner-fallback] X_s3_interaction_inj: d rejected (corr 0.3)",
                                 "[FAIL X_s3_interaction_inj] AssertionError('no admissible partner among first 2')",
                                 "[ok] X_s3_interaction_inj  train=1s total=1s",
                                 "[partner-fallback] Y_s1_interaction_inj: h rejected (corr 0.2)",
                                 "[ok] Y_s1_interaction_inj  train=1s total=1s",
                                 "[ok] Y_s1_interaction_inj  train=1s total=1s", ""])}
    att = parse_t4_logs(logs)
    stored = {"X_s1_interaction_inj": {"partner": "b"},
              "X_s3_interaction_inj": {"partner": "c", "partner_fallback_rejected": []},
              "Y_s1_interaction_inj": {"partner": "h", "partner_fallback_rejected": []},
              "Z_s2_interaction_inj": {"partner": "q"}}
    res = attribute_retries(att, stored)
    t({k: v["rejected"] for k, v in res["stored"].items()} == {"X_s1_interaction_inj": ["a"], "X_s3_interaction_inj": [],
                                                               "Y_s1_interaction_inj": [], "Z_s2_interaction_inj": []},
      "retries: from the log where the metadata has no field, from the metadata where it has")
    t(sorted((x["tag"], x["outcome"]) for x in res["not_stored"]) == [("X_s3_interaction_inj", "failed"),
                                                                       ("Y_s1_interaction_inj", "ok")],
      "logged retries of attempts that did not produce the stored run are listed")
    amb = parse_t4_logs({"w.log": "\n".join(["[partner-fallback] Q_s1_interaction_inj: a rejected (x)",
                                             "[ok] Q_s1_interaction_inj  t", "[ok] Q_s1_interaction_inj  t"])})
    t(raises(lambda: attribute_retries(amb, {"Q_s1_interaction_inj": {"partner": "b"}})),
      "attempts that disagree, with no metadata field, raise")
    t(raises(lambda: attribute_retries(att[:2], {"X_s1_interaction_inj": {"partner": "a"}})),
      "a stored partner that was rejected raises")

    code = ["def fit(self):",
            "    for epoch in range(self.epochs):",
            "        for batch in loader:",
            "            if skip:",
            "                continue",
            "        scheduler.step()",
            "        if stop:",
            "            break",
            "    return self"]
    o = loop_order(code, 6)
    t(o["loop_line"] == 2 and not [x for x in o["before_step"] if x["leaves_epoch_loop"]]
      and [x["line"] for x in o["after_step"] if x["leaves_epoch_loop"]] == [8],
      "loop order: an inner continue does not leave the epoch; the break after step() does")
    code2 = code[:2] + ["        if bad:", "            continue"] + code[5:]
    o2 = loop_order(code2, 5)
    t([x["line"] for x in o2["before_step"] if x["leaves_epoch_loop"]] == [4],
      "loop order: a continue of the epoch loop before step() is found")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "results"
        (root / "s").mkdir(parents=True)
        (root / "s" / "scan.csv").write_text("method,dataset,epochs_cap\nSNI,A,800\nTabCSDI,A,800\nSNI,A,200\n")
        (root / "s" / "rec.json").write_text(json.dumps({"method": "SNI", "params": {"epochs": 400}}))
        (root / "s" / "tab.json").write_text(json.dumps({"method": "TabCSDI", "epochs": 800}))
        (root / "s" / "imputed.csv").write_text("method,epochs_cap\nSNI,999\n")
        (root / "s" / "plain.csv").write_text("a,b\n1,2\n")
        (root / "R2_checks").mkdir()
        (root / "R2_checks" / "x.json").write_text(json.dumps({"method": "SNI", "epochs": 900}))
        sres = epoch_scan(root, [root / "R2_checks"])
        t(sorted({b["file"] for b in sres["beyond_200"]}) == ["s/rec.json", "s/scan.csv"],
          "epoch scan: SNI caps above 200 in JSON and CSV; TabCSDI ignored")
        t(sres["skipped_by_name"] == 1 and list(sres["csv_files_read"]) == ["s/scan.csv"],
          "epoch scan: row-table names skipped unread; CSV files without an epoch column not read past the header")
        (root / "nr" / "deep").mkdir(parents=True)
        (root / "nr" / "deep" / "z.json").write_text(json.dumps({"method": "SNI", "epochs": 950}))
        listed, real_scandir = [], os.scandir

        def spy(p="."):
            listed.append(Path(p).resolve())
            return real_scandir(p)
        os.scandir = spy
        try:
            sres2 = epoch_scan(root, [root / "R2_checks"], noread=[root / "nr"])
        finally:
            os.scandir = real_scandir
        sres3 = epoch_scan(root, [root / "R2_checks"], noread=[])
        t(sorted({b["file"] for b in sres2["beyond_200"]}) == ["s/rec.json", "s/scan.csv"]
          and sres2["json_files"] == sres["json_files"]
          and not [d for d in listed if d.name in ("nr", "deep", "R2_checks")] and (root / "s").resolve() in listed,
          "epoch scan: a noread folder and the skipped output folder are never listed, so nothing in them is read")
        t("nr/deep/z.json" in {b["file"] for b in sres3["beyond_200"]},
          "epoch scan: without the noread entry the same file would be found (the test above is not vacuous)")

    imp = ["class SNIImputer:",
           "    def a(self):",
           "        for epoch in range(self.cfg.epochs):",
           "            scheduler.step()",
           "            if patience_counter >= self.cfg.early_stopping_patience and epoch > self.cfg.min_epochs:",
           "                break",
           "    def b(self):",
           "        for epoch in range(self.cfg.epochs):",
           "            scheduler.step()",
           "            if patience_counter >= self.cfg.early_stopping_patience and epoch > self.cfg.min_epochs:",
           "                break",
           "            " + ACC_EXIT,
           "                break",
           "        return 1"]
    ex = sni_exits(imp)
    t(sni_exit_ok(ex) and ex["accuracy_exit"] == [12] and ex["patience_exits"] == [5, 10]
      and ex["categorical_breaks"] == [11, 13],
      "SNI loops: two range(self.cfg.epochs) loops; the accuracy exit breaks out of the categorical loop")
    t(not sni_exit_ok(sni_exits(imp[:11] + imp[13:])), "SNI loops: without the accuracy exit the check fails")
    t(not sni_exit_ok(sni_exits(imp[:2] + ["        self.cfg.epochs = 800"] + imp[2:])),
      "SNI loops: a reassigned cfg.epochs fails the check")

    tl = {"logs/A_HyperImpute_deleaked_s2.log": "/x/y/HyperImpute_v1.py:9: RuntimeWarning: HyperImpute timed out "
                                                "after 1800s. Returning partially imputed result with mean/mode "
                                                "fallback.\n  warnings.warn(\n",
          "logs/A_KNN_legacy_s1.log": "done\n",
          "stage_x.log": "[T1.4] ok=12 skipped=0 failed=1\n  error_job.get_result(self.timeout)\n"}
    w = t14_log_warnings(tl)
    t(list(w["warnings"]) == ["logs/A_HyperImpute_deleaked_s2.log"]
      and w["warnings"]["logs/A_HyperImpute_deleaked_s2.log"][0]["timed_out_after_s"] == 1800
      and w["warnings"]["logs/A_HyperImpute_deleaked_s2.log"][0]["fallback"],
      "T1.4 logs: the timeout warning is found with its 1,800 s; counter and traceback lines are not warnings")
    t([(o["file"], o["failed_count"]) for o in w["other"]] == [("stage_x.log", 1), ("stage_x.log", None)]
      and w["other"][0]["shape"] == "[TN.N] ok=N skipped=N failed=N",
      "T1.4 logs: other lines with the B2 words are listed with their shape and the failed count")
    t(t14_run_of_log("results/T1.4_deleak/logs/NHANES_HyperImpute_legacy_s5.log")
      == ("NHANES", "HyperImpute", "legacy", 5) and t14_run_of_log("stage_x.log")[3] == -1,
      "T1.4 logs: run named by the log file; a stage log names no run")
    ra, rb = {"cont_a": "0.5", "cat_b": ""}, {"cont_a": "0.5", "cat_b": ""}
    t(t14_equal(ra, rb, ["cont_a", "cat_b"]) and not t14_equal(ra, {"cont_a": "0.6", "cat_b": ""}, ["cont_a", "cat_b"])
      and abs(t14_max_diff(ra, {"cont_a": "0.6", "cat_b": "1"}, ["cont_a", "cat_b"]) - 0.1) < 1e-12,
      "T1.4 rows: equality with empty cells, largest difference over the finite pairs")

    md = "\n".join(["| a | b |", "|---|---:|", "| distinct `stay_id` | 2,849 |", "| distinct `subject_id` | 2,800 |",
                    "", "| seed | train | test | both | overlap | share |", "|---:|---:|---:|---:|---:|---:|",
                    "| 1 | 2,279 | 570 | 18 | 18 | 0.0316 |", "| 2 | 2,279 | 570 | 12 | 12 | 0.0211 |"])
    n = f13_numbers(md)
    t(n["stays"] == 2849 and n["patients"] == 2800 and [s["test_rows_overlap"] for s in n["splits"]] == [18, 12],
      "copied table: counts taken by program")

    c = count_csv(b"h1,h2\n1,2\n3,4\n")
    t(c == {"columns": 2, "rows": 2, "physical_lines": 3, "row_widths": {2: 2}}, "csv counts: rows, columns, lines")
    c2 = count_csv(b'h1,h2\n1,"a\nb"\n')
    t(c2["rows"] != c2["physical_lines"] - 1, "csv counts: a quoted line break is detected")

    osr = 'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.4 LTS"\nVERSION_ID="24.04"\n'
    t(os_release_value(osr, "PRETTY_NAME") == "Ubuntu 24.04.4 LTS" and os_release_value(osr, "NAME") == "Ubuntu"
      and raises(lambda: os_release_value('NAME="X"\n', "PRETTY_NAME"))
      and raises(lambda: os_release_value(osr + 'PRETTY_NAME="Y"\n', "PRETTY_NAME")),
      "os-release: the named entry without its quotes; a missing or repeated entry raises")
    t(freeze_version(["a==1", "hyperimpute==0.1.17", "b @ file:///x/b"], "hyperimpute") == (2, "0.1.17")
      and raises(lambda: freeze_version(["hyperimpute==1", "hyperimpute==2"], "hyperimpute"))
      and raises(lambda: freeze_version(["hyperimpute-extra==1"], "hyperimpute")),
      "pip freeze: exactly one line pins the package")
    p137, p147 = "Linux-6.8.0-137-generic-x86_64-with-glibc2.39", "Linux-6.8.0-147-generic-x86_64-with-glibc2.39"
    t(platform_parts(p137) == ("Linux", "6.8.0-137-generic", "x86_64-with-glibc2.39")
      and same_but_kernel(p137, p147) and same_but_kernel(p137, p137)
      and not same_but_kernel(p137, p137.replace("glibc2.39", "glibc2.40"))
      and raises(lambda: platform_parts("Windows-10")),
      "platform string: another kernel release passes; another C library fails; an unexpected form raises")
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(CODE_ROOT))
    raise SystemExit(main())
