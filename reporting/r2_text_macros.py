#!/usr/bin/env python3
r"""Macros for the data-determined numbers of the new hand-written text (main text and Online Resource 1).

Both documents read out/r2_text_macros.tex. Every macro takes its value from one summary file, and the comment
line above it names that file, its sha256 and the key:

  results/R2_checks/R<k>_*.json   readouts R1-R3 and R5-R11; each must match its line in MANIFEST.sha256 there,
                                  and every assertion it records must have held
  results/T2b_nhanes_mechanism/nhanes_mechanism.json   the share of non-fasting participants that complete-case
                                                       construction removes (ruling H1-20 (c))
  results/T5_probe2/probe2_qualifiers.json             the permutation-count sensitivity
  results/T5_stats/t51_redundancy_sensitivity.json     the redundancy pre-check at each threshold
  results/T5_stats/t_final.json                        the 15-seed faithfulness medians and T

Nothing is recomputed beyond rounding. Where a readout records the printed form of a value (with the rounding of
rulings H1-13 to H1-16), that form is used after it is checked against the value; otherwise the value is rounded
half-up (ruling H1-13) to the places the approved text prints, and where an existing table prints the same value,
the two forms must agree. Signed values are set as \mbox{$-x$}, as in downstream_macros.tex.

The sentences around these numbers also state counts in words and directions ("nine of twelve", "the deficit
increased on MIMIC"). Those are asserted here from the same files and listed at the end of the written file. If
any assertion fails, or an input does not match its manifest line, nothing is written.

    python -B reporting/r2_text_macros.py [--out PATH]
    python -B reporting/r2_text_macros.py --selftest    (writes only to a temporary directory)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig  # noqa: E402
from reporting.esm_environment import load_readout  # noqa: E402
from reporting.latex import write_tex  # noqa: E402

RESULTS = CODE_ROOT / "results"
OUT = CODE_ROOT / "reporting" / "out" / "r2_text_macros.tex"
CHECKS = "R2_checks"
READOUTS = {"R1": "R1_hyperimpute_sensitivity.json", "R2": "R2_fallback_and_runtime.json",
            "R3": "R3_deleak_effect.json", "R5": "R5_gain_one_class.json", "R6": "R6_outer_rounds.json",
            "R7": "R7_run_records.json", "R8": "R8_cdc_files.json", "R9": "R9_injection_retries.json",
            "R10": "R10_copied_counts.json", "R11": "R11_stopping_and_budget.json"}
OUTSIDE = {"nhanes": "T2b_nhanes_mechanism/nhanes_mechanism.json",
           "probe2": "T5_probe2/probe2_qualifiers.json",
           "t51": "T5_stats/t51_redundancy_sensitivity.json",
           "tfinal": "T5_stats/t_final.json"}
PROBE2_TABLES = ("MIMIC", "eICU")
SCAN_TABLES = (("NHANES", "Nhanes"), ("Concrete", "Concrete"), ("AutoMPG", "Autompg"))
RUN_NAME = re.compile(r"(?P<ds>[^_]+)_(?P<mech>MCAR|MAR|MNAR)_(?P<rate>\d+)per_(?P<method>[^_]+)_s(?P<seed>\d+)")
CPU_MODEL = re.compile(r".*\bIntel\(R\) Core\(TM\) (?P<model>i\d-\d{4,5}[A-Z]*)")


class Refused(RuntimeError):
    """An input has the wrong shape, or an assertion does not hold."""


def _need(cond, msg: str) -> None:
    if not cond:
        raise Refused(msg)


# ---------------------------------------------------------------------------
# Printed forms: rounding only.
# ---------------------------------------------------------------------------
def _dec(x) -> Decimal:
    if isinstance(x, Fraction):
        with localcontext() as ctx:
            ctx.prec = 60
            return Decimal(x.numerator) / Decimal(x.denominator)
    _need(isinstance(x, (int, float, str)) and not isinstance(x, bool), f"not a number: {x!r}")
    return Decimal(str(x))


def _hu(x, places: int) -> str:
    """Decimal half-up to `places` decimals (ruling H1-13)."""
    return str(_dec(x).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _up(x, places: int) -> str:
    """An upper bound, raised to `places` decimals (ruling H1-13 point 2)."""
    return str(_dec(x).quantize(Decimal(1).scaleb(-places), rounding=ROUND_CEILING))


def _places(printed: str) -> int:
    return len(printed.split(".")[1]) if "." in printed else 0


def _count(x) -> int:
    _need(isinstance(x, int) and not isinstance(x, bool) and x >= 0, f"not a count: {x!r}")
    return x


def _int(x) -> str:
    return f"{_count(x):,}"


def _plus(s: str) -> str:
    """The form with an explicit sign, as the approved text prints the two R2 sequences of the stopping entry."""
    return s if s.startswith("-") else "+" + s


def _math(s: str) -> str:
    """A signed number in math inside a box, the form of downstream_macros.tex: the sign is a minus, and the
    number never breaks at its sign."""
    return rf"\mbox{{${s}$}}" if s[:1] in "+-" else s


def _printed(fact: dict, expect, what: str):
    """The readout's printed form of a fact; it must equal the form computed here from the stored value."""
    got = fact.get("printed")
    _need(got == expect, f"{what}: the readout prints {got!r}, the value {fact.get('value')!r} gives {expect!r}")
    return got


def _signed3(x: float) -> str:
    """Three decimals with a sign, half-up; must agree with the '+.3f' cell of the table that prints it."""
    s = _plus(_hu(x, 3))
    _need(s == f"{x:+.3f}", f"{x}: half-up gives {s}, the table cell prints {x:+.3f}")
    return s


# ---------------------------------------------------------------------------
# Reading.
# ---------------------------------------------------------------------------
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(results: Path = RESULTS) -> dict:
    """{source: (document, sha256, path as printed)}. Readouts are checked against MANIFEST.sha256 and must
    record only assertions that held (load_readout of esm_environment.py)."""
    results = Path(results)
    docs = {}
    for k, name in READOUTS.items():
        d, h = load_readout(results / CHECKS, name)
        docs[k] = (d, h, f"results/{CHECKS}/{name}")
    for k, rel in OUTSIDE.items():
        p = results / rel
        _need(p.is_file(), f"results/{rel} is missing")
        docs[k] = (json.loads(p.read_text(encoding="utf-8")), _sha(p), f"results/{rel}")
    return docs


def _assertion(doc: dict, aid: str, statement_prefix: str = "") -> dict:
    hits = [a for a in doc["assertions"] if a.get("id") == aid
            and str(a.get("statement", "")).startswith(statement_prefix)]
    _need(len(hits) == 1, f"assertion {aid!r}: {len(hits)} found")
    return hits[0]


def _got(doc: dict, aid: str, statement_prefix: str = ""):
    det = _assertion(doc, aid, statement_prefix).get("detail")
    _need(isinstance(det, dict) and "got" in det, f"assertion {aid!r} records no value")
    return det["got"]


def _by_statement(doc: dict, prefix: str):
    hits = [a for a in doc["assertions"] if str(a.get("statement", "")).startswith(prefix)]
    _need(len(hits) == 1, f"assertion starting {prefix!r}: {len(hits)} found")
    det = hits[0].get("detail")
    _need(isinstance(det, dict) and "got" in det, f"assertion starting {prefix!r} records no value")
    return det["got"]


# ---------------------------------------------------------------------------
# The macros and the assertions on the text around them.
# ---------------------------------------------------------------------------
class Book:
    def __init__(self, docs: dict):
        self.docs, self.macros, self.words = docs, [], []

    def add(self, name: str, value: str, src: str, key: str) -> None:
        _need(re.fullmatch(r"[A-Za-z]+", name), f"macro name {name!r}")
        _need(name not in {m[0] for m in self.macros}, f"macro {name} defined twice")
        _need(value != "", f"macro {name} is empty")
        self.macros.append((name, value, src, key))

    def word(self, phrase: str, cond, src: str, detail: str) -> None:
        _need(cond, f"the text says {phrase!r}; {detail} ({self.docs[src][2]})")
        self.words.append((phrase, src, detail))


def compute(docs: dict) -> Book:
    B = Book(docs)

    # Main text 3.4 (PA37): the NHANES fasting-session mechanism.
    c = docs["nhanes"][0]["complete_case_destruction"]
    before, after = _count(c["non_fasting_before"]), _count(c["non_fasting_after"])
    _need(after < before, "complete-case construction removes no non-fasting participant")
    B.add("nhanesNonFastingRemoved", _hu(Fraction(before - after, before) * 100, 1), "nhanes",
          "complete_case_destruction: 100 (non_fasting_before - non_fasting_after) / non_fasting_before")

    # Main text 4.4 (PA44): doubling the number of permutations.
    q = docs["probe2"][0]
    _need(set(q) == set(PROBE2_TABLES), f"probe-2 qualifier tables {sorted(q)}")
    seeds = set()
    for ds in PROBE2_TABLES:
        keys = [k for k in q[ds] if re.fullmatch(r"rep_sensitivity_seed\d+", k)]
        _need(len(keys) == 1, f"{ds}: {len(keys)} repetition-sensitivity keys")
        seeds.add(keys[0][len("rep_sensitivity_seed"):])
        _need(q[ds]["delta_median_5rep"] < 0 and q[ds]["delta_median_10rep"] < 0,
              f"{ds}: the direction is not negative at both permutation counts")
    _need(len(seeds) == 1, f"the sensitivity runs on different seeds: {sorted(seeds)}")
    B.add("probeTwoRepSeed", seeds.pop(), "probe2", "the seed in the key rep_sensitivity_seed<k> of both tables")
    B.word("doubling the number of permutations preserved the negative direction on both tables",
           len(q) == 2, "probe2", "two tables; delta_median_5rep and delta_median_10rep are both negative on each")
    m, e = q["MIMIC"], q["eICU"]
    B.word("the deficit increased on MIMIC", abs(m["delta_median_10rep"]) > abs(m["delta_median_5rep"]), "probe2",
           "MIMIC: |delta_median_10rep| > |delta_median_5rep|")
    B.word("decreased slightly on eICU", abs(e["delta_median_10rep"]) < abs(e["delta_median_5rep"]), "probe2",
           "eICU: |delta_median_10rep| < |delta_median_5rep| (the size of the change is not asserted)")

    # Main text 4.4 (PA45): the redundancy pre-check, against the primary T of t_final.json.
    tf = docs["tfinal"][0]
    prim = {ds: tf["faithfulness"][ds]["T"] for ds in PROBE2_TABLES}
    cells = {}
    for k, cell in docs["t51"][0]["cells"].items():
        ds, tau = k.split("|")
        cells[(ds, tau.split("=")[1])] = cell
    app = {k: cell for k, cell in cells.items() if cell.get("applicable")}
    T = {k: cell["m1"]["observed_stat_mean_of_block_medians"] for k, cell in app.items()}
    B.word("at every threshold that makes it applicable the direction remains negative",
           app and all(t < 0 for t in T.values()), "t51", "T < 0 in every applicable cell")
    full = {ds: max(cell["R_size"] for (d, _), cell in cells.items() if d == ds) for ds in PROBE2_TABLES}
    for ds in PROBE2_TABLES:
        fulls = [k for k in app if k[0] == ds and app[k]["R_size"] == full[ds]]
        B.word("excluding the full blood-pressure cluster leaves the deficit unchanged or larger",
               fulls and all(Decimal(_signed3(T[k])) <= Decimal(_signed3(prim[ds])) for k in fulls), "t51",
               f"{ds}: printed T of every applicable cell with the largest excluded set (R_size {full[ds]}) "
               "is at most the printed primary T of t_final.json")
    part = [k for k in app if k[0] == "MIMIC" and 0 < app[k]["R_size"] < full["MIMIC"]]
    _need(len(part) == 1, f"partial exclusions on MIMIC: {part}")
    k = part[0]
    B.word("the partial exclusion on MIMIC at tau = ... makes it slightly smaller",
           Decimal(_signed3(T[k])) > Decimal(_signed3(prim["MIMIC"])), "t51",
           "printed T of the one applicable partial exclusion on MIMIC is above the printed primary T")
    others = [c for c in app if c[0] != "MIMIC" and 0 < app[c]["R_size"] < full[c[0]]]
    B.word("(the only partial exclusion that makes the deficit smaller is the one named)",
           all(Decimal(_signed3(T[c])) <= Decimal(_signed3(prim[c[0]])) for c in others), "t51",
           f"every other applicable partial exclusion ({', '.join(f'{d}|tau={t}' for d, t in sorted(others))}) has "
           "printed T at most the printed primary T of its table")
    B.add("redPartialTau", k[1], "t51", "the threshold of the one applicable cell MIMIC|tau=<t> with "
          "0 < R_size < the full cluster")
    B.add("redPartialT", _math(_signed3(T[k])), "t51",
          f"cells[MIMIC|tau={k[1]}].m1.observed_stat_mean_of_block_medians")
    # The value it is set against is printed by the existing macro faithTMimic (faith_macros.tex), from the same key.

    # Main text 4.4 (PA79): the 15-seed medians of Table 6 against T.
    r = tf["faithfulness_rho_medians_15seed"]["MIMIC"]
    d_med, p_med = r["SNI-D"]["rho_median"], r["TAP"]["rho_median"]
    for x in (d_med, p_med):
        _need(_hu(x, 3) == f"{x:.3f}", f"{x}: half-up gives {_hu(x, 3)}, the faithfulness table prints {x:.3f}")
    B.add("faithMedDMimic", _hu(d_med, 3), "tfinal", "faithfulness_rho_medians_15seed.MIMIC.SNI-D.rho_median")
    B.add("faithMedTapMimic", _hu(p_med, 3), "tfinal", "faithfulness_rho_medians_15seed.MIMIC.TAP.rho_median")
    B.word("On MIMIC the marginal median of D (...) is slightly above that of TAP (...), while T is negative",
           Decimal(_hu(d_med, 3)) > Decimal(_hu(p_med, 3)) and prim["MIMIC"] < 0, "tfinal",
           "printed median of SNI-D above that of TAP on MIMIC; faithfulness.MIMIC.T < 0")
    per_table = {}
    for ds in PROBE2_TABLES:
        cells15, seeds15 = tf["faithfulness_rho_medians_15seed"][ds]["n_cells"], tf["faithfulness"][ds]["n_seeds"]
        _need(_count(seeds15) and cells15 % seeds15 == 0, f"{ds}: {cells15} cells over {seeds15} seeds")
        per_table[ds] = cells15 // seeds15
    B.word("the twelve targets on which faithfulness is evaluated", set(per_table.values()) == {12}, "tfinal",
           "on each table, faithfulness_rho_medians_15seed.n_cells / faithfulness.n_seeds (seed-target cells "
           f"over seeds) = {per_table}; that the targets are continuous is checked against the schema in the build")

    # Online Resource 1, Sect. 6.2 (PA102): the GAIN sentence and the HyperImpute paragraph.
    r5 = docs["R5"][0]["facts"]["per_table"]["value"]["NHANES"]
    B.add("gainOneClassNhanes", _int(r5["runs_with_a_single_class_line"]), "R5",
          "facts.per_table.value.NHANES.runs_with_a_single_class_line")
    B.add("gainRunsNhanes", _int(r5["gain_runs"]), "R5", "facts.per_table.value.NHANES.gain_runs")

    d2 = docs["R2"][0]
    f2 = d2["facts"]
    B.add("hiGridRuns", _int(f2["hyperimpute_compared"]["value"]), "R2", "facts.hyperimpute_compared.value")
    runs = f2["fallback_runs"]["value"]
    B.word("two of the 285 HyperImpute runs", len(runs) == 2, "R2", "facts.fallback_runs has two runs")
    parsed = [RUN_NAME.fullmatch(x) for x in runs]
    _need(all(parsed), f"run names {runs}")
    cellset = {(p["ds"], p["mech"], p["rate"], p["method"]) for p in parsed}
    _need(len(cellset) == 1, f"the two runs are not in one cell: {sorted(cellset)}")
    ds, mech, rate, method = cellset.pop()
    B.word("both on CDC2022 under MCAR", (ds, mech, method) == ("CDC2022", "MCAR", "HyperImpute"), "R2",
           "the cell of the two runs")
    for p in parsed:
        det = [a.get("detail") for a in d2["assertions"]
               if a.get("detail") == [p["ds"], p["mech"], int(p["rate"]) / 100, int(p["seed"])]]
        _need(len(det) == 1, f"{p.group(0)}: no assertion records its table, mechanism, rate and seed")
    warn = d2["tables"]["fallback_warnings_in_logs"]
    limit = [p["seed"] for p in parsed if any(b.get("timed_out") and not b.get("failed") for b in warn[p.group(0)])]
    error = [p["seed"] for p in parsed if any(b.get("failed") and not b.get("timed_out") for b in warn[p.group(0)])]
    _need(len(limit) == 1 and len(error) == 1, f"limit {limit}, error {error}")
    B.add("hiFallbackRate", rate, "R2", "the rate in the names of facts.fallback_runs (<table>_<mech>_<rate>per_...)")
    B.add("hiFallbackSeedLimit", limit[0], "R2", "seed of the run whose log block has the timeout warning "
          "(tables.fallback_warnings_in_logs)")
    B.add("hiFallbackSeedError", error[0], "R2", "seed of the run whose log block has the failure warning "
          "(tables.fallback_warnings_in_logs)")
    B.add("otherMethodRuns", _int(f2["compared"]["value"]), "R2", "facts.compared.value")
    pm = d2["tables"]["per_method"]
    B.word("all ... grid runs of the other eight methods", len(pm) == 8 and "MeanMode" not in pm
           and sum(v["compared"] for v in pm.values()) == f2["compared"]["value"], "R2",
           "tables.per_method: eight methods besides MeanMode, whose compared runs add up to facts.compared")
    B.word("no other run matched", f2["equal_other_than_the_two"]["value"] == 0
           and {mth: v["equal"] for mth, v in pm.items() if v["equal"]} == {method: len(runs)}, "R2",
           "facts.equal_other_than_the_two.value is 0; in tables.per_method only HyperImpute has equal runs, "
           "the two")
    B.word("The run records do not mark a fallback", _assertion(d2, "not_marked")["holds"] is True, "R2",
           "assertion not_marked")
    B.add("hiFurtherLongRuns", _int(f2["n_over_600_further"]["value"]), "R2", "facts.n_over_600_further.value")
    lf = f2["longest_further"]
    B.add("hiLongestSec", _printed(lf, str(math.ceil(lf["value"])), "longest run"), "R2",
          "facts.longest_further.printed (raised to the whole second, rulings H1-13 point 3 and H1-14)")

    d1 = docs["R1"][0]
    f1 = d1["facts"]
    ch = f1["largest_printed_change_i"]["printed"]
    cell = _got(d1, "largest_change_cell")
    _need(len(cell) == 1, f"largest printed change in {len(cell)} cells")
    meth, col, now, new = cell[0]
    B.word("(HyperImpute, Macro-F1, ...)", (meth, col) == ("HyperImpute", "Macro-F1"), "R1",
           "the cell of the largest printed change (assertion largest_change_cell)")
    B.word("the largest change in a printed value is ...", _assertion(d1, "largest_change_ii")["holds"] is True,
           "R1", "the main-text panel has the largest change; assertion largest_change_ii: panel (ii) has none "
           "larger")
    B.word("the order of the methods is unchanged in every column of the average-rank tables",
           _assertion(d1, "orders")["detail"] == [], "R1", "assertion orders: no column of either panel changes")
    _need(str(abs(Decimal(new) - Decimal(now))) == ch, f"{now} to {new} is not a change of {ch}")
    B.add("hiSensChange", ch, "R1", "facts.largest_printed_change_i.printed")
    B.add("hiSensFrom", now, "R1", "assertion largest_change_cell: the printed value now")
    B.add("hiSensTo", new, "R1", "assertion largest_change_cell: the printed value with the two runs removed")
    for nm, key in (("hiNegShareNow", "hyperimpute_neg_r2_now"), ("hiNegShareNew", "hyperimpute_neg_r2_new")):
        n, of = f1[key]["value"]
        B.add(nm, _printed(f1[key], _hu(Fraction(_count(n), _count(of)) * 100, 0), key), "R1",
              f"facts.{key}.printed (half-up whole percent of value[0] / value[1])")
    B.word("so that this cell is summarized over three seeds", len(_assertion(d1, "three_seeds")["detail"]) == 3,
           "R1", "assertion three_seeds")

    # Main text 3.5 (PA130) and Online Resource 1, entry 1.1 (PA100): the de-leaking study.
    d3 = docs["R3"][0]
    f3 = d3["facts"]
    B.add("deleakSixMax", _printed(f3["six_max_abs"], _up(f3["six_max_abs"]["value"], 1), "six_max_abs"), "R3",
          "facts.six_max_abs.printed (upper bound, ruling H1-13)")
    B.add("deleakGainMax", _printed(f3["gain_max_abs"], _up(f3["gain_max_abs"]["value"], 1), "gain_max_abs"),
          "R3", "facts.gain_max_abs.printed (upper bound, ruling H1-13 point 3)")
    tab = _printed(f3["tabcsdi"], [_hu(v, 0) for v in f3["tabcsdi"]["value"]], "tabcsdi")
    B.add("deleakTabMimic", _math(tab[0]), "R3", "facts.tabcsdi.printed[0] (MIMIC)")
    B.add("deleakTabNhanes", _math(tab[1]), "R3", "facts.tabcsdi.printed[1] (NHANES)")
    hi = _printed(f3["hyperimpute_nhanes"], [_hu(v, 2) for v in f3["hyperimpute_nhanes"]["value"]],
                  "hyperimpute_nhanes")
    B.add("deleakHiWith", _math(hi[0]), "R3", "facts.hyperimpute_nhanes.printed[0] (all runs)")
    B.add("deleakHiWithout", _math(hi[1]), "R3", "facts.hyperimpute_nhanes.printed[1] (the two runs removed)")
    six = [a["detail"] for a in d3["assertions"] if a.get("id") == "six" and isinstance(a.get("detail"), list)]
    B.word("six of the eight baselines", len(six) == 1 and len(six[0]) == 6
           and len(_assertion(d3, "design")["detail"]) == 16, "R3", "assertions six and design")
    knn, tcs = _got(d3, "seeds")
    B.word("TabCSDI was run with a single seed there; TabCSDI was run there with one seed ... and KNN with two",
           knn == [2, 2] and tcs == [1, 1], "R3", "assertion seeds: [KNN, TabCSDI] on MIMIC and NHANES")
    B.word("includes two runs that returned a mean/mode fill", len(d3["tables"]["timeout_or_failure_warnings"]) == 2,
           "R3", "tables.timeout_or_failure_warnings; assertions d2_content and l5_content")

    # Online Resource 1, Sect. 6.1 (Appendix A2): the runs that store the number of rounds.
    d6 = docs["R6"][0]
    rr = d6["facts"]["runs_with_rounds"]["value"]
    B.add("roundsRecordedRuns", _int(sum(_count(x) for x in rr)), "R6", "sum of facts.runs_with_rounds.value")
    per = d6["tables"]["per_experiment"]
    B.word("in the ... runs of two check experiments that do, all three rounds were executed",
           len(rr) == 2 and len(per) == 2 and all(set(v["values"]) == {"3"} for v in per.values()), "R6",
           "tables.per_experiment: two experiments, every stored value 3")
    B.word("The run records of the experiments reported here do not store the number of rounds",
           _assertion(d6, "grid")["detail"] == [], "R6", "assertion grid: no grid record stores it")

    # Online Resource 1, Sect. 7 (Appendix A3): the machine and the run records.
    d7 = docs["R7"][0]
    f7 = d7["facts"]
    cpu = CPU_MODEL.fullmatch(str(f7["cpu_model"]["value"]))
    _need(cpu, f"CPU model {f7['cpu_model']['value']!r} is not an Intel Core model")
    B.add("envCpuModel", cpu["model"], "R7", "facts.cpu_model.value, the model after 'Intel(R) Core(TM)'")
    B.add("envLogicalCores", _int(f7["logical_cores"]["value"]), "R7", "facts.logical_cores.value")
    B.add("envMemoryGB", _printed(f7["memory_gb"], _hu(f7["memory_gb"]["value"], 0), "memory_gb"), "R7",
          "facts.memory_gb.printed (half-up, whole GB)")
    gpu = f7["gpu_name"]["value"]
    _need(len(gpu) == 1, f"GPU names {sorted(gpu)}")
    B.add("envGpuName", next(iter(gpu)), "R7", "the one key of facts.gpu_name.value")
    B.word("Only TabCSDI used the GPU", _got(d7, "gpu_methods") == ["TabCSDI"], "R7", "assertion gpu_methods")
    B.add("gridCommits", _int(f7["n_commits"]["value"]), "R7", "facts.n_commits.value")
    n_rec = _assertion(d7, "n")["detail"]
    B.word("All 2,565 records also flag the working tree as modified", f7["n_dirty"]["value"] == n_rec, "R7",
           "facts.n_dirty.value equals the number of records")
    B.add("gridRecords", _int(f7["n_dirty"]["value"]), "R7", "facts.n_dirty.value")

    # Online Resource 1, Sect. 2 (Appendix A8): the two CDC2022 files.
    f8 = docs["R8"][0]["facts"]
    for fname, stem in (("heart_2022_with_nans.csv", "cdcWithNans"), ("heart_2022_no_nans.csv", "cdcNoNans")):
        v = f8[fname]["value"]
        _need(re.fullmatch(r"[0-9a-f]{64}", str(v["sha256"])), f"{fname}: not a sha256")
        _printed(f8[fname], {"rows": _int(v["rows"]), "columns": _int(v["columns"]), "sha256": v["sha256"]}, fname)
        B.add(stem + "Rows", _int(v["rows"]), "R8", f"facts[{fname}].printed.rows")
        B.add(stem + "Cols", _int(v["columns"]), "R8", f"facts[{fname}].printed.columns")
        B.add(stem + "Sha", v["sha256"], "R8", f"facts[{fname}].printed.sha256")

    # Online Resource 1, Sect. 10.4 (Appendix A5): the one logged retry.
    d9 = docs["R9"][0]
    one = _got(d9, "one")
    B.word("one retry is logged: for the interaction proxy on MIMIC with host seed ..., the first candidate was "
           "refused and the second accepted, for the injection and for its null",
           len(one) == 1 and one[0][0] == "MIMIC" and one[0][2] == "interaction"
           and _got(d9, "both") == ["inj", "null"]
           and all(len(v) == 1 for v in _assertion(d9, "first_refused")["detail"].values()), "R9",
           "assertions one, both and first_refused (one refused candidate before the accepted one)")
    B.add("injRetryHostSeed", _int(one[0][1]), "R9", "assertion one: the host seed")

    # Main text 4.9 (PA54): MIMIC stays and patients (R10, a copy of P9-G1 F13).
    f10 = docs["R10"][0]["facts"]
    B.add("mimicStays", _int(f10["stays"]["value"]), "R10", "facts.stays.value")
    B.add("mimicPatients", _int(f10["patients"]["value"]), "R10", "facts.patients.value")
    test = _count(f10["test_stays"]["value"])
    B.add("mimicTestStays", _int(test), "R10", "facts.test_stays.value")
    lo, hi_ = f10["overlap_range"]["value"]
    B.add("mimicOverlapLo", _int(lo), "R10", "facts.overlap_range.value[0]")
    B.add("mimicOverlapHi", _int(hi_), "R10", "facts.overlap_range.value[1]")
    sh = _printed(f10["overlap_share_range"], [_hu(Fraction(_count(x), test) * 100, 1) for x in (lo, hi_)],
                  "overlap_share_range")
    B.add("mimicOverlapShareLo", sh[0], "R10", "facts.overlap_share_range.printed[0]")
    B.add("mimicOverlapShareHi", sh[1], "R10", "facts.overlap_share_range.printed[1]")
    B.word("in each of the five splits", _got(docs["R10"][0], "splits") == 5, "R10", "assertion splits")

    # Online Resource 1, entry 1.2 (PA134) and main text 3.5 (PA130): stopping rule and budget (R11).
    d11 = docs["R11"][0]
    f11 = d11["facts"]
    # The epoch caps of these runs (side-by-side probe, scan, 12 pairs) are macros. The configured budget of the
    # benchmark grid (200) and of the budget panel (800) are code constants, written as literals and checked
    # against the code when the manuscripts are built.
    tables, pseeds, caps = _got(d11, "probe_design")
    B.word("(NHANES and Concrete, two seeds each)", sorted(tables) == ["Concrete", "NHANES"] and len(pseeds) == 2,
           "R11", "assertion probe_design")
    low, high = caps
    _need(_got(d11, "cap200") == low, "the cap of the 12 pairs is not the lower probe cap")
    scaps = _got(d11, "scan_caps")
    _need(len(scaps) == 3 and scaps[0] == low and scaps[2] == high and low < scaps[1] < high,
          f"scan caps {scaps} against probe caps {caps}")
    B.add("capLow", _int(low), "R11", "the lower cap of assertion probe_design, equal to scan_caps[0] and to "
          "assertion cap200 (the cap of both arms of the 12 pairs)")
    B.add("capHigh", _int(high), "R11", "the upper cap of assertion probe_design, equal to scan_caps[2]")
    B.add("capMid", _int(scaps[1]), "R11", "the middle cap of assertion scan_caps")
    B.add("probeSeedOne", _int(pseeds[0]), "R11", "assertion probe_design: the first seed")
    B.add("probeSeedTwo", _int(pseeds[1]), "R11", "assertion probe_design: the second seed")
    stop_low = _by_statement(d11, f"cap {low}, rule on, NHANES seed {pseeds[0]}")
    stop_high = _by_statement(d11, f"cap {high}, rule on, NHANES seed {pseeds[0]}")
    e1, e2 = _got(d11, "epochs_s1"), _got(d11, "epochs_s2")
    _need(e1 == [stop_high, stop_low, low, high], f"seed 1 epochs {e1}")
    _need(len(e2) == 4 and e2[2:] == [low, high] and e2[0] < e2[1] < low, f"seed 2 epochs {e2}")
    B.add("probeStopAtLowCap", _int(stop_low), "R11", f"assertion stop: cap {low}, rule on, NHANES seed "
          f"{pseeds[0]}, epochs trained (steps minus one)")
    B.add("probeStopAtHighCap", _int(stop_high), "R11", f"assertion stop: cap {high}, rule on, NHANES seed "
          f"{pseeds[0]}, epochs trained (steps minus one)")
    B.add("probeSTwoEpochsA", _int(e2[0]), "R11", "assertion epochs_s2: the first early-stopped run")
    B.add("probeSTwoEpochsB", _int(e2[1]), "R11", "assertion epochs_s2: the second early-stopped run")
    for seed, eps, stem in ((pseeds[0], e1, "probeSOneRtwo"), (pseeds[1], e2, "probeSTwoRtwo")):
        for letter, ep in zip("ABCD", eps):
            key = f"r2_s{seed}_{ep}"
            fact = f11[key]
            p = _printed(fact, _hu(fact["value"], _places(str(fact.get("printed")))), key)
            B.add(stem + letter, _math(_plus(p)), "R11", f"facts.{key}.printed, with its sign")
    nine, twelve = _got(d11, "twelve")
    s123 = _got(d11, "seeds123")
    _need(s123 == list(range(s123[0], s123[-1] + 1)), f"seeds of the 12 pairs {s123}")
    B.add("sniPairsLowered", _int(nine), "R11", "assertion twelve: pairs in which disabling lowered SNI's R2")
    B.add("sniPairs", _int(twelve), "R11", "assertion twelve: the pairs")
    B.add("sniPairSeedFirst", _int(s123[0]), "R11", "assertion seeds123: the first seed")
    B.add("sniPairSeedLast", _int(s123[-1]), "R11", "assertion seeds123: the last seed")
    md = f11["mean_delta"]
    B.add("sniPairMeanDelta", _math(_printed(md, _hu(md["value"], 4), "mean_delta")), "R11",
          "facts.mean_delta.printed")
    B.word("in all four pairs (NHANES and Concrete, two seeds each) and lowered SNI's in nine of twelve "
           "(four tables, three seeds each", _got(d11, "four") == [4, 4] and _got(d11, "tables4") == 4
           and len(s123) == 3 and nine == 9 and twelve == 12, "R11", "assertions four, twelve, tables4, seeds123")
    B.word("in all eight pairs (NHANES and Concrete, seeds 1 and 2, caps of 200 and 800)",
           _got(d11, "eight") == [8, 8], "R11", "assertions eight and probe_design")
    B.word("(... cap of 200, run on GPU ...)", _got(d11, "cuda") == 2 * twelve, "R11",
           "assertion cuda: all 24 arms of the 12 pairs on cuda")
    for aid, phrase in (("rises_s1", "with seed 1, [R2] rises with the epochs actually trained"),
                        ("s2_order", "with seed 2 the two early-stopped runs do not follow that order"),
                        ("tab_above", "at 800 epochs TabCSDI was above SNI [on all] three tables"),
                        ("sni_concrete", "SNI's values were not monotone on Concrete"),
                        ("sni_cpu", "whereas the benchmark runs SNI on CPU"),
                        ("only_scan", "[SNI] was run beyond 200 epochs only in that scan"),
                        ("mar30", "Every run whose score is quoted in this entry uses the MAR 30% masks")):
        B.word(phrase, _assertion(d11, aid)["holds"] is True, "R11", f"assertion {aid}")
    sseed = _got(d11, "scan_seed")
    _need(len(sseed) == 1, f"scan seeds {sseed}")
    B.add("scanSeed", str(int(sseed[0])), "R11", "assertion scan_seed")
    _need(sorted(_got(d11, "scan_tables")) == sorted(t for t, _ in SCAN_TABLES), "scan tables")
    for meth, mstem in (("TabCSDI", "Tab"), ("SNI", "Sni")):
        for tname, tstem in SCAN_TABLES:
            for cap, cstem in ((low, "Low"), (high, "High")):
                key = f"scan_{meth}_{tname}_{cap}"
                p = _printed(f11[key], _hu(f11[key]["value"], 4), key)
                B.add(f"scan{mstem}{tstem}{cstem}", _math(p), "R11", f"facts.{key}.printed")
    key = f"scan_SNI_Concrete_{scaps[1]}"
    B.add("scanSniConcreteMid", _math(_printed(f11[key], _hu(f11[key]["value"], 4), key)), "R11",
          f"facts.{key}.printed")
    above, pairs = _got(d11, "p27")
    B.add("panelPairsAbove", _int(above), "R11", "assertion p27: pairs where 800 epochs scored above 200")
    B.add("panelPairs", _int(pairs), "R11", "assertion p27: the same-seed pairs")
    B.word("Across five seeds ... on six tables", _got(d11, "six_tables") == 6 and _got(d11, "five_seeds") == 5,
           "R11", "assertions six_tables and five_seeds")
    cdc = _got(d11, "cdc_rows")
    _need(len(cdc) == 1, f"CDC2022 panel rows {cdc}")
    B.add("panelCdcRows", _int(cdc[0]), "R11", "assertion cdc_rows")
    for nm, key in (("mimicTabLow", "mimic_tab_200"), ("mimicTabHigh", "mimic_tab_800"),
                    ("mimicSniLow", "mimic_sni_200")):
        B.add(nm, _math(_printed(f11[key], _hu(f11[key]["value"], 4), key)), "R11", f"facts.{key}.printed")
    return B


# ---------------------------------------------------------------------------
# Writing.
# ---------------------------------------------------------------------------
def render(B: Book) -> str:
    lines = []
    for name, value, src, key in B.macros:
        _, sha, rel = B.docs[src]
        lines.append(f"% {name}: {rel} sha256 {sha}; key: {key}")
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    lines.append("% Counts in words and directions the text states beside these numbers, asserted from the same "
                 "files:")
    for phrase, src, detail in B.words:
        lines.append(f"% asserted ({B.docs[src][2]}): {phrase}; {detail}")
    return "\n".join(lines) + "\n"


def build(out_path: Path = OUT, results: Path = RESULTS) -> tuple:
    docs = load(results)
    B = compute(docs)
    man = Path(results) / CHECKS / "MANIFEST.sha256"
    out = write_tex(out_path, render(B), provenance={
        "generator": "code_SNI/reporting/r2_text_macros.py",
        "readouts": (f"{', '.join(READOUTS.values())} in results/{CHECKS}, each checked against "
                     f"MANIFEST.sha256 (sha256 {_sha(man)})"),
        "read outside the readouts": "; ".join(f"{docs[k][2]} sha256 {docs[k][1]}" for k in OUTSIDE),
        "macros": f"{len(B.macros)}; statements asserted: {len(B.words)}",
        "code_SNI commit": runconfig.git_commit()})
    return out, B


# ---------------------------------------------------------------------------
# Self-test: the archive builds; every refusal fires. Writes only to a temporary directory.
# ---------------------------------------------------------------------------
def _mutate(docs: dict, src: str, fn) -> dict:
    d = copy.deepcopy(docs)
    fn(d[src][0])
    return d


def refusal_cases() -> list:
    """(label, source, mutation) for compute(); each must raise Refused."""
    def fact(name, key, value):
        def f(doc):
            doc["facts"][key][name] = value
        return f

    def probe_up(doc):
        doc["MIMIC"]["delta_median_10rep"] = doc["MIMIC"]["delta_median_5rep"] / 2

    def no_partial(doc):
        doc["cells"]["MIMIC|tau=0.7"]["applicable"] = False

    def tap_above(doc):
        r = doc["faithfulness_rho_medians_15seed"]["MIMIC"]
        r["TAP"]["rho_median"] = r["SNI-D"]["rho_median"] + 0.01

    def three_runs(doc):
        doc["facts"]["fallback_runs"]["value"] = doc["facts"]["fallback_runs"]["value"] + ["CDC2022_MCAR_30per_"
                                                                                         "HyperImpute_s8"]

    def short_sha(doc):
        doc["facts"]["heart_2022_no_nans.csv"]["value"]["sha256"] = "f5eddf47"

    def three_of_four(doc):
        for a in doc["assertions"]:
            if a.get("id") == "four":
                a["detail"]["got"] = [3, 4]

    return [("PA44: MIMIC deficit not larger with 10 permutations", "probe2", probe_up),
            ("PA45: no partial exclusion on MIMIC", "t51", no_partial),
            ("PA79: D median not above TAP", "tfinal", tap_above),
            ("PA102: longest run printed 1691", "R2", fact("printed", "longest_further", "1691")),
            ("PA102: three fallback runs", "R2", three_runs),
            ("A8: digest not 64 hex digits", "R8", short_sha),
            ("PA54: share printed 2.2", "R10", fact("printed", "overlap_share_range", ["2.2", "3.2"])),
            ("PA130: three of four pairs", "R11", three_of_four),
            ("PA37: no participant removed", "nhanes",
             lambda d: d["complete_case_destruction"].update(non_fasting_after=d["complete_case_destruction"]
                                                              ["non_fasting_before"]))]


def existing_macro_names(out_dir: Path, skip: str) -> set:
    names = set()
    for p in sorted(Path(out_dir).glob("*.tex")):
        if p.name != skip:
            names |= set(re.findall(r"\\(?:re)?newcommand\{?\\([A-Za-z]+)", p.read_text(encoding="utf-8")))
    return names


def _selftest() -> int:
    fails = []
    with tempfile.TemporaryDirectory() as td:
        out, B = build(Path(td) / "r2_text_macros.tex")
        text = out.read_text(encoding="utf-8")
        defined = re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", text, flags=re.M)
        if [n for n, _ in defined] != [m[0] for m in B.macros] or len(set(n for n, _ in defined)) != len(defined):
            fails.append("the written macros are not the computed ones, once each")
        clash = {n for n, _ in defined} & existing_macro_names(OUT.parent, OUT.name)
        if clash:
            fails.append(f"names already defined in other fragments: {sorted(clash)}")
        if any(v[:1] in "+-" for _, v in defined):
            fails.append("a signed value is not in math")
        docs = load(RESULTS)
        for label, src, fn in refusal_cases():
            try:
                compute(_mutate(docs, src, fn))
                fails.append(f"not refused: {label}")
            except Refused:
                pass
        # File level: a readout that no longer matches its manifest line, or that records a failed assertion.
        chk = Path(td) / "results"
        shutil.copytree(RESULTS / CHECKS, chk / CHECKS)
        for rel in OUTSIDE.values():
            (chk / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RESULTS / rel, chk / rel)
        p = chk / CHECKS / READOUTS["R7"]
        d = json.loads(p.read_text(encoding="utf-8"))
        d["assertions"][0]["holds"] = False
        p.write_text(json.dumps(d), encoding="utf-8")
        for label, reseal in (("manifest mismatch", False), ("failed assertion", True)):
            if reseal:
                man = chk / CHECKS / "MANIFEST.sha256"
                man.write_text("".join(f"{_sha(chk / CHECKS / ln.split('  ', 1)[1])}  {ln.split('  ', 1)[1]}\n"
                                       for ln in man.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
            try:
                load(chk)
                fails.append(f"not refused: {label}")
            except (Refused, ValueError):
                pass
    for f in fails:
        print("[FAIL]", f)
    print(f"[selftest] {len(B.macros)} macros, {len(B.words)} statements, "
          f"{len(refusal_cases()) + 2} refusal cases: {'PASS' if not fails else 'FAIL'}")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    out, B = build(a.out)
    print(f"[OK] wrote {out}: {len(B.macros)} macros, {len(B.words)} statements asserted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
