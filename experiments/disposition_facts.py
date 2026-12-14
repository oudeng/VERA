"""Collect, from summary-level result files, every number and data-determined
statement printed in the ESM section "Account of the prescribed analyses".

One entry per fact: the value, the text it is printed as, the source file(s),
the key or expression, and the kind of fact:

  read      a value read from a result file
  exported  a value written by a verdict script's opt-in exit
            (experiments/pilot_verdict.py, tests/t2d1_verdict.py --write-quantities)
  derived   computed here from exported or read values (stated how)
  count     a count made here over a result file or a source text
  record    a date or figure taken from a rule document or commit metadata
  equal     a number that must equal one printed elsewhere in the paper,
            checked here against that place

Universal statements ("all", "none", "the only", "in no family") are assertions:
if one fails, the script prints why and exits 1 without writing anything.
The 26-row interval table (prescribed and printed intervals) is assembled here
too, with the dagger and dash marks decided from the values.

Reads only the files of the ruled read list (P9-E6 ruling C9), the two verdict
outputs, docs/T25_pilot_decision_rule.md, and commit metadata through git.
Writes one file: results/R2_disposition/disposition_facts.json (or --out).

    env PYTHONHASHSEED=2025 python -B experiments/disposition_facts.py
    python -B experiments/disposition_facts.py --selftest        # temp dir only

--inventory-archive PATH and --out PATH exist for the scratch computation of
ruling C6c; the official output path refuses an inventory other than the archive.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
REPO_PAPER = CODE_ROOT.parent / "paper_R1"
R = CODE_ROOT / "results"
OUT_DEFAULT = R / "R2_disposition" / "disposition_facts.json"
INVENTORY_ARCHIVE = R / "T6_symmetry" / "perm_sni_comparison_inventory.json"
PILOT_Q = R / "R2_disposition" / "pilot_verdict_quantities.json"
T2D1_Q = R / "R2_disposition" / "t2d1_verdict_quantities.json"
GRID_AGG_ALGO = ("sha256 of the UTF-8 text made of one line '<sha256>  <path>\\n' per "
                 "results/P2_main_grid/*/metrics_summary.json file, path relative to "
                 "code_SNI, lines sorted by path")

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
         7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
         15: "fifteen", 19: "nineteen", 40: "forty"}


class FactError(Exception):
    """An assertion over the sources failed; nothing is written."""


def word(n: int) -> str:
    if n not in WORDS:
        raise FactError(f"no number word for {n}")
    return WORDS[n]


def s3(x: float) -> str:
    return f"{x:+.3f}"


def iv(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def wil(v: float) -> str:
    return "0" if v == 0 else ("1" if v == 1 else f"{v:.2f}")


def check(cond: bool, what: str) -> None:
    if not cond:
        raise FactError(what)


class Facts:
    def __init__(self, inventory: Path):
        self.facts: dict = {}
        self.inputs: dict = {}
        self.assertions: list = []
        self.inventory = inventory

    # ---- reading, with the sha256 of every file read
    def rel(self, p: Path) -> str:
        p = Path(p).resolve()
        for base, pre in ((CODE_ROOT, ""), (REPO_PAPER, "../paper_R1/")):
            try:
                return pre + str(p.relative_to(base))
            except ValueError:
                pass
        return str(p)

    def read_bytes(self, p: Path) -> bytes:
        b = Path(p).read_bytes()
        self.inputs[self.rel(p)] = hashlib.sha256(b).hexdigest()
        return b

    def text(self, p: Path) -> str:
        return self.read_bytes(p).decode("utf-8")

    def json(self, p: Path):
        return json.loads(self.read_bytes(p))

    def add(self, fid, value, text, kind, source, key, note=None):
        if fid in self.facts:
            raise FactError(f"duplicate fact id {fid}")
        src = [source] if isinstance(source, str) else list(source)
        self.facts[fid] = {"value": value, "text": text, "kind": kind,
                           "source": src, "key": key}
        if note:
            self.facts[fid]["note"] = note

    def holds(self, aid, statement, cond, detail=""):
        self.assertions.append({"id": aid, "statement": statement,
                                "holds": bool(cond), "detail": detail})
        check(cond, f"assertion {aid} failed: {statement} ({detail})")


def git_meta(commit: str) -> dict:
    out = subprocess.run(["git", "-C", str(CODE_ROOT), "show", "-s",
                          "--format=%H%x09%cI", commit],
                         capture_output=True, text=True, check=True).stdout.strip()
    full, when = out.split("\t")
    return {"commit": full, "committed": when}


# ======================================================================
# Lead and paragraph 1: benchmark statistics
# ======================================================================

def benchmark(F: Facts) -> None:
    js = R / "T4_stats/t45_stats.json"
    cs = R / "T4_stats/t45_pairs.csv"
    d = F.json(js)
    fams = d["families"]
    metric = {k: k.split("|")[-1] for k in fams}
    hib = {k: bool(f["higher_is_better"]) for k, f in fams.items()}
    n_nrmse = sum(1 for m in metric.values() if m == "cont_NRMSE")
    n_f1 = sum(1 for m in metric.values() if m == "cat_Macro-F1")
    F.holds("p1.metrics", "every family is on NRMSE or Macro-F1",
            n_nrmse + n_f1 == len(fams), f"{n_nrmse}+{n_f1} of {len(fams)}")
    F.holds("p1.n_families", "n_families equals the number of families",
            d["n_families"] == len(fams), f"{d['n_families']} vs {len(fams)}")
    F.add("p1.n_families", len(fams), str(len(fams)), "count", "results/T4_stats/t45_stats.json",
          "n_families (= len(families))")
    F.add("p1.n_nrmse", n_nrmse, str(n_nrmse), "count", "results/T4_stats/t45_stats.json",
          "families whose key ends in cont_NRMSE")
    F.add("p1.n_f1", n_f1, str(n_f1), "count", "results/T4_stats/t45_stats.json",
          "families whose key ends in cat_Macro-F1")
    F.add("p1.n_undefined", d["n_undefined"], str(d["n_undefined"]), "read",
          "results/T4_stats/t45_stats.json", "n_undefined")
    fr = [f["friedman_p"] for f in fams.values()]
    F.holds("p1.friedman_all", "the Friedman test gave p < 0.05 in all families",
            all(p is not None and p < 0.05 for p in fr), f"max p {max(fr):.3g}")
    seeds = {f.get("n_seeds") for f in fams.values()}
    F.holds("p1.five_seeds", "every family has five seeds", seeds == {5}, str(seeds))
    floor = 2 / 2 ** 5
    F.add("p1.p_floor", floor, f"{floor:g}", "derived", "results/T4_stats/t45_stats.json",
          "2 / 2**n_seeds with n_seeds = 5 (families.*.n_seeds)")
    sv = [s for f in fams.values() for s in f["sni_vs_baselines"]]
    raw = [s.get("wilcoxon_p") for s in sv]
    holm = [s.get("wilcoxon_p_holm") for s in sv]
    reached = sum(1 for p in raw + holm if p is not None and p < 0.05)
    F.holds("p1.no_signed_rank", "no signed-rank test reached 0.05, raw or Holm-corrected",
            reached == 0, f"{reached} reached; min raw {min(p for p in raw if p is not None)}")
    F.holds("p1.no_signed_rank_could", "no observed raw p is below the attainable floor",
            min(p for p in raw if p is not None) >= floor - 1e-12, "")

    # ---- the pair-level counts, from the CSV (Appendix C), cross-checked with the JSON
    fav = {"sni": 0, "base": 0, "zero": 0}
    ex = {"all": [0, 0], "cont_NRMSE": [0, 0], "cat_Macro-F1": [0, 0]}
    side_by_family: dict = {}
    groups: dict = {}
    n_rows = 0
    with open(cs, newline="") as fh:
        F.read_bytes(cs)
        for r in csv.DictReader(fh):
            n_rows += 1
            fam, h, m = r["family"], hib[r["family"]], metric[r["family"]]
            dlt = float(r["median_delta"])
            side = 0 if dlt == 0 else (1 if (dlt > 0) == h else -1)
            fav[{1: "sni", -1: "base", 0: "zero"}[side]] += 1
            side_by_family.setdefault(fam, []).append(side)
            g = groups.setdefault((r["baseline"], m), [0, 0])
            g[0] += side == 1
            g[1] += side == -1
            lo, hi = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE]-?\d+)?", r["median_ci95"])[:2]]
            if lo > 0 or hi < 0:
                idx = 0 if (lo > 0) == h else 1
                ex["all"][idx] += 1
                ex[m][idx] += 1
    js_fav = sum(1 for k, f in fams.items() for s in f["sni_vs_baselines"]
                 if s["median_delta"] != 0 and (s["median_delta"] > 0) == hib[k])
    F.holds("p1.csv_json_agree", "CSV and JSON give the same comparisons and the same SNI-side count",
            n_rows == len(sv) and js_fav == fav["sni"], f"rows {n_rows}/{len(sv)}, sni {fav['sni']}/{js_fav}")
    F.holds("p1.no_zero_delta", "no median paired difference is exactly zero", fav["zero"] == 0, str(fav["zero"]))
    src = "results/T4_stats/t45_pairs.csv"
    key = "median_delta (SNI minus baseline), side by families.*.higher_is_better of t45_stats.json"
    F.add("p1.n_comparisons", n_rows, str(n_rows), "count", src, "rows")
    F.add("p1.fav_sni", fav["sni"], str(fav["sni"]), "count", src, key)
    F.add("p1.fav_base", fav["base"], str(fav["base"]), "count", src, key)
    k2 = "median_ci95 excludes zero; side by higher_is_better"
    F.add("p1.excl", sum(ex["all"]), str(sum(ex["all"])), "count", src, k2)
    F.add("p1.excl_sni", ex["all"][0], str(ex["all"][0]), "count", src, k2)
    F.add("p1.excl_base", ex["all"][1], str(ex["all"][1]), "count", src, k2)
    F.add("p1.excl_nrmse_sni", ex["cont_NRMSE"][0], str(ex["cont_NRMSE"][0]), "count", src, k2 + ", NRMSE")
    F.add("p1.excl_nrmse_base", ex["cont_NRMSE"][1], str(ex["cont_NRMSE"][1]), "count", src, k2 + ", NRMSE")
    F.add("p1.excl_f1_sni", ex["cat_Macro-F1"][0], str(ex["cat_Macro-F1"][0]), "count", src, k2 + ", Macro-F1")
    F.add("p1.excl_f1_base", ex["cat_Macro-F1"][1], str(ex["cat_Macro-F1"][1]), "count", src, k2 + ", Macro-F1")

    all_sni = sorted(k for k, s in side_by_family.items() if all(x == 1 for x in s))
    all_base = sorted(k for k, s in side_by_family.items() if all(x == -1 for x in s))
    F.holds("p1.all8_sni_mnar_f1", "every family favoring SNI against all eight is Macro-F1 under MNAR",
            all(k.split("|")[1] == "MNAR" and k.endswith("cat_Macro-F1") for k in all_sni), "; ".join(all_sni))
    F.add("p1.all8_sni", len(all_sni), word(len(all_sni)), "count", src,
          "families in which all eight sides favor SNI", note="; ".join(all_sni))
    F.holds("p1.no_family_all8_base", "in no family do all eight sides favor the baselines",
            len(all_base) == 0, "; ".join(all_base))

    # ---- equivalence (JSON)
    tost = [(k, s.get("tost") or {}) for k, f in fams.items() for s in f["sni_vs_baselines"]]
    defined = [t for _, t in tost if t.get("equivalent") is not None]
    met = sum(1 for t in defined if t["equivalent"])
    zero_margin = sorted(k for k, f in fams.items() if f.get("tost_margin") == 0)
    F.add("p1.tost_met", met, str(met), "count", "results/T4_stats/t45_stats.json",
          "families.*.sni_vs_baselines.*.tost.equivalent is true")
    F.add("p1.tost_defined", len(defined), str(len(defined)), "count", "results/T4_stats/t45_stats.json",
          "families.*.sni_vs_baselines.*.tost.equivalent is not null")
    F.add("p1.zero_margin_families", len(zero_margin), word(len(zero_margin)), "count",
          "results/T4_stats/t45_stats.json", "families.*.tost_margin == 0", note="; ".join(zero_margin))
    zm = [s for k in zero_margin for s in fams[k]["sni_vs_baselines"]]
    F.holds("p1.zero_margin_undefined", "the zero-margin family's comparisons are exactly the undefined ones",
            all((s.get("tost") or {}).get("equivalent") is None for s in zm)
            and len(zm) + len(defined) == len(sv), f"{len(zm)} + {len(defined)} vs {len(sv)}")
    F.add("p1.zero_margin_comparisons", len(zm), word(len(zm)), "count", "results/T4_stats/t45_stats.json",
          "len(sni_vs_baselines) of the zero-margin family")

    # ---- 16 groups: majority side against the main text's average-rank table
    from reporting.table_avg_rank_r1 import build_table          # pure function
    from stats.aggregate_grid import load_runs                   # reads metrics_summary.json only
    grid = Path(d["grid"])
    grid = grid if grid.is_absolute() else CODE_ROOT / grid
    F.holds("p1.grid_path", "the statistics were computed on results/P2_main_grid",
            grid.resolve() == (R / "P2_main_grid").resolve(), str(d["grid"]))
    runs = load_runs(grid)
    table, _diag = build_table(runs)
    lab = {"cont_NRMSE": "NRMSE", "cat_Macro-F1": "Macro-F1"}
    detail, agree = [], 0
    for (b, m), (ns, nb) in sorted(groups.items()):
        maj = "SNI" if ns > nb else ("baseline" if nb > ns else "tie")
        rs, rb = float(table.loc["SNI", lab[m]]), float(table.loc[b, lab[m]])
        tab = "SNI" if rs < rb else ("baseline" if rb < rs else "tie")
        agree += maj == tab
        detail.append({"baseline": b, "metric": lab[m], "sni_side": ns, "baseline_side": nb,
                       "majority": maj, "rank_sni": rs, "rank_baseline": rb, "table_side": tab})
    F.holds("p1.groups_16", "for each of the eight baselines on both metrics the majority side is "
            "the side of the average-rank table", agree == len(groups) == 16, f"{agree}/{len(groups)}")
    # the ranks the function gives, against the values printed in the fragment
    frag = CODE_ROOT / "reporting/out/tab_avg_rank_r1.tex"
    body = [ln for ln in F.text(frag).splitlines() if not ln.lstrip().startswith("%")]
    head = next(ln for ln in body if ln.startswith("Method &"))
    cols = [re.sub(r"\s*\$\\(?:downarrow|uparrow)\$", "", c).strip()
            for c in head.replace("\\\\", "").split("&")]
    printed = {}
    for ln in body:
        cells = [c.strip() for c in ln.replace("\\\\", "").split("&")]
        if len(cells) == len(cols) and cells[0] != "Method":
            printed[re.sub(r"\$\^\{[^}]*\}\$", "", cells[0]).replace("/", "")] = dict(zip(cols, cells))
    compared = mism = 0

    def as_printed(col, v):
        # the generator's own formats (reporting/table_avg_rank_r1.py): ranks with two
        # decimals; the divergence-rate column as a whole percentage (P9-E6 ruling C11)
        return rf"{100 * v:.0f}\%" if col == "Neg.-$R^2$" else f"{v:.2f}"
    for meth in table.index:
        for col in table.columns:
            if col in cols and meth in printed:
                compared += 1
                mism += as_printed(col, float(table.loc[meth, col])) != printed[meth][col]
    F.holds("p1.avg_rank_printed", "the ranks from build_table equal the printed average-rank table",
            mism == 0 and compared >= 2 * 9, f"{compared} cells compared, {mism} differ")
    F.add("p1.groups", agree, str(agree), "count",
          ["results/T4_stats/t45_pairs.csv", "results/P2_main_grid/*/metrics_summary.json",
           "reporting/out/tab_avg_rank_r1.tex"],
          "majority side per (baseline, metric) vs reporting.table_avg_rank_r1.build_table("
          "stats.aggregate_grid.load_runs(grid))", note=json.dumps(detail))
    files = sorted(glob.glob(str(R / "P2_main_grid/*/metrics_summary.json")))
    text = "".join(f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {Path(p).relative_to(CODE_ROOT)}\n"
                   for p in files)
    F.grid = {"files": len(files), "aggregate_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "algorithm": GRID_AGG_ALGO, "runs_loaded": int(len(runs))}


# ======================================================================
# Paragraph 2 and the interval table
# ======================================================================

def intervals(F: Facts) -> list:
    from experiments.t51_cluster_stats import seed_boot_ci_T   # the generators' own function
    e15 = F.json(R / "T5_stats/t51_expanded_15seed.json")["families"]
    c5 = F.json(R / "T5_stats/t51_cluster_stats.json")["families"]
    p2 = F.json(R / "T5_probe2/probe2_summary.json")["families"]
    tf = F.json(R / "T5_stats/t_final.json")
    red = F.json(R / "T5_stats/t51_redundancy_sensitivity.json")["cells"]
    tfp2 = tf["probe2_sensitivity"]["families"]

    def nseeds(f):
        return f.get("n_seeds") or (f.get("m1") or {}).get("n_blocks")

    rows = []

    def add(name, seeds, m2, pr, psrc, prsrc, where):
        rows.append({"row": len(rows) + 1, "comparison": name, "seeds": seeds,
                     "prescribed": [float(m2[0]), float(m2[1])],
                     "printed": None if pr is None else [float(pr[0]), float(pr[1])],
                     "prescribed_source": psrc, "printed_source": prsrc, "printed_where": where})

    for fam, name in (("faithfulness|MIMIC", "Faithfulness, MIMIC"),
                      ("faithfulness|eICU", "Faithfulness, eICU"),
                      ("noprior_faithfulness|MIMIC", "Faithfulness, no-prior control, MIMIC"),
                      ("noprior_faithfulness|eICU", "Faithfulness, no-prior control, eICU")):
        a, b = fam.split("|")
        add(name, nseeds(e15[fam]), e15[fam]["m2_ci95"], tf[a][b]["ci95_T"],
            f"results/T5_stats/t51_expanded_15seed.json: families.{fam}.m2_ci95",
            f"results/T5_stats/t_final.json: {a}.{b}.ci95_T", "reporting/out/tab_faithfulness.tex")
    for fam, name, pr, where in (
            ("faithfulness|MIMIC", "Faithfulness, MIMIC", None, None),
            ("faithfulness|eICU", "Faithfulness, eICU", None, None),
            ("noprior_faithfulness|eICU", "Faithfulness, no-prior control, eICU", None, None),
            ("recovery|pilot", "Synthetic recovery", ("recovery", "D_vs_TAP"),
             "results/T5_stats/t_final.json (the data source of the main text's figure 3)"),
            ("noprior_recovery|pilot", "Synthetic recovery, no-prior control", ("noprior_recovery",),
             "../paper_R1/main/paperY_main.tex")):
        x = tf
        for k in pr or ():
            x = x[k]
        add(name, nseeds(c5[fam]), c5[fam]["m2_ci95"], x["ci95_T"] if pr else None,
            f"results/T5_stats/t51_cluster_stats.json: families.{fam}.m2_ci95",
            ("results/T5_stats/t_final.json: " + ".".join(pr) + ".ci95_T") if pr else None, where)
    for var, ds in (("SNI", "MIMIC"), ("NoPrior", "MIMIC"), ("SNI", "eICU"), ("NoPrior", "eICU")):
        for tau in ("0.6", "0.7", "0.8"):
            key = f"{var}|{ds}|tau={tau}"
            g = tfp2[key]
            med = {int(k): [v] for k, v in g["aggregates"]["seed_medians"].items()}
            lo, hi = seed_boot_ci_T(med)            # as reporting/esm_probe2.py build()
            check(p2[key]["m2_ci95"] == g["m2_ci95"], f"probe2 m2 differs from t_final copy: {key}")
            nm = ("Repeat-draw replication, SNI, " if var == "SNI" else
                  "Repeat-draw replication, no-prior control, ") + f"{ds}, $\\tau = {tau}$"
            add(nm, nseeds(p2[key]), p2[key]["m2_ci95"], [lo, hi],
                f"results/T5_probe2/probe2_summary.json: families.{key}.m2_ci95",
                f"seed_boot_ci_T over results/T5_stats/t_final.json: probe2_sensitivity.families.{key}"
                ".aggregates.seed_medians (as reporting/esm_probe2.py)", "reporting/out/sec_esm_probe2.tex")
    for ds, tau in (("MIMIC", "0.5"), ("MIMIC", "0.6"), ("MIMIC", "0.7"), ("eICU", "0.5"), ("eICU", "0.6")):
        key = f"{ds}|tau={tau}"
        c = red[key]
        check(bool(c.get("m1")), f"redundancy cell without m1: {key}")
        med = {int(k): [v] for k, v in c["aggregates"]["seed_medians"].items()}
        lo, hi = seed_boot_ci_T(med)                # as reporting/esm_detail_tables.py
        add(f"Redundancy sensitivity, {ds}, $\\tau = {tau}$", c.get("n_seeds"), c["m2_ci95"], [lo, hi],
            f"results/T5_stats/t51_redundancy_sensitivity.json: cells.{key}.m2_ci95",
            f"seed_boot_ci_T over results/T5_stats/t51_redundancy_sensitivity.json: cells.{key}"
            ".aggregates.seed_medians (as reporting/esm_detail_tables.py)", "reporting/out/sec_esm_r1.tex")
    applicable = sorted(k for k, c in red.items() if c.get("m1"))
    check(len(applicable) == 5, f"redundancy cells with an exact test: {applicable}")

    F.holds("tab.rows", "the interval table has 26 rows", len(rows) == 26, str(len(rows)))
    F.holds("tab.seeds_known", "every row has a seed count", all(isinstance(r["seeds"], int) for r in rows),
            str([r["seeds"] for r in rows]))
    expect = [15] * 4 + [5] * 5 + [15] * 12
    F.holds("tab.seeds", "rows 1-21 have the seed counts of Appendix A3",
            [r["seeds"] for r in rows[:21]] == expect, str([r["seeds"] for r in rows]))

    # marks, from the values
    def norm(s):
        return re.sub(r"\s+", "", s.replace("$", "").replace("\\,", "").replace("{", "").replace("}", ""))
    texts = {}
    for r in rows:
        r["prescribed_text"] = iv(*r["prescribed"])
        if r["printed"] is None:
            r["printed_text"], r["mark"] = None, "dash"
            continue
        r["printed_text"] = iv(*r["printed"])
        inc_m2 = r["prescribed"][0] <= 0 <= r["prescribed"][1]
        inc_pr = r["printed"][0] <= 0 <= r["printed"][1]
        r_m2 = float(f"{r['prescribed'][0]:.3f}") <= 0 <= float(f"{r['prescribed'][1]:.3f}")
        r_pr = float(f"{r['printed'][0]:.3f}") <= 0 <= float(f"{r['printed'][1]:.3f}")
        check((inc_m2, inc_pr) == (r_m2, r_pr), f"rounding changes zero inclusion in row {r['row']}")
        check(not (inc_pr and not inc_m2), f"row {r['row']}: printed includes zero, prescribed does not")
        r["mark"] = "dagger" if (inc_m2 and not inc_pr) else ""
        # the printed interval, at the place that prints it
        w = r["printed_where"]
        if w.startswith("results/"):
            r["printed_found"] = "same key as the figure's data source"
            continue
        p = (REPO_PAPER / w[len("../paper_R1/"):]) if w.startswith("../paper_R1/") else CODE_ROOT / w
        if w not in texts:
            texts[w] = norm("\n".join(ln for ln in F.text(p).splitlines() if not ln.lstrip().startswith("%")))
        lo, hi = r["printed_text"][1:-1].split(", ")
        pats = {f"[{a},{b}]" for a in (lo, lo.lstrip("+")) for b in (hi, hi.lstrip("+"))}
        found = any(q in texts[w] for q in pats)
        check(found, f"row {r['row']}: printed interval {r['printed_text']} not found in {w}")
        r["printed_found"] = w
    n_both = sum(1 for r in rows if r["printed"] is not None)
    dash = [r["row"] for r in rows if r["mark"] == "dash"]
    dag = [r["row"] for r in rows if r["mark"] == "dagger"]
    F.holds("tab.dash_rows", "the rows without a printed interval are rows 5-7", dash == [5, 6, 7], str(dash))
    F.holds("p2.all_mimic", "every row in which the two differ on zero is on MIMIC",
            all("MIMIC" in rows[i - 1]["comparison"] for i in dag), str(dag))
    F.add("p2.n_both", n_both, str(n_both), "count", "interval table (this file)", "rows with both intervals")
    F.add("tab.n_dash", len(dash), word(len(dash)), "count", "interval table (this file)", "rows marked dash",
          note=str(dash))
    F.add("p2.n_differ", len(dag), word(len(dag)), "count", "interval table (this file)",
          "rows where the prescribed interval includes zero and the printed one does not", note=str(dag))
    by = {r["row"]: r for r in rows}
    for fid, n in (("p2.faith", 1), ("p2.repeat08", 12), ("p2.red05", 22), ("p2.red06", 23)):
        F.add(fid + ".prescribed", by[n]["prescribed"], by[n]["prescribed_text"], "read",
              by[n]["prescribed_source"].split(":")[0], by[n]["prescribed_source"].split(": ", 1)[1])
        F.add(fid + ".printed", by[n]["printed"], by[n]["printed_text"],
              "read" if n == 1 else "derived", by[n]["printed_source"].split(":")[0]
              if n == 1 else by[n]["printed_where"], by[n]["printed_source"])
    F.holds("p2.same_at_both", "tau 0.5 and 0.6 give the same prescribed and the same printed interval",
            by[22]["prescribed"] == by[23]["prescribed"] and by[22]["printed_text"] == by[23]["printed_text"],
            f"{by[22]['printed']} vs {by[23]['printed']}")
    F.add("macro.faith_mimic_prescribed", by[1]["prescribed"], by[1]["prescribed_text"], "read",
          "results/T5_stats/t51_expanded_15seed.json", "families.faithfulness|MIMIC.m2_ci95",
          note="the interval of the main-text sentence (Appendix A4 item 4); row 1 of the interval table")
    m = git_meta("a3335b1")
    F.add("p2.date", m["committed"][:10], m["committed"][:10], "record", "git: code_SNI a3335b1",
          "commit date (+09:00): the change to the seed-only interval of T", note=json.dumps(m))
    return rows


# ======================================================================
# Paragraphs 3 to 7
# ======================================================================

T25_LINES = [  # (rule text that must occur once in docs/T25_pilot_decision_rule.md, constant, value)
    ("`Δ ≥ −0.02`, **or** the paired test is not significant (`p ≥ 0.05`).", "GO_MARGIN", -0.02),
    ("15 cells with a two-sided Wilcoxon signed-rank test at α = 0.05.", "ALPHA", 0.05),
    ("* axis C: SNI-D's total wall-clock (impute + audit) ≤ **50 %** of `A_best`'s", "COST_FRACTION", 0.50),
    ("Median pairwise cross-seed Spearman of SNI-D (axis B) **< 0.5**.", "STABILITY_FLOOR", 0.50),
]
T25_TIERS = ["`Δ ≥ −0.02`, **or** the paired test is not significant (`p ≥ 0.05`).",
             "`Δ < −0.02` **and** `p < 0.05`, **but both**:",
             "`Δ < −0.02` and `p < 0.05` and the CONDITIONAL GO conditions do not both hold."]
SCRIPT_BRANCHES = ["if delta >= GO_MARGIN or (np.isfinite(p) and p >= ALPHA):",
                   "if ratio <= COST_FRACTION and axis_d_favours_sni:"]


def pilot(F: Facts) -> None:
    q = F.json(PILOT_Q)
    src = "results/R2_disposition/pilot_verdict_quantities.json"
    c = q["constants"]
    rule = CODE_ROOT / "docs/T25_pilot_decision_rule.md"
    rt = F.text(rule).splitlines()
    script = CODE_ROOT / "experiments/pilot_verdict.py"
    st = script.read_text(encoding="utf-8").splitlines()
    side = {"rule": [], "script": []}
    for line, const, val in T25_LINES:
        hits = [i for i, x in enumerate(rt, 1) if x.strip() == line]
        check(len(hits) == 1, f"T25 rule line not found once: {line}")
        check(c[const] == val, f"constant {const} = {c[const]} differs from the rule ({val})")
        side["rule"].append({"line": hits[0], "text": line, "constant": const, "value": val})
    for line in T25_TIERS:
        hits = [i for i, x in enumerate(rt, 1) if x.strip() == line]
        check(len(hits) == 1, f"T25 tier line not found once: {line}")
        side["rule"].append({"line": hits[0], "text": line})
    for line in SCRIPT_BRANCHES:
        hits = [i for i, x in enumerate(st, 1) if x.strip() == line]
        check(len(hits) == 1, f"pilot_verdict branch not found once: {line}")
        side["script"].append({"line": hits[0], "text": line})
    check(q["returned_at"] == "independent stability condition" and q["verdict"] == "NO-GO (independent)",
          f"unexpected verdict {q.get('verdict')} / {q.get('returned_at')}")
    delta, p, ratio = q["delta"], q["wilcoxon_p"], q["cost_ratio"]
    go = delta >= c["GO_MARGIN"] or p >= c["ALPHA"]
    cond = (not go) and ratio <= c["COST_FRACTION"] and q["axis_d_favours_sni"]
    axis_a = "GO" if go else ("CONDITIONAL GO" if cond else "NO-GO")
    steps = [f"GO needs delta >= {c['GO_MARGIN']} or p >= {c['ALPHA']}: delta = {delta:.4f}, p = {p:.5f} -> {go}",
             f"CONDITIONAL GO needs the cost ratio <= {c['COST_FRACTION']} and the axis-D condition: "
             f"ratio = {ratio:.2f}, axis D = {q['axis_d_favours_sni']} -> {cond}",
             f"neither holds -> {axis_a}"]
    F.holds("p3.axis_a_nogo", "applied as committed, the recovery axis alone also gives no-go",
            axis_a == "NO-GO", "; ".join(steps))
    F.holds("p3.independent_nogo", "the stability condition gives the independent no-go",
            q["stability_median_rho"] < c["STABILITY_FLOOR"], f"{q['stability_median_rho']:.4f}")
    lower = sum(1 for x in q["paired_cells"] if x["diff"] < 0)
    F.holds("p3.lower_all", "the attention matrix is lower in every paired cell",
            lower == q["n_paired"] == len(q["paired_cells"]), f"{lower} of {q['n_paired']}")
    F.add("p3.delta", -delta, f"{-delta:.3f}", "exported", src, "-delta (A_best - A_SNI)")
    F.add("p3.p", p, f"{p:.5f}", "exported", src, "wilcoxon_p")
    F.add("p3.n_cells", q["n_paired"], word(q["n_paired"]), "exported", src, "n_paired")
    F.add("p3.n_lower", lower, word(lower), "derived", src, "count of paired_cells with diff < 0")
    F.add("p3.ratio", ratio, f"{ratio:.1f}", "exported", src, "cost_ratio")
    F.add("p3.rho", q["stability_median_rho"], f"{q['stability_median_rho']:.2f}", "exported", src,
          "stability_median_rho")
    F.add("p3.outcome", "no-go", "no-go", "derived", [src, "docs/T25_pilot_decision_rule.md"],
          "verdict (exported) and the recovery-axis tiers (derived)",
          note="exported: " + q["verdict"] + "; derived for the recovery axis: " + axis_a)
    F.pilot_derivation = {
        "rule_lines": side["rule"], "script_lines_not_executed": side["script"],
        "derivation": steps,
        "fact": ("pilot_verdict.py returned at the independent stability condition; its recovery-axis "
                 "branches were not executed. The recovery-axis outcome above is derived here from the "
                 "quantities the script computed, by the committed rule.")}


def device(F: Facts) -> None:
    q = F.json(T2D1_Q)
    src = "results/R2_disposition/t2d1_verdict_quantities.json"
    cond = q["conditions"]
    F.holds("p4.first_two", "C1 and C2 held, C3 failed",
            cond == {"C1": True, "C2": True, "C3": False}, json.dumps(cond))
    rows = {(r["dataset"], r["metric"]): r for r in q["c3_rows"]}
    r2, nr = rows[("MIMIC", "cont_R2")], rows[("MIMIC", "cont_NRMSE")]
    F.add("p4.r2_diff", r2["diff"], f"{r2['diff']:.3f}", "exported", src, "c3_rows[MIMIC, cont_R2].diff")
    F.add("p4.r2_tol", r2["tol"], f"{r2['tol']:.3f}", "exported", src, "c3_rows[MIMIC, cont_R2].tol")
    F.add("p4.nrmse_record", [nr["diff"], nr["tol"]], f"{nr['diff']:.5f} against {nr['tol']:.5f}",
          "exported", src, "c3_rows[MIMIC, cont_NRMSE].diff, .tol",
          note=f"not printed (ruling C4); absolute fallback {nr['abs_fallback']}, passed {nr['passed']}")
    failing = [f"{k[0]} {k[1]}" for k, r in rows.items() if not r["passed"]]
    F.holds("p4.c3_fails_mimic_only", "the failing C3 rows are the two MIMIC rows",
            sorted(failing) == ["MIMIC cont_NRMSE", "MIMIC cont_R2"], str(failing))


def records(F: Facts) -> None:
    t42 = CODE_ROOT / "docs/T42_leakage_rules.md"
    lines = F.text(t42).splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("## Addendum (2026-08-29b)"))
    end = next((i for i, x in enumerate(lines) if x.startswith("## Addendum (2026-12-")), len(lines))

    def one(pat, lo=0, hi=None):
        hits = [(i + 1, x) for i, x in enumerate(lines[lo:hi], lo) if re.search(pat, x)]
        check(len(hits) == 1, f"T42 record {pat!r}: {len(hits)} lines")
        return hits[0]

    ln, x = one(r"The recomputation decision for this axis was fixed on 2026-08-29", 0, start)
    F.add("p5.date", "2026-08-29", "2026-08-29", "record", "docs/T42_leakage_rules.md",
          f"line {ln}", note=x.strip())
    ln, x = one(r"On 2026-08-29 the first author terminated the run", start, end)
    F.add("p5.stop_date", "2026-08-29", "the same day", "record", "docs/T42_leakage_rules.md",
          f"line {ln}", note=x.strip())
    ln, x = one(r"completed 5 of 138 cases", start, end)
    m = re.search(r"completed (\d+) of (\d+) cases", x)
    F.add("p5.done", int(m.group(1)), m.group(1), "record", "docs/T42_leakage_rules.md", f"line {ln}",
          note=x.strip())
    F.add("p5.total", int(m.group(2)), m.group(2), "record", "docs/T42_leakage_rules.md", f"line {ln}")
    ln, x = one(r"≈ 4\.9 days", start, end)
    F.add("p5.days", 4.9, re.search(r"≈ (\d+\.\d) days", x).group(1), "record",
          "docs/T42_leakage_rules.md", f"line {ln}", note=x.strip())

    t4f = CODE_ROOT / "docs/T4F_score_verdict_rule.md"
    hits = [(i, x) for i, x in enumerate(F.text(t4f).splitlines(), 1)
            if x.startswith("## RETIRED") and "2026-08-30" in x]
    check(len(hits) == 1, "T4F retirement heading")
    F.add("s18.retired", "2026-08-30", "2026-08-30", "record", "docs/T4F_score_verdict_rule.md",
          f"line {hits[0][0]}", note=hits[0][1])

    t53 = CODE_ROOT / "docs/T53_input_correction_rules.md"
    hits = [(i, x) for i, x in enumerate(F.text(t53).splitlines(), 1) if "returned SCOPED-DEFECT" in x]
    check(len(hits) == 1, "T53 first-run record")
    F.add("u2.first_run", "SCOPED-DEFECT", "a defect confined to the baseline family's inputs", "record",
          "docs/T53_input_correction_rules.md", f"line {hits[0][0]}", note=hits[0][1].strip())

    ir = CODE_ROOT / "docs/ir_status_declarations.json"
    check("cross-class ranking removed from text and table" in F.text(ir), "status-declarations phrase")
    meta = {c: git_meta(c) for c in ("62a2248", "be6287f", "358ee30")}
    what = {"62a2248": "implements the decision: protocol-class blocks in reporting/table_impute_predict.py, "
                       "never ranked across the class boundary",
            "be6287f": "writes the phrase 'cross-class ranking removed from text and table' into "
                       "docs/ir_status_declarations.json",
            "358ee30": "changes only the path prefix of that line"}
    F.add("p7.date", meta["62a2248"]["committed"][:10], meta["62a2248"]["committed"][:10], "record",
          "git: code_SNI 62a2248", "commit date (+09:00) of the implementation (ruling C2)",
          note=json.dumps([dict(meta[c], did=what[c]) for c in ("62a2248", "be6287f", "358ee30")]))


def leakage(F: Facts) -> None:
    d = F.json(R / "T4_leakage/t42_confirmatory.json")
    src = "results/T4_leakage/t42_confirmatory.json"
    for tag, k in (("conf", "confirmatory_6"), ("pool", "pooled_gen3_9")):
        x = d["mcnemar_D_vs_TAP"][k]
        F.holds(f"p6.{tag}.d_only_zero", "the attention matrix detected none that TAP missed",
                x["D_only"] == 0, str(x["D_only"]))
        F.add(f"p6.{tag}.tap_only", x["TAP_only"], word(x["TAP_only"]), "read", src, f"mcnemar_D_vs_TAP.{k}.TAP_only")
        F.add(f"p6.{tag}.d_only", x["D_only"], "none", "read", src, f"mcnemar_D_vs_TAP.{k}.D_only")
        F.add(f"p6.{tag}.p", x["p_two_sided"], f"{x['p_two_sided']:g}", "read", src, f"mcnemar_D_vs_TAP.{k}.p_two_sided")
        F.add(f"p6.{tag}.pairs", x["n_pairs"], word(x["n_pairs"]), "read", src, f"mcnemar_D_vs_TAP.{k}.n_pairs")
    c = F.json(R / "T5_stats/t51_cluster_stats.json")["leakage_mcnemar_by_condition"]
    nz = {k: v for k, v in c.items() if v.get("a_only", 0) + v.get("b_only", 0) > 0}
    F.holds("p6.only_interaction", "only the interaction class has discordant pairs, all TAP alone (b)",
            list(nz) == ["interaction"] and nz["interaction"].get("a_only", 0) == 0, json.dumps(list(nz)))
    x = nz["interaction"]
    F.add("p6.class.tap_only", x["b_only"], word(x["b_only"]), "read",
          "results/T5_stats/t51_cluster_stats.json", "leakage_mcnemar_by_condition.interaction.b_only (b = TAP)")
    pc = x.get("p_two_sided", x.get("p"))
    F.add("p6.class.p", pc, f"{pc:g}", "read",
          "results/T5_stats/t51_cluster_stats.json", "leakage_mcnemar_by_condition.interaction.p_two_sided")
    main = REPO_PAPER / "main/paperY_main.tex"
    hits = re.findall(r"\b(\d+) random-proxy calibration retrainings", F.text(main))
    check(len(hits) >= 1, "calibration count not found in the main text")
    F.add("p6.calibration", int(hits[0]), hits[0], "equal", "../paper_R1/main/paperY_main.tex",
          "first '<n> random-proxy calibration retrainings' (Methods)", note=f"all occurrences: {hits}")


def downstream(F: Facts) -> None:
    d = F.json(R / "T4_downstream/t44_panelB_readout.json")["cells"]
    F.holds("p7.nhanes_not_first", "SNI is not first in any NHANES classifier-and-metric cell",
            all(v["sni_rank"] > 1 for v in d.values()), json.dumps({k: v["sni_rank"] for k, v in d.items()}))
    F.add("p7.nhanes_cells", len(d), word(len(d)), "count", "results/T4_downstream/t44_panelB_readout.json",
          "len(cells)")
    F.holds("p7.xgb_auroc_meanmode", "with XGBoost the highest AUROC is mean/mode filling",
            d["XGB|AUROC"]["best_other"] == "MeanMode", d["XGB|AUROC"]["best_other"])
    g = F.json(R / "T4_downstream/t44_tabcsdi_diagnostics.json")
    h = F.json(R / "T4_downstream/replay_20261205/t44_tabcsdi_diagnostics.json")
    for tag, x, srcf in (("rerun", g, "results/T4_downstream/t44_tabcsdi_diagnostics.json"),
                         ("replay", h, "results/T4_downstream/replay_20261205/t44_tabcsdi_diagnostics.json")):
        for pan in ("A", "B"):
            pp = x["per_panel"][pan]
            F.add(f"p7.{tag}.{pan}", [pp["diverged_blocks"], pp["blocks"]],
                  f"{pp['diverged_blocks']} of {pp['blocks']}", "read", srcf, f"per_panel.{pan}")
    blocks = {g["per_panel"][p]["blocks"] for p in ("A", "B")}
    F.holds("p7.ten_blocks", "each panel has ten blocks", blocks == {10}, str(blocks))
    F.add("p7.blocks", 10, word(10), "read", "results/T4_downstream/t44_tabcsdi_diagnostics.json",
          "per_panel.*.blocks")
    F.add("p7.units", len(g["units"]), word(len(g["units"])), "count",
          "results/T4_downstream/t44_tabcsdi_diagnostics.json", "len(units)")
    m = re.search(r"(\d{4})-(\d{2})-\d{2}", g["rules"])
    check(m is not None and (m.group(1), m.group(2)) == ("2026", "12"), f"rules field {g['rules']}")
    F.add("p7.rerun_month", "2026-12", "December 2026", "record",
          "results/T4_downstream/t44_tabcsdi_diagnostics.json", "rules (the corrigendum the rerun follows)",
          note=f"rules: {g['rules']}; generator: {json.dumps(g['generator'])}")


def table_rows(F: Facts) -> None:
    s = F.json(R / "T3_faithfulness/faithfulness_summary.json")
    src = "results/T3_faithfulness/faithfulness_summary.json"
    for fid, ds, obj in (("s06.d_mimic", "MIMIC", "SNI-D"), ("s06.d_eicu", "eICU", "SNI-D"),
                         ("s06.tap_mimic", "MIMIC", "P"), ("s06.tap_eicu", "eICU", "P")):
        v = s[ds][obj]["auroc_top3_mean"]
        F.add(fid, v, f"{v:.3f}", "read", src, f"{ds}.{obj}.auroc_top3_mean")
    n = {s[ds]["paired_D_minus_P"]["n_pairs"] for ds in ("MIMIC", "eICU")}
    F.holds("s06.pairs", "both tables have 60 pairs", n == {60}, str(n))
    F.add("s06.pairs", 60, "60", "read", src, "*.paired_D_minus_P.n_pairs")

    t = F.json(R / "T4_leakage/t42_summary.json")
    per: dict = {}
    for c in t["counts"]:
        if c["kind"] != "inj":
            per[(c["object"], c["kind"])] = per.get((c["object"], c["kind"]), 0) + c["n"]
    F.holds("s08.42", "the null runs pooled over conditions are 42 per object", set(per.values()) == {42},
            json.dumps({f"{a}/{b}": v for (a, b), v in sorted(per.items())}))
    F.add("s08.null_n", 42, "42", "count", "results/T4_leakage/t42_summary.json",
          "sum of counts[kind != inj].n per object")

    d = F.json(R / "T4_leakage/t42_confirmatory.json")["counts"]
    src = "results/T4_leakage/t42_confirmatory.json"

    def kn(x):
        lo = x.get("wilson_lo", (x.get("wilson95") or [None, None])[0])
        hi = x.get("wilson_hi", (x.get("wilson95") or [None, None])[1])
        return x.get("detected", x.get("k")), x["n"], lo, hi

    def cell(fid, obj, k):
        a, b, lo, hi = kn(d[obj][k])
        F.add(fid + ".count", [a, b], f"{a}/{b}", "read", src, f"counts.{obj}.{k}")
        F.add(fid + ".wilson", [lo, hi], f"[{wil(lo)}, {wil(hi)}]", "read", src, f"counts.{obj}.{k} (Wilson 95%)")
    cell("s09.d_conf", "SNI-D", "inj_confirmatory")
    cell("s09.tap_conf", "P", "inj_confirmatory")
    beh = ["MissForest-importance", "SHAP-on-MissForest", "Permutation-on-MissForest", "Permutation-on-SNI"]
    vals = {f"{kn(d[o]['inj_confirmatory'])[0]}/{kn(d[o]['inj_confirmatory'])[1]} "
            f"[{wil(kn(d[o]['inj_confirmatory'])[2])}, {wil(kn(d[o]['inj_confirmatory'])[3])}]" for o in beh}
    F.holds("s09.behavioral", "the four behavioral readouts have the same confirmatory count", len(vals) == 1,
            str(vals))
    cell("s09.beh_conf", "Permutation-on-MissForest", "inj_confirmatory")
    cell("s09.tap_pool", "P", "inj_pooled_gen3")
    nulls = {o: kn(d[o]["null_confirmatory"])[:2] for o in d}
    others = {o: v for o, v in nulls.items() if o not in ("SHAP-on-MissForest", "Permutation-on-SNI")}
    F.holds("s09.null_others", "every other object has 0/6 null detections in the confirmatory batch",
            all(v == (0, 6) for v in others.values()), json.dumps(nulls))
    for fid, o in (("s09.null_shap", "SHAP-on-MissForest"), ("s09.null_perm_sni", "Permutation-on-SNI")):
        F.add(fid, list(nulls[o]), f"{nulls[o][0]}/{nulls[o][1]}", "read", src, f"counts.{o}.null_confirmatory")
    F.add("s09.null_others", [0, 6], "0/6", "read", src, "counts.<others>.null_confirmatory")

    v = F.json(R / "T4_noprior/t43_verdict.json")
    tf = F.json(R / "T5_stats/t_final.json")
    f, r = v["faithfulness_axis"]["median_delta"], v["recovery_axis"]["median_delta"]
    seed_level = {}
    for path in (("noprior_faithfulness", "MIMIC"), ("noprior_faithfulness", "eICU"), ("noprior_recovery",)):
        x = tf
        for k in path:
            x = x[k]
        tk = [k for k in x if k == "T" or k.startswith("T_")]
        seed_level[".".join(path)] = x[tk[0]] if tk else None
    F.holds("s11.negative", "the pair-level differences are negative on both axes, as are the seed-level effects",
            f < 0 and r < 0 and all(x is not None and x < 0 for x in seed_level.values()),
            json.dumps({"pair_faith": f, "pair_recovery": r, **seed_level}))

    files = sorted(glob.glob(str(R / "T4_perm_on_sni/meta_*.json")))
    vv = [F.json(Path(p))["D_max_abs_diff"] for p in files]
    check(len(vv) == 15, f"meta files: {len(vv)}")
    for fid, x in (("s16.min", min(vv)), ("s16.max", max(vv)), ("s16.median", statistics.median(vv))):
        F.add(fid, x, f"{x:.4f}", "derived", "results/T4_perm_on_sni/meta_*.json (15 files)",
              f"{fid.split('.')[1]} of D_max_abs_diff")
    F.add("s16.hosts", len(vv), word(len(vv)), "count", "results/T4_perm_on_sni/meta_*.json", "number of files")
    rec = CODE_ROOT / "reporting/out/sec_esm_recovery.tex"
    m = re.findall(r"differ by (0\.\d+) mean AUROC", F.text(rec))
    check(len(m) == 1, "0.0016 sentence in sec_esm_recovery.tex")
    F.add("s16.score_level", float(m[0]), m[0], "equal", "reporting/out/sec_esm_recovery.tex",
          "'differ by <x> mean AUROC'")

    e = F.json(R / "T5_stats/t51_expanded_15seed.json")["families"]
    for ds in ("MIMIC", "eICU"):
        a = e[f"faithfulness|{ds}"]["aggregates"]
        F.add(f"s20.{ds}", [a["unit_median_sign_count"]["neg"], a["n_units"]],
              f"{a['unit_median_sign_count']['neg']} of the {a['n_units']}", "read",
              "results/T5_stats/t51_expanded_15seed.json",
              f"families.faithfulness|{ds}.aggregates.unit_median_sign_count.neg, n_units")
    z = F.json(R / "T5_family/tapfam_summary.json")["datasets"]
    zz = {k: x["observed_only_tap"]["n_thin_pairs_zeroed"] for k, x in z.items()}
    F.holds("s27.none", "no sparse pair was set to zero on either table", set(zz.values()) == {0}, json.dumps(zz))
    c = F.json(R / "T6_lineage/t53_correction_record.json")["datasets"]
    for ds in ("MIMIC", "eICU"):
        for var in ("abs_spearman", "mutual_information"):
            x = c[ds][var]
            F.add(f"s28.{ds}.{var}", [x["superseded"]["T"], x["corrected"]["T"]],
                  f"{s3(x['superseded']['T'])} \\to {s3(x['corrected']['T'])}", "read",
                  "results/T6_lineage/t53_correction_record.json", f"datasets.{ds}.{var}.superseded.T, corrected.T")
    o = F.json(R / "T6_symmetry/no_oracle_recompute_recovery.json")["cells"]
    w = [x["fresh_oracle_vs_archived_max_abs_diff"] for x in o.values()]
    F.add("s29.min", min(w), f"{min(w):.3f}", "derived", "results/T6_symmetry/no_oracle_recompute_recovery.json",
          "min of cells.*.fresh_oracle_vs_archived_max_abs_diff")
    F.add("s29.max", max(w), f"{max(w):.3f}", "derived", "results/T6_symmetry/no_oracle_recompute_recovery.json",
          "max of cells.*.fresh_oracle_vs_archived_max_abs_diff")
    F.add("s29.cells", len(w), word(len(w)), "count", "results/T6_symmetry/no_oracle_recompute_recovery.json",
          "len(cells)")
    pr = F.json(R / "T6_symmetry/no_oracle_recovery.json")["paired_no_oracle_vs_strongest_external"]["per_regime_median"]
    for k in ("linear_gaussian", "nonlinear_mixed", "interaction_xor"):
        F.add(f"s30.{k}", pr[k], s3(pr[k]), "read", "results/T6_symmetry/no_oracle_recovery.json",
              f"paired_no_oracle_vs_strongest_external.per_regime_median.{k}")
    u1 = F.json(R / "T6_lineage/consumer_census.json")
    F.holds("u1.classified", "every read found was classified", u1["n_reads_found"] == sum(u1["counts"].values()),
            f"{u1['n_reads_found']} vs {sum(u1['counts'].values())}")
    F.add("u1.reads", u1["n_reads_found"], str(u1["n_reads_found"]), "read",
          "results/T6_lineage/consumer_census.json", "n_reads_found (= sum of counts)")
    u2 = F.json(R / "T6_lineage/data_lineage_audit.json")["decision"]["outcome"]
    F.holds("u2.rerun_pass", "the re-run after the correction passed", u2 == "PASS", u2)
    u3 = F.json(R / "T6_symmetry/information_symmetry_census.json")["summary"]
    asym = sorted(str(x).split()[0].lower() for x in u3["asymmetric"])
    sym = sorted(str(x).split()[0].lower() for x in u3["symmetric"])
    F.holds("u3.census", "recovery, leakage and stability are asymmetric; faithfulness and cost symmetric",
            asym == ["leakage", "recovery", "stability"] and sym == ["cost", "faithfulness"],
            json.dumps({"asymmetric": u3["asymmetric"], "symmetric": u3["symmetric"]}))
    inv = F.json(F.inventory)
    cc = inv["counts"]
    src = F.rel(F.inventory)
    F.holds("u4.sum", "the three statuses add up to the places", sum(cc.values()) == inv["n_sites_found"],
            json.dumps(cc))
    F.add("u4.places", inv["n_sites_found"], str(inv["n_sites_found"]), "read", src, "n_sites_found")
    F.add("u4.disclosed", cc["ASYMMETRIC-DISCLOSED"], str(cc["ASYMMETRIC-DISCLOSED"]), "read", src,
          "counts.ASYMMETRIC-DISCLOSED")
    F.add("u4.recomputed", cc["RECOMPUTED"], str(cc["RECOMPUTED"]), "read", src, "counts.RECOMPUTED")
    F.add("u4.symmetric", cc["SYMMETRIC"], str(cc["SYMMETRIC"]), "read", src, "counts.SYMMETRIC")


def evidence_chain(F: Facts) -> list:
    esm = REPO_PAPER / "esm/paperY_ESM.tex"
    t = F.text(esm)
    sec = t.split("\\section{The prospective-specification evidence chain}", 1)[1].split("\\section{", 1)[0]
    block = sec.split("\\begin{sloppypar}", 1)[1].split("\\end{sloppypar}", 1)[0]
    names = [n.replace("\\_", "_") for n in
             re.findall(r"^\\texttt\{([A-Za-z0-9\\_]+)\}(?:,|\.| and)", block, re.M)]
    stated = re.search(r"bundle holds\s+(\w+)", sec)
    F.holds("lead.nineteen", "the evidence chain lists nineteen rule documents and says so",
            len(names) == 19 and len(set(names)) == 19 and stated is not None and stated.group(1) == word(19),
            f"{len(names)} listed; stated '{stated.group(1) if stated else None}'")
    F.add("lead.rule_documents", len(names), word(len(names)), "count", "../paper_R1/esm/paperY_ESM.tex",
          "\\texttt names in the evidence-chain list", note=json.dumps(names))
    return names


def collect(inventory: Path) -> dict:
    F = Facts(inventory)
    order = evidence_chain(F)
    benchmark(F)
    rows = intervals(F)
    pilot(F)
    device(F)
    records(F)
    leakage(F)
    downstream(F)
    table_rows(F)
    head = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    return {
        "_doc": ("Facts printed in the ESM section 'Account of the prescribed analyses'. "
                 "Written by experiments/disposition_facts.py; each fact names its source, "
                 "key and kind; sha256 of every input under 'inputs'."),
        "generator": {"script": "experiments/disposition_facts.py", "code_commit": head},
        "rule_documents_in_chain_order": order,
        "facts": F.facts,
        "assertions": F.assertions,
        "interval_table": rows,
        "pilot_derivation": F.pilot_derivation,
        "grid_aggregate": F.grid,
        "inputs": dict(sorted(F.inputs.items())),
    }


# ======================================================================

def _selftest() -> int:
    ok = True

    def t(cond, what):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + what)
        ok &= bool(cond)
    t(iv(-0.06607, 0.00357) == "[-0.066, +0.004]", "interval text: three decimals, signs")
    t(wil(0) == "0" and wil(1) == "1" and wil(0.3903) == "0.39", "Wilson bound text")
    t(word(15) == "fifteen" and word(19) == "nineteen", "number words")
    try:
        word(13)
        t(False, "unknown number word raises")
    except FactError:
        t(True, "unknown number word raises")
    with tempfile.TemporaryDirectory() as td:
        F = Facts(Path(td) / "inv.json")
        F.add("x", 1, "1", "read", "a", "b")
        try:
            F.add("x", 1, "1", "read", "a", "b")
            t(False, "duplicate fact id raises")
        except FactError:
            t(True, "duplicate fact id raises")
        try:
            F.holds("y", "a false statement", False)
            t(False, "a failed assertion raises")
        except FactError:
            t(True, "a failed assertion raises")
        out = Path(td) / "facts.json"
        rc = _write_if_ok(lambda: (_ for _ in ()).throw(FactError("boom")), out)
        t(rc == 1 and not out.exists(), "an assertion failure writes nothing")
        rc = _write_if_ok(lambda: {"facts": {}}, out)
        t(rc == 0 and json.loads(out.read_text()) == {"facts": {}}, "a clean run writes the file")
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def _write_if_ok(fn, out: Path) -> int:
    try:
        doc = fn()
    except FactError as exc:
        print(f"FACT ERROR: {exc} -- nothing written", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--inventory-archive", type=Path, default=INVENTORY_ARCHIVE)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if a.inventory_archive.resolve() != INVENTORY_ARCHIVE.resolve() and a.out.resolve() == OUT_DEFAULT.resolve():
        print("REFUSING: another inventory may only be used with --out outside results/", file=sys.stderr)
        return 2
    rc = _write_if_ok(lambda: collect(a.inventory_archive), a.out)
    if rc == 0:
        doc = json.loads(a.out.read_text())
        print(f"wrote {a.out}: {len(doc['facts'])} facts, {len(doc['assertions'])} assertions (all hold), "
              f"{len(doc['interval_table'])} interval rows, {len(doc['inputs'])} inputs hashed")
    return rc


if __name__ == "__main__":
    sys.path.insert(0, str(CODE_ROOT))
    raise SystemExit(main())
