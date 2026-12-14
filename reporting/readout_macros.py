"""Macros for the numbers that the descriptive-readout text prints.

Single source: results/R2_readouts/, checked against its MANIFEST.sha256
before anything is read (the check esm_descriptive_readouts.py makes); the
generator refuses to run on any mismatch. Three files outside that directory
are read as well. They are not covered by the manifest, so each is named
with its sha256 in the header of the written file:

  results/T4_downstream/t44_long.csv     the file the downstream table reads
  results/T4_leakage/t42_summary.json    the file the leakage table reads
  results/T4_leakage/t42_confirmatory.json   confirmatory-batch counts

Every value is read from the file and field named beside it in compute() and
is only rounded and typeset here: nothing is recomputed. Rounding is decimal
round-half-even on the decimal string stored in the file; the one mean (five
seeds of a downstream AUROC) is summed exactly in decimal before rounding.

The assertions A1-A13 in check() are evaluated before anything is written.
If any of them fails, or the readout directory does not match its manifest,
no file is written and an existing file is left as it is. Several sentences
of the text carry no number and rest on these assertions.

    env PYTHONHASHSEED=2025 python -B reporting/readout_macros.py
    env PYTHONHASHSEED=2025 python -B reporting/readout_macros.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                    # noqa: E402
from reporting.esm_descriptive_readouts import (                # noqa: E402
    MANIFEST, ZERO_INC, ManifestMismatch, verify_manifest)
from reporting.latex import write_tex                           # noqa: E402

SRC = CODE_ROOT / "results" / "R2_readouts"
RESULTS = CODE_ROOT / "results"
OUT = CODE_ROOT / "reporting" / "out" / "readout_macros.tex"

#: Files read outside SRC, relative to results/.
OUTSIDE = {"long": "T4_downstream/t44_long.csv",
           "t42": "T4_leakage/t42_summary.json",
           "conf": "T4_leakage/t42_confirmatory.json"}

#: The macros in the order the instruction's macro table lists them.
ORDER = [
    "rdEntDMedLo", "rdEntDMedHi", "rdEntTapMedLo", "rdEntTapMedHi",
    "rdNoPriorDev", "rdDimLo", "rdDimHi", "rdStabLo", "rdStabHi",
    "rdTapAgreeLo", "rdTapAgreeHi", "rdIntRankD", "rdIntRankTap",
    "rdIntFirstMfLo", "rdIntFirstMfHi", "rdIntN", "rdCtrlTopThreeD",
    "rdCtrlN", "rdNCand", "rdCaseRankD", "rdCaseRankTap", "rdLamMedLo",
    "rdLamMedHi", "rdLamGridRuns", "rdLamGridValues", "rdLamGridMax",
    "rdLamGridMargin", "rdTapThreadTol", "rdDoubleRuns", "rdMiceTD",
    "rdMiceTDLo", "rdMiceTDHi", "rdMiceTTap", "rdMiceTTapLo",
    "rdMiceTTapHi", "rdMiceCellsAboveTap", "rdMiceCells", "rdMiceP",
    "rdMiceStabMimic", "rdDStabSameMimic", "rdMiceStabEicu",
    "rdDStabSameEicu", "rdMiceIntDet", "rdMiceIntN", "rdMiceCtrlDet",
    "rdMiceCtrlN", "rdRebuiltRuns", "rdNhanesXgbSni", "rdNhanesXgbMeanMode",
]

#: Proxy classes every object ranks first (A1, A8, A13).
SAT = ["exact", "noisy95", "noisy80", "noisy60", "consequence"]
MF = ["MissForest-importance", "SHAP-on-MissForest",
      "Permutation-on-MissForest"]
SIX = ["SNI-D", "P"] + MF + ["Permutation-on-SNI"]
MICE = "MICE-coef"
MICE_ROWS = "SNI-D on MICE-coef's rows"

#: Readout files read, relative to SRC (listed in the written header).
READ = ["ra1/ra1_summary.csv", "ra2/ra2_summary.csv", "ra3/ra3_summary.csv",
        "ra4/ra4_order_comparison.csv", "ra5/ra5_by_setting.csv",
        "ra5/ra5_global.json", "ra6/ra6_objects.csv",
        "va7/va7_tap_arms.csv", "va9/va9_facts.json",
        "rb/a1/a1_paired.json", "rb/a1/a1_object_facts.csv",
        "rb/a2/a2_summary.csv", "rb/a2/a2_object_facts.csv",
        "rb/a3/a3_detection_counts.csv", "rb/a3/a3_rank_summary.csv",
        "rb/a3/a3_object_facts.csv", "rb/a3_k4/a3_k4_summary.json"]


class Refused(RuntimeError):
    """An input has the wrong shape, or an assertion does not hold."""


def _need(cond, msg: str) -> None:
    if not cond:
        raise Refused(msg)


# ---------------------------------------------------------------------------
# Reading and printing: no arithmetic beyond rounding.
# ---------------------------------------------------------------------------
def _rows(path: Path) -> list:
    lines = [ln for ln in path.read_text().splitlines()
             if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _json(path: Path):
    return json.loads(path.read_text(), parse_float=Decimal)


def _one(rows: list, **kv) -> dict:
    hit = [r for r in rows if all(r.get(k) == v for k, v in kv.items())]
    _need(len(hit) == 1, f"expected one row for {kv}, found {len(hit)}")
    return hit[0]


def _dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x).strip())


def _q(x, places: int) -> str:
    """Round the stored decimal half-even to `places` decimals."""
    return str(_dec(x).quantize(Decimal(1).scaleb(-places),
                                rounding=ROUND_HALF_EVEN))


def _signed(x, places: int) -> str:
    s = _q(x, places)
    return s if s.startswith("-") else "+" + s


def _up1sig(x) -> str:
    """A positive bound rounded UP to one significant digit, set in math."""
    d = _dec(x)
    _need(d > 0, f"not a positive bound: {x!r}")
    e = d.adjusted()
    m = d.scaleb(-e).to_integral_value(rounding=ROUND_CEILING)
    if m == 10:
        m, e = Decimal(1), e + 1
    return rf"${m}\times10^{{{e}}}$"


def _count(x) -> str:
    """A count as stored; a float-typed whole number loses its '.0' only."""
    s = str(x).strip()
    if re.fullmatch(r"\d+", s):
        return s
    if re.fullmatch(r"\d+\.0+", s):
        return s.split(".")[0]
    raise Refused(f"not a count: {x!r}")


def _strip0(x) -> str:
    """A stored number without a trailing '.0' (a median rank)."""
    s = str(x).strip()
    _need(re.fullmatch(r"\d+(\.\d+)?", s), f"not a rank: {x!r}")
    return re.sub(r"\.0+$", "", s)


def _thousands(x) -> str:
    return f"{int(_count(x)):,}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(src: Path, results: Path) -> dict:
    d = {}
    for rel in READ:
        p = src / rel
        _need(p.is_file(), f"{p} is missing")
        d[rel] = _json(p) if rel.endswith(".json") else _rows(p)
    for k, rel in OUTSIDE.items():
        p = results / rel
        _need(p.is_file(), f"{p} is missing")
        d[k] = _json(p) if rel.endswith(".json") else _rows(p)
    return d


def _nhanes_xgb_mean(long: list, imputer: str):
    v = [_dec(r["value"]) for r in long
         if r["dataset"] == "NHANES" and r["model"] == "XGB"
         and r["imputer"] == imputer and r["metric"] == "AUROC"]
    seeds = {r["seed"] for r in long
             if r["dataset"] == "NHANES" and r["model"] == "XGB"
             and r["imputer"] == imputer and r["metric"] == "AUROC"}
    _need(len(v) == 5 and len(seeds) == 5,
          f"NHANES/XGB/{imputer}/AUROC: expected 5 seeds, found {len(v)}")
    with localcontext() as ctx:
        ctx.prec = 60
        return sum(v, Decimal(0)) / len(v)


def compute(d: dict) -> dict:
    """name -> (printed value, source file and field)."""
    M = {}

    def put(name, value, source):
        M[name] = (value, source)

    ra1 = d["ra1/ra1_summary.csv"]
    main1 = [r for r in ra1 if r["readout"] == "main"]
    _need(len(main1) == 7, f"ra1: {len(main1)} main rows, expected 7")
    h = [_dec(r["hbar_median"]) for r in main1]
    t = [_dec(r["tap_h_median"]) for r in main1]
    f = "ra1/ra1_summary.csv readout=main"
    put("rdEntDMedLo", _q(min(h), 2), f"{f} hbar_median min")
    put("rdEntDMedHi", _q(max(h), 2), f"{f} hbar_median max")
    put("rdEntTapMedLo", _q(min(t), 2), f"{f} tap_h_median min")
    put("rdEntTapMedHi", _q(max(t), 2), f"{f} tap_h_median max")
    np_rows = [r for r in ra1
               if r["readout"] == "S2" and r["arm"] == "no_prior"]
    _need(len(np_rows) == 2, f"ra1: {len(np_rows)} S2/no_prior rows")
    dev = max(Decimal(1) - _dec(r["hbar_min"]) for r in np_rows)
    put("rdNoPriorDev", _up1sig(dev),
        f"ra1/ra1_summary.csv readout=S2 arm=no_prior max(1-hbar_min) = {dev}")

    ra3 = [r for r in d["ra3/ra3_summary.csv"] if r["readout"] == "main"]
    _need(len(ra3) == 7, f"ra3: {len(ra3)} main rows, expected 7")
    f = "ra3/ra3_summary.csv readout=main"
    dims = [int(_count(r["d"])) for r in ra3]
    put("rdDimLo", str(min(dims)), f"{f} d min")
    put("rdDimHi", str(max(dims)), f"{f} d max")
    rho = [_dec(r["rho_mean"]) for r in ra3]
    tc = [_dec(r["tapcorr_mean"]) for r in ra3]
    put("rdStabLo", _q(min(rho), 3), f"{f} rho_mean min")
    put("rdStabHi", _q(max(rho), 3), f"{f} rho_mean max")
    put("rdTapAgreeLo", _q(min(tc), 3), f"{f} tapcorr_mean min")
    put("rdTapAgreeHi", _q(max(tc), 3), f"{f} tapcorr_mean max")

    ra2 = d["ra2/ra2_summary.csv"]
    f = "ra2/ra2_summary.csv original/inj/interaction"
    put("rdIntRankD", _strip0(_one(
        ra2, batch="original", kind="inj", condition="interaction",
        object="SNI-D")["median_rank"]), f"{f}/SNI-D median_rank")
    put("rdIntRankTap", _strip0(_one(
        ra2, batch="original", kind="inj", condition="interaction",
        object="P")["median_rank"]), f"{f}/P median_rank")
    mf = [int(_count(_one(ra2, batch="original", kind="inj",
                          condition="interaction", object=o)["n_rank1"]))
          for o in MF]
    put("rdIntFirstMfLo", str(min(mf)), f"{f} n_rank1 min over {MF}")
    put("rdIntFirstMfHi", str(max(mf)), f"{f} n_rank1 max over {MF}")
    nr = {_count(_one(ra2, batch="original", kind="inj",
                      condition="interaction", object=o)["n_runs"])
          for o in SIX}
    _need(len(nr) == 1, f"ra2 interaction n_runs differ across objects {nr}")
    put("rdIntN", nr.pop(), f"{f} n_runs")
    f = "ra2/ra2_summary.csv original/inj/zero-increment control"
    put("rdCtrlTopThreeD", _count(_one(
        ra2, batch="original", kind="inj", condition=ZERO_INC,
        object="SNI-D")["n_top3"]), f"{f}/SNI-D n_top3")
    nr = {_count(_one(ra2, batch="original", kind="inj",
                      condition=ZERO_INC, object=o)["n_runs"]) for o in SIX}
    _need(len(nr) == 1, f"ra2 control n_runs differ across objects {nr}")
    put("rdCtrlN", nr.pop(), f"{f} n_runs")

    ra6 = d["ra6/ra6_objects.csv"]
    f = "ra6/ra6_objects.csv"
    put("rdNCand", _count(_one(ra6, object="SNI-D")["n_candidates"]),
        f"{f} SNI-D n_candidates")
    put("rdCaseRankD", _count(_one(ra6, object="SNI-D")["proxy_rank"]),
        f"{f} SNI-D proxy_rank")
    put("rdCaseRankTap", _count(_one(ra6, object="P")["proxy_rank"]),
        f"{f} P proxy_rank")

    ra5 = d["ra5/ra5_by_setting.csv"]
    _need(len(ra5) == 57, f"ra5_by_setting: {len(ra5)} rows, expected 57")
    med = [_dec(r["median"]) for r in ra5]
    f = "ra5/ra5_by_setting.csv 57 rows"
    put("rdLamMedLo", _q(min(med), 2), f"{f} median min")
    put("rdLamMedHi", _q(max(med), 2), f"{f} median max")
    g5 = d["ra5/ra5_global.json"]
    f = "ra5/ra5_global.json"
    put("rdLamGridRuns", _count(g5["n_runs"]), f"{f} n_runs")
    put("rdLamGridValues", _thousands(g5["n_values_total"]),
        f"{f} n_values_total")
    put("rdLamGridMax", _q(g5["global_max"], 3), f"{f} global_max")
    put("rdLamGridMargin", _q(_dec(g5["ln2"]) - _dec(g5["global_max"]), 3),
        f"{f} ln2 - global_max")

    va7 = d["va7/va7_tap_arms.csv"]
    cpu = [r for r in va7 if r["arm"].startswith("cpu")]
    _need(len(cpu) == 3, f"va7: {len(cpu)} cpu arms, expected 3")
    tol = max(_dec(r["max_abs_diff"]) for r in cpu)
    put("rdTapThreadTol", _up1sig(tol),
        f"va7/va7_tap_arms.csv cpu arms max(max_abs_diff) = {tol}")
    put("rdDoubleRuns", _count(d["va9/va9_facts.json"]["n_rewritten_tags"]),
        "va9/va9_facts.json n_rewritten_tags")

    a1 = d["rb/a1/a1_paired.json"]
    f = "rb/a1/a1_paired.json"
    put("rdMiceTD", _signed(a1["vs_D"]["T"], 3), f"{f} vs_D.T")
    put("rdMiceTDLo", _signed(a1["vs_D"]["ci95_T"][0], 3),
        f"{f} vs_D.ci95_T[0]")
    put("rdMiceTDHi", _signed(a1["vs_D"]["ci95_T"][1], 3),
        f"{f} vs_D.ci95_T[1]")
    put("rdMiceTTap", _signed(a1["vs_TAP"]["T"], 3), f"{f} vs_TAP.T")
    put("rdMiceTTapLo", _signed(a1["vs_TAP"]["ci95_T"][0], 3),
        f"{f} vs_TAP.ci95_T[0]")
    put("rdMiceTTapHi", _signed(a1["vs_TAP"]["ci95_T"][1], 3),
        f"{f} vs_TAP.ci95_T[1]")
    put("rdMiceCellsAboveTap", _count(a1["vs_TAP"]["n_cells_above"]),
        f"{f} vs_TAP.n_cells_above")
    put("rdMiceCells", _count(a1["vs_D"]["n_cells"]), f"{f} vs_D.n_cells")
    put("rdMiceP", _q(a1["vs_D"]["p_exact"], 4), f"{f} vs_D.p_exact")

    a2 = d["rb/a2/a2_summary.csv"]
    f = "rb/a2/a2_summary.csv"
    for name, ds, obj in (("rdMiceStabMimic", "MIMIC", MICE),
                          ("rdDStabSameMimic", "MIMIC", MICE_ROWS),
                          ("rdMiceStabEicu", "eICU", MICE),
                          ("rdDStabSameEicu", "eICU", MICE_ROWS)):
        put(name, _q(_one(a2, dataset=ds, object=obj)["stability_mean"], 3),
            f"{f} {ds}/{obj} stability_mean")

    a3 = d["rb/a3/a3_detection_counts.csv"]
    f = "rb/a3/a3_detection_counts.csv"
    inter = [_one(a3, batch=b, kind="inj", condition="interaction")
             for b in ("original", "confirmatory")]
    put("rdMiceIntDet", str(sum(int(_count(r["detected"])) for r in inter)),
        f"{f} inj/interaction detected, original + confirmatory")
    put("rdMiceIntN", str(sum(int(_count(r["n"])) for r in inter)),
        f"{f} inj/interaction n, original + confirmatory")
    ctl = _one(a3, batch="original", kind="inj", condition=ZERO_INC)
    put("rdMiceCtrlDet", _count(ctl["detected"]),
        f"{f} original/inj/zero-increment control detected")
    put("rdMiceCtrlN", _count(ctl["n"]),
        f"{f} original/inj/zero-increment control n")
    put("rdRebuiltRuns", _count(d["rb/a3_k4/a3_k4_summary.json"]["n_runs"]),
        "rb/a3_k4/a3_k4_summary.json n_runs")

    f = "results/" + OUTSIDE["long"] + " NHANES/XGB/AUROC, mean of 5 seeds"
    sni = _nhanes_xgb_mean(d["long"], "SNI")
    mm = _nhanes_xgb_mean(d["long"], "MeanMode")
    put("rdNhanesXgbSni", _q(sni, 3), f"{f}, SNI = {sni}")
    put("rdNhanesXgbMeanMode", _q(mm, 3), f"{f}, MeanMode = {mm}")

    _need(list(M) == ORDER, "the computed macros differ from ORDER")
    return M


def check(d: dict, M: dict) -> dict:
    """A1-A13: name -> (holds, what was compared)."""
    A = {}
    ra2 = d["ra2/ra2_summary.csv"]
    ra6 = d["ra6/ra6_objects.csv"]
    a3 = d["rb/a3/a3_detection_counts.csv"]
    a3r = d["rb/a3/a3_rank_summary.csv"]

    def r2(b, c, o):
        return _one(ra2, batch=b, kind="inj", condition=c, object=o)

    A["A1"] = (all(_count(r2("original", c, o)["n_rank1"])
                   == _count(r2("original", c, o)["n_runs"]) == "6"
                   for c in SAT for o in SIX),
               "ra2 original/inj, five classes x six objects: "
               "n_rank1 = n_runs = 6")
    A["A2"] = (all(_count(r2(b, "interaction", o)["n_rank1"]) == "0"
                   for b in ("original", "confirmatory")
                   for o in ("SNI-D", "P")),
               "ra2 interaction, both batches: SNI-D and P n_rank1 = 0")
    dD = _one(ra6, object="SNI-D")
    A["A3"] = (all(_count(_one(ra6, object=o)["proxy_rank"]) == "1"
                   and _one(ra6, object=o)["detected"] == "True"
                   for o in MF)
               and _dec(dD["proxy_score"])
               < Decimal(1) / _dec(dD["n_candidates"])
               and dD["detected"] == "False",
               "ra6: MissForest trio rank 1 and detected; SNI-D score "
               "below 1/n_candidates and not detected")
    A["A4"] = (d["ra5/ra5_global.json"]["n_gt_ln2_total"] == 0,
               "ra5_global n_gt_ln2_total = 0")
    A["A5"] = (_one(d["va7/va7_tap_arms.csv"], arm="cuda")["byte_identical"]
               == "True", "va7 cuda arm byte_identical")
    ra4 = d["ra4/ra4_order_comparison.csv"]
    ov = _one(ra4, column="Overall")
    A["A6"] = (len(ra4) == 6
               and all(r["same_order_of_7"] == "True" for r in ra4)
               and _count(ov["SNI_position_in_i_of_9"]) == "5"
               and _count(ov["SNI_position_in_ii_of_7"]) == "4",
               "ra4: six columns same_order_of_7; Overall SNI 5th of 9, "
               "4th of 7")
    a1 = d["rb/a1/a1_paired.json"]
    A["A7"] = (all(_dec(a1[k]["p_exact"]) == _dec(a1[k]["floor"])
                   == Decimal("0.0625")
                   and a1[k]["n_cells"] == 15 and a1[k]["n_seeds"] == 5
                   for k in ("vs_D", "vs_TAP"))
               and a1["vs_D"]["n_cells_above"] == a1["vs_D"]["n_cells"],
               "a1: p_exact = floor = 0.0625, n_cells 15, n_seeds 5; "
               "vs_D above in every cell")
    A["A8"] = (all(_count(_one(a3, batch="original", kind="inj",
                               condition=c)["detected"])
                   == _count(_one(a3, batch="original", kind="inj",
                                  condition=c)["n"]) == "6" for c in SAT)
               and all(_count(_one(a3r, batch=b, kind="inj",
                                   condition="interaction",
                                   object=MICE)["n_rank1"]) == "0"
                       for b in ("original", "confirmatory")),
               "a3: five classes detected = n = 6; interaction, both "
               "batches, n_rank1 = 0")
    k4 = d["rb/a3_k4/a3_k4_summary.json"]
    A["A9"] = (k4["n_pass"] == k4["n_V2_bitwise"] == k4["n_runs"] == 132
               and k4["all_pass"] is True and k4["va9_tags"] == 33,
               "a3_k4: n_pass = n_V2_bitwise = n_runs = 132, all_pass, "
               "va9_tags 33")
    cols = ("n_undefined", "n_uniform", "n_kind_ridge", "n_kind_const")
    A["A10"] = (all(sum(int(_count(r[c])) for r in d[f]) == 0
                    for f in ("rb/a1/a1_object_facts.csv",
                              "rb/a2/a2_object_facts.csv",
                              "rb/a3/a3_object_facts.csv")
                    for c in cols),
                "a1, a2, a3 object_facts: " + ", ".join(cols) + " sum to 0")
    t42, conf = d["t42"], d["conf"]
    orig = [c for c in t42["counts"] if c["object"] == "SNI-D"
            and c["kind"] == "inj" and c["condition"] == "interaction"]
    pooled = conf["counts"]["SNI-D"]["inj_pooled_gen3"]
    cb = conf["counts"]["SNI-D"]["inj_confirmatory"]
    A["A11"] = (len(orig) == 1 and orig[0]["detected"] == 0
                and orig[0]["n"] == 6
                and t42["interaction_counts"]["SNI-D"] == 0
                and pooled["detected"] == 0
                and str(pooled["n"]) == M["rdMiceIntN"][0]
                and cb["detected"] == 0 and cb["n"] == 6,
                "t42_summary SNI-D inj interaction 0/6 and interaction_"
                "counts 0; t42_confirmatory SNI-D inj_pooled_gen3 0 of "
                "rdMiceIntN, inj_confirmatory 0/6")
    A["A12"] = (_nhanes_xgb_mean(d["long"], "SNI")
                < _nhanes_xgb_mean(d["long"], "MeanMode"),
                "t44_long NHANES/XGB AUROC mean: SNI < MeanMode")
    A["A13"] = (all(_count(_one(a3r, batch="original", kind="inj",
                                condition=c, object=MICE)["n_rank1"])
                    == _count(_one(a3r, batch="original", kind="inj",
                                   condition=c, object=MICE)["n_runs"])
                    == "6" for c in SAT),
                "a3_rank_summary MICE-coef original/inj, five classes: "
                "n_rank1 = n_runs = 6")
    return {k: (bool(v), w) for k, (v, w) in A.items()}


def build(src: Path = SRC, results: Path = RESULTS,
          out_path: Path = OUT) -> tuple:
    man_sha = verify_manifest(src)
    d = _load(src, results)
    M = compute(d)
    A = check(d, M)
    bad = [k for k, (ok, _) in A.items() if not ok]
    if bad:
        raise Refused("assertion(s) " + ", ".join(bad) + " do not hold: "
                      + "; ".join(A[k][1] for k in bad))
    body = "\n".join(rf"\newcommand{{\{n}}}{{{M[n][0]}}}" for n in ORDER)
    out = write_tex(out_path, body + "\n", provenance={
        "generator": "reporting/readout_macros.py",
        "input": str(src),
        "readout manifest": f"{MANIFEST} sha256 {man_sha}",
        "inputs read": "; ".join(READ),
        "read outside the manifest": "; ".join(
            f"results/{rel} sha256 {_sha(results / rel)}"
            for rel in OUTSIDE.values()),
        "assertions": "A1-A13 hold (checked before writing)",
        "code_SNI commit": runconfig.git_commit()})
    return out, M, A


# ---------------------------------------------------------------------------
# Self-test on a readout directory constructed here.
# ---------------------------------------------------------------------------
def _write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# constructed by the self-test", ",".join(header)]
    lines += [",".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _reseal(d: Path) -> None:
    lines = [f"{_sha(p)}  {p.relative_to(d).as_posix()}"
             for p in sorted(d.rglob("*"))
             if p.is_file() and p.name != MANIFEST]
    (d / MANIFEST).write_text("\n".join(lines) + "\n")


def _fake(d: Path, res: Path) -> None:
    """Values chosen so that half-even rounding, the one-digit upward
    bound, the sign, the thousands separator and the '.0' rule are each
    exercised once."""
    main_h = ["0.965", "0.97", "0.98", "0.99", "0.995", "0.975", "0.985"]
    tap_h = ["0.855", "0.86", "0.9", "0.91", "0.945", "0.88", "0.87"]
    r1 = [["main", f"ds{i}", "main_grid", main_h[i], tap_h[i], "0.9"]
          for i in range(7)]
    r1 += [["S2", ds, arm, "0.9999", "0.9", hm]
           for ds, arm, hm in (("MIMIC", "no_prior", "0.99972"),
                               ("eICU", "no_prior", "0.9998"),
                               ("MIMIC", "with_prior", "0.5"),
                               ("eICU", "with_prior", "0.5"))]
    _write_csv(d / "ra1/ra1_summary.csv",
               ["readout", "dataset", "arm", "hbar_median", "tap_h_median",
                "hbar_min"], r1)
    dims = [16, 16, 9, 24, 7, 39, 8]
    rho = ["0.7665", "0.985", "0.9", "0.8", "0.85", "0.95", "0.88"]
    tc = ["0.2225", "0.9255", "0.5", "0.6", "0.7", "0.8", "0.3"]
    _write_csv(d / "ra3/ra3_summary.csv",
               ["readout", "dataset", "d", "rho_mean", "tapcorr_mean"],
               [["main", f"ds{i}", dims[i], rho[i], tc[i]]
                for i in range(7)])
    r2 = []
    for o in SIX:
        for c in SAT:
            r2.append(["original", "inj", c, o, "6", "6", "6", "1.0"])
        first = {"SNI-D": 0, "P": 0, MF[0]: 5, MF[1]: 6, MF[2]: 6}.get(o, 1)
        rank = {"SNI-D": "14.5", "P": "10.0"}.get(o, "1.0")
        r2.append(["original", "inj", "interaction", o, "6", first, 2, rank])
        r2.append(["original", "inj", ZERO_INC, o, "6", 1,
                   5 if o == "SNI-D" else 3, "2.0"])
        r2.append(["confirmatory", "inj", "interaction", o, "6",
                   0 if o in ("SNI-D", "P") else 5, 1, "3.0"])
    _write_csv(d / "ra2/ra2_summary.csv",
               ["batch", "kind", "condition", "object", "n_runs", "n_rank1",
                "n_top3", "median_rank"], r2)
    _write_csv(d / "ra4/ra4_order_comparison.csv",
               ["column", "same_order_of_7", "SNI_position_in_i_of_9",
                "SNI_position_in_ii_of_7"],
               [[c, "True", 5 if c == "Overall" else 2,
                 4 if c == "Overall" else 2]
                for c in ("Overall", "c1", "c2", "c3", "c4", "c5")])
    _write_csv(d / "ra5/ra5_by_setting.csv", ["dataset", "setting", "median"],
               [["ds", f"s{j}", "0.565" if j == 0 else
                 "0.675" if j == 1 else "0.6"] for j in range(57)])
    _write_json(d / "ra5/ra5_global.json",
                {"n_runs": 285, "global_max": 0.6873,
                 "ln2": 0.6931471805599453, "n_values_total": 60480,
                 "n_gt_ln2_total": 0})
    _write_csv(d / "ra6/ra6_objects.csv",
               ["object", "n_candidates", "proxy_score", "proxy_rank",
                "detected"],
               [["SNI-D", 16, "0.046", 12, "False"],
                ["P", 16, "0.05", 13, "False"]]
               + [[o, 16, "0.3", 1, "True"] for o in MF]
               + [["Permutation-on-SNI", 16, "0.1", 4, "False"]])
    _write_csv(d / "va7/va7_tap_arms.csv",
               ["arm", "byte_identical", "max_abs_diff"],
               [["cpu_1", "False", "1.2e-15"], ["cpu_2", "False", "1.85e-15"],
                ["cpu_3", "False", "0.0"], ["cuda", "True", "0.0"]])
    _write_json(d / "va9/va9_facts.json", {"n_rewritten_tags": 33})
    fam = {"n_seeds": 5, "p_exact": 0.0625, "floor": 0.0625, "n_cells": 15}
    _write_json(d / "rb/a1/a1_paired.json", {
        "vs_D": dict(fam, T=0.1125, ci95_T=[0.0875, 0.138], n_cells_above=15),
        "vs_TAP": dict(fam, T=0.108, ci95_T=[0.093, 0.1215],
                       n_cells_above=13)})
    facts = ["axis", "n_undefined", "n_uniform", "n_kind_ridge",
             "n_kind_const"]
    for a in ("a1", "a2", "a3"):
        _write_csv(d / f"rb/{a}/{a}_object_facts.csv", facts,
                   [["x", 0, 0, 0, 0], ["y", 0, 0, 0, 0]])
    _write_csv(d / "rb/a2/a2_summary.csv",
               ["dataset", "object", "stability_mean"],
               [["MIMIC", MICE, "0.8436"], ["MIMIC", MICE_ROWS, "0.9351"],
                ["eICU", MICE, "0.8649"], ["eICU", MICE_ROWS, "0.8931"]])
    _write_csv(d / "rb/a3/a3_detection_counts.csv",
               ["batch", "kind", "condition", "detected", "n"],
               [["original", "inj", c, 6, 6] for c in SAT]
               + [["original", "inj", "interaction", 2, 3],
                  ["confirmatory", "inj", "interaction", 3, 6],
                  ["original", "inj", ZERO_INC, 4, 6]])
    _write_csv(d / "rb/a3/a3_rank_summary.csv",
               ["batch", "kind", "condition", "object", "n_runs", "n_rank1",
                "n_top3", "median_rank"],
               [["original", "inj", c, MICE, 6, 6, 6, "1.0"] for c in SAT]
               + [["original", "inj", "interaction", MICE, 3, 0, 1, "4.0"],
                  ["confirmatory", "inj", "interaction", MICE, 6, 0, 2,
                   "3.0"]])
    _write_json(d / "rb/a3_k4/a3_k4_summary.json",
                {"n_runs": 132, "n_pass": 132, "n_V2_bitwise": 132,
                 "all_pass": True, "va9_tags": 33})
    _reseal(d)
    long = []
    for imp, vals in (("SNI", ["0.87", "0.871", "0.869", "0.8725", "0.87"]),
                      ("MeanMode", ["0.888"] * 5)):
        long += [["B", "NHANES", "x", imp, "XGB", s + 1, "AUROC", v]
                 for s, v in enumerate(vals)]
    long += [["B", "NHANES", "x", "SNI", "LR", s, "AUROC", "0.99"]
             for s in range(1, 6)]
    _write_csv(res / OUTSIDE["long"],
               ["panel", "dataset", "task", "imputer", "model", "seed",
                "metric", "value"], long)
    _write_json(res / OUTSIDE["t42"], {
        "counts": [{"object": "SNI-D", "kind": "inj",
                    "condition": "interaction", "detected": 0, "n": 6},
                   {"object": "P", "kind": "inj",
                    "condition": "interaction", "detected": 1, "n": 6}],
        "interaction_counts": {"SNI-D": 0, "P": 1}})
    _write_json(res / OUTSIDE["conf"], {"counts": {"SNI-D": {
        "inj_confirmatory": {"detected": 0, "n": 6},
        "inj_pooled_gen3": {"detected": 0, "n": 9}}}})


def _parse(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if ln.startswith("%"):
            continue
        m = re.fullmatch(r"\\newcommand\{\\(rd[A-Za-z]+)\}\{(.*)\}", ln)
        if not m:
            raise ValueError(f"not a macro line: {ln!r}")
        out[m.group(1)] = m.group(2)
    return out


def _selftest() -> int:
    import shutil
    import tempfile
    ok = True

    def chk(c, m):
        nonlocal ok
        print(("[PASS] " if c else "[FAIL] ") + m)
        ok = ok and bool(c)

    def refused(src, res, out, exc=Refused):
        try:
            build(src, res, out)
        except exc:
            return True
        return False

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        src, res = base / "readouts", base / "results"
        _fake(src, res)
        out, M, A = build(src, res, base / "m.tex")
        got = _parse(out)
        head = out.read_text()
        chk(list(got) == ORDER and len(got) == 49,
            "49 macros, one per line, in the order of the macro table")
        chk(all(ok_ for ok_, _ in A.values()) and len(A) == 13,
            "A1-A13 evaluated and hold on the constructed directory")
        chk(got["rdEntDMedLo"] == "0.96" and got["rdEntDMedHi"] == "1.00"
            and got["rdEntTapMedLo"] == "0.86"
            and got["rdEntTapMedHi"] == "0.94"
            and got["rdStabLo"] == "0.766" and got["rdTapAgreeHi"] == "0.926",
            "half-even rounding on the stored decimal")
        chk(got["rdNoPriorDev"] == r"$3\times10^{-4}$"
            and got["rdTapThreadTol"] == r"$2\times10^{-15}$",
            "a bound is rounded up to one significant digit")
        chk(got["rdMiceTD"] == "+0.112" and got["rdMiceTDLo"] == "+0.088"
            and got["rdMiceTTapHi"] == "+0.122", "signed, three places")
        chk(got["rdLamGridValues"] == "60,480"
            and got["rdLamGridMargin"] == "0.006"
            and got["rdLamGridMax"] == "0.687", "thousands, margin, max")
        chk(got["rdIntRankD"] == "14.5" and got["rdIntRankTap"] == "10",
            "median ranks as stored without '.0'")
        chk(got["rdIntFirstMfLo"] == "5" and got["rdIntFirstMfHi"] == "6"
            and got["rdCtrlTopThreeD"] == "5" and got["rdMiceIntDet"] == "5"
            and got["rdMiceIntN"] == "9" and got["rdMiceP"] == "0.0625",
            "counts and sums")
        chk(got["rdNhanesXgbSni"] == "0.870"
            and got["rdNhanesXgbMeanMode"] == "0.888",
            "five-seed mean summed in decimal; other models ignored")
        chk(all(f"results/{rel} sha256 {_sha(res / rel)}" in head
                for rel in OUTSIDE.values())
            and f"{MANIFEST} sha256 {_sha(src / MANIFEST)}" in head,
            "header names the manifest and the three outside files by sha256")

        def tamper(rel, old, new, reseal=True, root=None):
            p = (root or src) / rel
            t = p.read_text()
            assert t.count(old) == 1, (rel, old)
            p.write_text(t.replace(old, new))
            if reseal and root is None:
                _reseal(src)
            return lambda: (p.write_text(t), reseal and root is None
                            and _reseal(src))

        sentinel = base / "keep.tex"
        for name, args in (
                ("A4", ("ra5/ra5_global.json", '"n_gt_ln2_total": 0',
                        '"n_gt_ln2_total": 1')),
                ("A13", ("rb/a3/a3_rank_summary.csv",
                         "original,inj,exact,MICE-coef,6,6",
                         "original,inj,exact,MICE-coef,6,5")),
                ("A11 pooled n", (OUTSIDE["conf"], '"n": 9', '"n": 8',
                                  False, res)),
                ("A12", (OUTSIDE["long"], "MeanMode,XGB,1,AUROC,0.888",
                         "MeanMode,XGB,1,AUROC,0.1", False, res))):
            sentinel.write_text("old")
            undo = tamper(*args)
            chk(refused(src, res, sentinel)
                and sentinel.read_text() == "old",
                f"assertion {name} failing: refused, existing file kept")
            undo()
        p = src / "ra3/ra3_summary.csv"
        keep = p.read_text()
        p.write_text(keep + "\n")
        chk(refused(src, res, base / "x1.tex", ManifestMismatch)
            and not (base / "x1.tex").exists(),
            "a changed readout file is refused")
        p.write_text(keep)
        (src / "extra.csv").write_text("x\n")
        chk(refused(src, res, base / "x2.tex", ManifestMismatch),
            "an unlisted readout file is refused")
        (src / "extra.csv").unlink()
        shutil.move(str(res / OUTSIDE["conf"]), str(base / "conf.json"))
        chk(refused(src, res, base / "x3.tex")
            and not (base / "x3.tex").exists(),
            "a missing outside file is refused")
        shutil.move(str(base / "conf.json"), str(res / OUTSIDE["conf"]))
        out2, _, _ = build(src, res, base / "m2.tex")
        chk(_parse(out2) == got, "restored inputs give the same macros")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        raise SystemExit(_selftest())
    out, M, A = build()
    for n in ORDER:
        print(f"\\{n:<22} {M[n][0]:<20} <- {M[n][1]}")
    for k, (ok_, what) in A.items():
        print(f"{k:<4} {'holds' if ok_ else 'FAILS'}: {what}")
    print(f"[OK] wrote {out}")
    raise SystemExit(0)
