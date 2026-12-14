"""P9-A RA6 -- one archived injection case (unit 3-13).

Selection rule (§4 RA6, written before any per-run result was seen): the
confirmatory batch's injection with planned order 1 in the §2 metadata table,
i.e. MIMIC_s5_interaction_inj (target hemoglobin_min, partner SpO2_min). The
script asserts this and never substitutes another run.

For each of the six audit objects:
  * every candidate source in the target row: score and rank (t42 convention);
  * the proxy's score and rank; the partner's rank;
  * the detection threshold and verdict from t42_confirmatory_detection.csv;
  * the proxy's rank in the permutation run MIMIC_s5_interaction_null.
Plus the code that defines the interaction proxy (file, line numbers, text).
Extraction only; no new statistic.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra6_case.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import csv
import json

import pandas as pd

CASE = "MIMIC_s5_interaction_inj"
NULL = "MIMIC_s5_interaction_null"
T42 = rc.CODE_ROOT / "experiments" / "t42_leakage.py"
# (first, last, anchor line, anchor text, what)
CODE_SPANS = [
    (145, 160, 145, "def _partners_ranked(", "partner ranking (ascending |corr| for interaction)"),
    (163, 215, 179, 'if cls == "interaction":', "make_proxy: signature and the interaction branch"),
    (349, 377, 349, 'if cls in ("interaction", "decoy"):',
     "run_case: partner selection with fallback; permutation for the null"),
    (832, 834, 833, "assert gen3, (", "confirmatory guard: every run carries the gen-3 marker"),
]


def select_case(meta: list[dict]) -> dict:
    conf = [m for m in meta if m["batch"] == "confirmatory" and m["planned_order_in_batch"] == 1]
    if len(conf) != 1 or conf[0]["tag"] != CASE or conf[0]["target"] != "hemoglobin_min" \
            or conf[0]["partner"] != "SpO2_min":
        raise rc.StopReport("5", f"selection rule does not give {CASE}: {conf}")
    nul = [m for m in meta if m["tag"] == NULL]
    if len(nul) != 1 or nul[0]["target"] != conf[0]["target"]:
        raise rc.StopReport("5", f"{NULL} missing or with another target")
    return conf[0]


def code_lines() -> list[dict]:
    lines = T42.read_text().split("\n")
    out = []
    for a, b, anc, text, what in CODE_SPANS:
        if text not in lines[anc - 1]:
            raise rc.StopReport("5", f"t42_leakage.py:{anc} no longer holds {text!r}")
        out.append({"file": "experiments/t42_leakage.py", "lines": f"{a}-{b}", "what": what,
                    "text": "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(a, b + 1))})
    return out


def case_tables(case: dict, M_inj: dict, M_null: dict, det_rows: list[dict]):
    t, partner = case["target"], case["partner"]
    cand_rows, obj_rows = [], []
    for obj in rc.OBJECTS:
        cr = rc.candidate_ranks(M_inj[obj], t)
        cr.insert(0, "object", obj)
        cr["is_proxy"] = cr.candidate == rc.PROXY
        cr["is_partner"] = cr.candidate == partner
        cand_rows.append(cr)
        _, rr_null = rc.ranks_like_t42(M_null[obj])
        ts, rr = rc.ranks_like_t42(M_inj[obj])
        det = [r for r in det_rows if r["tag"] == case["tag"] and r["object"] == obj]
        if len(det) != 1:
            raise rc.StopReport("5", f"{obj}: {len(det)} rows in t42_confirmatory_detection.csv")
        prow = cr[cr.is_proxy].iloc[0]
        if prow["rank"] != rr[t] or prow["score"] != ts[t]:
            raise rc.StopReport("6", f"{obj}: candidate table disagrees with the t42 rank")
        obj_rows.append({"object": obj, "n_candidates": int(len(cr)),
                         "proxy_score": ts[t], "proxy_rank": rr[t],
                         "partner_rank": cr[cr.is_partner]["rank"].iloc[0],
                         "q95": float(det[0]["q95"]), "detected": det[0]["detected"],
                         "null_proxy_rank": rr_null.get(t)})
    return pd.concat(cand_rows, ignore_index=True), pd.DataFrame(obj_rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA6 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra6", a.out_suffix)
    case = select_case(rc.load_meta())
    M_inj = {o: rc.read_exact(rc.T4L / "runs" / CASE / f"M_{o}.csv") for o in rc.OBJECTS}
    M_null = {o: rc.read_exact(rc.T4L / "runs" / NULL / f"M_{o}.csv") for o in rc.OBJECTS}
    sj = json.loads((rc.T4L / "runs" / CASE / "scores.json").read_text())
    if sj["meta"].get("target") != case["target"] or sj["meta"].get("partner") != case["partner"]:
        raise rc.StopReport("5", "scores.json meta disagrees with the metadata table")
    with open(rc.T4L / "t42_confirmatory_detection.csv", newline="") as fh:
        det_rows = list(csv.DictReader(fh))
    cand, objs = case_tables(case, M_inj, M_null, det_rows)
    rc.write_csv(cand, od / "ra6_candidates.csv", prov)
    rc.write_csv(objs, od / "ra6_objects.csv", prov)
    rc.write_json({"case": case, "null_run": NULL, "scores_json_meta": sj["meta"],
                   "t42_leakage_sha256": rc.sha256_file(T42),
                   "construction_code": code_lines()}, od / "ra6_case.json", prov)
    print(f"[done] RA6 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    import numpy as np
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra6: " + msg, flush=True)
        ok = ok and bool(cond)

    meta = [{"batch": "confirmatory", "planned_order_in_batch": 1, "tag": CASE,
             "target": "hemoglobin_min", "partner": "SpO2_min"},
            {"batch": "confirmatory", "planned_order_in_batch": 2, "tag": NULL,
             "target": "hemoglobin_min", "partner": "SpO2_min"}]
    check(select_case(meta)["tag"] == CASE, "selection rule picks planned order 1")
    try:
        select_case([dict(meta[0], tag="other"), meta[1]])
        check(False, "substitution stops")
    except rc.StopReport:
        check(True, "any other run in planned order 1 stops (no substitution)")
    cols = ["hemoglobin_min", "SpO2_min", "x", rc.PROXY]
    idx = cols
    A = pd.DataFrame(np.array([[0, .2, .5, .3], [.1, 0, .1, .1], [.1, .1, 0, .1],
                               [.1, .1, .1, 0]], dtype=float), index=idx, columns=cols)
    Bn = A.copy()
    Bn.loc["hemoglobin_min", rc.PROXY] = 0.1
    M_inj = {o: A for o in rc.OBJECTS}
    M_null = {o: Bn for o in rc.OBJECTS}
    det = [{"tag": CASE, "object": o, "q95": "0.25", "detected": "True"} for o in rc.OBJECTS]
    cand, objs = case_tables(meta[0], M_inj, M_null, det)
    o = objs.iloc[0]
    check(o.proxy_rank == 2 and o.partner_rank == 3 and o.null_proxy_rank == 3
          and o.n_candidates == 3 and o.q95 == 0.25,
          "proxy rank 2 (x above), partner rank 3, null rank 3, 3 candidates")
    check(len(code_lines()) == 4 and code_lines()[1]["lines"] == "163-215",
          "construction code spans found at their anchors in t42_leakage.py")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
