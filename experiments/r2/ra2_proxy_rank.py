"""P9-A RA2 -- rank of the proxy in the attacked target's row (unit 3-2).

§4 RA2 and declared reading 8: for each of the 138 leakage runs and each of
the six audit objects, the proxy's rank in the target row is recomputed from
M_<object>.csv with the convention of t42_leakage.py:470-483 (1 = top;
1 + cells strictly greater, own column dropped; r2common.ranks_like_t42).
K4 (controls.py) proves the recomputation equals the stored row_ranks.

Readouts per object x condition:
  * original batch, 7 conditions, 6 injections each: #rank 1, #top 3, median;
  * the same for each condition's 6 permutation nulls;
  * confirmatory batch (interaction): 6 injections, 6 nulls, listed apart;
  * random-proxy calibration, 42 runs: the same three numbers.
Medians: numpy.median. Injection specification table: organized from the §2
metadata table only (no computation).

The target of a run is scores.json meta.target; it must equal the metadata
table's target (stop otherwise).

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra2_proxy_rank.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import json

import numpy as np
import pandas as pd

ORIG_CONDITIONS = ["exact", "noisy95", "noisy80", "noisy60", "interaction",
                   "consequence", "decoy"]


def recompute_run(tag: str) -> dict:
    """Everything K4 and RA2 need from one run directory."""
    rdir = rc.T4L / "runs" / tag
    rec = json.loads((rdir / "scores.json").read_text())
    out = {"tag": tag, "meta": rec["meta"], "stored_row_ranks": rec["row_ranks"],
           "stored_target_scores": rec["target_scores"], "objects": {}}
    for obj in rc.OBJECTS:
        f = rdir / f"M_{obj}.csv"
        if not f.exists():
            raise rc.StopReport("5", f"missing input {f}")
        M = rc.read_exact(f)
        ts, rr = rc.ranks_like_t42(M)
        out["objects"][obj] = {"target_scores": ts, "row_ranks": rr}
    return out


def recompute_all() -> tuple[list[dict], dict]:
    meta = rc.load_meta()
    runs = {}
    for m in meta:
        r = recompute_run(m["tag"])
        if r["meta"]["target"] != m["target"]:
            raise rc.StopReport("5", f"{m['tag']}: scores.json target "
                                f"{r['meta']['target']!r} != metadata {m['target']!r}")
        runs[m["tag"]] = r
    return meta, runs


def per_run_table(meta: list[dict], runs: dict) -> pd.DataFrame:
    rows = []
    for m in meta:
        r, t = runs[m["tag"]], m["target"]
        for obj in rc.OBJECTS:
            rr = r["objects"][obj]["row_ranks"]
            if t not in rr:
                raise rc.StopReport("5", f"{m['tag']} {obj}: proxy has no value in target row {t!r}")
            rows.append({"tag": m["tag"], "batch": m["batch"], "kind": m["kind"],
                         "condition": m["condition"], "dataset": m["dataset"],
                         "host_seed": m["host_seed"], "target": t, "object": obj,
                         "proxy_score": r["objects"][obj]["target_scores"][t],
                         "rank": rr[t]})
    return pd.DataFrame(rows)


def summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    groups = ([("original", "inj", c, 6) for c in ORIG_CONDITIONS]
              + [("original", "null", c, 6) for c in ORIG_CONDITIONS]
              + [("confirmatory", "inj", "interaction", 6),
                 ("confirmatory", "null", "interaction", 6),
                 ("original", "calib", "calib", 42)])
    out = []
    for batch, kind, cond, n_exp in groups:
        for obj in rc.OBJECTS:
            g = per_run[(per_run.batch == batch) & (per_run.kind == kind)
                        & (per_run.condition == cond) & (per_run.object == obj)]
            if len(g) != n_exp:
                raise rc.StopReport("5", f"{batch}/{kind}/{cond}/{obj}: {len(g)} runs, expected {n_exp}")
            r = g["rank"].to_numpy()
            out.append({"batch": batch, "kind": kind, "condition": cond, "object": obj,
                        "n_runs": int(len(r)), "n_rank1": int((r == 1).sum()),
                        "n_top3": int((r <= 3).sum()), "median_rank": float(np.median(r))})
    return pd.DataFrame(out)


def spec_table(meta: list[dict]) -> pd.DataFrame:
    keep = ["batch", "planned_order_in_batch", "tag", "dataset", "host_seed", "kind",
            "condition", "target", "partner", "construction_generation"]
    df = pd.DataFrame([{k: m.get(k) for k in keep} for m in meta])
    return df.sort_values(["batch", "planned_order_in_batch"], kind="stable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA2 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra2", a.out_suffix)
    meta, runs = recompute_all()
    per_run = per_run_table(meta, runs)
    summ = summarize(per_run)
    rc.write_csv(per_run, od / "ra2_ranks_per_run.csv", prov)
    rc.write_csv(summ, od / "ra2_summary.csv", prov)
    rc.write_csv(spec_table(meta), od / "ra2_injection_spec.csv", prov)
    print(f"[done] RA2 -> {od} ({len(per_run)} run x object rows)", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra2: " + msg, flush=True)
        ok = ok and bool(cond)

    rows = []
    for i, rk in enumerate([1, 1, 2, 3, 5, 9]):
        rows.append({"tag": f"t{i}", "batch": "original", "kind": "inj",
                     "condition": "exact", "dataset": "X", "host_seed": 1,
                     "target": "a", "object": "SNI-D", "proxy_score": 0.0, "rank": rk})
    g = pd.DataFrame(rows)
    r = g["rank"].to_numpy()
    check(int((r == 1).sum()) == 2 and int((r <= 3).sum()) == 4
          and float(np.median(r)) == 2.5,
          "rank-1 count 2, top-3 count 4, median of 6 = mean of 3rd and 4th (2.5)")
    try:
        summarize(g)
        check(False, "incomplete groups stop")
    except rc.StopReport:
        check(True, "a group with the wrong number of runs stops")
    spec = spec_table([{"batch": "original", "planned_order_in_batch": 2, "tag": "b"},
                       {"batch": "confirmatory", "planned_order_in_batch": 1, "tag": "c"},
                       {"batch": "original", "planned_order_in_batch": 1, "tag": "a"}])
    check(list(spec.tag) == ["c", "a", "b"], "spec table ordered by batch, planned order")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
