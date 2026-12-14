"""P9-B controls (§3; CrossCheck ruler 3 §6; rulings 3-5 and supplements).

Runs first, before any other control, and stops at once on a difference
(ruling 4 supplement 1, as answered in the follow-up popup):
  ROWS  for each of the 15 synthetic cells, pilot_r21.measured_rows (unchanged)
        on the archived matrices read as t4f_perm_on_sni.stage_score reads
        them: the four pilot objects' common rows = the seven objects' common
        rows (pilot four + Permutation-on-SNI + SNI-D-retrained + P-alone);
        their counts = pilot_full_cells.csv n_rows_scored and
        t4f_sixway_cells.csv n_rows_common (only those columns are read).
        Only row names, counts and the equality are written.

Then every control runs and every result is written:
  K1  linear_gaussian / 2025, seed 2025: the registry's impute() path and the
      call fit() makes (MICE_v3.py:470) + registry.py:485's fill give tables
      equal cell by cell (floats bit for bit); MICEBaseline.fit()'s recorded
      sequence equals the direct call's, step by step and bit for bit.
  K2  t_final._family(t51_cluster_stats.fam_recovery(False)) printed as the
      paper prints it (T and CI +.3f, p .3f) = t_final.json recovery.D_vs_TAP;
      and rb_a1_recovery's rewrite of the loop body with the archived SNI-D in
      the object's place gives fam_recovery(False)'s blocks exactly.
  K3  rb_a2_stability on the archived MissForest-importance matrices: the 10
      pairs per dataset = fiveway_pairs.csv (rho and J@3, <= 1e-12); ruling 5
      (b): the rewritten TAP statement = fiveway_agreement_with_P.csv
      rho_with_P (2 datasets x 5 seeds, <= 1e-12).
  K5  t42_leakage._calib_q95(OUT, plan()) unchanged; detection score > q95 as
      :702 (original, 504 rows) and :846 (confirmatory, 72 rows, original
      pool :817) = t42_detection.csv / t42_confirmatory_detection.csv (q95 and
      score as read back from the CSV, bit for bit; detected equal).
  K5b ruling 3 supplement 1: the archived SNI-D calibration target_scores
      written by rb_common.write_scores_tree to a scratch tree; in a separate
      process OBJECTS is rebound to ["SNI-D"] and _calib_q95 called: equal, key
      by key, to K5's SNI-D thresholds and to the CSVs' SNI-D q95.
  K6  rb_common.k6_tests (constructed tables only).
  R7  report only: main-grid MICE, MIMIC / eICU MAR 30% seed 1, rerun as
      run_grid.run_cell's first half; the in-memory table serialized as
      run_grid.py:290 does and compared with the archived imputed.csv (bytes;
      cells). Only counts and differences are written.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_controls.py --scratch DIR
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import csv
import io
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import rb_common as rb

TOL = 1e-12
T_FINAL = rc.RESULTS / "T5_stats" / "t_final.json"
T4F = rc.RESULTS / "T4_perm_on_sni"
PILOT_CELLS = rc.RESULTS / "T2.5_pilot" / "pilot_full_cells.csv"
SEEDS5 = [1, 2, 3, 5, 8]


def _csv_rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _max_or_none(col: pd.Series):
    v = pd.to_numeric(col, errors="coerce").dropna()
    return float(v.max()) if len(v) else None


def printed(fam: dict) -> dict:
    """fig_scoreboard.py:165-169 / response_letter.py:79-82 formats."""
    return {"T": f"{fam['T']:+.3f}", "ci_lo": f"{fam['ci95_T'][0]:+.3f}",
            "ci_hi": f"{fam['ci95_T'][1]:+.3f}", "p_exact": f"{fam['p_exact']:.3f}"}


def compare_rows(new: list[dict], arch: list[dict], str_keys: tuple, float_keys: tuple,
                 bool_keys: tuple) -> list[str]:
    """Row-by-row, in order. Floats compare as float(csv text) == value."""
    out = []
    if len(new) != len(arch):
        return [f"{len(new)} recomputed rows vs {len(arch)} archived"]
    for i, (a, b) in enumerate(zip(new, arch)):
        for k in str_keys:
            if str(a[k]) != b[k]:
                out.append(f"row {i}: {k} {a[k]!r} != {b[k]!r}")
        for k in float_keys:
            if float(a[k]) != float(b[k]):
                out.append(f"row {i}: {k} differs")
        for k in bool_keys:
            if str(bool(a[k])) != b[k]:
                out.append(f"row {i}: {k} {a[k]} != {b[k]}")
    return out


# --------------------------------------------------------------------------- #
def rows_check() -> tuple[bool, pd.DataFrame]:
    import rb_a1_recovery as a1
    from pilot_r21 import load_cell
    pf = pd.read_csv(PILOT_CELLS, usecols=["regime", "seed", "n_rows_scored"])
    sx = pd.read_csv(T4F / "t4f_sixway_cells.csv", usecols=["regime", "seed", "n_rows_common"])
    rows = []
    for regime in a1.REGIMES:
        for s in a1.SSEEDS:
            complete, *_r = load_cell(regime, s)
            cols = list(complete.columns)
            mats = a1.pilot_mats(regime, s, cols)
            pc = a1.common_rows(mats)
            seven = dict(mats)
            for name, fn in (("Permutation-on-SNI", f"PERM_{regime}_s{s}.csv"),
                             ("SNI-D-retrained", f"D_RETR_{regime}_s{s}.csv")):
                seven[name] = pd.read_csv(T4F / fn, index_col=0).reindex(
                    index=cols, columns=cols).fillna(0.0)
            seven["P-alone"] = a1.tap_mat(regime, s, cols)
            sc = a1.common_rows(seven)
            n_pf = sorted(set(pf[(pf.regime == regime) & (pf.seed == s)].n_rows_scored))
            n_sx = sorted(set(sx[(sx.regime == regime) & (sx.seed == s)].n_rows_common))
            rows.append({"regime": regime, "seed": s, "n_objects_pilot": len(mats),
                         "n_objects_seven": len(seven),
                         "pilot_common_rows": ";".join(c for c, k in zip(cols, pc) if k),
                         "seven_common_rows": ";".join(c for c, k in zip(cols, sc) if k),
                         "n_pilot_common": int(pc.sum()), "n_seven_common": int(sc.sum()),
                         "sets_equal": bool((pc == sc).all()),
                         "pilot_full_cells_n_rows_scored": ";".join(map(str, n_pf)),
                         "t4f_sixway_n_rows_common": ";".join(map(str, n_sx)),
                         "counts_match": n_pf == [int(pc.sum())] and n_sx == [int(sc.sum())]})
    df = pd.DataFrame(rows)
    return bool(len(df) == 15 and df.sets_equal.all() and df.counts_match.all()), df


def k1() -> tuple[bool, dict]:
    from pilot_r21 import load_cell
    complete, missing, mask, G, cat, cont, _ = load_cell("linear_gaussian", 2025)
    Xa, Xb, s_direct, s_fit = rb.k1_paths(missing, cat, cont, 2025)
    fb = rb.frames_bitwise(Xa, Xb, cat, cont)
    eq, why = rb.sequences_equal(s_direct, s_fit)
    kinds = sorted({st["kind"] for st in s_fit})
    res = {"cell": "linear_gaussian / 2025", "seed": 2025, "tables": fb,
           "sequences_equal": eq, "sequences_detail": why, "n_steps": len(s_fit),
           "step_kinds": kinds, "n_cells": int(Xa.size)}
    return bool(fb["equal"] and eq), res


def k2() -> tuple[bool, dict]:
    import rb_a1_recovery as a1
    from t43_noprior_synth import PILOT
    from t51_cluster_stats import fam_recovery
    from t_final import _family
    sha0 = rc.sha256_file(T_FINAL)
    blocks = fam_recovery(False)
    fam = _family(blocks)
    pub = json.loads(T_FINAL.read_text())["recovery"]["D_vs_TAP"]
    p_new, p_pub = printed(fam), printed(pub)
    obj = {(rg, s): pd.read_csv(PILOT / f"D_{rg}_s{s}_SNI-D.csv", index_col=0)
           for rg in a1.REGIMES for s in a1.SSEEDS}
    _, _, b_tap, _ = a1.recovery(obj, "SNI-D")
    blocks_equal = (list(b_tap) == list(blocks)
                    and all(np.array_equal(b_tap[s], blocks[s]) for s in blocks))
    sha1 = rc.sha256_file(T_FINAL)
    res = {"printed_recomputed": p_new, "printed_published": p_pub,
           "printed_equal": p_new == p_pub,
           "exact_equal_T_ci_p": (fam["T"] == pub["T"] and fam["ci95_T"] == pub["ci95_T"]
                                  and fam["p_exact"] == pub["p_exact"]),
           "rewrite_blocks_equal_fam_recovery": bool(blocks_equal),
           "n_blocks": len(blocks), "units_per_block": [len(v) for v in blocks.values()],
           "t_final_sha256_before": sha0, "t_final_sha256_after": sha1}
    return bool(p_new == p_pub and blocks_equal and sha0 == sha1), res


def k3() -> tuple[bool, dict, pd.DataFrame, pd.DataFrame]:
    import rb_a2_stability as a2
    pairs = _csv_rows(rc.T3_FIVE / "fiveway_pairs.csv")
    agree = _csv_rows(rc.T3_FIVE / "fiveway_agreement_with_P.csv")
    prow, rrow = [], []
    for ds in ("MIMIC", "eICU"):
        D, feats, P = a2.archived_inputs(ds)
        raw = {s: pd.read_csv(rc.T3_FIVE / f"D_{ds}_seed{s}_MissForest-importance.csv",
                              index_col=0).reindex(index=feats, columns=feats) for s in SEEDS5}
        keep, mats, prs = a2.stability_rows(raw, f"{ds}|MissForest-importance")
        arch = {(r["a"], r["b"]): r for r in pairs if r["group"] == f"{ds}|MissForest-importance"}
        for p in prs:
            a = arch.get((str(p["a"]), str(p["b"])))
            rec = {"dataset": ds, "a": p["a"], "b": p["b"], "rows": p["rows"],
                   "found": a is not None}
            if a is not None:
                rec.update({"rows_equal": a["rows"] == p["rows"],
                            "spearman_absdiff": abs(float(a["spearman"]) - p["spearman"]),
                            "top3_absdiff": abs(float(a["top3_jaccard"]) - p["top3_jaccard"])})
            prow.append(rec)
        for s in SEEDS5:
            v = a2.tap_rho(raw[s], P, keep)
            a = [r for r in agree if r["dataset"] == ds and r["seed"] == str(s)
                 and r["method"] == "MissForest-importance"]
            rrow.append({"dataset": ds, "seed": s, "found": len(a) == 1,
                         "rho_absdiff": abs(float(a[0]["rho_with_P"]) - v) if len(a) == 1 else None})
        n_arch = len(arch)
        if n_arch != 10:
            prow.append({"dataset": ds, "found": False, "note": f"{n_arch} archived pairs"})
    pdf, rdf = pd.DataFrame(prow), pd.DataFrame(rrow)
    ok_p = (len(pdf) == 20 and pdf.found.all() and pdf.rows_equal.all()
            and (pdf.spearman_absdiff <= TOL).all() and (pdf.top3_absdiff <= TOL).all())
    ok_r = len(rdf) == 10 and rdf.found.all() and (rdf.rho_absdiff <= TOL).all()
    res = {"pairs_ok": bool(ok_p), "tap_rho_ok": bool(ok_r),
           "max_pair_absdiff": _max_or_none(pd.concat([pdf.get("spearman_absdiff", pd.Series(dtype=float)),
                                                       pdf.get("top3_absdiff", pd.Series(dtype=float))])),
           "max_rho_absdiff": _max_or_none(rdf.get("rho_absdiff", pd.Series(dtype=float)))}
    return bool(ok_p and ok_r), res, pdf, rdf


def k5() -> tuple[bool, dict, dict]:
    import t42_leakage as t42
    q95 = t42._calib_q95(t42.OUT, t42.plan())
    orig = []
    for (tag, ds, s, kind, cls, rho) in t42.plan():
        if kind == "calib":
            continue
        rec = t42._load_scores(t42.OUT / "runs" / tag)
        t, cn = rec["meta"]["target"], rec["meta"]["condition"]
        for obj in t42.OBJECTS:
            score = rec["target_scores"].get(obj, {}).get(t)
            if score is None:
                continue
            thr = q95[(obj, ds, t)]
            orig.append({"object": obj, "dataset": ds, "host_seed": s, "condition": cn,
                         "kind": kind, "target": t, "score": score, "q95": thr,
                         "detected": bool(score > thr)})          # t42_leakage.py:702
    conf = []
    for (tag, ds, s, kind, cls, rho) in t42.conf_plan():
        if cls != "interaction":
            continue
        rec = t42._load_scores(t42.OUT / "runs" / tag)
        gen3 = "beta_residualisation" in rec["meta"]
        t = rec["meta"]["target"]
        for obj in t42.OBJECTS:
            score = rec["target_scores"].get(obj, {}).get(t)
            if score is None:
                continue
            conf.append({"tag": tag, "object": obj, "dataset": ds, "host_seed": s,
                         "kind": kind, "target": t, "score": float(score),
                         "q95": q95[(obj, ds, t)], "gen3": gen3,
                         "detected": bool(score > q95[(obj, ds, t)])})   # :846
    a_orig = _csv_rows(rc.T4L / "t42_detection.csv")
    a_conf = _csv_rows(rc.T4L / "t42_confirmatory_detection.csv")
    m1 = compare_rows(orig, a_orig, ("object", "dataset", "host_seed", "condition", "kind", "target"),
                      ("score", "q95"), ("detected",))
    m2 = compare_rows(conf, a_conf, ("tag", "object", "dataset", "host_seed", "kind", "target"),
                      ("score", "q95"), ("detected",))
    res = {"original_rows": len(orig), "original_archived_rows": len(a_orig),
           "original_mismatches": m1[:50], "n_original_mismatches": len(m1),
           "confirmatory_rows": len(conf), "confirmatory_archived_rows": len(a_conf),
           "confirmatory_all_gen3": all(r["gen3"] for r in conf),
           "confirmatory_mismatches": m2[:50], "n_confirmatory_mismatches": len(m2),
           "n_thresholds": len(q95)}
    # P9-A VA9's open question (§3): the double-written calibration runs whose
    # last write _calib_q95 reads (listing only; no score is read here)
    v9 = rc.read_own_csv(rc.OUT / "va9" / "va9_tags.csv")
    res["va9_calibration_tags"] = sorted(v9[v9.kind == "calib"].tag)
    ok = (not m1 and not m2 and len(orig) == 504 and len(conf) == 72
          and res["confirmatory_all_gen3"])
    return ok, res, q95


def k5b(scratch: Path, q95: dict) -> tuple[bool, dict]:
    import t42_leakage as t42
    calib = [tag for (tag, ds, s, kind, *_x) in t42.plan() if kind == "calib"]
    scores = {tag: {"SNI-D": t42._load_scores(t42.OUT / "runs" / tag)["target_scores"]["SNI-D"]}
              for tag in calib}
    base = Path(scratch) / "q95_base_K5b"
    n = rb.write_scores_tree(base, scores)
    qc = rb.q95_in_child(base, "SNI-D")
    qref = {k: v for k, v in q95.items() if k[0] == "SNI-D"}
    csv_bad, n_csv = [], 0
    for path in ("t42_detection.csv", "t42_confirmatory_detection.csv"):
        for r in _csv_rows(rc.T4L / path):
            if r["object"] != "SNI-D":
                continue
            n_csv += 1
            if qc.get(("SNI-D", r["dataset"], r["target"])) != float(r["q95"]):
                csv_bad.append(f"{path}: {r['dataset']} {r['target']}")
    res = {"calibration_runs_written": n, "scratch_tree": str(base),
           "child_thresholds": len(qc), "reference_thresholds": len(qref),
           "equal_to_calib_q95_OUT_plan": qc == qref,
           "csv_sni_d_rows_checked": n_csv, "csv_mismatches": csv_bad,
           "method": "OBJECTS rebound to ['SNI-D'] in a separate process (rb_q95_rebound.py); "
                     "t42_leakage.py unchanged"}
    return bool(n == 42 and qc == qref and not csv_bad and n_csv > 0), res


def k6() -> tuple[bool, list]:
    out = []

    def check(cond, msg):
        out.append({"test": msg, "pass": bool(cond)})
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    rb.k6_tests(check)
    return bool(len(out) == 4 and all(o["pass"] for o in out)), out


def r7() -> dict:
    import run_grid as rg
    out = {}
    for ds in ("MIMIC", "eICU"):
        rdir = rc.GRID / f"{ds}_MAR_30per_MICE_s1"
        cfg = json.loads((rdir / "run_config.json").read_text())
        inp, seed = cfg["inputs"], int(cfg["seeds"]["run"])
        complete, missing, mask_df, schema, feats, mask_md5 = rg.load_case(
            ds, inp["mechanism"], inp["rate"], seed, Path(inp["table_dir"]), Path(inp["mask_dir"]))
        rg.determinism.apply("deterministic", seed=seed)
        imp, is_sni = rg._build("MICE", schema, seed, bool(cfg["params"]["use_gpu"]))
        rg._apply_training_protocol("MICE", imp, is_sni)
        X = imp.impute(missing, schema)
        buf = io.StringIO()
        X.to_csv(buf, index=False, float_format="%.17g")
        new = buf.getvalue().encode()
        old = (rdir / "imputed.csv").read_bytes()
        A = pd.read_csv(io.BytesIO(new))
        B = pd.read_csv(io.BytesIO(old))
        cont, cat = list(schema.continuous_vars), list(schema.categorical_vars)
        rec = {"bytes_equal": new == old, "mask_md5_equal_run_config": mask_md5 == inp["mask_md5"],
               "same_columns": list(A.columns) == list(B.columns), "same_shape": A.shape == B.shape,
               "pythonhashseed_run_config": cfg["seeds"].get("pythonhashseed")}
        if rec["same_columns"] and rec["same_shape"]:
            a, b = A[cont].to_numpy(float), B[cont].to_numpy(float)
            neq = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            rec.update({"n_cont_cells": int(a.size), "n_cont_cells_unequal": int(neq.sum()),
                        "max_abs_diff_cont": float(np.nanmax(np.abs(a - b))) if a.size else 0.0,
                        "n_cat_cells": int(A[cat].size),
                        "n_cat_cells_unequal": int((A[cat].astype(str).to_numpy()
                                                    != B[cat].astype(str).to_numpy()).sum())})
        out[ds] = rec
    return out


def _run(name, fn, results):
    try:
        return fn()
    except rc.StopReport:
        raise
    except Exception as exc:                     # recorded, the control fails
        # only the exception type goes into the result file (an exception
        # message could quote a cell); the traceback goes to the log, which is
        # read before anything is packed
        results[name] = {"pass": False, "error": type(exc).__name__}
        print(f"[{name}] ERROR {exc!r}\n{traceback.format_exc()}", flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    if (Path(a.scratch) / "q95_base_K5b").exists():
        raise rc.Refuse(f"{Path(a.scratch) / 'q95_base_K5b'} exists; the K5b tree is written fresh")
    od = rc.out_dir("rb/controls", a.out_suffix)
    print(f"[start] controls first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    results = {}
    ok, df = rows_check()
    rc.write_csv(df, od / "rows_pilot_vs_seven.csv", prov)
    results["ROWS"] = {"pass": ok, "n_cells": int(len(df)),
                       "n_sets_equal": int(df.sets_equal.sum()),
                       "n_counts_match": int(df.counts_match.sum())}
    print(f"[ROWS] pass={ok}", flush=True)
    if not ok:
        rc.write_json({"results": results, "all_pass": False,
                       "stopped_after": "ROWS (ruling 4 supplement 1)"}, od / "controls_summary.json", prov)
        raise rc.StopReport("5", "ruling 4 supplement 1: pilot common rows differ from the "
                                 "seven-object common rows (or the counts differ)")
    r = _run("K1", k1, results)
    if r:
        results["K1"] = {"pass": r[0], **r[1]}
    r = _run("K2", k2, results)
    if r:
        results["K2"] = {"pass": r[0], **r[1]}
    r = _run("K3", k3, results)
    if r:
        results["K3"] = {"pass": r[0], **r[1]}
        rc.write_csv(r[2], od / "k3_pairs.csv", prov)
        rc.write_csv(r[3], od / "k3_tap_rho.csv", prov)
    r = _run("K5", k5, results)
    q95 = None
    if r:
        results["K5"] = {"pass": r[0], **r[1]}
        q95 = r[2]
    if q95 is not None:
        r = _run("K5b", lambda: k5b(Path(a.scratch), q95), results)
        if r:
            results["K5b"] = {"pass": r[0], **r[1]}
    else:
        results["K5b"] = {"pass": False, "error": "K5 did not produce thresholds"}
    r = _run("K6", k6, results)
    if r:
        results["K6"] = {"pass": r[0], "tests": r[1]}
    r = _run("R7", r7, results)
    if r:
        results["R7"] = {"report_only": True, **r}
    gating = ["ROWS", "K1", "K2", "K3", "K5", "K5b", "K6"]
    allok = all(results.get(k, {}).get("pass") for k in gating)
    rc.write_json({"results": results, "gating": gating, "all_pass": bool(allok)},
                  od / "controls_summary.json", prov)
    for k in gating:
        print(f"{k}: {'PASS' if results.get(k, {}).get('pass') else 'FAIL'}", flush=True)
    if "MIMIC" in results.get("R7", {}):
        print("R7: " + json.dumps({ds: {k: v for k, v in results["R7"][ds].items()}
                                    for ds in ("MIMIC", "eICU")}), flush=True)
    if not allok:
        raise rc.StopReport("2", "a control failed: " + ", ".join(
            k for k in gating if not results.get(k, {}).get("pass")))
    print("[CONTROLS PASS]", flush=True)
    return 0


# --------------------------------------------------------------------------- #
def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_controls: " + msg, flush=True)
        ok = ok and bool(cond)

    fam = {"T": -0.0424, "ci95_T": [-0.09, 0.0049999], "p_exact": 0.0626}
    check(printed(fam) == {"T": "-0.042", "ci_lo": "-0.090", "ci_hi": "+0.005", "p_exact": "0.063"},
          "printed formats: T and CI +.3f, p .3f")
    new = [{"o": "a", "x": 0.1 + 0.2, "d": True}, {"o": "b", "x": 1 / 3, "d": False}]
    arch = [{"o": "a", "x": repr(0.1 + 0.2), "d": "True"}, {"o": "b", "x": repr(1 / 3), "d": "False"}]
    check(compare_rows(new, arch, ("o",), ("x",), ("d",)) == [], "row comparison: equal rows pass")
    arch2 = [dict(arch[0]), dict(arch[1], x="0.3333333333333333", d="True")]
    arch2[0]["x"] = "0.3"
    m = compare_rows(new, arch2, ("o",), ("x",), ("d",))
    check(len(m) == 2 and "row 0: x differs" in m and "row 1: d False != True" in m,
          "row comparison catches a float off by rounding and a flipped flag")
    check(compare_rows(new, arch[:1], ("o",), (), ()) == ["2 recomputed rows vs 1 archived"],
          "row comparison catches a length difference")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
