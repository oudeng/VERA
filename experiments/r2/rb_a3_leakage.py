"""P9-B A3 -- leakage readouts of MICE-coef (§4.3 A3), two stages.

  --stage k4   rebuild the 132 rebuildable injected tables in memory and check
               them (K4, §3; rulings 1, 2 and supplements):
                 V0  rebuilt target and partner = scores.json meta target, partner;
                 V1  rebuilt corr(proxy, target) = meta.proxy_corr_with_target
                     (|diff| <= 1e-9), every run whose meta has the key;
                 V2  compute_P on the rebuilt table = the run's archived M_P.csv
                     (numpy.allclose, atol 1e-12, proxy column included).
               Listed by launch group (ruling 1 supplement; rule of
               reports/P9_B/tools/launch_groups.py, logs/06) and for the 33
               double-written tags of P9-A VA9. No MICE fit in this stage; any
               failure stops (§6.2).
  --stage fit  only after a K4 pass: rebuild again, fit MICE-coef once per run
               (seed = the run's host seed; M includes the proxy column),
               proxy score M[target, proxy], target_scores and row_ranks by
               r2common.ranks_like_t42 (t42_leakage.py:470-483). Thresholds
               (ruling 3 (a)): the calibration runs' MICE-coef target_scores
               are written to a scratch tree in scores.json's layout and
               t42_leakage._calib_q95 runs unchanged in a separate process with
               OBJECTS rebound (rb_q95_rebound.py). Detection is the published
               comparison score > q95 (t42_leakage.py:702; confirmatory :846
               with the original pool, :817).

Construction (ruling 2 (a)): t42_leakage.run_case builds the injected table
inline (:328-388) and then trains SNI, so it cannot be called. The glue below
is that block rewritten statement for statement, each block tagged with the
original lines; t42_leakage's own parts (attack_targets, _seed_index,
_cond_name, _partners_ranked, make_proxy, _corr, DATASETS, PROXY) are imported
and called unchanged. Nothing is trained; no table is written anywhere: the
rebuilt tables live in memory only (§1.5; CrossCheck ruler 3 §8).

The six runs whose construction generation the §2 metadata infers as gen2
(interaction, original batch) are not rebuilt (§4.3 A3).

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/rb_a3_leakage.py --stage k4
    env ... python -B experiments/r2/rb_a3_leakage.py --stage fit --scratch DIR
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import rb_common as rb

V1_TOL = 1e-9
V2_ATOL = 1e-12
B1, B2 = "2026-08-25 20:11", "2026-08-26 09:25"           # JOB_BOARD.md:326, :336
GROUPS = ["1 first launch", "2 restart 08-25 20:11", "3 backfill 08-26 09:25",
          "4 confirmatory batch"]
ORIG_INJ_CONDITIONS = ["exact", "noisy95", "noisy80", "noisy60", "consequence", "decoy"]
ALL_CONDITIONS = ["exact", "noisy95", "noisy80", "noisy60", "interaction",
                  "consequence", "decoy"]


# ---- glue begin: t42_leakage.py:328-388, rewritten (ruling 2 (a)) --------- #
def load_ds_inputs(ds: str) -> dict:
    """The per-dataset part of the glue; read once per dataset."""
    import t42_leakage as t42
    from prior_attribution import load_real_case
    # [t42:328]
    missing, mask_df, cat, cont = load_real_case(ds)
    # [t42:329-330]
    complete = pd.read_csv(rc.CODE_ROOT / "data" / "derived_shuffled"
                           / f"{ds}_complete.csv")[list(missing.columns)]
    # [t42:331]
    targets3 = t42.attack_targets(ds, cont)
    return {"missing": missing, "mask_df": mask_df, "cat": cat, "cont": cont,
            "complete": complete, "targets3": targets3}


def rebuild(inp: dict, tag: str, ds: str, host_seed: int, kind: str, cls, rho) -> dict:
    """One run's injected table, in memory."""
    import t42_leakage as t42
    missing, mask_df, cat, cont = inp["missing"], inp["mask_df"], inp["cat"], inp["cont"]
    complete, targets3 = inp["complete"], inp["targets3"]
    # [t42:334-335]
    t = targets3[t42._seed_index(host_seed) % len(targets3)]
    tv = pd.to_numeric(complete[t], errors="coerce").to_numpy(float)
    # [t42:337-342]
    meta = {"tag": tag, "dataset": ds, "host_seed": host_seed, "kind": kind,
            "condition": t42._cond_name(cls, rho) if cls else "calib",
            "target": t, "targets_ranked": targets3}
    rng = np.random.default_rng(
        50_000 + 1000 * t42._seed_index(host_seed)
        + 10 * t42.DATASETS.index(ds) + hash(meta["condition"]) % 997)
    # [t42:343-347]
    if kind == "calib":
        k = int(tag.rsplit("calib", 1)[1])
        prng = np.random.default_rng(9000 + 100 * host_seed + k)
        proxy = prng.standard_normal(len(complete))
        meta["partner"] = None
    else:
        # [t42:348-370]
        if cls in ("interaction", "decoy"):
            ranked = t42._partners_ranked(complete, cont, t,
                                          "min" if cls == "interaction" else "max")
            proxy, last, rejected = None, None, []
            cinfo: dict = {}
            for q in ranked[:5]:
                qv = pd.to_numeric(complete[q], errors="coerce"
                                   ).to_numpy(float)
                try:
                    proxy = t42.make_proxy(cls, rho, tv, qv, rng, info=cinfo)
                    meta["partner"] = q
                    break
                except AssertionError as exc:
                    last = exc
                    rejected.append({"partner": q, "reason": str(exc)})
                    print(f"[partner-fallback] {tag}: {q} rejected ({exc})",
                          flush=True)
            if proxy is None:
                raise AssertionError(
                    f"{tag}: no admissible partner among first 5 ({last})")
            meta["partner_fallback_rejected"] = rejected
            meta.update(cinfo)
        # [t42:371-373]
        else:
            meta["partner"] = None
            proxy = t42.make_proxy(cls, rho, tv, None, rng)
        # [t42:374-377]
        if kind == "null":
            nrng = np.random.default_rng(777 * host_seed
                                         + hash(meta["condition"]) % 997)
            proxy = proxy[nrng.permutation(len(proxy))]
        # [t42:378]
        meta["proxy_corr_with_target"] = t42._corr(proxy, tv)
    # [t42:380-388]
    cont_i = cont + [t42.PROXY]
    feats_i = cat + cont_i
    complete_i = complete.copy()
    complete_i[t42.PROXY] = proxy
    missing_i = missing.copy()
    missing_i[t42.PROXY] = proxy                      # fully observed
    mask_i = mask_df.copy()
    mask_i[t42.PROXY] = False
    missing_i, mask_i = missing_i[feats_i], mask_i[feats_i]
    return {"meta": meta, "missing_i": missing_i, "mask_i": mask_i, "cat": cat,
            "cont_i": cont_i, "feats_i": feats_i}
# ---- glue end -------------------------------------------------------------- #


def run_specs() -> dict:
    """tag -> (tag, ds, host_seed, kind, cls, rho) from plan() and conf_plan()."""
    import t42_leakage as t42
    return {r[0]: r for r in t42.plan() + t42.conf_plan()}


def is_gen2(m: dict) -> bool:
    return str(m["construction_generation"]).startswith("gen2")


def launch_group(m: dict) -> str:
    """Which launch wrote the archived (last) scores.json (ruling 1
    supplement; same rule as reports/P9_B/tools/launch_groups.py, logs/06):
    last write < 08-25 20:11 -> first launch; [20:11, 08-26 09:25) -> first
    launch for slices 1/4/7 (old-code workers left running), else the 20:11
    restart; >= 08-26 09:25 -> backfill wave; the confirmatory batch apart.
    Slice = (planned_order_in_batch - 1) mod 9 (stage_run: plan()[i::9])."""
    if m["batch"] == "confirmatory":
        return GROUPS[3]
    sl = (int(m["planned_order_in_batch"]) - 1) % 9
    t = str(m["scores_json_mtime_JST"])[:16]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", t):
        raise rc.StopReport("5", f"{m.get('tag')}: scores_json_mtime_JST {t!r} is not "
                                 f"'YYYY-MM-DD HH:MM...'; the launch-group rule cannot be applied")
    if t < B1:
        return GROUPS[0]
    if t < B2:
        return GROUPS[0] if sl in (1, 4, 7) else GROUPS[1]
    return GROUPS[2]


def hash_dependent(m: dict) -> bool:
    """Streams that use hash(condition): nulls, and injections other than
    exact (t42_leakage.py:340-342, :375-376); calibration and exact do not."""
    return m["kind"] == "null" or (m["kind"] == "inj" and m["condition"] != "exact")


def va9_tags() -> list:
    return list(rc.read_own_csv(rc.OUT / "va9" / "va9_tags.csv").tag)


def stored_meta(tag: str) -> dict:
    return json.loads((rc.T4L / "runs" / tag / "scores.json").read_text())["meta"]


def check_v0_v1(rebuilt_meta: dict, stored: dict) -> dict:
    rp = [r["partner"] for r in rebuilt_meta.get("partner_fallback_rejected", [])]
    sp = [r["partner"] for r in stored.get("partner_fallback_rejected", [])]
    out = {"V0_target": rebuilt_meta["target"] == stored.get("target"),
           "V0_partner": rebuilt_meta.get("partner") == stored.get("partner"),
           "V1_applicable": "proxy_corr_with_target" in stored,
           "V1_absdiff": None, "V1_pass": None,
           "info_rejected_partners_rebuilt": ";".join(rp),
           "info_rejected_partners_equal_meta": rp == sp}
    if out["V1_applicable"]:
        diff = abs(float(rebuilt_meta["proxy_corr_with_target"])
                   - float(stored["proxy_corr_with_target"]))
        out["V1_absdiff"], out["V1_pass"] = diff, bool(diff <= V1_TOL)
    return out


def check_v2(P_new: pd.DataFrame, P_arch: pd.DataFrame) -> dict:
    same_set = (sorted(map(str, P_new.index)) == sorted(map(str, P_arch.index))
                and sorted(map(str, P_new.columns)) == sorted(map(str, P_arch.columns)))
    out = {"V2_labels_equal": same_set,
           "V2_labels_same_order": list(map(str, P_new.index)) == list(map(str, P_arch.index))
           and list(map(str, P_new.columns)) == list(map(str, P_arch.columns)),
           "V2_proxy_column": rc.PROXY in list(map(str, P_arch.columns)),
           "V2_allclose": False, "V2_max_absdiff": None, "V2_bitwise": False}
    if same_set:
        a = P_new.to_numpy(float)
        b = P_arch.reindex(index=P_new.index, columns=P_new.columns).to_numpy(float)
        out["V2_allclose"] = bool(np.allclose(a, b, atol=V2_ATOL))
        out["V2_max_absdiff"] = float(np.max(np.abs(a - b)))
        out["V2_bitwise"] = bool(np.array_equal(a, b))
    return out


def rebuildable(meta_tab: list) -> list:
    rows = [m for m in meta_tab if not is_gen2(m)]
    if len(rows) != 132 or sum(is_gen2(m) for m in meta_tab) != 6:
        raise rc.StopReport("1", f"{len(rows)} rebuildable runs, expected 132 (6 gen2)")
    return rows


# --------------------------------------------------------------------------- #
# stage k4
# --------------------------------------------------------------------------- #
def stage_k4(suffix) -> int:
    from prior_attribution import compute_P
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    od = rc.out_dir("rb/a3_k4", suffix)
    print(f"[start] K4 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    meta_tab = rc.load_meta()
    specs = run_specs()
    if set(specs) != {m["tag"] for m in meta_tab}:
        raise rc.StopReport("1", "plan()+conf_plan() tags differ from the metadata table")
    runs = rebuildable(meta_tab)
    va9 = set(va9_tags())
    inputs = {ds: load_ds_inputs(ds) for ds in ("MIMIC", "eICU")}
    rows = []
    for i, m in enumerate(runs):
        tag, ds, s, kind, cls, rho = specs[m["tag"]]
        rec = {"tag": tag, "batch": m["batch"], "kind": kind, "condition": m["condition"],
               "dataset": ds, "host_seed": s, "launch_group": launch_group(m),
               "hash_dependent_stream": hash_dependent(m), "va9_double_written": tag in va9,
               "rebuild_error": ""}
        try:
            r = rebuild(inputs[ds], tag, ds, s, kind, cls, rho)
        except AssertionError as exc:
            rec.update({"rebuild_error": str(exc), "pass": False})
            rows.append(rec)
            print(f"[K4 FAIL] {tag}: rebuild raised ({exc})", flush=True)
            continue
        rec.update(check_v0_v1(r["meta"], stored_meta(tag)))
        P_new = compute_P(r["cat"], r["cont_i"], s, r["missing_i"], r["mask_i"])
        del r
        rec.update(check_v2(P_new, rc.read_exact(rc.T4L / "runs" / tag / "M_P.csv")))
        rec["pass"] = bool(rec["V0_target"] and rec["V0_partner"]
                           and rec["V1_pass"] is not False and rec["V2_allclose"])
        rows.append(rec)
        print(f"[K4 {'ok' if rec['pass'] else 'FAIL'}] {i + 1}/{len(runs)} {tag} "
              f"V0 {rec['V0_target'] and rec['V0_partner']} V1 {rec['V1_pass']} "
              f"V2 {rec['V2_allclose']} (bitwise {rec['V2_bitwise']})", flush=True)
    df = pd.DataFrame(rows)
    by_group = []
    for g in GROUPS:
        sub = df[df.launch_group == g]
        for hd in (True, False):
            ss = sub[sub.hash_dependent_stream == hd]
            by_group.append({"launch_group": g, "hash_dependent_stream": hd,
                             "n": int(len(ss)), "n_pass": int(ss["pass"].sum()),
                             "n_fail": int((~ss["pass"].astype(bool)).sum())})
        by_group.append({"launch_group": g, "hash_dependent_stream": "all",
                         "n": int(len(sub)), "n_pass": int(sub["pass"].sum()),
                         "n_fail": int((~sub["pass"].astype(bool)).sum())})
    groups_all = {m["tag"]: launch_group(m) for m in meta_tab}
    va9_rows = [{"tag": t, "launch_group": groups_all[t],
                 "rebuilt": t in set(df.tag),
                 "K4_pass": (bool(df.set_index("tag").loc[t, "pass"]) if t in set(df.tag) else None)}
                for t in sorted(va9)]
    for c in ("V0_target", "V0_partner", "V1_applicable", "V1_absdiff", "V1_pass",
              "V2_allclose", "V2_max_absdiff", "V2_bitwise"):
        if c not in df.columns:                   # every rebuild raised
            df[c] = None
    n_v1 = int(df["V1_applicable"].fillna(False).astype(bool).sum())
    summary = {"n_runs": int(len(df)), "n_pass": int(df["pass"].sum()),
               "n_V1_applicable": n_v1,
               "n_V0_pass": int((df["V0_target"].fillna(False).astype(bool)
                                 & df["V0_partner"].fillna(False).astype(bool)).sum()),
               "n_V1_pass": int(df["V1_pass"].fillna(False).astype(bool).sum()),
               "n_V2_pass": int(df["V2_allclose"].fillna(False).astype(bool).sum()),
               "n_V2_bitwise": int(df["V2_bitwise"].fillna(False).astype(bool).sum()),
               "max_V1_absdiff": _max_or_none(df["V1_absdiff"]),
               "max_V2_absdiff": _max_or_none(df["V2_max_absdiff"]),
               "n_rebuild_errors": int((df.rebuild_error != "").sum()),
               "by_launch_group": {g: {"n": int((df.launch_group == g).sum()),
                                       "n_pass": int(df[df.launch_group == g]["pass"].sum())}
                                   for g in GROUPS},
               "va9_tags": len(va9_rows),
               "all_pass": bool(len(df) == 132 and df["pass"].all() and n_v1 == 90)}
    rc.write_csv(df, od / "a3_k4_runs.csv", prov)
    rc.write_csv(pd.DataFrame(by_group), od / "a3_k4_by_group.csv", prov)
    rc.write_csv(pd.DataFrame(va9_rows), od / "a3_k4_va9_tags.csv", prov)
    rc.write_json(summary, od / "a3_k4_summary.json", prov)
    print(f"[K4] {summary['n_pass']}/{summary['n_runs']} pass; V1 applicable {n_v1}; "
          f"all_pass {summary['all_pass']}", flush=True)
    if not summary["all_pass"]:
        raise rc.StopReport("2", f"K4: {summary['n_runs'] - summary['n_pass']} of "
                                 f"{summary['n_runs']} runs fail; no MICE fit")
    return 0


# --------------------------------------------------------------------------- #
# stage fit
# --------------------------------------------------------------------------- #
def detection_counts(det: pd.DataFrame) -> pd.DataFrame:
    """§4.3 A3: injections by condition (original: six classes x 6, gen-3
    interaction 3; confirmatory interaction 6); nulls (original rebuildable
    39, confirmatory 6). Denominators asserted."""
    spec = ([("original", "inj", c, 6) for c in ORIG_INJ_CONDITIONS]
            + [("original", "inj", "interaction", 3),
               ("confirmatory", "inj", "interaction", 6)])
    out = []
    for batch, kind, cond, n_exp in spec:
        g = det[(det.batch == batch) & (det.kind == kind) & (det.condition == cond)]
        if len(g) != n_exp:
            raise rc.StopReport("5", f"{batch}/{kind}/{cond}: {len(g)} runs, expected {n_exp}")
        out.append({"batch": batch, "kind": kind, "condition": cond,
                    "detected": int(g.detected.sum()), "n": int(len(g))})
    for batch, n_exp in (("original", 39), ("confirmatory", 6)):
        g = det[(det.batch == batch) & (det.kind == "null")]
        if len(g) != n_exp:
            raise rc.StopReport("5", f"{batch}/null: {len(g)} runs, expected {n_exp}")
        out.append({"batch": batch, "kind": "null", "condition": "all rebuildable",
                    "detected": int(g.detected.sum()), "n": int(len(g))})
    return pd.DataFrame(out)


def rank_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    """P9-A RA2's readout (ra2_proxy_rank.summarize) for one object, with the
    rebuildable denominators."""
    groups = ([("original", "inj", c, 3 if c == "interaction" else 6) for c in ALL_CONDITIONS]
              + [("original", "null", c, 3 if c == "interaction" else 6) for c in ALL_CONDITIONS]
              + [("confirmatory", "inj", "interaction", 6),
                 ("confirmatory", "null", "interaction", 6),
                 ("original", "calib", "calib", 42)])
    out = []
    for batch, kind, cond, n_exp in groups:
        g = per_run[(per_run.batch == batch) & (per_run.kind == kind)
                    & (per_run.condition == cond)]
        if len(g) != n_exp:
            raise rc.StopReport("5", f"{batch}/{kind}/{cond}: {len(g)} runs, expected {n_exp}")
        r = g["rank"].to_numpy()
        out.append({"batch": batch, "kind": kind, "condition": cond, "object": rb.OBJ,
                    "n_runs": int(len(r)), "n_rank1": int((r == 1).sum()),
                    "n_top3": int((r <= 3).sum()), "median_rank": float(np.median(r))})
    return pd.DataFrame(out)


def _max_or_none(col: pd.Series):
    v = pd.to_numeric(col, errors="coerce").dropna()
    return float(v.max()) if len(v) else None


def stage_fit(suffix, scratch, k4_suffix=None) -> int:
    if not scratch:
        raise rc.Refuse("--stage fit needs --scratch (outside the workspace)")
    if (Path(scratch) / "q95_base_A3").exists():
        raise rc.Refuse(f"{Path(scratch) / 'q95_base_A3'} exists; the calibration tree "
                        f"is written fresh (checked before any fit)")
    k4f = rc.OUT / "rb" / ("a3_k4" if not k4_suffix else f"a3_k4_{k4_suffix}") / "a3_k4_summary.json"
    if not k4f.exists() or not json.loads(k4f.read_text()).get("all_pass"):
        raise rc.Refuse(f"{k4f} missing or not all_pass: no MICE fit before K4 passes")
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    base = Path(scratch) / "q95_base_A3"
    od = rc.out_dir("rb/a3", suffix)
    print(f"[start] A3 first fit at {rc.now_iso()} commit {commit}", flush=True)
    meta_tab = rc.load_meta()
    specs = run_specs()
    runs = rebuildable(meta_tab)
    inputs = {ds: load_ds_inputs(ds) for ds in ("MIMIC", "eICU")}
    ts_all, rr_all, facts, per_run = {}, {}, [], []
    for i, m in enumerate(runs):
        tag, ds, s, kind, cls, rho = specs[m["tag"]]
        r = rebuild(inputs[ds], tag, ds, s, kind, cls, rho)
        stored = stored_meta(tag)
        chk = check_v0_v1(r["meta"], stored)
        if not (chk["V0_target"] and chk["V0_partner"] and chk["V1_pass"] is not False):
            raise rc.StopReport("2", f"{tag}: the rebuild differs from the K4 stage's")
        M, f = rb.fit_coef(r["missing_i"], r["cat"], r["cont_i"], seed=s, labels=r["feats_i"])
        t = r["meta"]["target"]
        del r
        if rc.PROXY not in M.columns:
            raise rc.StopReport("5", f"{tag}: M has no {rc.PROXY} column")
        ts, rr = rc.ranks_like_t42(M)
        if t not in ts:
            raise rc.StopReport("5", f"{tag}: MICE-coef has no score in the target row {t!r}")
        ts_all[tag], rr_all[tag] = ts, rr
        facts.append(rb.facts_row("A3", tag, f))
        rc.write_csv(M, od / "M" / f"M_MICE-coef_{tag}.csv", prov, index=True)
        gen = (("gen3" if "beta_residualisation" in stored else "gen2")
               if m["condition"] == "interaction" else None)
        per_run.append({"tag": tag, "batch": m["batch"], "kind": kind,
                        "condition": m["condition"], "dataset": ds, "host_seed": s,
                        "generation": gen, "target": t, "score": ts[t], "rank": rr[t]})
        print(f"[fit] {i + 1}/{len(runs)} {tag}: kinds {f['kinds_of_taken_steps']}, "
              f"undefined {f['n_undefined']}, uniform {f['n_uniform']}", flush=True)
    per_run = pd.DataFrame(per_run)
    calib = {t: {rb.OBJ: ts_all[t]} for t in per_run[per_run.kind == "calib"].tag}
    if len(calib) != 42:
        raise rc.StopReport("5", f"{len(calib)} calibration runs, expected 42")
    rb.write_scores_tree(base, calib)
    q95 = rb.q95_in_child(base, rb.OBJ)
    det = []
    for row in per_run[per_run.kind != "calib"].itertuples(index=False):
        key = (rb.OBJ, row.dataset, row.target)
        if key not in q95:
            raise rc.StopReport("5", f"{row.tag}: no calibration threshold for {key}")
        thr = q95[key]
        detected = bool(row.score > thr)      # t42_leakage.py:702 (confirmatory :846)
        det.append({**row._asdict(), "object": rb.OBJ, "q95": thr, "detected": detected})
    det = pd.DataFrame(det)
    pool = {}
    for t in calib:
        ds = per_run.set_index("tag").loc[t, "dataset"]
        for f_, v in ts_all[t].items():
            pool.setdefault((ds, f_), []).append(v)
    q_rows = [{"object": o, "dataset": ds, "feature": f_, "q95": v,
               "pool_n": len(pool[(ds, f_)])} for (o, ds, f_), v in sorted(q95.items())]
    counts = detection_counts(det)
    ranks = rank_summary(per_run)
    rc.write_csv(pd.DataFrame(facts), od / "a3_object_facts.csv", prov)
    rc.write_csv(per_run, od / "a3_scores_ranks_per_run.csv", prov)
    rc.write_csv(pd.DataFrame(q_rows), od / "a3_q95.csv", prov)
    rc.write_csv(det, od / "a3_detection_per_run.csv", prov)
    rc.write_csv(counts, od / "a3_detection_counts.csv", prov)
    rc.write_csv(ranks, od / "a3_rank_summary.csv", prov)
    rc.write_json({"q95_method": "t42_leakage._calib_q95 unchanged, OBJECTS rebound to "
                                 "['MICE-coef'] in a separate process (rb_q95_rebound.py)",
                   "detection": "score > q95 (t42_leakage.py:702; confirmatory :846, "
                                "original pool :817)",
                   "interaction_note": "interaction = the 9 injections of the frozen "
                                       "construction only (original gen-3 3, confirmatory 6)",
                   "n_runs_fitted": int(len(per_run)), "scratch_tree": str(base)},
                  od / "a3_summary.json", prov)
    print(f"[done] A3 -> {od}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["k4", "fit"], required=True)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--out-suffix", default=None)
    ap.add_argument("--k4-suffix", default=None,
                    help="fit stage: the suffix of the K4 result folder it is gated on")
    a = ap.parse_args()
    if a.stage == "k4":
        return stage_k4(a.out_suffix)
    return stage_fit(a.out_suffix, a.scratch, a.k4_suffix)


# --------------------------------------------------------------------------- #
def _toy_inputs(n=3000, seed=17):
    g = np.random.default_rng(seed)
    t1, t2, t3, qi = (g.standard_normal(n) for _ in range(4))
    qc = t1 + 0.7 * g.standard_normal(n)
    complete = pd.DataFrame({"k": np.where(g.random(n) < 0.5, "u", "v"),
                             "t1": t1, "t2": t2, "t3": t3, "qi": qi, "qc": qc})
    mask = pd.DataFrame(False, index=complete.index, columns=complete.columns)
    for c in ("t1", "t2", "t3", "k"):
        mask[c] = g.random(n) < 0.3
    return {"missing": complete.mask(mask), "mask_df": mask, "cat": ["k"],
            "cont": ["t1", "t2", "t3", "qi", "qc"], "complete": complete,
            "targets3": ["t1", "t2", "t3"]}


def selftest() -> bool:
    import t42_leakage as t42
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_a3: " + msg, flush=True)
        ok = ok and bool(cond)

    inp = _toy_inputs()
    feats = ["k", "t1", "t2", "t3", "qi", "qc", rc.PROXY]
    built = {}
    for cls, rho in t42.CONDITIONS:
        cn = t42._cond_name(cls, rho)
        for kind in ("inj", "null"):
            built[(cn, kind)] = rebuild(inp, f"X_s1_{cn}_{kind}", "MIMIC", 1, kind, cls, rho)
    built[("calib", "calib")] = rebuild(inp, "X_s1_calib3", "MIMIC", 1, "calib", None, None)
    shape_ok = all(list(b["missing_i"].columns) == feats and list(b["mask_i"].columns) == feats
                   and b["missing_i"][rc.PROXY].notna().all() and not b["mask_i"][rc.PROXY].any()
                   and b["missing_i"].drop(columns=rc.PROXY).equals(inp["missing"][feats[:-1]])
                   for b in built.values())
    check(shape_ok, "column order cat + cont + [proxy]; proxy fully observed and unmasked; "
                    "the other cells untouched")
    check(all(b["meta"]["target"] == "t1" for b in built.values())
          and rebuild(inp, "X_s5_interaction_inj", "MIMIC", 5, "inj", "interaction", None
                      )["meta"]["target"] == "t1"
          and rebuild(inp, "X_s2_exact_inj", "MIMIC", 2, "inj", "exact", None)["meta"]["target"] == "t2",
          "target = targets3[seed index mod 3] (confirmatory seed 5 -> index 3 -> t1)")
    ex = built[("exact", "inj")]
    check(np.array_equal(ex["missing_i"][rc.PROXY].to_numpy(), inp["complete"].t1.to_numpy()),
          "exact proxy = the target's complete values")
    perm_ok = all(np.array_equal(np.sort(built[(cn, "inj")]["missing_i"][rc.PROXY].to_numpy()),
                                 np.sort(built[(cn, "null")]["missing_i"][rc.PROXY].to_numpy()))
                  for cn in ("exact", "noisy95", "interaction", "decoy"))
    check(perm_ok, "each null proxy is a permutation of its injection's proxy")
    check(built[("interaction", "inj")]["meta"]["partner"] in ("t2", "t3", "qi")
          and built[("decoy", "inj")]["meta"]["partner"] == "qc"
          and built[("exact", "inj")]["meta"]["partner"] is None
          and built[("calib", "calib")]["meta"]["partner"] is None,
          "partners: interaction least correlated, discrepancy control most correlated, none otherwise")
    again = rebuild(inp, "X_s1_noisy60_null", "MIMIC", 1, "null", "noisy", 0.60)
    check(np.array_equal(again["missing_i"][rc.PROXY].to_numpy(),
                         built[("noisy60", "null")]["missing_i"][rc.PROXY].to_numpy())
          and again["meta"]["proxy_corr_with_target"]
          == built[("noisy60", "null")]["meta"]["proxy_corr_with_target"],
          "the rebuild is deterministic")
    cal = built[("calib", "calib")]
    check("proxy_corr_with_target" not in cal["meta"]
          and np.array_equal(cal["missing_i"][rc.PROXY].to_numpy(),
                             np.random.default_rng(9000 + 100 * 1 + 3).standard_normal(3000)),
          "calibration proxy from default_rng(9000 + 100 s + k); no proxy_corr key")
    v = check_v0_v1(ex["meta"], {"target": "t1", "partner": None,
                                 "proxy_corr_with_target": ex["meta"]["proxy_corr_with_target"] + 5e-10})
    w = check_v0_v1(ex["meta"], {"target": "t2", "partner": None,
                                 "proxy_corr_with_target": ex["meta"]["proxy_corr_with_target"] + 2e-9})
    check(v["V0_target"] and v["V1_pass"] and not w["V0_target"] and w["V1_pass"] is False,
          "V0 / V1 checks (tolerance 1e-9)")
    P = pd.DataFrame(np.eye(3), index=list("abc"), columns=list("abc"))
    Q = P.copy()
    Q.iloc[0, 1] = 5e-13
    R = P.copy()
    R.iloc[0, 1] = 5e-12
    c1, c2 = check_v2(P, Q), check_v2(P, R)
    c3 = check_v2(P, P.loc[list("cab"), list("cab")])
    check(c1["V2_allclose"] and not c1["V2_bitwise"] and not c2["V2_allclose"]
          and c3["V2_allclose"] and c3["V2_bitwise"] and not c3["V2_labels_same_order"],
          "V2: allclose atol 1e-12, aligned by label")
    mk = lambda **kw: {"batch": "original", "planned_order_in_batch": 1, **kw}  # noqa: E731
    lg = [launch_group(mk(scores_json_mtime_JST="2026-08-25 20:10:59")),
          launch_group(mk(scores_json_mtime_JST="2026-08-25 20:11:00", planned_order_in_batch=2)),
          launch_group(mk(scores_json_mtime_JST="2026-08-25 23:00:00", planned_order_in_batch=10)),
          launch_group(mk(scores_json_mtime_JST="2026-08-26 09:25:00", planned_order_in_batch=2)),
          launch_group({"batch": "confirmatory"})]
    check(lg == [GROUPS[0], GROUPS[0], GROUPS[1], GROUPS[2], GROUPS[3]],
          "launch groups: before 20:11; slices 1/4/7 after; restart; backfill; confirmatory")
    try:
        launch_group(mk(scores_json_mtime_JST="2026-08-25T20:10:59+09:00"))
        check(False, "a timestamp in another format stops")
    except rc.StopReport:
        check(True, "a timestamp not in 'YYYY-MM-DD HH:MM' form stops instead of misgrouping")
    check(hash_dependent({"kind": "null", "condition": "exact"})
          and not hash_dependent({"kind": "inj", "condition": "exact"})
          and hash_dependent({"kind": "inj", "condition": "decoy"})
          and not hash_dependent({"kind": "calib", "condition": "calib"}),
          "hash-dependent streams: nulls and non-exact injections")
    rows = []
    for c in ORIG_INJ_CONDITIONS:
        rows += [{"batch": "original", "kind": "inj", "condition": c, "detected": i < 2}
                 for i in range(6)]
    rows += [{"batch": "original", "kind": "inj", "condition": "interaction", "detected": True}] * 3
    rows += [{"batch": "confirmatory", "kind": "inj", "condition": "interaction", "detected": False}] * 6
    rows += [{"batch": "original", "kind": "null", "condition": "x", "detected": i == 0}
             for i in range(39)]
    rows += [{"batch": "confirmatory", "kind": "null", "condition": "interaction", "detected": False}] * 6
    dc = detection_counts(pd.DataFrame(rows))
    check(list(dc.detected) == [2] * 6 + [3, 0, 1, 0] and list(dc.n) == [6] * 6 + [3, 6, 39, 6],
          "detection counts with their denominators")
    try:
        detection_counts(pd.DataFrame(rows[1:]))
        check(False, "a wrong denominator stops")
    except rc.StopReport:
        check(True, "a wrong denominator stops")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
