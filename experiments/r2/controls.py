"""P9-A controls K1-K7 (§3): the new scripts must give the published numbers on
published quantities before any readout is run. Every control runs, every
result is written; the exit code is 0 only if all seven pass (else 3).

K1  RA3 stability (ra3_stability.stability_cell) on main-grid MIMIC / eICU MAR
    30% D, 5 seeds: the 10 pair rho and J@3 equal results/T3_five_way/
    fiveway_pairs.csv (SNI-D, own16) within 1e-12; mean, min and J@3 mean equal
    the SNI-D row of reporting/out/tab_fiveway_stability.tex at printed digits.
K2  RA3 TAP correlation, same input: the 5 per-seed values equal
    fiveway_agreement_with_P.csv (SNI-D) within 1e-12.
K3  RA4 (build_table, nine methods): every method x column equals
    reporting/out/tab_avg_rank_r1.tex at printed digits.
K4  RA2 recomputation from M_<object>.csv equals scores.json row_ranks (and
    target_scores) for 138 runs x 6 objects; original 84 inj/null runs also
    against t42_rank_curves.csv (rank) and t42_detection.csv (target, score;
    ruling 5 supplement); confirmatory 12 runs against
    t42_confirmatory_detection.csv (target, score; ruling 5).
K5  tap_compute.compute_cell_tap for MIMIC / eICU MAR 30% vs the archived
    T2g P_{ds}_seed1_cpu_t2.csv: numpy.allclose(atol=1e-12, rtol default);
    also max |diff| and byte identity (declared reading 2).
K6  format of every D read (285 main grid, 60 T3_faithfulness, 138 leakage
    M_SNI-D) and of the archived and K5 TAP matrices (declared reading 3).
K7  counts: 285 D, 285 lambda files, 138 leakage runs = the §2 metadata set.

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/controls.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import csv
import re
import traceback

import numpy as np
import pandas as pd

TEX_STAB = rc.CODE_ROOT / "reporting" / "out" / "tab_fiveway_stability.tex"
TEX_RANK = rc.CODE_ROOT / "reporting" / "out" / "tab_avg_rank_r1.tex"
TOL = 1e-12


def _csv_rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
def k7() -> tuple[bool, dict]:
    planned = {rc.run_dir(ds, m, r, s).name for ds, m, r in rc.grid_cells() for s in rc.SEEDS}
    sni_dirs = {p.name for p in rc.GRID.iterdir() if p.is_dir() and "_SNI_s" in p.name}
    dm = {p.parent.name for p in rc.GRID.glob("*_SNI_s*/dependency_matrix.csv")}
    lam = {p.parent.name for p in rc.GRID.glob("*_SNI_s*/lambda_per_head.csv")}
    runs = {p.name for p in (rc.T4L / "runs").iterdir() if p.is_dir()}
    meta_tags = {m["tag"] for m in rc.load_meta()}
    res = {"planned_main_grid_SNI_runs": len(planned), "SNI_run_dirs": len(sni_dirs),
           "dependency_matrix_files": len(dm), "lambda_per_head_files": len(lam),
           "dirs_equal_planned": sni_dirs == planned, "D_set_equal_planned": dm == planned,
           "lambda_set_equal_planned": lam == planned,
           "leakage_run_dirs": len(runs), "metadata_tags": len(meta_tags),
           "leakage_set_equal_metadata": runs == meta_tags}
    ok = (len(dm) == 285 and len(lam) == 285 and len(runs) == 138 and res["dirs_equal_planned"]
          and res["D_set_equal_planned"] and res["lambda_set_equal_planned"]
          and res["leakage_set_equal_metadata"])
    return ok, res


def k6() -> tuple[bool, pd.DataFrame]:
    rows = []

    def add(group, path, M, is_tap=False):
        p = rc.format_problems(M)
        rows.append({"group": group, "file": str(path), "shape": f"{M.shape[0]}x{M.shape[1]}",
                     "pass": not p, "problems": "; ".join(p),
                     "rows_all_equal_offdiag": ";".join(rc.rows_all_equal_offdiag(M)) if is_tap else ""})

    for ds, m, r in rc.grid_cells():
        for s in rc.SEEDS:
            f = rc.run_dir(ds, m, r, s) / "dependency_matrix.csv"
            add("main_grid_D", f.relative_to(rc.CODE_ROOT), rc.read_published(f))
    for f in sorted(rc.T3F.glob("D_retrained_*_cpu_t2.csv")):
        add("T3_faithfulness_D", f.relative_to(rc.CODE_ROOT), rc.read_published(f))
    for m in rc.load_meta():
        f = rc.T4L / "runs" / m["tag"] / "M_SNI-D.csv"
        add("leakage_M_SNI-D", f.relative_to(rc.CODE_ROOT), rc.read_exact(f))
    for ds in sorted(rc.ARCHIVED_TAP):
        f = rc.archived_tap_file(ds)
        add("TAP_archived", f.relative_to(rc.CODE_ROOT), rc.read_published(f), is_tap=True)
        k5f = rc.TAP_DIR / f"P_{ds}_MAR_30per_K5control.csv"
        if k5f.exists():
            add("TAP_K5", k5f.relative_to(rc.CODE_ROOT), rc.read_exact(k5f), is_tap=True)
    df = pd.DataFrame(rows)
    counts = df.groupby("group").size().to_dict()
    # K5's two matrices are checked when K5 wrote them; their absence is K5's
    # failure, recorded there, not K6's.
    ok = (bool(df["pass"].all()) and counts.get("main_grid_D") == 285
          and counts.get("T3_faithfulness_D") == 60 and counts.get("leakage_M_SNI-D") == 138
          and counts.get("TAP_archived") == 2)
    return ok, df


def _sni_row(tex: str) -> list[str]:
    ln = [x for x in tex.split("\n") if x.startswith(r"SNI \Dm{} &")]
    if len(ln) != 1:
        raise ValueError("SNI-D row not found once in tab_fiveway_stability.tex")
    cells = [c.strip() for c in ln[0].rstrip().rstrip("\\").split("&")]
    return cells        # name, MIMIC rho(min), J@3, tap, eICU rho(min), J@3, tap


def k1_k2() -> tuple[bool, pd.DataFrame, bool, pd.DataFrame, pd.DataFrame]:
    from ra3_stability import cell_summary, stability_cell
    pub_pairs = _csv_rows(rc.T3_FIVE / "fiveway_pairs.csv")
    pub_ag = _csv_rows(rc.T3_FIVE / "fiveway_agreement_with_P.csv")
    tex_cells = _sni_row(TEX_STAB.read_text())
    k1_rows, k1_print, k2_rows = [], [], []
    for di, ds in enumerate(["MIMIC", "eICU"]):
        Ds = {s: rc.read_published(rc.run_dir(ds, "MAR", "30per", s) / "dependency_matrix.csv")
              for s in rc.SEEDS}
        P = rc.read_published(rc.archived_tap_file(ds))
        pairs, ag = stability_cell(Ds, P)
        pp = {(int(r["a"]), int(r["b"])): r for r in pub_pairs
              if r["group"] == f"{ds}|SNI-D" and r["rows"] == "own16"}
        if len(pp) != 10:
            raise ValueError(f"{ds}: {len(pp)} published own16 pairs")
        for r in pairs.to_dict("records"):
            ref = pp[(r["a"], r["b"])]
            for col in ("spearman", "top3_jaccard"):
                diff = abs(r[col] - float(ref[col]))
                k1_rows.append({"dataset": ds, "a": r["a"], "b": r["b"], "stat": col,
                                "script": r[col], "published": float(ref[col]),
                                "abs_diff": diff, "pass": diff <= TOL})
        s = cell_summary(pairs, ag)
        got = {"rho_mean_(min)": f"{s['rho_mean']:.3f} ({s['rho_min']:.3f})",
               "J@3_mean": f"{s['j3_mean']:.3f}"}
        pub = {"rho_mean_(min)": tex_cells[1 + 3 * di], "J@3_mean": tex_cells[2 + 3 * di]}
        for k in got:
            k1_print.append({"dataset": ds, "quantity": k, "script_printed": got[k],
                             "tex": pub[k], "pass": got[k] == pub[k]})
        pa = {int(r["seed"]): float(r["rho_with_P"]) for r in pub_ag
              if r["dataset"] == ds and r["method"] == "SNI-D" and r["seed"] != "all"}
        for r in ag.to_dict("records"):
            diff = abs(r["rho_with_tap"] - pa[r["seed"]])
            k2_rows.append({"dataset": ds, "seed": r["seed"], "script": r["rho_with_tap"],
                            "published": pa[r["seed"]], "abs_diff": diff, "pass": diff <= TOL})
        if sorted(pa) != rc.SEEDS:
            raise ValueError(f"{ds}: published agreement seeds {sorted(pa)}")
    k1 = pd.DataFrame(k1_rows)
    k1p = pd.DataFrame(k1_print)
    k2 = pd.DataFrame(k2_rows)
    ok1 = len(k1) == 40 and bool(k1["pass"].all()) and len(k1p) == 4 and bool(k1p["pass"].all())
    ok2 = len(k2) == 10 and bool(k2["pass"].all())
    return ok1, k1, ok2, k2, k1p


def _tex_rank_rows(tex: str) -> dict:
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    out = {}
    for ln in body.strip().split("\n"):
        cells = [c.strip() for c in ln.rstrip().rstrip("\\").split("&")]
        name = re.sub(r"\$\^\{\\dagger\}\$", "", cells[0]).replace("Mean/Mode", "MeanMode")
        out[name] = cells[1:]
    return out


def k3() -> tuple[bool, pd.DataFrame]:
    from ra4_avg_rank import NEG, RANK_COLS, both_tables
    from stats.aggregate_grid import load_runs
    t9, _, _, _ = both_tables(load_runs(rc.GRID))
    tex = _tex_rank_rows(TEX_RANK.read_text())
    rows = []
    for meth in t9.index:
        for j, c in enumerate(RANK_COLS + [NEG]):
            v = t9.loc[meth, c]
            got = rf"{100*v:.0f}\%" if c == NEG else f"{v:.2f}"
            rows.append({"method": meth, "column": c, "script_printed": got,
                         "tex": tex[meth][j], "script_full_precision": float(v),
                         "pass": got == tex[meth][j]})
    df = pd.DataFrame(rows)
    return (len(df) == 63 and bool(df["pass"].all()) and set(tex) == set(t9.index)), df


def k4() -> tuple[bool, dict, pd.DataFrame]:
    from ra2_proxy_rank import recompute_all
    meta, runs = recompute_all()
    mism = []
    n_obj = 0
    for m in meta:
        r = runs[m["tag"]]
        for obj in rc.OBJECTS:
            n_obj += 1
            got = r["objects"][obj]
            if got["row_ranks"] != r["stored_row_ranks"].get(obj):
                mism.append({"check": "row_ranks vs scores.json", "tag": m["tag"], "object": obj})
            if got["target_scores"] != r["stored_target_scores"].get(obj):
                mism.append({"check": "target_scores vs scores.json", "tag": m["tag"], "object": obj})
    key = {(m["dataset"], int(m["host_seed"]), m["condition"], m["kind"]): m["tag"]
           for m in meta if m["batch"] == "original" and m["kind"] in ("inj", "null")}
    if len(key) != 84:
        raise ValueError(f"{len(key)} original inj/null keys")
    tgt = {m["tag"]: m["target"] for m in meta}
    seen_rc, seen_det = set(), set()
    for row in _csv_rows(rc.T4L / "t42_rank_curves.csv"):
        tag = key[(row["dataset"], int(row["host_seed"]), row["condition"], row["kind"])]
        seen_rc.add((tag, row["object"]))
        want = runs[tag]["objects"][row["object"]]["row_ranks"].get(tgt[tag])
        if row["rank_in_row"] == "" or int(row["rank_in_row"]) != want:
            mism.append({"check": "t42_rank_curves rank", "tag": tag, "object": row["object"],
                         "csv": row["rank_in_row"], "recomputed": want})
    for row in _csv_rows(rc.T4L / "t42_detection.csv"):
        tag = key[(row["dataset"], int(row["host_seed"]), row["condition"], row["kind"])]
        seen_det.add((tag, row["object"]))
        want = runs[tag]["objects"][row["object"]]["target_scores"].get(tgt[tag])
        if row["target"] != tgt[tag] or float(row["score"]) != want:
            mism.append({"check": "t42_detection target/score", "tag": tag,
                         "object": row["object"], "csv_target": row["target"]})
    seen_conf = set()
    for row in _csv_rows(rc.T4L / "t42_confirmatory_detection.csv"):
        tag = row["tag"]
        seen_conf.add((tag, row["object"]))
        want = runs[tag]["objects"][row["object"]]["target_scores"].get(tgt[tag])
        if row["target"] != tgt[tag] or float(row["score"]) != want:
            mism.append({"check": "t42_confirmatory_detection target/score", "tag": tag,
                         "object": row["object"], "csv_target": row["target"]})
    conf_tags = {m["tag"] for m in meta if m["batch"] == "confirmatory"}
    cover = {"run_x_object_checked_vs_scores_json": n_obj,
             "rank_curves_pairs": len(seen_rc), "detection_pairs": len(seen_det),
             "confirmatory_pairs": len(seen_conf),
             "rank_curves_cover_84x6": seen_rc == {(t, o) for t in key.values() for o in rc.OBJECTS},
             "detection_cover_84x6": seen_det == {(t, o) for t in key.values() for o in rc.OBJECTS},
             "confirmatory_cover_12x6": seen_conf == {(t, o) for t in conf_tags for o in rc.OBJECTS},
             "n_mismatches": len(mism)}
    ok = (n_obj == 828 and not mism and cover["rank_curves_cover_84x6"]
          and cover["detection_cover_84x6"] and cover["confirmatory_cover_12x6"])
    return ok, cover, pd.DataFrame(mism)


def k5(prov: dict) -> tuple[bool, pd.DataFrame]:
    from tap_compute import compute_cell_tap
    rows = []
    for ds in ("MIMIC", "eICU"):
        P, info = compute_cell_tap(ds, "MAR", "30per", 1)
        arch_f = rc.archived_tap_file(ds)
        A = rc.read_exact(arch_f)
        fp = rc.TAP_DIR / f"P_{ds}_MAR_30per_K5control.csv"
        rc.write_csv(P, fp, prov, index=True)
        body = fp.read_text().split("\n", 1)[1].encode()
        same_labels = list(A.index) == list(P.index) and list(A.columns) == list(P.columns)
        X, Y = P.to_numpy(float), A.reindex(index=P.index, columns=P.columns).to_numpy(float)
        rows.append({"dataset": ds, "computed_file": fp.name, "archived_file": arch_f.name,
                     "labels_same_order": same_labels,
                     "allclose_atol_1e-12": bool(np.allclose(X, Y, atol=1e-12)),
                     "max_abs_diff": float(np.max(np.abs(X - Y))),
                     "n_cells_differ": int((X != Y).sum()),
                     "byte_identical_after_provenance_line": body == arch_f.read_bytes(),
                     "mask_md5": info["mask_md5"], "n_rows": info["n_rows"], "d": info["d"],
                     "seconds": info["seconds"]})
    df = pd.DataFrame(rows)
    return bool(df["allclose_atol_1e-12"].all() and df["labels_same_order"].all()), df


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    if rc.TAP_DIR.exists() and any(rc.TAP_DIR.glob("*K5control*")):
        raise rc.Refuse("K5 control files already exist")
    print(f"[start] controls, first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("controls", a.out_suffix)
    rc.TAP_DIR.mkdir(parents=True, exist_ok=True)
    verdict, times = {}, {}

    def run(name, fn):
        t0 = rc.now_iso()
        try:
            out = fn()
            verdict[name] = bool(out[0])
            return out
        except Exception:                       # a control that cannot run fails
            verdict[name] = False
            (od / f"{name}_error.txt").write_text(traceback.format_exc())
            print(traceback.format_exc(), flush=True)
            return None
        finally:
            times[name] = {"start": t0, "end": rc.now_iso()}
            print(f"[{name}] {'PASS' if verdict.get(name) else 'FAIL'}", flush=True)

    o = run("K7", k7)
    if o:
        rc.write_json(o[1], od / "k7_counts.json", prov)
    o = run("K5", lambda: k5(prov))
    if o:
        rc.write_csv(o[1], od / "k5_tap.csv", prov)
    o = run("K6", k6)
    if o:
        rc.write_csv(o[1], od / "k6_format.csv", prov)
    o12 = run("K1", k1_k2)
    if o12:
        verdict["K2"] = bool(o12[2])
        times["K2"] = times["K1"]
        verdict["K1"] = bool(o12[0])
        rc.write_csv(o12[1], od / "k1_pairs.csv", prov)
        rc.write_csv(o12[4], od / "k1_printed.csv", prov)
        rc.write_csv(o12[3], od / "k2_tapcorr.csv", prov)
        print(f"[K1] {'PASS' if verdict['K1'] else 'FAIL'}  [K2] {'PASS' if verdict['K2'] else 'FAIL'}",
              flush=True)
    else:
        verdict["K2"] = False
    o = run("K3", k3)
    if o:
        rc.write_csv(o[1], od / "k3_avg_rank.csv", prov)
    o = run("K4", k4)
    if o:
        rc.write_json(o[1], od / "k4_coverage.json", prov)
        rc.write_csv(o[2] if len(o[2]) else pd.DataFrame(columns=["check", "tag", "object"]),
                     od / "k4_mismatches.csv", prov)
    allok = all(verdict.get(k, False) for k in ("K1", "K2", "K3", "K4", "K5", "K6", "K7"))
    rc.write_json({"verdict": verdict, "all_pass": allok, "times": times},
                  od / "controls_summary.json", prov)
    print(f"[done] controls all_pass={allok} {verdict}", flush=True)
    return 0 if allok else 3


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "controls: " + msg, flush=True)
        ok = ok and bool(cond)

    tex = ("x\n\\midrule\nSNI \\Dm{} & 0.947 (0.936) & 0.830 & 0.80 & 0.891 (0.867) & 0.793 & 0.80 \\\\\n"
           "\\bottomrule\n")
    c = _sni_row(tex)
    check(c[1] == "0.947 (0.936)" and c[2] == "0.830" and c[4] == "0.891 (0.867)" and c[5] == "0.793",
          "SNI-D row parsed into its printed cells")
    tex2 = ("\\toprule\nMethod & A \\\\\n\\midrule\nMean/Mode$^{\\dagger}$ & 6.98 & 100\\% \\\\\n"
            "SNI & 5.23 & 46\\% \\\\\n\\bottomrule\n")
    r = _tex_rank_rows(tex2)
    check(r == {"MeanMode": ["6.98", "100\\%"], "SNI": ["5.23", "46\\%"]},
          "average-rank rows parsed; display name mapped to MeanMode")
    v = 0.4567
    check(rf"{100*v:.0f}\%" == "46\\%" and f"{5.225000001:.2f}" == "5.23",
          "printed-digit formats are the generator's (emit: .2f and 100v .0f %)")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
