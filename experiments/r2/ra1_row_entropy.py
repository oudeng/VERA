"""P9-A RA1 -- row entropy of D relative to the uniform distribution (unit 3-1).

§4 RA1, with rulings 2 and 4 and declared readings 3-6
(reports/P9_A/CrossCheck_P9A_rulings.md):

  per row f of a matrix (off-diagonal p_j, d-1 values):
      H_f = -sum p ln p (0 ln 0 = 0);  h_f = H_f / ln(d-1);  N_f = exp(H_f)
  per setting (5 seeds): hbar_f = mean_s h_f;  Nbar_f = mean_s N_f (ruling 2)
  per dataset: min / median / max of hbar_f; #hbar_f >= 0.95; #hbar_f >= 0.99;
               median of Nbar_f next to d-1
  TAP reference: the same statistics on TAP_0, plus #targets with hbar_f(D) >
               h_f(TAP). MIMIC / eICU MAR 30%: archived P_{ds}_seed1_cpu_t2.csv;
               every other setting: its own computed TAP (tap_compute.py;
               ruling 4 and supplement 1). Real pattern: per seed (reading 5).

  main: 7 datasets, MAR 30%
  S1:   the other 50 archived settings (real pattern annotated, listed apart)
  S2:   T3_faithfulness, with-prior and no-prior arms, MIMIC / eICU, 15 seeds
        each; main-readout summary only, no TAP (reading 6)

Every D and TAP passes the K6 format check before use; a failure stops (§6.5).

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra1_row_entropy.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import re

import numpy as np
import pandas as pd

REAL_NOTE = ("real pattern: each seed has its own mask; cross-seed values mix "
             "mask differences (ruling 4, supplement 4); TAP per seed")


# --------------------------------------------------------------------------- #
def checked(M: pd.DataFrame, name: str) -> pd.DataFrame:
    p = rc.format_problems(M)
    if p:
        raise rc.StopReport("5", f"K6 format check failed for {name}: {p}")
    return M


def d_summary(hbar: pd.Series, Nbar: pd.Series, d: int) -> dict:
    return {"d": d, "d_minus_1": d - 1, "n_targets": int(len(hbar)),
            "hbar_min": float(hbar.min()), "hbar_median": float(np.median(hbar)),
            "hbar_max": float(hbar.max()),
            "n_hbar_ge_0.95": int((hbar >= 0.95).sum()),
            "n_hbar_ge_0.99": int((hbar >= 0.99).sum()),
            "Nbar_median": float(np.median(Nbar))}


def tap_summary(e: pd.DataFrame) -> dict:
    return {"tap_h_min": float(e.h.min()), "tap_h_median": float(np.median(e.h)),
            "tap_h_max": float(e.h.max()),
            "tap_n_h_ge_0.95": int((e.h >= 0.95).sum()),
            "tap_n_h_ge_0.99": int((e.h >= 0.99).sum()),
            "tap_N_median": float(np.median(e.N))}


def summarize(Ds: dict, taps) -> tuple[dict, pd.DataFrame, list, list]:
    """Ds: seed -> D. taps: None, one TAP DataFrame, or seed -> TAP.
    Returns (summary, per-target table, long per-matrix rows, per-seed TAP rows)."""
    seeds = sorted(Ds)
    labels = list(Ds[seeds[0]].index)
    for s in seeds:
        if list(Ds[s].index) != labels:
            raise rc.StopReport("5", f"D label order differs between seeds {seeds[0]} and {s}")
    ents = {s: rc.row_entropy(Ds[s]) for s in seeds}
    H = pd.DataFrame({s: ents[s].h for s in seeds}).reindex(labels)
    N = pd.DataFrame({s: ents[s].N for s in seeds}).reindex(labels)
    hbar, Nbar = H.mean(axis=1), N.mean(axis=1)
    d = len(labels)
    summ = d_summary(hbar, Nbar, d)
    summ["n_seeds"] = len(seeds)
    per_t = pd.DataFrame({"feature": labels, "hbar": hbar.to_numpy(),
                          "Nbar": Nbar.to_numpy()})
    long = [{"matrix": "D", "seed": s, "feature": f, "H": ents[s].loc[f, "H"],
             "h": ents[s].loc[f, "h"], "N": ents[s].loc[f, "N"]}
            for s in seeds for f in labels]
    perseed = []

    def _tap_ent(T, tag):
        if set(map(str, T.index)) != set(labels):
            raise rc.StopReport("5", f"TAP {tag} labels differ from D's")
        T = T.reindex(index=labels, columns=labels)
        return rc.row_entropy(T)

    if isinstance(taps, pd.DataFrame):
        e = _tap_ent(taps, "single")
        summ.update(tap_summary(e))
        summ["n_D_hbar_gt_tap_h"] = int((hbar > e.h.reindex(labels)).sum())
        per_t["tap_h"] = e.h.reindex(labels).to_numpy()
        per_t["tap_N"] = e.N.reindex(labels).to_numpy()
        long += [{"matrix": "TAP", "seed": "", "feature": f, "H": e.loc[f, "H"],
                  "h": e.loc[f, "h"], "N": e.loc[f, "N"]} for f in labels]
    elif isinstance(taps, dict):
        for s in seeds:
            e = _tap_ent(taps[s], f"seed {s}")
            rec = {"seed": s, **tap_summary(e),
                   "n_D_h_gt_tap_h_same_seed": int((H[s] > e.h.reindex(labels)).sum())}
            perseed.append(rec)
            long += [{"matrix": "TAP", "seed": s, "feature": f, "H": e.loc[f, "H"],
                      "h": e.loc[f, "h"], "N": e.loc[f, "N"]} for f in labels]
    for s in seeds:
        per_t[f"h_s{s}"] = H[s].to_numpy()
    return summ, per_t, long, perseed


# --------------------------------------------------------------------------- #
def grid_D(ds, mech, rt) -> dict:
    out = {}
    for s in rc.SEEDS:
        f = rc.run_dir(ds, mech, rt, s) / "dependency_matrix.csv"
        if not f.exists():
            raise rc.StopReport("5", f"missing input {f}")
        out[s] = checked(rc.read_published(f), str(f.relative_to(rc.CODE_ROOT)))
    return out


def grid_tap(ds, mech, rt):
    if mech == rc.REAL:
        out = {}
        for s in rc.SEEDS:
            f = rc.tap_file(ds, mech, rt, s)
            if not f.exists():
                raise rc.StopReport("5", f"missing TAP {f}")
            out[s] = checked(rc.read_exact(f), f.name)
        return out, "computed per seed (tap/)"
    if mech == "MAR" and rt == "30per" and ds in rc.ARCHIVED_TAP:
        f = rc.archived_tap_file(ds)
        return checked(rc.read_published(f), f.name), f"archived {f.relative_to(rc.CODE_ROOT)}"
    f = rc.tap_file(ds, mech, rt)
    if not f.exists():
        raise rc.StopReport("5", f"missing TAP {f}")
    return checked(rc.read_exact(f), f.name), f"computed tap/{f.name}"


def faith_D(ds: str, arm: str) -> dict:
    pat = (re.compile(rf"^D_retrained_{ds}_seed(\d+)_cpu_t2\.csv$") if arm == "with_prior"
           else re.compile(rf"^D_retrained_NP_{ds}_seed(\d+)_cpu_t2\.csv$"))
    files = {int(m.group(1)): rc.T3F / p.name for p in rc.T3F.iterdir()
             if (m := pat.match(p.name))}
    if len(files) != 15:
        raise rc.StopReport("5", f"T3_faithfulness {ds} {arm}: {len(files)} D files, not 15")
    return {s: checked(rc.read_published(f), f.name) for s, f in sorted(files.items())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA1 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra1", a.out_suffix)

    summ_rows, target_rows, long_rows, perseed_rows = [], [], [], []
    for ds, mech, rt in rc.grid_cells():
        setting = rc.cell_name(ds, mech, rt)[len(ds) + 1:]
        readout = "main" if (mech == "MAR" and rt == "30per") else "S1"
        Ds = grid_D(ds, mech, rt)
        taps, src = grid_tap(ds, mech, rt)
        summ, per_t, long, perseed = summarize(Ds, taps)
        key = {"readout": readout, "dataset": ds, "setting": setting, "arm": "main_grid"}
        summ_rows.append({**key, **summ, "tap_source": src,
                          "note": REAL_NOTE if mech == rc.REAL else ""})
        target_rows += [{**key, **r} for r in per_t.to_dict("records")]
        long_rows += [{**key, **r} for r in long]
        perseed_rows += [{**key, **r} for r in perseed]
        print(f"[ok] {readout} {ds} {setting}: hbar median {summ['hbar_median']:.4f}", flush=True)
    for ds in ("MIMIC", "eICU"):
        for arm in ("with_prior", "no_prior"):
            Ds = faith_D(ds, arm)
            summ, per_t, long, _ = summarize(Ds, None)
            key = {"readout": "S2", "dataset": ds, "setting": "T3_faithfulness", "arm": arm}
            summ_rows.append({**key, **summ, "tap_source": "", "note": ""})
            target_rows += [{**key, **r} for r in per_t.to_dict("records")]
            long_rows += [{**key, **r} for r in long]
            print(f"[ok] S2 {ds} {arm}: hbar median {summ['hbar_median']:.4f}", flush=True)

    summ_df = pd.DataFrame(summ_rows)
    if (summ_df.readout == "main").sum() != 7 or (summ_df.readout == "S1").sum() != 50 \
            or (summ_df.readout == "S2").sum() != 4:
        raise rc.StopReport("5", "RA1 row counts are not 7 / 50 / 4")
    rc.write_csv(summ_df, od / "ra1_summary.csv", prov)
    rc.write_csv(pd.DataFrame(target_rows), od / "ra1_targets.csv", prov)
    rc.write_csv(pd.DataFrame(long_rows), od / "ra1_rows_long.csv", prov)
    rc.write_csv(pd.DataFrame(perseed_rows), od / "ra1_realpattern_tap_perseed.csv", prov)
    print(f"[done] RA1 -> {od}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra1: " + msg, flush=True)
        ok = ok and bool(cond)

    labels = list("abcde")
    U = rc._uniform(5, labels)
    O = pd.DataFrame(0.0, index=labels, columns=labels)
    for i, f in enumerate(labels):
        O.loc[f, labels[(i + 1) % 5]] = 1.0
    # seeds: two uniform, one one-hot -> hbar = 2/3 on every row
    Ds = {1: U, 2: U, 3: O}
    summ, per_t, long, _ = summarize(Ds, U)
    check(np.allclose(per_t.hbar, 2 / 3, atol=1e-15, rtol=0), "hbar is the seed mean of h")
    check(np.allclose(per_t.Nbar, (4 + 4 + 1) / 3, atol=1e-12, rtol=0),
          "Nbar is the seed mean of N (ruling 2)")
    check(summ["d_minus_1"] == 4 and summ["n_hbar_ge_0.95"] == 0
          and summ["n_D_hbar_gt_tap_h"] == 0 and summ["tap_n_h_ge_0.99"] == 5,
          "dataset summary and TAP comparison (uniform TAP: no row of D above it)")
    summ2, _, _, _ = summarize({1: U, 2: U}, O)
    check(summ2["n_D_hbar_gt_tap_h"] == 5 and summ2["tap_h_max"] == 0.0,
          "strict comparison hbar(D) > h(TAP), one-hot TAP")
    M = U.copy()
    M.loc["a"] = [0, .97, .01, .01, .01]
    summ3, pt3, _, _ = summarize({1: M}, None)
    check(summ3["n_hbar_ge_0.99"] == 4 and summ3["hbar_min"] < 0.2
          and abs(summ3["hbar_median"] - 1.0) < 1e-12, "thresholds >= 0.95 / 0.99 and median over targets")
    _, _, _, ps = summarize({1: U, 2: O}, {1: O, 2: U})
    check([r["n_D_h_gt_tap_h_same_seed"] for r in ps] == [5, 0],
          "real pattern: per-seed comparison uses the same seed's TAP (reading 5)")
    shuffled = U.reindex(index=list("edcba"), columns=list("edcba"))
    s4, _, _, _ = summarize({1: U}, shuffled)
    check(s4["n_D_hbar_gt_tap_h"] == 0, "TAP is aligned to D's labels before comparing")
    try:
        summarize({1: U, 2: shuffled}, None)
        check(False, "label order mismatch across seeds stops")
    except rc.StopReport:
        check(True, "label order mismatch across seeds stops")
    bad = U.copy()
    bad.iloc[0, 0] = 0.5
    try:
        checked(bad, "x")
        check(False, "format failure stops")
    except rc.StopReport:
        check(True, "K6 format failure stops before any statistic")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
