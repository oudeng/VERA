"""P9-A RA5 -- distribution of the final lambda values by dataset and setting
(unit 3-3).

§4 RA5. Input: lambda_per_head.csv of the 285 main-grid SNI runs (one row per
target feature, columns head_0..head_15). Per dataset x setting, over all
(seed x target x head) values: min, median, max, and the count strictly above
ln 2. Per dataset: the range over all its settings. Over all 285 runs: the
global maximum and every place it occurs. A count above ln 2 is a result, not a
stop condition (§6, last paragraph). A NaN or a missing file stops (§6.5).

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/ra5_lambda.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse

import numpy as np
import pandas as pd

HEADS = [f"head_{i}" for i in range(16)]


def read_lambda(path) -> pd.DataFrame:
    df = pd.read_csv(path, float_precision="round_trip")
    if list(df.columns) != ["feature"] + HEADS:
        raise rc.StopReport("5", f"{path}: columns {list(df.columns)}")
    if df[HEADS].isna().any().any():
        raise rc.StopReport("5", f"{path}: NaN lambda values")
    return df


def long_values(frames: dict) -> pd.DataFrame:
    """frames: (dataset, setting, seed) -> lambda table. Long format."""
    out = []
    for (ds, setting, seed), df in frames.items():
        m = df.melt(id_vars="feature", value_vars=HEADS, var_name="head", value_name="lam")
        m.insert(0, "seed", seed)
        m.insert(0, "setting", setting)
        m.insert(0, "dataset", ds)
        out.append(m)
    return pd.concat(out, ignore_index=True)


def summarize(L: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    by_cell = []
    for (ds, setting), g in L.groupby(["dataset", "setting"], sort=False):
        v = g.lam.to_numpy(float)
        by_cell.append({"dataset": ds, "setting": setting, "n_runs": int(g.seed.nunique()),
                        "n_values": int(v.size), "min": float(v.min()),
                        "median": float(np.median(v)), "max": float(v.max()),
                        "n_gt_ln2": int((v > rc.LN2).sum())})
    by_ds = []
    for ds, g in L.groupby("dataset", sort=False):
        v = g.lam.to_numpy(float)
        by_ds.append({"dataset": ds, "n_settings": int(g.setting.nunique()),
                      "n_values": int(v.size), "min": float(v.min()), "max": float(v.max()),
                      "n_gt_ln2": int((v > rc.LN2).sum())})
    gmax = float(L.lam.max())
    where = L[L.lam == gmax][["dataset", "setting", "seed", "feature", "head"]]
    glob = {"global_max": gmax, "ln2": rc.LN2, "n_values_total": int(len(L)),
            "n_gt_ln2_total": int((L.lam > rc.LN2).sum()),
            "global_max_locations": where.to_dict("records")}
    return pd.DataFrame(by_cell), pd.DataFrame(by_ds), glob


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] RA5 first real-data read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("ra5", a.out_suffix)
    frames = {}
    for ds, mech, rt in rc.grid_cells():
        setting = rc.cell_name(ds, mech, rt)[len(ds) + 1:]
        for s in rc.SEEDS:
            f = rc.run_dir(ds, mech, rt, s) / "lambda_per_head.csv"
            if not f.exists():
                raise rc.StopReport("5", f"missing input {f}")
            frames[(ds, setting, s)] = read_lambda(f)
    if len(frames) != 285:
        raise rc.StopReport("5", f"{len(frames)} lambda files, not 285")
    L = long_values(frames)
    by_cell, by_ds, glob = summarize(L)
    rc.write_csv(by_cell, od / "ra5_by_setting.csv", prov)
    rc.write_csv(by_ds, od / "ra5_by_dataset.csv", prov)
    rc.write_json({"n_runs": len(frames), **glob}, od / "ra5_global.json", prov)
    print(f"[done] RA5 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "ra5: " + msg, flush=True)
        ok = ok and bool(cond)

    def frame(vals):
        df = pd.DataFrame(np.array(vals, dtype=float).reshape(2, 16), columns=HEADS)
        df.insert(0, "feature", ["f1", "f2"])
        return df

    base = np.full(32, 0.1)
    hi = base.copy()
    hi[5] = 0.9                                   # > ln 2
    eq = base.copy()
    eq[7] = rc.LN2                                # == ln 2: not counted
    frames = {("A", "MAR_30per", 1): frame(base), ("A", "MAR_30per", 2): frame(hi),
              ("A", "MCAR_10per", 1): frame(eq), ("B", "MAR_30per", 1): frame(base)}
    by_cell, by_ds, glob = summarize(long_values(frames))
    c = by_cell.set_index(["dataset", "setting"])
    check(c.loc[("A", "MAR_30per"), "n_values"] == 64
          and c.loc[("A", "MAR_30per"), "n_gt_ln2"] == 1
          and c.loc[("A", "MCAR_10per"), "n_gt_ln2"] == 0,
          "counts pool seed x target x head; ln 2 itself is not 'above'")
    check(glob["global_max"] == 0.9 and glob["global_max_locations"] ==
          [{"dataset": "A", "setting": "MAR_30per", "seed": 2, "feature": "f1", "head": "head_5"}],
          "global maximum and its location (seed, feature, head)")
    d = by_ds.set_index("dataset")
    check(d.loc["A", "max"] == 0.9 and d.loc["A", "min"] == 0.1 and d.loc["A", "n_settings"] == 2,
          "per-dataset range over its settings")
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "good.csv"
        frame(hi).to_csv(good, index=False)
        back = read_lambda(good)
        check(np.array_equal(back[HEADS].to_numpy(), frame(hi)[HEADS].to_numpy()),
              "reader recovers the stored values exactly")
        bad = frame(base)
        bad.loc[0, "head_3"] = np.nan
        bp = Path(td) / "bad.csv"
        bad.to_csv(bp, index=False)
        try:
            read_lambda(bp)
            check(False, "NaN stops")
        except rc.StopReport:
            check(True, "a NaN lambda stops")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
