#!/usr/bin/env python3
"""Aggregate the T1.4 before/after runs into the tables the P1 report needs.

Outputs (all under results/T1.4_deleak/):
    per_run.csv         one row per (dataset, method, mode, seed)
    per_method.csv      mean +/- sd over seeds, per (dataset, method, mode)
    impact_table.csv    legacy vs de-leaked with deltas
    ranking.csv         per-metric ranks under each mode, plus rank shift
    r0_crosscheck.csv   legacy mode vs the published R0 numbers
    impact_report.md    the tables, formatted
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R0_RESULTS = Path("<workspace>/project_sni_R0/results_all")

METRICS = ["cont_NRMSE", "cont_MAE", "cont_R2", "cat_Accuracy", "cat_Macro-F1"]
PRETTY = {"cont_NRMSE": "NRMSE", "cont_MAE": "MAE", "cont_R2": "R2",
          "cat_Accuracy": "Accuracy", "cat_Macro-F1": "Macro-F1"}
#: True when a larger value is better.
HIGHER_BETTER = {"cont_NRMSE": False, "cont_MAE": False, "cont_R2": True,
                 "cat_Accuracy": True, "cat_Macro-F1": True}

METHOD_ORDER = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE",
                "HyperImpute", "TabCSDI"]


def load_runs() -> pd.DataFrame:
    rows = []
    for p in sorted((HERE / "runs").glob("*.json")):
        with open(p, "r", encoding="utf-8") as fh:
            rows.append(json.load(fh))
    df = pd.DataFrame(rows)
    if "status" in df.columns:
        bad = df[df["status"] != "ok"]
        if len(bad):
            print(f"[warn] {len(bad)} non-ok runs: {sorted(bad['tag'])}")
        df = df[df["status"] == "ok"].copy()
    return df


def load_r0_reference() -> pd.DataFrame:
    """R0's published per-seed baseline results for MIMIC/NHANES MAR 30%.

    ``agg_baselines_deep`` is excluded: P0 established that all 300 runs in that
    directory failed and the aggregator still emitted rows for them.
    """
    frames = []
    for name in ["agg_baselines_main", "agg_baselines_new"]:
        f = R0_RESULTS / name / "summary_all.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["r0_source"] = name
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["dataset"].isin(["MIMIC", "NHANES"])) & (d["mechanism"] == "MAR")
          & (d["rate"] == "30per")]
    return d


def main() -> None:
    runs = load_runs()
    runs.to_csv(HERE / "per_run.csv", index=False)

    present = [m for m in METHOD_ORDER if m in set(runs["method"])]

    agg = (runs.groupby(["dataset", "method", "mode"])
           .agg(n_seeds=("seed", "nunique"),
                runtime_sec=("runtime_sec", "mean"),
                **{f"{m}_mean": (m, "mean") for m in METRICS},
                **{f"{m}_sd": (m, "std") for m in METRICS})
           .reset_index())
    agg.to_csv(HERE / "per_method.csv", index=False)

    # ---- paired per-seed deltas ---------------------------------------
    # Legacy and de-leaked share the seed, the mask and the hyperparameters, so
    # the per-seed difference is a paired contrast and is far more sensitive than
    # comparing two seed means.
    wide = runs.pivot_table(index=["dataset", "method", "seed"], columns="mode",
                            values=METRICS)
    paired_rows = []
    for (ds, meth, seed), r in wide.iterrows():
        rec = {"dataset": ds, "method": meth, "seed": seed}
        for m in METRICS:
            try:
                rec[f"{PRETTY[m]}_paired_delta"] = r[(m, "deleaked")] - r[(m, "legacy")]
            except KeyError:
                rec[f"{PRETTY[m]}_paired_delta"] = np.nan
        paired_rows.append(rec)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(HERE / "paired_delta_per_seed.csv", index=False)
    paired_agg = paired.groupby(["dataset", "method"]).agg(["mean", "std", "count"])

    # ---- R0 across-seed SD, the noise yardstick -----------------------
    r0_sd: dict = {}
    sd_path = HERE / "r0_seed_sd_reference.csv"
    if sd_path.exists():
        sdf = pd.read_csv(sd_path)
        for _, r in sdf.iterrows():
            for m in METRICS:
                col = f"{m}_seedSD_R0"
                if col in sdf.columns:
                    r0_sd[(r["dataset"], r["algo"], m)] = float(r[col])

    # ---- impact table -------------------------------------------------
    rows = []
    for ds in sorted(runs["dataset"].unique()):
        for meth in present:
            sub = agg[(agg["dataset"] == ds) & (agg["method"] == meth)]
            leg = sub[sub["mode"] == "legacy"]
            del_ = sub[sub["mode"] == "deleaked"]
            if leg.empty or del_.empty:
                continue
            leg, del_ = leg.iloc[0], del_.iloc[0]
            rec = {"dataset": ds, "method": meth,
                   "n_seeds": int(min(leg["n_seeds"], del_["n_seeds"]))}
            for m in METRICS:
                a, b = leg[f"{m}_mean"], del_[f"{m}_mean"]
                sd = leg[f"{m}_sd"]
                rec[f"{PRETTY[m]}_legacy"] = a
                rec[f"{PRETTY[m]}_deleaked"] = b
                rec[f"{PRETTY[m]}_delta"] = b - a
                rec[f"{PRETTY[m]}_delta_pct"] = (
                    100.0 * (b - a) / abs(a) if a not in (0, np.nan) and abs(a) > 1e-12 else np.nan
                )
                # Effect size relative to the natural across-seed spread.
                rec[f"{PRETTY[m]}_delta_over_sd"] = (
                    (b - a) / sd if sd and np.isfinite(sd) and sd > 1e-12 else np.nan
                )
                rec[f"{PRETTY[m]}_seed_sd_legacy"] = sd
                # R0's own across-seed SD for this (dataset, method) is the
                # fairest noise yardstick, and it is available even for methods we
                # subsampled to fewer than five seeds.
                sd0 = r0_sd.get((ds, meth, m), np.nan)
                rec[f"{PRETTY[m]}_R0_seed_sd"] = sd0
                rec[f"{PRETTY[m]}_delta_over_R0sd"] = (
                    (b - a) / sd0 if np.isfinite(sd0) and sd0 > 1e-12 else np.nan)
                key = (ds, meth)
                col = f"{PRETTY[m]}_paired_delta"
                if key in paired_agg.index and (col, "mean") in paired_agg.columns:
                    rec[f"{PRETTY[m]}_paired_delta_mean"] = paired_agg.loc[key, (col, "mean")]
                    rec[f"{PRETTY[m]}_paired_delta_sd"] = paired_agg.loc[key, (col, "std")]
            rec["deterministic_across_seeds"] = bool(
                all((not np.isfinite(leg[f"{m}_sd"])) or leg[f"{m}_sd"] < 1e-12
                    for m in METRICS)
            )
            rows.append(rec)
    impact = pd.DataFrame(rows)
    impact.to_csv(HERE / "impact_table.csv", index=False)

    # ---- ranking ------------------------------------------------------
    # SNI is included as a fixed reference row: it never touched X_complete in R0
    # (imputer.py:218-232; exp2:460 passes X_complete=None), so its published
    # numbers are unaffected by the de-leak and the same values enter both
    # columns. Without it the "does the Table 1 picture change" question cannot
    # be answered, because Table 1 ranks SNI against the baselines.
    SNI_R0 = {
        ("MIMIC", "cont_NRMSE"): 0.05522, ("MIMIC", "cont_MAE"): 2.07335,
        ("MIMIC", "cont_R2"): 0.77967, ("MIMIC", "cat_Accuracy"): 0.31028,
        ("MIMIC", "cat_Macro-F1"): 0.29559,
        ("NHANES", "cont_NRMSE"): 0.09386, ("NHANES", "cont_MAE"): 10.38778,
        ("NHANES", "cont_R2"): 0.45936, ("NHANES", "cat_Accuracy"): 0.68966,
        ("NHANES", "cat_Macro-F1"): 0.69103,
    }

    rank_rows = []
    for ds in sorted(runs["dataset"].unique()):
        for m in METRICS:
            piv = agg[(agg["dataset"] == ds)].pivot_table(
                index="method", columns="mode", values=f"{m}_mean")
            if not {"legacy", "deleaked"}.issubset(piv.columns):
                continue
            piv = piv.dropna()
            if (ds, m) in SNI_R0:
                piv.loc["SNI"] = [SNI_R0[(ds, m)], SNI_R0[(ds, m)]]
            asc = not HIGHER_BETTER[m]
            r_leg = piv["legacy"].rank(ascending=asc, method="min")
            r_del = piv["deleaked"].rank(ascending=asc, method="min")
            for meth in piv.index:
                rank_rows.append({
                    "dataset": ds, "metric": PRETTY[m], "method": meth,
                    "rank_legacy": int(r_leg[meth]), "rank_deleaked": int(r_del[meth]),
                    "rank_shift": int(r_del[meth] - r_leg[meth]),
                    "value_legacy": piv.loc[meth, "legacy"],
                    "value_deleaked": piv.loc[meth, "deleaked"],
                })
    ranking = pd.DataFrame(rank_rows)
    ranking.to_csv(HERE / "ranking.csv", index=False)

    # ---- cross-check the legacy mode against R0's published numbers ----
    r0 = load_r0_reference()
    xrows = []
    if not r0.empty:
        r0g = r0.groupby(["dataset", "algo"])[METRICS].mean()
        for ds in sorted(runs["dataset"].unique()):
            for meth in present:
                key = (ds, meth)
                if key not in r0g.index:
                    continue
                sub = agg[(agg["dataset"] == ds) & (agg["method"] == meth)
                          & (agg["mode"] == "legacy")]
                if sub.empty:
                    continue
                sub = sub.iloc[0]
                rec = {"dataset": ds, "method": meth, "n_seeds_R1": int(sub["n_seeds"])}
                for m in METRICS:
                    a = float(r0g.loc[key, m])
                    b = float(sub[f"{m}_mean"])
                    sd = float(sub[f"{m}_sd"]) if np.isfinite(sub[f"{m}_sd"]) else np.nan
                    rec[f"{PRETTY[m]}_R0"] = a
                    rec[f"{PRETTY[m]}_R1legacy"] = b
                    rec[f"{PRETTY[m]}_diff"] = b - a
                    rec[f"{PRETTY[m]}_diff_over_sd"] = (
                        (b - a) / sd if sd and np.isfinite(sd) and sd > 1e-12 else np.nan)
                xrows.append(rec)
    cross = pd.DataFrame(xrows)
    cross.to_csv(HERE / "r0_crosscheck.csv", index=False)

    # ---- markdown -----------------------------------------------------
    lines = ["# T1.4 impact of removing the oracle leak", ""]
    lines.append(f"Runs aggregated: {len(runs)}  |  masks: R0 `*_MAR_30per.csv`  |  "
                 f"metrics: `sni/metrics.py`")
    lines.append("")
    lines.append("## Coverage and caveats")
    lines.append("")
    lines.append("* MeanMode, MICE, MissForest, GAIN, MIWAE, HyperImpute: full 5 seeds "
                 "x 2 datasets x 2 modes.")
    lines.append("* KNN: 2 seeds. R0's own across-seed SD for KNN is exactly 0 on every "
                 "metric (it takes no seed; `registry.py:393-395`), so extra seeds are "
                 "replicates. The two seeds confirm it.")
    lines.append("* **TabCSDI: 1 seed, and run on CPU rather than R0's GPU.** The shared "
                 "RTX A6000 entered a fault state during this task (`nvidia-smi` reported "
                 "`ERR!`; a bare `torch.randn(...).cuda()` followed by `synchronize()` did "
                 "not return within 120 s). Both arms therefore ran on CPU, which keeps the "
                 "legacy-vs-de-leaked contrast internally valid but breaks comparability "
                 "with R0: the legacy arm does NOT reproduce R0's published TabCSDI numbers "
                 "(see r0_crosscheck.csv). **TabCSDI's row of the impact table must be "
                 "treated as provisional and re-run in P2.**")
    lines.append("* All MICE runs were executed with `PYTHONHASHSEED=0`. Without it MICE is "
                 "not reproducible at all (see hashseed_sensitivity.csv).")
    lines.append("")
    for ds in sorted(runs["dataset"].unique()):
        lines.append(f"## {ds} (MAR 30%)")
        lines.append("")
        sub = impact[impact["dataset"] == ds].set_index("method").reindex(
            [m for m in METHOD_ORDER if m in set(impact[impact['dataset'] == ds]['method'])])
        hdr = ("| method | seeds | NRMSE legacy | NRMSE de-leaked | Delta | Delta/SD_R0 | "
               "MAE legacy | MAE de-leaked | Delta | R2 legacy | R2 de-leaked | Delta | "
               "Acc legacy | Acc de-leaked | Delta | F1 legacy | F1 de-leaked | Delta |")
        lines.append("_Delta/SD_R0 = the NRMSE change divided by R0's own across-seed "
                     "standard deviation for that (dataset, method). `n/a` means R0's "
                     "seed SD is exactly zero, i.e. the method is deterministic given "
                     "the mask, so the delta -- however small -- is fully reproducible "
                     "and not noise._")
        lines.append("")
        lines.append(hdr)
        lines.append("|" + "---|" * 18)
        for meth, r in sub.iterrows():
            def f(x, nd=4):
                return "n/a" if pd.isna(x) else f"{x:.{nd}f}"
            lines.append(
                f"| {meth} | {int(r['n_seeds'])} | {f(r['NRMSE_legacy'],5)} | {f(r['NRMSE_deleaked'],5)} | "
                f"{f(r['NRMSE_delta'],5)} | {f(r['NRMSE_delta_over_R0sd'],2)} | "
                f"{f(r['MAE_legacy'],3)} | {f(r['MAE_deleaked'],3)} | {f(r['MAE_delta'],3)} | "
                f"{f(r['R2_legacy'])} | {f(r['R2_deleaked'])} | {f(r['R2_delta'])} | "
                f"{f(r['Accuracy_legacy'])} | {f(r['Accuracy_deleaked'])} | {f(r['Accuracy_delta'])} | "
                f"{f(r['Macro-F1_legacy'])} | {f(r['Macro-F1_deleaked'])} | {f(r['Macro-F1_delta'])} |")
        lines.append("")

        rk = ranking[ranking["dataset"] == ds]
        shifted = rk[rk["rank_shift"] != 0]
        lines.append(f"Rank changes on {ds}: "
                     + ("**none**" if shifted.empty else
                        "; ".join(f"{r.metric}: {r.method} {r.rank_legacy}->{r.rank_deleaked}"
                                  for r in shifted.itertuples())))
        lines.append("")

    with open(HERE / "impact_report.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print(impact.to_string(index=False))
    print()
    print("rank shifts:")
    print(ranking[ranking["rank_shift"] != 0].to_string(index=False))
    print()
    print("wrote per_run.csv, per_method.csv, impact_table.csv, ranking.csv, "
          "r0_crosscheck.csv, impact_report.md")


if __name__ == "__main__":
    main()
