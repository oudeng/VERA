#!/usr/bin/env python3
"""Measure how much the oracle statistics differ from the observed ones.

This is the quantity that bounds the impact of B6: whatever a leaking baseline
gained, it gained through the difference between a statistic computed on the
ground truth and the same statistic computed on the observed cells. Reporting it
per column tells the first author *why* the impact tables look the way they do,
and it generalises to masks we have not run yet (higher rates, MNAR).

Writes ``oracle_gap.csv`` and prints a summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baselines import DataSchema, ObservedStats  # noqa: E402
from sni.dataio import load_complete_and_missing  # noqa: E402

R0 = Path("<workspace>/project_sni_R0/sni")

SPECS = {
    "MIMIC": (["SpO2", "ALARM"], "RESP,ABP,SBP,DBP,HR,PULSE".split(",")),
    "NHANES": (["gender_std", "age_band"],
               ("waist_circumference,systolic_bp,diastolic_bp,triglycerides,"
                "hdl_cholesterol,fasting_glucose,age,bmi,hba1c,metabolic_score").split(",")),
}
MECHANISMS = ["MCAR", "MAR", "MNAR"]
RATES = ["10per", "30per", "50per"]


def main() -> None:
    rows = []
    for ds, (cat, cont) in SPECS.items():
        for mech in MECHANISMS:
            for rate in RATES:
                miss_path = R0 / "data" / ds / f"{ds}_{mech}_{rate}.csv"
                if not miss_path.exists():
                    continue
                Xc, Xm, _ = load_complete_and_missing(
                    input_complete=str(R0 / "data" / f"{ds}_complete.csv"),
                    input_missing=str(miss_path),
                    categorical_vars=cat, continuous_vars=cont,
                )
                schema = DataSchema.from_var_lists(cat, cont, dataset=ds)
                obs = ObservedStats.from_frame(Xm, schema)
                ora = ObservedStats.from_frame(Xc, schema, source="oracle")

                for c in cont:
                    rows.append({
                        "dataset": ds, "mechanism": mech, "rate": rate,
                        "column": c, "type": "continuous",
                        "missing_rate": float(Xm[c].isna().mean()),
                        "mean_oracle": ora.cont_mean[c], "mean_observed": obs.cont_mean[c],
                        "mean_rel_gap": (obs.cont_mean[c] - ora.cont_mean[c])
                                        / (abs(ora.cont_mean[c]) + 1e-12),
                        "std_oracle": ora.cont_std[c], "std_observed": obs.cont_std[c],
                        "std_rel_gap": (obs.cont_std[c] - ora.cont_std[c])
                                       / (abs(ora.cont_std[c]) + 1e-12),
                        "range_oracle": ora.cont_range[c], "range_observed": obs.cont_range[c],
                        "range_ratio": obs.cont_range[c] / (ora.cont_range[c] + 1e-12),
                        "n_levels_oracle": np.nan, "n_levels_observed": np.nan,
                        "unobserved_levels": np.nan, "mode_changed": np.nan,
                    })
                for c in cat:
                    lo, lb = list(ora.categories[c]), list(obs.categories[c])
                    rows.append({
                        "dataset": ds, "mechanism": mech, "rate": rate,
                        "column": c, "type": "categorical",
                        "missing_rate": float(Xm[c].isna().mean()),
                        "mean_oracle": np.nan, "mean_observed": np.nan,
                        "mean_rel_gap": np.nan, "std_oracle": np.nan,
                        "std_observed": np.nan, "std_rel_gap": np.nan,
                        "range_oracle": np.nan, "range_observed": np.nan,
                        "range_ratio": np.nan,
                        "n_levels_oracle": len(lo), "n_levels_observed": len(lb),
                        "unobserved_levels": len(set(lo) - set(lb)),
                        "mode_changed": int(ora.cat_mode[c] != obs.cat_mode[c]),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "oracle_gap.csv", index=False)

    print("=== continuous: |relative gap| between oracle and observed statistics ===")
    cont = df[df["type"] == "continuous"]
    print(cont.groupby(["dataset", "mechanism", "rate"]).agg(
        max_abs_mean_gap=("mean_rel_gap", lambda s: float(np.max(np.abs(s)))),
        max_abs_std_gap=("std_rel_gap", lambda s: float(np.max(np.abs(s)))),
        min_range_ratio=("range_ratio", "min"),
    ).round(4).to_string())

    print()
    print("=== categorical: levels the mask hides entirely, and mode flips ===")
    cat = df[df["type"] == "categorical"]
    print(cat.groupby(["dataset", "mechanism", "rate"]).agg(
        unobserved_levels=("unobserved_levels", "sum"),
        mode_changed=("mode_changed", "sum"),
    ).to_string())
    print()
    print(f"wrote {HERE / 'oracle_gap.csv'}")


if __name__ == "__main__":
    main()
