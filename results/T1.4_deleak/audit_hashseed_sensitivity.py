#!/usr/bin/env python3
"""Measure the PYTHONHASHSEED sensitivity of MICE (new finding, not in the P0 scan).

``MICE_v3.py:334`` (R0: ``MICE_v3.py:283``) derives the per-(iteration, column)
random seed as::

    iter_seed = self.seed + it * 1000 + hash(col) % 1000

Since CPython 3.3, ``str.__hash__`` is salted with ``PYTHONHASHSEED``, which is
randomised per process unless the variable is set before the interpreter starts.
The manifest ``seed`` column therefore does NOT determine a MICE run, and no R0
MICE number is reproducible.

The same pattern appears in the SNI core at ``SNI_v0_3/imputer.py:737`` and
``:975`` (``set_global_seed(self.cfg.seed + (hash(f) % 10000))``), so the T1.3
equivalence verification is affected too. Flagged, not touched: ``sni/`` belongs
to another task and to code class A.

This script runs MICE (legacy mode, seed 1) under several hash seeds and writes
``hashseed_sensitivity.csv``. Must be invoked as a subprocess per hash seed --
setting os.environ inside a running interpreter has no effect.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
PYTHON = "<private>/envs/sni/bin/python"
HASH_SEEDS = ["0", "1", "42", "12345", "99999"]

CHILD = r'''
import warnings, os, json, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, r"{code_root}")
from sni.dataio import load_complete_and_missing
from sni.metrics import evaluate_imputation
from baselines import build_baseline_imputer, DataSchema

R0 = "<workspace>/project_sni_R0/sni/"
SPECS = {
  "MIMIC": (["SpO2","ALARM"], "RESP,ABP,SBP,DBP,HR,PULSE".split(",")),
  "NHANES": (["gender_std","age_band"],
     ("waist_circumference,systolic_bp,diastolic_bp,triglycerides,hdl_cholesterol,"
      "fasting_glucose,age,bmi,hba1c,metabolic_score").split(",")),
}
out = []
for ds, (cat, cont) in SPECS.items():
    Xc, Xm, dt = load_complete_and_missing(
        input_complete=R0 + "data/" + ds + "_complete.csv",
        input_missing=R0 + "data/" + ds + "/" + ds + "_MAR_30per.csv",
        categorical_vars=cat, continuous_vars=cont)
    sch = DataSchema.from_var_lists(cat, cont)
    for mode in ("legacy", "deleaked"):
        imp = build_baseline_imputer("MICE", cat, cont, seed=1,
                                     legacy_oracle=(mode == "legacy"), max_iter=5)
        Xi = imp.impute_legacy(Xc, Xm) if mode == "legacy" else imp.impute(Xm, sch)
        r = evaluate_imputation(Xi, Xc, Xm, categorical_vars=cat, continuous_vars=cont)
        out.append({"dataset": ds, "mode": mode,
                    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                    "hash_RESP_mod1000": hash("RESP") % 1000,
                    "cont_NRMSE": r.summary["cont_NRMSE"],
                    "cont_MAE": r.summary["cont_MAE"],
                    "cat_Accuracy": r.summary["cat_Accuracy"]})
print("@@JSON@@" + json.dumps(out))
'''.replace("{code_root}", str(CODE_ROOT))


def main() -> None:
    rows = []
    for hs in HASH_SEEDS:
        env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONPATH=str(CODE_ROOT),
                   OMP_NUM_THREADS="1")
        res = subprocess.run([PYTHON, "-c", CHILD], env=env, capture_output=True,
                             text=True, cwd=str(CODE_ROOT))
        marker = [ln for ln in res.stdout.splitlines() if ln.startswith("@@JSON@@")]
        if not marker:
            print(res.stdout[-2000:], res.stderr[-2000:])
            raise RuntimeError(f"child failed for PYTHONHASHSEED={hs}")
        rows.extend(json.loads(marker[0][len("@@JSON@@"):]))

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "hashseed_sensitivity.csv", index=False)
    print(df.to_string(index=False))
    print()
    summ = df.groupby(["dataset", "mode"]).agg(
        NRMSE_min=("cont_NRMSE", "min"), NRMSE_max=("cont_NRMSE", "max"),
        NRMSE_spread_pct=("cont_NRMSE", lambda s: 100 * (s.max() - s.min()) / s.mean()),
        Acc_min=("cat_Accuracy", "min"), Acc_max=("cat_Accuracy", "max"),
    )
    print("Spread across PYTHONHASHSEED at a FIXED manifest seed (seed=1):")
    print(summ.round(5).to_string())


if __name__ == "__main__":
    main()
