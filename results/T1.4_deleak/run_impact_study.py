#!/usr/bin/env python3
"""Quantify the effect of removing the oracle leak (P1 T1.4 step 4).

Single-factor contrast. Everything is held fixed -- R0's own masks, R0's own
hyperparameters, R0's own seeds, R0's own metric code (``sni/metrics.py``, a
byte-identical port) -- and only one thing varies:

    mode=legacy   -> imputer.impute_legacy(X_complete, X_missing)   (R0 behavior)
    mode=deleaked -> imputer.impute(X_missing, schema)              (R1 behavior)

The ground-truth table is loaded in both modes, but in ``deleaked`` mode it is
handed only to :func:`sni.metrics.evaluate_imputation`, never to the imputer.

Usage
-----
    PYTHONPATH=<workspace>/code_SNI python run_impact_study.py \
        --methods MeanMode MICE MissForest --seeds 1 2 3 5 8 --n-jobs 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baselines import DataSchema, build_baseline_imputer  # noqa: E402
from sni.dataio import cast_dataframe_to_schema, load_complete_and_missing  # noqa: E402
from sni.metrics import evaluate_imputation  # noqa: E402

R0_ROOT = Path("<workspace>/project_sni_R0/sni")

# Variable lists exactly as they appear in R0's manifests
# (data/manifest_baselines_{main,new,deep}.csv).
DATASETS: Dict[str, Dict[str, Any]] = {
    "MIMIC": {
        "complete": R0_ROOT / "data" / "MIMIC_complete.csv",
        "missing": R0_ROOT / "data" / "MIMIC" / "MIMIC_MAR_30per.csv",
        "categorical_vars": ["SpO2", "ALARM"],
        "continuous_vars": ["RESP", "ABP", "SBP", "DBP", "HR", "PULSE"],
    },
    "NHANES": {
        "complete": R0_ROOT / "data" / "NHANES_complete.csv",
        "missing": R0_ROOT / "data" / "NHANES" / "NHANES_MAR_30per.csv",
        "categorical_vars": ["gender_std", "age_band"],
        "continuous_vars": [
            "waist_circumference", "systolic_bp", "diastolic_bp", "triglycerides",
            "hdl_cholesterol", "fasting_glucose", "age", "bmi", "hba1c",
            "metabolic_score",
        ],
    },
}

# Hyperparameters as recorded in the R0 manifests / budget_params
# (see configs/methods.yaml, which is the single source of truth).
METHOD_KWARGS: Dict[str, Dict[str, Any]] = {
    "MeanMode": {},
    "KNN": {"k": 5},
    "MICE": {"max_iter": 5},
    "MissForest": {"n_estimators": 100, "max_iter": 10, "n_jobs": 1, "verbose": False},
    "GAIN": {"iterations": 10000, "batch_size": 128, "hint_rate": 0.9, "alpha": 100.0,
             "learning_rate": 1e-3},
    "MIWAE": {"batch_size": 64, "epochs": 500, "lr": 1e-3, "latent_dim": 10,
              "num_iw_samples": 20},
    "HyperImpute": {"timeout": 1800},
    "TabCSDI": {},
}

#: R0's device assignment, reproduced so the comparison is like-for-like.
#: Override with --force-cpu when the GPU is unavailable; both arms of the
#: contrast then run on the same device, so the legacy-vs-de-leaked comparison
#: stays valid even though absolute values are no longer bit-comparable to R0.
USE_GPU = {"TabCSDI": True}
FORCE_CPU = bool(os.environ.get("T14_FORCE_CPU"))


def _use_gpu(method: str) -> bool:
    return False if FORCE_CPU else bool(USE_GPU.get(method, False))

ALL_METHODS = ["MeanMode", "MICE", "MissForest", "GAIN", "MIWAE", "KNN",
               "HyperImpute", "TabCSDI"]
SEEDS = [1, 2, 3, 5, 8]
MODES = ["legacy", "deleaked"]


def _load(dataset: str):
    spec = DATASETS[dataset]
    Xc, Xm, schema_dtypes = load_complete_and_missing(
        input_complete=str(spec["complete"]),
        input_missing=str(spec["missing"]),
        categorical_vars=spec["categorical_vars"],
        continuous_vars=spec["continuous_vars"],
    )
    schema = DataSchema.from_var_lists(
        spec["categorical_vars"], spec["continuous_vars"], dataset=dataset
    )
    return Xc, Xm, schema_dtypes, schema


def run_one(dataset: str, method: str, mode: str, seed: int, outdir: Path,
            skip_existing: bool = True) -> Dict[str, Any]:
    tag = f"{dataset}_{method}_{mode}_s{seed}"
    out_path = outdir / "runs" / f"{tag}.json"
    if skip_existing and out_path.exists():
        return {"tag": tag, "status": "skipped"}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        Xc, Xm, dtypes, schema = _load(dataset)
        spec = DATASETS[dataset]

        imp = build_baseline_imputer(
            method,
            spec["categorical_vars"],
            spec["continuous_vars"],
            seed=seed,
            use_gpu=_use_gpu(method),
            legacy_oracle=(mode == "legacy"),
            **METHOD_KWARGS[method],
        )

        try:
            import torch

            # R0's runner pinned each worker to a single torch thread. Keep that
            # default, but allow an override for the CPU fallback path where a
            # single thread is prohibitively slow.
            torch.set_num_threads(int(os.environ.get("T14_TORCH_THREADS", "1")))
        except Exception:
            pass

        # Redirect the baselines' chatty stdout into the run log.
        log_path = outdir / "logs" / f"{tag}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        import contextlib

        with open(log_path, "w", encoding="utf-8") as fh, \
                contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            if mode == "legacy":
                X_imp = imp.impute_legacy(Xc, Xm)
            else:
                X_imp = imp.impute(Xm, schema)

        X_imp = cast_dataframe_to_schema(X_imp, dtypes)
        res = evaluate_imputation(
            X_imp, Xc, Xm,
            categorical_vars=spec["categorical_vars"],
            continuous_vars=spec["continuous_vars"],
        )

        rec: Dict[str, Any] = {
            "tag": tag, "dataset": dataset, "method": method, "mode": mode,
            "seed": seed, "status": "ok", "runtime_sec": float(time.time() - t0),
            "use_gpu": _use_gpu(method),
            # MICE_v3.py:334 derives its per-(iteration, column) seed from
            # hash(col), and CPython salts str.__hash__ with PYTHONHASHSEED,
            # which is random per process by default. Recording it is the only
            # way a MICE run can be reproduced. (No other baseline calls hash().)
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        }
        rec.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in res.summary.items()})
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2)
        res.per_feature.to_csv(outdir / "runs" / f"{tag}_per_feature.csv", index=False)
        return rec

    except Exception as exc:  # pragma: no cover
        rec = {"tag": tag, "dataset": dataset, "method": method, "mode": mode,
               "seed": seed, "status": "fail", "error": str(exc),
               "traceback": traceback.format_exc(),
               "runtime_sec": float(time.time() - t0)}
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2)
        return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--outdir", default=str(HERE))
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    jobs = [(d, m, mo, s)
            for m in args.methods
            for d in args.datasets
            for mo in args.modes
            for s in args.seeds]

    print(f"[T1.4] {len(jobs)} runs; methods={args.methods}; n_jobs={args.n_jobs}",
          flush=True)

    if args.n_jobs == 1:
        results = [run_one(*j, outdir=outdir, skip_existing=not args.no_skip_existing)
                   for j in jobs]
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=args.n_jobs, backend="loky")(
            delayed(run_one)(*j, outdir=outdir, skip_existing=not args.no_skip_existing)
            for j in jobs
        )

    ok = sum(1 for r in results if r.get("status") == "ok")
    sk = sum(1 for r in results if r.get("status") == "skipped")
    fa = [r for r in results if r.get("status") == "fail"]
    print(f"[T1.4] ok={ok} skipped={sk} failed={len(fa)}", flush=True)
    for r in fa:
        print(f"  FAIL {r['tag']}: {r.get('error')}", flush=True)


if __name__ == "__main__":
    main()
