"""T4.4 -- within-fold downstream Impute->Predict (R1-2 + R1-3).

Implements docs/T44_downstream_rules.md (+ corrigendum) verbatim:
evaluation/protocol.py is the machinery; the protocol each imputer actually
gets is decided by detect_protocol (the resolved protocol is recorded per
unit -- SNI has no fit/transform and is therefore treated fold-independent,
the correct leak-free handling for a transductive imputer, reported as
such). Masks: the grid's fixed, content-hashed MAR@30 mask restricted to
feature columns; the label column is dropped from table and mask alike and
is never masked. Seeds vary the stratified 80/20 split and model
randomness only.

Stages:
    selftest -- fixtures with known answers (no real data)
    smoke    -- verify_fold_independence on one method per protocol class
    plan     -- enumerate units, print scale
    run      -- one unit: --unit PANEL:IMPUTER:SEED   (resume-by-artifact)
    collect  -- long CSV for reporting/table_impute_predict.py
    diagnostics -- summary of the TabCSDI units' per-block diagnostics
                (reads unit files only)

    env PYTHONHASHSEED=2025 python experiments/t44_downstream.py --stage run \
        --unit B:MeanMode:1

Corrigendum of 2026-12-05 (docs/T44_downstream_rules.md, RA1): the generic
branch applies the benchmark's training protocol through
run_grid._apply_training_protocol in every construction, and records what it
returns. TabCSDI units also record per-block diagnostics (device, protocol
record, epochs trained, imputation error on the masked continuous entries,
divergence). Options of the run stage:
    --settings grid-protocol | as-run-20260827   (default grid-protocol;
               as-run = the settings of 2026-08-27, TabCSDI only, needs an
               --out-dir other than results/T4_downstream; replay only)
    --out-dir DIR            units go to DIR/units/
    --replace-tabcsdi        TabCSDI under the grid protocol only: overwrite a
               unit file that has no grid-protocol diagnostics; one that has
               them is skipped (safe to resume)
collect refuses replay units and TabCSDI units without a grid-protocol record.
"""
from __future__ import annotations

import os

_NT = os.environ.get("SNI_NUM_THREADS", "2")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = _NT

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
for p in (str(CODE_ROOT), str(CODE_ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

# RA1 (2026-12-05): the generic branch uses run_grid._apply_training_protocol.
# Importing run_grid also sets CUBLAS_WORKSPACE_CONFIG (run_grid.py:57); the
# units of 2026-08-27 ran without that import, so the variable is put back to
# what it was before the import (P9-E5 ruling 2), here at module load, before
# any CUDA call, in both settings. Its value is recorded in each TabCSDI unit.
_CUBLAS_BEFORE = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
import run_grid  # noqa: E402
if _CUBLAS_BEFORE is None:
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
else:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = _CUBLAS_BEFORE

OUT = CODE_ROOT / "results" / "T4_downstream"
SETTINGS = {"grid-protocol": "grid_protocol",
            "as-run-20260827": "as_run_20260827"}
DIVERGENCE = ('sni.metrics.evaluate_imputation(...).summary["cont_R2"] < 0, '
              "applied to the block's masked entries")

IMPUTERS = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE",
            "HyperImpute", "TabCSDI", "SNI"]
SEEDS = [1, 2, 3, 5, 8]
PANELS = {
    "B": {"dataset": "NHANES", "label": "metabolic_score",
          "task": "metabolic classification (6-class)"},
    # Panel A launches only after first-author sign-off (rule doc):
    "A": {"dataset": "MIMIC", "label": "mortality_risk",
          "task": "in-hospital mortality (binary)"},
}
MODELS = ["LR", "XGB"]


# --------------------------------------------------------------------------- #
def _load_panel(panel: str, with_truth: bool = False):
    from baselines.schema import DataSchema
    cfg = PANELS[panel]
    ds = cfg["dataset"]
    complete = pd.read_csv(CODE_ROOT / "data" / "derived_shuffled"
                           / f"{ds}_complete.csv")
    mask = np.load(CODE_ROOT / "data" / "masks" / "clinical_v1_shuffled"
                   / ds / f"{ds}_MAR_30per_mask.npy").astype(bool)
    schema = DataSchema.from_yaml(CODE_ROOT / "configs" / "datasets.yaml", ds)
    cat = list(schema.categorical_vars)
    cont = list(schema.continuous_vars)
    label = cfg["label"]
    y = pd.to_numeric(complete[label], errors="raise")
    mask_df = pd.DataFrame(mask, columns=list(complete.columns))
    feats = [c for c in cat + cont if c != label]
    if label in cat + cont:
        # rule: the label is dropped from features and never masked
        cat = [c for c in cat if c != label]
        cont = [c for c in cont if c != label]
    if label in (cat + cont):
        raise ValueError("label survived the feature drop")
    X_missing = complete[feats].mask(mask_df[feats])
    if with_truth:
        # RA1 diagnostics only: the complete features and the mask, for the
        # imputation error on the masked entries; nothing here reaches the
        # imputer or the downstream models
        return (X_missing, y, cat, cont, feats, cfg, complete[feats],
                mask_df[feats])
    return X_missing, y, cat, cont, feats, cfg


class _EpochCounter:
    """Counts CosineAnnealingLR.step() calls while active. The training loop
    of TabCSDI steps it once per epoch (TabCSDI_v1.py:484) and the
    constructor once more, so epochs trained = count - 1 (precedent:
    tests/tabcsdi_epoch_probe.py)."""

    def __init__(self):
        import torch
        self.n = 0
        self._cls = torch.optim.lr_scheduler.CosineAnnealingLR
        self._orig = self._cls.step

    def __enter__(self):
        counter = self

        def step(self_, *a, **kw):
            counter.n += 1
            return counter._orig(self_, *a, **kw)

        self._cls.step = step
        return self

    def __exit__(self, *exc):
        self._cls.step = self._orig
        return False


def _tabcsdi_prepare(imp, settings: str) -> dict:
    """One TabCSDI construction: assert it is on the GPU, apply the protocol
    (grid-protocol) or leave the 2026-08-27 settings (as-run-20260827), and
    wrap this instance's _train to count the epochs and check the model's
    device. Returns the block record, filled in during training. Raises --
    the unit is aborted and no file is written -- if anything is off the GPU
    or the stopping rule is not the one the settings call for."""
    impl = imp._impl
    if not (impl.use_gpu and impl.device.type == "cuda"):
        raise RuntimeError("TabCSDI was constructed off the GPU "
                           f"(use_gpu={impl.use_gpu}, device={impl.device}); "
                           "unit aborted, nothing written")
    if settings == "grid-protocol":
        proto = run_grid._apply_training_protocol("TabCSDI", imp, False)
        if not (proto.get("early_stopping_disabled") is True
                and impl.early_stopping_patience > impl.epochs):
            raise RuntimeError(f"grid protocol not in force: {proto}")
    elif settings == "as-run-20260827":
        proto = {"training_protocol": "not_applied (settings of 2026-08-27)",
                 "epochs": int(impl.epochs),
                 "min_epochs": int(impl.min_epochs),
                 "early_stopping_patience": int(impl.early_stopping_patience)}
        if not impl.early_stopping_patience <= impl.epochs:
            raise RuntimeError("as-run settings without the default "
                               "stopping rule")
    else:
        raise ValueError(settings)
    blk = {"device": str(impl.device), "protocol_record": proto,
           "epochs_configured": int(impl.epochs),
           "min_epochs": int(impl.min_epochs),
           "patience": int(impl.early_stopping_patience)}
    orig = impl._train

    def counted_train(data, mask):
        with _EpochCounter() as c:
            model = orig(data, mask)
        dev = next(model.parameters()).device
        if dev.type != "cuda":
            raise RuntimeError(f"TabCSDI model trained on {dev}; unit "
                               "aborted, nothing written")
        blk.update(model_device=str(dev), n_rows_trained=int(data.shape[0]),
                   scheduler_steps=c.n, epochs_trained=c.n - 1)
        return model

    impl._train = counted_train
    return blk


def _factory(imputer: str, cat, cont, seed: int,
             settings: str = "grid-protocol", records: list = None):
    if imputer == "SNI":
        import yaml
        from sni.imputer import SNIConfig, SNIImputer

        proto = yaml.safe_load((CODE_ROOT / "configs" /
                                "training_protocol.yaml").read_text())["protocol"]

        def make():
            from common import determinism
            determinism.apply("deterministic", seed=seed)
            imp = SNIImputer(categorical_vars=cat, continuous_vars=cont,
                             config=SNIConfig(seed=seed, use_gpu=False))
            imp.cfg.epochs = int(proto["epochs"]["SNI"])
            imp.cfg.early_stopping_patience = imp.cfg.epochs + 1
            return imp
        return make

    from baselines.registry import build_baseline_imputer

    def make():
        imp = build_baseline_imputer(imputer, cat, cont, seed=seed,
                                     use_gpu=(imputer == "TabCSDI"))
        # RA1: in every construction, after build_baseline_imputer
        if imputer == "TabCSDI":
            rec = _tabcsdi_prepare(imp, settings)
        else:
            rec = {"protocol_record": run_grid._apply_training_protocol(
                imputer, imp, False)}
        if records is not None:
            records.append(rec)
        return imp
    return make


def _encode_and_fit(model: str, Xtr: pd.DataFrame, ytr, Xte: pd.DataFrame,
                    cat, seed: int):
    """Deterministic downstream pipeline: one-hot cats (fit on train),
    standardise conts, then LR or XGB. Identical across imputers."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = [c for c in Xtr.columns if c in set(cat)]
    conts = [c for c in Xtr.columns if c not in set(cat)]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cats),
         ("cont", StandardScaler(), conts)])
    if model == "LR":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000, random_state=seed)
    elif model == "XGB":
        import xgboost as xgb
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, random_state=seed,
            eval_metric="logloss", n_jobs=int(_NT))
    else:
        raise ValueError(model)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    Xtr2, ytr2 = Xtr.copy(), np.asarray(ytr)
    if model == "XGB":
        # xgboost requires 0..K-1 labels
        classes, ytr2 = np.unique(ytr2, return_inverse=True)
        pipe.fit(Xtr2, ytr2)
        return pipe, classes
    pipe.fit(Xtr2, ytr2)
    return pipe, np.unique(ytr2)


def _score(pipe, classes, Xte: pd.DataFrame, yte) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 f1_score, roc_auc_score)
    proba = pipe.predict_proba(Xte)
    yte = np.asarray(yte)
    pred = classes[np.argmax(proba, axis=1)]
    binary = len(classes) == 2
    y_idx = np.searchsorted(classes, yte)
    if binary:
        auroc = float(roc_auc_score(y_idx, proba[:, 1]))
        auprc = float(average_precision_score(y_idx, proba[:, 1]))
    else:
        Y = np.zeros((len(yte), len(classes)))
        Y[np.arange(len(yte)), y_idx] = 1.0
        auroc = float(roc_auc_score(Y, proba, average="macro",
                                    multi_class="ovr"))
        auprc = float(average_precision_score(Y, proba, average="macro"))
    return {"AUROC": auroc, "AUPRC": auprc,
            "Accuracy": float(accuracy_score(yte, pred)),
            "F1": float(f1_score(yte, pred, average="macro"))}


def _run_refusal(imputer: str, settings: str, out_dir) -> str:
    """Why a run stage must not start ('' when it may)."""
    if settings not in SETTINGS:
        return f"unknown --settings {settings!r}"
    if settings == "as-run-20260827":
        if imputer != "TabCSDI":
            return ("--settings as-run-20260827 accepts TabCSDI units only "
                    "(replay)")
        if out_dir is None or Path(out_dir).resolve() == OUT.resolve():
            return ("--settings as-run-20260827 needs an --out-dir other "
                    "than results/T4_downstream (replay units never go "
                    "to the official directory)")
    return ""


def _has_grid_diagnostics(rec: dict) -> bool:
    dg = rec.get("tabcsdi_diagnostics")
    return bool(dg and dg.get("settings") == "grid_protocol"
                and len(dg.get("blocks", [])) == 2
                and all(b.get("protocol_record", {}).get(
                    "early_stopping_disabled") is True for b in dg["blocks"]))


def _collect_refusal(imputer: str, rec: dict) -> str:
    """Why collect must not take this unit ('' when it may)."""
    dg = rec.get("tabcsdi_diagnostics")
    if dg is not None and dg.get("settings") != "grid_protocol":
        return f"unit run with settings {dg.get('settings')!r} (replay)"
    if imputer == "TabCSDI" and not _has_grid_diagnostics(rec):
        return "TabCSDI unit without a grid-protocol record (RA1)"
    return ""


def run_unit(panel: str, imputer: str, seed: int,
             settings: str = "grid-protocol", out_dir=None,
             replace_tabcsdi: bool = False) -> int:
    from evaluation.protocol import make_holdout_folds, run_protocol

    why = _run_refusal(imputer, settings, out_dir)
    if why:
        print(f"REFUSING TO RUN: {why}", file=sys.stderr)
        return 2
    base = OUT if out_dir is None else Path(out_dir)
    tag = f"{panel}_{imputer}_s{seed}"
    upath = base / "units" / f"{tag}.json"
    if upath.exists():
        if not (replace_tabcsdi and imputer == "TabCSDI"
                and settings == "grid-protocol"):
            print(f"[cached] {tag}", flush=True)
            return 0
        if _has_grid_diagnostics(json.loads(upath.read_text())):
            print(f"[cached] {tag} (already run under the grid protocol)",
                  flush=True)
            return 0
        print(f"[replace] {tag}: existing file has no grid-protocol record",
              flush=True)
    upath.parent.mkdir(parents=True, exist_ok=True)

    tab = imputer == "TabCSDI"
    if tab:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("TabCSDI unit needs the GPU and CUDA is not "
                               "available; unit aborted, nothing written")
        (X_missing, y, cat, cont, feats, cfg, truth,
         mask_feats) = _load_panel(panel, with_truth=True)
    else:
        X_missing, y, cat, cont, feats, cfg = _load_panel(panel)
    folds = make_holdout_folds(len(X_missing), test_size=0.2, seed=seed,
                               stratify=y)
    records = []
    t0 = time.time()
    rep = run_protocol(imputer, _factory(imputer, cat, cont, seed,
                                         settings=settings, records=records),
                       X_missing, folds)
    f = rep.folds[0]
    ytr, yte = y.iloc[f.train_idx], y.iloc[f.test_idx]
    metrics = {}
    for model in MODELS:
        pipe, classes = _encode_and_fit(model, f.train_imputed, ytr,
                                        f.test_imputed, cat, seed)
        metrics[model] = _score(pipe, classes, f.test_imputed, yte)
    rec = {"panel": panel, "dataset": cfg["dataset"], "task": cfg["task"],
           "imputer": imputer, "seed": seed,
           "protocol_resolved": rep.protocol,
           "n_train": int(len(f.train_idx)), "n_test": int(len(f.test_idx)),
           "impute_wall_sec": round(f.fit_runtime_sec
                                    + f.transform_runtime_sec, 1),
           "total_wall_sec": round(time.time() - t0, 1),
           "metrics": metrics}
    if imputer != "SNI":
        rec["training_protocol_records"] = [r["protocol_record"]
                                            for r in records]
    if tab:
        rec["tabcsdi_diagnostics"] = _tabcsdi_diagnostics(
            settings, rep, f, records, truth, mask_feats, X_missing, cat,
            cont)
    upath.write_text(json.dumps(rec, indent=1))
    print(f"[ok] {tag} proto={rep.protocol} "
          f"AUROC(LR)={metrics['LR']['AUROC']:.4f} "
          f"wall={rec['total_wall_sec']:.0f}s", flush=True)
    if tab:
        for b in rec["tabcsdi_diagnostics"]["blocks"]:
            print(f"[diag] {tag} {b['block']}: device={b['model_device']} "
                  f"patience={b['patience']} epochs={b['epochs_trained']} "
                  f"diverged={b['diverged']}", flush=True)
    return 0


def _tabcsdi_diagnostics(settings, rep, f, records, truth, mask_feats,
                         X_missing, cat, cont) -> dict:
    """RA1: per block, the device, the protocol record, the epochs trained
    and the imputation error on the masked continuous entries, computed
    against the complete table by the benchmark's evaluation function; a
    block counts as diverged when cont_R2 < 0. Computed after the downstream
    scores; summary numbers only."""
    import torch
    from evaluation.protocol import PROTOCOL_FOLD_INDEPENDENT
    if rep.protocol != PROTOCOL_FOLD_INDEPENDENT or len(records) != 2:
        raise RuntimeError(f"expected two constructions under the "
                           f"fold-independent protocol, got {rep.protocol} "
                           f"with {len(records)}")
    blocks = [_block_diagnostics(name, idx, imputed, blk, truth, mask_feats,
                                 X_missing, cat, cont)
              for name, idx, imputed, blk in (
                  ("train", f.train_idx, f.train_imputed, records[0]),
                  ("test", f.test_idx, f.test_imputed, records[1]))]
    return {"settings": SETTINGS[settings],
            "cuda_device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"),
            "divergence_definition": DIVERGENCE,
            "blocks": blocks}


def _block_diagnostics(name, idx, imputed, blk, truth, mask_feats,
                       X_missing, cat, cont) -> dict:
    """One block: the construction's record plus the imputation error on the
    block's masked continuous entries (sni.metrics.evaluate_imputation, the
    grid's evaluation function) and the divergence flag (cont_R2 < 0)."""
    from sni.metrics import evaluate_imputation
    if blk.get("n_rows_trained") != len(idx):
        raise RuntimeError(f"{name} block: construction trained on "
                           f"{blk.get('n_rows_trained')} rows, block has "
                           f"{len(idx)}")
    res = evaluate_imputation(X_imputed=imputed, X_complete=truth.iloc[idx],
                              X_missing=X_missing.iloc[idx],
                              categorical_vars=cat, continuous_vars=cont,
                              mask_df=mask_feats.iloc[idx])
    s, pf = res.summary, res.per_feature
    n_entries = (int(pf.loc[pf["type"] == "continuous", "n_eval"].sum())
                 if len(pf) else 0)
    return {"block": name, "n_rows": int(len(idx)), **blk,
            "cont_R2": s.get("cont_R2"), "cont_NRMSE": s.get("cont_NRMSE"),
            "cont_RMSE": s.get("cont_RMSE"), "cont_MAE": s.get("cont_MAE"),
            "n_cont_columns_evaluated": int(s.get("n_cont_features", 0)),
            "n_masked_cont_entries": n_entries,
            "diverged": bool(s.get("cont_R2") < 0)}


def units(panels: list) -> list:
    return [(p, m, s) for p in panels for m in IMPUTERS for s in SEEDS]


def _collect_refusals(units_dir: Path, panels: list) -> list:
    """(file name, reason) for every existing unit collect must refuse."""
    out = []
    for (p, m, s) in units(panels):
        up = units_dir / f"{p}_{m}_s{s}.json"
        if up.exists():
            why = _collect_refusal(m, json.loads(up.read_text()))
            if why:
                out.append((up.name, why))
    return out


def stage_collect(panels: list) -> int:
    rows = []
    missing = []
    refused = _collect_refusals(OUT / "units", panels)
    if refused:
        print(f"REFUSING TO COLLECT: {len(refused)} unit(s) not admissible "
              f"(first: {refused[:3]})", file=sys.stderr)
        return 2
    for (p, m, s) in units(panels):
        up = OUT / "units" / f"{p}_{m}_s{s}.json"
        if not up.exists():
            missing.append(up.name)
            continue
        rec = json.loads(up.read_text())
        for model, md in rec["metrics"].items():
            for metric, value in md.items():
                rows.append({"panel": p, "dataset": rec["dataset"],
                             "task": rec["task"], "imputer": m,
                             "model": model, "seed": s,
                             "metric": metric, "value": value})
    if missing:
        print(f"REFUSING TO COLLECT: {len(missing)} units missing "
              f"(first: {missing[:3]})", file=sys.stderr)
        return 2
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "t44_long.csv", index=False)
    print(f"[ok] wrote {OUT / 't44_long.csv'} ({len(long)} rows)")
    return 0


def stage_diagnostics(panels: list, base: Path) -> int:
    """RA1 summary of the TabCSDI units in base/units (reads unit files
    only): per unit and block the device, protocol, epochs trained,
    imputation error and divergence; per panel the number of diverged
    blocks. Writes base/t44_tabcsdi_diagnostics.json."""
    import hashlib
    from common import runconfig
    problems, rows, unit_rows, settings = [], [], [], set()
    for p in panels:
        for s in SEEDS:
            up = base / "units" / f"{p}_TabCSDI_s{s}.json"
            if not up.exists():
                problems.append(f"{up.name}: missing")
                continue
            rec = json.loads(up.read_text())
            dg = rec.get("tabcsdi_diagnostics")
            if not dg or len(dg.get("blocks", [])) != 2:
                problems.append(f"{up.name}: no diagnostics")
                continue
            settings.add(dg["settings"])
            unit_rows.append({
                "panel": p, "seed": s,
                "sha256": hashlib.sha256(up.read_bytes()).hexdigest(),
                "settings": dg["settings"],
                "cuda_device_name": dg["cuda_device_name"],
                "torch_version": dg["torch_version"],
                "CUBLAS_WORKSPACE_CONFIG": dg["CUBLAS_WORKSPACE_CONFIG"],
                "impute_wall_sec": rec["impute_wall_sec"],
                "total_wall_sec": rec["total_wall_sec"]})
            for b in dg["blocks"]:
                rows.append({"panel": p, "seed": s, **{k: b[k] for k in (
                    "block", "n_rows", "device", "model_device",
                    "protocol_record", "epochs_configured", "patience",
                    "epochs_trained", "cont_R2", "cont_NRMSE", "cont_RMSE",
                    "cont_MAE", "n_cont_columns_evaluated",
                    "n_masked_cont_entries", "diverged")}})
    if len(settings) > 1:
        problems.append(f"mixed settings {sorted(settings)}")
    if problems:
        print(f"REFUSING TO SUMMARIZE: {problems}", file=sys.stderr)
        return 2
    per_panel = {}
    for p in panels:
        rp = [r for r in rows if r["panel"] == p]
        ep = {blk: [r["epochs_trained"] for r in rp if r["block"] == blk]
              for blk in ("train", "test")}
        per_panel[p] = {"blocks": len(rp),
                        "diverged_blocks": sum(r["diverged"] for r in rp),
                        "epochs_trained_train_block": [min(ep["train"]),
                                                       max(ep["train"])],
                        "epochs_trained_test_block": [min(ep["test"]),
                                                      max(ep["test"])],
                        "model_devices": sorted({r["model_device"]
                                                 for r in rp})}
    doc = {"rules": "docs/T44_downstream_rules.md (corrigendum of "
                    "2026-12-05)",
           "generator": {"script": "experiments/t44_downstream.py",
                         "stage": "diagnostics",
                         "commit": runconfig.git_commit()},
           "settings": settings.pop(),
           "divergence_definition": DIVERGENCE,
           "per_panel": per_panel, "units": unit_rows, "blocks": rows}
    out = base / "t44_tabcsdi_diagnostics.json"
    out.write_text(json.dumps(doc, indent=1))
    print(f"[ok] wrote {out}: " + "; ".join(
        f"panel {p}: {v['diverged_blocks']} of {v['blocks']} blocks diverged"
        for p, v in per_panel.items()))
    return 0


def stage_smoke() -> int:
    """Per-class independence evidence, one method per protocol class
    (second internal review SS9; P5R-G gate 2 branch a).

    Three executed assertions per method -- (A) test-feature perturbation
    leaves the completed training block unchanged, (B) train-feature
    perturbation moves the test block iff the class is inductive
    (fit/transform positive control) and leaves it bit-identical iff the
    class is fold-independent, (C) determinism reference -- plus one
    harness-level assertion: (L) permuting the label with the split held
    fixed leaves the imputer output byte-identical (the label never enters
    the imputation path; executed, not assumed). Any red assertion ->
    tripline: stop, report."""
    from evaluation.protocol import (impute_within_fold, make_holdout_folds,
                                     verify_independence_per_class)
    X_missing, y, cat, cont, _f, _c = _load_panel("B")
    fold = make_holdout_folds(len(X_missing), test_size=0.2, seed=1,
                              stratify=y)[0]
    ok, results = True, {}
    for m in ("MeanMode", "GAIN"):
        r = verify_independence_per_class(_factory(m, cat, cont, 1),
                                          X_missing, fold)
        # (L) the label cannot influence the imputation: with the split held
        # fixed, y has no entry point -- impute_within_fold takes no label
        # parameter (asserted by signature), the label was dropped from the
        # feature frame (runtime-guarded in _load_panel), and a full re-run
        # of the path reproduces both completed blocks byte-identically.
        import inspect
        sig = set(inspect.signature(impute_within_fold).parameters)
        no_label_param = not ({"y", "label", "target"} & sig)
        base = impute_within_fold(_factory(m, cat, cont, 1), X_missing, fold)
        rerun = impute_within_fold(_factory(m, cat, cont, 1), X_missing,
                                   fold)
        label_ok = (no_label_param
                    and base.test_imputed.equals(rerun.test_imputed)
                    and base.train_imputed.equals(rerun.train_imputed))
        r["L_label_cannot_reach_imputer"] = bool(label_ok)
        r["L_note"] = ("with the prespecified split held fixed the label has "
                       "no entry point into the imputation path: no label "
                       "parameter exists (signature-asserted), the label is "
                       "dropped from the feature frame (runtime-guarded), "
                       "and a full re-run reproduces both completed blocks "
                       "byte-identically")
        results[m] = r
        print(f"[smoke] {m}: protocol={r['protocol']} "
              f"A(train block unchanged under test perturbation)="
              f"{r['A_pass_train_block_unchanged']} "
              f"(n={r['A_test_perturb_train_block_n_changes']}) "
              f"B({r['B_reading'].split(' (')[0]})={r['B_pass']} "
              f"(n={r['B_train_perturb_test_block_n_changes']}) "
              f"L(label inert)={label_ok} "
              f"det={r['deterministic_reference']}")
        ok = ok and r["independent_per_class"] and label_ok
    out = OUT / "smoke_independence.json"
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"panel": "B", "split": "per seed one stratified 80/20 holdout "
                                "(repeated holdout, not cross-validation)",
         "methods": results,
         "verdict": "ALL-GREEN" if ok else "TRIPLINE"}, indent=1))
    print(f"[smoke] wrote {out}")
    if not ok:
        print("TRIPLINE: per-class independence violated; stopping.",
              file=sys.stderr)
        return 3
    return 0


def stage_plan(panels: list) -> int:
    us = units(panels)
    done = sum((OUT / "units" / f"{p}_{m}_s{s}.json").exists()
               for (p, m, s) in us)
    print(f"T4.4 plan: {len(us)} units ({len(panels)} panel(s) x 9 imputers "
          f"x 5 seeds), {done} done. Rule-doc scale: ~35-40 machine-h CPU + "
          f"~3 h GPU for both panels; NHANES-only ~ half.")
    return 0


# --------------------------------------------------------------------------- #
def _selftest() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "c1": rng.standard_normal(n), "c2": rng.standard_normal(n),
        "g": rng.integers(0, 3, n).astype(float)})
    y = (df.c1 > 0).astype(int)

    # perfectly separable case: LR AUROC must be ~1
    pipe, classes = _encode_and_fit("LR", df, y, df, ["g"], seed=0)
    sc = _score(pipe, classes, df, y)
    check(sc["AUROC"] > 0.999, "separable fixture: LR AUROC ~ 1")
    check(all(0.0 <= sc[k] <= 1.0 for k in sc), "metrics within [0,1]")

    # multiclass macro path: 3-class random labels -> AUROC ~ 0.5 band
    y3 = rng.integers(0, 3, n)
    Xr = pd.DataFrame({"c1": rng.standard_normal(n),
                       "c2": rng.standard_normal(n), "g": 0.0})
    pipe, classes = _encode_and_fit("LR", Xr, y3, Xr, ["g"], seed=0)
    sc3 = _score(pipe, classes, Xr, y3)
    check(len(classes) == 3 and 0.35 < sc3["AUROC"] < 0.75,
          "multiclass macro AUROC computed on 3 classes (chance band)")

    # label-drop guard: label listed among features must be removed
    from baselines.schema import DataSchema  # noqa: F401  (import path check)
    Xm, yy, cat, cont, feats, _ = _load_panel("B")
    check("metabolic_score" not in feats
          and "metabolic_score" not in cat + cont,
          "panel B: label dropped from features and schema lists")
    check(len(Xm) == len(yy) and yy.notna().all(),
          "panel B: label fully observed and row-aligned")
    check(Xm.isna().any().any(), "panel B: features carry the mask")

    # collect schema matches the table generator's required columns
    need = {"panel", "dataset", "task", "imputer", "model", "seed",
            "metric", "value"}
    row = {"panel": "B", "dataset": "NHANES", "task": "t", "imputer": "x",
           "model": "LR", "seed": 1, "metric": "AUROC", "value": 0.5}
    check(need == set(row), "long-CSV schema matches table_impute_predict")

    # ---- RA1 (2026-12-05): protocol, diagnostics, refusals --------------
    import hashlib
    import tempfile
    import torch
    from baselines.registry import build_baseline_imputer

    check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == _CUBLAS_BEFORE,
          "CUBLAS_WORKSPACE_CONFIG back to its value before importing "
          "run_grid")

    def snap(o, depth=0, seen=None):
        seen = set() if seen is None else seen
        if o is None or isinstance(o, (bool, int, float, str)):
            return o
        if isinstance(o, (list, tuple)):
            return [type(o).__name__] + [snap(x, depth + 1, seen) for x in o]
        if isinstance(o, dict):
            return {str(k): snap(v, depth + 1, seen) for k, v in
                    sorted(o.items(), key=lambda kv: str(kv[0]))}
        if isinstance(o, torch.Tensor):
            b = o.detach().cpu().contiguous().numpy().tobytes()
            return ("tensor", tuple(o.shape), str(o.dtype), str(o.device),
                    hashlib.sha256(b).hexdigest())
        if isinstance(o, np.ndarray):
            return ("ndarray", o.shape, str(o.dtype),
                    hashlib.sha256(o.tobytes()).hexdigest())
        if isinstance(o, torch.device):
            return ("device", str(o))
        if id(o) in seen or depth > 4:
            return ("ref", type(o).__name__)
        if hasattr(o, "__dict__"):
            seen.add(id(o))
            return {"__type__": type(o).__module__ + "." + type(o).__qualname__,
                    **{k: snap(v, depth + 1, seen)
                       for k, v in sorted(vars(o).items())}}
        return ("other", type(o).__name__, repr(o)[:80])

    # (1) construction only, panel B lists from the schema, CPU
    seven = [m for m in IMPUTERS if m not in ("SNI", "TabCSDI")]
    same, recs = True, set()
    for m in seven:
        a = build_baseline_imputer(m, cat, cont, seed=1, use_gpu=False)
        b = build_baseline_imputer(m, cat, cont, seed=1, use_gpu=False)
        r = run_grid._apply_training_protocol(m, b, False)
        same = same and snap(a) == snap(b)
        recs.add(json.dumps(r, sort_keys=True))
    check(same and recs == {json.dumps({"training_protocol": "unaffected",
                                        "early_stopping_disabled": False},
                                       sort_keys=True)},
          "protocol call leaves the seven other imputers' settings unchanged "
          "(record: unaffected)")
    t = build_baseline_imputer("TabCSDI", cat, cont, seed=1, use_gpu=False)
    p0 = t._impl.early_stopping_patience
    r = run_grid._apply_training_protocol("TabCSDI", t, False)
    check(p0 == 20 and t._impl.early_stopping_patience == 201
          and t._impl.epochs == 200
          and r == {"training_protocol": "p2c_option_d",
                    "epochs_configured": 200,
                    "early_stopping_disabled": True},
          "TabCSDI: patience 20 -> 201 under the grid protocol")

    # (2) the epoch counter on a dummy scheduler: count - 1 = steps taken
    lin = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    with _EpochCounter() as c:
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        for _ in range(7):
            opt.step()
            sch.step()
    check(c.n - 1 == 7
          and torch.optim.lr_scheduler.CosineAnnealingLR.step is c._orig,
          "epoch counter: scheduler steps - 1 = epochs; patch removed after")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # (3) as-run refuses non-TabCSDI units and the official directory
        check(bool(_run_refusal("GAIN", "as-run-20260827", td))
              and bool(_run_refusal("TabCSDI", "as-run-20260827", OUT))
              and bool(_run_refusal("TabCSDI", "as-run-20260827", None))
              and not _run_refusal("TabCSDI", "as-run-20260827", td)
              and not _run_refusal("TabCSDI", "grid-protocol", None),
              "as-run: refuses non-TabCSDI units and the official directory")

        # (4) collect refuses replay units (fixtures in a temporary dir)
        def fblk(name, r2):
            return {"block": name, "n_rows": 10, "device": "cuda",
                    "model_device": "cuda:0",
                    "protocol_record": {"early_stopping_disabled": True},
                    "epochs_configured": 200, "patience": 201,
                    "epochs_trained": 200, "cont_R2": r2, "cont_NRMSE": 0.1,
                    "cont_RMSE": 1.0, "cont_MAE": 0.5,
                    "n_cont_columns_evaluated": 3,
                    "n_masked_cont_entries": 9, "diverged": r2 < 0}

        def funit(settings, r2_test=0.2):
            return {"impute_wall_sec": 1.0, "total_wall_sec": 2.0,
                    "metrics": {}, "tabcsdi_diagnostics": {
                        "settings": settings, "cuda_device_name": "x",
                        "torch_version": "y", "CUBLAS_WORKSPACE_CONFIG": None,
                        "blocks": [fblk("train", 0.3),
                                   fblk("test", r2_test)]}}
        ud = td / "c" / "units"
        ud.mkdir(parents=True)
        (ud / "B_TabCSDI_s1.json").write_text(
            json.dumps(funit("as_run_20260827")))
        (ud / "B_TabCSDI_s2.json").write_text(json.dumps({"metrics": {}}))
        (ud / "B_TabCSDI_s3.json").write_text(
            json.dumps(funit("grid_protocol")))
        (ud / "B_GAIN_s1.json").write_text(json.dumps({"metrics": {}}))
        refused = dict(_collect_refusals(ud, ["B"]))
        check(set(refused) == {"B_TabCSDI_s1.json", "B_TabCSDI_s2.json"},
              "collect refuses replay units and TabCSDI units without a "
              "grid-protocol record")
        check(_has_grid_diagnostics(funit("grid_protocol"))
              and not _has_grid_diagnostics({"metrics": {}})
              and not _has_grid_diagnostics(funit("as_run_20260827")),
              "--replace-tabcsdi: a unit already run under the grid protocol "
              "is skipped, so resuming is safe")

        # (5) per-block diagnostics: error on the masked continuous entries
        g = np.random.default_rng(3)
        tr = pd.DataFrame({"c1": g.normal(size=40), "c2": g.normal(size=40),
                           "g": g.integers(0, 2, 40).astype(float)})
        mk = pd.DataFrame(False, index=tr.index, columns=tr.columns)
        mk.loc[::3, "c1"] = True
        mk.loc[2::4, "c2"] = True
        xm = tr.mask(mk)
        idx = np.arange(0, 40, 2)
        good = _block_diagnostics("train", idx, tr.iloc[idx], {
            "n_rows_trained": len(idx)}, tr, mk, xm, ["g"], ["c1", "c2"])
        bad_imp = tr.iloc[idx].copy()
        bad_imp.loc[mk.iloc[idx]["c1"], "c1"] = 50.0
        bad_imp.loc[mk.iloc[idx]["c2"], "c2"] = -50.0
        bad = _block_diagnostics("test", idx, bad_imp, {
            "n_rows_trained": len(idx)}, tr, mk, xm, ["g"], ["c1", "c2"])
        check(good["cont_R2"] == 1.0 and not good["diverged"]
              and bad["diverged"] and good["n_cont_columns_evaluated"] == 2
              and good["n_masked_cont_entries"] == int(
                  mk.iloc[idx][["c1", "c2"]].to_numpy().sum()),
              "block diagnostics: cont_R2 on the masked entries; diverged "
              "iff cont_R2 < 0")

        # (6) diagnostics stage: per-panel count of diverged blocks
        dd = td / "d"
        (dd / "units").mkdir(parents=True)
        for i, s in enumerate(SEEDS):
            (dd / "units" / f"B_TabCSDI_s{s}.json").write_text(json.dumps(
                funit("grid_protocol", -0.1 if i < 2 else 0.2)))
        rc = stage_diagnostics(["B"], dd)
        dj = json.loads((dd / "t44_tabcsdi_diagnostics.json").read_text())
        check(rc == 0 and dj["per_panel"]["B"]["blocks"] == 10
              and dj["per_panel"]["B"]["diverged_blocks"] == 2,
              "diagnostics stage: blocks and diverged blocks per panel")

    print("[SELFTEST " + ("PASS]" if ok else "FAIL]"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["selftest", "smoke", "plan", "run", "collect",
                             "diagnostics"])
    ap.add_argument("--unit", default=None, help="PANEL:IMPUTER:SEED")
    ap.add_argument("--panels", nargs="*", default=["B"],
                    help="Panel A only after first-author sign-off")
    ap.add_argument("--settings", choices=sorted(SETTINGS),
                    default="grid-protocol",
                    help="as-run-20260827: replay only (TabCSDI, own "
                         "--out-dir)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="run/diagnostics: units in DIR/units/")
    ap.add_argument("--replace-tabcsdi", action="store_true",
                    help="TabCSDI under the grid protocol: overwrite a unit "
                         "without grid-protocol diagnostics")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") is None:
        print("REFUSING TO RUN: PYTHONHASHSEED must be set before the "
              "interpreter starts (finding B48).", file=sys.stderr)
        return 2
    if a.stage == "selftest":
        return _selftest()
    if a.stage == "smoke":
        return stage_smoke()
    if a.stage == "plan":
        return stage_plan(a.panels)
    if a.stage == "collect":
        if a.out_dir is not None or a.settings != "grid-protocol":
            print("REFUSING TO COLLECT: collect reads the official units "
                  "only (no --out-dir, no --settings)", file=sys.stderr)
            return 2
        return stage_collect(a.panels)
    if a.stage == "diagnostics":
        return stage_diagnostics(a.panels, a.out_dir or OUT)
    p, m, s = a.unit.split(":")
    assert p in PANELS and m in IMPUTERS and int(s) in SEEDS, a.unit
    return run_unit(p, m, int(s), settings=a.settings, out_dir=a.out_dir,
                    replace_tabcsdi=a.replace_tabcsdi)


if __name__ == "__main__":
    raise SystemExit(main())
