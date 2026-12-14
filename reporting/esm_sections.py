"""W4 -- the ESM's deterministic sections, generated from the config truth.

Four fragments, all `\\input`-able, none hand-written:

  tab_sm_datasets.tex       Table S1 from configs/datasets.yaml
  tab_hparams.tex           hyperparameters as executed: the defaults of the
                            SNI configuration class and of the baseline
                            registry, built the way experiments/run_grid.py
                            builds them, plus the fields that script sets
                            after construction (configs/methods.yaml is
                            compared with, not read for values; checked by
                            reporting/check_hparams.py)
  sec_missingness_spec.tex  S3.2 mechanism specification from
                            configs/missingness.yaml -- drivers, coefficients
                            and the per-block rationales verbatim; an MNAR
                            column without an entry of its own shows the
                            coefficients drawn for the frozen grid masks
                            (their *_meta.json), and no table shows a
                            downstream target (configs/datasets.yaml), which
                            no imputer sees
  tab_runtime_frame.tex     S6 runtime table FRAME: per-method device (from
                            scheduling.yaml, B2's fix) and thread policy now,
                            timing cells emitted as [[GRID]] until the grid
                            lands. No provisional numbers, ever.

    PYTHONHASHSEED=2025 python reporting/esm_sections.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                    # noqa: E402
from reporting.latex import (display_name, TableStyle, dataframe_to_tex,      # noqa: E402
                             code_cell, escape_cell, write_tex)

OUT = CODE_ROOT / "reporting" / "out"
_PROV = {"code_SNI commit": runconfig.git_commit()}


def _cfg(name: str) -> dict:
    return yaml.safe_load((CODE_ROOT / "configs" / f"{name}.yaml").read_text())


# --------------------------------------------------------------------------- #
def gen_datasets() -> Path:
    ds_cfg = _cfg("datasets")["datasets"]
    rows = []
    for name, blk in ds_cfg.items():
        cols = blk.get("columns", {})
        roles = {c: v.get("role") for c, v in cols.items()}
        feats = [c for c, r in roles.items() if r in ("imputable", "always_observed")]
        cats = [c for c in feats if cols[c].get("type") == "categorical"]
        drivers = blk.get("always_observed", [])
        rows.append({
            "Dataset": name,
            "n": blk["n_rows"],
            "d": len(feats),
            "imp": blk["n_imputable"],
            "catcont": f"{len(cats)}/{len(feats) - len(cats)}",
            "drivers": str(len(drivers)),
            "target": code_cell(blk.get("downstream_target", "---")),
            "cov": f"{100 * float(blk['evaluation_coverage']):.0f}\\%",
        })
    body = pd.DataFrame(rows)
    style = TableStyle(environment="table", notes=(
        r"\textit{Notes:} $d$ counts model features; the identifier and the "
        r"downstream target are never visible to any imputer. Always-observed "
        r"features are the MAR drivers (Sect.~\ref{sec:esm-mechanism}) and are "
        r"excluded from evaluation coverage. Table construction and per-column "
        r"roles are specified in \texttt{configs/datasets.yaml}, from which this "
        r"table is generated.",))
    tex = dataframe_to_tex(
        body,
        caption=(r"Benchmark datasets: size, feature counts, MAR drivers, "
                 r"downstream target and evaluation coverage."),
        label="tab:sm_datasets",
        header=["Dataset", "$n$", "$d$", "imputable", "cat/cont",
                "drivers", "downstream target", "eval.\\ cov."],
        style=style, escape_data=False)
    out = write_tex(OUT / "tab_sm_datasets.tex", tex, provenance={
        **_PROV, "generator": "reporting/esm_sections.py --datasets",
        "input": "configs/datasets.yaml"})

    # Main-text variant: the full table overflows a two-column measure
    # (P4-C revision 3), so the main text gets a spanning table* with merged
    # columns; drivers and coverage move into the note. Same source, same
    # generator, no hand-edited numbers.
    main = body[["Dataset", "n"]].copy()
    main["dimp"] = body.apply(lambda r: rf"{r['d']} ({r['imp']})", axis=1)
    main["catcont"] = body["catcont"]
    main["target"] = body["target"]
    cov = "; ".join(rf"{r.Dataset} {r.cov}" for r in body.itertuples())
    main_style = TableStyle(environment="table*", notes=(
        r"\textit{Notes:} $d$ counts model features (imputable in parentheses); "
        r"the identifier and the downstream target are never visible to any "
        r"imputer. Always-observed features serve as MAR drivers "
        r"(Online Resource~1, ``Missingness mechanism specification'') "
        r"and are excluded from evaluation; "
        r"the resulting evaluation coverage is " + cov + r". Generated from "
        r"\texttt{configs/datasets.yaml}.",))
    main_tex = dataframe_to_tex(
        main,
        caption=r"Benchmark datasets: size, feature counts and downstream target.",
        label="tab:datasets_main",
        header=["Dataset", "$n$", "$d$ (imp.)", "cat/cont",
                "downstream target"],
        style=main_style, escape_data=False)
    write_tex(OUT / "tab_datasets_main.tex", main_tex, provenance={
        **_PROV, "generator": "reporting/esm_sections.py --datasets (main variant)",
        "input": "configs/datasets.yaml"})
    return out


# --------------------------------------------------------------------------- #
_SNI_GROUPS = [
    ("EM outer loop", ["max_iters", "alpha0", "gamma", "tol", "use_stat_refine",
                       "mask_fraction"]),
    ("CPFA architecture", ["emb_dim", "num_heads", "hidden_dims"]),
    ("Optimization", ["lr", "epochs", "batch_size", "weight_decay"]),
    ("Prior strength", ["lambda_mode", "lambda_fixed_value"]),
]

#: The settings each baseline row shows, in this order. The values are read
#: from the objects built the way the grid built them, never from
#: configs/methods.yaml. None: the settings the implementation reads.
_BASELINE_SHOWN = {
    "MeanMode": [],
    "KNN": ["k"],
    "MICE": None,
    "MissForest": ["max_iter", "n_estimators", "n_jobs", "verbose"],
    "GAIN": ["iterations", "batch_size", "hint_rate", "alpha", "learning_rate",
             "hidden_dim", "use_gpu"],
    "MIWAE": ["batch_size", "epochs", "lr", "latent_dim", "num_iw_samples",
              "use_gpu"],
    "HyperImpute": ["timeout", "optimizer"],
    "TabCSDI": ["diffusion_steps", "n_samples", "d_model", "n_heads", "n_layers",
                "epochs", "batch_size", "lr", "use_gpu"],
}
#: configs/methods.yaml is no longer the source of either table. The tables may
#: differ from it only in these two executed values (configured, executed) ...
_CONFIG_DIFFERS = {("HyperImpute", "timeout"): (1800, 600),
                   ("MissForest", "n_jobs"): (1, -1)}
#: ... and in this configured key, which no registry object has.
_CONFIG_ONLY = {("HyperImpute", "use_gpu")}


#: The MICE row lists the settings the implementation reads, at the values it
#: runs with; the configuration carries three more keys that the
#: implementation accepts and ignores (P9-D step 3.2, Appendix B4 as ruled).
_MICE_IGNORED = ("use_probabilistic_sampling", "add_noise_to_continuous",
                 "noise_level")
_MICE_NOTE = (
    r"\textit{Notes:} For MICE the row lists the settings that the "
    r"implementation reads; \codeid{donors}, \codeid{matchtype} and "
    r"\codeid{ridge} are the implementation's defaults and are not set in "
    r"the configuration file. The configuration file carries three further "
    r"keys for this method (\codeid{use\_probabilistic\_sampling}, "
    r"\codeid{add\_noise\_to\_continuous}, \codeid{noise\_level}); the "
    r"implementation accepts and ignores them.")


def _hide_cuda() -> None:
    """Building the objects must not touch a GPU (TabCSDI's constructor asks
    CUDA whether a device is present). CUDA is hidden before torch initializes
    it, and that is checked, as experiments/run_grid.py does for its CPU
    queue."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if torch.cuda.device_count() != 0:
        raise RuntimeError("CUDA is still visible after it was hidden")


def _protocol_fields(method: str) -> dict:
    """The fields experiments/run_grid.py sets after construction
    (_apply_training_protocol), from configs/training_protocol.yaml: the
    epochs, and a patience one above them so that the patience rule cannot
    fire."""
    proto = _cfg("training_protocol")["protocol"]
    if not proto.get("disable_early_stopping"):
        return {}
    ep = proto["epochs"].get(method)
    return ({} if ep is None
            else {"epochs": int(ep), "early_stopping_patience": int(ep) + 1})


def _grid_use_gpu(method: str) -> bool:
    """The device flag the grid passed at construction
    (configs/scheduling.yaml method_placement)."""
    return _cfg("scheduling")["method_placement"][method] == "gpu"


def _grid_baseline(name: str):
    """A baseline built as experiments/run_grid.py builds it: through the
    registry with only the seed and the device, then the fields the run
    script sets on the implementation. Nothing is fitted."""
    from baselines.registry import build_baseline_imputer
    w = build_baseline_imputer(name, categorical_vars=[], continuous_vars=["x"],
                               seed=0, use_gpu=_grid_use_gpu(name))
    for k, v in _protocol_fields(name).items():
        setattr(w._impl, k, v)
    return w


def _sni_executed() -> dict:
    """The SNI table's values: the configuration class as the grid constructs
    it, then the fields the run script sets after construction."""
    from dataclasses import asdict
    from sni.imputer import SNIConfig
    cfg = SNIConfig(seed=0, use_gpu=_grid_use_gpu("SNI"))
    for k, v in _protocol_fields("SNI").items():
        setattr(cfg, k, v)
    return {k: (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(cfg).items()}


def _baseline_executed(name: str) -> dict:
    """One baseline row's values, read from the implementation object, except
    use_gpu: that is the device the grid requested (the registry object's
    field), because the implementation's own flag also depends on whether the
    machine that builds the table has CUDA. Refuses if the registry object
    and the implementation hold different values for a shown setting."""
    w = _grid_baseline(name)
    proto = _protocol_fields(name)
    out = {}
    for k in _BASELINE_SHOWN[name]:
        if k == "use_gpu":
            out[k] = w.use_gpu
            continue
        out[k] = getattr(w._impl, k)
        if k not in proto and hasattr(w, k) and getattr(w, k) != out[k]:
            raise RuntimeError(f"{name}: {k} is {getattr(w, k)!r} on the "
                               f"registry object, {out[k]!r} on the "
                               f"implementation")
    return out


def _mice_effective(cfg: dict) -> dict:
    """The settings the MICE implementation reads and the values it runs
    with: the imputer is built as the grid built it (no configured value is
    passed) and the values are read back from the implementation object.
    Nothing is fitted. Refuses if the configuration's keys that the
    implementation does not read are not exactly the three the table note
    names."""
    import inspect
    from baselines.MICE_v3 import MICEImputer
    sig = inspect.signature(MICEImputer.__init__).parameters
    names = [p for p, v in sig.items()
             if p not in ("self", "categorical_vars", "continuous_vars",
                          "seed") and v.kind is not v.VAR_KEYWORD]
    ignored = sorted(set(cfg) - set(names))
    if ignored != sorted(_MICE_IGNORED) or not all(
            escape_cell(k) in _MICE_NOTE for k in ignored):
        raise RuntimeError(f"MICE: configured keys the implementation does "
                           f"not read are {ignored}, the note names "
                           f"{sorted(_MICE_IGNORED)}")
    imp = _grid_baseline("MICE")._impl
    return {k: getattr(imp, k) for k in names}


def _refuse_config_drift(m: dict, sni: dict, rows: dict) -> None:
    """The tables may differ from configs/methods.yaml only where
    _CONFIG_DIFFERS and _CONFIG_ONLY say, and each listed difference must
    still occur. A value counts as the same only with the same type, so that
    it prints the same."""
    def same(a, b):
        return type(a) is type(b) and a == b
    bad = [f"SNI {k}: configured {m['sni'][k]!r}, executed {sni[k]!r}"
           for _g, keys in _SNI_GROUPS for k in keys
           if not same(m["sni"][k], sni[k])]
    if list(rows) != list(m["baselines"]):
        bad.append(f"baseline order {list(rows)}, configured "
                   f"{list(m['baselines'])}")
    differs, only = set(), set()
    for name, shown in rows.items():
        conf = {k: v for k, v in m["baselines"][name].items()
                if not k.startswith("_")
                and not (name == "MICE" and k in _MICE_IGNORED)}
        for k, want in conf.items():
            if k not in shown:
                if (name, k) in _CONFIG_ONLY:
                    only.add((name, k))
                else:
                    bad.append(f"{name} {k}: configured, not shown")
            elif (name, k) in _CONFIG_DIFFERS:
                differs.add((name, k))
                old, new = _CONFIG_DIFFERS[(name, k)]
                if not (same(want, old) and same(shown[k], new)):
                    bad.append(f"{name} {k}: configured {want!r}, executed "
                               f"{shown[k]!r}, listed as {old!r} -> {new!r}")
            elif not same(want, shown[k]):
                bad.append(f"{name} {k}: configured {want!r}, executed "
                           f"{shown[k]!r}")
        extra = sorted(set(shown) - set(conf))
        if extra and name != "MICE":   # MICE: the implementation's defaults
            bad.append(f"{name}: shown, not configured: {extra}")
    if differs != set(_CONFIG_DIFFERS) or only != _CONFIG_ONLY:
        bad.append(f"listed differences that no longer occur: "
                   f"{sorted(set(_CONFIG_DIFFERS) - differs)}, "
                   f"{sorted(_CONFIG_ONLY - only)}")
    if bad:
        raise RuntimeError("hyperparameter tables against "
                           "configs/methods.yaml: " + "; ".join(bad))


def _power_of_ten(v) -> str:
    """A value read from the implementation, for a reader: a float that
    Python writes in e-notation (ridge 1e-05) is set as a power of ten, the
    way the manuscript sets one, and the result is checked to be the same
    number; any other value goes through escape_cell unchanged."""
    from decimal import Decimal
    s = repr(v)
    if not (isinstance(v, float) and "e" in s):
        return escape_cell(v)
    d = Decimal(s).normalize()
    e = d.adjusted()
    m = d.scaleb(-e)
    if float(m.scaleb(e)) != v:
        raise RuntimeError(f"{v!r} does not print back as {m}e{e}")
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"


def gen_hparams() -> Path:
    _hide_cuda()
    m = _cfg("methods")
    sni = _sni_executed()
    shown, brows = {}, []
    for name, keys in _BASELINE_SHOWN.items():
        if keys is None:
            vals, cell = _mice_effective(
                {k: v for k, v in m["baselines"][name].items()
                 if not k.startswith("_")}), _power_of_ten
        else:
            vals, cell = _baseline_executed(name), escape_cell
        shown[name] = vals
        ptxt = ", ".join(f"{escape_cell(k)}={cell(v)}"
                         for k, v in vals.items()) or "---"
        brows.append({"Method": display_name(name), "Hyperparameters": ptxt})
    _refuse_config_drift(m, sni, shown)

    rows, rules = [], []
    for group, keys in _SNI_GROUPS:
        rows.append({"Parameter": rf"\textit{{{group}}}", "Value": ""})
        for k in keys:
            rows.append({"Parameter": rf"\texttt{{{escape_cell(k)}}}",
                         "Value": escape_cell(sni[k])})
        rules.append(len(rows) - 1)
    sni_tex = dataframe_to_tex(
        pd.DataFrame(rows),
        caption=(r"SNI configuration as executed in the benchmark grid and "
                 r"the axis experiments."),
        label="tab:hparams_sni",
        column_format="ll",
        header=["Parameter", "Value"],
        style=TableStyle(environment="table"),
        escape_data=False,
        midrule_after=rules[:-1])

    base_tex = dataframe_to_tex(
        pd.DataFrame(brows),
        caption=r"Baseline hyperparameters as executed.",
        label="tab:hparams_baselines",
        # one text column where there were two (0.55 and 0.25 of the line):
        # the table is no wider than before
        column_format=r"l>{\raggedright\arraybackslash}p{0.80\linewidth}",
        header=["Method", "Hyperparameters"],
        # "Mean/Mode" is one character wider than the key it replaced, and
        # this table had no slack; 4 pt of column padding pays for it, which
        # is cheaper than putting the key back.
        style=TableStyle(environment="table", col_sep_pt=4.0,
                         notes=(_MICE_NOTE,)),
        escape_data=False)
    return write_tex(OUT / "tab_hparams.tex", sni_tex + "\n" + base_tex,
                     provenance={**_PROV,
                                 "generator": "reporting/esm_sections.py --hparams",
                                 "input": ("sni/imputer.py SNIConfig; "
                                           "baselines/registry.py; "
                                           "configs/training_protocol.yaml; "
                                           "configs/scheduling.yaml"),
                                 "compared with": "configs/methods.yaml",
                                 "checked by": "reporting/check_hparams.py"})


# --------------------------------------------------------------------------- #
def _coef_str(c, code: bool = False, depth: int = 0) -> str:
    """Render a specification for a reader, never Python's repr of it.

    The old version handled a top-level dict and let everything else fall
    through to str(): a list of driver names printed as ["gcs", "age_years"]
    with its brackets and quotes, and a per-level dict printed as {0: 0.5,
    1: -0.8} with its braces -- in the Coefficients column, so the leak
    landed on numbers. reporting/latex.refuse_repr now refuses both shapes at
    the emission layer; this is what it forces.
    """
    if isinstance(c, dict):
        # Depth-0 keys are driver COLUMN names, so they are code; deeper keys
        # are the driver's levels (0, 1), which are not. Without the split
        # "gcs" printed in roman beside "age\_years" in typewriter, in one
        # cell (eighth-round freeze inspection, ESM p. 6).
        key = code_cell if depth == 0 else escape_cell
        return "; ".join(f"{key(k)}: {_coef_str(v, code, depth + 1)}"
                         for k, v in c.items())
    if isinstance(c, (list, tuple)):
        return ", ".join(_coef_str(v, code, depth) for v in c)
    return code_cell(c) if code else escape_cell(c)


#: the frozen masks the benchmark grid read (experiments/run_grid.py, the
#: --masks default; the run records' inputs.mask_dir)
MASKS = CODE_ROOT / "data" / "masks" / "clinical_v1_shuffled"
GRID = CODE_ROOT / "results" / "P2_main_grid"
_WORDS = {3: "three"}


def _half_up2(x: float) -> str:
    """Two decimals, half up, from the shortest repr of the stored value."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(float(x))).quantize(Decimal("0.01"),
                                                 rounding=ROUND_HALF_UP))


def _cell_num(s: str, mark: str = "") -> str:
    """A printed coefficient as the specification tables set one: a negative
    value in math, so its sign is a minus; mark goes inside the same math."""
    if s.startswith("-"):
        return f"${s}{mark}$"
    return s + (f"${mark}$" if mark else "")


def _drivers(entry) -> set:
    """Column names an entry uses as drivers, in any shape the spec writes."""
    if not isinstance(entry, dict):
        return set()
    out = set()
    for key in ("drivers", "coefficients"):
        v = entry.get(key)
        if isinstance(v, (list, tuple, dict)):
            out |= {str(x) for x in v}
        elif isinstance(v, str):
            out.add(v)
    return out


def _mask_metas(ds: str, mech: str, rates: list, rate_tag) -> list:
    """The frozen mask metadata of one table and mechanism, one per rate,
    checked to be the masks of that table, mechanism, rate and profile."""
    metas = []
    for r in rates:
        meta = json.loads((MASKS / ds / f"{ds}_{mech}_{rate_tag(r)}_meta.json"
                           ).read_text())
        sp = meta["spec"]
        ns = [str(x) for x in meta["rng"]["namespace"]]
        if ((sp["dataset"], sp["mechanism"], sp["profile"]) !=
                (ds, mech, "clinical_v1") or ns[:3] != [ds, mech, str(r)]):
            raise ValueError(f"{ds} {mech} {r}: not that mask's metadata")
        metas.append(meta)
    return metas


def _mnar_rows(ds, spec, metas, rates, feats, tgt, s_max, min_abs):
    """The rows of one MNAR table and whether a drawn coefficient changes
    sign across the rates.

    A column with an entry of its own prints that entry, which must be the
    coefficient every mask used. A column without one prints the
    coefficients drawn for the masks at each rate (coefficient_source
    'auto'), which must lie in [-s_max, s_max] with magnitude at least
    min_abs, differ from the unread default and from each other once
    printed. The downstream target prints in neither form."""
    pcs = [m["per_column_spec"] for m in metas]
    auto = [c for c, e in pcs[0].items()
            if e.get("coefficient_source") == "auto"]
    for p in pcs:
        if [c for c, e in p.items() if e.get("coefficient_source") == "auto"
            ] != auto:
            raise ValueError(f"{ds}: drawn columns differ across rates")
        modes = {e.get("mode") for e in p.values() if e.get("masked")}
        if not modes <= {"logit", "ordinal"}:
            raise ValueError(f"{ds}: MNAR modes {modes}")
    unread = (spec.get("default") or {}).get("coefficient")
    own = spec.get("columns") or {}
    for col, cs in own.items():
        for p in pcs:
            if (p[col].get("coefficient_source") != "config"
                    or p[col].get("coefficient") != cs.get("coefficient")):
                raise ValueError(f"{ds} {col}: the masks did not use its entry")
    rows, sign_change = [], False
    for col in auto:
        if col == tgt:
            continue
        if col not in feats:
            raise ValueError(f"{ds} {col}: not an imputer feature")
        mode = {p[col]["mode"] for p in pcs}
        vals = [float(p[col]["coefficient"]) for p in pcs]
        shown = [_half_up2(v) for v in vals]
        if (len(mode) != 1 or any(not min_abs <= abs(v) <= s_max for v in vals)
                or len(set(shown)) != len(rates)
                or (unread is not None and unread in vals)):
            raise ValueError(f"{ds} {col}: drawn coefficients {vals} ({mode})")
        sign_change = sign_change or len({v > 0 for v in vals}) > 1
        cells = [_cell_num(s) for s in shown[:-1]]
        cells.append(_cell_num(shown[-1], r"^{\dagger}"))
        rows.append({"Column": rf"\texttt{{{escape_cell(col)}}}",
                     "Drivers / mode": escape_cell(mode.pop()),
                     "Coefficients": " / ".join(cells)})
    for col, cs in own.items():
        if col == tgt:
            continue
        if col not in feats:
            raise ValueError(f"{ds} {col}: not an imputer feature")
        rows.append({"Column": rf"\texttt{{{escape_cell(col)}}}",
                     "Drivers / mode": (
                         _coef_str(cs["drivers"], code=True)
                         if "drivers" in cs else _coef_str(cs.get("mode", ""))),
                     "Coefficients": _coef_str(
                         cs.get("coefficients", cs.get("coefficient", "")))})
    return rows, sign_change


def gen_missingness() -> Path:
    """The mechanism specification as the grid executed it.

    MAR and MNAR columns with an entry of their own print it; the MNAR
    default the parser never read is replaced by the coefficients drawn for
    the frozen masks (see _mnar_rows). The downstream target of each table
    is dropped with its mask column when the grid reads the table
    (experiments/run_grid.py, load_case), so it is in no table here; it must
    drive no other column's missingness, or the tables would not describe
    what an imputer saw. The MNAR table of a dataset the grid ran without
    MNAR says so under it."""
    from experiments import run_grid as rg
    from baselines.schema import DataSchema
    mcfg = _cfg("missingness")
    prof = mcfg["profiles"]["clinical_v1"]
    ds_cfg = _cfg("datasets")["datasets"]
    s_max = float(mcfg["defaults"]["mnar"]["strength"])
    min_abs = float(mcfg["defaults"]["mnar"]["min_abs"])
    rates = list(rg.RATES)
    if set(prof["datasets"]) != set(ds_cfg) or len(rates) not in _WORDS:
        raise ValueError("profile tables or grid rates are not the ones "
                         "the text describes")
    methods = list(_cfg("scheduling")["method_placement"])
    grid = rg.cells(list(ds_cfg), methods, True)
    no_mnar = sorted(set(ds_cfg) - {c[1] for c in grid if c[2] == "MNAR"})
    for ds in no_mnar:
        if list(GRID.glob(f"{ds}_MNAR_*")) or not list(GRID.glob(f"{ds}_*")):
            raise ValueError(f"{ds}: the run records contradict the grid")
    pct = [f"{round(r * 100)}" + r"\%" for r in rates]
    word = _WORDS[len(rates)]
    note_drawn = (r"$^{\dagger}$ No entry of its own in the specification "
                  rf"file; the {word} values are the coefficients drawn for "
                  rf"the masks at {', '.join(pct[:-1])} and {pct[-1]} (see "
                  r"the opening of this section).")
    tables, sign_change, targets = [], False, {}
    for ds, blk in prof["datasets"].items():
        tgt = ds_cfg[ds].get("downstream_target")
        schema = DataSchema.from_yaml(CODE_ROOT / "configs" / "datasets.yaml",
                                      ds)
        feats = list(schema.categorical_vars) + list(schema.continuous_vars)
        if not isinstance(tgt, str) or not tgt or tgt in feats:
            raise ValueError(f"{ds}: downstream target {tgt!r}")
        targets[ds] = tgt
        if tgt in blk.get("common", {}).get("always_observed", []):
            raise ValueError(f"{ds}: the target is always observed")
        # every frozen grid mask of the table carries a column for the target
        for mech in rg.MECHANISMS:
            for m in _mask_metas(ds, mech, rates, rg._rate_tag):
                if tgt not in m["columns"]:
                    raise ValueError(f"{ds} {mech}: the mask holds no "
                                     f"target column")
        out = [rf"\subsubsection*{{{escape_cell(ds)}}}"]
        ao = blk.get("common", {}).get("always_observed", [])
        out.append(r"Always observed (drivers): "
                   + ", ".join(rf"\texttt{{{escape_cell(c)}}}" for c in ao)
                   + r".\par")
        for mech in ("MCAR", "MAR", "MNAR"):
            mblk = blk.get(mech)
            if not mblk:
                continue
            out.append(rf"\paragraph{{{mech}}}")
            rat = " ".join(str(mblk.get("rationale", "")).split())
            out.append(escape_cell(rat) + r"\par")
            spec = mblk.get("mar") if mech == "MAR" else mblk.get("mnar")
            if not spec:
                continue
            # the target drives nothing, checked before any row is dropped
            for entry in [spec.get("default")] + list(
                    (spec.get("columns") or {}).values()):
                if tgt in _drivers(entry):
                    raise ValueError(f"{ds} {mech}: the downstream target "
                                     f"drives another column's missingness")
            notes = ()
            if mech == "MNAR":
                metas = _mask_metas(ds, "MNAR", rates, rg._rate_tag)
                for m in metas:
                    pcs = m["per_column_spec"]
                    if tgt not in m["columns"] or not pcs[tgt].get("masked"):
                        raise ValueError(f"{ds}: the mask holds no target column")
                    if any(tgt in _drivers(e) for c, e in pcs.items()
                           if c != tgt):
                        raise ValueError(f"{ds}: the target drives a column")
                rows, sc = _mnar_rows(ds, spec, metas, rates, feats, tgt,
                                      s_max, min_abs)
                sign_change = sign_change or sc
                notes = (note_drawn,)
                if ds in no_mnar:
                    notes += (rf"The MNAR specification of {escape_cell(ds)} "
                              r"is listed for completeness; the benchmark "
                              r"grid contains no MNAR run on "
                              rf"{escape_cell(ds)}.",)
            else:
                rows = []
                default = spec.get("default", {})
                if default:
                    rows.append({"Column": r"\textit{default}",
                                 "Drivers / mode": (
                                     _coef_str(default["drivers"], code=True)
                                     if "drivers" in default
                                     else _coef_str(default.get("mode", ""))),
                                 "Coefficients": _coef_str(
                                     default.get("coefficients",
                                                 default.get("coefficient", "")))})
                for col, cs in (spec.get("columns") or {}).items():
                    if col == tgt:
                        continue
                    if col not in feats:
                        raise ValueError(f"{ds} {col}: not an imputer feature")
                    rows.append({"Column": rf"\texttt{{{escape_cell(col)}}}",
                                 "Drivers / mode": (
                                     _coef_str(cs["drivers"], code=True)
                                     if "drivers" in cs
                                     else _coef_str(cs.get("mode", ""))),
                                 "Coefficients": _coef_str(
                                     cs.get("coefficients", cs.get("coefficient", "")))})
            if any(rf"\texttt{{{escape_cell(tgt)}}}" == r["Column"] for r in rows):
                raise ValueError(f"{ds} {mech}: the target is printed")
            out.append(dataframe_to_tex(
                pd.DataFrame(rows),
                caption=rf"{escape_cell(ds)} {mech} specification.",
                label=f"tab:mech_{ds}_{mech}".lower(),
                column_format=(r"l>{\raggedright\arraybackslash}p{0.35\linewidth}"
                               r">{\raggedright\arraybackslash}p{0.35\linewidth}"),
                header=["Column", "Drivers / mode", "Coefficients"],
                style=TableStyle(environment="table", col_sep_pt=4.0, notes=notes),
                escape_data=False))
        tables.append(out)
    if no_mnar != ["CDC2022"] or len(targets) != len(ds_cfg):
        raise ValueError(f"tables without MNAR runs {no_mnar}; targets {targets}")
    sign = r", and in some cases a different sign," if sign_change else ""
    lead = (
        r"\paragraph{How to read this section.} The tables print the "
        r"mechanisms as they were executed. Under MAR, every coefficient is "
        r"the one in the specification file. Under MNAR, a column with an "
        r"entry of its own uses that coefficient. A column without one does "
        r"not use the default written in the file, which the parser did not "
        rf"read; it uses a coefficient drawn uniformly between $-{s_max:g}$ "
        rf"and {s_max:g}, with a minimum magnitude of {min_abs:g}, when the "
        r"mask was generated. The draw was made separately for each mask, so "
        r"such a column has a different coefficient" + sign
        + rf" at each of the {word} missingness rates. The tables list the "
        rf"{word} drawn values in the order {', '.join(pct)}, as recorded "
        r"with the frozen masks, and mark them. Each MNAR mechanism is "
        r"monotone in the column's own value, so where a rationale speaks of "
        r"extremes, the simulation implements only the end given by the sign "
        r"of the coefficient. The rationales motivate plausible stress-test "
        r"scenarios. Apart from the NHANES fasting example, which was "
        r"measured in the source data, they are not estimates of the missingness mechanisms "
        r"in these extracts. The MNAR conditions at the three rates are therefore "
        r"distinct stress scenarios, not a rate-only sensitivity analysis. The rationales "
        r"are printed as written in the specification. Where one states a clinical "
        r"process as fact --- that missing values are a documented artifact of the "
        r"instruments, or that an anuric patient has no urine output to measure --- "
        r"it gives the reason the scenario was designed and was not checked in these "
        r"data: an output of zero can be recorded, and the two columns named \codeid{urine\_output\_min} "
        r"measure different quantities (Sect.~\ref{sec:esm-cohorts}). Likewise, the "
        r"MIMIC MAR rationale calls its always-observed drivers admission context, "
        r"but the comorbidity index among them aggregates diagnoses across admissions. "
        r"The eICU MAR rationale says that the Glasgow Coma Scale is recorded for every "
        r"admission; what is complete is the extracted column, in which a component that "
        r"was not recorded counts as 1, its lowest value (Sect.~\ref{sec:esm-cohorts}). "
        r"A low value may therefore come from components that were not recorded rather "
        r"than from a low clinical score, and a complete column does not mean that every "
        r"stay had a complete assessment.\par")
    dropped = (r"The frozen mask files also hold a column for the downstream "
               r"target of every table. That column is dropped together with "
               r"the target when a table is read, so no imputer sees it and no "
               r"score includes it.\par")
    parts = [r"% S3.2 mechanism specification, generated from "
             r"configs/missingness.yaml (profile clinical_v1), the frozen "
             r"MNAR mask metadata and configs/datasets.yaml.", lead, dropped]
    for out in tables:
        parts += out
    return write_tex(OUT / "sec_missingness_spec.tex",
                     "% line-breaking elasticity only; zero semantic change (P5 SS3.6)\n"
                     "{\\emergencystretch=1em\n"
                     + "\n".join(parts) + "\n}\n",
                     provenance={**_PROV,
                                 "generator": "reporting/esm_sections.py --missingness",
                                 "input": ("configs/missingness.yaml profile "
                                           "clinical_v1; data/masks/"
                                           "clinical_v1_shuffled/*/"
                                           "*_{MCAR,MAR,MNAR}_*_meta.json; "
                                           "configs/datasets.yaml; "
                                           "experiments/run_grid.py cells(), "
                                           "checked against "
                                           "results/P2_main_grid")})


# --------------------------------------------------------------------------- #
def _secs(v: float) -> str:
    """Median seconds per run, never printed as a bare rounded zero."""
    return "$<1$" if v < 0.5 else f"{v:,.0f}"


def runtime_rows() -> list[dict]:
    """Device column of the S6 runtime table.

    Reads configs/scheduling.yaml `method_placement` -- the binding source
    under ruling A-2 -- and deliberately nothing from methods.yaml, which
    P3-A ruling 1 stripped of its historical `device:` block precisely so
    this generator cannot print an R0 record as an R1 declaration.
    Asserted in tests/test_adjudications.py.
    """
    placement = _cfg("scheduling")["method_placement"]
    grid = CODE_ROOT / "results" / "P2_main_grid"
    med = {}
    if grid.exists():
        # Same records as the cost table's fit column (registry C-6): the
        # grid's own recorded wall clocks, median per method over all its
        # completed cells.
        from stats.aggregate_grid import load_runs
        runs = load_runs(grid)
        med = runs.groupby("method").runtime_sec.median().to_dict()
    return [{"Method": display_name(m), "Device": dev.upper(),
             "Threads": "2 (pinned, verified)" if dev == "cpu" else "---",
             # A sub-second median rounds to "0", which reads as "took no
             # time" rather than "faster than the reporting precision"
             # (P5R-K SS4.2, page inspection).
             "sec": (_secs(med[m]) if m in med else "[[GRID]]")}
            for m, dev in placement.items()]


def gen_runtime_frame() -> Path:
    rows = runtime_rows()
    style = TableStyle(environment="table", notes=(
        r"\textit{Notes:} devices are declared per method in "
        r"\texttt{configs/scheduling.yaml} and recorded per run; SNI's figures "
        r"are device- and thread-count-specific, so the reproduction "
        r"recipe in this section pins both. Timing cells are filled by the "
        r"reporting pipeline from the grid's recorded wall clocks; this frame "
        r"carries no provisional numbers.",))
    tex = dataframe_to_tex(
        pd.DataFrame(rows),
        caption=r"Execution environment and median per-run wall clock.",
        label="tab:runtime",
        header=["Method", "Device", "BLAS threads", r"median s/run (grid)"],
        style=style, escape_data=False)
    # The head note names every file read: runtime_rows reads the grid's records when they are on disk.
    grid = CODE_ROOT / "results" / "P2_main_grid"
    return write_tex(OUT / "tab_runtime_frame.tex", tex, provenance={
        **_PROV, "generator": "reporting/esm_sections.py --runtime",
        "input": "configs/scheduling.yaml" + (
            "; results/P2_main_grid/*/metrics_summary.json (runtime_sec, read through "
            "stats.aggregate_grid.load_runs)" if grid.exists() else "")})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--datasets", action="store_true")
    ap.add_argument("--hparams", action="store_true")
    ap.add_argument("--missingness", action="store_true")
    ap.add_argument("--runtime", action="store_true")
    a = ap.parse_args()
    todo = []
    if a.all or a.datasets:
        todo.append(gen_datasets)
    if a.all or a.hparams:
        todo.append(gen_hparams)
    if a.all or a.missingness:
        todo.append(gen_missingness)
    if a.all or a.runtime:
        todo.append(gen_runtime_frame)
    if not todo:
        ap.error("nothing to do; pass --all or a section flag")
    for fn in todo:
        print(f"[OK] wrote {fn()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
