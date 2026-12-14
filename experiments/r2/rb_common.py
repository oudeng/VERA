"""P9-B (R2 readouts, part two): the MICE-coef audit object, shared by rb_*.py.

Instruction P9-B (sha256 17defb98...), §4.1-4.2; rulings in
reports/P9_B/CrossCheck_P9B_rulings.md. Import r2common first: it pins the
BLAS threads to 2, and refuses to run unless PYTHONHASHSEED=2025 and python -B.

What lives here:
  * fit_mice(): the registry's MICE (baselines/registry.py:460-498) built as
    the main grid builds it (run_grid.py:256-257: determinism.apply, then only
    seed and use_gpu passed, so max_iter=5, donors=5, matchtype=1, ridge=1e-5),
    fitted through MICEBaseline.fit() so that MICE_v3 records sequence_.
    Warnings are captured with the index of the step being fitted, so a PMM
    fallback (MICE_v3.py:352-358) can be tied to its step.
  * coef_matrix(): §4.2 -- for every target the input leaves partly missing,
    the step with the largest iter; coefficient vector v by step kind (pmm:
    beta_hat without the intercept; ridge: model.coef_; clf: mean over rows of
    |model.coef_|; const: row undefined); s_j = |v_j| x sd_j with sd_j the
    population sd (ddof 0) of column j's observed values in the input table,
    categorical columns in MICE_v3's own integer codes; row-normalized over
    k != f, diagonal 0, uniform 1/(d-1) when the denominator is 0. Rows of
    unvisited or undefined targets are NaN throughout (as MissForest's
    readouts leave the rows they cannot estimate).
    Stops (StopReport, §6.4): a missing key, a step kind outside §4.2's
    table, a target without steps, or a PMM fallback at the step §4.2 takes
    (then the recorded kind/beta_hat is the previous draw's, MICE_v3.py:206-212,
    :420-426; CrossCheck ruler 3 §1).
  * K1 helpers (§3 K1; CrossCheck ruler 3 §6): the base impute() path, the
    call fit() makes (MICE_v3.py:470) plus registry.py:485's fill, and fit()
    itself; bitwise comparison of tables and of recorded sequences.
  * write_scores_tree() / q95_in_child(): ruling 3 (a). The per-feature
    calibration scores are written in scores.json's layout; a separate
    process (rb_q95_rebound.py) rebinds t42_leakage.OBJECTS and calls
    _calib_q95 unchanged.
  * selftest(): constructed tables only; includes K6's four tests (§4.2).
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import collections
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OBJ = "MICE-coef"
KINDS = ("pmm", "ridge", "clf", "const")              # §4.2's table
COMMON_KEYS = ("iter", "col", "other_cols", "iter_seed", "kind")
KIND_KEYS = {"pmm": ("beta_hat",), "ridge": ("model",), "clf": ("model",),
             "const": ("value",)}
FALLBACK_PREFIX = "PMM failed for "                     # MICE_v3.py:354
MAIN_GRID_PARAMS = {"max_iter": 5, "donors": 5, "matchtype": 1, "ridge": 1e-5}
HERE = Path(__file__).resolve().parent
StopReport = rc.StopReport


# --------------------------------------------------------------------------- #
# fitting (§4.1)
# --------------------------------------------------------------------------- #
def build_mice(cat, cont, seed: int):
    """determinism.apply then the registry's MICE, as run_grid.run_cell does
    (run_grid.py:256-257, _build :191-212)."""
    from baselines.registry import build_baseline_imputer
    from common import determinism
    determinism.apply("deterministic", seed=int(seed))
    imp = build_baseline_imputer("MICE", categorical_vars=list(cat),
                                 continuous_vars=list(cont), seed=int(seed),
                                 use_gpu=False)
    got = {k: getattr(imp._impl, k) for k in MAIN_GRID_PARAMS}
    if got != MAIN_GRID_PARAMS or int(imp._impl.seed) != int(seed):
        raise StopReport("5", f"MICE parameters {got} (seed {imp._impl.seed}) "
                              f"differ from §4.1 {MAIN_GRID_PARAMS} (seed {seed})")
    return imp


def _schema(cat, cont):
    from baselines.schema import DataSchema
    return DataSchema(categorical_vars=list(cat), continuous_vars=list(cont))


class _WarnLog:
    """Records each warning with the index of the step being fitted:
    MICE_v3 appends a step to sequence_ after fitting it (:438), so at the
    time of a warning len(sequence_) is that step's index."""

    def __init__(self, impl):
        self.impl, self.events = impl, []

    def __call__(self, message, category, filename, lineno, file=None, line=None):
        seq = getattr(self.impl, "sequence_", None)
        msg = str(message)
        col = None
        if msg.startswith(FALLBACK_PREFIX):
            col = msg[len(FALLBACK_PREFIX):].split(", falling back", 1)[0]
        self.events.append({"step_index": -1 if seq is None else len(seq),
                            "category": category.__name__,
                            "pmm_fallback_col": col})


def fit_mice(missing: pd.DataFrame, cat, cont, seed: int):
    """MICEBaseline.fit(missing, schema) on a fresh instance (its constructor
    reseeds numpy's global state, MICE_v3.py:85). Returns (imp, events)."""
    imp = build_mice(cat, cont, seed)
    log = _WarnLog(imp._impl)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = log
        imp.fit(missing, _schema(cat, cont))
    return imp, log.events


# --------------------------------------------------------------------------- #
# §4.2: one fit -> M
# --------------------------------------------------------------------------- #
def observed_sd(missing: pd.DataFrame, impl, cat, cont) -> dict:
    """sd_j over the observed cells of the input table, ddof 0; categorical
    columns through the fitted LabelEncoder (MICE_v3.py:251-275)."""
    sd = {}
    for c in list(cont) + list(cat):
        obs = missing[c].notna().to_numpy()
        if not obs.any():
            raise StopReport("5", f"column {c!r} has no observed value; sd undefined")
        if c in cat:
            le = impl.label_encoders.get(c)
            if le is None:
                raise StopReport("4", f"no LabelEncoder for categorical {c!r}")
            vals = missing.loc[obs, c].values
            known = set(le.classes_.tolist())
            if not set(pd.unique(vals)).issubset(known):
                raise StopReport("5", f"observed labels of {c!r} outside the encoder's vocabulary")
            arr = le.transform(vals).astype(float)
        else:
            arr = missing.loc[obs, c].astype(float).to_numpy()
        sd[c] = float(np.std(arr))
    return sd


def coef_vector(step: dict, n_other: int) -> np.ndarray | None:
    """v for one step (§4.2's table); None for an undefined (const) row."""
    kind = step["kind"]
    if kind == "const":
        return None
    if kind == "pmm":
        bh = np.asarray(step["beta_hat"], dtype=float)
        if bh.shape != (n_other + 1,):
            raise StopReport("4", f"beta_hat of {step['col']!r} has shape {bh.shape}, "
                                  f"expected ({n_other + 1},)")
        return bh[1:]
    C = getattr(step["model"], "coef_", None)
    if C is None:
        raise StopReport("4", f"{kind} step of {step['col']!r} has no fitted coef_")
    C = np.asarray(C, dtype=float)
    if kind == "ridge":
        v = C.ravel()
        if v.shape != (n_other,):
            raise StopReport("4", f"ridge coef_ of {step['col']!r} has shape {C.shape}")
        return v
    if C.ndim != 2 or C.shape[1] != n_other:                   # clf
        raise StopReport("4", f"clf coef_ of {step['col']!r} has shape {C.shape}")
    return np.abs(C).mean(axis=0)


def coef_matrix(impl, missing: pd.DataFrame, cat, cont, events: list,
                labels=None) -> tuple[pd.DataFrame, dict]:
    """§4.2 for one fit. Returns (M, facts); M is d x d over `labels`
    (default: the input's column order)."""
    seq = getattr(impl, "sequence_", None)
    if not seq:
        raise StopReport("4", "sequence_ is empty or was not recorded")
    labels = list(missing.columns) if labels is None else list(labels)
    all_cols = list(cont) + list(cat)                          # MICE_v3.py:314
    if sorted(all_cols) != sorted(labels) or len(set(labels)) != len(labels):
        raise StopReport("5", "labels are not the input's feature set")
    d = len(labels)
    for i, st in enumerate(seq):
        lack = [k for k in COMMON_KEYS if k not in st]
        if lack:
            raise StopReport("4", f"step {i} lacks keys {lack}")
        if st["kind"] not in KINDS:
            raise StopReport("4", f"step {i} ({st['col']!r}) has kind {st['kind']!r}, "
                                  f"not in §4.2's table {KINDS}")
        lack = [k for k in KIND_KEYS[st["kind"]] if k not in st]
        if lack:
            raise StopReport("4", f"step {i} ({st['col']!r}, {st['kind']}) lacks {lack}")
    visited = [c for c in all_cols if int(missing[c].isna().sum()) > 0]
    if {st["col"] for st in seq} != set(visited):
        raise StopReport("4", "the targets in sequence_ are not the input's partly "
                              "missing columns")

    fallback_steps = {}
    for ev in events:
        if ev["pmm_fallback_col"] is None:
            continue
        k = ev["step_index"]
        if not (0 <= k < len(seq)) or seq[k]["col"] != ev["pmm_fallback_col"]:
            raise StopReport("4", f"a PMM fallback warning ({ev['pmm_fallback_col']!r}) "
                                  f"cannot be tied to a recorded step")
        fallback_steps[k] = ev["pmm_fallback_col"]

    taken = {}
    for f in visited:
        idx = [i for i, st in enumerate(seq) if st["col"] == f]
        top = max(seq[i]["iter"] for i in idx)
        at_top = [i for i in idx if seq[i]["iter"] == top]
        if len(at_top) != 1:
            raise StopReport("4", f"{len(at_top)} steps of {f!r} at iter {top}")
        taken[f] = at_top[0]

    sd = observed_sd(missing, impl, cat, cont)
    M = pd.DataFrame(np.nan, index=labels, columns=labels, dtype=float)
    kinds, undefined, uniform = collections.Counter(), [], []
    row_kind = {}
    for f in visited:
        i = taken[f]
        st = seq[i]
        if i in fallback_steps:
            raise StopReport("4", f"PMM fallback at the step §4.2 takes (target {f!r}, "
                                  f"iter {st['iter']}): the recorded coefficients are "
                                  f"not this step's (MICE_v3.py:206-212, :352-358, :420-426)")
        oc = list(st["other_cols"])
        if oc != [c for c in all_cols if c != f]:
            raise StopReport("4", f"other_cols of {f!r} are not the other features")
        kinds[st["kind"]] += 1
        row_kind[f] = st["kind"]
        v = coef_vector(st, len(oc))
        if v is None:
            undefined.append(f)
            continue
        sdv = np.array([sd[c] for c in oc], dtype=float)
        s = np.where(sdv == 0.0, 0.0, np.abs(v) * sdv)
        if not np.all(np.isfinite(s)):
            raise StopReport("5", f"non-finite scaled coefficients in row {f!r}")
        den = float(s.sum())
        row = np.zeros(d, dtype=float)
        if den > 0.0:
            vals = s / den
        else:
            vals = np.full(len(oc), 1.0 / (d - 1))
            uniform.append(f)
        for c, x in zip(oc, vals):
            row[labels.index(c)] = x
        M.loc[f] = row
    cats = collections.Counter(ev["category"] for ev in events)
    facts = {"d": d, "n_visited": len(visited), "n_undefined": len(undefined),
             "n_uniform": len(uniform), "undefined_rows": undefined,
             "uniform_rows": uniform, "unvisited_rows": [c for c in labels if c not in visited],
             "kinds_of_taken_steps": dict(sorted(kinds.items())),
             "row_kind": row_kind, "n_steps": len(seq),
             "max_iter_taken": sorted({int(seq[i]["iter"]) for i in taken.values()}),
             "n_pmm_fallback_steps_not_taken": len(fallback_steps),
             "warnings_by_category": dict(sorted(cats.items()))}
    return M, facts


def facts_row(axis: str, unit: str, facts: dict) -> dict:
    k = facts["kinds_of_taken_steps"]
    return {"axis": axis, "unit": unit, "d": facts["d"], "n_visited": facts["n_visited"],
            "n_undefined": facts["n_undefined"], "n_uniform": facts["n_uniform"],
            **{f"n_kind_{x}": int(k.get(x, 0)) for x in KINDS},
            "max_iter_taken": ";".join(map(str, facts["max_iter_taken"])),
            "n_pmm_fallback_steps_not_taken": facts["n_pmm_fallback_steps_not_taken"],
            "undefined_rows": ";".join(facts["undefined_rows"]),
            "uniform_rows": ";".join(facts["uniform_rows"]),
            "unvisited_rows": ";".join(facts["unvisited_rows"]),
            "row_step_kinds": ";".join(f"{r}:{k}" for r, k in facts["row_kind"].items()),
            "warnings_by_category": json.dumps(facts["warnings_by_category"], sort_keys=True)}


def fit_coef(missing: pd.DataFrame, cat, cont, seed: int, labels=None):
    imp, events = fit_mice(missing, cat, cont, seed)
    return coef_matrix(imp._impl, missing, cat, cont, events, labels=labels)


# --------------------------------------------------------------------------- #
# K1 (§3; CrossCheck ruler 3 §6)
# --------------------------------------------------------------------------- #
def k1_paths(missing: pd.DataFrame, cat, cont, seed: int):
    """(X_impute_path, X_fit_path, seq_direct, seq_fit_api)."""
    from baselines.utils import fallback_fillna
    schema = _schema(cat, cont)
    a = build_mice(cat, cont, seed)                            # registry.py:482-485
    X_a = a.impute(missing, schema)
    b = build_mice(cat, cont, seed)
    stats = b._fit_stats(missing, schema)                      # registry.py:488
    X_imp, _ = b._impl.impute(None, missing, stats=stats,      # MICE_v3.py:470
                              record_sequence=True)
    X_b = fallback_fillna(X_imp, stats, list(cat), list(cont))  # registry.py:485
    c = build_mice(cat, cont, seed)
    c.fit(missing, schema)                                     # registry.py:487-490
    return X_a, X_b, b._impl.sequence_, c._impl.sequence_


def _bits(a) -> bytes:
    a = np.ascontiguousarray(np.asarray(a))
    return a.dtype.str.encode() + repr(a.shape).encode() + a.tobytes()


def frames_bitwise(A: pd.DataFrame, B: pd.DataFrame, cat, cont) -> dict:
    """Cell-by-cell: continuous floats bit-for-bit, categorical labels equal."""
    out = {"same_columns": list(A.columns) == list(B.columns),
           "same_shape": A.shape == B.shape, "cont_cells_unequal": 0,
           "cat_cells_unequal": 0}
    if not (out["same_columns"] and out["same_shape"]):
        out["equal"] = False
        return out
    for c in cont:
        x = A[c].to_numpy(dtype=float)
        y = B[c].to_numpy(dtype=float)
        out["cont_cells_unequal"] += int(np.sum(x.view(np.uint64) != y.view(np.uint64)))
    for c in cat:
        x, y = A[c].to_numpy(dtype=object), B[c].to_numpy(dtype=object)
        out["cat_cells_unequal"] += int(sum(1 for p, q in zip(x, y)
                                            if not (p == q or (pd.isna(p) and pd.isna(q)))))
    out["equal"] = out["cont_cells_unequal"] == 0 and out["cat_cells_unequal"] == 0
    return out


def _model_bits(m) -> tuple:
    if m is None:
        return ("None",)
    return (type(m).__name__,) + tuple(_bits(getattr(m, k)) for k in
                                       ("coef_", "intercept_", "classes_") if hasattr(m, k))


def sequences_equal(s1: list, s2: list) -> tuple[bool, str]:
    if len(s1) != len(s2):
        return False, f"lengths {len(s1)} != {len(s2)}"
    for i, (a, b) in enumerate(zip(s1, s2)):
        if set(a) != set(b):
            return False, f"step {i}: keys differ"
        for k in a:
            x, y = a[k], b[k]
            if k == "model":
                same = _model_bits(x) == _model_bits(y)
            elif isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                same = _bits(x) == _bits(y)
            elif isinstance(x, float) and isinstance(y, float):
                same = _bits(np.float64(x)) == _bits(np.float64(y))
            else:
                same = x == y and type(x) is type(y)
            if not same:
                return False, f"step {i} ({a.get('col')!r}): key {k!r} differs"
    return True, f"{len(s1)} steps equal"


# --------------------------------------------------------------------------- #
# ruling 3 (a): calibration pool in scores.json's layout, q95 in a child
# --------------------------------------------------------------------------- #
def write_scores_tree(base: Path, scores: dict) -> int:
    """scores = {tag: {object: {feature: value}}} -> base/runs/<tag>/scores.json
    holding {"target_scores": ...} only: one number per feature, no data row.
    Refuses a base that already exists."""
    base = Path(base)
    if base.exists():
        raise rc.Refuse(f"{base} exists; the calibration tree is written fresh")
    for tag, ts in scores.items():
        d = base / "runs" / tag
        d.mkdir(parents=True)
        (d / "scores.json").write_text(json.dumps({"target_scores": ts}, indent=1))
    return len(scores)


def q95_in_child(base: Path, obj: str) -> dict:
    """Runs rb_q95_rebound.py in its own process; {(obj, ds, f): q95}."""
    # determinism.apply rewrites os.environ["PYTHONHASHSEED"] to the seed
    # (common/determinism.py:78); the child starts with the value this
    # interpreter started with, which r2common has checked is 2025.
    env = dict(os.environ, PYTHONHASHSEED="2025", SNI_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", str(HERE / "rb_q95_rebound.py"),
                        "--base", str(base), "--object", obj],
                       capture_output=True, text=True, timeout=600, env=env)
    if r.returncode != 0:
        raise StopReport("5", f"rb_q95_rebound.py exit {r.returncode}: {r.stderr.strip()[-2000:]}")
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("Q95JSON ")]
    if len(lines) != 1:
        raise StopReport("5", "rb_q95_rebound.py printed no result line")
    return {(o, ds, f): float(v) for o, ds, f, v in json.loads(lines[0][8:])}


# --------------------------------------------------------------------------- #
# selftest (constructed tables only)
# --------------------------------------------------------------------------- #
def _toy(n=400, seed=7):
    g = np.random.default_rng(seed)
    x1, x2 = g.standard_normal(n), g.standard_normal(n)
    y = 2.0 * x1 + 0.1 * g.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}), g


class _FakeImpl:
    def __init__(self, seq, encoders=None):
        self.sequence_, self.label_encoders = seq, encoders or {}


def k6_tests(check) -> None:
    """§4.2's four K6 tests on constructed tables."""
    # 1. y = 2 x1 + noise, x2 unrelated: in y's row x1 weighs most
    df, g = _toy()
    miss = df.copy()
    miss.loc[g.random(len(df)) < 0.3, "y"] = np.nan
    M, f1 = fit_coef(miss, [], ["x1", "x2", "y"], seed=1)
    check(M.loc["y"].drop("y").idxmax() == "x1" and M.loc["y", "x1"] > M.loc["y", "x2"],
          f"K6.1 y = 2*x1 + noise: x1 has the largest weight in y's row "
          f"(x1 {M.loc['y', 'x1']:.4f}, x2 {M.loc['y', 'x2']:.4f})")
    # 2. a predictor times 10 leaves M unchanged (both scaled and unscaled
    #    predictors, with a categorical predictor present)
    df2 = df.copy()
    df2["c"] = np.where(df2.x2 > 0.5, "a", np.where(df2.x2 < -0.5, "b", "c"))
    miss2 = df2.copy()
    miss2.loc[g.random(len(df2)) < 0.3, "y"] = np.nan
    miss2.loc[g.random(len(df2)) < 0.2, "x2"] = np.nan
    A, _ = fit_coef(miss2, ["c"], ["x1", "x2", "y"], seed=3)
    miss3 = miss2.copy()
    miss3["x1"] = miss3["x1"] * 10.0
    B, _ = fit_coef(miss3, ["c"], ["x1", "x2", "y"], seed=3)
    diff = float(np.nanmax(np.abs(A.to_numpy() - B.to_numpy())))
    same_nan = bool((A.isna().to_numpy() == B.isna().to_numpy()).all())
    check(same_nan and diff < 1e-10,
          f"K6.2 x1 times 10: M unchanged (max |diff| {diff:.2e}, NaN pattern equal {same_nan})")
    # 3. a categorical target whose observed values have one class: undefined, counted
    df4 = df.copy()
    df4["k"] = "only"
    miss4 = df4.copy()
    miss4.loc[g.random(len(df4)) < 0.3, "k"] = np.nan
    miss4.loc[g.random(len(df4)) < 0.3, "y"] = np.nan
    M4, f4 = fit_coef(miss4, ["k"], ["x1", "x2", "y"], seed=5)
    check(f4["n_undefined"] == 1 and f4["undefined_rows"] == ["k"]
          and f4["row_kind"]["k"] == "const" and bool(M4.loc["k"].isna().all())
          and not M4.loc["y"].isna().any(),
          "K6.3 one observed class: the row is undefined (all NaN) and counted")
    # 4. a column without missing values has no row
    check(bool(M.loc["x1"].isna().all()) and bool(M.loc["x2"].isna().all())
          and f1["n_visited"] == 1 and f1["unvisited_rows"] == ["x1", "x2"],
          "K6.4 columns without missing values have no row (all NaN), not counted as visited")


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "rb_common: " + msg, flush=True)
        ok = ok and bool(cond)

    k6_tests(check)

    # the row for a fitted target: diagonal 0, sum 1, every other cell >= 0
    df, g = _toy(seed=11)
    miss = df.copy()
    miss.loc[g.random(len(df)) < 0.3, "y"] = np.nan
    miss.loc[g.random(len(df)) < 0.3, "x2"] = np.nan
    M, f = fit_coef(miss, [], ["x1", "x2", "y"], seed=2)
    ok_rows = all(abs(M.loc[r].sum() - 1.0) < 1e-12 and M.loc[r, r] == 0.0
                  and (M.loc[r] >= 0).all() for r in ("y", "x2"))
    check(ok_rows and f["kinds_of_taken_steps"] == {"pmm": 2} and f["max_iter_taken"] == [4],
          "fitted rows: diagonal 0, sum 1, non-negative; both taken steps PMM at iter 4")
    fr = facts_row("T", "u", f)
    check(sorted(fr["row_step_kinds"].split(";")) == ["x2:pmm", "y:pmm"] and fr["n_visited"] == 2,
          "facts record each row's step kind (§4.2)")

    # hand-built sequences: s = |v| * sd, normalized; clf = mean |coef_| over rows
    from sklearn.preprocessing import LabelEncoder
    tab = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [0.0, 2.0, 4.0, 6.0],
                        "c": ["u", "v", "w", "u"], "e": [np.nan, 1.0, 1.0, 1.0]})
    le = LabelEncoder().fit(["u", "v", "w"])

    class _M:
        def __init__(self, coef):
            self.coef_ = np.asarray(coef, dtype=float)

    seq = [{"iter": 0, "col": "a", "other_cols": ["b", "e", "c"], "iter_seed": 0,
            "kind": "pmm", "beta_hat": np.array([9.0, 1.0, 5.0, -2.0])},
           {"iter": 1, "col": "a", "other_cols": ["b", "e", "c"], "iter_seed": 0,
            "kind": "pmm", "beta_hat": np.array([9.0, 1.0, 5.0, -3.0])},
           {"iter": 1, "col": "e", "other_cols": ["a", "b", "c"], "iter_seed": 0,
            "kind": "ridge", "model": _M([0.0, 0.0, 0.0])}]
    sd_b = float(np.std([0.0, 2.0, 4.0, 6.0]))
    sd_c = float(np.std(le.transform(["u", "v", "w", "u"]).astype(float)))
    Mh, fh = coef_matrix(_FakeImpl(seq, {"c": le}), tab, ["c"], ["a", "b", "e"], [])
    s = np.array([1.0 * sd_b, 0.0, 3.0 * sd_c])            # e has sd 0 -> s = 0
    exp = s / s.sum()
    check(np.allclose(Mh.loc["a", ["b", "e", "c"]].to_numpy(), exp, atol=0, rtol=1e-15)
          and Mh.loc["a", "a"] == 0.0,
          "last iteration taken; s_j = |v_j| sd_j (ddof 0, encoder codes); sd 0 gives 0")
    check(fh["n_uniform"] == 1 and np.allclose(Mh.loc["e"].drop("e").to_numpy(), 1 / 3)
          and Mh.loc["e", "e"] == 0.0,
          "a zero denominator gives the uniform row 1/(d-1) and is counted")
    check(bool(Mh.loc["b"].isna().all()) and bool(Mh.loc["c"].isna().all()),
          "unvisited rows are all NaN")
    seqc = [{"iter": 0, "col": "c", "other_cols": ["a", "b", "e"], "iter_seed": 0,
             "kind": "clf", "model": _M([[1.0, -2.0, 0.5], [-3.0, 0.0, 0.5], [2.0, 2.0, -0.5]])}]
    tabc = tab.copy()
    tabc.loc[3, "c"] = np.nan
    tabc["a"] = [1.0, 2.0, 3.0, 4.0]
    tabc["e"] = [0.0, 1.0, 1.0, 1.0]
    Mc, _ = coef_matrix(_FakeImpl(seqc, {"c": le}), tabc, ["c"], ["a", "b", "e"], [])
    v = np.array([2.0, 4.0 / 3.0, 0.5])
    sdv = np.array([np.std([1.0, 2.0, 3.0, 4.0]), sd_b, np.std([0.0, 1.0, 1.0, 1.0])])
    exp = v * sdv / (v * sdv).sum()
    check(np.allclose(Mc.loc["c", ["a", "b", "e"]].to_numpy(), exp, atol=0, rtol=1e-15),
          "clf: v = mean over rows of |coef_|")

    def stops(fn, clause, msg):
        try:
            fn()
            check(False, msg)
        except StopReport as e:
            check(e.clause == clause, msg + f" (§6.{e.clause})")

    bad = [dict(seq[0], kind="lasso")]
    stops(lambda: coef_matrix(_FakeImpl(bad, {"c": le}), tab, ["c"], ["a", "b", "e"], []),
          "4", "a step kind outside §4.2's table stops")
    bad = [{k: v for k, v in seq[0].items() if k != "beta_hat"}]
    stops(lambda: coef_matrix(_FakeImpl(bad, {"c": le}), tab, ["c"], ["a", "b", "e"], []),
          "4", "a missing beta_hat stops")
    ev = [{"step_index": 1, "category": "UserWarning", "pmm_fallback_col": "a"}]
    stops(lambda: coef_matrix(_FakeImpl(seq, {"c": le}), tab, ["c"], ["a", "b", "e"], ev),
          "4", "a PMM fallback at the taken step stops")
    ev = [{"step_index": 0, "category": "UserWarning", "pmm_fallback_col": "a"}]
    _, fe = coef_matrix(_FakeImpl(seq, {"c": le}), tab, ["c"], ["a", "b", "e"], ev)
    check(fe["n_pmm_fallback_steps_not_taken"] == 1,
          "a PMM fallback at an earlier step is counted, not taken")
    ev = [{"step_index": 2, "category": "UserWarning", "pmm_fallback_col": "a"}]
    stops(lambda: coef_matrix(_FakeImpl(seq, {"c": le}), tab, ["c"], ["a", "b", "e"], ev),
          "4", "a fallback warning that does not match its step stops")

    # warning capture ties a warning to the step being fitted
    impl = _FakeImpl([{"col": "x"}])
    log = _WarnLog(impl)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = log
        warnings.warn(f"{FALLBACK_PREFIX}y, falling back to BayesianRidge: boom")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.warn("hidden")
        warnings.warn("other", FutureWarning)
    check(log.events == [{"step_index": 1, "category": "UserWarning", "pmm_fallback_col": "y"},
                         {"step_index": 1, "category": "FutureWarning", "pmm_fallback_col": None}],
          "warnings logged with the step index; an inner ignore block stays silent")

    # K1 helpers on a toy table (with a categorical column)
    df5 = df.copy()
    df5["c"] = np.where(df5.x2 > 0, "p", "q")
    miss5 = df5.copy()
    miss5.loc[g.random(len(df5)) < 0.3, "y"] = np.nan
    miss5.loc[g.random(len(df5)) < 0.3, "c"] = np.nan
    Xa, Xb, s1, s2 = k1_paths(miss5, ["c"], ["x1", "x2", "y"], seed=9)
    fb = frames_bitwise(Xa, Xb, ["c"], ["x1", "x2", "y"])
    eq, why = sequences_equal(s1, s2)
    check(fb["equal"] and eq, f"K1 helpers on a toy table: tables equal, sequences equal ({why})")
    Xc = Xb.copy()
    Xc.loc[0, "y"] = np.nextafter(Xc.loc[0, "y"], np.inf)
    Xc.loc[1, "c"] = "zz"
    fb2 = frames_bitwise(Xa, Xc, ["c"], ["x1", "x2", "y"])
    check(fb2["cont_cells_unequal"] == 1 and fb2["cat_cells_unequal"] == 1 and not fb2["equal"],
          "a one-ulp change and a label change are both caught")
    s3 = [dict(st) for st in s2]
    s3[0]["iter_seed"] = s3[0]["iter_seed"] + 1
    check(not sequences_equal(s1, s3)[0], "a changed iter_seed is caught")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
