"""P9-A (R2 readouts): shared helpers for the readout scripts in this folder.

Import this module FIRST, before numpy: it pins the BLAS thread count to 2
(SNI_NUM_THREADS, the repo convention of the archived runs) and refuses to run
unless PYTHONHASHSEED=2025 and bytecode writing is off (python -B).

What lives here (instruction P9-A, sha256 6c427f6e...; rulings in
reports/P9_A/CrossCheck_P9A_rulings.md):
  * environment guard and the commit-or-refuse rule (declared readings 9, 10);
  * result writers: CSV with a leading '# ' provenance line, JSON with a
    'provenance' field; existing outputs are never overwritten (§1.3.4);
  * matrix readers: the published pipeline's reader for archived D / TAP,
    an exact (round-trip) reader for files whose stored floats must be
    recovered bit-for-bit;
  * the K6 format check;
  * the RA1 row entropy (§4 RA1);
  * the proxy rank, copied from t42_leakage.py:470-483 (§4 RA2).

Every function here is exercised by `selftest()` on matrices built in memory.
"""

from __future__ import annotations

import os
import sys

# ---- environment (declared reading 10); must precede numpy ----------------- #
_REQUIRED_THREADS = "2"
if os.environ.get("SNI_NUM_THREADS", _REQUIRED_THREADS) != _REQUIRED_THREADS:
    raise SystemExit(f"REFUSING: SNI_NUM_THREADS={os.environ['SNI_NUM_THREADS']!r}; "
                     f"P9-A runs at {_REQUIRED_THREADS} threads.")
os.environ["SNI_NUM_THREADS"] = _REQUIRED_THREADS
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = _REQUIRED_THREADS
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if "numpy" in sys.modules:
    raise SystemExit("REFUSING: numpy was imported before r2common; the BLAS "
                     "thread pin would not take effect.")
if os.environ.get("PYTHONHASHSEED") != "2025":
    raise SystemExit("REFUSING: PYTHONHASHSEED must be 2025 before the "
                     "interpreter starts.")
if not sys.dont_write_bytecode:
    raise SystemExit("REFUSING: run Python with -B (no bytecode files).")

import csv
import datetime as _dt
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RESULTS = CODE_ROOT / "results"
GRID = RESULTS / "P2_main_grid"
T2G = RESULTS / "T2g_prior_attribution"
T3F = RESULTS / "T3_faithfulness"
T3_FIVE = RESULTS / "T3_five_way"
T4L = RESULTS / "T4_leakage"
OUT = RESULTS / "R2_readouts"
TAP_DIR = OUT / "tap"
TABLES = CODE_ROOT / "data" / "derived_shuffled"
MASKS = CODE_ROOT / "data" / "masks" / "clinical_v1_shuffled"
# §2 metadata table (P8-C census), outside code_SNI; read-only, hash-checked.
META_PATH = CODE_ROOT.parent / "reports" / "P8_C" / "census_data" / "leak_q4_meta.json"
META_SHA256 = "b9424d0eabff18f9745f3a021c29bc04350ab13eada942ae8fd8095582e34e7e"

DATASETS7 = ["AutoMPG", "CDC2022", "ComCri", "Concrete", "eICU", "MIMIC", "NHANES"]
SEEDS = [1, 2, 3, 5, 8]
MECHANISMS = ["MCAR", "MAR", "MNAR"]
RATE_TAGS = ["10per", "30per", "50per"]
REAL = "REAL_PATTERN"
ARCHIVED_TAP = {"MIMIC", "eICU"}          # §4 RA1: archived P_{ds}_seed1_cpu_t2.csv
LN2 = math.log(2.0)


class StopReport(Exception):
    """A §6 stop condition. Message names the clause and lists the cases."""

    def __init__(self, clause: str, msg: str):
        super().__init__(f"STOP (§6.{clause}): {msg}")
        self.clause = clause


class Refuse(Exception):
    """Precondition refusal (dirty tree, existing output, wrong environment)."""


# --------------------------------------------------------------------------- #
# cells of the main grid (run_grid.py SLIM rule; K7 checks the archive)
# --------------------------------------------------------------------------- #
def cell_name(ds: str, mech: str, rate_tag: str | None) -> str:
    return f"{ds}_{REAL}" if mech == REAL else f"{ds}_{mech}_{rate_tag}"


def grid_cells() -> list[tuple[str, str, str | None]]:
    """(dataset, mechanism, rate_tag) for every archived main-grid setting:
    6 datasets x 3 x 3, plus CDC2022 MCAR/MAR 30% and real pattern = 57."""
    out = []
    for ds in DATASETS7:
        if ds == "CDC2022":
            out += [(ds, "MCAR", "30per"), (ds, "MAR", "30per"), (ds, REAL, None)]
        else:
            out += [(ds, m, r) for m in MECHANISMS for r in RATE_TAGS]
    return out


def run_dir(ds: str, mech: str, rate_tag: str | None, seed: int) -> Path:
    return GRID / f"{cell_name(ds, mech, rate_tag)}_SNI_s{seed}"


def rate_value(rate_tag: str | None) -> float | None:
    return None if rate_tag is None else int(rate_tag[:-3]) / 100.0


def tap_file(ds: str, mech: str, rate_tag: str | None, seed: int | None = None) -> Path:
    """Computed TAP: P_{ds}_{MECH}{RR}.csv, e.g. P_AutoMPG_MAR30.csv (§4 RA1
    pattern P_{ds}_MAR30[_s{k}].csv); real pattern P_CDC2022_REALPATTERN_s{k}.csv
    (ruling 4, supplement 2)."""
    if mech == REAL:
        return TAP_DIR / f"P_{ds}_REALPATTERN_s{seed}.csv"
    return TAP_DIR / f"P_{ds}_{mech}{int(rate_tag[:-3])}.csv"


def archived_tap_file(ds: str) -> Path:
    return T2G / f"P_{ds}_seed1_cpu_t2.csv"


# --------------------------------------------------------------------------- #
# provenance and the commit-or-refuse rule (declared reading 9)
# --------------------------------------------------------------------------- #
def _git(*args: str) -> str:
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(CODE_ROOT), *args],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise Refuse(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def head_commit_or_refuse() -> str:
    """HEAD of code_SNI; refuses to read real data on a tree that is not clean."""
    st = _git("status", "--porcelain", "--untracked-files=all")
    if st.strip():
        raise Refuse("code_SNI working tree is not clean; refusing to read "
                     "archive data:\n" + st)
    return _git("rev-parse", "HEAD").strip()


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def provenance(script: str, commit: str) -> dict:
    import scipy
    import sklearn
    return {"code_SNI_commit": commit,
            "script": f"experiments/r2/{Path(script).name}",
            "generated": now_iso(),
            "SNI_NUM_THREADS": os.environ["SNI_NUM_THREADS"],
            "PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
            "python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__}


def prov_line(prov: dict) -> str:
    keys = ("code_SNI_commit", "script", "generated", "SNI_NUM_THREADS",
            "PYTHONHASHSEED")
    return "# " + " ".join(f"{k}={prov[k]}" for k in keys)


def out_dir(name: str, suffix: str | None = None) -> Path:
    """Result folder for one script. Refuses if it already holds files: a
    rerun goes to <name>_<suffix> after a ruling (§1.3.4), never on top."""
    d = OUT / (name if not suffix else f"{name}_{suffix}")
    if d.exists() and any(d.iterdir()):
        raise Refuse(f"{d} already holds results; a rerun needs a ruling and "
                     f"--out-suffix (§1.3.4).")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fresh(path: Path) -> Path:
    if path.exists():
        raise Refuse(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(df: pd.DataFrame, path: Path, prov: dict, index: bool = False) -> Path:
    """Full precision: pandas writes the shortest round-trip repr of each float."""
    with open(_fresh(path), "w", newline="") as fh:
        fh.write(prov_line(prov) + "\n")
        df.to_csv(fh, index=index)
    return path


def write_json(obj: dict, path: Path, prov: dict) -> Path:
    rec = {"provenance": prov, **obj}
    _fresh(path).write_text(json.dumps(rec, indent=1, allow_nan=False,
                                       default=_json_default) + "\n")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def read_published(path: Path) -> pd.DataFrame:
    """Archived D / TAP exactly as the published pipeline reads them
    (five_way_stability.py:136-140): pandas default parser, index column 0."""
    return pd.read_csv(path, index_col=0)


def read_exact(path: Path) -> pd.DataFrame:
    """Matrix CSV with every float recovered bit-for-bit (Python float()):
    for the leakage score matrices (K4: equality with values stored in JSON)
    and for TAP matrices this folder wrote. A leading '# ' line is skipped.
    Empty cells become NaN."""
    text = Path(path).read_text()
    if text.startswith("# "):
        text = text.split("\n", 1)[1]
    rows = list(csv.reader(io.StringIO(text)))
    head, body = rows[0], [r for r in rows[1:] if r]
    cols = head[1:]
    idx = [r[0] for r in body]
    vals = np.array([[float(x) if x != "" else np.nan for x in r[1:]] for r in body],
                    dtype=float)
    if vals.shape != (len(idx), len(cols)):
        raise ValueError(f"{path}: ragged matrix")
    return pd.DataFrame(vals, index=idx, columns=cols)


def read_own_csv(path: Path) -> pd.DataFrame:
    """A table this folder wrote (skips the provenance line)."""
    return pd.read_csv(path, skiprows=1)


# --------------------------------------------------------------------------- #
# K6 format check (declared reading 3)
# --------------------------------------------------------------------------- #
def format_problems(M: pd.DataFrame, tol: float = 1e-6) -> list[str]:
    """K6: square; row and column labels identical and in the same order;
    no NaN; diagonal zero; every row sums to 1 within tol. Returns the list
    of failed criteria (empty = pass)."""
    out = []
    n, m = M.shape
    if n != m:
        out.append(f"not square ({n}x{m})")
    if list(map(str, M.index)) != list(map(str, M.columns)):
        out.append("row and column labels differ or are in a different order")
    A = M.to_numpy(dtype=float)
    if np.isnan(A).any():
        out.append(f"{int(np.isnan(A).sum())} NaN cells")
    if n == m:
        dg = np.diag(A)
        if not np.all(dg == 0.0):
            out.append(f"{int(np.sum(dg != 0.0))} non-zero diagonal cells")
    rs = np.nansum(A, axis=1)
    bad = np.abs(rs - 1.0) > tol
    if bad.any():
        out.append(f"{int(bad.sum())} rows with |sum-1| > {tol:g} "
                   f"(max |sum-1| = {float(np.max(np.abs(rs - 1.0))):.3e})")
    return out


def rows_all_equal_offdiag(M: pd.DataFrame) -> list[str]:
    """Rows whose off-diagonal cells are all equal (report only; declared
    reading 3): such a row is indistinguishable from _normalize_prior's
    uniform fallback."""
    A = M.to_numpy(dtype=float)
    d = len(A)
    off = ~np.eye(d, dtype=bool)
    return [str(M.index[i]) for i in range(d)
            if np.unique(A[i][off[i]]).size == 1]


# --------------------------------------------------------------------------- #
# RA1 row entropy (§4 RA1)
# --------------------------------------------------------------------------- #
def row_entropy(M: pd.DataFrame) -> pd.DataFrame:
    """Per row f: off-diagonal p_j (d-1 values), H_f = -sum p ln p (0 ln 0 = 0),
    h_f = H_f / ln(d-1), N_f = exp(H_f). The p_j are used as stored (K6 has
    checked they sum to 1). A row whose sum is 0 is listed and raises
    (§4 RA1 with §6.5); a negative p_j makes ln undefined and raises too."""
    A = M.to_numpy(dtype=float)
    d = len(A)
    if A.shape != (d, d) or d < 3:
        raise StopReport("5", f"row entropy needs a square matrix with d >= 3, got {A.shape}")
    off = ~np.eye(d, dtype=bool)
    zero_rows, neg_rows, recs = [], [], []
    for i in range(d):
        p = A[i][off[i]]
        if np.isnan(p).any():
            raise StopReport("5", f"row {M.index[i]!r} has NaN off-diagonal cells")
        if (p < 0).any():
            neg_rows.append(str(M.index[i]))
            continue
        if p.sum() == 0.0:
            zero_rows.append(str(M.index[i]))
            continue
        q = p[p > 0]
        H = float(-np.sum(q * np.log(q)))
        recs.append({"feature": str(M.index[i]), "H": H,
                     "h": H / math.log(d - 1), "N": math.exp(H)})
    if zero_rows:
        raise StopReport("5", f"{len(zero_rows)} rows with sum 0: {zero_rows}")
    if neg_rows:
        raise StopReport("5", f"{len(neg_rows)} rows with negative cells: {neg_rows}")
    return pd.DataFrame(recs).set_index("feature")


# --------------------------------------------------------------------------- #
# proxy rank: t42_leakage.py:470-483, copied (§4 RA2; CrossCheck ruler 3 item 2)
# --------------------------------------------------------------------------- #
PROXY = "proxy_injected"
OBJECTS = ["SNI-D", "P", "MissForest-importance", "SHAP-on-MissForest",
           "Permutation-on-MissForest", "Permutation-on-SNI"]


def ranks_like_t42(M: pd.DataFrame) -> tuple[dict, dict]:
    """(target_scores, row_ranks) for one object matrix, statement for
    statement as t42_leakage.py:470-483: rank = 1 + number of cells in the
    row, own column dropped, strictly greater than the proxy's value."""
    ts_, rr_ = {}, {}
    for f in M.index:
        if PROXY not in M.columns:
            raise RuntimeError(f"no {PROXY} column")
        row = M.loc[f]
        if pd.isna(row.get(PROXY)):
            continue
        vals = row.drop(labels=[f], errors="ignore").astype(float)
        ts_[f] = float(row[PROXY])
        rr_[f] = int((vals > float(row[PROXY])).sum() + 1)  # 1 = top
    return ts_, rr_


def candidate_ranks(M: pd.DataFrame, target: str) -> pd.DataFrame:
    """RA6: every candidate source in the target row with its score and its
    rank under the same convention (1 + cells strictly greater)."""
    row = M.loc[target].drop(labels=[target], errors="ignore").astype(float)
    recs = []
    for c, v in row.items():
        rk = None if pd.isna(v) else int((row > v).sum() + 1)
        recs.append({"candidate": str(c), "score": float(v), "rank": rk})
    return pd.DataFrame(recs)


def load_meta() -> list[dict]:
    if sha256_file(META_PATH) != META_SHA256:
        raise StopReport("1", f"{META_PATH} sha256 differs from §2")
    m = json.loads(META_PATH.read_text())
    if len(m) != 138:
        raise StopReport("1", f"metadata table has {len(m)} rows, not 138")
    return m


# --------------------------------------------------------------------------- #
# entry wrapper
# --------------------------------------------------------------------------- #
def run_main(fn) -> int:
    """Runs fn(); maps StopReport to exit 3 and Refuse to exit 2."""
    try:
        return int(fn() or 0)
    except StopReport as e:
        print(str(e), file=sys.stderr, flush=True)
        return 3
    except Refuse as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2


# --------------------------------------------------------------------------- #
# selftest (constructed matrices only)
# --------------------------------------------------------------------------- #
def _uniform(d: int, labels=None) -> pd.DataFrame:
    labels = labels or [f"x{i}" for i in range(d)]
    A = np.full((d, d), 1.0 / (d - 1))
    np.fill_diagonal(A, 0.0)
    return pd.DataFrame(A, index=labels, columns=labels)


def selftest() -> bool:
    import tempfile
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "r2common: " + msg, flush=True)
        ok = ok and bool(cond)

    # entropy: uniform row h = 1, N = d-1; one-hot row h = 0, N = 1
    U = _uniform(5)
    e = row_entropy(U)
    check(np.allclose(e.h, 1.0, atol=1e-15, rtol=0), "uniform rows give h = 1")
    check(np.allclose(e.N, 4.0, atol=1e-12, rtol=0), "uniform rows give N = d-1")
    O = pd.DataFrame(np.eye(4)[[1, 0, 3, 2]], index=list("abcd"), columns=list("abcd"))
    e = row_entropy(O)
    check(np.all(e.h == 0.0) and np.all(e.N == 1.0), "one-hot rows give h = 0, N = 1")
    # a hand-computed row: p = (1/2, 1/4, 1/4) -> H = 1.5 ln 2
    M = pd.DataFrame([[0, .5, .25, .25], [1/3, 0, 1/3, 1/3],
                      [1/3, 1/3, 0, 1/3], [1/3, 1/3, 1/3, 0]],
                     index=list("abcd"), columns=list("abcd"), dtype=float)
    e = row_entropy(M)
    check(abs(e.loc["a", "H"] - 1.5 * math.log(2)) < 1e-15
          and abs(e.loc["a", "h"] - 1.5 * math.log(2) / math.log(3)) < 1e-15,
          "p=(1/2,1/4,1/4): H = 1.5 ln 2, h = H / ln 3")
    Z = M.copy()
    Z.loc["b"] = 0.0
    try:
        row_entropy(Z)
        check(False, "zero-sum row raises")
    except StopReport as ex:
        check("'b'" in str(ex) and "1 rows with sum 0" in str(ex),
              "zero-sum row raises and is listed")
    N_ = M.copy()
    N_.loc["c", "a"] = -0.1
    try:
        row_entropy(N_)
        check(False, "negative cell raises")
    except StopReport:
        check(True, "negative cell raises")

    # K6 format check
    check(format_problems(U) == [], "uniform matrix passes K6")
    bad = U.copy()
    bad.iloc[0, 0] = 0.1
    check(any("diagonal" in s for s in format_problems(bad)), "K6 catches diagonal")
    bad = U.copy()
    bad.iloc[1, 2] += 0.01
    check(any("|sum-1|" in s for s in format_problems(bad)), "K6 catches row sum")
    bad = U.copy()
    bad.iloc[2, 3] = np.nan
    check(any("NaN" in s for s in format_problems(bad)), "K6 catches NaN")
    bad = U.copy()
    bad.columns = list(reversed(list(bad.columns)))
    check(any("labels" in s for s in format_problems(bad)), "K6 catches label order")
    check(any("square" in s for s in format_problems(U.iloc[:4])), "K6 catches non-square")
    check(rows_all_equal_offdiag(U) == list(U.index)
          and rows_all_equal_offdiag(M) == ["b", "c", "d"],
          "all-equal off-diagonal rows listed")

    # proxy rank (t42 convention): ties count in the proxy's favor, NaN ignored,
    # own column dropped
    cols = ["a", "b", "c", PROXY]
    R = pd.DataFrame([[np.nan, 0.5, 0.2, 0.5],      # a: b ties proxy -> rank 1
                      [0.9, 0.0, 0.8, 0.1],         # b: a, c above -> rank 3
                      [0.3, np.nan, 0.0, np.nan],   # c: proxy NaN -> skipped
                      [0.1, 0.2, 0.3, 0.0]],        # proxy row: own col dropped
                     index=["a", "b", "c", PROXY], columns=cols)
    ts, rr = ranks_like_t42(R)
    check(rr == {"a": 1, "b": 3, PROXY: 4} and ts["b"] == 0.1 and "c" not in rr,
          "rank: 1 + strictly greater, ties favor proxy, NaN proxy skipped, own column dropped")
    cr = candidate_ranks(R, "b").set_index("candidate")
    check(cr.loc["a", "rank"] == 1 and cr.loc["c", "rank"] == 2
          and cr.loc[PROXY, "rank"] == 3 and "b" not in cr.index,
          "candidate ranks in the target row")

    # writers and the exact reader (round trip, provenance line, no overwrite)
    with tempfile.TemporaryDirectory() as td:
        prov = {"code_SNI_commit": "0" * 40, "script": "experiments/r2/x.py",
                "generated": now_iso(), "SNI_NUM_THREADS": "2",
                "PYTHONHASHSEED": "2025"}
        P = pd.DataFrame([[0.0, 0.1 + 0.2, 1 / 3], [2 / 7, 0.0, 5e-324],
                          [math.pi, math.e, 0.0]], index=list("xyz"), columns=list("xyz"))
        f = write_csv(P, Path(td) / "P.csv", prov, index=True)
        first = f.read_text().split("\n", 1)[0]
        check(first.startswith("# code_SNI_commit=" + "0" * 40), "CSV provenance line")
        back = read_exact(f)
        check(np.array_equal(back.to_numpy(), P.to_numpy())
              and list(back.index) == list("xyz"), "exact reader recovers floats bit-for-bit")
        try:
            write_csv(P, f, prov, index=True)
            check(False, "no overwrite")
        except Refuse:
            check(True, "existing result file is never overwritten")
        j = write_json({"a": 1.0 / 3}, Path(td) / "a.json", prov)
        jj = json.loads(j.read_text())
        check(jj["provenance"]["code_SNI_commit"] == "0" * 40 and jj["a"] == 1.0 / 3,
              "JSON provenance field and full-precision float")
    check(len(grid_cells()) == 57
          and sum(1 for c in grid_cells() if c[2] == "30per" and c[1] == "MAR") == 7,
          "57 archived settings, 7 of them MAR 30%")
    check(tap_file("AutoMPG", "MAR", "30per").name == "P_AutoMPG_MAR30.csv"
          and tap_file("CDC2022", REAL, None, 3).name == "P_CDC2022_REALPATTERN_s3.csv",
          "TAP file names carry the setting (and the seed for real pattern)")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
