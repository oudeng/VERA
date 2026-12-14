#!/usr/bin/env python3
"""ESM table: the software and hardware environment, with the source of each entry.

Reads two readouts in results/R2_checks and nothing else; each is checked against MANIFEST.sha256 there, and
every assertion it records must have held:

  R7_run_records.json            the grid run records (twelve software rows and the GPU row) and the
                                 cost-benchmark records (CPU, logical cores, memory)
  R12_queried_environment.json   the two entries the records do not store, queried once after the runs
                                 (the HyperImpute version and the operating system; ruling H1-50)

Nothing is queried when the table is built. The first sentence of the note (ruling H1-51) is asserted as it
reads: each of the twelve software entries has one value in all the run records, and the GPU name has one value
in the TabCSDI records and appears in no other record. The two counts in that sentence are the program's.

    python -B reporting/esm_environment.py [--out reporting/out/tab_environment.tex]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig  # noqa: E402
from reporting.latex import TableStyle, dataframe_to_tex, write_tex  # noqa: E402

CHECKS = CODE_ROOT / "results" / "R2_checks"
OUT = CODE_ROOT / "reporting" / "out" / "tab_environment.tex"
R7_NAME = "R7_run_records.json"
R12_NAME = "R12_queried_environment.json"

#: The three sources and the item names, in the approved order and wording (PA113 part 3).
GRID, COST, QUERIED = "Grid run records", "Cost-benchmark records", "Queried after the runs"
GRID_ROWS = [("Python", "environment.python"),
             ("Platform string (kernel and C library)", "environment.platform"),
             ("NumPy", "environment.libraries.numpy"),
             ("pandas", "environment.libraries.pandas"),
             ("SciPy", "environment.libraries.scipy"),
             ("scikit-learn", "environment.libraries.sklearn"),
             ("PyTorch", "environment.libraries.torch"),
             ("statsmodels", "environment.libraries.statsmodels"),
             ("XGBoost", "environment.libraries.xgboost"),
             ("SHAP", "environment.libraries.shap"),
             ("Matplotlib", "environment.libraries.matplotlib"),
             ("CUDA version of the PyTorch build", "environment.device.cuda_version")]
GPU_ITEM, GPU_METHOD = "GPU (TabCSDI runs)", "TabCSDI"
COST_ROWS = [("CPU", "cpu_model"), ("Logical cores", "logical_cores"), ("Memory", "memory_gb")]
QUERIED_ROWS = [("HyperImpute", "hyperimpute_version"), ("Operating system", "operating_system")]
#: Memory is printed in the form the readout gives for the approved text ("129 GB of memory").
MEMORY_UNIT = " GB"
CAPTION = "Software and hardware environment, with the source of each entry."
LABEL = "tab:environment"
HEADER = ["Item", "Value", "Source"]
#: First sentence: ruling H1-51; second sentence: PA113 part 3.
NOTE = ("Notes: each entry from the grid run records is identical in every record that stores it "
        "(all {n_all} records; for the GPU, the {n_gpu} TabCSDI records). The records do not store the version "
        "of HyperImpute or the release of the operating system; these two entries were queried after the runs, "
        "on the machine that holds the archived results, and are not run-time records.")


def _rel(p: Path) -> str:
    """A path relative to code_SNI when it lies there (taken before links are resolved), else its name."""
    p = Path(p).absolute()
    return p.relative_to(CODE_ROOT).as_posix() if p.is_relative_to(CODE_ROOT) else p.name


def load_readout(checks: Path, name: str) -> tuple:
    """(document, sha256) of one readout; its sha256 must be the one MANIFEST.sha256 lists, and every
    assertion it records must have held."""
    listed = {}
    for ln in (Path(checks) / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        h, n = ln.split("  ", 1)
        listed[n] = h
    b = (Path(checks) / name).read_bytes()
    h = hashlib.sha256(b).hexdigest()
    if listed.get(name) != h:
        raise ValueError(f"{name}: its sha256 is not the one MANIFEST.sha256 lists")
    d = json.loads(b)
    failed = [a.get("id") for a in d.get("assertions", []) if a.get("holds") is not True]
    if not d.get("assertions") or failed:
        raise ValueError(f"{name}: assertions that did not hold: {failed}")
    return d, h


def table_rows(r7: dict, r12: dict) -> tuple:
    """(rows, number of run records, number of records that store the GPU name)."""
    env = r7["tables"]["environment_values"]
    n_rec = next(a["detail"] for a in r7["assertions"] if a["id"] == "n")
    rows = []
    for item, key in GRID_ROWS:
        vals = env.get(key) or {}
        if len(vals) != 1 or sum(vals.values()) != n_rec:
            raise ValueError(f"{key}: {len(vals)} values over {sum(vals.values())} of {n_rec} run records; "
                             "the note says one value in every record")
        rows.append((item, next(iter(vals)), GRID))
    if env.get("environment.device.torch_version") != env["environment.libraries.torch"]:
        raise ValueError("the PyTorch version differs between the library and the device fields")

    dev = r7["tables"]["device_by_method"]
    if sum(v["records"] for v in dev.values()) != n_rec:
        raise ValueError("the methods' records do not add up to the run records")
    names = r7["facts"]["gpu_name"]["value"]
    own = dev.get(GPU_METHOD, {})
    others = {m: v.get("gpu_name", 0) for m, v in dev.items() if m != GPU_METHOD}
    if len(names) != 1 or sum(names.values()) != own.get("records") or own.get("gpu_name") != own.get("records") \
            or any(others.values()):
        raise ValueError(f"GPU name: {len(names)} values; {own.get('gpu_name')} of {own.get('records')} "
                         f"{GPU_METHOD} records; other methods {others}. The note says one value in the "
                         f"{GPU_METHOD} records and none elsewhere")
    gpu, n_gpu = next(iter(names.items()))
    rows.append((GPU_ITEM, gpu, GRID))

    f = r7["facts"]
    cost = {k: f[k] for _, k in COST_ROWS}
    if f["memory_gb"].get("rounding") != "half-up, whole GB" or not f["memory_gb"].get("printed"):
        raise ValueError("memory: the readout gives no printed whole-GB form")
    rows += [("CPU", str(cost["cpu_model"]["value"]), COST),
             ("Logical cores", str(cost["logical_cores"]["value"]), COST),
             ("Memory", f["memory_gb"]["printed"] + MEMORY_UNIT, COST)]

    for item, key in QUERIED_ROWS:
        v = str(r12["facts"][key]["value"]).strip()
        if not v:
            raise ValueError(f"{R12_NAME}: {key} is empty")
        rows.append((item, v, QUERIED))
    return rows, n_rec, n_gpu


def build(out_path: Path = OUT, checks: Path = CHECKS) -> Path:
    r7, h7 = load_readout(checks, R7_NAME)
    r12, h12 = load_readout(checks, R12_NAME)
    rows, n_rec, n_gpu = table_rows(r7, r12)
    df = pd.DataFrame(rows, columns=HEADER)
    note = NOTE.format(n_all=f"{n_rec:,}", n_gpu=f"{n_gpu:,}")
    tex = dataframe_to_tex(df, caption=CAPTION, label=LABEL, column_format="lll", header=HEADER,
                           style=TableStyle(environment="table", col_sep_pt=4.0, notes=(note,)))
    return write_tex(out_path, tex, provenance={
        "generator": "code_SNI/reporting/esm_environment.py",
        "input": (f"{_rel(Path(checks) / R7_NAME)} (sha256 {h7}); {_rel(Path(checks) / R12_NAME)} (sha256 {h12}); "
                  f"each checked against {_rel(Path(checks) / 'MANIFEST.sha256')}"),
        "date of the R12 query": r12["facts"]["query_date"]["value"],
        "code_SNI commit": runconfig.git_commit(),
    })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--checks-dir", type=Path, default=CHECKS)
    a = ap.parse_args()
    out = build(a.out, a.checks_dir)
    print(f"[OK] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
