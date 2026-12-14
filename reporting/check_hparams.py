"""Check the two hyperparameter tables against what the benchmark grid executed.

    python reporting/check_hparams.py [--tex reporting/out/tab_hparams.tex] [--grid results/P2_main_grid]

The check reads the typeset tables (the fragment that reporting/esm_sections.py --hparams writes), not the
generator's data, and compares every printed value with two things the generator does not use:

  (i)  the objects built the way the grid's run script builds them: experiments/run_grid.py _build, with
       the device it passes (configs/scheduling.yaml method_placement), then _apply_training_protocol.
       SNI's values are read from the configuration object, a baseline's from its implementation object,
       except use_gpu, which is the device the script requested (the implementation's own flag also
       depends on whether the machine running this check has CUDA). Nothing is fitted;
  (ii) the run records of the benchmark grid: the run_config.json of every run under results/P2_main_grid.
       The set of records must be exactly the grid's cells (experiments/run_grid.py cells, all datasets
       and methods, with the real-pattern condition). A printed setting is compared in every record of its
       method that stores it; the records store use_gpu and, for the methods whose early stopping the
       protocol disables, the configured epochs. Every printed setting that no record stores is listed.

Scope: the construction of the benchmark grid and its run records. Runs outside the grid, such as the
epoch-budget comparisons reported with the stopping-rule correction (TabCSDI at 800 epochs, the epoch
scans), are not in this scope; the SNI table prints the grid's 200 epochs.

Exit status 0 when every compared value is equal, 1 when any differs, 2 when the tables or the records
cannot be read as expected. CUDA is hidden before anything imports torch.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""   # building the objects must not touch a GPU

import argparse                                                   # noqa: E402
import ast                                                        # noqa: E402
import collections                                                # noqa: E402
import json                                                       # noqa: E402
import re                                                         # noqa: E402
import sys                                                        # noqa: E402
from pathlib import Path                                          # noqa: E402

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from reporting.latex import display_name                           # noqa: E402

TEX = CODE_ROOT / "reporting" / "out" / "tab_hparams.tex"
GRID = CODE_ROOT / "results" / "P2_main_grid"
LABELS = {"SNI": r"\label{tab:hparams_sni}", "baselines": r"\label{tab:hparams_baselines}"}
#: printed setting -> where a run record stores it
RECORD_FIELDS = {"use_gpu": ("params", "use_gpu"), "epochs": ("params", "epochs_configured")}


class Unreadable(Exception):
    """The tables or the records are not in the expected form."""


# ----------------------------------------------------------------------------------------------- tables
def _unescape(s: str) -> str:
    s = s.strip()
    for wrap in (r"\texttt", r"\codeid"):
        while s.startswith(wrap + "{") and s.endswith("}"):
            s = s[len(wrap) + 1:-1].strip()
    s = re.sub(r"\\codeid\{([^{}]*)\}", r"\1", s)
    return s.replace(r"\_", "_")


def parse_value(s: str):
    """A printed value as a Python value: powers of ten, booleans, integers, floats, lists, strings."""
    s = s.strip()
    m = re.fullmatch(r"\$(?:(-?\d+(?:\.\d+)?)\\times)?10\^\{(-?\d+)\}\$", s)
    if m:
        return float(f"{m.group(1) or 1}e{m.group(2)}")
    s = _unescape(s)
    if s in ("True", "False"):
        return s == "True"
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d*(?:e-?\d+)?|-?\d+e-?\d+", s):
        return float(s)
    if s.startswith("[") and s.endswith("]"):
        return ast.literal_eval(s)
    return s


def _body_rows(tex: str, label: str) -> list[list[str]]:
    lines = tex.splitlines()
    try:
        i = lines.index(label)
        top = lines.index(r"\toprule", i)
        bottom = lines.index(r"\bottomrule", top)
    except ValueError as exc:
        raise Unreadable(f"{label}: table not found ({exc})") from None
    rows = []
    for ln in lines[top + 1:bottom]:
        if ln == r"\midrule":
            continue
        if not ln.endswith(r"\\"):
            raise Unreadable(f"{label}: row without a line end: {ln[:80]}")
        rows.append([c.strip() for c in ln[:-2].split(" & ")])
    return rows[1:]                       # the first row is the header


def read_tables(tex: str, methods: list[str]) -> dict[str, dict]:
    """{method: {setting: value}} as printed; "SNI" is the SNI table."""
    out = {"SNI": {}}
    for cells in _body_rows(tex, LABELS["SNI"]):
        if len(cells) != 2:
            raise Unreadable(f"SNI table: {len(cells)} cells in {cells}")
        if cells[0].startswith(r"\textit{"):
            continue                      # group heading
        out["SNI"][_unescape(cells[0])] = parse_value(cells[1])
    names = {display_name(m): m for m in methods}
    for cells in _body_rows(tex, LABELS["baselines"]):
        if len(cells) != 2 or cells[0] not in names:
            raise Unreadable(f"baseline table: unexpected row {cells}")
        settings = {}
        if cells[1] != "---":
            for part in re.split(r", (?=(?:\\codeid\{[^{}]*\}|[A-Za-z][A-Za-z0-9_]*)=)", cells[1]):
                key, _, val = part.partition("=")
                settings[_unescape(key)] = parse_value(val)
        out[names[cells[0]]] = settings
    return out


# ----------------------------------------------------------------------------------------- construction
def construct(methods: list[str]) -> dict:
    """The objects the grid's run script builds, one per method (seed 0; no table is read)."""
    import types

    import torch
    from experiments import run_grid as rg
    if torch.cuda.device_count() != 0:
        raise Unreadable("CUDA is visible although it was hidden before torch was imported")
    placement = rg._cfg("scheduling")["method_placement"]
    schema = types.SimpleNamespace(categorical_vars=[], continuous_vars=["x"])
    built = {}
    for m in methods:
        imp, is_sni = rg._build(m, schema, 0, placement[m] == "gpu")
        rg._apply_training_protocol(m, imp, is_sni)
        built[m] = (imp, is_sni)
    return built


def executed(obj, is_sni: bool, key: str):
    if is_sni:
        v = getattr(obj.cfg, key)
    elif key == "use_gpu":
        v = obj.use_gpu
    else:
        v = getattr(obj._impl, key)
    return list(v) if isinstance(v, tuple) else v


def _same(a, b) -> bool:
    return type(a) is type(b) and a == b


def compare_construction(printed: dict, built: dict) -> tuple[int, list[str]]:
    n, diffs = 0, []
    for m, settings in printed.items():
        obj, is_sni = built[m]
        for k, v in settings.items():
            n += 1
            try:
                got = executed(obj, is_sni, k)
            except AttributeError:
                diffs.append(f"{m} {k}: printed {v!r}; the constructed object has no such setting")
                continue
            if not _same(got, v):
                diffs.append(f"{m} {k}: printed {v!r}, constructed {got!r}")
    return n, diffs


# -------------------------------------------------------------------------------------------- records
def grid_tags() -> set[str]:
    """The run directories of the benchmark grid, as experiments/run_grid.py names them."""
    from experiments import run_grid as rg
    datasets = list(rg._cfg("datasets")["datasets"])
    methods = list(rg._cfg("scheduling")["method_placement"])
    return {(f"{d}_{mech}_{rg._rate_tag(r)}_{m}_s{s}" if r is not None else f"{d}_{mech}_{m}_s{s}")
            for m, d, mech, r, s in rg.cells(datasets, methods, True)}


def read_records(grid: Path) -> dict[str, dict]:
    return {p.name: json.loads((p / "run_config.json").read_text())
            for p in sorted(grid.iterdir()) if (p / "run_config.json").is_file()}


_ABSENT = object()


def _field(rec: dict, path: tuple):
    d = rec
    for part in path:
        if not isinstance(d, dict) or part not in d:
            return _ABSENT
        d = d[part]
    return d


def compare_records(printed: dict, records: dict[str, dict], expected: set[str]):
    """(differences, {(method, setting): records compared}, {method: settings no record stores})."""
    if set(records) != expected:
        raise Unreadable(f"run records: {len(records)} found, {len(expected)} grid cells; "
                         f"missing {sorted(expected - set(records))[:5]}, "
                         f"extra {sorted(set(records) - expected)[:5]}")
    by_method = collections.defaultdict(list)
    for tag, rec in records.items():
        by_method[rec.get("method")].append((tag, rec))
    diffs, compared, unstored = [], {}, collections.defaultdict(list)
    for m, settings in printed.items():
        recs = by_method.get(m, [])
        if not recs:
            raise Unreadable(f"no run record for {m}")
        for k, v in settings.items():
            where = RECORD_FIELDS.get(k)
            vals = [] if where is None else [(tag, x) for tag, rec in recs
                                             if (x := _field(rec, where)) is not _ABSENT]
            if not vals:
                unstored[m].append(k)
                continue
            if len(vals) != len(recs):
                diffs.append(f"{m} {k}: stored in {len(vals)} of {len(recs)} records")
            bad = [(tag, x) for tag, x in vals if not _same(x, v)]
            if bad:
                diffs.append(f"{m} {k}: printed {v!r}; {len(bad)} records differ, e.g. {bad[0][0]}: "
                             f"{bad[0][1]!r}")
            compared[(m, k)] = len(vals)
    return diffs, compared, dict(unstored)


# ----------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex", default=str(TEX))
    ap.add_argument("--grid", default=str(GRID))
    a = ap.parse_args(argv)
    try:
        from experiments import run_grid as rg
        methods = list(rg._cfg("scheduling")["method_placement"])
        printed = read_tables(Path(a.tex).read_text(), [m for m in methods if m != "SNI"])
        missing = sorted(set(methods) - set(printed))
        if missing:
            raise Unreadable(f"methods without a row: {missing}")
        n_sni, n_base = len(printed["SNI"]), sum(len(v) for k, v in printed.items() if k != "SNI")
        print(f"check_hparams: {n_sni} SNI settings and {n_base} baseline settings read from {a.tex}")
        n, d1 = compare_construction(printed, construct(list(printed)))
        print(f"construction (experiments/run_grid.py _build, _apply_training_protocol): "
              f"{n} compared, {len(d1)} differ")
        records = read_records(Path(a.grid))
        d2, compared, unstored = compare_records(printed, records, grid_tags())
    except Unreadable as exc:
        print(f"check_hparams: CANNOT CHECK: {exc}", file=sys.stderr)
        return 2
    print(f"run records: {len(records)} read, exactly the grid's cells; "
          + "; ".join(f"{m} {k} in {c}" for (m, k), c in sorted(compared.items()))
          + f"; {len(d2)} differ")
    print(f"printed settings that no run record stores ({sum(len(v) for v in unstored.values())}): "
          + "; ".join(f"{m}: {', '.join(v)}" for m, v in unstored.items()))
    for d in d1 + d2:
        print(f"  DIFFERS: {d}", file=sys.stderr)
    if d1 or d2:
        print(f"check_hparams: FAILED, {len(d1) + len(d2)} differences", file=sys.stderr)
        return 1
    print("check_hparams: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
