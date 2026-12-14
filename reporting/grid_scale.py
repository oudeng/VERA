"""Grid-scale sentence for Methods (P5 SS1.2): every numeric component is
derived from run_grid.cells() -- the same enumeration the workers ran --
and asserted against the on-disk artifact census before a word is emitted.

The run records themselves (results/P2_main_grid/*/run_config.json: method,
inputs.dataset, inputs.mechanism, inputs.rate, seeds.run) must be exactly the
enumerated runs, and the design the sentence states is asserted table by table
on them: the tables outside run_grid.SLIM carry every mechanism at every rate,
each SLIM table carries only its own mechanisms and rates, every cell holds one
run per imputer and seed, the real-pattern condition is on the SLIM table only,
and that table has no MNAR run (the sentence of PA41 relies on this). The
counts of tables and mechanisms the sentence spells out are looked up, not
assumed.

    PYTHONHASHSEED=2025 python reporting/grid_scale.py [--selftest]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
for p in (str(CODE_ROOT), str(CODE_ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import runconfig                                    # noqa: E402
from reporting.latex import write_tex                           # noqa: E402

GRID = CODE_ROOT / "results" / "P2_main_grid"
#: The two counts the sentence spells out ("Six tables carry three simulated
#: mechanisms"); a count without an entry here refuses the build.
SPELLED_CAP = {6: "Six"}
SPELLED = {3: "three"}


def enumerate_grid():
    import run_grid as rg
    ds_cfg = rg._cfg("datasets")["datasets"]
    placement = rg._cfg("scheduling")["method_placement"]
    methods = list(placement)                       # all nine, both queues
    todo = rg.cells(list(ds_cfg), methods, True)
    synth = [c for c in todo if c[2] != "REAL_PATTERN"]
    rp = [c for c in todo if c[2] == "REAL_PATTERN"]
    info = {
        "n_total": len(todo),
        "n_methods": len(methods),
        "datasets": list(ds_cfg),
        "n_datasets": len(ds_cfg),
        "mechs": sorted({c[2] for c in synth}),
        "rates": sorted({c[3] for c in synth}),
        "n_seeds": len({c[4] for c in todo}),
        "slim": dict(rg.SLIM),
        "n_rp": len(rp),
        "rp_dataset": sorted({c[1] for c in rp}),
        "todo": todo,
        "mechanisms": list(rg.MECHANISMS),
        "all_rates": list(rg.RATES),
    }
    return info


def records_on_disk(grid: Path = GRID) -> list:
    """(method, dataset, mechanism, rate, seed) of every grid run record."""
    out = []
    for p in sorted(Path(grid).glob("*/run_config.json")):
        r = json.loads(p.read_text())
        i = r["inputs"]
        out.append((r["method"], i["dataset"], i["mechanism"], i["rate"], r["seeds"]["run"]))
    return out


def check_design(info: dict, recs: list) -> dict:
    """The design the sentence states, asserted on the run records; returns the counts it prints."""
    if Counter(recs) != Counter(info["todo"]):
        raise ValueError("the run records are not exactly the enumerated runs")
    if len(info["slim"]) != 1:
        raise ValueError(f"the sentence names one reduced table; run_grid.SLIM has {len(info['slim'])}")
    slim_ds = next(iter(info["slim"]))
    if any(c[1] == slim_ds and c[2] == "MNAR" for c in recs):
        raise ValueError(f"the records hold an MNAR run on {slim_ds}")
    synth = [c for c in recs if c[2] != "REAL_PATTERN"]
    rp = [c for c in recs if c[2] == "REAL_PATTERN"]
    per_cell = info["n_methods"] * info["n_seeds"]
    full, reduced = [], {}
    for d in info["datasets"]:
        cell = Counter((c[2], c[3]) for c in synth if c[1] == d)
        mechs, rates = {m for m, _ in cell}, {r for _, r in cell}
        if len(cell) != len(mechs) * len(rates) or set(cell.values()) != {per_cell}:
            raise ValueError(f"{d}: the cells are not a full mechanism-by-rate cross of {per_cell} runs each")
        if mechs == set(info["mechanisms"]) and rates == set(info["all_rates"]):
            full.append(d)
        else:
            reduced[d] = (mechs, rates)
    if reduced != {d: (set(v["mechanisms"]), set(v["rates"])) for d, v in info["slim"].items()}:
        raise ValueError(f"tables with a reduced design {sorted(reduced)}; run_grid.SLIM names {sorted(info['slim'])}")
    if {c[1] for c in rp} != {slim_ds} or len(rp) != per_cell:
        raise ValueError(f"the real-pattern condition: {len(rp)} runs on {sorted({c[1] for c in rp})}")
    if len(synth) + len(rp) != len(recs):
        raise ValueError("runs outside the simulated and real-pattern conditions")
    return {"n_full": len(full), "n_synth": len(synth), "n_rp": len(rp), "slim_ds": slim_ds}


def build(out_path: Path) -> Path:
    info = enumerate_grid()
    n_disk = len(list(GRID.glob("*/metrics_summary.json")))
    assert n_disk == info["n_total"], \
        f"enumeration {info['n_total']} != on-disk census {n_disk}"
    assert info["mechs"] == ["MAR", "MCAR", "MNAR"], info["mechs"]
    recs = records_on_disk()
    d = check_design(info, recs)
    slim_ds = d["slim_ds"]
    assert info["rp_dataset"] == [slim_ds], info["rp_dataset"]
    if d["n_full"] not in SPELLED_CAP or len(info["mechanisms"]) not in SPELLED:
        raise ValueError(f"no spelled-out form for {d['n_full']} tables or {len(info['mechanisms'])} mechanisms")
    slim_rates = info["slim"][slim_ds]["rates"]
    if len(slim_rates) != 1 or len(info["slim"][slim_ds]["mechanisms"]) != 2:
        raise ValueError("the sentence names two mechanisms at one rate for the reduced table")
    pct = [f"{int(round(r * 100))}\\%" for r in sorted(info["all_rates"])]
    rates_text = ", ".join(pct[:-1]) + " and " + pct[-1]
    ds_names = ", ".join(info["datasets"][:4])
    n_uci = info["n_datasets"] - 4
    body = (
        f"The benchmark grid comprises {len(recs):,} runs of "                    # % src: records == cells()
        f"{info['n_methods']} imputers on {info['n_datasets']} tables "
        f"({ds_names}, and {n_uci} standard UCI tables), with "
        f"{info['n_seeds']} seeds per cell. "
        f"{SPELLED_CAP[d['n_full']]} tables carry {SPELLED[len(info['mechanisms'])]} "
        f"simulated mechanisms ({', '.join(info['mechanisms'])}) at {rates_text} "
        f"missingness; {slim_ds} carries {' and '.join(info['slim'][slim_ds]['mechanisms'])} "
        f"at {int(round(slim_rates[0] * 100))}\\% only. These are {d['n_synth']:,} runs; "
        f"a real-pattern-inspired condition on {slim_ds} adds {d['n_rp']}.\n"
        f"% src: run_grid.cells() enumeration, asserted == the run records "
        f"({len(recs)} run_config.json) and == on-disk census ({n_disk} metrics_summary.json); "
        f"design asserted per table, no {slim_ds} MNAR run\n")
    return write_tex(out_path, body, provenance={
        "generator": "reporting/grid_scale.py",
        "input": ("run_grid.cells(); results/P2_main_grid/*/run_config.json (method, inputs.dataset, "
                  "inputs.mechanism, inputs.rate, seeds.run); results/P2_main_grid/*/metrics_summary.json (count)"),
        "code_SNI commit": runconfig.git_commit()})


def _selftest() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    info = enumerate_grid()
    check(info["n_total"] == 2565, "enumeration totals 2565 (9 methods)")
    check(info["n_methods"] == 9 and info["n_datasets"] == 7,
          "9 methods, 7 datasets")
    check(info["n_seeds"] == 5 and info["n_rp"] == 45,
          "5 seeds; real-pattern block 45 (9 methods x 5 seeds)")
    check(info["slim"] == {"CDC2022": {"mechanisms": ["MCAR", "MAR"],
                                       "rates": [0.3]}},
          "SLIM clause matches the committed grid design")
    n_disk = len(list(GRID.glob("*/metrics_summary.json")))
    check(n_disk == info["n_total"], "on-disk census equals enumeration")
    recs = records_on_disk()
    d = check_design(info, recs)
    check(d == {"n_full": 6, "n_synth": 2520, "n_rp": 45, "slim_ds": "CDC2022"},
          "run records: six full tables, 2520 simulated runs, 45 real-pattern runs, CDC2022 reduced")

    def refused(todo_extra, recs_extra):
        alt = dict(info, todo=info["todo"] + todo_extra)
        try:
            check_design(alt, recs + recs_extra)
        except ValueError:
            return True
        return False
    fake = [("GAIN", "CDC2022", "MNAR", 0.3, 1)]
    check(refused(fake, fake), "an MNAR run on CDC2022 is refused")
    check(refused([], fake), "a record that is not an enumerated run is refused")
    check(refused([("GAIN", "AutoMPG", "MAR", 0.7, 1)], [("GAIN", "AutoMPG", "MAR", 0.7, 1)]),
          "a cell outside the full cross is refused")
    print("[SELFTEST " + ("PASS]" if ok else "FAIL]"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CODE_ROOT / "reporting" / "out"
                                         / "grid_scale.tex"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    out = build(Path(a.out))
    print(f"[OK] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
