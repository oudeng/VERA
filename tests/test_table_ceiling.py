"""The reliability-ceiling note must state only what its inputs support.

Synthetic inputs in a temporary directory; no result file is read and nothing is written outside the
temporary directory. The generator is loaded from its path.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parent.parent
OBJECTS = ["SNI-D", "P", "MissForest-importance", "SHAP-on-MissForest",
           "Permutation-on-MissForest"]


@pytest.fixture(scope="module")
def tc():
    spec = importlib.util.spec_from_file_location(
        "table_ceiling", CODE_ROOT / "reporting" / "table_ceiling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# row- and matrix-level attainments; two cells rise, eight fall
ATT = {"MIMIC": {"SNI-D": (0.3460, 0.2937), "P": (0.3536, 0.3476),
                 "MissForest-importance": (0.3687, 0.3668),
                 "SHAP-on-MissForest": (0.2652, 0.1627),
                 "Permutation-on-MissForest": (0.2904, 0.3882)},
       "eICU": {"SNI-D": (0.4865, 0.4016), "P": (0.5628, 0.4806),
                "MissForest-importance": (0.5747, 0.4436),
                "SHAP-on-MissForest": (0.5890, 0.6218),
                "Permutation-on-MissForest": (0.5938, 0.4499)}}
RHO = {"MIMIC": {"SNI-D": 0.2446, "P": 0.25, "MissForest-importance": 0.2607,
                 "SHAP-on-MissForest": 0.1875,
                 "Permutation-on-MissForest": 0.2054},
       "eICU": {"SNI-D": 0.3643, "P": 0.4214, "MissForest-importance": 0.4304,
                "SHAP-on-MissForest": 0.4411,
                "Permutation-on-MissForest": 0.4446}}


def inputs():
    def block(ds, i):
        b = {"r_xx": 0.8, "rho_AA": 0.4, "ceiling": 0.7,
             "ceiling_ci95": [0.6, 0.8]}
        for o in OBJECTS:
            a = ATT[ds][o][i]
            b[o] = {"rho_XA": RHO[ds][o], "attainment": a,
                    "attainment_ci95": [a - 0.1, a + 0.1]}
        return b
    ceil = {ds: {"row": block(ds, 0), "matrix": block(ds, 1)}
            for ds in ATT}
    tf = {"faithfulness_rho_medians_15seed": {
        "MIMIC": {"SNI-D": {"rho_median": 0.2893}, "TAP": {"rho_median": 0.2839}},
        "eICU": {"SNI-D": {"rho_median": 0.3643}, "TAP": {"rho_median": 0.4018}}}}
    summary = {ds: {o: {"rho_median": RHO[ds][o]} for o in OBJECTS[2:]}
               for ds in ATT}
    summary["eICU"]["SHAP-on-MissForest"]["rho_median"] = 0.441
    return ceil, tf, summary


def run(tc, tmp_path, ceil, tf, summary, name="t.tex"):
    paths = []
    for nm, obj in (("c.json", ceil), ("tf.json", tf), ("s.json", summary)):
        p = tmp_path / nm
        p.write_text(json.dumps(obj))
        paths.append(p)
    out = tc.build(tmp_path / name, *paths)
    return out.read_text()


def test_note_states_the_computed_facts(tc, tmp_path):
    txt = run(tc, tmp_path, *inputs())
    assert "five-seed values rather than the fifteen-seed medians" in txt
    assert ("It lowers the attainment in eight of the ten object--table "
            "cells and raises it in two (Permutation-on-MF on MIMIC, 29\\% "
            "to 39\\%; SHAP-on-MF on eICU, 59\\% to 62\\%)") in txt
    assert "reaches 29\\% to 49\\% of it" in txt
    assert "caliber" not in txt.lower()


def test_mf_row_that_differs_from_the_main_table_is_refused(tc, tmp_path):
    ceil, tf, summary = inputs()
    summary["MIMIC"]["SHAP-on-MissForest"]["rho_median"] = 0.19
    with pytest.raises(ValueError):
        run(tc, tmp_path, ceil, tf, summary)


def test_a_cell_that_does_not_move_is_refused(tc, tmp_path):
    ceil, tf, summary = inputs()
    ceil["eICU"]["matrix"]["P"]["attainment"] = ceil["eICU"]["row"]["P"]["attainment"]
    with pytest.raises(ValueError):
        run(tc, tmp_path, ceil, tf, summary)


def test_no_raised_cell_is_refused(tc, tmp_path):
    ceil, tf, summary = inputs()
    for ds, o in (("MIMIC", "Permutation-on-MissForest"),
                  ("eICU", "SHAP-on-MissForest")):
        ceil[ds]["matrix"][o]["attainment"] = ceil[ds]["row"][o]["attainment"] - 0.01
    with pytest.raises(ValueError):
        run(tc, tmp_path, ceil, tf, summary)


def test_range_follows_the_data(tc, tmp_path):
    ceil, tf, summary = inputs()
    ceil["MIMIC"]["matrix"]["SNI-D"]["attainment"] = 0.336
    txt = run(tc, tmp_path, ceil, tf, summary)
    assert "reaches 34\\% to 49\\% of it" in txt


def test_bare_point_estimate_still_refused(tc, tmp_path):
    ceil, tf, summary = inputs()
    bad = copy.deepcopy(ceil)
    del bad["MIMIC"]["row"]["SNI-D"]["attainment_ci95"]
    with pytest.raises(ValueError):
        run(tc, tmp_path, bad, tf, summary)
