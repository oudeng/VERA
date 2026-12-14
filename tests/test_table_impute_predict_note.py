"""The downstream table's note on the two panels must state only what readout R10 supports.

Synthetic readouts in memory; no result file is read and nothing is written. The generator is loaded
from its path. (Its own --selftest writes a file under /tmp and the table under reporting/out, so the
note's logic is tested here instead.)
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tip():
    spec = importlib.util.spec_from_file_location(
        "table_impute_predict", CODE_ROOT / "reporting" / "table_impute_predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def r10(lo=12, hi=18, test=570, printed=("2.1", "3.2")):
    return {"assertions": [{"id": k, "holds": True}
                           for k in ("seeds", "rows", "same_count", "shares")],
            "facts": {"test_stays": {"value": test},
                      "overlap_range": {"value": [lo, hi]},
                      "overlap_share_range": {"value": list(printed),
                                              "printed": list(printed)}}}


def test_sentences(tip):
    assert tip.overlap_note(r10()) == (
        r"Panel A is split by stay; 2.1\%--3.2\% of the test stays in a split belong to a "
        r"patient with a stay in the training block. The Panel B label is derived from "
        r"measurements that are themselves imputed features.")


def test_half_up_from_counts(tip):
    # 9/400 = 2.25% exactly: half up gives 2.3 (round-half-even would give 2.2)
    assert r"0.8\%--2.3\%" in tip.overlap_note(r10(lo=3, hi=9, test=400, printed=("0.8", "2.3")))
    with pytest.raises(ValueError):
        tip.overlap_note(r10(lo=3, hi=9, test=400, printed=("0.8", "2.2")))


@pytest.mark.parametrize("change", ["failed", "missing", "printed", "zero", "order"])
def test_refusals(tip, change):
    d = r10()
    if change == "failed":
        d["assertions"][2]["holds"] = False
    elif change == "missing":
        d["assertions"] = d["assertions"][:-1]
    elif change == "printed":
        d["facts"]["overlap_share_range"]["printed"] = ["2.1", "3.1"]
    elif change == "zero":
        d = r10(lo=0, printed=("0.0", "3.2"))
    elif change == "order":
        d = r10(lo=18, hi=12, printed=("3.2", "2.1"))
    with pytest.raises(ValueError):
        tip.overlap_note(copy.deepcopy(d))
