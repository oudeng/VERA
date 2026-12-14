"""The stability table's note on SNI D restricted to the kept rows must print bounds that hold and the one
ordering that changes.

Pure cases for the bound and the ordering comparison; one case builds the table into a temporary directory
from the feature-by-feature matrices and summary files behind it (no data table is read) and checks each
printed bound against the value it bounds.
"""

from __future__ import annotations

import re
from decimal import Decimal

import pytest


def test_bounds_hold_after_printing():
    from reporting.table_fiveway_stability import _at_most
    assert _at_most(Decimal("0.01198")) == "0.012"
    assert _at_most(Decimal("0.0141")) == "0.015"
    assert _at_most(Decimal("0.0045")) == "0.005"
    assert _at_most(Decimal("0.0358")) == "0.036"
    assert _at_most(Decimal("0.012")) == "0.012"


def test_ordering_changes_are_all_found():
    from reporting.table_fiveway_stability import _ordering_changes
    sni = {"T": {"all": {"rho_mean": Decimal("0.5"), "rho_min": Decimal("0.4"),
                         "j3_mean": Decimal("0.8"), "tap_mean": Decimal("0.7")},
                 "kept": {"rho_mean": Decimal("0.5"), "rho_min": Decimal("0.4"),
                          "j3_mean": Decimal("0.6"), "tap_mean": Decimal("0.7")}}}
    others = {"T": {"A": {"rho_mean": Decimal("0.9"), "rho_min": Decimal("0.9"),
                          "j3_mean": Decimal("0.7"), "tap_mean": None},
                    "B": {"rho_mean": Decimal("0.1"), "rho_min": Decimal("0.1"),
                          "j3_mean": Decimal("0.6"), "tap_mean": Decimal("0.7")}}}
    assert _ordering_changes(sni, others) == [("T", "j3_mean", "A", 1, -1), ("T", "j3_mean", "B", 1, 0)]


def test_note_bounds_the_recomputed_changes(tmp_path):
    from reporting import table_fiveway_stability as t
    r = t._rows_kept()
    tex = t.build(tmp_path / "tab.tex").read_text()
    m = re.search(r"changes its mean stability by at most ([0-9.]+) and its minimum by at most ([0-9.]+), "
                  r"its top-3 Jaccard by at most ([0-9.]+) and its agreement with \\TAP\{\} by at most ([0-9.]+)\.",
                  tex)
    assert m, "the sentence on the kept rows is missing"
    for printed, key in zip(m.groups(), t.METRICS):
        assert Decimal(printed) >= r["max_change"][key], key
    assert tex.count("One ordering changes") == 1
    assert f"cover all {r['n_all']} feature rows" in tex and f"same {r['n_kept']} rows" in tex
    assert r["n_kept"] < r["n_all"]
