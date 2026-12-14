"""The mechanism specification must print what the grid executed and nothing an imputer never saw.

The fragment is built into a temporary directory from the real configuration, the frozen mask metadata and
the run-directory names of the benchmark grid; no table and no mask array is read, and reporting/out is not
touched. A second case feeds the generator a specification in which a downstream target drives another
column's missingness and expects a refusal.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import yaml

CODE_ROOT = Path(__file__).resolve().parent.parent


def _generator(tmp_path, monkeypatch):
    from reporting import esm_sections as es
    monkeypatch.setattr(es, "OUT", tmp_path)
    return es


def test_fragment_prints_the_executed_mechanisms(tmp_path, monkeypatch):
    tex = _generator(tmp_path, monkeypatch).gen_missingness().read_text()
    datasets = yaml.safe_load((CODE_ROOT / "configs" / "datasets.yaml").read_text())["datasets"]
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, re.S)
    assert len(tables) == 2 * len(datasets)
    for t in tables:
        caption = re.search(r"\\caption\{([^}]*)\}", t).group(1)
        mnar = " MNAR " in caption
        rows = t.split(r"\midrule")[1].split(r"\bottomrule")[0]
        assert (r"\textit{default}" in rows) is not mnar, caption
        assert ("dagger" in rows) is mnar, caption
        assert t.count("No entry of its own in the specification file") == int(mnar), caption
        assert ("listed for completeness" in t) is (mnar and caption.startswith("CDC2022 ")), caption
    for name, block in datasets.items():
        target = re.escape(block["downstream_target"].replace("_", r"\_"))
        assert not re.search(r"\\texttt\{(\\codeid\{)?" + target + r"\}", tex), name
    first_table = tex.index(r"\subsubsection*")
    assert 0 < tex.index("How to read this section.") < tex.index("of every table") < first_table


def test_drawn_cells_are_set_with_a_minus_and_one_mark(tmp_path, monkeypatch):
    es = _generator(tmp_path, monkeypatch)
    assert es._half_up2(0.125) == "0.13" and es._half_up2(-0.2) == "-0.20"
    assert es._cell_num("-0.87", r"^{\dagger}") == r"$-0.87^{\dagger}$"
    assert es._cell_num("0.87", r"^{\dagger}") == r"0.87$^{\dagger}$"
    assert es._cell_num("-0.87") == r"$-0.87$"


def test_a_target_that_drives_missingness_is_refused(tmp_path, monkeypatch):
    es = _generator(tmp_path, monkeypatch)
    real = es._cfg
    datasets = real("datasets")["datasets"]
    name = next(iter(datasets))

    def cfg(which):
        out = real(which)
        if which == "missingness":
            out = copy.deepcopy(out)
            mar = out["profiles"]["clinical_v1"]["datasets"][name]["MAR"]["mar"]
            mar["default"]["drivers"] = list(mar["default"]["drivers"]) + [datasets[name]["downstream_target"]]
        return out

    monkeypatch.setattr(es, "_cfg", cfg)
    with pytest.raises(ValueError, match="drives another column"):
        es.gen_missingness()
    assert not list(tmp_path.iterdir())
