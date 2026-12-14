"""The environment table must print what the two readouts say and refuse what the note would misstate.

Builds into a temporary directory from copies of the two readouts (summary files; no run record and no data
table is read); a refusal case edits a copy and rewrites the copy's MANIFEST.sha256, so that it is the content
check that refuses, not the hash check.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from reporting import esm_environment as ee


def _copy(tmp: Path) -> Path:
    d = tmp / "checks"
    d.mkdir()
    for n in (ee.R7_NAME, ee.R12_NAME):
        shutil.copy2(ee.CHECKS / n, d / n)
    _manifest(d)
    return d


def _manifest(d: Path) -> None:
    (d / "MANIFEST.sha256").write_text("".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n"
                                               for n in sorted((ee.R7_NAME, ee.R12_NAME))))


def _edit(d: Path, name: str, fn) -> None:
    doc = json.loads((d / name).read_text())
    fn(doc)
    (d / name).write_text(json.dumps(doc))
    _manifest(d)


def test_rows_sources_and_note(tmp_path):
    d = _copy(tmp_path)
    tex = ee.build(tmp_path / "tab.tex", d).read_text()
    r7 = json.loads((d / ee.R7_NAME).read_text())
    r12 = json.loads((d / ee.R12_NAME).read_text())
    rows, n_rec, n_gpu = ee.table_rows(r7, r12)
    assert [r[0] for r in rows] == [i for i, _ in ee.GRID_ROWS] + [ee.GPU_ITEM] + [i for i, _ in ee.COST_ROWS] \
        + [i for i, _ in ee.QUERIED_ROWS]
    assert [r[2] for r in rows] == [ee.GRID] * 13 + [ee.COST] * 3 + [ee.QUERIED] * 2
    assert rows[-2][1] == r12["facts"]["hyperimpute_version"]["value"]
    assert rows[-1][1] == r12["facts"]["operating_system"]["value"]
    assert n_rec == 2565 and n_gpu == 285
    assert ("Notes: each entry from the grid run records is identical in every record that stores it "
            "(all 2,565 records; for the GPU, the 285 TabCSDI records).") in tex
    assert r"\caption{Software and hardware environment, with the source of each entry.}" in tex
    assert r"\label{tab:environment}" in tex and "Item & Value & Source" in tex


def test_a_wrong_hash_is_refused(tmp_path):
    d = _copy(tmp_path)
    (d / ee.R12_NAME).write_text((d / ee.R12_NAME).read_text() + " ")
    with pytest.raises(ValueError, match="MANIFEST"):
        ee.build(tmp_path / "tab.tex", d)
    assert not (tmp_path / "tab.tex").exists()


def test_a_second_value_in_the_records_is_refused(tmp_path):
    d = _copy(tmp_path)
    _edit(d, ee.R7_NAME, lambda doc: doc["tables"]["environment_values"]["environment.libraries.numpy"].update(
        {"2.2.5": 2564, "2.2.6": 1}))
    with pytest.raises(ValueError, match="one value in every record"):
        ee.build(tmp_path / "tab.tex", d)


def test_a_gpu_name_in_another_method_is_refused(tmp_path):
    d = _copy(tmp_path)
    _edit(d, ee.R7_NAME, lambda doc: doc["tables"]["device_by_method"]["GAIN"].update({"gpu_name": 1}))
    with pytest.raises(ValueError, match="none elsewhere"):
        ee.build(tmp_path / "tab.tex", d)


def test_an_empty_queried_value_is_refused(tmp_path):
    d = _copy(tmp_path)
    _edit(d, ee.R12_NAME, lambda doc: doc["facts"]["operating_system"].update({"value": " "}))
    with pytest.raises(ValueError, match="empty"):
        ee.build(tmp_path / "tab.tex", d)


def test_a_failed_assertion_is_refused(tmp_path):
    d = _copy(tmp_path)
    _edit(d, ee.R12_NAME, lambda doc: doc["assertions"][0].update({"holds": False}))
    with pytest.raises(ValueError, match="did not hold"):
        ee.build(tmp_path / "tab.tex", d)
