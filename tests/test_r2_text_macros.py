"""The macros for the new hand-written text must say what the summary files say, and every refusal must fire.

Builds into a temporary directory from the summary files in results/ (readouts R1-R3 and R5-R11 and four summary
files; no run record and no data table is read). Refusal cases edit an in-memory copy of the loaded files; the
file-level cases edit copies in a temporary directory, and one of them rewrites the copy's MANIFEST.sha256, so
that it is the assertion check that refuses, not the hash check.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from reporting import r2_text_macros as rm

DEFINED = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", flags=re.M)


@pytest.fixture(scope="module")
def docs():
    return rm.load(rm.RESULTS)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out, book = rm.build(tmp_path_factory.mktemp("macros") / "r2_text_macros.tex")
    return out.read_text(encoding="utf-8"), book


def test_every_macro_is_written_once(built):
    text, book = built
    defined = DEFINED.findall(text)
    assert [n for n, _ in defined] == [m[0] for m in book.macros]
    assert len({n for n, _ in defined}) == len(defined)


def test_no_name_of_another_fragment_is_reused(built):
    text, _ = built
    names = {n for n, _ in DEFINED.findall(text)}
    assert not names & rm.existing_macro_names(rm.OUT.parent, rm.OUT.name)


def test_every_macro_names_its_file_digest_and_key(built):
    lines = built[0].splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}", ln)
        if m:
            assert re.fullmatch(rf"% {m[1]}: results/\S+ sha256 [0-9a-f]{{64}}; key: .+", lines[i - 1]), lines[i - 1]


def test_signed_values_are_boxed_minus_or_plus(built):
    for name, value in DEFINED.findall(built[0]):
        assert value[:1] not in "+-", name
        if "$" in value:
            assert re.fullmatch(r"\\mbox\{\$[+-][0-9.]+\$\}", value), (name, value)


def test_statements_are_listed(built):
    text, book = built
    assert len(book.words) == text.count("% asserted (results/")


@pytest.mark.parametrize("x, places, half_up, up", [
    ("-0.06501791159170327", 2, "-0.07", "-0.06"),
    ("0.3704", 3, "0.370", "0.371"),
    ("2.5", 0, "3", "3"),
    ("-2.5", 0, "-3", "-2"),
    ("4.130956703004927", 1, "4.1", "4.2"),
    ("1.8", 1, "1.8", "1.8"),
])
def test_rounding(x, places, half_up, up):
    assert rm._hu(x, places) == half_up
    assert rm._up(x, places) == up


@pytest.mark.parametrize("label, src, fn", rm.refusal_cases(), ids=[c[0] for c in rm.refusal_cases()])
def test_refuses(docs, label, src, fn):
    with pytest.raises(rm.Refused):
        rm.compute(rm._mutate(docs, src, fn))


def _copy_results(tmp: Path, skip: str | None = None) -> Path:
    res = tmp / "results"
    shutil.copytree(rm.RESULTS / rm.CHECKS, res / rm.CHECKS)
    for key, rel in rm.OUTSIDE.items():
        if key != skip:
            (res / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rm.RESULTS / rel, res / rel)
    return res


def _reseal(checks: Path) -> None:
    man = checks / "MANIFEST.sha256"
    names = [ln.split("  ", 1)[1] for ln in man.read_text(encoding="utf-8").splitlines()]
    man.write_text("".join(f"{hashlib.sha256((checks / n).read_bytes()).hexdigest()}  {n}\n" for n in names),
                   encoding="utf-8")


def test_copies_build_the_same_macros(tmp_path, built):
    res = _copy_results(tmp_path)
    assert [m[:2] for m in rm.compute(rm.load(res)).macros] == [m[:2] for m in built[1].macros]


def test_refuses_a_readout_that_does_not_match_its_manifest_line(tmp_path):
    res = _copy_results(tmp_path)
    p = res / rm.CHECKS / rm.READOUTS["R10"]
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="MANIFEST"):
        rm.load(res)


def test_refuses_a_readout_with_an_assertion_that_did_not_hold(tmp_path):
    res = _copy_results(tmp_path)
    p = res / rm.CHECKS / rm.READOUTS["R11"]
    d = json.loads(p.read_text(encoding="utf-8"))
    d["assertions"][0]["holds"] = False
    p.write_text(json.dumps(d), encoding="utf-8")
    _reseal(res / rm.CHECKS)
    with pytest.raises(ValueError, match="did not hold"):
        rm.load(res)


def test_refuses_a_missing_summary_file(tmp_path):
    res = _copy_results(tmp_path, skip="probe2")
    with pytest.raises(rm.Refused, match="missing"):
        rm.load(res)
