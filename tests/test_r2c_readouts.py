"""The readouts R1-R12 must refuse what they should refuse, not only pass on the real archive.

Synthetic files in a temporary directory only; no result file is read. The script is loaded from its
path (it is not a package module), and nothing here imports experiments/r2/r2common.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rr():
    spec = importlib.util.spec_from_file_location("r2c_readouts", CODE_ROOT / "experiments" / "r2c_readouts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selftest_passes(rr):
    assert rr._selftest() == 0


def test_printed_bounds_hold(rr):
    # an upper bound is never printed below the value it bounds
    assert rr.bound_up(4.130957, 1) == "4.2"
    assert rr.bound_up(1.780619, 1) == "1.8"
    assert rr.ceil_int(1691.8) == "1692"
    assert rr.rhu(-0.5636, 2) == "-0.56" and rr.rhu(-0.0650, 2) == "-0.07"


def test_a_failed_readout_writes_nothing(rr, tmp_path):
    def good():
        f = rr.Readout(5, "good")
        f.fact("v", 1, "s", "k")
        return f

    def bad():
        f = rr.Readout(6, "bad")
        f.expect("n", "a count", 27, 30)
        return f

    out = tmp_path / "out"
    with pytest.raises(rr.ReadoutError):
        rr.write_all(rr.compute([5, 6], {5: good, 6: bad}), out, "0" * 40)
    assert not out.exists()


def test_existing_output_is_not_overwritten(rr, tmp_path):
    def good():
        return rr.Readout(5, "good")

    rr.write_all(rr.compute([5], {5: good}), tmp_path, "0" * 40)
    before = (tmp_path / "R5_gain_one_class.json").read_bytes()
    with pytest.raises(rr.ReadoutError):
        rr.write_all(rr.compute([5], {5: good}), tmp_path, "1" * 40)
    assert (tmp_path / "R5_gain_one_class.json").read_bytes() == before


def test_retry_attribution_refuses_a_rejected_partner(rr):
    att = rr.parse_t4_logs({"w.log": "[partner-fallback] T_s1_interaction_inj: a rejected (x)\n"
                                     "[ok] T_s1_interaction_inj  train=1s\n"})
    assert rr.attribute_retries(att, {"T_s1_interaction_inj": {"partner": "b"}})["stored"][
        "T_s1_interaction_inj"]["rejected"] == ["a"]
    with pytest.raises(rr.ReadoutError):
        rr.attribute_retries(att, {"T_s1_interaction_inj": {"partner": "a"}})


def test_no_readout_named_is_an_error(rr):
    with pytest.raises(SystemExit):
        rr.main([])


def test_r12_sources_refuse_what_they_should(rr):
    # the queried operating system: one entry, quotes removed
    assert rr.os_release_value('PRETTY_NAME="Ubuntu 24.04.4 LTS"\n', "PRETTY_NAME") == "Ubuntu 24.04.4 LTS"
    with pytest.raises(rr.ReadoutError):
        rr.os_release_value('NAME="Ubuntu"\n', "PRETTY_NAME")
    # the snapshot pins the package on exactly one line
    assert rr.freeze_version(["x==1", "hyperimpute==0.1.17"], "hyperimpute") == (2, "0.1.17")
    with pytest.raises(rr.ReadoutError):
        rr.freeze_version(["hyperimpute==0.1.17", "hyperimpute==0.1.18"], "hyperimpute")
    # the platform string may differ from the records in the kernel release only (ruling H1-52)
    rec = "Linux-6.8.0-137-generic-x86_64-with-glibc2.39"
    assert rr.same_but_kernel(rec, rec.replace("-137-", "-147-"))
    assert not rr.same_but_kernel(rec, rec.replace("x86_64", "aarch64"))
    assert 12 in rr.READOUTS and rr.NAMES[12] == "R12_queried_environment"
