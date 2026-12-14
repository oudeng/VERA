"""The hyperparameter check must read the typeset tables, agree with the grid's construction, and fail on a
wrong value.

Synthetic tables and records in memory; no result file is read and nothing is written. The objects are
built as experiments/run_grid.py builds them (nothing is fitted). The script is loaded from its path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parent.parent

TEX = r"""% GENERATED FILE - do not edit by hand.
\begin{table}[t]
\caption{SNI configuration.}
\label{tab:hparams_sni}
\begin{tabular}{ll}
\toprule
Parameter & Value \\
\midrule
\textit{EM outer loop} &  \\
\texttt{\codeid{max\_iters}} & 3 \\
\texttt{tol} & 0.0001 \\
\midrule
\textit{CPFA architecture} &  \\
\texttt{\codeid{hidden\_dims}} & [256, 128, 64] \\
\texttt{epochs} & 200 \\
\texttt{\codeid{lambda\_mode}} & learned \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\caption{Baseline hyperparameters.}
\label{tab:hparams_baselines}
\begin{tabular}{l>{\raggedright\arraybackslash}p{0.80\linewidth}}
\toprule
Method & Hyperparameters \\
\midrule
Mean/Mode & --- \\
MICE & \codeid{max\_iter}=5, donors=5, matchtype=1, ridge=$10^{-5}$ \\
MissForest & \codeid{max\_iter}=10, \codeid{n\_jobs}=-1, verbose=False \\
HyperImpute & timeout=600, optimizer=hyperband \\
TabCSDI & epochs=200, lr=0.001, \codeid{use\_gpu}=True \\
\bottomrule
\end{tabular}
\end{table}
"""
BASELINES = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE", "HyperImpute", "TabCSDI"]


@pytest.fixture(scope="module")
def ch():
    spec = importlib.util.spec_from_file_location(
        "check_hparams", CODE_ROOT / "reporting" / "check_hparams.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def printed(ch):
    return ch.read_tables(TEX, BASELINES)


@pytest.fixture(scope="module")
def built(ch, printed):
    return ch.construct(list(printed))


def test_values(ch):
    assert ch.parse_value("$10^{-5}$") == 1e-05
    assert ch.parse_value(r"$2\times10^{-4}$") == 2e-04
    assert ch.parse_value("-1") == -1 and type(ch.parse_value("-1")) is int
    assert ch.parse_value("100.0") == 100.0 and type(ch.parse_value("100.0")) is float
    assert ch.parse_value("False") is False
    assert ch.parse_value("[256, 128, 64]") == [256, 128, 64]
    assert ch.parse_value(r"\codeid{hyper\_band}") == "hyper_band"


def test_tables(printed):
    assert printed["SNI"] == {"max_iters": 3, "tol": 0.0001, "hidden_dims": [256, 128, 64],
                              "epochs": 200, "lambda_mode": "learned"}
    assert printed["MeanMode"] == {}
    assert printed["MICE"] == {"max_iter": 5, "donors": 5, "matchtype": 1, "ridge": 1e-05}
    assert printed["HyperImpute"] == {"timeout": 600, "optimizer": "hyperband"}
    assert printed["TabCSDI"] == {"epochs": 200, "lr": 0.001, "use_gpu": True}


def test_construction_agrees(ch, printed, built):
    n, diffs = ch.compare_construction(printed, built)
    assert n == 17 and diffs == []


@pytest.mark.parametrize("method,key,value", [
    ("HyperImpute", "timeout", 1800),        # the configured value, not the executed one
    ("MissForest", "n_jobs", 1),
    ("HyperImpute", "use_gpu", False),       # a setting the object does not have
    ("SNI", "epochs", 200.0),                # same number, another type: prints differently
    ("TabCSDI", "use_gpu", False),
])
def test_construction_wrong_value(ch, printed, built, method, key, value):
    bad = {m: dict(s) for m, s in printed.items()}
    bad[method][key] = value
    _n, diffs = ch.compare_construction(bad, built)
    assert len(diffs) == 1 and diffs[0].startswith(f"{method} {key}:")


def _rec(method, **params):
    return {"method": method, "params": params}


def test_records(ch):
    printed = {"SNI": {"epochs": 200, "tol": 0.0001}, "TabCSDI": {"use_gpu": True, "lr": 0.001}}
    recs = {"a": _rec("SNI", use_gpu=False, epochs_configured=200),
            "b": _rec("SNI", use_gpu=False, epochs_configured=200),
            "c": _rec("TabCSDI", use_gpu=True, epochs_configured=200)}
    diffs, compared, unstored = ch.compare_records(printed, recs, {"a", "b", "c"})
    assert diffs == []
    assert compared == {("SNI", "epochs"): 2, ("TabCSDI", "use_gpu"): 1}
    assert unstored == {"SNI": ["tol"], "TabCSDI": ["lr"]}

    recs["b"] = _rec("SNI", use_gpu=False, epochs_configured=800)
    diffs, _c, _u = ch.compare_records(printed, recs, {"a", "b", "c"})
    assert len(diffs) == 1 and "1 records differ" in diffs[0]

    recs["b"] = _rec("SNI", use_gpu=False)
    diffs, _c, _u = ch.compare_records(printed, recs, {"a", "b", "c"})
    assert diffs == ["SNI epochs: stored in 1 of 2 records"]


def test_records_must_be_the_grid(ch):
    printed = {"SNI": {"epochs": 200}}
    recs = {"a": _rec("SNI", epochs_configured=200)}
    with pytest.raises(ch.Unreadable):
        ch.compare_records(printed, recs, {"a", "b"})
    with pytest.raises(ch.Unreadable):
        ch.compare_records({"SNI": {}, "KNN": {}}, recs, {"a"})


def test_unreadable_tables(ch):
    with pytest.raises(ch.Unreadable):
        ch.read_tables(TEX.replace(r"\label{tab:hparams_sni}", ""), BASELINES)
    with pytest.raises(ch.Unreadable):
        ch.read_tables(TEX.replace("Mean/Mode", "Mean-Mode"), BASELINES)
