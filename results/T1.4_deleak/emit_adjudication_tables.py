#!/usr/bin/env python3
"""Emit the two T1.4 documentation tables from the code constants.

The tables live in ``baselines/registry.py`` as data (``ORACLE_USAGE_R0`` and
``FIT_TRANSFORM_ADJUDICATION``) so that the P1 report, the response letter and
the code cannot drift apart. This script renders them to markdown.

Writes ``oracle_usage_table.md`` and ``fit_transform_adjudication.md``.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baselines import (  # noqa: E402
    FIT_TRANSFORM_ADJUDICATION,
    FOLD_INDEPENDENT_PROTOCOL,
    ORACLE_USAGE_R0,
)

ORDER = ["MeanMode", "KNN", "MICE", "MissForest", "GAIN", "MIWAE",
         "HyperImpute", "TabCSDI"]


def main() -> None:
    lines = ["# R0 `X_complete` usage -> R1 replacement (P0 finding B6)", ""]
    lines.append("| method | what R0 used the ground-truth table for | evidence (file:line) | severity | R1 replacement |")
    lines.append("|---|---|---|---|---|")
    for m in ORDER + ["_ALL"]:
        e = ORACLE_USAGE_R0[m]
        name = "**all eight**" if m == "_ALL" else m
        lines.append(
            f"| {name} | {e['r0_use'].replace('|', '/')} | `{e['r0_evidence']}` | "
            f"{e['severity']} | {e['r1_replacement'].replace('|', '/')} |"
        )
    lines.append("")
    (HERE / "oracle_usage_table.md").write_text("\n".join(lines), encoding="utf-8")

    lines = ["# fit/transform adjudication (reviewer R1-3)", ""]
    lines.append("| method | separable | mechanism | what is fitted | what is transformed |")
    lines.append("|---|---|---|---|---|")
    for m in ORDER:
        a = FIT_TRANSFORM_ADJUDICATION[m]
        yes = "YES" if a["separable"] else "NO"
        lines.append(
            f"| {m} | **{yes}** | {a['mechanism']} | {a['fitted'] or '-'} | "
            f"{a['transformed'] or '-'} |"
        )
    lines.append("")
    lines.append("## Why the negatives cannot be separated")
    lines.append("")
    for m in ORDER:
        a = FIT_TRANSFORM_ADJUDICATION[m]
        if a["separable"]:
            continue
        lines.append(f"### {m}")
        lines.append("")
        lines.append(textwrap.fill(a["reason"], 100))
        lines.append("")
    lines.append("## Fallback protocol for the non-separable methods")
    lines.append("")
    lines.append(textwrap.fill(FOLD_INDEPENDENT_PROTOCOL, 100))
    lines.append("")
    (HERE / "fit_transform_adjudication.md").write_text("\n".join(lines), encoding="utf-8")

    print("wrote oracle_usage_table.md, fit_transform_adjudication.md")


if __name__ == "__main__":
    main()
