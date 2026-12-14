"""P9-A VA9 -- why 33 leakage runs were written more than once. Read-only.

§4 VA9. Collected, and nothing else (no score is read):
  * the 33 tags: metadata rows with more than one completion line in the
    worker logs (log_ok_lines > 1), re-counted here from the logs;
  * for each tag, every log line that names it (file, line number, line kind)
    and the non-completion lines just before each completion line in the same
    log; numbers in message text are masked (tags kept);
  * the worker windows (results/T4_leakage/window_*.json);
  * modification times: each run's scores.json, and the analysis outputs;
  * the git history of experiments/t42_leakage.py, with the hunk headers of
    every commit (code, not data).
The two questions of §4 VA9 are answered in the readout report from these
facts; what they cannot show is written there as "查不到".

    env PYTHONHASHSEED=2025 SNI_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        python -B experiments/r2/va9_rewrites.py
"""

from __future__ import annotations

import r2common as rc  # noqa: I001  (must precede numpy)

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd

ANALYSIS_OUTPUTS = ["t42_detection.csv", "t42_rank_curves.csv", "t42_summary.json",
                    "t42_confirmatory.json", "t42_confirmatory_detection.csv"]
CONTEXT = 3


def line_kind(line: str) -> str:
    s = line.strip()
    for k in ("[ok]", "[cached]", "[partner-fallback]"):
        if s.startswith(k):
            return k
    if s.startswith("[FAIL"):
        return "[FAIL"
    if s.startswith("Traceback"):
        return "Traceback"
    m = re.match(r"^([A-Za-z_]+Error):", s)
    if m:
        return m.group(1)
    return "other"


def mask_numbers(line: str, tags: list[str]) -> str:
    """Digits outside run tags become '#'."""
    keep = {}
    out = line
    for i, t in enumerate(sorted(tags, key=len, reverse=True)):
        ph = "\x00" + chr(0xE000 + i) + "\x00"      # placeholder without digits
        pat = re.compile(rf"(?<![\w-]){re.escape(t)}(?![\w-])")
        if pat.search(out):
            keep[ph] = t
            out = pat.sub(ph, out)
    out = re.sub(r"\d", "#", out)
    for ph, t in keep.items():
        out = out.replace(ph, t)
    return out


def tags_in(line: str, tags: list[str]) -> list[str]:
    return [t for t in tags if re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", line)]


def scan_log(name: str, text: str, all_tags: list[str]) -> list[dict]:
    out = []
    for i, ln in enumerate(text.split("\n"), start=1):
        if not ln.strip():
            continue
        out.append({"log": name, "line_no": i, "kind": line_kind(ln),
                    "tags": tags_in(ln, all_tags), "text_masked": mask_numbers(ln, all_tags)})
    return out


def occurrences(lines: list[dict], tag: str) -> list[dict]:
    """Every line naming the tag; for completion lines, the preceding
    non-[ok]/[cached] lines of the same log (up to CONTEXT)."""
    out = []
    by_log: dict = {}
    for r in lines:
        by_log.setdefault(r["log"], []).append(r)
    for log, rs in by_log.items():
        for j, r in enumerate(rs):
            if tag not in r["tags"]:
                continue
            ctx = []
            if r["kind"] == "[ok]":
                k = j - 1
                while k >= 0 and len(ctx) < CONTEXT and rs[k]["kind"] not in ("[ok]", "[cached]"):
                    ctx.insert(0, f"{rs[k]['line_no']}: {rs[k]['text_masked']}")
                    k -= 1
            out.append({"tag": tag, "log": log, "line_no": r["line_no"], "kind": r["kind"],
                        "text_masked": r["text_masked"], "preceding_context": " | ".join(ctx)})
    return out


def mtime(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-suffix", default=None)
    a = ap.parse_args()
    commit = rc.head_commit_or_refuse()
    prov = rc.provenance(__file__, commit)
    print(f"[start] VA9 first read at {rc.now_iso()} commit {commit}", flush=True)
    od = rc.out_dir("va9", a.out_suffix)
    meta = rc.load_meta()
    all_tags = [m["tag"] for m in meta]
    logs = sorted((rc.T4L / "logs").glob("worker_*.log")) + sorted(rc.T4L.glob("conf_worker_*.log"))
    lines = []
    for f in logs:
        lines += scan_log(str(f.relative_to(rc.T4L)), f.read_text(errors="replace"), all_tags)
    ok_count = {t: sum(1 for r in lines if r["kind"] == "[ok]" and t in r["tags"]) for t in all_tags}
    meta_multi = sorted(m["tag"] for m in meta if (m.get("log_ok_lines") or 0) > 1)
    log_multi = sorted(t for t, n in ok_count.items() if n > 1)
    if meta_multi != log_multi or len(log_multi) != 33:
        raise rc.StopReport("5", f"rewritten tags: metadata {len(meta_multi)}, logs {len(log_multi)}; "
                            f"differences {sorted(set(meta_multi) ^ set(log_multi))}")
    mm = {m["tag"]: m for m in meta}
    tag_rows, occ_rows = [], []
    for t in log_multi:
        occ = occurrences(lines, t)
        occ_rows += occ
        tag_rows.append({"tag": t, "batch": mm[t]["batch"], "kind": mm[t]["kind"],
                         "condition": mm[t]["condition"],
                         "construction_generation": mm[t]["construction_generation"],
                         "n_ok_lines": ok_count[t],
                         "logs_with_ok": " ".join(sorted({o["log"] for o in occ if o["kind"] == "[ok]"})),
                         "n_cached_lines": sum(1 for o in occ if o["kind"] == "[cached]"),
                         "n_partner_fallback_lines": sum(1 for o in occ if o["kind"] == "[partner-fallback]"),
                         "n_fail_lines": sum(1 for o in occ if o["kind"] == "[FAIL"),
                         "scores_json_mtime": mtime(rc.T4L / "runs" / t / "scores.json")})
    windows = []
    for f in sorted(rc.T4L.glob("window_*.json")):
        j = json.loads(f.read_text())
        windows.append({"file": f.name, **{k: v for k, v in j.items()
                                           if isinstance(v, (str, int, float, bool)) or v is None}})
    all_mt = {m["tag"]: mtime(rc.T4L / "runs" / m["tag"] / "scores.json") for m in meta}
    analysis = {n: mtime(rc.T4L / n) for n in ANALYSIS_OUTPUTS if (rc.T4L / n).exists()}
    git_log = [ln for ln in rc._git("log", "--format=%H %ci %s", "--",
                                    "experiments/t42_leakage.py").split("\n") if ln]
    hunks = {}
    for ln in git_log:
        h = ln.split()[0]
        hunks[h] = [x for x in rc._git("show", "-U0", "--format=", h, "--",
                                       "experiments/t42_leakage.py").split("\n")
                    if x.startswith("@@")]
    per_log_kinds = {}
    for r in lines:
        per_log_kinds.setdefault(r["log"], {}).setdefault(r["kind"], 0)
        per_log_kinds[r["log"]][r["kind"]] += 1
    rc.write_csv(pd.DataFrame(tag_rows), od / "va9_tags.csv", prov)
    rc.write_csv(pd.DataFrame(occ_rows), od / "va9_occurrences.csv", prov)
    rc.write_json({"n_rewritten_tags": len(log_multi), "logs": [str(f.relative_to(rc.T4L)) for f in logs],
                   "line_kinds_per_log": per_log_kinds, "windows": windows,
                   "scores_json_mtime_all": all_mt,
                   "scores_json_mtime_latest": max(all_mt.values()),
                   "analysis_output_mtimes": analysis,
                   "analysis_outputs_all_newer_than_every_scores_json":
                       all(v > max(all_mt.values()) for v in analysis.values()),
                   "t42_leakage_git_log": git_log, "t42_leakage_hunks": hunks},
                  od / "va9_facts.json", prov)
    print(f"[done] VA9 -> {od}", flush=True)
    return 0


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + "va9: " + msg, flush=True)
        ok = ok and bool(cond)

    tags = ["MIMIC_s1_calib1", "MIMIC_s1_calib10", "eICU_s2_exact_inj"]
    log = ("[ok] MIMIC_s1_calib1  train=12s total=30s\n"
           "[cached] eICU_s2_exact_inj\n"
           "Traceback (most recent call last):\n"
           "AssertionError: interaction proxy marginally corr 0.123\n"
           "[FAIL eICU_s2_exact_inj] AssertionError\n"
           "[ok] eICU_s2_exact_inj  train=40s total=99s\n")
    lines = scan_log("w.log", log, tags)
    check([r["kind"] for r in lines] == ["[ok]", "[cached]", "Traceback", "AssertionError",
                                         "[FAIL", "[ok]"], "line kinds")
    check(lines[0]["tags"] == ["MIMIC_s1_calib1"], "tag match is whole-token (calib1 is not calib10)")
    check(lines[0]["text_masked"] == "[ok] MIMIC_s1_calib1  train=##s total=##s"
          and lines[3]["text_masked"].endswith("corr #.###"),
          "numbers masked outside tags")
    occ = occurrences(lines, "eICU_s2_exact_inj")
    last = [o for o in occ if o["kind"] == "[ok]"][0]
    check(len(occ) == 3 and last["preceding_context"].startswith("3: Traceback")
          and "5: [FAIL eICU_s2_exact_inj]" in last["preceding_context"],
          "completion line carries the preceding failure lines as context")
    return ok


if __name__ == "__main__":
    raise SystemExit(rc.run_main(main))
