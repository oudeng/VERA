"""The published result files, scanned on their own terms.

Every file the release list publishes is read and checked for row-level
content. No identifier of a restricted table may appear anywhere in it --
as a column name, as a JSON key, or in free text. A CSV with a `regime`
column may name only the synthetic regimes. A row that states how many
records it aggregates must aggregate more than one. The tree-wide scan in
build_public_repo asks a different question (does the name of a published
file match a restricted artifact?); this one reads the bytes of each listed
file.

A hit is published only when the file's row in the list carries an
exemption, and an exemption names the SHA-256 of the content it was granted
for: when the content changes, the exemption no longer holds.

A scan that only ever passes proves nothing, so the selftest plants each
violation it claims to detect, in a tree of its own, and requires the scan
to fail.

    PYTHONHASHSEED=2025 python experiments/evidence_dua_scan.py [--base DIR]
    PYTHONHASHSEED=2025 python experiments/evidence_dua_scan.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path, PurePosixPath

CODE_ROOT = Path(__file__).resolve().parent.parent
ROOT = CODE_ROOT.parent
PUBLIC = ROOT / "VERA_GitHub"

#: The release list: one row per published result file, rule document or
#: synthetic table. The builder copies exactly these rows and nothing else
#: under results/; the published tree carries its own copy at the same path.
RELEASE_LIST = CODE_ROOT / "docs" / "public_release_list.tsv"
LIST_REL = "docs/public_release_list.tsv"
LIST_COLUMNS = ("path", "bytes", "sha256", "exemption_sha256", "exemption",
                "source")

#: The primary keys of the restricted derived tables. Their presence in a
#: published file -- anywhere, in any role -- is the thing the DUA forbids.
ROW_KEYS = (r"subject_id", r"hadm_id", r"stay_id", r"patientunitstay",
            r"icustay", r"\bmrn\b", r"\bicustay_id\b", r"patienthealthsystem")

#: Regimes are simulation designs. A regime naming a cohort would mean a cell
#: was computed on restricted rows and carried the cohort into the open.
SYNTHETIC_REGIMES = {"interaction_xor", "linear_gaussian", "nonlinear_mixed"}

_SHA = re.compile(r"[0-9a-f]{64}")


def load_release_list(path: Path = RELEASE_LIST) -> list:
    """The rows of a release list, checked. Raises ValueError naming the
    line of the first row that is malformed."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or tuple(lines[0].split("\t")) != LIST_COLUMNS:
        raise ValueError(f"{path}: header must be {chr(9).join(LIST_COLUMNS)}")
    rows, seen = [], set()
    for i, line in enumerate(lines[1:], start=2):
        f = line.split("\t")
        if len(f) != len(LIST_COLUMNS):
            raise ValueError(f"{path}:{i}: {len(f)} fields, "
                             f"expected {len(LIST_COLUMNS)}")
        r = dict(zip(LIST_COLUMNS, f))
        for k in ("path", "source"):
            p = PurePosixPath(r[k])
            if r[k] and (p.is_absolute() or ".." in p.parts
                         or "\\" in r[k] or str(p) != r[k]):
                raise ValueError(f"{path}:{i}: {k} {r[k]!r} is not a plain "
                                 f"relative path")
        if not r["path"]:
            raise ValueError(f"{path}:{i}: empty path")
        if r["path"] in seen:
            raise ValueError(f"{path}:{i}: {r['path']} listed twice")
        seen.add(r["path"])
        if not r["bytes"].isdigit():
            raise ValueError(f"{path}:{i}: bytes {r['bytes']!r}")
        r["bytes"] = int(r["bytes"])
        if not _SHA.fullmatch(r["sha256"]):
            raise ValueError(f"{path}:{i}: sha256 {r['sha256']!r}")
        if bool(r["exemption"]) != bool(r["exemption_sha256"]):
            raise ValueError(f"{path}:{i}: an exemption needs both its text "
                             f"and the sha256 it was granted for")
        if r["exemption_sha256"] and not _SHA.fullmatch(r["exemption_sha256"]):
            raise ValueError(f"{path}:{i}: exemption_sha256 "
                             f"{r['exemption_sha256']!r}")
        rows.append(r)
    return rows


def _scan_text(name: str, text: str) -> list:
    return [f"{name}: row-level identifier /{k}/ appears in the file"
            for k in ROW_KEYS if re.search(k, text, re.I)]


def scan_file(name: str, data: bytes) -> list:
    """Row-level findings for one file's bytes."""
    text = data.decode("utf-8", errors="replace")
    problems = _scan_text(name, text)
    if name.endswith(".csv"):
        #: comment lines before the header (a provenance line) are skipped
        lines = text.splitlines()
        k = 0
        while k < len(lines) and lines[k].startswith("#"):
            k += 1
        rd = csv.DictReader(io.StringIO("\n".join(lines[k:])))
        rows = list(rd)
        cols = rd.fieldnames or []
        problems += [f"{name}: column {c!r} is a row-level identifier"
                     for c in cols
                     if any(re.search(r, c, re.I) for r in ROW_KEYS)]
        if "regime" in cols:
            extra = {r.get("regime") or "" for r in rows} - SYNTHETIC_REGIMES
            if extra:
                problems.append(f"{name}: non-synthetic regime(s) "
                                f"{sorted(extra)}")
        #: every row must be an aggregate over more than one record
        for i, r in enumerate(rows):
            n = r.get("n_rows_common") or r.get("n_rows_scored")
            if n is not None and str(n).strip().isdigit() and int(n) <= 1:
                problems.append(f"{name}: row {i} aggregates {n} record(s)")
    elif name.endswith(".json"):
        #: dataset names may appear as KEYS (which cohort a number is
        #: about); they may not carry a row payload underneath.
        try:
            obj = json.loads(text)
        except ValueError as e:
            problems.append(f"{name}: not valid JSON ({e.msg})")
        else:
            problems += _cohort_keys(name, obj)
    return problems


def scan(base: Path = None, rows: list = None,
         content_sha: dict = None) -> dict:
    """Scan every listed file under `base`.

    `rows` defaults to the list the tree carries at docs/. An exemption
    holds when its sha256 equals the sha256 of the content it covers: by
    default the bytes scanned here; a builder that changed bytes on the way
    in passes the sha256 of the content it copied as `content_sha`."""
    base = PUBLIC if base is None else Path(base)
    rows = load_release_list(base / LIST_REL) if rows is None else rows
    problems, absorbed, n, total = [], [], 0, 0
    for r in rows:
        f = base / r["path"]
        if not f.is_file():
            problems.append(f"{r['path']}: listed but not published")
            continue
        data = f.read_bytes()
        n += 1
        total += len(data)
        hits = scan_file(r["path"], data)
        if not hits:
            continue
        if r["exemption"]:
            have = ((content_sha or {}).get(r["path"])
                    or hashlib.sha256(data).hexdigest())
            if have == r["exemption_sha256"]:
                absorbed.append({"path": r["path"], "hits": len(hits),
                                 "exemption": r["exemption"]})
                continue
            hits.append(f"{r['path']}: the exemption was granted for "
                        f"sha256 {r['exemption_sha256'][:12]}, the content "
                        f"is now {have[:12]}")
        problems += hits
    return {"n_files": n, "n_listed": len(rows), "problems": problems,
            "absorbed": absorbed, "total_bytes": total, "pass": not problems}


def _cohort_keys(name: str, obj, path: str = "") -> list:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(re.search(r, str(k), re.I) for r in ROW_KEYS):
                out.append(f"{name}: identifier-shaped key {k!r} at {path}")
            out += _cohort_keys(name, v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _cohort_keys(name, v, f"{path}[{i}]")
    return out


def _selftest() -> int:
    import tempfile
    ok = True

    def c(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    def sha(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    clean = {
        "results/a/summary.json": json.dumps(
            {"MIMIC": {"auc": 0.81, "n": 412}}).encode(),
        "results/a/cells.csv": (b"# provenance line\nregime,n_rows_common,"
                                b"auc\ninteraction_xor,40,0.7\n"
                                b"linear_gaussian,40,0.6\n"),
        "results/a/plain.csv": b"variable,missing_rate\nhr,0.1\n",
        "results/a/notes.md": b"# Notes\n\nAggregates only.\n",
    }
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        def put(files: dict, exempt: dict = None) -> list:
            rows = []
            for rel, b in files.items():
                (base / rel).parent.mkdir(parents=True, exist_ok=True)
                (base / rel).write_bytes(b)
                e_sha, e_txt = (exempt or {}).get(rel, ("", ""))
                rows.append({"path": rel, "bytes": len(b), "sha256": sha(b),
                             "exemption_sha256": e_sha, "exemption": e_txt,
                             "source": ""})
            lst = base / LIST_REL
            lst.parent.mkdir(parents=True, exist_ok=True)
            lst.write_text("\t".join(LIST_COLUMNS) + "\n" + "".join(
                "\t".join(str(r[k]) for k in LIST_COLUMNS) + "\n"
                for r in rows))
            return rows

        put(clean)
        r = scan(base)
        c(r["pass"] and r["n_files"] == len(clean),
          f"a clean tree scans clean, every listed file read "
          f"({r['n_files']}/{len(clean)}; {r['problems'][:2]})")
        c(r["pass"], "a CSV without a regime column is not a regime finding")

        bad = dict(clean)
        bad["results/a/summary.json"] = json.dumps(
            {"cohort": {"subject_id": [1, 2, 3]}}).encode()
        put(bad)
        c(not scan(base)["pass"], "an identifier-shaped JSON key is caught")

        bad = dict(clean)
        bad["results/a/cells.csv"] = clean["results/a/cells.csv"].replace(
            b"interaction_xor", b"mimic_icu_cohort", 1)
        put(bad)
        c(not scan(base)["pass"], "a non-synthetic regime is caught behind "
                                  "a provenance line")
        bad["results/a/cells.csv"] = clean["results/a/cells.csv"].replace(
            b"regime,", b"hadm_id,", 1)
        put(bad)
        c(not scan(base)["pass"], "an identifier column is caught")
        bad["results/a/cells.csv"] = clean["results/a/cells.csv"].replace(
            b"interaction_xor,40", b"interaction_xor,1", 1)
        put(bad)
        c(not scan(base)["pass"], "a single-record row is caught")
        bad = dict(clean)
        bad["results/a/notes.md"] = b"joined on stay_id\n"
        put(bad)
        c(not scan(base)["pass"], "an identifier in free text is caught")
        bad = dict(clean)
        bad["results/a/summary.json"] = b"{not json"
        put(bad)
        c(not scan(base)["pass"], "a listed JSON file that does not parse "
                                  "is caught")

        put(clean)
        (base / "results/a/plain.csv").unlink()
        c(not scan(base)["pass"], "a listed file that is not published is "
                                  "caught")

        hit = dict(clean)
        hit["results/a/notes.md"] = b"the column stay_id is counted, not shown\n"
        put(hit, {"results/a/notes.md": (sha(hit["results/a/notes.md"]),
                                         "counts only")})
        r = scan(base)
        c(r["pass"] and len(r["absorbed"]) == 1,
          "an exemption granted for this content absorbs its hit")
        (base / "results/a/notes.md").write_bytes(
            hit["results/a/notes.md"] + b"stay_id 17\n")
        c(not scan(base)["pass"], "the exemption lapses when the content "
                                  "changes")
        r = scan(base, content_sha={"results/a/notes.md":
                                    sha(hit["results/a/notes.md"])})
        c(r["pass"], "a builder can bind the exemption to the content it "
                     "copied")

        for text, why in (
                ("path\tbytes\n", "a wrong header"),
                ("\t".join(LIST_COLUMNS) + "\n/abs\t1\t" + "0" * 64
                 + "\t\t\t\n", "an absolute path"),
                ("\t".join(LIST_COLUMNS) + "\nresults/../x\t1\t" + "0" * 64
                 + "\t\t\t\n", "a path that climbs"),
                ("\t".join(LIST_COLUMNS) + "\nresults/x\t1\t" + "0" * 64
                 + "\t\t\t\nresults/x\t1\t" + "0" * 64 + "\t\t\t\n",
                 "a path listed twice"),
                ("\t".join(LIST_COLUMNS) + "\nresults/x\t1\tabc\t\t\t\n",
                 "a malformed sha256"),
                ("\t".join(LIST_COLUMNS) + "\nresults/x\t1\t" + "0" * 64
                 + "\t\tcounts only\t\n", "an exemption without its sha256")):
            p = base / "bad_list.tsv"
            p.write_text(text)
            try:
                load_release_list(p)
                c(False, f"the list reader refuses {why}")
            except ValueError:
                c(True, f"the list reader refuses {why}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--base", default=str(PUBLIC),
                    help="the published tree to scan (default: %(default)s)")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    r = scan(Path(a.base))
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("problems", "absorbed")},
                     ensure_ascii=False))
    for p in r["problems"]:
        print(f"  [RED] {p}")
    for x in r["absorbed"]:
        print(f"  [EXEMPT] {x['path']}: {x['hits']} hit(s); {x['exemption']}")
    print(("[OK] " if r["pass"] else "[RED] ")
          + f"{r['n_files']} of {r['n_listed']} listed files, "
            f"{r['total_bytes']} B: no row-level identifier, no "
            f"non-synthetic regime and no single-record row outside "
            f"declared exemptions")
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
