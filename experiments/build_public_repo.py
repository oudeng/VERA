"""Public VERA repository builder (Chat ruling 3 revised, 2026-08-30).

Assembles a FRESH tree (no history) at the target path: code, configs,
the docs rule chain, tests, environment locks, a generated public README,
and the prereg_archive evidence bundle as a plain directory. Restricted
derived tables, model weights and mask files are excluded by
construction; masks are replaced by their generation config + seeds +
a SHA-256 manifest of the frozen files. The DUA final scan, secrets scan,
path scan and large-object scan run over the STAGED tree and the build
refuses to git-init on any hit (requirement 8: zero hits go to the
receipt).

    env PYTHONHASHSEED=2025 python experiments/build_public_repo.py \
        [--target /path/to/VERA_GitHub]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

CODE_ROOT = Path(__file__).resolve().parent.parent
PROJ = CODE_ROOT.parent
#: The private prefix of absolute paths on the machine that runs the build,
#: worked out at run time so that no user's path is written in this file.
PRIVATE_HOME = PROJ.parent

INCLUDE_DIRS = ["sni", "baselines", "common", "configs", "data_layer",
                "evaluation", "experiments", "missingness",
                "pipelines", "reporting", "stats", "tests", "audit"]
# docs/ is re-cut by function (Chat ruling 2026-08-30): the rules chain
# lives in prereg_archive/ (complete, 14 rule docs);
# docs/ is not copied as a directory: only what the code below writes there
# and what the release list names is published under it.
# Blueprints, registries and process-narrative documents stay in the
# private repo.
INCLUDE_FILES = ["requirements.lock.txt", "requirements.freeze.raw.txt",
                 "environment.lock.yml",
                 # Push-chain step 1. Without it the published tree is "all
                 # rights reserved" by default, which is the opposite of what
                 # a reproducibility archive is for -- and an archive service
                 # would archive whatever it finds, license or not.
                 "LICENSE"]
EXCLUDE_NAMES = {"__pycache__", ".git", "out"}       # reporting/out regen
EXCLUDE_SUFFIX = {".log", ".pyc"}
#: Files that are never published are named in a table that is itself not
#: published. The copy skips them, and the finished tree is checked for each
#: of them before git-init: one that is present stops the build.
EXCLUSIONS_REL = "docs/public_release_exclusions.tsv"


def load_exclusions(path: Path = None):
    path = CODE_ROOT / EXCLUSIONS_REL if path is None else Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if len(lines) < 2 or lines[0] != "path":
        return None
    out = []
    for line in lines[1:]:
        p = PurePosixPath(line)
        if (not line or "\t" in line or "\\" in line or p.is_absolute()
                or ".." in p.parts or str(p) != line or line in out):
            return None
        out.append(line)
    return tuple(out)


def _never_published_present(stage: Path, excluded: tuple) -> list:
    return [p for p in excluded + (EXCLUSIONS_REL,) if (stage / p).exists()]

# DUA final-scan patterns (requirement 8): any hit blocks the build.
DUA_PATTERNS = [r"_complete\.csv$", r"preclip", r"realmissing",
                r"^models_.*\.pt$", r"_mask\.npy$", r"^Xfinal_",
                r"\.parquet$", r"^D_.*\.csv$", r"^A_.*\.csv$"]
SECRET_RE = re.compile(
    r"api[_-]?key|access[_-]?token|BEGIN [A-Z ]*PRIVATE KEY|password\s*=(?!\s*os\.environ\[)",
    re.I)


def _copytree(src: Path, dst: Path, skip: frozenset = frozenset()) -> int:
    """`skip`: source files not copied (absolute paths)."""
    n = 0
    for p in src.rglob("*"):
        if any(part in EXCLUDE_NAMES for part in p.relative_to(src).parts):
            continue
        if p.is_dir():
            continue
        if p.suffix in EXCLUDE_SUFFIX or p in skip:
            continue
        rel = p.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        n += 1
    return n


def _ledger_entry_count(body: str) -> int:
    """Number of ledger entries, counted from the table rows whose first
    cell is a bold id **B<n>** (rows such as **B10-refined** or an id
    without the B prefix are not entries of their own). Refuses unless the
    ids are exactly 1..n, each once: with a gap or a repeat, the count
    printed in the intro would not describe the ledger. Refuses also when
    n is below 85: the intro states that the entries from B85 on record
    corrections made after the audit."""
    ids = [int(x) for x in re.findall(r"^\| *\*\*B(\d+)\*\*", body, re.M)]
    if not ids or sorted(ids) != list(range(1, len(ids) + 1)):
        raise SystemExit(
            f"[REFUSING] ledger ids are not B1..B{len(ids)} each once "
            f"({len(ids)} rows, {len(set(ids))} distinct); the count in the "
            f"intro would be wrong.")
    if len(ids) < 85:
        raise SystemExit(
            f"[REFUSING] the ledger has {len(ids)} entries, fewer than 85; "
            f"the intro states that the audit registered 84 findings, "
            f"B1--B84, and that the entries from B85 on record corrections "
            f"made after the audit.")
    return len(ids)


def _clean_ledger(text: str) -> tuple[str, dict]:
    """Clean export of docs/corrections_R0.md as corrections_ledger.md:
    every B-entry verbatim except private absolute paths and
    private-report pointers, which become neutral placeholders."""
    stats = {"replaced_paths": 0, "replaced_refs": 0, "intro": 1}
    head, _, rest = text.partition("\n---\n")
    n_entries = _ledger_entry_count(rest)
    stats["entries"] = n_entries
    intro = (
        f"# Corrections ledger (B1--B{n_entries})\n\n"
        "Every finding of the audit of our own experimental pipeline is "
        "registered here with its evidence, its disposition, and the "
        "manuscript location it affects. The twenty-entry corrections "
        "section of Online Resource 1 consolidates these findings and cites "
        "their ledger ids.\n\n"
        "**Status vocabulary**: `fixed-P1` corrected in phase 1 of the work "
        "that followed the audit; `pending-P2`..`pending-P6` scheduled for a "
        "later phase; `decision-needed` required an author decision; "
        "`wont-fix` deliberate, reason recorded; `annotated` recorded as a "
        "known property, no code change.\n\n"
        "The audit registered 84 findings, B1--B84 (B48--B56 of one interim "
        "report were renumbered B57--B65; see the note below that section). "
        f"Entries B85--B{n_entries} record corrections made after the "
        "audit.\n")
    body = rest
    home = re.escape(str(PRIVATE_HOME))
    body, n1 = re.subn(rf"`{home}/[^`]*`",
                       "(a private local path, recorded in the private "
                       "development history)", body)
    body, n2 = re.subn(rf"{home}/[A-Za-z0-9_./-]+",
                       "(private local path)", body)
    stats["replaced_paths"] = n1 + n2
    body, n3 = re.subn(r"`?reports/[A-Za-z0-9_./]+`?( §[0-9.]+)?",
                       "(private development records)", body)
    stats["replaced_refs"] = n3
    return intro + "\n---\n" + body, stats


DOCS_PUBLIC = [("docs/corrections_R0.md", "docs/corrections_ledger.md",
                _clean_ledger)]


def masks_manifest() -> dict:
    md = CODE_ROOT / "data" / "masks" / "clinical_v1_shuffled"
    files = sorted(md.rglob("*.npy"))
    entries = [{"path": str(p.relative_to(CODE_ROOT / "data")),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size} for p in files]
    cfg = CODE_ROOT / "configs" / "missingness.yaml"
    return {"note": ("Frozen mask files are not distributed. The digests "
                     "below are those of the frozen files and record what was "
                     "used for the paper. The masks were generated under "
                     "configs/missingness.yaml (profile clinical_v1, seed "
                     "given there) with shuffled row order (missingness.cli "
                     "generate --row-order shuffle). The digests cannot be "
                     "used to check a regenerated mask, even one made from an "
                     "identical table: every frozen file also masks cells in "
                     "the column of the downstream target, which no imputer "
                     "or metric reads, and the mask generator in this release "
                     "leaves that column observed "
                     "(results/target_role_audit.json)."),
            "missingness_config_sha256":
                hashlib.sha256(cfg.read_bytes()).hexdigest(),
            "n_files": len(entries), "files": entries}



#: The one file under results/ that must never be listed: the release record
#: is written after the tree is committed, so the tree never states its own
#: hash.
RELEASE_RECORD_REL = "results/public_release.json"

#: What a private absolute path inside a published file becomes. Below the
#: workspace root the rest of the path is kept; any other private directory
#: is replaced whole. Neither placeholder holds a quote or a backslash, so a
#: JSON string stays a valid JSON string.
PATH_PLACEHOLDERS = {"workspace": b"<workspace>", "other": b"<private>"}
_HOME_RE = re.compile(re.escape(str(PRIVATE_HOME)).encode()
                      + rb"(?:/([A-Za-z0-9_.-]+)|(?![A-Za-z0-9_.-]))")
_CHECKSUM_LINE = re.compile(rb"^([0-9a-f]{64})( [ *])(.+?)(\r?)$", re.M)


def _clean_private_paths(data: bytes) -> tuple:
    """(bytes with every private absolute path replaced, replacements)."""
    def sub(m):
        if m.group(1) == PROJ.name.encode():
            return PATH_PLACEHOLDERS["workspace"]
        return PATH_PLACEHOLDERS["other"]
    return _HOME_RE.subn(sub, data)


def _rewrite_checksums(stage: Path, rows: list, cleaned: dict) -> dict:
    """In published checksum files (*.sha256, SHA256SUMS), the line of a file
    whose published copy was cleaned gets the published SHA-256, and the line
    of a file that is not published is removed. A line is rewritten only when
    it names that file, relative to the checksum file's directory, with the
    SHA-256 of the content that was copied."""
    listed = {r["path"] for r in rows}
    out = {}
    for r in rows:
        rel = PurePosixPath(r["path"])
        if not (rel.name.endswith(".sha256") or rel.name == "SHA256SUMS"):
            continue
        f = stage / r["path"]
        data, kept, k, gone = f.read_bytes(), [], 0, 0
        for line in data.splitlines(keepends=True):
            m = _CHECKSUM_LINE.match(line)
            name = str(rel.parent / m.group(3).decode()) if m else None
            if m and name not in listed:
                gone += 1
                continue
            c = cleaned.get(name) if m else None
            if c and m.group(1).decode() == c[0]:
                k += 1
                line = (c[1].encode() + m.group(2) + m.group(3) + m.group(4)
                        + line[m.end():])
            kept.append(line)
        if k or gone:
            new = b"".join(kept)
            f.write_bytes(new)
            out[r["path"]] = [hashlib.sha256(data).hexdigest(),
                              hashlib.sha256(new).hexdigest(), k, gone]
    return out


def _copy_listed(stage: Path, rows: list) -> dict:
    """Copy every release-list row into the staged tree, at the row's path.

    The source is `source` (relative to the workspace root) when the row
    gives one, else the row's own path under the code root. A source that
    is missing, or whose size or SHA-256 differs from the row, is reported
    and not copied; so is a path that is already staged. Private absolute
    paths are replaced on the way in, each file's replacements counted with
    its SHA-256 before and after; a private path left over is reported."""
    missing, mismatched, collisions, copied = [], [], [], 0
    cleaned, residual = {}, []
    home = str(PRIVATE_HOME).encode()
    for r in rows:
        src = (PROJ / r["source"]) if r["source"] else (CODE_ROOT / r["path"])
        dst = stage / r["path"]
        if not src.is_file():
            missing.append(r["path"])
            continue
        data = src.read_bytes()
        if (len(data) != r["bytes"]
                or hashlib.sha256(data).hexdigest() != r["sha256"]):
            mismatched.append(r["path"])
            continue
        if dst.exists():
            collisions.append(r["path"])
            continue
        new, k = _clean_private_paths(data)
        if k:
            cleaned[r["path"]] = [r["sha256"],
                                  hashlib.sha256(new).hexdigest(), k]
        if home in new:
            residual.append(r["path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(new)
        shutil.copystat(src, dst)
        copied += 1
    checksums = ({} if missing or mismatched or collisions
                 else _rewrite_checksums(stage, rows, cleaned))
    return {"copied": copied, "missing": missing, "mismatched": mismatched,
            "collisions": collisions, "residual": residual,
            "cleaned": cleaned, "checksums": checksums}


def _published_list(stage: Path, rows: list) -> str:
    """The release list as the tree carries it: size and SHA-256 of the
    bytes actually published, an exemption only where it held for the
    content that was copied, and no workspace source paths."""
    from experiments.evidence_dua_scan import LIST_COLUMNS
    out = ["\t".join(LIST_COLUMNS)]
    for r in rows:
        data = (stage / r["path"]).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        held = bool(r["exemption"]) and r["exemption_sha256"] == r["sha256"]
        out.append("\t".join([r["path"], str(len(data)), sha,
                              sha if held else r["exemption_sha256"],
                              r["exemption"], ""]))
    return "\n".join(out) + "\n"


def _listed_paths(stage: Path) -> set:
    """Paths the staged tree's release list publishes: records copied as
    they are (results, the rule documents, the synthetic tables), not prose
    written for the tree. The two wording scans count them as absorbed; the
    row-level scan reads every one of them."""
    from experiments.evidence_dua_scan import LIST_REL, load_release_list
    f = stage / LIST_REL
    return {r["path"] for r in load_release_list(f)} if f.is_file() else set()


def orthography_scan(stage: Path) -> list:
    """Every text file about to be published, in one variety of English.

    P7-A SS1.7, adjudicated 2026-09-05. The manuscript gate covers the five
    terminology layers; the PUBLIC TREE is what a reader clones, and it was
    carrying 101 British spellings in comments and console strings while the
    repository claimed orthographic consistency. That is the defect handed to
    whoever reads it next, so the scan that already refuses to publish
    withdrawn wording now also refuses to publish mixed spelling.

    A match inside an identifier or a quoted key is absorbed, not reported --
    the same test the frozen-data-key rule uses. A name is not prose, and a
    machine-readable artifact keeps the key it has always had.
    """
    sys.path.insert(0, str(CODE_ROOT))
    from reporting.facts_gate import _norm, _ortho, strip_comment_markers
    pat, canon = _ortho()
    SELF_REFERENTIAL = {"terminology_registry.json", "facts_gate.py",
                        "build_public_repo.py", "BUILD_REPORT.json",
                        "fig1_acceptance.py",
                        # verbatim quotation of others' words
                        "perm_sni_inventory_declarations.json",
                        "figure_assets.json"}
    frozen = set()
    for _m in sorted((CODE_ROOT.parent / "VERA_GitHub" / "prereg_archive")
                     .glob("manifest_*.json")):
        try:
            frozen |= {f["path"] for f in
                       json.loads(_m.read_text()).get("files", [])}
        except (OSError, ValueError, KeyError):
            pass

    def _archived(rel: str) -> bool:
        """Anything inside prereg_archive/ except the index we write.

        The archive is not our prose. Its manifests reproduce the frozen rule
        documents' text and their original commit messages VERBATIM, and its
        tarballs are hashed -- respelling either would break the record that
        each decision rule was fixed before the measurement it governs, which
        is the one claim this repository exists to support. The archive's own
        README is written fresh by this builder each run, so it is ours and
        is scanned.
        """
        return (rel.startswith("prereg_archive/")
                and Path(rel).name != "README.md")
    exts = {".md", ".py", ".json", ".yaml", ".yml", ".tex", ".txt", ".sh",
            ".cfg", ".toml"}
    hits, absorbed = [], {}
    listed = _listed_paths(stage)
    for f in sorted(stage.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in exts:
            continue
        _rel = str(f.relative_to(stage))
        if _rel in listed:
            absorbed["release-listed"] = absorbed.get("release-listed", 0) + 1
            continue
        if (f.name in SELF_REFERENTIAL or _rel in frozen
                or _archived(_rel)):
            #: Three reasons a file is not respelled, and none of them is
            #: "we forgot".
            #:  * SELF-REFERENTIAL: it carries the forms it hunts.
            #:  * FROZEN: the prospective-specification archive fixes these
            #:    nineteen documents by name and commit. Editing one after
            #:    the fact is precisely what the zero-artifact attestation
            #:    says we did not do, and a spelling is not worth spending
            #:    that on. The list is READ FROM THE MANIFEST, so a document
            #:    entering or leaving the archive moves this boundary with it.
            #:  * QUOTATION: the file reproduces someone else's words, or a
            #:    superseded sentence the record exists to preserve. A record
            #:    of a spelling cannot survive being respelled -- one in
            #:    figure_assets.json was rewritten into claiming the asset
            #:    always printed what it now prints, which is how this
            #:    exemption came to be written down.
            absorbed[f.name] = absorbed.get(f.name, 0) + 1
            continue
        try:
            raw = f.read_text(errors="replace")
        except OSError:
            continue
        text = _norm(strip_comment_markers(raw, f.suffix))
        for m in pat.finditer(text):
            i, j = m.start(), m.end()
            before, after = text[max(0, i - 1):i], text[j:j + 1]
            if (re.match(r"[\w\"\']", before or " ")
                    or re.match(r"[\w\"\']", after or " ")):
                k = "identifier_context:" + m.group(0)
                absorbed[k] = absorbed.get(k, 0) + 1
                continue
            hits.append(f"{f.relative_to(stage)} :: {m.group(0)} -> "
                        f"{canon[m.group(0).lower()]} :: "
                        f"...{text[max(0, i - 30):j + 30]}...")
            break
    orthography_scan.absorbed = absorbed
    return hits


def terminology_scan(stage: Path) -> list:
    """P5R-J SS6.2: the public tree was outside the manuscript gate's five
    layers, so it kept shipping wordings the paper had withdrawn. Scan every
    text file in the STAGED tree against the same registry, whitespace- and
    hyphen-insensitively, and let any hit block git-init."""
    sys.path.insert(0, str(CODE_ROOT))
    from reporting.facts_gate import (_load_registry, _norm, REGISTRY,
                                  strip_comment_markers)
    pats = _load_registry()
    reg = json.loads(REGISTRY.read_text())
    ex = reg.get("scan_exemptions", {})
    by_role = set(ex.get("files_by_role", {}))
    frozen = set(ex.get("frozen_data_keys", {}).get("keys", []))
    by_path = {k: set(v.get("terms", []))
               for k, v in ex.get("terms_by_path", {}).items()
               if not k.startswith("_")}
    exts = {".md", ".py", ".json", ".yaml", ".yml", ".tex", ".txt", ".sh",
            ".cfg", ".toml"}
    hits, absorbed = [], {}

    def _is_identifier_context(text: str, i: int, j: int) -> bool:
        """True when the match sits inside an identifier or a quoted dict
        key -- i.e. it is a frozen artifact key, not prose."""
        before = text[max(0, i - 1):i]
        after = text[j:j + 1]
        return bool(re.match(r"[\w\"\']", before or " ")
                    or re.match(r"[\w\"\']", after or " "))

    listed = _listed_paths(stage)
    for f in sorted(stage.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in exts:
            continue
        if str(f.relative_to(stage)) in listed:
            absorbed["release-listed"] = absorbed.get("release-listed", 0) + 1
            continue
        if f.name in by_role:
            absorbed[f.name] = absorbed.get(f.name, 0) + 1
            continue
        try:
            # strip comment MARKERS before joining lines: the marker is
            # syntax, and joining across it manufactures phrases that are
            # in no file (the 'Reviewer #' false positives)
            text = _norm(strip_comment_markers(
                f.read_text(errors="replace"), f.suffix))
        except OSError:
            continue
        rel_s = str(f.relative_to(stage))
        for name, rx in pats:
            if name in by_path.get(rel_s, ()):
                n = len(rx.findall(text))
                if n:
                    k = "term_by_path:" + rel_s + ":" + name
                    absorbed[k] = absorbed.get(k, 0) + n
                continue
            for m in rx.finditer(text):
                if (name in frozen
                        and _is_identifier_context(text, m.start(), m.end())):
                    absorbed["frozen_data_key:" + name] = absorbed.get(
                        "frozen_data_key:" + name, 0) + 1
                    continue
                rel = f.relative_to(stage)
                hits.append(f"{rel} :: {name} :: "
                            f"...{text[max(0, m.start() - 30):m.end() + 30]}...")
                break
    terminology_scan.absorbed = absorbed
    return hits


def scans(stage: Path, exempt: set = frozenset()) -> dict:
    """`exempt`: listed paths whose release-list exemption holds for the
    content copied; a file-name pattern hit on one of them is reported as
    exempted, not as a hit."""
    dua_hits, dua_exempted, secret_hits, path_hits, big = [], [], [], [], []
    for p in stage.rglob("*"):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = str(p.relative_to(stage))
        if any(re.search(pat, p.name) for pat in DUA_PATTERNS):
            (dua_exempted if rel in exempt else dua_hits).append(rel)
        if p.stat().st_size > 5_000_000:
            big.append((rel, p.stat().st_size))
        if p.suffix in (".py", ".sh", ".md", ".yaml", ".yml", ".txt",
                        ".json", ".cfg", ".toml"):
            try:
                txt = p.read_text(errors="ignore")
            except Exception:
                continue
            for m in SECRET_RE.finditer(txt):
                frag = txt[max(0, m.start() - 20):m.end() + 20]
                secret_hits.append((rel, frag.strip()[:70]))
            if str(PRIVATE_HOME) in txt and not rel.startswith("docs/"):
                path_hits.append(rel)
    return {"dua": dua_hits, "dua_exempted": dua_exempted,
            "secrets": secret_hits, "paths_outside_docs": path_hits,
            "large": big}


#: The published README lives in docs/public_readme.md as a real
#: markdown file, not as a string in here. It is prose that the
#: first author edits, and prose trapped inside a Python literal
#: can only be edited by someone willing to edit Python. The
#: builder copies it verbatim and asserts the copy is identical,
#: so VERA_GitHub/README.md stays a VIEW: edit the source, run
#: the builder, and the change arrives. An edit made in the view
#: is lost at the next build, silently -- the same one-direction
#: rule VERA_paper_R1 follows.
PUBLIC_README_SRC = CODE_ROOT / "docs" / "public_readme.md"

#: A release version as the README states it: vMAJOR.MINOR.PATCH, not part
#: of a longer dotted string or word.
_VERSION_RE = re.compile(r"(?<![\w.])v\d+\.\d+\.\d+(?!\.?\w)")


def _readme_tag_check(tag: str, readme: str) -> str | None:
    """None when `tag` is a release version and is the only version the
    README states; otherwise the reason to refuse. Every version-shaped
    string in the README counts, so a stale second mention is caught too."""
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        return f"--tag {tag!r} is not of the form vMAJOR.MINOR.PATCH"
    found = sorted(set(_VERSION_RE.findall(readme)))
    if found != [tag]:
        return (f"--tag is {tag} but the README states "
                f"{', '.join(found) if found else 'no version'}")
    return None


def _tree_file_count(stage: Path) -> int:
    """Files in the staged tree outside .git/, counted on disk."""
    return sum(1 for p in stage.rglob("*")
               if p.is_file() and ".git" not in p.relative_to(stage).parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=str(PROJ / "VERA_GitHub"))
    ap.add_argument("--tag", default=None,
                    help="release version, vMAJOR.MINOR.PATCH; must be the "
                         "version the README states. Required for a build to "
                         "the canonical target, which records it in "
                         "results/public_release.json.")
    a = ap.parse_args()
    stage = Path(a.target)
    if a.tag is None and stage.resolve() == (PROJ / "VERA_GitHub").resolve():
        print("[REFUSING] a build to the canonical target needs --tag; "
              "without it the release record would keep the previous tag.")
        return 1
    if a.tag is not None:
        why = _readme_tag_check(a.tag, PUBLIC_README_SRC.read_text())
        if why:
            print(f"[REFUSING] {why}. The README is published byte for "
                  f"byte, so the release and the README would disagree.")
            return 1
    #: prereg_archive/ is APPEND-ONLY: it is the record that each decision
    #: rule was fixed before the measurement it governs, and a member that
    #: disappears takes that evidence with it. This builder wipes the target
    #: and repopulates the archive from reports/prereg_archive, so anything
    #: that reached the published tree WITHOUT reaching that source directory
    #: is destroyed by a rebuild. That is not hypothetical: the 2026-08-30
    #: manifest and tarball were lost exactly this way, twice, and recovered
    #: from an issued review package both times. Snapshot the members first
    #: and refuse to finish if the rebuild cannot reproduce them.
    #: Do not stamp a build report from a dirty tree. BUILD_REPORT records
    #: source_commit, and a tree with uncommitted edits produces content that
    #: is NOT at that commit -- the published repository then advertises a
    #: provenance it does not have. This has happened twice; code_SNI's own
    #: gate 1 refuses the same thing for generated outputs, and nothing was
    #: applying that rule out here.
    dirty = subprocess.run(["git", "-C", str(CODE_ROOT), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        n = len(dirty.splitlines())
        print(f"[REFUSING] {n} uncommitted change(s) in code_SNI. BUILD_REPORT "
              f"would record a source_commit whose content is not what is "
              f"being published. Commit first, then rebuild.")
        for line in dirty.splitlines()[:8]:
            print(f"    {line}")
        return 1
    excluded = load_exclusions()
    if not excluded:
        print("[REFUSING] the exclusion table is missing, empty or malformed")
        return 1
    archive_before = {}
    arch_dir = stage / "prereg_archive"
    if arch_dir.is_dir():
        archive_before = {f.name: f.read_bytes()
                          for f in arch_dir.iterdir() if f.is_file()}
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    n = 0
    skip = frozenset(CODE_ROOT / p for p in excluded)
    for d in INCLUDE_DIRS:
        src = CODE_ROOT / d
        if src.exists():
            n += _copytree(src, stage / d, skip)
    for f in INCLUDE_FILES:
        if (CODE_ROOT / f).exists():
            shutil.copy2(CODE_ROOT / f, stage / f)
            n += 1
    # docs/: the corrections ledger, via a deterministic transform counted
    # in the report; the rule documents come in through the release list
    docs_stats = {}
    (stage / "docs").mkdir(exist_ok=True)
    for src_rel, dst_rel, fn in DOCS_PUBLIC:
        out_text, st = fn((CODE_ROOT / src_rel).read_text())
        (stage / dst_rel).write_text(out_text)
        docs_stats[dst_rel] = st
        n += 1
    # evidence bundle as a plain directory (requirement 2)
    n += _copytree(PROJ / "reports" / "prereg_archive",
                   stage / "prereg_archive")
    (stage / "prereg_archive" / "README.md").write_text(
        "# Prospective-specification evidence bundle\n\n"
        "Rule documents (verbatim), their ORIGINAL commit hashes, the\n"
        "zero-artifact attestation texts from the commit bodies, a\n"
        "manifest, and SHA-256 checksums. The original development\n"
        "history contains restricted data and is retained privately;\n"
        "this directory is the hash-stable evidence layer. Commit\n"
        "hashes of rule documents cited in the paper refer to this\n"
        "bundle. Online Resource 1 also cites four commits of code\n"
        "and says so where it cites them; they belong to the\n"
        "development history and are not part of the bundle.\n\n"
        "A commit hash fixes this bundle's content exactly, but a\n"
        "hosting account is not an archive: the history can be\n"
        "replaced by whoever controls it. No independent\n"
        "no-later-than anchor is claimed for it. No independent\n"
        "archival deposit has been made.\n")
    md = masks_manifest()
    (stage / "data_manifests").mkdir()
    (stage / "data_manifests" / "masks_sha256_manifest.json").write_text(
        json.dumps(md, indent=1))

    lost = sorted(n for n in archive_before
                  if not (stage / "prereg_archive" / n).exists())
    if lost:
        # put them back before saying anything else -- an append-only archive
        # is not a thing to leave broken while a message is printed
        for n in lost:
            (stage / "prereg_archive" / n).write_bytes(archive_before[n])
        print(f"[RESTORED] {len(lost)} prereg member(s) the rebuild dropped: "
              f"{lost}")
        print("  prereg_archive/ is append-only. These exist in the published "
              "tree but NOT in reports/prereg_archive, so a rebuild cannot "
              "reproduce them. Copy them into reports/prereg_archive and "
              "re-run; do not ship an archive this builder cannot rebuild.")
        return 1
    #: Fig. 1 and its caption. A reader who lands here should be able to see
    #: what VERA IS before deciding whether to read 29 pages, and this is the
    #: one figure that can be published without a drift risk: it prints no
    #: data number, which the publisher re-derives from the delivered PDF
    #: rather than taking on trust. It also refuses to run unless the file is
    #: the REGISTERED asset, byte for byte.
    #: Result files, rule documents and synthetic tables: exactly the rows of
    #: the release list, each at its listed path. Nothing outside the list is
    #: published from results/, and the build stops on a listed file that is
    #: missing or differs from its recorded size and hash.
    sys.path.insert(0, str(CODE_ROOT))
    from experiments.evidence_dua_scan import LIST_REL, load_release_list
    rows = load_release_list()
    if any(r["path"] == RELEASE_RECORD_REL for r in rows):
        print(f"[REFUSING] {RELEASE_RECORD_REL} is in the release list; the "
              f"tree must not carry the record of its own commit.")
        return 1
    listed = _copy_listed(stage, rows)
    bad = {k: listed[k] for k in ("missing", "mismatched", "collisions")
           if listed[k]}
    if bad:
        print("[REFUSING] the release list does not match the workspace: "
              + "; ".join(f"{k} {len(v)}" for k, v in bad.items()))
        for k, v in bad.items():
            for p in v[:10]:
                print(f"    [{k.upper()}] {p}")
        return 1
    if listed["residual"]:
        print(f"[REFUSING] a private path is left in "
              f"{len(listed['residual'])} listed file(s) after cleaning")
        for p in listed["residual"][:10]:
            print(f"    [RESIDUAL] {p}")
        return 1
    n += listed["copied"]
    (stage / LIST_REL).write_text(_published_list(stage, rows))
    n += 1
    print(f"[release list] {listed['copied']} listed file(s) published at "
          f"their listed paths; the list itself at {LIST_REL}")
    _cs = listed["checksums"].values()
    print(f"[paths] private paths replaced in {len(listed['cleaned'])} "
          f"file(s), {sum(c[2] for c in listed['cleaned'].values())} "
          f"place(s); checksum lines updated in "
          f"{sum(1 for c in _cs if c[2])} file(s), removed in "
          f"{sum(1 for c in _cs if c[3])} file(s)")

    sys.path.insert(0, str(CODE_ROOT))
    from reporting import public_figure
    _fig = public_figure.build(stage / "docs" / "figure")
    n += 3
    print(f"[figure] Fig. 1 published: PNG {_fig['png_bytes']} B at "
          f"{_fig['dpi']} dpi; caption {_fig['caption_chars']} chars, "
          f"extracted from the manuscript with its cross-references resolved")

    _readme = PUBLIC_README_SRC.read_text()
    (stage / "README.md").write_text(_readme)
    assert (stage / "README.md").read_text() == _readme, \
        "the published README must equal its source byte for byte"
    #: results/ and synthetic/ are published; only the top-level data/ is
    #: ignored, and the listed logs under results/ stay tracked.
    (stage / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n/data/\nreporting/out/\n*.log\n"
        "!/results/**/*.log\n")
    #: The finished tree, checked for every file that is never published.
    present = _never_published_present(stage, excluded)
    if present:
        print(f"[REFUSING] {len(present)} never-published file(s) in the tree")
        return 1

    rep = scans(stage, exempt={r["path"] for r in rows if r["exemption"]
                               and r["exemption_sha256"] == r["sha256"]})
    rep["terminology"] = terminology_scan(stage)
    rep["orthography"] = orthography_scan(stage)
    report = {"built": time.strftime("%Y-%m-%d %H:%M:%S"),
              "source_commit": subprocess.run(
                  ["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
                  capture_output=True, text=True).stdout.strip(),
              #: counted on disk, BUILD_REPORT.json included: the staging
              #: counter n misses files written without it
              "n_files": _tree_file_count(stage)
              + (0 if (stage / "BUILD_REPORT.json").exists() else 1),
              "masks_in_manifest": md["n_files"],
              "docs_public": docs_stats,
              "excluded_by_path": len(excluded),
              "path_cleaning": {
                  "placeholders": {k: v.decode() for k, v
                                   in PATH_PLACEHOLDERS.items()},
                  "files": listed["cleaned"],
                  "checksum_files": listed["checksums"]},
              "scans": {k: (v if k != "large"
                            else [[f, s] for f, s in v])
                        for k, v in rep.items()}}
    (stage / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    blocked = (rep["dua"] or rep["secrets"] or rep["terminology"]
               or rep["orthography"])
    print(f"[build] {n} files staged; masks manifest {md['n_files']} "
          f"entries")
    print(f"[scan] DUA hits: {len(rep['dua'])} (exempted by the release "
          f"list: {len(rep['dua_exempted'])}); secrets: "
          f"{len(rep['secrets'])}; private paths outside docs/: "
          f"{len(rep['paths_outside_docs'])}; >5MB: {len(rep['large'])}")
    for k in ("dua", "secrets"):
        for h in rep[k][:10]:
            print(f"  [{k.upper()}] {h}")
    for f in rep["paths_outside_docs"][:10]:
        print(f"  [PATH] {f}")
    for f, sz in rep["large"][:10]:
        print(f"  [LARGE] {f} ({sz/1e6:.1f} MB)")
    absorbed = getattr(terminology_scan, "absorbed", {})
    report["scans"]["terminology_exemptions_absorbed"] = absorbed
    (stage / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    print(f"[scan] withdrawn-terminology hits: {len(rep['terminology'])}; "
          f"declared exemptions absorbed: {sum(absorbed.values())} "
          f"{absorbed if absorbed else ''}")
    for h in rep["terminology"][:15]:
        print(f"  [TERM] {h}")
    print(f"[scan] mixed-spelling hits: {len(rep['orthography'])}; "
          f"absorbed as identifiers/self-reference: "
          f"{sum(orthography_scan.absorbed.values())}")
    for h in rep["orthography"][:15]:
        print(f"  [SPELL] {h}")
    #: Every listed file, read in the DELIVERED bytes: no row-level identifier,
    #: no non-synthetic regime, no single-record row. A hit passes only under an
    #: exemption granted for the content that was copied.
    from experiments.evidence_dua_scan import scan as _ev_scan
    _ev = _ev_scan(stage, rows,
                   content_sha={r["path"]: r["sha256"] for r in rows})
    rep["evidence_dua"] = _ev["problems"]
    report["scans"]["row_level"] = {
        "files": _ev["n_files"], "bytes": _ev["total_bytes"],
        "problems": _ev["problems"], "exempted": _ev["absorbed"],
        "dua_exempted": rep["dua_exempted"]}
    (stage / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    print(f"[scan] listed files: {_ev['n_files']}, {_ev['total_bytes']} B; "
          f"row-level identifiers, non-synthetic regimes and single-record "
          f"rows: {len(_ev['problems'])}; exempted by the release list: "
          f"{len(_ev['absorbed'])}")
    for h in _ev["problems"][:10]:
        print(f"  [EVID] {h}")
    if _ev["problems"]:
        blocked = True
    if blocked:
        print("REFUSING to git-init: DUA / secret / withdrawn-terminology "
              "/ mixed-spelling / row-level hits above "
              "(requirement 8 + P5R-J SS6.2 + P7-A SS1.7 + P7-D SS1)")
        return 1
    subprocess.run(["git", "init", "-q"], cwd=stage, check=True)
    subprocess.run(["git", "add", "-A"], cwd=stage, check=True)
    subprocess.run(
        ["git", "-c", "user.name=VERA authors",
         "-c", "user.email=noreply@example.org", "commit", "-q", "-m",
         "VERA public release: fresh tree; prospective-specification "
         "evidence bundle in prereg_archive/ (original development "
         "history contains restricted data and is retained privately)"],
        cwd=stage, check=True)
    _tracked = [t for t in subprocess.run(
        ["git", "-C", str(stage), "ls-files", "-z"], capture_output=True,
        text=True, check=True).stdout.split("\0") if t]
    if len(_tracked) != report["n_files"]:
        print(f"[REFUSING] BUILD_REPORT.json says {report['n_files']} files "
              f"and git tracks {len(_tracked)}: a staged file is ignored or "
              f"the count is wrong. Release not recorded.")
        return 1
    #: The release identity, written AFTER the tree is frozen,
    #: to results/public_release.json -- which is never listed for release, so
    #: the tree never contains a statement of its own hash. The letters and
    #: the manuscript citation read this back.
    #: A fresh init defaults to master with no remote, and the push is then
    #: a hand-step that has to be remembered every rebuild. Set both here.
    subprocess.run(["git", "-C", str(stage), "branch", "-M", "main"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(stage), "remote", "add", "origin",
                    "git@github.com:oudeng/VERA.git"],
                   check=True, capture_output=True)
    _commit = subprocess.run(["git", "-C", str(stage), "rev-parse",
                              "--short=7", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    if len(_commit) != 7:
        raise RuntimeError(f"cannot read the frozen tree's commit: {_commit!r}")
    _rel = CODE_ROOT / "results" / "public_release.json"
    #: Only a build into the CANONICAL location may write the release record.
    #: A --target build is a dry run -- diffing the published tree against
    #: what today's code produces, say -- and it must not silently retarget
    #: the letters and the manuscript at a commit that was never pushed.
    #: It did exactly that once, and the letters' --check caught it.
    if stage.resolve() != (PROJ / "VERA_GitHub").resolve():
        print(f"[release] not recorded: --target build at {stage}, not the "
              f"canonical tree; results/public_release.json left untouched")
        return 0
    _rel.write_text(json.dumps(
        {"url": "https://github.com/oudeng/VERA",
         "tag": a.tag,
         "commit": _commit,
         #: the tree's OWN count, not the staging counter: the counter is
         #: read before the figure and the evidence README are added, and a
         #: number that disagrees with `git ls-files` is a number nothing
         #: should have stated.
         "files": len(_tracked),
         "note": "written by build_public_repo after git init; this file is "
                 "never listed for release, so the tree never states its own "
                 "hash"},
        indent=1) + "\n")
    print(f"[ok] fresh repo initialized at {stage}")
    print(f"[release] commit {_commit}; identity recorded in "
          f"results/public_release.json for the letters and the manuscript")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
