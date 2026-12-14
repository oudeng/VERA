"""The two documents' working directories, and the flat views they submit as.

P5R-X, extended by P7-A SS2. Two layouts have to hold at once, and neither may
be maintained by hand:

  * paper_R1/main/ and paper_R1/esm/ -- one directory per document, each one
    COMPILABLE ON ITS OWN. `cd paper_R1/main && pdflatex paperY_main.tex` has
    to work with no environment set and no sibling directory present, which
    means the class, the style, the bibliography, the figures and the table
    fragments all have to be inside it.
  * VERA_paper_R1/main/ and VERA_paper_R1/esm/ -- the same two sets FLATTENED.
    Editorial Manager compiles from the files an author uploads and cannot
    process subfolders, so no directory path may survive in \\input,
    \\includegraphics or \\bibliography. The first author uploads the contents
    of VERA_paper_R1/main/.

Most of what a document needs is not written where the document lives: the
thirty-three generated fragments and two of the three figures are written by
the reporting generators into code_SNI/reporting/out/, and that stays their
one home. So both layouts are VIEWS, and three rules govern them:

  * ONE DIRECTION. The canonical home is the source. Nothing is ever edited
    in a view -- an edit made in one is lost at the next sync, silently, which
    is the worst way to lose an edit.
  * BYTE-IDENTICAL. Every copied file equals its source byte for byte, there
    is nothing extra, and there is nothing missing. --check asserts all three
    for both layouts and is wired into the packaging gates, so a stale or
    hand-edited view is a red gate rather than a surprise at submission.
    ONE EXCEPTION, in the flat submission view only (first author,
    2026-12-03; P8-B SS5): the source files a journal receives carry no
    internal process comments. paper_R1/ keeps every comment and generator
    header; the flat view gets each .tex and .bib through strip_tex /
    strip_bib below (rules R1-R5), and --check compares the view with the
    TRANSFORMED source, still byte for byte. Everything else (.bbl, .cls,
    .bst, figures) is copied unchanged, and MANIFEST.sha256 lists the
    digests of the files actually in the view.
  * ONE SET OF BYTES, THREE LAYOUTS. The .tex sources are layout-agnostic:
    \\genout tries Table/<name>, then the flat <name>, then the working-tree
    path, and \\graphicspath lists Fig/ and the flat directory. So the nested
    directory, the flat directory and the package's assembled view all compile
    from the same bytes -- which is what lets the restructure be proved in
    bytes rather than argued.

    PYTHONHASHSEED=2025 python experiments/sync_submission_sources.py
    PYTHONHASHSEED=2025 python experiments/sync_submission_sources.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
ROOT = CODE_ROOT.parent
PAPER = ROOT / "paper_R1"
GEN = CODE_ROOT / "reporting" / "out"
VIEW = ROOT / "VERA_paper_R1"
MANIFEST = "MANIFEST.sha256"

DOCS = ("main", "esm")

#: The files each document owns outright -- they are written by hand and live
#: in the document's own directory, so they are not copied from anywhere.
#: Everything else a document needs is a copy, and every copy is checked.
OWNED = {
    "main": ["paperY_main.tex", "references_Y.bib", "paperY_main.bbl",
             "sn-jnl.cls", "sn-vancouver-num.bst", "Fig/Fig_vera.pdf"],
    "esm": ["paperY_ESM.tex", "esm_corrections.tex"],
}

#: The document each one is built from.
TEX = {"main": "paperY_main.tex", "esm": "paperY_ESM.tex"}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------- #
# the comment strip for the submission view (P8-B SS5, rules R1-R7)
# --------------------------------------------------------------------- #
class ViewRuleError(ValueError):
    """A file the strip will not guess about (R4), or a .bib it cannot
    reduce without changing what BibTeX would read."""


#: Environments whose body TeX does not read as ordinary input: a '%' inside
#: one is content, not a comment, so the strip refuses rather than guesses.
_VERB_ENVS = ("verbatim", "verbatim*", "Verbatim", "Verbatim*", "lstlisting",
              "minted", "alltt", "comment")


def _comment_at(line: str):
    """Index of the first '%' that starts a comment, or None. A '%' preceded
    by an odd number of backslashes is the literal \\% and starts nothing."""
    i = 0
    while True:
        j = line.find("%", i)
        if j < 0:
            return None
        k, n = j - 1, 0
        while k >= 0 and line[k] == "\\":
            n += 1
            k -= 1
        if n % 2 == 0:
            return j
        i = j + 1


def _r4_sites(text: str) -> list:
    """R4: every '%' inside \\url{}, \\href{}{}, \\path{}, \\verb, or a
    verbatim-like environment -- places where it is not a comment marker."""
    sites = []
    env = None
    for no, line in enumerate(text.split("\n"), 1):
        m = re.search(r"\\begin\{(" + "|".join(re.escape(e) for e in _VERB_ENVS)
                      + r")\}", line)
        if env is None and m:
            env = m.group(1)
            rest = line[m.end():]
            if "%" in rest.split("\\end{" + env + "}")[0]:
                sites.append(f"line {no}: '%' inside {env}")
            if "\\end{" + env + "}" in rest:
                env = None
            continue
        if env is not None:
            body = line.split("\\end{" + env + "}")[0]
            if "%" in body:
                sites.append(f"line {no}: '%' inside {env}")
            if "\\end{" + env + "}" in line:
                env = None
            continue
        for m in re.finditer(r"\\(url|href|path)\s*\{", line):
            nargs = 2 if m.group(1) == "href" else 1
            j = m.end() - 1
            for _ in range(nargs):
                if j >= len(line) or line[j] != "{":
                    break
                depth, k = 0, j
                while k < len(line):
                    if line[k] == "{":
                        depth += 1
                    elif line[k] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    k += 1
                if "%" in line[j:k + 1]:
                    sites.append(f"line {no}: '%' inside \\{m.group(1)}")
                    break
                j = k + 1
        for m in re.finditer(r"\\verb\*?([^A-Za-z\s*])", line):
            end = line.find(m.group(1), m.end())
            if "%" in line[m.end():end if end >= 0 else len(line)]:
                sites.append(f"line {no}: '%' inside \\verb")
    return sites


def strip_tex(text: str, name: str = "") -> str:
    """R1 drop a whole-line comment (first non-blank character is '%');
    R2 keep the '%' of an inline comment and drop the text after it (the
    '%' still eats the newline); R3 leave a bare line-end '%' and every
    \\% untouched; R4 refuse when a '%' sits where it is not a comment."""
    if "\r" in text:
        raise ViewRuleError(f"{name}: carriage return in a .tex; not guessing")
    sites = _r4_sites(text)
    if sites:
        raise ViewRuleError(f"{name}: R4 -- " + "; ".join(sites[:8]))
    out = []
    for line in text.split("\n"):
        k = _comment_at(line)
        if k is None:
            out.append(line)
        elif line[:k].strip() == "":
            continue                      # R1
        elif line[k + 1:].strip() == "":
            out.append(line)              # R3
        else:
            out.append(line[:k + 1])      # R2
    return "\n".join(out)


_CITE = re.compile(r"\\(?:no)?cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")


def cited_keys(texts) -> set:
    """Keys a document cites, read from its sources with comments stripped."""
    keys = set()
    for t in texts:
        body = "\n".join(line[:k] if (k := _comment_at(line)) is not None
                         else line for line in t.split("\n"))
        for m in _CITE.findall(body):
            for k in m.split(","):
                if k.strip() == "*":
                    raise ViewRuleError("\\nocite{*}: every entry is cited; "
                                        "R5 would have nothing to drop")
                if k.strip():
                    keys.add(k.strip())
    return keys


def _bib_entries(text: str) -> list:
    """Top-level BibTeX entries as (type, key, start, end) -- end exclusive."""
    out, i = [], 0
    while True:
        m = re.compile(r"@\s*([A-Za-z]+)\s*([{(])").search(text, i)
        if not m:
            return out
        typ, opener = m.group(1).lower(), m.group(2)
        closer = "}" if opener == "{" else ")"
        depth, k = 0, m.end() - 1
        while k < len(text):
            c = text[k]
            if c == "{" or (c == opener and opener == "("):
                depth += 1
            elif c == "}" or (c == closer and closer == ")"):
                depth -= 1
                if depth == 0:
                    break
            k += 1
        else:
            raise ViewRuleError(f"unbalanced @{typ} entry at offset {m.start()}")
        key = text[m.end():k].split(",", 1)[0].strip()
        out.append((typ, key, m.start(), k + 1))
        i = k + 1


def strip_bib(text: str, keep: set) -> str:
    """R5: only the entries the document cites; nothing outside them; inside
    a kept entry, lines that start with '%' go; every other byte stays."""
    entries = _bib_entries(text)
    kinds = {t for t, *_ in entries}
    if kinds & {"string", "preamble"}:
        raise ViewRuleError("@string/@preamble present; not guessing which "
                            "entries depend on them")
    real = [e for e in entries if e[0] != "comment"]
    names = [k for _, k, _, _ in real]
    dup = sorted({k for k in names if names.count(k) > 1})
    if dup:
        raise ViewRuleError(f"duplicate .bib keys {dup[:4]}")
    missing = sorted(keep - set(names))
    if missing:
        raise ViewRuleError(f"cited but not in the .bib: {missing[:6]}")
    kept = []
    for typ, key, a, b in real:
        if key not in keep:
            continue
        body = "\n".join(l for l in text[a:b].split("\n")
                         if not l.lstrip().startswith("%"))
        if re.search(r"(?im)^\s*crossref\s*=", body):
            raise ViewRuleError(f"{key}: crossref -- the parent would have to "
                                f"be kept too; not guessing")
        kept.append(body)
    return "\n\n".join(kept) + "\n"


def _doc_keep(doc: str) -> set:
    """Cited keys of a document, cross-checked against its pre-compiled .bbl:
    the two must name the same entries, or the strip has no right answer."""
    tex = [src.read_text() for src, name in flat(doc) if name.endswith(".tex")]
    keys = cited_keys(tex)
    for src, name in flat(doc):
        if name.endswith(".bbl"):
            bbl = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}",
                                 src.read_text()))
            if bbl != keys:
                raise ViewRuleError(
                    f"{doc}: cited in the sources {len(keys)}, in {name} "
                    f"{len(bbl)}; differ by {sorted(keys ^ bbl)[:6]}")
    return keys


def transform(name: str, data: bytes, keep: set = None) -> bytes:
    """The bytes a view file must hold, given its working source (R1-R6)."""
    if name.endswith(".tex"):
        return strip_tex(data.decode("utf-8"), name).encode("utf-8")
    if name.endswith(".bib"):
        return strip_bib(data.decode("utf-8"), keep or set()).encode("utf-8")
    return data


def view_bytes(src: Path, name: str, doc: str) -> bytes:
    keep = _doc_keep(doc) if name.endswith(".bib") else None
    return transform(name, src.read_bytes(), keep)


def view_file_problem(name: str, work: bytes, view: bytes, keep: set = None):
    """None when `view` is exactly the transformed `work`; else the reason."""
    try:
        want = transform(name, work, keep)
    except ViewRuleError as e:
        return f"{name}: {e}"
    if want != view:
        return f"{name}: differs from its transformed source"
    return None


def view_rule_fixtures() -> list:
    """(passed, message) for one passing and one failing case per rule R1-R6.
    Used by --selftest here and by package_gates' selftest for gate 20."""
    out = []

    def case(ok, msg):
        out.append((bool(ok), msg))

    P = view_file_problem
    w = b"a\n% internal note (P8-X)\nb\n"
    case(P("f.tex", w, b"a\nb\n") is None, "R1: whole-line comment dropped -> pass")
    case(P("f.tex", w, w) is not None, "R1: whole-line comment left in the view -> red")
    w = b"\\genout{x.tex} % emitted by gen.py (P5R-K)\n"
    case(P("f.tex", w, b"\\genout{x.tex} %\n") is None,
         "R2: inline comment text dropped, its '%' kept -> pass")
    case(P("f.tex", w, w) is not None, "R2: inline comment text left -> red")
    case(P("f.tex", w, b"\\genout{x.tex} \n") is not None,
         "R2: the '%' itself removed (newline no longer eaten) -> red")
    w = b"\\newcommand{\\a}{%\n  b}%\n50\\% held out; a\\\\% note\n"
    case(P("f.tex", w, b"\\newcommand{\\a}{%\n  b}%\n50\\% held out; a\\\\%\n") is None,
         "R3: connector '%' and \\% untouched (\\\\% is a comment) -> pass")
    case(P("f.tex", w, b"\\newcommand{\\a}{\n  b}\n50\\% held out; a\\\\%\n") is not None,
         "R3: connector '%' removed -> red")
    case(P("f.tex", w, b"\\newcommand{\\a}{%\n  b}%\n50 held out; a\\\\%\n") is not None,
         "R3: \\% literal altered -> red")
    w = b"see \\url{https://x.org/a}% trailing note\n"
    case(P("f.tex", w, b"see \\url{https://x.org/a}%\n") is None,
         "R4: '%' after the \\url argument is an ordinary comment -> pass")
    for bad in (b"\\url{https://x.org/a%20b}\n", b"\\href{https://x.org/%7E}{x}\n",
                b"\\verb|50%|\n", b"\\begin{verbatim}\n% kept\n\\end{verbatim}\n"):
        r = P("f.tex", bad, bad)
        case(r is not None and "R4" in r, f"R4: refuses {bad[:22]!r}")
    w = (b"% header (P5R-M adjudication)\n@article{A,\n title={T},\n% note\n"
         b" year={2020}}\n\n% between\n@book{B,\n title={U}}\n")
    case(P("r.bib", w, b"@article{A,\n title={T},\n year={2020}}\n", {"A"}) is None,
         "R5: only the cited entry, no outside text, no %-lines inside -> pass")
    case(P("r.bib", w, w, {"A"}) is not None, "R5: uncited entry / outside text left -> red")
    r = P("r.bib", w, w, {"C"})
    case(r is not None and "not in the .bib" in r, "R5: a cited key missing from the .bib -> red")
    case(P("x.bbl", b"% bbl\n\\bibitem{A}\n", b"% bbl\n\\bibitem{A}\n") is None,
         "R6: .bbl copied unchanged -> pass")
    case(P("x.bbl", b"% bbl\n\\bibitem{A}\n", b"\\bibitem{A}\n") is not None,
         "R6: .bbl altered -> red")
    return out


def _pulled(doc: str) -> tuple:
    """(fragment names, figure names) the document's own source asks for.

    Derived from the source, never typed: a hand-kept list of thirty-three
    fragments goes stale the first time a section is added, and it goes stale
    SILENTLY -- the document still builds, because \\genout falls through to
    the working tree and finds the file there. It is the standalone directory
    and the submission that break, later, somewhere else.
    """
    s = (PAPER / doc / TEX[doc]).read_text()
    frags = {m if m.endswith(".tex") else m + ".tex"
             for m in re.findall(r"\\genout\{([^}]+)\}", s)}
    figs = {Path(m).name for m in
            re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", s)}
    return sorted(frags), sorted(figs)


def copies(doc: str) -> list:
    """(canonical source, path relative to the document directory)."""
    frags, figs = _pulled(doc)
    owned = set(OWNED[doc])
    out = []
    for name in frags:
        src = GEN / name
        if not src.exists():
            raise FileNotFoundError(
                f"{TEX[doc]} pulls in {name}, which is not in {GEN}. Run "
                f"reporting/regenerate_all.sh first.")
        out.append((src, f"Table/{name}"))
    for name in figs:
        if f"Fig/{name}" in owned:
            continue          # a delivered asset: the document IS its home
        src = GEN / name
        if not src.exists():
            raise FileNotFoundError(f"{TEX[doc]} includes {name}, absent from "
                                    f"{GEN} and not a registered asset")
        out.append((src, f"Fig/{name}"))
    return out


def files(doc: str) -> list:
    """Every file the document directory must hold, owned or copied."""
    return ([(PAPER / doc / rel, rel) for rel in OWNED[doc]]
            + [(src, rel) for src, rel in copies(doc)])


# --------------------------------------------------------------------- #
# the working directories: paper_R1/main and paper_R1/esm
# --------------------------------------------------------------------- #
def sync_working() -> dict:
    made = {}
    for doc in DOCS:
        n = 0
        for src, rel in copies(doc):
            dst = PAPER / doc / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or _sha(dst) != _sha(src):
                shutil.copy2(src, dst)
            n += 1
        #: A fragment that stops being pulled leaves a copy behind, and a
        #: stale copy in a directory that compiles on its own is exactly the
        #: figure-freshness defect one level down.
        keep = {rel for _, rel in files(doc)}
        for sub in ("Table", "Fig"):
            d = PAPER / doc / sub
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.is_file() and f"{sub}/{f.name}" not in keep:
                    if f.suffix in (".tex", ".pdf") and \
                            not f.name.endswith(".pptx"):
                        f.unlink()
        made[doc] = n
    return made


def check_working() -> dict:
    bad = []
    for doc in DOCS:
        d = PAPER / doc
        if not d.is_dir():
            bad.append(f"{doc}/ does not exist")
            continue
        for src, rel in files(doc):
            p = d / rel
            if not p.exists():
                bad.append(f"{doc}/{rel} missing")
            elif rel not in OWNED[doc] and _sha(p) != _sha(src):
                bad.append(f"{doc}/{rel} differs from "
                           f"{src.relative_to(ROOT)}")
    n = sum(len(files(d)) for d in DOCS)
    return {"pass": not bad, "n_files": n, "problems": bad,
            "detail": (f"paper_R1/main and paper_R1/esm hold {n} files, every "
                       f"copied one byte-identical to its canonical source"
                       if not bad else "; ".join(bad[:6]))}


# --------------------------------------------------------------------- #
# the submission views: VERA_paper_R1/main and VERA_paper_R1/esm, flat
# --------------------------------------------------------------------- #
def flat(doc: str) -> list:
    """(canonical source, FLAT name) -- Fig/ and Table/ collapse to the top."""
    out = [(src, Path(rel).name) for src, rel in files(doc)]
    names = [n for _, n in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"{doc}: two sources flatten onto {dup}. Editorial "
                         f"Manager has one namespace; so must this view.")
    return out


def _head() -> str:
    r = subprocess.run(["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "(no git)"


def build() -> dict:
    made = sync_working()
    VIEW.mkdir(parents=True, exist_ok=True)
    total, removed = 0, []
    for doc in DOCS:
        d = VIEW / doc
        d.mkdir(parents=True, exist_ok=True)
        deps = flat(doc)
        keep = {name for _, name in deps} | {MANIFEST}
        for f in sorted(d.iterdir()):
            if f.is_file() and f.name not in keep:
                f.unlink()
                removed.append(f"{doc}/{f.name}")
        digests = {}
        for src, name in deps:
            if name.endswith((".tex", ".bib")):
                data = view_bytes(src, name, doc)     # R1-R5
                (d / name).write_bytes(data)
                shutil.copystat(src, d / name)
            else:
                shutil.copy2(src, d / name)           # R6
            digests[name] = _sha(d / name)            # R7: what the view holds
        head = _head()
        lines = [
            f"# VERA_paper_R1/{doc} -- the HISC R1 submission set for the "
            f"{'main article' if doc == 'main' else 'supplementary material'}.",
            "#",
            "# A FLAT VIEW. Editorial Manager cannot process subfolders, so",
            "# upload the files in THIS directory, not the directory itself.",
            f"# Sources live in paper_R1/{doc}/ and code_SNI/reporting/out/.",
            "# Never edit a file here: the next sync overwrites it. Edit the",
            "# source, re-run experiments/sync_submission_sources.py, and the",
            "# change arrives.",
            "#",
            f"# generated from code_SNI {head}",
            "# columns: sha256  flat-name  <-  source path (repo-relative)",
            "#",
            "# Check a local copy against this set with:",
            "#     sha256sum -c MANIFEST.sha256",
            "#",
        ]
        for src, name in deps:
            lines.append(f"{digests[name]}  {name}")
        lines.append("#")
        lines.append("# provenance:")
        for src, name in deps:
            lines.append(f"#   {name}  <-  {src.relative_to(ROOT)}")
        (d / MANIFEST).write_text("\n".join(lines) + "\n")
        total += len(deps)
    #: The old flat-at-the-top layout is superseded by main/ + esm/. Files
    #: left over from it would be uploaded by anyone who kept the habit.
    for f in sorted(VIEW.iterdir()):
        if f.is_file():
            f.unlink()
            removed.append(f.name)
    return {"files": total, "per_doc": {d: len(flat(d)) for d in DOCS},
            "working_copies": made, "removed": removed, "head": _head()}


def check() -> dict:
    """Both layouts: every file identical to its source, nothing extra, nothing
    missing."""
    w = check_working()
    bad = list(w["problems"])
    if not VIEW.is_dir():
        bad.append("VERA_paper_R1 does not exist")
    else:
        stray = sorted(f.name for f in VIEW.iterdir() if f.is_file())
        if stray:
            bad.append(f"VERA_paper_R1 holds files outside main/ and esm/: "
                       f"{stray[:4]} -- the submission set is per document")
        for doc in DOCS:
            d = VIEW / doc
            if not d.is_dir():
                bad.append(f"VERA_paper_R1/{doc} does not exist")
                continue
            expected = {name: src for src, name in flat(doc)}
            present = {f.name for f in d.iterdir() if f.is_file()}
            for name in sorted(set(expected) - present):
                bad.append(f"VERA_paper_R1/{doc}/{name} missing")
            for name in sorted(present - set(expected) - {MANIFEST}):
                bad.append(f"VERA_paper_R1/{doc}/{name} is not in the set")
            for name in sorted(set(expected) & present):
                try:
                    want = view_bytes(expected[name], name, doc)
                except ViewRuleError as e:
                    bad.append(f"VERA_paper_R1/{doc}/{name}: {e}")
                    continue
                if hashlib.sha256(want).hexdigest() != _sha(d / name):
                    bad.append(f"VERA_paper_R1/{doc}/{name} differs from "
                               f"{expected[name].relative_to(ROOT)}"
                               + (" after the comment strip"
                                  if name.endswith((".tex", ".bib")) else ""))
    n = sum(len(flat(d)) for d in DOCS) if VIEW.is_dir() else 0
    return {"pass": not bad, "n_files": n, "n_working": w["n_files"],
            "problems": bad,
            "detail": (f"paper_R1/{{main,esm}} and VERA_paper_R1/{{main,esm}}: "
                       f"{w['n_files']} + {n} files, each byte-identical to "
                       f"its canonical source (in the view: .tex and .bib "
                       f"comment-stripped, R1-R5); nothing extra, nothing "
                       f"missing"
                       if not bad else "; ".join(bad[:6]))}


def _selftest() -> int:
    ok = True

    def c(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    for doc in DOCS:
        f = files(doc)
        c(len(f) > 15, f"{doc}: dependency list is derived, not typed "
                       f"({len(f)})")
        names = [n for _, n in flat(doc)]
        c(all("/" not in n for n in names),
          f"{doc}: every submitted name is flat -- Editorial Manager cannot "
          f"process subfolders")
        c(len(names) == len(set(names)),
          f"{doc}: no two sources flatten onto the same name")
    m = [n for _, n in flat("main")]
    c({"paperY_main.tex", "sn-jnl.cls", "sn-vancouver-num.bst",
       "paperY_main.bbl", "references_Y.bib"} <= set(m),
      "main: class, style, pre-compiled bbl and .bib are in the submission set")
    c("Fig_vera.pdf" in m, "main: the delivered Fig. 1 asset is in the set")
    #: The property the whole restructure rests on: the two layouts differ in
    #: where files sit, not in what they contain.
    for doc in DOCS:
        nested = {Path(rel).name: src for src, rel in files(doc)}
        c(nested == {n: s for s, n in flat(doc)},
          f"{doc}: the nested and flat layouts carry the same bytes under the "
          f"same names")
    #: P8-B SS5: the view's comment strip, one passing and one failing case
    #: per rule (the same fixtures run in package_gates' selftest, gate 20).
    for passed, msg in view_rule_fixtures():
        c(passed, msg)
    r = check()
    c(r["pass"], f"both layouts match their sources: {r['detail']}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--working-only", action="store_true",
                    help="populate paper_R1/{main,esm} and stop")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if a.check:
        r = check()
        print(json.dumps(r, ensure_ascii=False))
        print(("[OK] " if r["pass"] else "[RED] ") + r["detail"])
        return 0 if r["pass"] else 1
    if a.working_only:
        print(json.dumps(sync_working(), ensure_ascii=False))
        return 0
    r = build()
    print(json.dumps(r, ensure_ascii=False))
    print(f"[ok] {VIEW}/{{main,esm}} : {r['files']} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
