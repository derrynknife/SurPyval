#!/usr/bin/env python3
"""What the notes of the Lean files say of each page of theorems, as entries
of ``LEAN`` (``surpyval/utils/theorems.py``).

Each page of theorems that is in Lean has a note,
``docs/proofs/lean/notes/<page>.md``, with a row for each of its theorems: the
Lean theorems that say it, their files, and what they leave out. A note counts
only with the line ``Read: READY at <commit>``, which says that somebody who
did not write it has compared the statements with the page and the package.
Steps::

    python scripts/lean_notes.py           # write the entries, and tell
    python scripts/lean_notes.py --check   # fail if there is anything to do

The entries are written between two marks of ``theorems.py``, beside those that
are kept there by hand. Then run ``python scripts/proof_record.py``. What this
cannot tell is left to a reader, and named: whether a theorem that is in Lean
now answers a whole claim of the record (``[row.lean]`` in
``proof_record.toml``) or of a printed answer (``_BY_LEAN``).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
LEAN = ROOT / "docs" / "proofs" / "lean"
LIST = ROOT / "surpyval" / "utils" / "theorems.py"
BEGIN = "    # (written by scripts/lean_notes.py from the notes: begin)\n"
END = "    # (end: written by scripts/lean_notes.py)\n"
READY = re.compile(r"(?m)^\W*Read:\W+READY at (?P<commit>[0-9a-f]{7,40})\b")
#: The name of a theorem at the start of a cell, and a part of it
NAME = re.compile(
    r"\W*(?P<name>(?:Theorem|Lemma|Corollary|Proposition) "
    r"[A-Z]?\d*[a-z]?)(?P<part>[ ,]*\([a-z0-9]+\))?\W*$"
)
#: The same where it is stated on a page
STATED = re.compile(
    r"(?m)^\s*\*\*(?P<name>(?:Theorem|Lemma|Corollary|Proposition) "
    r"[A-Z]?\d*[a-z]?)(?:\.| \(|\*\*)"
)


class Row(NamedTuple):
    """What a note says of one theorem, or of a part of it."""

    name: str
    part: str
    by: "tuple[str, ...]"
    files: "tuple[str, ...]"
    left_out: str


def cells(line: str) -> list[str]:
    """The cells of a row of a table; a bar in code is text."""
    out, cell, code = [], "", False
    for mark in line.strip().strip("|"):
        code = code != (mark == "`")
        if mark == "|" and not code and not cell.endswith("\\"):
            out.append(cell.strip())
            cell = ""
        else:
            cell += mark
    return [*out, cell.strip()]


def rows(text: str) -> list[Row]:
    """The theorems of the first table of a note, its columns by their
    heads."""
    lines = text.splitlines()
    at = next((i for i, s in enumerate(lines) if s.startswith("|")), None)
    if at is None:
        return []
    head = cells(lines[at])
    found = []
    for line in lines[at + 2 :]:
        if not line.startswith("|"):
            break
        row = dict(zip(head, cells(line), strict=False))
        named = NAME.match(row.get("Of the page", ""))
        if named is None:
            continue
        by = re.findall(r"`([\w.'₀-₉]+)`", row.get("Lean theorem", ""))
        cell = row.get("File", "")
        files = re.findall(r"\w+(?=\.lean)|\b[A-Z][a-z]+[A-Z]\w*", cell)
        if not files and re.search(r"same|above", cell) and found:
            files = list(found[-1].files)
        left = row.get("What is left out", "").strip(" -.")
        left = left[:1].lower() + left[1:]
        found.append(
            Row(
                named["name"],
                (named["part"] or "").strip(" ,"),
                tuple(name.rpartition(".")[2] for name in by),
                tuple(files),
                left if by else left or "all of it",
            )
        )
    return found


def entries(found: list[Row]) -> dict[str, tuple[list[str], str]]:
    """For each theorem that Lean has something of, its Lean theorems and
    what they leave out."""
    out: dict[str, tuple[list[str], str]] = {}
    for name in dict.fromkeys(row.name for row in found):
        of = [row for row in found if row.name == name]
        by = list(dict.fromkeys(b for row in of for b in row.by))
        left = [
            f"{row.part}: {row.left_out}" if row.part else row.left_out
            for row in of
            if row.left_out
        ]
        if by:
            out[name] = by, "; ".join(left)
    return out


def _changed(paths: list[Path], commit: str) -> list[str]:
    """Those of ``paths`` that are not as they were at ``commit``."""
    if not paths:
        return []
    names = [str(path.relative_to(ROOT)) for path in paths]
    done = subprocess.run(
        [
            "git",
            "-c",
            "core.quotepath=off",
            "diff",
            "--name-only",
            commit,
            "--",
            *names,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if done.returncode:
        return [f"(commit {commit} is not here)"]
    return done.stdout.splitlines()


def _shown(text: str) -> str:
    """What of a page is compared with its Lean files: all below its first
    section, which begins after what the page is about."""
    return re.split(r"(?m)^(?:-{4,}|~{4,}|\^{4,})$", text, maxsplit=1)[-1]


def _page_changed(path: Path, commit: str) -> bool:
    """Whether the theorems on the page ``path`` are not as they were."""
    done = subprocess.run(
        ["git", "show", f"{commit}:{path.relative_to(ROOT).as_posix()}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    then, now = done.stdout, path.read_text(encoding="utf-8")
    return bool(done.returncode) or _shown(then) != _shown(now)


def _names(file: Path) -> set[str]:
    text = file.read_text(encoding="utf-8")
    stated = re.findall(
        r"(?m)^\s*(?:@\[[^\]]*\]\s*)?(?:theorem|lemma) (\S+)", text
    )
    return {name.rpartition(".")[2] for name in stated}


def page_of(note: Path) -> Path:
    """The page of theorems that ``note`` is about: that of its name, or, of
    ``<page>_<part>.md``, that of the longest beginning of it."""
    docs = ROOT / "docs"
    if note.stem == "first_page":
        return docs / "Proofs That a Fit Has a Solution.rst"
    name = note.stem
    while "_" in name and not (docs / "proofs" / f"{name}.rst").exists():
        name = name.rpartition("_")[0]
    return docs / "proofs" / f"{name}.rst"


def read(note: Path) -> tuple[dict[str, tuple[list[str], str]], list[str]]:
    """The entries of a page from its ``note``, and what is wrong with it."""
    page, text = note.stem, note.read_text(encoding="utf-8")
    found, told = rows(text), []
    ready = READY.search(text)
    if ready is None:
        return {}, [f"{page}: not read yet"]
    rst = page_of(note)
    if not rst.exists():
        return {}, [f"{page}: there is no such page"]
    stated = {
        named["name"]
        for named in STATED.finditer(rst.read_text(encoding="utf-8"))
    }
    listed = {row.name for row in found}
    told += [
        f"{page}: {n} is not on the page" for n in sorted(listed - stated)
    ]
    files = {
        name: LEAN / "SurpyvalProofs" / f"{name}.lean"
        for row in found
        for name in row.files
    }
    for name in [name for name, path in files.items() if not path.exists()]:
        told.append(f"{page}: there is no file {name}.lean")
        del files[name]
    there = {name for path in files.values() for name in _names(path)}
    for row in found:
        # (a cell can hold a formula beside the names)
        for name in sorted(set(row.by) - there):
            if "_" in name:
                told.append(f"{page}: {row.name}: no {name} in its files")
    found = [
        row._replace(by=tuple(name for name in row.by if name in there))
        for row in found
    ]
    changed = _changed([*files.values()], ready["commit"])
    if _page_changed(rst, ready["commit"]):
        changed.append(rst.name)
    for path in changed:
        told.append(f"{page}: {path} is not as it was read")
    return {
        name: (by, left)
        for name, (by, left) in entries(found).items()
        if name in stated
    }, told


def _without_a_row(pages: dict[str, list[dict]]) -> list[str]:
    """The theorems of pages with a note that Lean has nothing of, by the
    notes and by the list that is kept by hand."""
    by_hand = LIST.read_text(encoding="utf-8").split(BEGIN)[0]
    told = []
    for page, notes in sorted(pages.items()):
        text = (ROOT / "docs" / f"{page}.rst").read_text(encoding="utf-8")
        hand = by_hand.partition(f'"{page}": {{')[2].partition("\n    }")[0]
        stated = dict.fromkeys(m["name"] for m in STATED.finditer(text))
        left = [
            name
            for name in stated
            if f'"{name}":' not in hand
            and not any(name in found for found in notes)
        ]
        if left:
            told.append(f"{page}: Lean has nothing of {', '.join(left)}")
    return told


def _quoted(text: str, indent: str) -> list[str]:
    """``text`` as a string of Python, on lines of 79."""
    out, words = [], text.split(" ")
    while words:
        line = words.pop(0)
        while words and len(line) + len(words[0]) + len(indent) + 5 < 79:
            line += f" {words.pop(0)}"
        line += " " if words else ""
        out.append(indent + json.dumps(line, ensure_ascii=False))
    return out


def block(pages: dict[str, list[dict[str, tuple[list[str], str]]]]) -> str:
    """The entries as Python."""
    out = [BEGIN]
    for page, notes in sorted(pages.items()):
        # (a page with two notes has an entry of each)
        theorems: dict[str, list] = {}
        for note in notes:
            for name, found in note.items():
                theorems.setdefault(name, []).append(found)
        out.append(f"    {json.dumps(page)}: {{\n")
        for name, each in theorems.items():
            out.append(f"        {json.dumps(name)}: (\n")
            for by, left in each:
                out.append("            _in_lean(\n")
                out.append("\n".join(_quoted(" ".join(by), " " * 16)) + ",\n")
                if left:
                    said = "\n".join(_quoted(left, " " * 20))
                    out.append(f"                but=(\n{said}\n")
                    out.append("                ),\n")
                out.append("            ),\n")
            out.append("        ),\n")
        out.append("    },\n")
    return "".join([*out, END])


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    asked = parser.parse_args(argv)
    pages: dict[str, list[dict[str, tuple[list[str], str]]]] = {}
    told: list[str] = []
    for note in sorted((LEAN / "notes").glob("*.md")):
        found, wrong = read(note)
        told += wrong
        if found:
            at = page_of(note).relative_to(ROOT / "docs")
            page = at.with_suffix("").as_posix()
            pages.setdefault(page, []).append(found)
    told += _without_a_row(pages)
    old = LIST.read_text(encoding="utf-8")
    before, rest = old.split(BEGIN)
    new = before + block(pages) + rest.split(END, 1)[1]
    print("\n".join(told) or "nothing is wrong with the notes")
    if asked.check:
        return int(new != old)
    LIST.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
