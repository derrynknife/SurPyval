"""Make README.md's tables and the list of files from the notes of the pages.

    python3 research/lean/put_together.py [--check]

Run it on the branch where the pages are put together. It reads the table of
each ``docs/proofs/lean/notes/<page>.md`` and

- tells of a theorem named there that is not in the file named beside it, of a
  file that is not there, and of a row without the six columns;
- tells of a theorem in the first column that the page does not have, of a
  theorem of the page that has no row, and of a note without the line
  ``Read: READY at <commit>``;
- writes the tables, page by page, into ``README.md`` between its two marks;
- writes ``SurpyvalProofs.lean``, which imports every file but the few that
  take minutes.

With ``--check`` it writes nothing, and fails if there is anything to write or
to tell.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "docs" / "proofs" / "lean"
FILES = HERE / "SurpyvalProofs"
START = "<!-- The tables of the notes begin here (put_together.py) -->"
END = "<!-- The tables of the notes end here -->"
#: What a page calls a theorem
NAME = re.compile(
    r"((?:Theorem|Lemma|Corollary|Proposition)(?: [A-Z]?\d+[a-z]?)?)\b"
)
#: Files that take minutes, and what only they import
LONG = {
    "BestOf200",
    "CountOf200",
    "CountStripsA",
    "CountStripsB",
    "CountStripsC",
    "CountStripsD",
    "CountTactics",
}


def cells(line):
    """The cells of a row of a table; a bar in code or after ``\\`` is text."""
    out, cell, code = [], "", False
    for i, mark in enumerate(line.strip().strip("|")):
        if mark == "`":
            code = not code
        if mark == "|" and not code and not cell.endswith("\\"):
            out.append(cell.strip())
            cell = ""
        else:
            cell += mark
    return [*out, cell.strip()]


def table(text):
    """The rows of the first table of a note, without its head."""
    lines = text.splitlines()
    at = next((i for i, s in enumerate(lines) if s.startswith("|")), None)
    if at is None:
        return []
    rows, body = [], at + 2
    for line in lines[body:]:
        if not line.startswith("|"):
            break
        rows.append(cells(line))
    return rows


def names(file):
    """The last names of what a file proves or defines."""
    text = (FILES / f"{file}.lean").read_text(encoding="utf-8")
    found = re.findall(
        r"^(?:@\[[^\]]*\] )?(?:private |protected )?(?:noncomputable )?"
        r"(?:theorem|lemma|def|structure|abbrev|instance) ([^\s:({\[]+)",
        text,
        re.M,
    )
    return {name.rsplit(".", 1)[-1] for name in found}


def in_full(rows, text):
    """The rows with their files' names in full, where the note says what
    they begin with: ``files that begin `Cox```, or ``Repair*.lean``."""
    there = {f.stem for f in FILES.glob("*.lean")}
    begin = re.findall(r"[Ff]iles that begin(?: with)? `(\w+)`", text)
    begin += re.findall(r"`(?:SurpyvalProofs/)?(\w+)\*\.lean`", text)
    if not begin:
        return rows
    out = []
    for row in rows:
        if len(row) == 6:
            row = list(row)
            for word in set(re.findall(r"(?<![\w`.])`(\w+)`(?![\w`])", row[4])):
                full = [b + word for b in begin if b + word in there]
                if full and not word.startswith(tuple(begin)):
                    row[4] = row[4].replace(f"`{word}`", f"`{full[0]}.lean`")
        out.append(row)
    return out


def look(page, rows):
    """What is wrong with the table of a page."""
    file_there = {f.stem for f in FILES.glob("*.lean")}
    for row in rows:
        if len(row) != 6:
            yield f"{page}: a row with {len(row)} columns: {row[0][:60]}"
            continue
        files = re.findall(r"(\w+)\.lean", row[4])
        files += [
            w for w in re.findall(r"\w+", f"{row[3]} {row[4]}") if w in file_there
        ]
        for file in files:
            if file not in file_there:
                yield f"{page}: {row[0][:40]}: no file {file}.lean"
        known = set()
        for file in files:
            if file in file_there:
                known |= names(file)
        for theorem in re.findall(r"`([A-Za-z0-9_.']+)`", row[3]):
            if not known or not re.search("[_.]", theorem):
                continue  # ("The same" files, or a symbol)
            if re.match(r"[._]|\w_", theorem) or theorem.endswith(".lean"):
                continue  # (part of a name, a symbol, a file)
            if theorem.rsplit(".", 1)[-1] not in known:
                yield f"{page}: {row[0][:40]}: {theorem} is not in {row[4]}"


def page_of(note):
    """The page of a note, ``<page>.md`` or ``<page>_<part>.md``."""
    if note.stem == "first_page":
        return HERE.parents[1] / "Proofs That a Fit Has a Solution.rst"
    words = note.stem.split("_")
    for many in range(len(words), 0, -1):
        page = HERE.parent / f"{'_'.join(words[:many])}.rst"
        if page.exists():
            return page
    return None


def unlike_the_pages(notes):
    """Where the names in the first columns are not those of the page."""
    rows = {}
    for note, text in notes.items():
        page = page_of(note)
        if page is None:
            yield f"{note.stem}: there is no page of that name"
            continue
        rows.setdefault(page, set())
        for row in table(text):
            found = NAME.match(row[0].strip("*"))
            # (not "Lemma 1 of the first page")
            if found and not re.search(NAME.pattern + " of ", row[0]):
                rows[page].add(found.group(1))
    for page, named in rows.items():
        text = page.read_text(encoding="utf-8")
        there = {
            found.group(1)
            for line in re.findall(r"^\*\*(.+)", text, re.M)
            if (found := NAME.match(line))
        }
        for name in sorted(named - there):
            yield f"{page.stem}: the page has no {name}"
        if there - named:
            yield f"{page.stem}: no row for {', '.join(sorted(there - named))}"


def main(check):
    told, parts, notes = [], [START, ""], {}
    for note in sorted((HERE / "notes").glob("*.md")):
        notes[note] = note.read_text(encoding="utf-8")
        if not re.search(r"^Read: READY at [0-9a-f]{7,}", notes[note], re.M):
            told.append(f"{note.stem}: no line 'Read: READY at <commit>'")
        rows = in_full(table(notes[note]), notes[note])
        told += look(note.stem, rows)
        parts += [
            f"### {note.stem}",
            "",
            f"What was tried and found: [`notes/{note.name}`]"
            f"(notes/{note.name}).",
            "",
            "| Of the page | In one sentence | Data | Lean theorem | File "
            "| What is left out |",
            "| --- | --- | --- | --- | --- | --- |",
            *("| " + " | ".join(row) + " |" for row in rows),
            "",
        ]
    told += unlike_the_pages(notes)
    parts.append(END)
    readme = HERE / "README.md"
    old = readme.read_text(encoding="utf-8")
    before, rest = old.split(START)
    new = before + "\n".join(parts) + rest.split(END)[1]
    every = HERE / "SurpyvalProofs.lean"
    listed = re.findall(
        r"^import SurpyvalProofs\.(\w+)", every.read_text(), re.M
    )
    there = {f.stem for f in FILES.glob("*.lean")} - LONG
    listed = [n for n in listed if n in there]
    listed += sorted(there - set(listed))
    imports = "".join(f"import SurpyvalProofs.{n}\n" for n in listed)
    changed = new != old or imports != every.read_text(encoding="utf-8")
    if not check:
        readme.write_text(new, encoding="utf-8")
        every.write_text(imports, encoding="utf-8")
    print("\n".join(told) or "nothing to tell")
    return bool(told) or (check and changed)


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
