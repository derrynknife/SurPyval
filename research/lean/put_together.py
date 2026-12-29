"""Make README.md's tables and the list of files from the notes of the pages.

    python3 research/lean/put_together.py [--check]

Run it on the branch where the pages are put together. It reads the table of
each ``docs/proofs/lean/notes/<page>.md`` and

- tells of a theorem named there that is not in the file named beside it, of a
  file that is not there, and of a row without the six columns;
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


def look(page, rows):
    """What is wrong with the table of a page."""
    file_there = {f.stem for f in FILES.glob("*.lean")}
    for row in rows:
        if len(row) != 6:
            yield f"{page}: a row with {len(row)} columns: {row[0][:60]}"
            continue
        files = re.findall(r"(\w+)\.lean", row[4])
        for file in files:
            if file not in file_there:
                yield f"{page}: {row[0][:40]}: no file {file}.lean"
        known = set()
        for file in files:
            if file in file_there:
                known |= names(file)
        for theorem in re.findall(r"`([^`]+)`", row[3]):
            if theorem.rsplit(".", 1)[-1] not in known:
                yield f"{page}: {row[0][:40]}: {theorem} is not in {files}"


def main(check):
    told, parts = [], [START, ""]
    for note in sorted((HERE / "notes").glob("*.md")):
        rows = table(note.read_text(encoding="utf-8"))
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
    print("\n".join(told) or "every theorem named is in the file named")
    return bool(told) or (check and changed)


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
