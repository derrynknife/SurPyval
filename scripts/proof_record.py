#!/usr/bin/env python3
"""The proof record of the documentation (``docs/Proof Record.rst``): of
each model, whether a best answer exists and whether the fit is proven to be
it.

The page is made from ``surpyval/tests/conformance/proof_record.toml``,
which says at its top what a row holds, and so are the tables of
``docs/When a Fit Has a Solution.rst``, whose text is by hand: they are
written to ``docs/solution_tables`` and included there. Nothing is fitted here;
``surpyval/tests/conformance/test_proof_record.py`` holds the rows to what
the fits say, and the page to the rows. Steps::

    python scripts/proof_record.py            # write the page
    python scripts/proof_record.py --check    # fail if the page is stale
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PAGE_PATH = ROOT / "docs" / "Proof Record.rst"
RECORD_PATH = ROOT / "surpyval" / "tests" / "conformance" / "proof_record.toml"

TABLES_PATH = ROOT / "docs" / "solution_tables"

MEASURES = {
    "likelihood": "Likelihood",
    "partial likelihood": "Partial likelihood",
    "MPS": "MPS",
    "MSE": "MSE",
    "MPP": "MPP",
    "MOM": "MOM",
    "estimating equations": "Estimating equations",
    "none": "None",
}
#: The four statements that are wanted of each model, with their columns.
STATEMENTS = {
    "existence": "Is there a best answer?",
    "peaks": "How many peaks?",
    "climb": "Does a climb with halved steps reach it?",
    "fit": "Is the fit in hand it?",
}


def record() -> list[dict[str, Any]]:
    """The rows of the record, in order."""
    return tomllib.loads(RECORD_PATH.read_text(encoding="utf-8"))["row"]


def _where(places: list[str]) -> str:
    return ", ".join(
        f"``{place}``" if place.endswith(".py") else f":doc:`{place}`"
        for place in places
    )


def _answer(word: str, more: str) -> str:
    return f"{word}: {more}" if more else word


def _table(
    add: Any, header: list[str], rows: list[list[str]], widths: list[int]
) -> None:
    add(".. list-table::")
    add("   :header-rows: 1")
    add(f"   :widths: {' '.join(map(str, widths))}")
    add("")
    for row in [header, *rows]:
        for k, cell in enumerate(row):
            add(f"   {'* -' if k == 0 else '  -'} {cell}".rstrip())
    add("")


def _heading(add: Any, text: str, line: str) -> None:
    add(text)
    add(line * len(text))
    add("")


NEEDS = {"exact": "Exactly when", "enough": "Enough"}


def _needs(add: Any, rows: list[dict[str, Any]]) -> None:
    """What the data need, a row of the table at a time."""
    known = [
        row for row in rows if {"needs", "none_where", "counted"} & row.keys()
    ]
    if not known:
        return
    add("*What the data need for a best answer to exist*")
    add("")
    for row in known:
        add(f"- **{row['models'].replace('`', '')}** ({row['data']})")
        add("")
        if "needs" in row:
            add(f"  - *{NEEDS[row['needs_is']]}:* {row['needs']}")
        if "none_where" in row:
            add(f"  - *There is none where:* {row['none_where']}")
        if "counted" in row:
            add(f"  - *Still refused by a count:* {row['counted']}")
        for key, words in (
            ("just_enough", "Just enough"),
            ("just_short", "Just short"),
        ):
            if key in row:
                fits = ", ".join(f"``{text}``" for text in row[key])
                add(f"  - *{words}:* {fits}")
        add("")


def _claim(row: dict[str, Any], statement: str) -> str:
    """What ``row`` claims of a statement, or ``""`` where that is open."""
    if statement == "existence":
        claims = {"exact": "Exact condition", "enough": "Enough"}
        if "needs_is" in row:
            return claims[row["needs_is"]]
        if row["exists"] in ("depends", "no") or "none_where" in row:
            return "None on some data"
        return ""
    if statement == "peaks":
        said = str(row.get("peaks", ""))
        if said == "more than one":
            said += ", the most not known"
        said = said[:1].upper() + said[1:]
        more = row.get("peaks_on", "")
        return f"{said}, {more}" if more else said
    if statement == "climb":
        said = {"yes": "Yes", "no": "No"}.get(row.get("climb", ""), "")
        more = row.get("climb_on", "")
        return f"{said}, {more}" if more else said
    said = {"yes": "At the fit", "some": "At the fit", "no": ""}[row["proven"]]
    if "on_request" in row:
        asked = f"on request: {row['on_request']}"
        said = f"{said}; {asked}" if said else asked[0].upper() + asked[1:]
    return said


def _status(row: dict[str, Any], statement: str) -> str:
    """``"proven"`` where a written theorem is named, ``"argued"`` for a
    claim without one, and ``"open"``."""
    if not _claim(row, statement):
        return "open"
    named = row.get("proofs", {}).get(statement)
    return "proven" if named else "argued"


def _cell(row: dict[str, Any], statement: str) -> str:
    if row["measure"] == "none":
        return "--"
    status = _status(row, statement)
    if status == "open":
        return "Open"
    text = f"{_claim(row, statement)}, *{status}*"
    if statement == "fit":
        notes = [row.get("on", "")]
        if "peak" in row and row["peak"] != "no":
            notes.append(f"a peak: {row.get('peak_on', 'yes')}")
        said = "; ".join(note for note in notes if note)
        text += f" ({said})" if said else ""
    return text


def _named(places: dict[str, list[str]]) -> str:
    """The theorems of a row, each once, by page."""
    pages: dict[str, list[str]] = {}
    for place in dict.fromkeys(p for named in places.values() for p in named):
        page, _, theorem = place.partition(": ")
        pages.setdefault(page, []).append(theorem)
    return "; ".join(
        f":doc:`{page}` ({', '.join(theorems)})"
        for page, theorems in pages.items()
    )


def _argument(row: dict[str, Any]) -> str:
    named = _named(row.get("proofs", {}))
    return "; ".join(text for text in (named, _where(row["where"])) if text)


def _totals(add: Any, rows: list[dict[str, Any]]) -> None:
    body = []
    for statement, title in STATEMENTS.items():
        counts: Counter = Counter()
        for row in rows:
            counts[_status(row, statement)] += len(row.get("cases", []))
        kinds = ("proven", "argued", "open")
        body.append([title, *(str(counts[kind]) for kind in kinds)])
    _table(add, ["", "Proven", "Argued", "Open"], body, [55, 15, 15, 15])


def render() -> str:
    """The page."""
    rows = record()
    lines: list[str] = []
    add = lines.append
    add(".. This page is written by scripts/proof_record.py from")
    add("   surpyval/tests/conformance/proof_record.toml; do not edit it by")
    add("   hand.")
    add("")
    _heading(add, "Proof Record", "=")
    add(
        "A fit looks for the parameter values that are the best by some "
        "measure, the likelihood most often. This page is the record, for "
        "every model, kind of data and measure, of what is known of the best "
        "answer and of the fit, and on what grounds. :doc:`Parametric "
        'Estimation` explains the arguments, under "Proof of the maximum".'
    )
    add("")
    add(
        "A model says the same of its own fit. ``model.maximum`` is "
        "``'verified'`` where the fit is proven to be the best, and "
        "``model.maximum_exists`` is ``True`` where some values are proven "
        "to be, ``False`` where none are, and ``None`` where neither is "
        "known. ``model.maximum_check()`` tries a proof that is too slow for "
        "every fit, where the model has one, and says what it found."
    )
    add("")
    add(
        "Whether there is one depends on the data. Under each table is what "
        "they need, where that is known: a condition that decides it "
        "(*exactly when*), or one that is *enough*, with the data that have "
        "none. Data that fall short are "
        "refused, and the fits beside each condition are on the two sides of "
        "it. *Still refused by a count* names the fits that are refused where "
        "they have fewer distinct failures than parameters to fit. That is a "
        "rule of thumb and no proof."
    )
    add("")
    add(
        "Four things are asked of each model, kind of data and measure. "
        "*Is there a best answer?* A condition on the data that decides it "
        "(*exact*), one that is *enough*, or the data on which there is "
        "*none*. *How many peaks* can there be, on any data? *Does a climb "
        "reach it*, from any start? (A climb goes uphill, and halves a step "
        "until it gains enough. SurPyval's own searches are not shown to be "
        "of that kind, and nothing rests on it: the last answer is about the "
        "fit, however it was found.) And *is the fit in hand it*: a proof "
        "made of the numbers that were returned, *at the fit* or *on request*, by "
        "``maximum_check()``. A fit so proven shows that there is a best "
        "answer too, whatever is known of the condition."
    )
    add("")
    add(
        "Each answer is *proven*, *argued* or *open*. It is **proven** only "
        "where a written theorem is named, whose proof can be read with "
        "pencil and paper. It is **argued** where the reasoning is in the "
        "code's documentation or a chapter of the guide and has not been "
        "written out so. No number of samples makes either. *Open* is no sign "
        "of a fault in the fit. A known hazard ratio (``hr=``) is left out of "
        "every row."
    )
    add("")
    _heading(add, "Totals", "-")
    add(
        "The models of the conformance suite, on the data that each is "
        "registered with. Those that maximise nothing are left out."
    )
    add("")
    _totals(add, [row for row in rows if row["measure"] != "none"])
    for section in dict.fromkeys(row["section"] for row in rows):
        _heading(add, section, "-")
        _table(
            add,
            ["Models", "Data", "Measure", *STATEMENTS.values(), "Where"],
            [
                [
                    row["models"],
                    row["data"],
                    MEASURES[row["measure"]],
                    *(_cell(row, statement) for statement in STATEMENTS),
                    _argument(row),
                ]
                for row in rows
                if row["section"] == section
            ],
            [20, 12, 8, 12, 9, 9, 17, 13],
        )
        _needs(add, [row for row in rows if row["section"] == section])
    return "\n".join(lines).rstrip() + "\n"


# -- the tables of "When a Fit Has a Solution" ------------------------------

KINDS = {
    "failures": "Failures only",
    "running": "Failures and running units",
    "mixed": "Any mix with an exact failure or an interval",
    "inspected": "Only units found failed or still running",
}
WINDOWS = {
    "left": "Left truncation (late entry)",
    "right": "Right truncation",
    "both": "Both",
}
#: Each table: its caption, its columns and their widths
TABLES: dict[str, tuple[str, list[str], list[int]]] = {
    "without": (
        "By maximum likelihood, without truncation",
        ["Family", *KINDS.values()],
        [28, 18, 18, 18, 18],
    ),
    "with": (
        "By maximum likelihood, with truncation",
        ["Family", *WINDOWS.values()],
        [28, 24, 24, 24],
    ),
    "options": (
        "With an option, by maximum likelihood, without truncation",
        ["Option", "What the data need", "In the package"],
        [24, 46, 30],
    ),
    "methods": (
        "By the other fitting methods",
        ["Method", "What is known", "In the package"],
        [24, 38, 38],
    ),
    "covariates": (
        "By maximum likelihood (Cox models: by the partial likelihood)",
        ["Model", "What the data need", "In the package"],
        [34, 40, 26],
    ),
    "recurrent": (
        "By maximum likelihood",
        ["Model", "What the data need", "In the package"],
        [34, 40, 26],
    ),
    "others": (
        "",
        ["Model", "What the data need", "In the package"],
        [34, 40, 26],
    ),
    "checking": ("", ["Model", "What the argument covers"], [38, 62]),
}


def _words(state: str, on: str = "") -> str:
    """A state in the words of the page; what is claimed of the fit is
    ``FIT`` until it is known whether a theorem is named."""
    checked = {
        "tested": "Condition checked",
        "mostly tested": "Condition mostly checked",
    }
    if state in ("open", "not taken"):
        return state[0].upper() + state[1:]
    before, _, after = state.rpartition(", ")
    if after != "proven":
        return checked[state]
    fit = f"fit FIT{on}"
    return f"{checked[before]}; {fit}" if before else fit


def _state(state: str, note: str = "") -> str:
    return f"{_words(state)} ({note})" if note else _words(state)


def _over_kinds(states: dict[str, str]) -> str:
    """One cell for the four kinds of rows: what holds of all that the
    family takes, and the kinds on which the fit is proven besides."""
    taken = {k: v for k, v in states.items() if v != "not taken"}
    if len(set(taken.values())) == 1:
        return _state(next(iter(taken.values())))
    proven = [k for k, v in taken.items() if v.endswith("proven")]
    rest = {v.removesuffix(", proven") for v in taken.values()} - {"proven"}
    if proven not in (["failures"], ["failures", "running"]) or len(rest) != 1:
        raise ValueError(f"no words for the cells {states}")
    on = "failures" if proven == ["failures"] else "failures and running units"
    only = " only" if proven == ["failures"] else ""
    if rest == {"open"}:
        return f"{_words('proven', f' on {on}{only}')}, else open"
    return _words(f"{rest.pop()}, proven", f" on {on}{only}")


def _linked(places: list[str]) -> str:
    """Theorems by name, each a link to its page."""
    split = [place.partition(": ") for place in places]
    return ", ".join(f":doc:`{name} </{page}>`" for page, _, name in split)


def _grounded(cell: str, proofs: dict[str, list[str]]) -> str:
    """``cell`` with the theorems it rests on, or ``argued``."""
    condition, fit = proofs.get("existence"), proofs.get("fit")
    if condition:
        cell = cell.replace("checked", f"checked ({_linked(condition)})")
    word = f"proven ({_linked(fit)})" if fit else "argued"
    cell = cell.replace("FIT", word)
    return cell[0].upper() + cell[1:]


def solution_table(name: str) -> str:
    """One table of the page, as reStructuredText."""
    record = tomllib.loads(RECORD_PATH.read_text(encoding="utf-8"))
    caption, header, widths = TABLES[name]
    body = []
    for line in (e for e in record["line"] if e["table"] == name):
        notes = line.get("notes", {})
        if name == "without":
            cells = [
                _state(line["cells"]["none"][kind], notes.get(kind, ""))
                for kind in KINDS
            ]
        elif name == "with":
            cells = [_over_kinds(line["cells"][w]) for w in WINDOWS]
        elif name == "checking":
            cells = [line["covers"]]
        else:
            cells = [line["needs"], line["state"]]
        if "cells" in line:
            cells = [_grounded(cell, line.get("proofs", {})) for cell in cells]
        body.append([line["models"], *cells])
    lines = [
        ".. This table is written by scripts/proof_record.py from",
        "   surpyval/tests/conformance/proof_record.toml; do not edit it.",
        "",
        f".. list-table:: {caption}".rstrip(),
        "   :header-rows: 1",
        "   :class: wrap-cells",
        f"   :widths: {' '.join(map(str, widths))}",
        "",
    ]
    for row in [header, *body]:
        for k, cell in enumerate(row):
            lines.append(f"   {'* -' if k == 0 else '  -'} {cell}")
    return "\n".join(lines) + "\n"


def written() -> dict[Path, str]:
    """Every file that the record makes, with its text."""
    return {
        PAGE_PATH: render(),
        **{
            TABLES_PATH / f"{name}.inc": solution_table(name)
            for name in TABLES
        },
    }


def check() -> int:
    stale = [
        path.name
        for path, text in written().items()
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]
    if stale:
        print(
            f"stale: {', '.join(stale)}; run python scripts/proof_record.py",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The proof record (docs/Proof Record.rst)."
    )
    parser.add_argument(
        "--check", action="store_true", help="fail if the page is stale"
    )
    if parser.parse_args(argv).check:
        return check()
    TABLES_PATH.mkdir(exist_ok=True)
    for path, text in written().items():
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
