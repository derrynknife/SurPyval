#!/usr/bin/env python3
"""The proof record of the documentation (``docs/Proof Record.rst``): of
each model, whether a best answer exists and whether the fit is proven to be
it.

The page is made from ``surpyval/tests/conformance/proof_record.toml``,
which says at its top what a row holds, and so are the tables of
``docs/When a Fit Has a Solution.rst``, whose text is by hand: they are
written to ``docs/solution_tables`` and included there. Nothing is fitted here;
``surpyval/tests/conformance/test_proof_record.py`` holds the rows to what
the fits say, and the page to the rows. The paragraph at the top of each page
of theorems that says what Lean has of it is written by this script too, from
``LEAN`` in ``surpyval/utils/theorems.py``. Steps::

    python scripts/proof_record.py            # write the page
    python scripts/proof_record.py --check    # fail if the page is stale
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import textwrap
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PAGE_PATH = ROOT / "docs" / "Proof Record.rst"
RECORD_PATH = ROOT / "surpyval" / "tests" / "conformance" / "proof_record.toml"

TABLES_PATH = ROOT / "docs" / "solution_tables"


def _theorems() -> Any:
    """``surpyval/utils/theorems.py``, without the package."""
    path = ROOT / "surpyval" / "utils" / "theorems.py"
    spec = importlib.util.spec_from_file_location("theorems", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LISTS = _theorems()
READ, QUOTING, LEAN = _LISTS.READ, _LISTS.QUOTING, _LISTS.LEAN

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


#: How a claim can be known. The words come from :func:`_grounds` alone.
GROUNDS = ("proven", "worked out, not checked by Lean", "argued")


def _record() -> dict[str, Any]:
    found = tomllib.loads(RECORD_PATH.read_text(encoding="utf-8"))
    if other := set(found) - {"row", "line"}:
        raise ValueError(
            f"{RECORD_PATH.name} has {sorted(other)} beside its rows and "
            "lines. The theorems that somebody has read, or that Lean has "
            "checked, are in surpyval/utils/theorems.py."
        )
    for row in found.get("row", []):
        for statement, names in row.get("lean", {}).items():
            places = row.get("proofs", {}).get(statement)
            _checked(places, names, row["models"])
    for line in found.get("line", []):
        for window, kinds in (
            *line.get("proofs", {}).items(),
            *line.get("lean", {}).items(),
        ):
            by_cell = (
                window in ("none", *WINDOWS)
                and isinstance(kinds, dict)
                and set(kinds) <= set(KINDS)
                and all(set(k) <= {"existence", "fit"} for k in kinds.values())
            )
            if not by_cell:
                raise ValueError(
                    f"the line {line['models'][:40]!r} names its theorems as "
                    f"proofs.{window}: write them for each cell, "
                    "proofs.none.failures = {existence = [...], fit = [...]}"
                )
    return found


def record() -> list[dict[str, Any]]:
    """The rows of the record, in order."""
    return _record()["row"]


def _checked(places: "list[str] | None", names: list[str], of: str) -> None:
    """Refuse the Lean theorems ``names`` for a claim that rests on
    ``places`` where the list of what Lean has does not bear them out."""
    known = {name for by in LEAN.values() for each in by for name in each.by}
    if other := sorted(set(names) - known):
        raise ValueError(
            f"{of[:40]!r}: {other} are not in LEAN (surpyval/utils/"
            "theorems.py). Add them there to the theorem that they check."
        )
    here = {
        name
        for place in places or ()
        for each in LEAN.get(place, ())
        for name in each.by
    }
    if not names or not set(names) <= here:
        raise ValueError(
            f"{of[:40]!r}: {sorted(set(names) - here)} are not what Lean has "
            f"of {places}."
        )


def _grounds(
    places: "list[str] | None", names: "list[str] | None" = None
) -> str:
    """How a claim is known that rests on the theorems ``places`` of the
    documentation: ``"proven"`` where Lean has checked the whole of it, by
    its theorems ``names``."""
    if names:
        return GROUNDS[0]
    return GROUNDS[1] if places else GROUNDS[2]


def _linked(places: list[str]) -> str:
    """Theorems by name, each a link to its page."""
    split = [place.partition(": ") for place in places]
    return ", ".join(f":doc:`{name} </{page}>`" for page, _, name in split)


def _said(
    places: "list[str] | None",
    mark: str = "",
    names: "list[str] | None" = None,
) -> str:
    """The grounds in words, with the theorems."""
    word = f"{mark}{_grounds(places, names)}{mark}"
    if set(places or ()) & QUOTING:
        word += ", given a quoted theorem not yet compared with its source"
    return f"{word}: {_linked(places)}" if places else word


def _filled(text: str) -> str:
    """A text of the record with its theorems, ``[[page: Theorem 1]]``, or
    ``[[page: Theorem 1 | lean_name, other_name]]`` where Lean has checked
    what is said, in words."""

    def said(found: "re.Match[str]") -> str:
        pages, _, checked = found[1].partition(" | ")
        places = pages.split("; ")
        names = checked.split(", ") if checked else []
        if names:
            _checked(places, names, text)
        return _said(places, names=names)

    return re.sub(r"\[\[(.+?)\]\]", said, text)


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
        row
        for row in rows
        if {"needs", "none_where", "counted"} & row.keys()
        or row.get("rounding") == "enclosed"
    ]
    if not known:
        return
    add("*What the data need for a best answer to exist*")
    add("")
    for row in known:
        add(f"- **{row['models'].replace('`', '')}** ({row['data']})")
        add("")
        proofs, lean = row.get("proofs", {}), row.get("lean", {})
        of_none, by_none = proofs.get("none"), lean.get("none")
        if of_none is None and "needs" not in row:
            of_none, by_none = proofs.get("existence"), lean.get("existence")
        if "needs" in row:
            said = _said(proofs.get("existence"), "*", lean.get("existence"))
            add(f"  - *{NEEDS[row['needs_is']]}:* ({said}) {row['needs']}")
        if "none_where" in row:
            said = _said(of_none, "*", by_none)
            add(f"  - *There is none where:* ({said}) {row['none_where']}")
        if "beside" in row:
            add(f"  - *Beside* (*{GROUNDS[1]}*): {row['beside']}")
        if row.get("rounding") == "enclosed":
            add(
                "  - *Rounding:* the numbers that the fit's ceiling rests on "
                "are enclosed by interval arithmetic."
            )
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


def _in_lean(add: Any, rows: list[dict[str, Any]]) -> None:
    """The Lean theorems behind each row, and what they have of a claim that
    they do not have whole."""
    known = [row for row in rows if {"lean", "lean_part"} & row.keys()]
    if not known:
        return
    add("*What Lean has checked*")
    add("")
    titles = {**STATEMENTS, "none": "Which data have none?"}
    for row in known:
        add(f"- **{row['models'].replace('`', '')}** ({row['data']})")
        add("")
        for statement, title in titles.items():
            if names := row.get("lean", {}).get(statement):
                said = ", ".join(f"``{name}``" for name in names)
                add(f"  - *{title}* {said}")
            if part := row.get("lean_part", {}).get(statement):
                add(f"  - *{title}* In part only. {part}")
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
    if said and "within" in row:
        said += f", the best of {row['within']}"
    if "on_request" in row:
        of = f", the best of {row['within']}" if "within" in row else ""
        asked = f"on request{'' if said else of}: {row['on_request']}"
        said = f"{said}; {asked}" if said else asked[0].upper() + asked[1:]
    return said


def _status(row: dict[str, Any], statement: str) -> str:
    """How the claim of a statement is known, or ``"open"``."""
    if not _claim(row, statement):
        return "open"
    return _grounds(
        row.get("proofs", {}).get(statement),
        row.get("lean", {}).get(statement),
    )


def _cell(row: dict[str, Any], statement: str) -> str:
    if row["measure"] == "none":
        return "--"
    claim = _claim(row, statement)
    if not claim:
        return "Open"
    places = row.get("proofs", {}).get(statement)
    names = row.get("lean", {}).get(statement)
    text = f"{claim}, {_said(places, '*', names)}"
    if statement == "fit":
        notes = [row.get("on", "")]
        if "peak" in row and row["peak"] != "no":
            notes.append(f"a peak: {row.get('peak_on', 'yes')}")
        said = "; ".join(note for note in notes if note)
        text += f" ({said})" if said else ""
    return text


def _totals(add: Any, rows: list[dict[str, Any]]) -> None:
    body = []
    for statement, title in STATEMENTS.items():
        counts: Counter = Counter()
        for row in rows:
            counts[_status(row, statement)] += len(row.get("cases", []))
        kinds = (*GROUNDS, "open")
        body.append([title, *(str(counts[kind]) for kind in kinds)])
    header = ["", *(kind[0].upper() + kind[1:] for kind in kinds)]
    _table(add, header, body, [40, 12, 24, 12, 12])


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
        "``'verified'`` where the most that any other values can be better by "
        "was worked out for that fit, and ``model.maximum_exists`` is "
        "``True`` where some values are known to be the best, ``False`` "
        "where none are, and ``None`` where neither is known. "
        "``model.maximum_check()`` names the theorem, if there is "
        "one, and tries a proof that is too slow for every fit where the "
        "model has one."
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
        "fit, however it was found.) And *is the fit in hand it*: an "
        "argument from the numbers that were returned, *at the fit* or *on "
        "request*, by ``maximum_check()``. A fit so shown shows that "
        "there is a best answer too, whatever is known of the condition."
    )
    add("")
    add(
        "Each answer is *proven*; *worked out, not checked by Lean*; "
        "*argued*; or *open*. It is **proven** only where the whole of it, "
        "for all the data of the row, has been checked by `Lean "
        "<https://lean-lang.org>`__, a program that accepts a proof only if "
        "nothing is missing. The names of the Lean theorems are under each "
        "table; they are in ``docs/proofs/lean`` of the source repository. "
        "It is **worked out, not checked by Lean** where it rests on the "
        "theorems that it names, which are written out with their proofs in "
        "this documentation. These can be wrong. Where Lean has a part of "
        "one, the part is named under the table. "
        "It is **argued** where the reasoning is in the "
        "code's documentation or a chapter of the guide and has not been "
        "written out so. Some of what is worked out rests on a theorem "
        "quoted from elsewhere that has not been compared with its source, "
        "and says so. No number of samples makes any of them. *Open* is no "
        "sign of a fault in the fit. A known hazard ratio (``hr=``) is left "
        "out of every row. :doc:`What Is Proven` has the first kind on one "
        "page."
    )
    add("")
    add(
        "The theorems, those of Lean too, are about exact numbers and not "
        "about the program, and a computer rounds. What a "
        "fit is told by, its ceiling, leaves room for that, and how much is "
        "an estimate of the rounding and no bound on it, but where the text "
        "under a table says that the numbers are enclosed."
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
            [
                "Models",
                "Data",
                "Measure",
                *STATEMENTS.values(),
                "In the code and the guide",
            ],
            [
                [
                    row["models"],
                    row["data"],
                    MEASURES[row["measure"]],
                    *(_cell(row, statement) for statement in STATEMENTS),
                    _where(row["where"]),
                ]
                for row in rows
                if row["section"] == section
            ],
            [20, 12, 8, 12, 9, 9, 17, 13],
        )
        here = [row for row in rows if row["section"] == section]
        _needs(add, here)
        _in_lean(add, here)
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


def _words(state: str, proofs: dict[str, Any], on: str = "") -> str:
    """A state in the words of the page, with the grounds of each claim."""

    def grounds(claim: str) -> str:
        names = proofs.get("lean", {}).get(claim)
        if names:
            _checked(proofs.get(claim), names, state)
        return _said(proofs.get(claim), names=names)

    checked = {
        "tested": "Condition checked",
        "mostly tested": "Condition mostly checked",
    }
    if state == "none":
        return f"No solution ({grounds('existence')})"
    if state in ("open", "not taken"):
        return state[0].upper() + state[1:]
    before, _, after = state.rpartition(", ")
    said = []
    if after != "proven" or before:
        condition = checked[before or after]
        said.append(f"{condition} ({grounds('existence')})")
    if after == "proven":
        said.append(f"fit shown to be the best{on} ({grounds('fit')})")
    text = "; ".join(said)
    return text[0].upper() + text[1:]


def _of_cells(line: dict[str, Any], window: str) -> dict[str, dict[str, Any]]:
    """The theorems of each cell of a line, with those of Lean."""
    found = line.get("proofs", {}).get(window, {})
    lean = line.get("lean", {}).get(window, {})
    if not set(lean) <= set(found):
        raise ValueError(f"{line['models'][:40]!r}: Lean's names alone")
    return {
        kind: {**claims, **({"lean": lean[kind]} if kind in lean else {})}
        for kind, claims in found.items()
    }


def _over_kinds(
    states: dict[str, str], proofs: dict[str, dict[str, Any]]
) -> str:
    """One cell for the four kinds of rows: what holds of all that the
    family takes, and the kinds on which the fit is settled besides."""
    taken = {k: v for k, v in states.items() if v != "not taken"}
    each = [proofs.get(kind, {}) for kind in taken]
    if any(of != each[0] for of in each):
        # (not all by the same theorems: a kind at a time)
        return ". ".join(
            f"*{KINDS[k]}:* {_words(v, proofs.get(k, {}))}"
            for k, v in taken.items()
        )
    of = each[0]
    if len(set(taken.values())) == 1:
        return _words(next(iter(taken.values())), of)
    fit = [k for k, v in taken.items() if v.endswith("proven")]
    rest = {v.removesuffix(", proven") for v in taken.values()} - {"proven"}
    if fit not in (["failures"], ["failures", "running"]) or len(rest) != 1:
        raise ValueError(f"no words for the cells {states}")
    on = (
        " on failures"
        if fit == ["failures"]
        else " on failures and running units"
    )
    only = " only" if fit == ["failures"] else ""
    if rest == {"open"}:
        return f"{_words('proven', of, on + only)}, else open"
    return _words(f"{rest.pop()}, proven", of, on + only)


def solution_table(name: str) -> str:
    """One table of the page, as reStructuredText."""
    record = _record()
    caption, header, widths = TABLES[name]
    body = []
    for line in (e for e in record["line"] if e["table"] == name):
        notes = line.get("notes", {})
        if name == "without":
            of = _of_cells(line, "none")
            cells = [
                _words(line["cells"]["none"][kind], of.get(kind, {}))
                + (f" ({notes[kind]})" if kind in notes else "")
                for kind in KINDS
            ]
        elif name == "with":
            cells = [
                _over_kinds(line["cells"][w], _of_cells(line, w))
                for w in WINDOWS
            ]
        elif name == "checking":
            cells = [line["covers"]]
        else:
            cells = [_filled(line["needs"]), _filled(line["state"])]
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


# -- what Lean has of each page of theorems, at its top ----------------------

BEGIN = ".. What Lean has, written by scripts/proof_record.py: edit LEAN in"
BEGIN += "\n   surpyval/utils/theorems.py"
END = ".. (the end of what Lean has)"


def _listed(names: list[str]) -> str:
    """``["Theorem 1", "Theorem 2", "Lemma 1"]`` as "Theorems 1 and 2;
    Lemma 1"."""
    by_kind: dict[str, list[str]] = {}
    for name in names:
        kind, _, number = name.partition(" ")
        by_kind.setdefault(kind, []).append(number)
    plural = {"Corollary": "Corollaries"}
    said = []
    for kind, numbers in by_kind.items():
        if len(numbers) == 1:
            said.append(f"{kind} {numbers[0]}")
        else:
            many = plural.get(kind, f"{kind}s")
            said.append(f"{many} {', '.join(numbers[:-1])} and {numbers[-1]}")
    return "; ".join(said)


def _limits(entries: Any) -> str:
    """For which families Lean has a theorem, and what it leaves out; ``""``
    where it has it whole."""
    if any(not each.of and not each.but for each in entries):
        return ""
    said = []
    for each in entries:
        of = ", ".join(f"``{name}``" for name in each.of)
        but = f"left out: {each.but}" if each.but else ""
        said.append(
            ", ".join(x for x in (f"for {of}" if of else "", but) if x)
        )
    return "; ".join(said)


def lean_line(page: str) -> str:
    """The paragraph at the top of ``page`` that says what Lean has of it."""
    of_page = {
        name.partition(": ")[2]: entries
        for name, entries in LEAN.items()
        if name.partition(": ")[0] == page
    }
    whole = [n for n, by in of_page.items() if not _limits(by)]
    limited = [n for n in of_page if n not in whole]
    known = [name for name in READ if name.startswith(f"{page}: ")]
    rest = (
        "is worked out here, and Lean has not checked it, also where this "
        "page calls it proven. :doc:`/What Is Proven` says what the "
        "difference is."
    )
    if not of_page:
        text = f"**Not checked by Lean.** What this page shows {rest}"
    elif len(whole) == len(known):
        text = (
            "**Checked by Lean:** every theorem of this page. :doc:`/What Is "
            "Proven` says what that means."
        )
    else:
        said = [f"In Lean: {_listed(whole)}."] if whole else []
        if limited:
            each = "; ".join(f"{n} ({_limits(of_page[n])})" for n in limited)
            said.append(f"In Lean with limits: {each}.")
        text = (
            f"**Checked by Lean in part.** {' '.join(said)} Everything else "
            f"{rest}"
        )
    return "\n".join(textwrap.wrap(text, 88, break_on_hyphens=False))


def _with_lean_line(path: Path) -> str:
    """The text of the page at ``path`` with its paragraph on Lean, which
    stands below the title."""
    text = path.read_text(encoding="utf-8")
    page = path.relative_to(ROOT / "docs").with_suffix("").as_posix()
    block = f"{BEGIN}\n\n{lean_line(page)}\n\n{END}\n\n"
    old = re.compile(
        re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n\n", re.S
    )
    if old.search(text):
        return old.sub(lambda _: block, text, count=1)
    title = re.search(r"(?m)^\S.*\n(=+)\n\n", text)
    if title is None:
        raise ValueError(f"{path.name} has no title")
    return text[: title.end()] + block + text[title.end() :]


def theorem_pages() -> list[Path]:
    """The pages of the documentation with theorems: those that are read, and
    those with the paragraph that are not (nothing there is called proven)."""
    docs = ROOT / "docs"
    found = {name.partition(": ")[0] for name in READ} | {
        f"proofs/{path.stem}"
        for path in (docs / "proofs").glob("*.rst")
        if BEGIN in path.read_text(encoding="utf-8")
    }
    return [
        path
        for page in sorted(found)
        if (path := docs / f"{page}.rst").exists()
    ]


def written() -> dict[Path, str]:
    """Every file that the record makes, with its text."""
    return {
        **{path: _with_lean_line(path) for path in theorem_pages()},
        PAGE_PATH: render(),
        **{
            TABLES_PATH / f"{name}.inc": solution_table(name)
            for name in TABLES
        },
    }


def pages() -> int:
    """Name the pages of the list of theorems that are not there: none, once
    every part is merged."""
    missing = sorted(
        page
        for page in {name.partition(": ")[0] for name in READ}
        if not (ROOT / "docs" / f"{page}.rst").is_file()
    )
    for page in missing:
        print(f"no such page yet: {page}.rst", file=sys.stderr)
    return 1 if missing else 0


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
    parser.add_argument(
        "--pages",
        action="store_true",
        help="fail if a page of theorems that are read is missing",
    )
    asked = parser.parse_args(argv)
    if asked.pages:
        return pages()
    if asked.check:
        return check()
    TABLES_PATH.mkdir(exist_ok=True)
    for path, text in written().items():
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
