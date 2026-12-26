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

#: The answers, as the page prints them.
EXISTS = {
    "always": "Always",
    "tested": "Tested before the fit",
    "when proven": "Known where the fit is proven",
    "depends": "The data decide it",
    "no": "No",
    "not known": "Not known",
}
PROVEN = {"yes": "Yes", "some": "On some data", "no": "No"}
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


def _totals(add: Any, rows: list[dict[str, Any]]) -> None:
    counts: Counter = Counter()
    for row in rows:
        counts[(row["exists"], row["proven"])] += len(row.get("cases", []))
    body = []
    for exists, words in EXISTS.items():
        line = [counts[(exists, proven)] for proven in PROVEN]
        if any(line):
            body.append([words, *map(str, line), str(sum(line))])
    _table(
        add,
        ["Is there a best answer?", *PROVEN.values(), "Models"],
        body,
        [40, 15, 15, 15, 15],
    )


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
        "measure, the likelihood most often. Two things can be asked of it: "
        "whether any values are the best at all, and whether the fit's are. "
        "This page is the record of what is proven of both, for every model "
        "and measure. :doc:`Parametric Estimation` explains the proofs, "
        'under "Proof of the maximum".'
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
        "(*exactly when*), or one that is proven to be *enough*, with the "
        "data that are proven to have none. Data that fall short are "
        "refused, and the fits beside each condition are on the two sides of "
        "it. *Still refused by a count* names the fits that are refused where "
        "they have fewer distinct failures than parameters to fit. That is a "
        "rule of thumb and no proof."
    )
    add("")
    add("*Is there a best answer?*")
    add("")
    for word, meaning in (
        ("always", "there is one, on any data that the fit takes."),
        (
            "tested",
            "the data are tested before the fit, and refused where they "
            "leave none. Where the data do not settle it, the fit has to be "
            "better than every simpler law that it could run to.",
        ),
        (
            "when proven",
            "a fit that is proven to be the best shows that there is one. "
            "Of any other it is known only on the data that the row names.",
        ),
        (
            "depends",
            "there is none on some data, where other values are always "
            "better. The model says so: its ``maximum_exists`` is "
            "``False``. Where its ``maximum`` is ``'local maximum'`` the fit "
            "is the usual estimate, a peak; where it is ``'no finite "
            "maximum'`` the search found none.",
        ),
        ("no", "other values are always better, whatever the data."),
        ("not known", "no proof either way. It is no sign of a fault."),
    ):
        add(f"- *{EXISTS[word]}*: {meaning}")
    add("")
    add(
        "*Is the fit proven to be it?* *Yes* is on the data that the row "
        "names, wherever they have a best answer. *No* does not say that the "
        "fit is wrong: it passed the checks where the search stopped, or it "
        "says that it did not. A known hazard ratio (``hr=``) is left out of "
        "every row."
    )
    add("")
    add(
        "*Is a peak near it proven?* is asked where there can be no best "
        "answer: whether the fit is proven to be at a peak all the same, and "
        "in which region that is the highest."
    )
    add("")
    _heading(add, "Totals", "-")
    add(
        "The models of the conformance suite, by the two answers for the "
        "data that each is registered with, and by whether the fit is "
        "proven. Those that maximise nothing are left out."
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
                "Is there a best answer?",
                "Is the fit proven to be it?",
                "Is a peak near it proven?",
                "The argument",
            ],
            [
                [
                    row["models"],
                    row["data"],
                    MEASURES[row["measure"]],
                    (
                        "Nothing is maximised"
                        if row["measure"] == "none"
                        else _answer(
                            EXISTS[row["exists"]], row.get("exists_on", "")
                        )
                    ),
                    (
                        _answer("", row.get("on", "")).removeprefix(": ")
                        if row["measure"] == "none"
                        else _answer(PROVEN[row["proven"]], row.get("on", ""))
                    ),
                    (
                        _answer(PROVEN[row["peak"]], row.get("peak_on", ""))
                        if "peak" in row
                        else ""
                    ),
                    _where(row["where"]),
                ]
                for row in rows
                if row["section"] == section
            ],
            [22, 13, 9, 18, 18, 9, 11],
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


def _state(state: str, note: str = "") -> str:
    text = state[0].upper() + state[1:]
    return f"{text} ({note})" if note else text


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
        return f"Proven on {on}{only}, else open"
    return f"{_state(rest.pop())}; proven on {on}{only}"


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
