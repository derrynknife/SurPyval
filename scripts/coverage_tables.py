#!/usr/bin/env python3
"""The coverage tables of the documentation (``docs/Coverage.rst``),
from the printed reports of a full run of the calibration studies.

Every calibration study prints one line per cell it checks (pytest
``-rP`` keeps a passed test's output in the job's log), in one of the
forms of ``surpyval/tests/calibration/_montecarlo.py`` and
``test_coverage_plain_families``::

    label [k]: 0.9160 (target 0.9000, tolerance +/- 0.0447)
    Weibull right wald sf@0.5 95%: 0.9480 (below 0.0260, above 0.0260,
        no bound 0.0000; tolerance +/- 0.0307)

(the second on one line). Two steps make the tables, and both are
repeatable:

``parse``
    reads a directory of saved job logs (``gh run view RUN --job ID
    --log > NAME.log``, one file a job) and writes every report line of
    a passed study, with the study's file and test, to a CSV
    (``docs/_data/calibration_results.csv``). Nothing is computed: the
    numbers are the printed ones.

``render``
    joins those lines with ``docs/_data/coverage_design.csv``, written
    by hand from each study's code (its model, method, target, sample
    size, censoring, replicates and slack), and writes one page of
    tables a section (``docs/coverage/*.rst``) and the pieces the index
    page includes (``docs/coverage/*.rst.inc``). A line with no design
    row is listed as not yet tabulated; it is never guessed. A design's
    replicates and slack are checked against the printed tolerance
    (``3 * sqrt(p (1 - p) / R) + slack``), so a wrong design row fails
    the render. Coverages that the studies' code records for a study
    with no printed line in the run (a known shortfall is an expected
    failure, whose output pytest does not keep) are read from
    ``docs/_data/coverage_recorded.csv``.

    python scripts/coverage_tables.py parse LOGDIR --repo . \\
        --run 49356749667 --commit 5b809ab8 --date 2026-12-14 \\
        --version 0.33 --source "the release run of 0.33 (...)" \\
        --out docs/_data/calibration_results.csv
    python scripts/coverage_tables.py render \\
        --results docs/_data/calibration_results.csv \\
        --design docs/_data/coverage_design.csv \\
        --recorded docs/_data/coverage_recorded.csv --out docs/coverage

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import OrderedDict, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

#: A number as the studies print it.
NUM = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|-?inf"

#: ``_montecarlo._report``: ``label: value (target t, tolerance +/- tol)``
#: (and the band studies' ``label: P(inside) value (target ...)``).
TARGET = re.compile(
    rf"^(?P<label>.+): (?:P\(inside\) )?(?P<observed>{NUM}) "
    rf"\(target (?P<target>{NUM}), tolerance \+/- (?P<tolerance>{NUM})\)$"
)
#: ``test_coverage_plain_families._study``: the two sides' misses.
SIDES = re.compile(
    rf"^(?P<label>.+): (?P<observed>{NUM}) \(below (?P<below>{NUM}), "
    rf"above (?P<above>{NUM}), no bound (?P<no_bound>{NUM}); "
    rf"tolerance \+/- (?P<tolerance>{NUM})\)$"
)
#: The label of a ``SIDES`` line: family, data, method, target, level.
SIDES_LABEL = re.compile(
    r"^(?P<model>\S+) (?P<data>\S+) (?P<method>\S+) (?P<quantity>\S+) "
    r"(?P<level>\d+)%$"
)
#: A cell index at the end of a label: ``label [k]``.
CELL = re.compile(r"^(?P<label>.*?) \[(?P<cell>\d+)\]$")
#: A GitHub Actions log line: ``job<TAB>step<TAB>timestamp text``.
STAMP = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ?")
#: pytest's header of a test's report: ``____ test_name[id] ____``.
HEADER = re.compile(r"^_{3,} (?P<test>\S.*?) _{3,}$")
#: A section rule of pytest's summary: ``==== PASSES ====``.
RULE = re.compile(r"^={5,} ?(?P<title>.*?) ?={5,}$")
#: A test file on pytest's command line, or a node id anywhere.
PYFILE = re.compile(r"(?P<path>surpyval/[\w/]+\.py)(?:::(?P<test>[^\s'\"]+))?")

#: The pages of the tables, in the order of the index page's toctree
#: (``docs/Coverage.rst``): a design row names one of them.
SECTIONS = [
    "Parametric distributions",
    "Non-parametric estimators",
    "Regression",
    "Competing risks",
    "Multi-state models",
    "Recurrent events and reliability growth",
    "Degradation",
    "Joint models",
    "Frailty and random effects",
    "Multivariate (copulas)",
    "Weighted data",
    "Bayesian",
    "Tests: size and power",
    "Other",
]

RESULT_FIELDS = [
    "run",
    "commit",
    "date",
    "version",
    "source",
    "job",
    "file",
    "test",
    "label",
    "cell",
    "observed",
    "target",
    "tolerance",
    "below",
    "above",
    "no_bound",
    "form",
]


def strip_log_line(line: str) -> str:
    """The text of a line of a saved job log, without the job, step and
    time stamp GitHub puts before it (a plain line is kept as it is)."""
    line = line.rstrip("\n").rstrip("\r")
    if "\t" in line:
        line = line.split("\t", 2)[-1]
    return STAMP.sub("", line, count=1).lstrip("﻿")


def parse_line(text: str) -> dict[str, str] | None:
    """The fields of one report line, or None if it is not one."""
    text = text.strip()
    match = SIDES.match(text)
    form = "sides"
    if match is None:
        match = TARGET.match(text)
        form = "target"
    if match is None:
        return None
    out = {k: v for k, v in match.groupdict().items() if v is not None}
    out["form"] = form
    label = out["label"].strip()
    cell = CELL.match(label)
    if cell is not None:
        out["label"], out["cell"] = cell["label"], cell["cell"]
    else:
        out["label"], out["cell"] = label, ""
    if form == "sides":
        level = SIDES_LABEL.match(out["label"])
        if level is not None:
            out["target"] = "{:.2f}".format(int(level["level"]) / 100.0)
    return out


#: The pooled summary at the end of a run (``surpyval/tests/conftest.py``):
#: ``path::test at 0.95: mean 0.9480 over 23 cells (...)``.
POOLED = re.compile(
    r"^(?P<path>surpyval/[\w/]+\.py)::(?P<test>\S+) at (?P<level>[\d.]+): "
    r"mean (?P<mean>[\d.]+) over (?P<count>\d+) cells"
)


@dataclass
class Job:
    """What one job's log says: the test files it ran, the node ids it
    deselected, the pooled means it printed (by node id and level), and
    each passed test's report lines (dicts with ``test`` and ``block``,
    the test's report's position in the log)."""

    files: list = field(default_factory=list)
    deselected: set = field(default_factory=set)
    pooled: dict = field(default_factory=dict)
    records: list = field(default_factory=list)


def parse_log(lines: Iterable[str]) -> Job:
    """Read one job's log."""
    job = Job()
    in_passes = False
    test = ""
    block = -1
    for raw in lines:
        text = strip_log_line(raw)
        if "pytest" in text and text.startswith("##[group]Run "):
            run, *deselects = text.split("--deselect")
            job.files += [m["path"] for m in PYFILE.finditer(run)]
            for part in deselects:
                m = PYFILE.search(part)
                if m is not None and m["test"]:
                    job.deselected.add((m["path"], m["test"]))
        pooled = POOLED.match(text)
        if pooled is not None:
            key = (pooled["path"], pooled["test"])
            job.pooled.setdefault(key, {})[float(pooled["level"])] = (
                float(pooled["mean"]),
                int(pooled["count"]),
            )
        rule = RULE.match(text)
        if rule is not None:
            in_passes = rule["title"] == "PASSES"
            test = ""
            continue
        if not in_passes:
            continue
        header = HEADER.match(text)
        if header is not None:
            test = header["test"]
            block += 1
            continue
        fields = parse_line(text)
        if fields is not None and test:
            fields["test"] = test
            fields["block"] = str(block)
            job.records.append(fields)
    return job


def _defines(repo: str, path: str, function: str) -> bool:
    try:
        with open(os.path.join(repo, path), encoding="utf-8") as handle:
            source = handle.read()
    except OSError:
        return False
    return (
        re.search(rf"^def {re.escape(function)}\(", source, re.M) is not None
    )


def _agrees(records: list[dict], pooled: dict[float, tuple]) -> bool:
    """Whether a test's report lines give the pooled means printed for a
    node: at each level, some of its lines at that level (those a study
    pools; the first ``count`` of them) average to the printed mean."""
    if not pooled:
        return False
    for level, (mean, count) in pooled.items():
        values = [
            float(r["observed"])
            for r in records
            if r["target"] and abs(float(r["target"]) - level) < 1e-9
        ]
        if len(values) < count:
            return False
        if abs(sum(values[:count]) / count - mean) > 6e-5:
            return False
    return True


def resolve_file(test: str, records: list[dict], job: Job, repo: str) -> str:
    """The test file of the passed test ``test`` (``name[id]``) whose
    report lines are ``records``: the one file of the job's that defines
    the function (and whose node was not deselected), else the one of
    those whose pooled means (printed with the file's path) the lines
    give. Raises ValueError if that is not one file."""
    function = test.split("[", 1)[0]
    found = [
        p
        for p in dict.fromkeys(job.files)
        if (p, test) not in job.deselected and _defines(repo, p, function)
    ]
    if len(found) > 1:
        found = [
            p for p in found if _agrees(records, job.pooled.get((p, test), {}))
        ]
    if len(found) != 1:
        raise ValueError(
            f"{test}: {len(found)} of the job's files fit it ({found})"
        )
    return found[0]


def parse_dir(logdir: str, repo: str, meta: dict[str, str]) -> list[dict]:
    """Every report line of every passed study in the logs of ``logdir``
    (``*.log``; a job's name is its file's name)."""
    rows: list[dict] = []
    for name in sorted(os.listdir(logdir)):
        if not name.endswith(".log"):
            continue
        with open(os.path.join(logdir, name), encoding="utf-8") as handle:
            job = parse_log(handle)
        blocks: OrderedDict[str, list[dict]] = OrderedDict()
        for record in job.records:
            blocks.setdefault(record["block"], []).append(record)
        for records in blocks.values():
            test = records[0]["test"]
            path = resolve_file(test, records, job, repo)
            for record in records:
                row = dict(meta)
                row.update(record)
                row["job"] = name[: -len(".log")]
                row["file"] = os.path.splitext(os.path.basename(path))[0]
                rows.append(row)
    return rows


def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if not next(iter(row.values()), "").startswith("#")
        ]


# -- render ---------------------------------------------------------------

DESIGN_FIELDS = [
    "section",
    "file",
    "test",
    "label",
    "model",
    "method",
    "quantity",
    "cells",
    "side",
    "n",
    "data",
    "reps",
    "slack",
    "kind",
    "note",
]

#: How a table cell shows a number.
FMT = "{:.3f}"


def mc_se(p: float, reps: int) -> float:
    """Monte Carlo standard error of a rate estimated from ``reps``,
    at the rate ``p`` (the studies use the nominal level)."""
    return math.sqrt(p * (1.0 - p) / reps)


def tolerance_of(target: float, reps: int, slack: float) -> float:
    """The tolerance a study prints: ``3 * mc_se(target, reps) + slack``."""
    return 3.0 * mc_se(target, reps) + slack


def glob(pattern: str, text: str) -> bool:
    """Whether ``text`` matches ``pattern``, in which ``*`` is any run of
    characters and every other character (brackets too) is itself."""
    parts = (re.escape(p) for p in (pattern or "*").split("*"))
    return re.fullmatch(".*".join(parts), text, re.S) is not None


def match_design(
    row: dict[str, str], design: list[dict[str, str]]
) -> dict[str, str] | None:
    """The first design row whose ``file`` is the result's and whose
    ``test`` and ``label`` patterns (``glob``) match it."""
    for d in design:
        if (
            d["file"] == row["file"]
            and glob(d["test"], row["test"])
            and glob(d["label"], row["label"])
        ):
            return d
    return None


def _fill(text: str, row: dict[str, str], label: str = "") -> str:
    """A design field with ``{model}``, ``{data}``, ``{method}``,
    ``{quantity}``, ``{param}`` and ``{cell}`` taken from the result, and
    ``{rest}``, what the ``*`` that ends the design's ``label`` matched."""
    if "{" not in text:
        return text
    fields = defaultdict(str)
    fields["cell"] = row.get("cell", "")
    fields["param"] = row["test"].partition("[")[2].rstrip("]")
    if label.endswith("*") and "*" not in label[:-1]:
        fields["rest"] = row["label"][len(label) - 1 :]
    level = SIDES_LABEL.match(row["label"])
    if level is not None:
        fields.update(level.groupdict())
    return text.format_map(fields)


SIDES_METHODS = {
    "wald": "Wald",
    "lr": "Likelihood ratio",
    "bootstrap": "Percentile bootstrap",
    "bca": "BCa bootstrap",
}
SIDES_DATA = {
    "complete": "none",
    "right": "right, 30%",
    "interval": "interval (7 inspections)",
    "truncated": "left truncated, right 30%",
}
SIDES_QUANTITY = {
    "param": "param_cb({})",
    "quantile": "quantile_cb({})",
    "sf": "cb(on='sf') at q{}",
    "ff": "cb(on='ff') at q{}",
    "Hf": "cb(on='Hf') at q{}",
    "hf": "cb(on='hf') at q{}",
    "df": "cb(on='df') at q{}",
    "mean": "mean_cb()",
    "cs": "cs_cb(), median to q0.75",
    "rmst": "rmst_cb() to q0.9",
    "mrl": "mrl_cb() at the median",
}


def sides_quantity(q: str) -> str:
    """A ``test_coverage_plain_families`` target label in words."""
    head, _, tail = q.partition(":")
    if tail:
        return SIDES_QUANTITY[head].format(tail)
    head, _, tail = q.partition("@")
    return SIDES_QUANTITY[head].format(tail)


@dataclass
class Table:
    """One table of the page: its rows, in the results' order."""

    title: str
    rows: list = field(default_factory=list)


def build(
    results: list[dict[str, str]], design: list[dict[str, str]]
) -> tuple[OrderedDict, OrderedDict, list[str]]:
    """The tables (by section) and the lines with no design row, and a
    list of the rows whose tolerance disagrees with their design."""
    sections: OrderedDict[str, OrderedDict[tuple[str, str], Table]] = (
        OrderedDict((section, OrderedDict()) for section in SECTIONS)
    )
    missing: OrderedDict[tuple, int] = OrderedDict()
    wrong: list[str] = [
        "design row {}::{}: no section {!r} (one of {})".format(
            d["file"], d["test"], d["section"], SECTIONS
        )
        for d in design
        if d["section"] not in sections
    ]
    if wrong:
        return sections, missing, wrong
    for row in results:
        d = match_design(row, design)
        if d is None:
            key = (row["file"], row["test"].split("[", 1)[0])
            missing[key] = missing.get(key, 0) + 1
            continue
        if d["kind"] == "skip":
            continue
        target = float(row["target"])
        reps = int(d["reps"])
        slack = float(d["slack"])
        printed = float(row["tolerance"])
        if d["kind"] in ("coverage", "size", "power"):
            expected = tolerance_of(target, reps, slack)
        else:
            expected = printed  # a bias's tolerance is not a rate's
        if abs(expected - printed) > 6e-5:
            wrong.append(
                "{}::{} {!r}: printed tolerance {} but R = {}, slack {} "
                "give {:.4f}".format(
                    row["file"],
                    row["test"],
                    row["label"],
                    printed,
                    reps,
                    slack,
                    expected,
                )
            )
        model = _fill(d["model"], row)
        method = _fill(d["method"], row)
        data = _fill(d["data"], row)
        if row["form"] == "sides" and d["quantity"] == "{quantity}":
            level = SIDES_LABEL.match(row["label"])
            assert level is not None
            quantity = sides_quantity(level["quantity"])
            method = SIDES_METHODS.get(level["method"], method)
            data = SIDES_DATA.get(level["data"], data)
        else:
            quantity = _fill(d["quantity"], row, d["label"])
            names = [c.strip() for c in d["cells"].split(";") if c.strip()]
            if row["cell"] and names:
                k = int(row["cell"])
                if k >= len(names):
                    wrong.append(
                        "{}::{} {!r}: cell [{}] has no name in {!r}".format(
                            row["file"], row["test"], row["label"], k, names
                        )
                    )
                    continue
                quantity = f"{quantity}: {names[k]}" if quantity else names[k]
        kind = d["kind"]
        title = {
            "coverage": f"{model}",
            "size": f"{model}: test size",
            "power": f"{model}: power",
            "bias": f"{model}: standardised bias",
            "se-ratio": f"{model}: reported / observed standard error",
        }.get(kind, model)
        table = sections[d["section"]].setdefault((title, kind), Table(title))
        observed = float(row["observed"])
        table.rows.append(
            {
                "kind": kind,
                "method": method,
                "quantity": quantity,
                "side": d["side"],
                "n": d["n"],
                "data": data,
                "reps": reps,
                "nominal": target,
                "observed": observed,
                "se": (
                    mc_se(target, reps)
                    if kind in ("coverage", "size", "power")
                    else None
                ),
                "below": row.get("below", ""),
                "above": row.get("above", ""),
                "source": "{}::{}".format(row["file"], row["test"]),
                "note": d["note"],
            }
        )
    return sections, missing, wrong


def _cell(text: str) -> str:
    return str(text).replace("\n", " ").replace("|", "\\|") or " "


def _num(value: float | str | None, digits: int = 4) -> str:
    if value in ("", None):
        return " "
    return "{:.{}f}".format(float(value), digits)


#: The order of the methods in a table (others keep the results' order).
METHOD_ORDER = list(SIDES_METHODS.values())
DATA_ORDER = list(SIDES_DATA.values())


def _order(row: dict) -> tuple:
    method = row["method"]
    data = row["data"]
    return (
        METHOD_ORDER.index(method) if method in METHOD_ORDER else 0,
        DATA_ORDER.index(data) if data in DATA_ORDER else 0,
    )


def render_table(table: Table) -> str:
    """One ``list-table`` (reStructuredText), and its notes."""
    rows = table.rows
    if all(r["method"] in METHOD_ORDER for r in rows):
        # (a table of test_coverage_plain_families' lines, by method)
        rows = sorted(rows, key=_order)
    kind = rows[0]["kind"]
    sides = any(r["below"] != "" for r in rows)
    head = ["Method", "Target", "Interval", "n", "Censoring", "R"]
    if kind in ("bias", "se-ratio"):
        head += ["Observed"]
    else:
        head += ["Nominal", "Observed", "MC SE"]
    if sides:
        head += ["Below", "Above"]
    head += ["Study"]
    out = [
        f".. list-table:: {table.title}",
        "   :header-rows: 1",
        "   :class: coverage-table",
        "",
        "   * - " + "\n     - ".join(head),
    ]
    for r in rows:
        cells = [
            r["method"],
            r["quantity"],
            r["side"],
            r["n"],
            r["data"],
            r["reps"],
        ]
        if kind in ("bias", "se-ratio"):
            cells += [_num(r["observed"])]
        else:
            cells += [
                _num(r["nominal"], 3),
                _num(r["observed"]),
                _num(r["se"]),
            ]
        if sides:
            cells += [_num(r["below"]), _num(r["above"])]
        cells += [f"``{r['source']}``"]
        out.append("   * - " + "\n     - ".join(_cell(c) for c in cells))
    out.append("")
    notes = list(dict.fromkeys(r["note"] for r in rows if r["note"]))
    for note in notes:
        out.append(f"- {note}")
    if notes:
        out.append("")
    return "\n".join(out)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


RECORDED_FIELDS = [
    "file",
    "test",
    "model",
    "method",
    "quantity",
    "nominal",
    "observed",
    "n",
    "data",
    "reps",
    "date",
    "where",
]


def render_recorded(path: str) -> str:
    """The table of coverages recorded in the studies' code."""
    rows = read_csv(path) if os.path.exists(path) else []
    out = [
        ".. Generated by scripts/coverage_tables.py: do not edit.",
        "",
    ]
    if not rows:
        return "\n".join(out + ["None recorded.", ""])
    out += [
        ".. list-table:: Results recorded in the studies' code",
        "   :header-rows: 1",
        "   :class: coverage-table",
        "",
        "   * - "
        + "\n     - ".join(
            [
                "Model",
                "Method",
                "Target",
                "n",
                "Censoring",
                "R",
                "Nominal",
                "Observed",
                "Recorded",
                "Where",
            ]
        ),
    ]
    for r in rows:
        cells = [
            r["model"],
            r["method"],
            r["quantity"],
            r["n"],
            r["data"],
            r["reps"],
            r["nominal"],
            r["observed"],
            r["date"],
            f"``{r['where']}``",
        ]
        out.append("   * - " + "\n     - ".join(_cell(c) for c in cells))
    return "\n".join(out + [""])


def render(
    results_path: str,
    design_path: str,
    out_dir: str,
    recorded_path: str = "",
) -> int:
    results = read_csv(results_path)
    design = read_csv(design_path)
    sections, missing, wrong = build(results, design)
    if wrong:
        sys.stderr.write("\n".join(wrong) + "\n")
        return 1
    os.makedirs(out_dir, exist_ok=True)
    header = ".. Generated by scripts/coverage_tables.py: do not edit.\n\n"
    counts = {}
    for section, tables in sections.items():
        parts = [render_table(table) for table in tables.values()]
        counts[section] = sum(len(t.rows) for t in tables.values())
        name = os.path.join(out_dir, slug(section) + ".rst")
        with open(name, "w", encoding="utf-8") as handle:
            handle.write(header)
            handle.write(f"{section}\n{'=' * len(section)}\n\n")
            handle.write(
                "Observed coverage (or rate) of each checked cell, from "
                "the full run of the studies named on :doc:`../Coverage`, "
                "which says "
                "how to read these tables.\n\n"
            )
            handle.write(
                "\n".join(parts)
                if parts
                else "No result of this run is tabulated here yet.\n"
            )
    lines = [
        header.rstrip("\n"),
        "",
        ".. list-table:: Studies whose printed lines are not tabulated yet",
        "   :header-rows: 1",
        "",
        "   * - Study file\n     - Test\n     - Lines",
    ]
    for (file, test), count in missing.items():
        lines.append(f"   * - ``{file}``\n     - ``{test}``\n     - {count}")
    with open(
        os.path.join(out_dir, "not-tabulated.rst.inc"), "w", encoding="utf-8"
    ) as handle:
        handle.write("\n".join(lines) + "\n")
    with open(
        os.path.join(out_dir, "recorded.rst.inc"), "w", encoding="utf-8"
    ) as handle:
        handle.write(render_recorded(recorded_path))
    run = results[0] if results else {}
    tabulated = sum(counts.values())
    files = {r["file"] for r in results}
    with open(
        os.path.join(out_dir, "run.rst.inc"), "w", encoding="utf-8"
    ) as handle:
        handle.write(header)
        handle.write(
            "The numbers below are from a full run of every study on "
            "SurPyval {version} (commit ``{commit}``): GitHub Actions run "
            "`{run} <https://github.com/derrynknife/SurPyval/actions/runs/"
            "{run}>`__, {date}, {source}. Its logs hold {n} printed lines "
            "from {f} "
            "study files; {t} of them are tabulated on this page, and "
            "{m} are not yet (listed at the end).\n".format(
                n=len(results),
                f=len(files),
                t=tabulated,
                m=sum(missing.values()),
                **run,
            )
        )
    print(
        "{} lines of run {}: {} tabulated, {} with no design row".format(
            len(results), run.get("run", "?"), tabulated, sum(missing.values())
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("parse", help="job logs -> results CSV")
    p.add_argument("logdir")
    p.add_argument("--repo", default=".")
    p.add_argument("--run", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--version", required=True)
    p.add_argument(
        "--source",
        default="",
        help="which run this is, in words (it ends a sentence's clause)",
    )
    p.add_argument("--out", required=True)
    r = sub.add_parser("render", help="results + design -> tables")
    r.add_argument("--results", required=True)
    r.add_argument("--design", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--recorded", default="")
    args = parser.parse_args(argv)
    if args.command == "parse":
        meta = {
            "run": args.run,
            "commit": args.commit,
            "date": args.date,
            "version": args.version,
            "source": args.source,
        }
        rows = parse_dir(args.logdir, args.repo, meta)
        write_csv(args.out, rows, RESULT_FIELDS)
        print(f"{len(rows)} report lines -> {args.out}")
        return 0
    return render(args.results, args.design, args.out, args.recorded)


if __name__ == "__main__":
    sys.exit(main())
