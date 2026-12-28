"""Tests check results, not the machine's speed or a search's private path.

A test that reads a clock depends on the machine and its load; one that
reads a likelihood-ratio search's private record after a full search
depends on the path the platform's last bits took it along (DECISIONS.md,
17 Dec 2026). Neither form appears in a test file except where listed
below, each with the reason it stands. A speed is held by a count instead
(``surpyval.tests._work``), a search by its result and its mechanism
tested at a fixed point.
"""

import re
from pathlib import Path

import surpyval

TESTS = Path(surpyval.__file__).resolve().parent / "tests"

#: A clock read: the clocks that measure elapsed time.
CLOCK = re.compile(
    r"\b(perf_counter|monotonic|thread_time|process_time)\(|\btime\.time\("
    r"|time\.(perf_counter|monotonic|thread_time|process_time)\b"
)
#: A likelihood-ratio search's private record, read through ``__dict__``.
SEARCH_RECORD = re.compile(r"__dict__(\[|\.get\()[\"']_lr_")

#: ``{file: reason}``: the files that may read a clock.
CLOCKS = {
    "calibration": "the studies report their running times; not asserted",
    "conformance/test_options.py": (
        "every probe of a bound's method= runs under a time limit, a "
        "mechanism of the sweep (most stop sooner, where they reach an "
        "engine: routing.py), and a spelling still running where the kind "
        "itself was quick ran something else"
    ),
    "multistate/test_parametric_panel_cycles.py": (
        "prints a timing for the record (-s); asserts nothing on it"
    ),
    "recurrent/test_mcf_variance_linear.py": (
        "linearity in CPU time: its defect was a pass over every time per "
        "item inside numpy, which no count of the package's own lines or "
        "memory sees"
    ),
    "utils/test_reshape_windows_and_scaling.py": (
        "to_items' linearity by time: its defect was a mask over every row "
        "per item inside numpy, which no line or memory count sees"
    ),
    "utils/test_record_review_fixes.py": (
        "from_items' linearity by time: its defect was list.count per id "
        "in C, which no line or memory count sees"
    ),
}

#: ``{file: reason}``: the files that may read a search's private record.
SEARCH_RECORDS = {
    "univariate/parametric/test_likelihood_ratio_precision.py": (
        "the rejected root of a hand-built smooth likelihood with one "
        "simple crossing, which every platform's walk reaches, and the "
        "band's start points compared between two orders on one machine"
    ),
    "univariate/parametric/test_likelihood_ratio_cost.py": (
        "sets the likelihood memo (writes it; reads nothing of a path)"
    ),
    "univariate/parametric/test_slopes_at_once.py": (
        "sets how many looks a side has left and reads what the likelihood "
        "at three fixed points leaves of them; no search is run"
    ),
    "univariate/joint/test_joint_bounds.py": (
        "drops the region a fit keeps, to ask for a new one (reads "
        "nothing of a path)"
    ),
}


def _listed(path, table):
    rel = path.relative_to(TESTS).as_posix()
    return any(rel == k or rel.startswith(k + "/") for k in table)


def _found(pattern, table):
    out = []
    for p in sorted(TESTS.rglob("*.py")):
        if p.name == Path(__file__).name or _listed(p, table):
            continue
        for k, line in enumerate(p.read_text("utf-8").splitlines(), 1):
            if pattern.search(line):
                out.append(f"{p.relative_to(TESTS)}:{k}: {line.strip()}")
    return out


def test_the_patterns_find_what_they_are_for():
    assert CLOCK.search("start = time.perf_counter()")
    assert CLOCK.search("assert time.time() - start < 1.0")
    assert CLOCK.search("clock = time.thread_time")
    assert not CLOCK.search("def test_ari_mcf_simulation_monotonic():")
    assert not CLOCK.search("thread.join(timeout=60)")
    assert SEARCH_RECORD.search('region.__dict__["_lr_rejected"].values()')
    assert SEARCH_RECORD.search("s.__dict__.get('_lr_points')")
    assert not SEARCH_RECORD.search('model.__dict__["_event_data"]')


def test_the_listed_files_exist():
    for table in (CLOCKS, SEARCH_RECORDS):
        for rel in table:
            assert (TESTS / rel).exists(), rel


def test_no_test_reads_a_clock():
    found = _found(CLOCK, CLOCKS)
    assert found == [], "\n".join(found)


def test_no_test_reads_a_search_record():
    found = _found(SEARCH_RECORD, SEARCH_RECORDS)
    assert found == [], "\n".join(found)
