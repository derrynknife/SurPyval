#!/usr/bin/env python3
"""Write ci/test_durations.json anew from the logs of a CI run.

Each part of a run's test suite ends its log with a line ``time 12.3
path::test`` for every test of a second or more (``--store-durations``, in
the root conftest.py). The ``test-durations`` artifact has every time, but
can be fetched only by who may read the run's artifacts, and is there only
after a run whose parts all passed; this needs the logs alone.

    python -m pytest --collect-only -q --run-ml surpyval/tests > ids.txt
    python scripts/durations_from_logs.py ids.txt LOG [LOG ...]
    python scripts/long_tests.py > ci/long_tests.txt

Collect at the commit the run tested, and give the logs of all its
``surpyval_ci`` jobs:

    gh api "repos/derrynknife/surpyval/actions/runs/RUN/jobs?per_page=100" \\
        --jq '.jobs[] | select(.name | startswith("surpyval_ci")) | .id'
    gh api repos/derrynknife/surpyval/actions/jobs/ID/logs > ID.log

The file then holds the collected tests and no other:

- one that a log names has its time there, the mean over the logs that name
  it;
- one that no log names took under a second, if the logs hold every part of
  the whole suite on one interpreter: it keeps its recorded time where that
  is under a second. With a part missing, or one that ended before it wrote
  its times, it keeps its recorded time whatever that is;
- one that failed in a log, or whose worker died, may have stopped early or
  hung: its time in that log is not read, and unless another log names it,
  it keeps its recorded time, or is left out of the file if it has none;
- any other has the mean recorded time of the tests under a second, and not
  that of all tests, which counts for a test the file does not have.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DURATIONS = (
    Path(__file__).resolve().parent.parent / "ci" / "test_durations.json"
)
#: From how many seconds on a log names a test (the root conftest.py).
NAMED = 1.0
#: The time of a quick test if none is recorded.
QUICK = 0.05
#: A line of a job's log, after the time GitHub puts before it.
_LINE = re.compile(r"^(?:\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z )?(.*)$")
_TIME = re.compile(r"^time (\d+(?:\.\d+)?) (\S.*::.*)$")
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S.*::.*)$")
_END = re.compile(r"^=+ \d+ tests of a second or more =+$")
_COMMAND = re.compile(r"python -m pytest .*--shard=(\d+)/(\d+)(.*)")
#: Options with which a part does not run the whole suite.
_SUBSET = ("--skip-listed", "--conformance-sample", "--quicker-than", "-m ")


def read_log(text: str) -> tuple[dict, "tuple[str, int, int] | None", list]:
    """The times that one log names; which part of the whole suite it is
    of: its interpreter, its number and how many there are, or ``None`` for
    another job, a part of a subset, or one whose times are not there; and
    its failures, each a test id with perhaps `` - `` and a message."""
    times: dict[str, float] = {}
    failed: list[str] = []
    part = None
    ended = False
    for raw in text.splitlines():
        line = _LINE.sub(r"\1", raw).rstrip()
        if found := _TIME.match(line):
            times[found[2]] = float(found[1])
        elif found := _FAILED.match(line):
            failed.append(found[1])
        elif _END.match(line):
            ended = True
        elif part is None and (found := _COMMAND.search(line)):
            version = re.search(r"test-durations-(\d+\.\d+)-", found[3])
            part = (
                version[1] if version else "",
                int(found[1]),
                int(found[2]),
                not any(option in found[3] for option in _SUBSET),
            )
    if part is None or not part[3] or not ended:
        return times, None, failed
    return times, part[:3], failed


def failures(ids: list[str], lines: list[str]) -> set[str]:
    """The tests of ``ids`` that ``lines`` say failed. (An id can hold `` -
    `` too, so each line is cut there from the right.)"""
    known = set(ids)
    found = set()
    for line in lines:
        while line not in known and " - " in line:
            line = line.rpartition(" - ")[0]
        if line in known:
            found.add(line)
    return found


def is_whole(parts: list) -> bool:
    """Whether ``parts`` hold every part of the suite on an interpreter."""
    seen = defaultdict(set)
    for version, k, n in filter(None, parts):
        seen[version, n].add(k)
    return any(len(ks) == n for (_, n), ks in seen.items())


def collected(text: str) -> list[str]:
    """The test ids in the output of ``pytest --collect-only -q``: its lines
    up to the first empty one (the warnings after it name tests too)."""
    ids, _, _ = text.lstrip().partition("\n\n")
    return sorted({line for line in ids.splitlines() if "::" in line})


def renew(
    ids: list[str],
    recorded: dict,
    logs: list[dict],
    whole: bool,
    failed: "set[str] | frozenset[str]" = frozenset(),
) -> dict[str, float]:
    """The new file: see the top of this script."""
    named: defaultdict[str, list[float]] = defaultdict(list)
    for times in logs:
        for nodeid, seconds in times.items():
            named[nodeid].append(seconds)
    quick = [v for v in recorded.values() if v < NAMED]
    default = round(statistics.fmean(quick), 3) if quick else QUICK
    new = {}
    for i in ids:
        if i in named:
            new[i] = round(statistics.fmean(named[i]), 3)
        elif i in failed:
            if i in recorded:
                new[i] = recorded[i]
        elif i in recorded and (recorded[i] < NAMED or not whole):
            new[i] = recorded[i]
        else:
            new[i] = default
    return new


def main(argv: "list[str] | None" = None) -> None:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("ids", help="the output of pytest --collect-only -q")
    parser.add_argument("logs", nargs="+", help="the logs of the run's jobs")
    parser.add_argument("--out", default=str(DURATIONS))
    args = parser.parse_args(argv)
    ids = collected(Path(args.ids).read_text())
    if not ids:
        sys.exit(f"{args.ids} names no test: give pytest --collect-only -q's")
    recorded = json.loads(DURATIONS.read_text())
    read = [
        read_log(Path(p).read_text(encoding="utf-8", errors="replace"))
        for p in args.logs
    ]
    logs, failed = [], set()
    for times, _, lines in read:
        here = failures(ids, lines)
        logs.append({i: v for i, v in times.items() if i not in here})
        failed |= here
    named = set().union(*logs)
    if not named:
        sys.exit("no log has a line 'time SECONDS path::test'")
    whole = is_whole([part for _, part, _ in read])
    new = renew(ids, recorded, logs, whole, failed)
    with open(args.out, "w") as f:
        json.dump(new, f, indent=0)
        f.write("\n")
    known = set(ids)
    both = known & set(recorded)
    print(f"{len(new)} tests, {sum(new.values()) / 3600:.1f} hours")
    print(f"timed by the logs: {len(named & known)}")
    print(f"new and quick: {len(set(new) - named - set(recorded))}")
    print(f"failed: {len(failed)}, without a time: {len(known - set(new))}")
    print(f"recorded before: {len(both)}; gone: {len(set(recorded) - known)}")
    if named - known:
        print(
            f"warning: {len(named - known)} tests in the logs were not "
            "collected; were the ids collected at the run's commit?"
        )
    if not whole:
        print(
            "warning: the logs do not hold every part of the whole suite on "
            "one interpreter, so a test no log names keeps its recorded time"
        )


if __name__ == "__main__":
    main()
