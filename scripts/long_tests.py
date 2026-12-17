#!/usr/bin/env python3
"""Write the list of long tests that the release run runs on 3.12 only.

The release run runs the whole suite on Python 3.12, and on 3.11 and 3.13
every test but the long ones (``--skip-listed .github/long_tests.txt``)
and a sample of the conformance suite (``--conformance-sample``); the
weekly run runs the whole suite on 3.11 and 3.13 (DECISIONS.md, 17 Dec
2026). A test is long when its recorded time (``.github/test_durations.json``,
the mean over the interpreters) is over ``LIMIT`` seconds. The
conformance suite is left out of the list: its sample is chosen by case,
so that every model meets every conformance test on every interpreter.

Regenerate the list with the recorded times, and commit both:

    python scripts/long_tests.py > .github/long_tests.txt

``surpyval/tests/test_long_tests.py`` checks that the committed list is
what this script writes from the committed times.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DURATIONS = ROOT / ".github" / "test_durations.json"
#: Seconds over which a test is long.
LIMIT = 60.0
CONFORMANCE = "surpyval/tests/conformance/"

HEADER = """\
# The long tests: the release run runs them on Python 3.12 only; 3.11 and
# 3.13 run them weekly (DECISIONS.md, 17 Dec 2026). Written by
# scripts/long_tests.py from .github/test_durations.json (over {limit:g} s,
# conformance tests left out); do not edit by hand.
# {count} tests, {hours:.1f} hours of recorded time.
"""


def long_tests(durations: dict[str, float]) -> list[str]:
    return sorted(
        nodeid
        for nodeid, seconds in durations.items()
        if seconds > LIMIT and not nodeid.startswith(CONFORMANCE)
    )


def render(durations: dict[str, float]) -> str:
    ids = long_tests(durations)
    hours = sum(durations[i] for i in ids) / 3600
    head = HEADER.format(limit=LIMIT, count=len(ids), hours=hours)
    return head + "".join(f"{i}\n" for i in ids)


def main() -> None:
    with open(DURATIONS) as f:
        durations = json.load(f)
    sys.stdout.write(render(durations))


if __name__ == "__main__":
    main()
