#!/usr/bin/env python3
"""Tell of a nightly run that failed: open an issue, or add a comment to the
one that is open (#2528).

The last job of ``.github/workflows/actions.yml`` runs this on the schedule,
where another job failed or was stopped, with GitHub's own ``gh`` and the
run's token. It reads the run's jobs and the logs of those that did not pass,
and writes the commit, the link to the run, these jobs and the tests that
failed. It needs the standard library alone.

GitHub calls a job that ran into its ``timeout-minutes`` "cancelled", not
"failure" (seen in the night of 26 December 2026), so a stopped job is told of
too. A night that a newer one replaced before it began runs no job, and so not
this one.

What a log says is data: it goes to ``gh`` in a file, inside a block that
nothing in it can end, and never through a shell.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TITLE = "The nightly test run on dev failed"
#: Who opens the issue: the workflow's token.
AUTHOR = "github-actions[bot]"
#: The most tests that are named, and the longest name.
MOST, LONGEST = 50, 300
#: The results of a job that are told of, as ``needs`` and the jobs say them.
BAD = {
    "failure": "failed",
    "timed_out": "ran into its time limit",
    "cancelled": "was stopped: it ran into its time limit, or was cancelled",
    "startup_failure": "did not start",
}

_STAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")
_COLOUR = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+\.py(?:::.*)?)$")


def bad_jobs(jobs: list[dict]) -> list[dict]:
    """The jobs that did not pass, by name. (One that was skipped waited for
    one of these, and one with no result yet is the job that asks.)"""
    found = [job for job in jobs if job.get("conclusion") in BAD]
    return sorted(found, key=lambda job: str(job["name"]))


def _name(text: str) -> str:
    """The test id at the start of ``text``, without the message after it.
    An id's parameters, in square brackets, can hold `` - `` too."""
    depth = 0
    start = text.find("[")
    message = text.find(" - ")
    if start < 0 or 0 <= message < start:
        return text.split(" - ", 1)[0].strip()
    for k in range(start, len(text)):
        depth += {"[": 1, "]": -1}.get(text[k], 0)
        if depth == 0 and text[k + 1 : k + 4] in ("", " - "):
            return text[: k + 1]
    return text.split(" - ", 1)[0].strip()


def failed_tests(log: str) -> list[str]:
    """The tests that a job's log says failed, each once, in its order."""
    found: dict[str, None] = {}
    for line in log.split("\n"):
        line = _STAMP.sub("", _COLOUR.sub("", line)).rstrip()
        if match := _FAILED.match(line):
            found[_name(match[1])] = None
    return list(found)


def _block(lines: list[str]) -> str:
    """``lines`` in a code block: nothing in it is read as a link, a mention
    or a heading, and its fence is longer than any run of backticks in it."""
    clean = []
    for line in lines:
        line = "".join(c if c.isprintable() else "?" for c in line)
        if len(line) > LONGEST:
            line = line[:LONGEST] + "..."
        clean.append(line)
    runs = re.findall("`+", "\n".join(clean))
    fence = "`" * max(3, 1 + max(map(len, runs), default=0))
    return "\n".join([fence + "text", *clean, fence])


def report(
    commit: str, link: str, jobs: list[dict], tests: list[str], unread: int
) -> str:
    """The text of the issue or the comment. ``unread`` logs were not
    there to be read."""
    parts = [
        f"The nightly run of the whole test suite on `dev` did not pass.\n\n"
        f"- Commit: {commit or 'not known, the run failed before it'}\n"
        f"- Run: {link}",
        "**Jobs that did not pass**\n\n"
        + _block([f"{job['name']}: {BAD[job['conclusion']]}" for job in jobs]),
    ]
    if tests:
        named = _block(tests[:MOST])
        more = len(tests) - MOST
        parts.append(
            f"**Tests that failed ({len(tests)})**\n\n{named}"
            + (f"\n\nand {more} more, in the jobs' logs." if more > 0 else "")
        )
    else:
        parts.append(
            "No log names a test that failed: the jobs stopped before or "
            "outside the tests, or were stopped while they ran."
        )
    if unread:
        parts.append(f"The logs of {unread} of these jobs could not be read.")
    parts.append(
        "Close this issue once the faults are mended. While it is open, the "
        "next night that fails adds a comment here."
    )
    return "\n\n".join(parts) + "\n"


def open_issue(issues: list[dict]) -> "int | None":
    """The number of the issue that is open for this, the oldest if there
    are several: by its exact title and its author, so that nobody else's
    issue is written to."""
    numbers = [
        int(issue["number"])
        for issue in issues
        if issue.get("title") == TITLE
        and (issue.get("user") or {}).get("login") == AUTHOR
        and issue.get("state") == "open"
        and "pull_request" not in issue
    ]
    return min(numbers, default=None)


def command(repository: str, issue: "int | None", body: str) -> list[str]:
    """The ``gh`` command that tells of it, ``body`` the text's file."""
    if issue is None:
        what = ["issue", "create", "--title", TITLE]
    else:
        what = ["issue", "comment", str(issue)]
    return ["gh", *what, "--repo", repository, "--body-file", body]


def _gh(path: str) -> str:
    done = subprocess.run(
        ["gh", "api", path], capture_output=True, check=True
    ).stdout
    return done.decode("utf-8", errors="replace")


def _pages(path: str, key: "str | None" = None) -> list[dict]:
    """Every page of a list of GitHub's."""
    found: list[dict] = []
    for page in range(1, 100):
        answer = json.loads(_gh(f"{path}&per_page=100&page={page}"))
        rows = answer if key is None else answer[key]
        found += rows
        if len(rows) < 100:
            break
    return found


def main() -> None:
    repository = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    base = f"repos/{repository}/actions"
    jobs = bad_jobs(_pages(f"{base}/runs/{run}/jobs?filter=latest", "jobs"))
    if not jobs:
        print("every job of this run passed or was skipped: nothing to tell")
        return
    tests: dict[str, None] = {}
    unread = 0
    for job in jobs:
        try:
            log = _gh(f"{base}/jobs/{int(job['id'])}/logs")
        except subprocess.CalledProcessError:
            unread += 1
            continue
        tests.update(dict.fromkeys(failed_tests(log)))
    text = report(
        os.environ.get("TESTED_COMMIT", ""),
        f"{server}/{repository}/actions/runs/{run}",
        jobs,
        list(tests),
        unread,
    )
    # (not the text itself: a runner reads commands from what a step prints)
    print(f"{len(jobs)} jobs did not pass; {len(tests)} tests named")
    issues = _pages(
        f"repos/{repository}/issues?state=open&creator=github-actions%5Bbot%5D"
    )
    with tempfile.TemporaryDirectory() as folder:
        body = Path(folder) / "body.md"
        body.write_text(text, encoding="utf-8")
        done = subprocess.run(
            command(repository, open_issue(issues), str(body))
        )
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
