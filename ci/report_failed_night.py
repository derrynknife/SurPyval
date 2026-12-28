#!/usr/bin/env python3
"""Tell of a nightly run that failed: open an issue, or add a comment to the
one that is open (#2528).

``.github/workflows/failed-night.yml`` runs this when a scheduled run of
``actions.yml`` has ended without success, with GitHub's own ``gh``. It reads
that run's jobs and the logs of those that did not pass, and writes the commit,
the link to the run, these jobs and the tests that failed. It needs the
standard library alone.

GitHub calls a job that ran into its ``timeout-minutes`` "cancelled", not
"failure" (seen in the night of 26 December 2026), and one stopped by hand the
same, so both are told of, and the text says that it may be either. A night
that a newer one replaced before it began has no job: nothing is told.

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
# (a module that cannot be imported has no ``::``)
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+\.py(?:(?:::| - ).*)?)$")
#: What the ``plan`` job's log says of the commit that a night tests.
_COMMIT = re.compile(r"^mode: nightly .*, dev at ([0-9a-f]{40})$")


def bad_jobs(jobs: list[dict]) -> list[dict]:
    """The jobs that did not pass, by name. (One that was skipped waited for
    one of these.)"""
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


def is_a_night(run: dict, repository: str) -> bool:
    """Whether ``run`` is a scheduled one of the tests, of this repository:
    one started by hand can name any run."""
    return (
        run.get("event") == "schedule"
        and run.get("path") == ".github/workflows/actions.yml"
        and str((run.get("head_repository") or {}).get("full_name")).lower()
        == repository.lower()
    )


def _lines(log: str) -> list[str]:
    """The lines of a job's log without GitHub's times and the colours."""
    return [
        _STAMP.sub("", _COLOUR.sub("", line)).rstrip()
        for line in log.split("\n")
    ]


def tested_commit(log: str) -> str:
    """The commit of ``dev`` that the run tested, from its ``plan`` job's
    log. (GitHub gives a scheduled run the default branch's.)"""
    for line in _lines(log):
        if match := _COMMIT.match(line):
            return match[1]
    return ""


def failed_tests(log: str) -> list[str]:
    """The tests that a job's log says failed, each once, in its order."""
    found: dict[str, None] = {}
    for line in _lines(log):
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
        f"- Commit: {commit or 'not known'}\n"
        f"- Run: {link}",
        "**Jobs that did not pass**\n\n"
        + _block([f"{job['name']}: {BAD[job['conclusion']]}" for job in jobs]),
    ]
    if tests:
        named = _block(
            [
                test if "::" in test else f"{test} (could not be imported)"
                for test in tests[:MOST]
            ]
        )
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
    """GitHub's answer; what it says of an error goes to the log."""
    done = subprocess.run(["gh", "api", path], stdout=subprocess.PIPE)
    done.check_returncode()
    return done.stdout.decode("utf-8", errors="replace")


def _log(base: str, job: dict) -> "str | None":
    """A job's log, or ``None`` where it cannot be had."""
    try:
        return _gh(f"{base}/jobs/{int(job['id'])}/logs")
    except subprocess.CalledProcessError as error:
        print(f"no log of {job['id']}: {error}", file=sys.stderr)
        return None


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
    run = int(os.environ["RUN_TO_TELL_OF"])
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    base = f"repos/{repository}/actions"
    if not is_a_night(json.loads(_gh(f"{base}/runs/{run}")), repository):
        sys.exit(f"{run} is not a scheduled run of the tests: nothing told")
    every = _pages(f"{base}/runs/{run}/jobs?filter=latest", "jobs")
    jobs = bad_jobs(every)
    if not jobs:
        print("no job of this run failed or was stopped: nothing to tell")
        return
    plans = [_log(base, job) for job in every if job["name"] == "plan"]
    commit = tested_commit("\n".join(log for log in plans if log))
    tests: dict[str, None] = {}
    unread = 0
    for job in jobs:
        log = _log(base, job)
        if log is None:
            unread += 1
            continue
        tests.update(dict.fromkeys(failed_tests(log)))
    text = report(
        commit,
        f"{server}/{repository}/actions/runs/{run}",
        jobs,
        list(tests),
        unread,
    )
    # (not the text itself: a runner reads commands from what a step prints)
    print(f"{len(jobs)} jobs did not pass; {len(tests)} tests named")
    # (all that are open: ``open_issue`` looks at who wrote them)
    issues = _pages(f"repos/{repository}/issues?state=open")
    with tempfile.TemporaryDirectory() as folder:
        body = Path(folder) / "body.md"
        body.write_text(text, encoding="utf-8")
        done = subprocess.run(
            command(repository, open_issue(issues), str(body))
        )
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
