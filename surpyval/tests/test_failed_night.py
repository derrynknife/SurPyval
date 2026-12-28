"""What a failed nightly run is told as (``ci/report_failed_night.py``,
#2528), on made-up runs: no test here asks GitHub anything."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "ci" / "report_failed_night.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)

STAMP = "2026-12-28T17:30:18.1234567Z "
LINK = "https://github.com/derrynknife/SurPyval/actions/runs/1"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
PLAN = f"mode: nightly (event schedule, draft ''), dev at {COMMIT}"
WORKFLOWS = ROOT / ".github" / "workflows"


@pytest.fixture(scope="module")
def night():
    spec = importlib.util.spec_from_file_location("_failed_night", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(name, conclusion, number=1):
    return {"id": number, "name": name, "conclusion": conclusion}


def log(*lines):
    return "\n".join(STAMP + line for line in lines)


class GitHub:
    """Stands for ``gh``: the answers of one run, and what was asked."""

    def __init__(self, night, monkeypatch, jobs, logs, issues=()):
        self.night, self.logs = night, logs
        self.jobs, self.issues = jobs, list(issues)
        self.told = []
        self.about = {
            "event": "schedule",
            "path": ".github/workflows/actions.yml",
            "head_repository": {"full_name": "derrynknife/SurPyval"},
        }
        monkeypatch.setenv("GITHUB_REPOSITORY", "derrynknife/SurPyval")
        monkeypatch.setenv("RUN_TO_TELL_OF", "1")
        monkeypatch.setattr(night.subprocess, "run", self.run)

    def run(self, command, **options):
        assert command[0] == "gh" and not options.get("shell")
        done = self.night.subprocess.CompletedProcess(command, 0)
        if command[1] == "issue":
            body = Path(command[command.index("--body-file") + 1])
            self.told.append((command, body.read_text(encoding="utf-8")))
            return done
        path = command[2]
        if path.endswith("/logs"):
            found = self.logs.get(int(path.split("/")[-2]))
            if found is None:
                done.returncode = 1
                return done
            done.stdout = found.encode()
            return done
        if path.endswith("/actions/runs/1"):
            done.stdout = self.night.json.dumps(self.about).encode()
            return done
        first = "page=1" in path.split("&")
        if "/jobs?" in path:
            answer = {"jobs": self.jobs if first else []}
        else:
            assert path.split("&")[0].endswith("/issues?state=open")
            answer = self.issues if first else []
        done.stdout = self.night.json.dumps(answer).encode()
        return done

    def tell(self):
        try:
            self.night.main()
        except SystemExit as done:
            assert not done.code
        return self.told


def test_a_green_night_tells_nothing(night, monkeypatch):
    jobs = [job("plan", "success"), job("lint", "skipped")]
    assert GitHub(night, monkeypatch, jobs, {}).tell() == []


@pytest.mark.parametrize(
    "other",
    [
        {"event": "pull_request"},
        {"path": ".github/workflows/publish.yml"},
        {"head_repository": {"full_name": "somebody/SurPyval"}},
        {"head_repository": None},
    ],
    ids=str,
)
def test_a_run_that_is_no_night_is_refused(night, monkeypatch, other):
    """A run by hand can name any."""
    hub = GitHub(night, monkeypatch, [job("lint", "failure", 7)], {7: ""})
    assert len(hub.tell()) == 1
    hub.about |= other
    with pytest.raises(SystemExit, match="not a scheduled run"):
        night.main()
    assert len(hub.told) == 1


def test_one_failed_test_opens_an_issue(night, monkeypatch):
    test = "surpyval/tests/test_a.py::test_b[Gamma - 2-x[1]]"
    jobs = [
        job("surpyval_ci (3.12, 5/12)", "failure", 7),
        job("plan", "success", 8),
    ]
    logs = {
        7: log("..F.", f"FAILED {test} - assert 1 - 2 == [3]", "1 failed"),
        8: log("  echo dev at $ref", PLAN),
    }
    ((command, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert command[1:5] == ["issue", "create", "--title", night.TITLE]
    assert "derrynknife/SurPyval" in command
    for part in (
        f"Commit: {COMMIT}",
        LINK,
        "surpyval_ci (3.12, 5/12): failed",
        test,
    ):
        assert part in body
    assert "plan" not in body and "assert 1" not in body
    assert "Tests that failed (1)" in body


def test_a_job_stopped_by_its_limit_is_told_of(night, monkeypatch):
    """GitHub's word for it is "cancelled"."""
    jobs = [job("surpyval_ci (3.13, 3/4)", "cancelled", 7)]
    logs = {7: log("...", "##[error]The operation was canceled.")}
    ((_, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert "surpyval_ci (3.13, 3/4): was stopped" in body
    assert "time limit" in body and "No log names a test" in body


def test_a_job_that_failed_before_its_tests(night, monkeypatch):
    jobs = [job("pymc", "failure", 7), job("docs", "failure", 9)]
    logs = {7: log("ERROR: No matching distribution found for pymc")}
    ((_, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert "pymc: failed" in body and "No log names a test" in body
    # (and one whose log is not there)
    assert "The logs of 1 of these jobs could not be read" in body


def test_a_module_that_cannot_be_imported_is_named(night, monkeypatch):
    module = "surpyval/tests/test_a.py"
    jobs = [job("surpyval_ci", "failure", 7)]
    logs = {7: log(f"ERROR {module} - ModuleNotFoundError: no 'x[1]'")}
    ((_, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert f"{module} (could not be imported)" in body.split("\n")
    assert "Commit: not known" in body


def test_a_night_replaced_before_it_began_tells_nothing(night, monkeypatch):
    """Its conclusion is "cancelled" too, but it has no job."""
    assert GitHub(night, monkeypatch, [], {}).tell() == []


def test_many_failures_are_named_up_to_a_number(night, monkeypatch):
    names = [f"surpyval/tests/test_a.py::test_{k}" for k in range(200)]
    jobs = [job("a", "failure", 1), job("b", "failure", 2)]
    # (120 of them in both logs)
    logs = {
        1: log(*(f"FAILED {name}" for name in names[:160])),
        2: log(*(f"ERROR {name} - boom" for name in names[40:])),
    }
    ((_, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert "Tests that failed (200)" in body and "and 150 more" in body
    assert sum(name in body.split("\n") for name in names) == night.MOST
    assert len(body) < 65536


def test_what_a_log_says_is_only_data(night, monkeypatch):
    """A name with a backtick, a command, a mention or a heading in it stays
    inside the block, and the command that writes is a list, not a line for
    a shell."""
    bad = [
        "surpyval/tests/test_a.py::test_b[```-$(touch x)-`id`]",
        "surpyval/tests/test_a.py::test_c[@somebody-#1-<img src=x>]",
        "surpyval/tests/test_a.py::test_d[\x1b[31mred-\u202e]",
        "surpyval/tests/test_a.py::test_e[" + "y" * 5000 + "]",
    ]
    jobs = [job("surpyval_ci", "failure", 7)]
    logs = {7: log(*(f"FAILED {name} - no" for name in bad))}
    ((command, body),) = GitHub(night, monkeypatch, jobs, logs).tell()
    assert not any("test_b" in word for word in command)
    lines = body.split("\n")
    fences = [k for k, line in enumerate(lines) if re.match("`{4,}", line)]
    assert len(fences) == 2 and set(lines[fences[1]]) == {"`"}
    inside = lines[fences[0] + 1 : fences[1]]
    assert len(inside) == len(bad) and bad[0] in inside and bad[1] in inside
    outside = "\n".join(lines[: fences[0]] + lines[fences[1] :])
    assert "@" not in outside and "$(" not in outside
    assert all(line.isprintable() and len(line) < 400 for line in inside)


def test_an_open_issue_gets_a_comment(night, monkeypatch):
    def issue(number, title=night.TITLE, by=night.AUTHOR, **more):
        found = {"number": number, "title": title, "user": {"login": by}}
        return {**found, "state": "open", **more}

    jobs = [job("lint", "failure", 7)]
    others = [
        issue(3, by="somebody"),
        issue(4, title=night.TITLE + "!"),
        issue(5, state="closed"),
        issue(6, pull_request={}),
    ]
    ((command, _),) = GitHub(
        night, monkeypatch, jobs, {7: ""}, [*others, issue(9), issue(8)]
    ).tell()
    assert command[1:4] == ["issue", "comment", "8"]
    ((command, _),) = GitHub(night, monkeypatch, jobs, {7: ""}, others).tell()
    assert command[1:3] == ["issue", "create"]


def _jobs(name):
    """A workflow's head and its jobs' texts by name."""
    head, jobs = (WORKFLOWS / name).read_text().split("\njobs:\n", 1)
    blocks = re.split(r"^  (\w+):\n", jobs, flags=re.M)
    return head, dict(zip(blocks[1::2], blocks[2::2]))


def test_the_telling_workflow_hears_of_scheduled_runs_alone():
    """And no other workflow asks for the right to write issues."""
    head, jobs = _jobs("failed-night.yml")
    assert "workflows: [actions]" in head and "types: [completed]" in head
    rights = head.split("\npermissions:\n", 1)[1].split("\n\n")[0].split("\n")
    assert sorted(line.strip() for line in rights if line) == [
        "actions: read",
        "contents: read",
        "issues: write",
    ]
    assert (
        (WORKFLOWS / "actions.yml").read_text().startswith("name: actions\n")
    )
    ((_, tell),) = jobs.items()
    tell = " ".join(tell.split())
    assert "workflow_run.event == 'schedule'" in tell
    assert "head_repository.full_name == github.repository" in tell
    assert '["failure", "timed_out", "cancelled"]' in tell
    # main's script, never the commit that was tested
    assert "ref: ${{ github.event.repository.default_branch }}" in tell
    assert "permissions" not in tell and "artifact" not in tell
    for path in WORKFLOWS.glob("*.yml"):
        if path.name != "failed-night.yml":
            assert "issues: write" not in path.read_text()


def test_a_release_run_skips_no_job():
    """The publish workflow asks a pass of every job of the release's run,
    and a skipped one is none: the condition of a job of actions.yml may be
    false at night or on a push alone."""
    _, jobs = _jobs("actions.yml")
    conditions = {
        name: " ".join(found[1].split())
        for name, block in jobs.items()
        if (found := re.search(r"^    if: (.*(?:\n      .*)*)", block, re.M))
    }
    allowed = (
        "github.event_name != 'schedule'",
        "needs.plan.outputs.mode != 'push'",
        ">- ${{ !cancelled() && needs.plan.result == 'success' "
        "&& needs.plan.outputs.mode != 'push' }}",
    )
    other = {n: c for n, c in conditions.items() if c not in allowed}
    assert len(conditions) > 5 and not other
