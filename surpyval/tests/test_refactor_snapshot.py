"""``scripts/refactor/snapshot.py record``: a task that stalls or dies is
named and holds up no other, and the next run does it again."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "refactor" / "snapshot.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)


def _record(out, parts, *options, cwd=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "record", str(out), "-j", "1"]
        + ["--only", "CoxPH", "--parts", str(parts), *options],
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def test_issue_1868_a_task_past_its_time_limit_is_named_and_run_again(
    tmp_path,
):
    out, parts = tmp_path / "out.json", tmp_path / "parts"
    # (no worker starts, imports the case and fits it in a microsecond)
    late = _record(out, parts, "--time-limit", "1e-6")
    assert late.returncode == 1, late.stderr
    assert "cases:CoxPH stopped after the time limit" in late.stderr
    assert "harness errors (see the snapshot): ['CoxPH']" in late.stdout
    value = json.loads(out.read_text())["cases"]["CoxPH"]
    assert "stopped after the time limit" in value["harness-error"]
    assert list(parts.iterdir()) == []
    # The same command goes on with the task that was stopped; and run from
    # a directory with a surpyval of its own (another checkout), as here,
    # the script still records its own checkout's.
    other = tmp_path / "other" / "surpyval"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    again = _record(out, parts, cwd=other.parent)
    assert again.returncode == 0, again.stderr
    assert "fit" in json.loads(out.read_text())["cases"]["CoxPH"]
    assert len(list(parts.iterdir())) == 1


def _script():
    spec = importlib.util.spec_from_file_location("_snapshot", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    try:
        spec.loader.exec_module(script)
    finally:
        sys.path[:] = path
    return script


def test_issue_1868_a_child_s_long_output_does_not_stop_it():
    # Half a megabyte, more than a pipe holds, read only once it has ended.
    script = _script()
    text = "print('a::b\\n' * 100_000)"
    started = script._subprocess([sys.executable, "-c", text])
    assert started[0].wait(60) == 0
    assert script._ids(started, None)["count"] == 100_000
    stuck = "import time; print('a::b', flush=True); time.sleep(600)"
    started = script._subprocess([sys.executable, "-c", stuck])
    assert "time limit of 5 s" in script._ids(started, 5.0)["error"]


def test_issue_1868_every_section_not_recorded_is_an_error(
    tmp_path, monkeypatch, capsys
):
    # The API's task, the collections and the imports stopped at a limit:
    # record names each and exits 1 (it looked at the cases and extras
    # alone, so two such snapshots compared as the same).
    script = _script()
    stopped = {"harness-error": "stopped after the time limit"}
    monkeypatch.setattr(
        script, "_tasks", lambda *args: [("api", "api", False)]
    )
    monkeypatch.setattr(
        script,
        "_run_tasks",
        lambda *args: iter([("api", "api", stopped, 1.0)]),
    )
    stuck = [sys.executable, "-c", "import time; time.sleep(600)"]
    start = script._subprocess
    monkeypatch.setattr(script, "_subprocess", lambda args: start(stuck))
    out = tmp_path / "out.json"
    assert script.main(["record", str(out), "--time-limit", "0.2"]) == 1
    named = "['api', 'tests', 'doctests', 'imports']"
    assert f"harness errors (see the snapshot): {named}" in (
        capsys.readouterr().out
    )
    whole = {
        "cases": {"a": {"fit": {}}},
        "extras": {},
        "api": {"surpyval": {}},
        "tests": {"count": 0, "ids": []},
        "imports": ["sys"],
    }
    assert script._not_recorded(whole) == []
