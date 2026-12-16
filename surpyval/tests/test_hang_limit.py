"""The root conftest's ``--hang-limit`` and its xdist scheduler's handling
of a crashed worker, run on a small suite in a pytest of their own.

On the 0.33 release run a test that hung was stopped by pytest-timeout,
whose report went to the xdist worker's stdout (discarded), so the log
did not name it; xdist then ran the same test again at the end of the
part, where it hung again and the run stalled until its job was
cancelled. Here a test that holds the GIL (a regular expression's
catastrophic backtracking: ``re`` never releases it) is named in the
output and fails once, and a test that kills its worker runs once.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SUITE = """
import os
import re
import time

import pytest


@pytest.mark.parametrize("k", range(4))
def test_quick(k):
    time.sleep(0.2)


def test_holds_the_gil():
    re.match(r"(a+)+$", "a" * 64 + "b")


def test_kills_its_worker():
    with open(os.environ["RUNS_FILE"], "a") as f:
        f.write("run\\n")
    os._exit(3)
"""


@pytest.mark.skipif(
    not (ROOT / "conftest.py").exists(), reason="needs a source checkout"
)
def test_a_stuck_test_is_named_and_neither_runs_again(tmp_path):
    pytest.importorskip("xdist")
    (tmp_path / "test_suite.py").write_text(textwrap.dedent(SUITE))
    runs = tmp_path / "runs.txt"
    env = dict(os.environ, RUNS_FILE=str(runs))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + [p for p in [env.get("PYTHONPATH")] if p]
    )
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            "-n",
            "2",
            "--dist",
            "loadgroup",
            "--hang-limit=2",
            "--rootdir",
            str(tmp_path),
            str(tmp_path / "test_suite.py"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    text = out.stdout + out.stderr
    assert "2 failed, 4 passed" in text, text[-3000:]
    # the stack, written from C while the test holds the GIL
    assert "in test_holds_the_gil" in text, text[-3000:]
    assert "crashed while running" in text and "test_holds_the_gil" in text
    assert runs.read_text().count("run") == 1, text[-3000:]
