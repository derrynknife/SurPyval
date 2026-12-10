"""The calibration plan (``.github/calibration_plan.py``): every study
runs in exactly one of the release run's groups, and declares the code it
checks, so that a fix during a release attempt can be checked by
re-running only the studies it touches.

A study's code is what it declares in ``MODULES``; these tests hold the
declarations to what the study uses of the package: every class and
function it names (directly, through ``surpyval`` or a subpackage, or by
name in a string, as ``getattr(sp, name)`` reads it), and their base
classes, must be defined in a file its ``MODULES`` (or the shared code,
``SHARED``) covers. What those call in turn is the declaration's to
cover: declare a model's package, not only its class's file.
"""

import ast
import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

import surpyval

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLAN = ROOT / ".github" / "calibration_plan.py"

pytestmark = pytest.mark.skipif(
    not PLAN.exists(), reason="the plan ships with the repository only"
)


@pytest.fixture(scope="module")
def plan():
    spec = importlib.util.spec_from_file_location("calibration_plan", PLAN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _covered(plan, path, patterns):
    return any(plan.matches(path, p) for p in patterns)


def _exists(pattern):
    if pattern.endswith("/"):
        return (ROOT / pattern).is_dir()
    if "*" in pattern:
        return any(ROOT.glob(pattern))
    return (ROOT / pattern).is_file()


def test_every_study_declares_its_modules(plan):
    studies = plan.study_files()
    assert len(studies) > 80
    bad = {}
    for study in studies:
        try:
            declared = plan.declared_modules(study)
        except ValueError as error:
            bad[study] = str(error)
            continue
        missing = [p for p in declared if not _exists(p)]
        if missing:
            bad[study] = f"no such path: {missing}"
    assert not bad, bad


def test_the_shared_code_exists(plan):
    assert [p for p in plan.SHARED if not _exists(p)] == []
    for modules in plan.ELSEWHERE.values():
        assert [p for p in modules if not _exists(p)] == []
    assert [p for p in plan.SWEEP_MODULES if not _exists(p)] == []


def _package_files(obj):
    """The package files defining ``obj`` and, for a class or an
    instance, its class's bases."""
    if inspect.isclass(obj):
        candidates = inspect.getmro(obj)
    elif inspect.isfunction(obj) or inspect.ismodule(obj):
        candidates = (obj,)
    else:
        candidates = inspect.getmro(type(obj))
    out = set()
    for candidate in candidates:
        module = inspect.getmodule(candidate)
        name = getattr(module, "__name__", "")
        path = getattr(module, "__file__", None)
        if (
            path
            and name.startswith("surpyval")
            and not name.startswith("surpyval.tests")
        ):
            out.add(pathlib.Path(path).resolve().relative_to(ROOT).as_posix())
    return out


def _used(path):
    """The package files a test file's names resolve to."""
    tree = ast.parse((ROOT / path).read_text())
    aliases = {}
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "surpyval":
                    local = a.asname or "surpyval"
                    aliases[local] = a.name if a.asname else "surpyval"
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] == "surpyval"
            and not node.module.startswith("surpyval.tests")
        ):
            module = importlib.import_module(node.module)
            for a in node.names:
                if hasattr(module, a.name):
                    obj = getattr(module, a.name)
                else:  # a subpackage not imported yet
                    obj = importlib.import_module(f"{node.module}.{a.name}")
                if inspect.ismodule(obj):
                    aliases[a.asname or a.name] = obj.__name__
                else:
                    names.add((node.module, a.name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = []
            inner = node
            while isinstance(inner, ast.Attribute):
                chain.append(inner.attr)
                inner = inner.value
            if isinstance(inner, ast.Name) and inner.id in aliases:
                names.add((aliases[inner.id], ".".join(reversed(chain))))
        # A model named in a string, as getattr(sp, name) reads it.
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.isidentifier()
            and node.value[:1].isupper()
        ):
            for module in {"surpyval", *aliases.values()}:
                if hasattr(importlib.import_module(module), node.value):
                    names.add((module, node.value))
    files = set()
    for module, attr in names:
        obj = importlib.import_module(module)
        for part in attr.split("."):
            if not hasattr(obj, part):
                break
            obj = getattr(obj, part)
            files |= _package_files(obj)
    return files


def test_a_study_declares_the_code_it_uses(plan):
    assert surpyval  # the package imported, for its modules' files
    bad = {}
    for study in plan.study_files():
        declared = (*plan.declared_modules(study), *plan.SHARED)
        missing = sorted(
            f for f in _used(study) if not _covered(plan, f, declared)
        )
        if missing:
            bad[study] = missing
    assert (
        not bad
    ), "add these (or their packages) to each study's MODULES: " + json.dumps(
        bad, indent=1
    )


def test_the_tests_marked_elsewhere_declare_the_code_they_use(plan):
    bad = {}
    for path, modules in plan.ELSEWHERE.items():
        declared = (*modules, *plan.SHARED)
        missing = sorted(
            f for f in _used(path) if not _covered(plan, f, declared)
        )
        if missing:
            bad[path] = missing
    assert not bad, bad


def test_every_marked_test_elsewhere_is_in_the_plan(plan):
    tests = ROOT / "surpyval" / "tests"
    marked = sorted(
        p.relative_to(ROOT).as_posix()
        for p in tests.rglob("test_*.py")
        if re.search(r"^\s*@pytest\.mark\.calibration", p.read_text(), re.M)
        and not p.is_relative_to(tests / "calibration")
        and not p.is_relative_to(tests / "conformance")
    )
    assert marked == sorted(plan.ELSEWHERE)


@pytest.fixture(scope="module")
def collected():
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            "--run-calibration",
            "surpyval/tests/calibration",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    ids = [line for line in out.stdout.splitlines() if "::" in line]
    assert ids, out.stdout + out.stderr
    return ids


def _selects(entry, nodeid):
    if "::" not in entry:
        return nodeid.startswith(entry + "::")
    return nodeid == entry or nodeid.startswith(entry + "[")


def _runs(plan, group, ids):
    out = set()
    for entry in group.tests:
        deselected = plan._deselected(group, entry)
        out |= {
            i
            for i in ids
            if _selects(entry, i)
            and not any(i.startswith(d) for d in deselected)
        }
    return out


def test_every_calibration_test_runs_in_exactly_one_group(plan, collected):
    runs = {
        g.name: _runs(plan, g, collected)
        for g in plan.GROUPS
        if not g.options
        and all(t.startswith(plan.CALIBRATION + "/") for t in g.tests)
    }
    empty = [name for name, ids in runs.items() if not ids]
    assert empty == []
    count = {i: [n for n, ids in runs.items() if i in ids] for i in collected}
    by_hand = {
        i for i in collected if any(_selects(f, i) for f in plan.BY_HAND)
    }
    assert {
        i: n for i, n in count.items() if len(n) != (0 if i in by_hand else 1)
    } == {}


def test_the_studies_run_by_hand_exist_and_are_in_no_group(plan):
    assert plan.BY_HAND
    for f in plan.BY_HAND:
        assert (plan.ROOT / plan._file(f)).is_file(), f
        # A node id's file may be in a group, which deselects it (the
        # check that each test runs in exactly one group sees to that).
        assert not any(
            ("::" in t and _selects(t, f)) if "::" in f else plan._file(t) == f
            for g in plan.GROUPS
            for t in g.tests
        )


def test_the_group_names_are_unique_and_the_limits_nest(plan):
    names = [g.name for g in plan.GROUPS]
    assert len(names) == len(set(names))
    for g in plan.GROUPS:
        # A test that hangs is stopped, with its name, before its job is.
        assert g.test_timeout < 60 * g.job_timeout, g.name
        assert g.job_timeout <= 355, g.name  # GitHub's limit is 360


def test_the_release_runs_every_group(plan):
    jobs, _ = plan.plan(None)
    assert [j["group"] for j in jobs] == [g.name for g in plan.GROUPS]
    json.dumps(jobs)


def _since(plan, changed):
    jobs, _ = plan.plan(changed)
    return {j["group"]: j["args"] for j in jobs}


def test_with_nothing_changed_only_the_scenarios_are_chosen(plan):
    assert list(_since(plan, [])) == ["scenarios"]
    unrelated = ["docs/changelog.rst", ".github/workflows/docs-publish.yml"]
    assert list(_since(plan, unrelated)) == ["scenarios"]


def test_a_change_to_a_model_re_runs_the_studies_of_it(plan):
    runs = _since(plan, ["surpyval/multistate/panel.py"])
    assert "new-pool-multistate" in runs
    assert "multistate-panel-regression-reset" in runs
    assert "pool-multistate-landmark" in runs
    assert "copula" not in runs
    assert "multistate-panel-cycles" not in runs
    # Of a group, only the studies whose code changed.
    assert runs["pool-multistate-landmark"].split() == [
        f"{plan.CALIBRATION}/test_coverage_semimarkov.py",
        f"{plan.CALIBRATION}/test_coverage_multistate_cox.py",
    ]


@pytest.mark.parametrize(
    "shared",
    [
        "surpyval/bayes/regression.py",
        "surpyval/bayes/result.py",
        "surpyval/bayes/target.py",
        "surpyval/bayes/engines/laplace.py",
    ],
)
def test_a_change_to_the_bayesian_engine_re_runs_the_laplace_families(
    plan, shared
):
    """The Laplace families' study fits through the shared Bayesian
    engine, not only through the modules of its families."""
    study = f"{plan.CALIBRATION}/test_coverage_laplace_families.py"
    runs = _since(plan, [shared])
    assert any(study in args.split() for args in runs.values())


def test_a_change_to_a_study_re_runs_it_alone(plan):
    study = f"{plan.CALIBRATION}/test_coverage_copula.py"
    assert _since(plan, [study]) == {
        "copula": study,
        "scenarios": "surpyval/tests/scenarios",
    }


def test_a_split_study_re_runs_each_of_its_groups(plan):
    study = f"{plan.CALIBRATION}/test_link_selection_joint.py"
    runs = _since(plan, [study])
    assert set(runs) == {"joint-links", "joint-links-cumulative", "scenarios"}
    assert "--deselect" in runs["joint-links"]


def test_a_change_to_a_test_module_a_study_imports_re_runs_it(plan):
    helper = "surpyval/tests/multivariate/test_bivariate_estimators.py"
    runs = _since(plan, [helper])
    assert "test_bias_bivariate_estimators.py" in runs["new-other"]


def test_a_change_to_shared_code_re_runs_every_study(plan):
    for path in (
        "surpyval/utils/surpyval_data.py",
        "surpyval/tests/calibration/_montecarlo.py",
        "requirements_dev.txt",
    ):
        runs = _since(plan, [path])
        want = [g.name for g in plan.GROUPS]
        assert list(runs) == want, path


def test_the_sweeps_follow_the_conformance_suite(plan):
    runs = _since(plan, ["surpyval/tests/conformance/registry_cases.py"])
    assert {"sweeps-rest", "sweeps-expoweibull"} <= set(runs)
    assert "copula" not in runs


def test_the_patterns(plan):
    assert plan.matches("surpyval/multistate/panel.py", "surpyval/multistate/")
    assert not plan.matches("surpyval/multistates.py", "surpyval/multistate/")
    pattern = "surpyval/univariate/parametric/_*.py"
    assert plan.matches(
        "surpyval/univariate/parametric/_bootstrap.py", pattern
    )
    assert not plan.matches(
        "surpyval/univariate/parametric/distributions/_x.py", pattern
    )
    assert plan.matches("conftest.py", "conftest.py")
    assert not plan.matches("surpyval/tests/conftest.py", "conftest.py")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_new_version_alone_changes_nothing(plan, tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    def commit(text):
        (tmp_path / "pyproject.toml").write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "c")
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()

    git("init", "-q")
    first = commit('[project]\nversion = "0.31"\ndependencies = []\n')
    second = commit('[project]\nversion = "0.32"\ndependencies = []\n')
    third = commit('[project]\nversion = "0.32"\ndependencies = ["x"]\n')
    assert plan.changed_files(first, second, tmp_path) == []
    assert plan.changed_files(first, third, tmp_path) == ["pyproject.toml"]


# Within a release: the studies whose code changed since the latest
# commit of the release pull request at which every study passed.


PR = {"number": 7, "head": "dev", "opened": "2026-12-01T00:00:00Z"}


def _release_runs(*runs):
    """Release runs, newest first: (id, branch, created, artifact)."""
    return (
        [
            {"id": i, "head_branch": branch, "created_at": created}
            for i, branch, created, _ in runs
        ],
        {i: [a] if a else ["coverage-data-1"] for i, _, _, a in runs},
    )


def test_the_anchor_is_the_latest_run_that_passed_every_study(plan):
    runs, artifacts = _release_runs(
        # a later run that failed or was cancelled
        (30, "dev", "2026-12-03T00:00:00Z", None),
        (20, "dev", "2026-12-02T00:00:00Z", plan.COVERED + "bbb"),
        (10, "dev", "2026-12-01T01:00:00Z", plan.COVERED + "aaa"),
    )
    sha, why = plan.find_anchor(PR, runs, artifacts.get, lambda s: True)
    assert sha == "bbb"
    assert "run 20" in why


def test_without_an_anchor_every_study_runs(plan):
    # The first run of a release; a pass of the release before (a run
    # before the pull request opened); a pass on another branch.
    runs, artifacts = _release_runs(
        (30, "dev", "2026-12-01T02:00:00Z", None),
        (20, "fix", "2026-12-01T01:00:00Z", plan.COVERED + "ccc"),
        (10, "dev", "2026-11-28T00:00:00Z", plan.COVERED + "aaa"),
    )
    sha, why = plan.find_anchor(PR, runs, artifacts.get, lambda s: True)
    assert sha is None
    assert "every study runs" in why
    assert plan.find_anchor(PR, [], artifacts.get, lambda s: True)[0] is None


def test_an_anchor_outside_this_history_runs_every_study(plan):
    runs, artifacts = _release_runs(
        (20, "dev", "2026-12-02T00:00:00Z", plan.COVERED + "bbb")
    )
    sha, why = plan.find_anchor(PR, runs, artifacts.get, lambda s: False)
    assert sha is None
    assert "not in this history" in why


def test_a_change_to_the_calibration_machinery_runs_every_study(plan):
    for path in (
        ".github/calibration_plan.py",
        ".github/workflows/calibration.yml",
        "conftest.py",
        "surpyval/tests/calibration/_montecarlo.py",
    ):
        assert list(_since(plan, [path])) == [g.name for g in plan.GROUPS]


def test_a_change_no_study_declares_runs_every_study(plan):
    jobs, reasons = plan.plan(["surpyval/torch/no_study_declares_this.py"])
    assert [j["group"] for j in jobs] == [g.name for g in plan.GROUPS]
    assert "in no study's code" in reasons[0]


def test_a_new_study_release_runs(plan):
    new = f"{plan.CALIBRATION}/test_coverage_rank_aft.py"
    runs = _since(plan, [new])
    assert runs["new-other"] == new


def test_what_is_skipped_is_every_other_entry(plan):
    jobs, _ = plan.plan([f"{plan.CALIBRATION}/test_coverage_copula.py"])
    skipped = plan.skipped(jobs)
    assert (
        "copula: surpyval/tests/calibration/test_coverage_copula.py"
        not in (skipped)
    )
    entries = sum(len(g.tests) for g in plan.GROUPS)
    assert len(skipped) == entries - 2  # the copula study and the cards
