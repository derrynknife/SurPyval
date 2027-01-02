"""The opt-in gating (see the root ``conftest.py``), and the modules left
out when an optional test dependency is missing.

This ships with the package, so the suite installed from a wheel collects
and gates as it does in the repository (#661). There the flags are not
registered (the root conftest, which registers them, is not installed),
and every opt-in group is skipped.
"""

import importlib.util
import inspect
import sys
import types

import pytest

from surpyval.tests._suite import OPT_IN

# Modules that need a dependency of the ``tests`` extra rather than of the
# package: left out when it is not installed, rather than failing the
# whole collection with an ImportError (paths relative to this file).
_OPTIONAL = {
    "hypothesis": ["properties"],
    "sksurv": ["ml/forest/test_tree.py"],
    "bson": ["test_mongodb_serialisation.py"],
}

collect_ignore = [
    path
    for module, paths in _OPTIONAL.items()
    if importlib.util.find_spec(module) is None
    for path in paths
]


# (pytest marks its class final, for type checkers alone)
class _PatchedAndPutBack(pytest.MonkeyPatch):  # type: ignore[misc]
    """pytest's ``monkeypatch``, leaving nothing on a patched instance.

    ``setattr(Gamma, "Hf", f)`` puts ``f`` on the one ``Gamma`` that every
    test shares, over its class's method. pytest puts back what ``getattr``
    gave, the bound method, *on the instance*: a function of its own that
    was not there before. The values are the same, but in every later test
    of the worker a patch of the class no longer reaches the instance, and
    code that asks whether an instance has functions of its own takes
    another path. Here what an instance only had from its class is taken off
    it again."""

    def setattr(self, target, name, *value, **raising):
        if value and _is_from_the_class(target, name):
            self.setitem(vars(target), name, value[0])
        else:
            super().setattr(target, name, *value, **raising)


def _is_from_the_class(target, name) -> bool:
    """Whether ``target`` is an instance that has ``name`` from its class
    alone, and would keep a value of its own in its ``__dict__`` (which one
    set through a property is not)."""
    if isinstance(target, (type, types.ModuleType)):
        return False
    kind = type(target)
    return (
        name not in getattr(target, "__dict__", {name: None})
        and hasattr(kind, name)
        and not hasattr(inspect.getattr_static(kind, name, None), "__set__")
    )


@pytest.fixture
def monkeypatch():
    """pytest's fixture of the same name, with ``_PatchedAndPutBack``. (So
    is its ``monkeypatch.context()``; ``pytest.MonkeyPatch.context()`` is
    pytest's own, and not for a method of a shared instance.)"""
    patch = _PatchedAndPutBack()
    yield patch
    patch.undo()


@pytest.fixture(autouse=True)
def _fresh_incomplete_beta_memos():
    """Start every test with the incomplete beta's memos empty
    (``autograd_gamma_compat._clear_memos``, #1899), so that a test sees
    its own first calls: their warnings (``conformance/test_warnings``),
    and values computed under constants it changes, whatever ran before
    it in the worker."""
    from surpyval.utils.autograd_gamma_compat import _clear_memos

    _clear_memos()
    yield


@pytest.fixture(autouse=True)
def _small_diagnostic_bootstraps(monkeypatch):
    """Give ``diagnose()`` without ``n_boot`` the resamples it made before
    v0.36, 200 and 99, in place of 1000 and 999: the suite calls it several
    hundred times, for its rows and wording and not for the last digit of
    a p-value. ``test_sampling_defaults`` leaves this out and checks what a
    user gets."""
    from surpyval.diagnostics import recurrent, univariate

    monkeypatch.setattr(univariate, "DEFAULT_N_BOOT", 200)
    monkeypatch.setattr(recurrent, "N_BOOT", 99)


@pytest.fixture(autouse=True)
def _no_warning_block_left_open():
    """Fail a test that leaves one of the package's warning blocks open
    in its thread (``surpyval.utils.warnings``), and close it.

    pytest puts the process-wide filters back after each test, but not
    these blocks' own per-thread state: a collecting block left open
    (by an exception raised from a signal handler half way through its
    ``__enter__`` or ``__exit__``, say) takes every warning the worker
    raises from then on, and the tests that run after it in the same
    worker fail with "DID NOT WARN". Here the test that left it is
    named instead. (An autouse fixture of this conftest: set up before,
    and torn down after, the fixtures a test asks for.)"""
    from surpyval.utils.warnings import _open_blocks, _restore_open_blocks

    before = _open_blocks()
    yield
    logs, switches = _open_blocks()
    left = len(logs) - len(before[0])
    if _restore_open_blocks(before):
        held = sum(
            len(blocks) - len(before[1].get(switch, []))
            for switch, blocks in switches.items()
        )
        pytest.fail(
            "the test left surpyval warning blocks open in its thread "
            f"({left} collecting, {held} filter switch(es)); every "
            "warning raised after it in this process would go to them "
            "(see surpyval/utils/warnings.py, _open_blocks). They are "
            "closed now.",
            pytrace=False,
        )


def pytest_configure(config):
    for mark, (flag, description, _path) in OPT_IN.items():
        config.addinivalue_line(
            "markers", f"{mark}: {description}; opt in with {flag}"
        )


def pytest_collection_modifyitems(config, items):
    for mark, (flag, description, path) in OPT_IN.items():
        wanted = config.getoption(flag, default=False)
        for item in items:
            location = str(item.fspath).replace("\\", "/")
            # A test outside the path opts in by carrying the mark (the
            # conformance sweeps that run with the calibration studies).
            if path not in location and item.get_closest_marker(mark) is None:
                continue
            item.add_marker(getattr(pytest.mark, mark))
            if not wanted:
                item.add_marker(
                    pytest.mark.skip(reason=f"needs {flag} ({description})")
                )
    _relax_strict_xfails_in_a_smoke_run(items)


def _relax_strict_xfails_in_a_smoke_run(items):
    """A smoke run of the calibration studies (``_montecarlo.py``) makes
    their strict xfails (the known shortfalls) non-strict.

    A shortfall is a full study's finding: at a smoke run's few
    replicates and looser rule it may not show, and a strict xfail that
    passes fails the run. Non-strict, the study still runs, a gross
    failure still fails where the mark names what it ``raises``, and a
    pass is reported as XPASS. Without the switch nothing changes.
    """
    if not items:
        return
    montecarlo = importlib.import_module(_MONTECARLO)
    if not montecarlo.smoke_run():
        return
    for item in items:
        if item.get_closest_marker("calibration") is None:
            continue
        for mark in list(item.iter_markers(name="xfail")):
            if not mark.kwargs.get("strict", False):
                continue
            kwargs = dict(mark.kwargs, strict=False)
            kwargs["reason"] = "smoke run, not strict: " + str(
                kwargs.get("reason", "")
            )
            # first, so pytest reads it before the strict mark
            item.add_marker(pytest.mark.xfail(*mark.args, **kwargs), False)


# The pooled coverage of the calibration studies. ``check_coverage``
# (calibration/_montecarlo.py) keeps the coverages it checks; they go onto
# the test's report here (which pytest-xdist carries back from its
# workers), and the run ends with the mean of each study's cells at each
# level. A study a point or two short in every cell passes every cell's
# check at a few hundred replicates; the mean shows it. A report only:
# nothing here passes or fails a test.
_MONTECARLO = "surpyval.tests.calibration._montecarlo"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    montecarlo = sys.modules.get(_MONTECARLO)
    if montecarlo is not None and montecarlo.POOLED:
        if call.when == "call":
            item.user_properties.append(
                ("pooled_coverage", list(montecarlo.POOLED))
            )
        montecarlo.POOLED.clear()
    yield


def pooled_lines(reports):
    """One line per study and level: the mean coverage of its cells, the
    shortfall from nominal in points, and how many cells are below."""
    lines = []
    for report in reports:
        cells: dict = {}
        for key, value in getattr(report, "user_properties", ()):
            if key != "pooled_coverage":
                continue
            for nominal, coverages in value:
                cells.setdefault(round(nominal, 6), []).extend(coverages)
        for nominal in sorted(cells):
            cov = cells[nominal]
            mean = sum(cov) / len(cov)
            below = sum(c < nominal for c in cov)
            lines.append(
                "{} at {:.4g}: mean {:.4f} over {} cells ({:+.1f} points; "
                "{} below nominal)".format(
                    report.nodeid,
                    nominal,
                    mean,
                    len(cov),
                    100 * (mean - nominal),
                    below,
                )
            )
    return lines


def pytest_terminal_summary(terminalreporter):
    reports = [
        report
        for outcome in ("passed", "failed", "xfailed", "xpassed")
        for report in terminalreporter.stats.get(outcome, ())
        if getattr(report, "when", None) == "call"
    ]
    if any("calibration" in report.keywords for report in reports):
        # (imported here: under xdist the controller imports no study)
        montecarlo = importlib.import_module(_MONTECARLO)
        if montecarlo.smoke_run():
            # A smoke run's lines are not coverage results: say so.
            terminalreporter.section("calibration smoke run")
            terminalreporter.write_line(montecarlo.SMOKE_RULE)
    lines = pooled_lines(sorted(reports, key=lambda r: r.nodeid))
    if lines:
        terminalreporter.section("pooled calibration coverage")
        for line in lines:
            terminalreporter.write_line(line)


@pytest.fixture
def searched_for(monkeypatch):
    """The likelihood-ratio bounds of every model by the searches: a test of
    them, on a model whose bounds are otherwise solved directly
    (``surpyval.univariate._direct_lr``)."""
    from surpyval.univariate import _direct_lr

    monkeypatch.setattr(_direct_lr, "_LEAST_CRIT", float("inf"))
