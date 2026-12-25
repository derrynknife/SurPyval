"""The calibration studies' smoke run (``calibration/_montecarlo.py``).

The release pull request runs every study as a smoke run, a few
replicates failing only on a grossly wrong result; the full studies run
weekly on ``main`` (the maintainer's decisions of 15 and 18 December
2026, DECISIONS.md). These tests hold the switch to two promises:

- without it, nothing changes: ``smoke_reps(n) == n`` and every check
  passes, fails and prints exactly as the full rule does. For
  ``check_bias``'s ``se / sd`` that rule is the one decided on 16 December
  2026 (#1668): the rms and the sd over the same replicates, those with a
  finite standard error; where every replicate reports one, its lines and
  verdicts are the old ones;
- with it, the checks apply the smoke rule, which is never stricter than
  the full rule at the same replicate count, and say they are smoke.

And a guard: every study file routes its replicate counts through
``smoke_reps``, so that none runs at its full size in the release run.
"""

import ast
import contextlib
import io
import math
import os
import pathlib
import re

import numpy as np
import pytest

from surpyval.tests.calibration import _montecarlo as mc

CALIBRATION = pathlib.Path(mc.__file__).resolve().parent

#: Studies with no replicates: one fit, or one sampler run, checked
#: against a known answer. They run as they are in a smoke run.
NO_REPLICATES = (
    "test_cox_bayes_pymc.py",
    "test_joint_correlation_edge.py",
    "test_joint_spread_at_zero.py",
    "test_joint_tiny_spread.py",
    "test_recovery_copula_nd_censored.py",
    "test_recovery_copula_nd_truncated.py",
)

#: Studies not yet converted to the smoke run: none. A new study routes
#: its replicate counts through ``smoke_reps``; a study listed here that
#: does is a stale entry and fails.
PENDING: tuple[str, ...] = ()

#: The calibration-marked tests outside the studies' folder (the plan's
#: ELSEWHERE): those that run replicates route them through
#: ``smoke_reps``; the others are single fits, run as they are.
ELSEWHERE_REPLICATES = (
    "diagnostics/test_frailty.py",
    "diagnostics/test_univariate.py",
    "recurrent/test_prediction.py",
    "univariate/joint/test_joint_ph.py",
)
ELSEWHERE_NO_REPLICATES = (
    "bayes/test_accuracy.py",
    # (one test each, weekly only: the plan's WEEKLY_ONLY)
    "univariate/joint/test_joint_bounds.py",
    "univariate/joint/test_joint_edge_bounds.py",
    "univariate/joint/test_joint_integration.py",
    "univariate/joint/test_joint_laplace.py",
    "univariate/joint/test_joint_spline.py",
)

#: A name that holds a replicate count.
_REPS_NAME = re.compile(r"(^|_)reps($|_)|replicates", re.IGNORECASE)


@pytest.fixture
def full(monkeypatch):
    monkeypatch.delenv(mc.SMOKE_ENV, raising=False)


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.setenv(mc.SMOKE_ENV, "1")


def _printed(fn, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args, **kwargs)
    return out.getvalue()


# -- the switch --------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "0", "false", "No"])
def test_the_switch_is_off_unless_set(monkeypatch, value):
    monkeypatch.setenv(mc.SMOKE_ENV, value)
    assert not mc.smoke_run()
    assert mc.smoke_reps(1000) == 1000
    assert mc.smoke_reps(1000, smoke=3) == 1000


@pytest.mark.parametrize("full_reps", [1, 7, 20, 200, 6000])
def test_without_the_switch_the_count_is_the_studys(full, full_reps):
    assert not mc.smoke_run()
    assert mc.smoke_reps(full_reps) == full_reps
    assert mc.smoke_reps(full_reps, smoke=4) == full_reps


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_with_the_switch_the_count_is_the_smoke_count(monkeypatch, value):
    monkeypatch.setenv(mc.SMOKE_ENV, value)
    assert mc.smoke_run()
    assert mc.smoke_reps(1000) == mc.SMOKE_REPS == 20
    assert mc.smoke_reps(1000, smoke=4) == 4
    # never more than the full study
    assert mc.smoke_reps(12) == 12
    with pytest.raises(ValueError, match="at least 1"):
        mc.smoke_reps(100, smoke=0)


# -- without the switch, every check is as it was ----------------------------
# The expected lines and verdicts are the rule written out by hand
# (Z_TOL = 3 standard errors at the target, plus slack).


def test_check_rate_without_the_switch(full):
    assert _printed(mc.check_rate, 52, 1000, 0.05, "size") == (
        "size: 0.0520 (target 0.0500, tolerance +/- 0.0307)\n"
    )
    tol = 3 * math.sqrt(0.05 * 0.95 / 1000) + 0.01
    assert mc.check_rate(math.floor(1000 * (0.05 + tol)), 1000, 0.05, "s")
    with pytest.raises(AssertionError, match="size"):
        mc.check_rate(math.ceil(1000 * (0.05 + tol)) + 1, 1000, 0.05, "size")
    # one side only
    assert mc.check_rate(0, 1000, 0.05, "s", side="upper") == 0.0
    with pytest.raises(AssertionError):
        mc.check_rate(0, 1000, 0.05, "s", side="lower")


def test_check_coverage_without_the_switch(full):
    mc.POOLED.clear()
    lower = np.zeros((200, 2))
    upper = np.ones((200, 2))
    upper[:12, 0] = -1.0  # 0.94 in the first column, 1.0 in the second
    lines = _printed(mc.check_coverage, lower, upper, 0.5, 0.95, "cov")
    tol = 3 * math.sqrt(0.95 * 0.05 / 200) + 0.01
    assert lines == (
        "cov [0]: 0.9400 (target 0.9500, tolerance +/- {0:.4f})\n"
        "cov [1]: 1.0000 (target 0.9500, tolerance +/- {0:.4f})\n"
    ).format(tol)
    assert mc.POOLED == [(0.95, [0.94, 1.0])]
    mc.POOLED.clear()
    upper[:40, 0] = -1.0  # 0.80: a fail
    with pytest.raises(AssertionError, match=r"cov \[0\]: 0.8000"):
        mc.check_coverage(lower, upper, 0.5, 0.95, "cov")
    mc.POOLED.clear()


def test_check_bias_without_the_switch(full):
    rng = np.random.default_rng(1)
    est = rng.normal(0.0, 1.0, (400, 1))
    est = (est - est.mean()) / est.std(ddof=1)  # mean 0, sd 1 exactly
    lines = _printed(mc.check_bias, est + 0.3, 0.0, "b", standard_errors=None)
    tol = 3 / math.sqrt(400) + 0.2
    assert lines == (
        "b standardised bias [0]: 0.3000 (target 0.0000, "
        "tolerance +/- {:.4f})\n".format(tol)
    )
    with pytest.raises(AssertionError, match="standardised bias"):
        mc.check_bias(est + 0.4, 0.0, "b")
    se = np.full_like(est, 1.3)
    with pytest.raises(AssertionError, match="se / sd"):
        mc.check_bias(est, 0.0, "b", standard_errors=se)
    # the rule of 16 December 2026 (#1668), not the one before it: a
    # replicate with an estimate and no standard error is left out of the
    # rms and the sd alike, and counted. Before, a runaway estimate whose
    # error was nan entered the sd alone and the ratio fell to about 0.
    se = np.ones_like(est)
    runaway = np.vstack([est, [[1e4]]])
    se = np.vstack([se, [[np.nan]]])
    lines = _printed(
        mc.check_bias, runaway, 0.0, "b", slack=1e9, standard_errors=se
    ).splitlines()
    assert lines[1:] == [
        "b se / sd [0]: 1.0000 (target 1.0000, tolerance +/- {:.4f})".format(
            3 / math.sqrt(2 * 400) + 0.1
        ),
        "b se / sd [0]: 1 of 401 replicates with no standard error, "
        "left out of the rms and the sd",
    ]
    est[:5] = np.nan
    with pytest.raises(AssertionError, match="5 of 400 fits failed"):
        mc.check_bias(est, 0.0, "b")


# -- with the switch, the smoke rule -----------------------------------------


def test_the_smoke_tolerance():
    # 0.15, or 5 standard errors at the target, plus the slack
    assert mc.smoke_tolerance(0.5, 10_000) == 0.15
    assert mc.smoke_tolerance(0.95, 20) == pytest.approx(
        5 * math.sqrt(0.95 * 0.05 / 20)
    )
    assert mc.smoke_tolerance(0.95, 20, 0.02) == pytest.approx(
        5 * math.sqrt(0.95 * 0.05 / 20) + 0.02
    )


@pytest.mark.parametrize("reps", [2, 4, 10, 20, 60, 200, 1000])
@pytest.mark.parametrize("target", [0.05, 0.5, 0.9, 0.95, 0.99])
def test_the_smoke_rule_is_never_stricter_than_the_full_rule(reps, target):
    full_tol = mc.Z_TOL * mc.rate_se(target, reps) + 0.01
    assert mc.smoke_tolerance(target, reps, 0.01) >= full_tol


def test_check_rate_with_the_switch(smoke):
    # 20 replicates of a 5% test: fails above 0.05 + 0.2437 + 0.01
    line = _printed(mc.check_rate, 6, 20, 0.05, "size")
    assert line == (
        "SMOKE size: 0.3000 (target 0.0500, smoke tolerance +/- 0.2537)\n"
    )
    with pytest.raises(AssertionError, match="SMOKE size"):
        mc.check_rate(7, 20, 0.05, "size")
    # a lower bound of 0.98 at four replicates: one in four may miss
    mc.check_rate(3, 4, 0.98, "verified", slack=0.0, side="lower")
    with pytest.raises(AssertionError):
        mc.check_rate(2, 4, 0.98, "verified", slack=0.0, side="lower")


def test_check_coverage_with_the_switch(smoke):
    mc.POOLED.clear()
    lower = np.zeros((20, 3))
    upper = np.ones((20, 3))
    upper[:5, 0] = -1.0  # 0.75: small-sample noise, passes
    upper[:6, 1] = -1.0  # 0.70: passes (0.95 - 0.2437 - 0.01 = 0.696)
    lines = _printed(mc.check_coverage, lower, upper, 0.5, 0.95, "cov")
    assert lines.splitlines()[0] == (
        "SMOKE cov [0]: 0.7500 (target 0.9500, smoke tolerance +/- 0.2537)"
    )
    assert mc.POOLED == []  # a smoke run's coverages are not pooled
    upper[:14, 2] = -1.0  # 0.30: a bug
    with pytest.raises(AssertionError, match=r"SMOKE cov \[2\]: 0.3000"):
        mc.check_coverage(lower, upper, 0.5, 0.95, "cov")


def test_check_bias_with_the_switch(smoke):
    rng = np.random.default_rng(2)
    est = rng.normal(0.0, 1.0, (20, 1))
    est = (est - est.mean()) / est.std(ddof=1)
    # at 20 replicates the smoke band is max(1, 4.9 / sqrt(20)) + 0.2 =
    # 1.30 standard deviations (the full rule's, 3 / sqrt(20) + 0.2 =
    # 0.87): 1.2 passes, 1.5 fails
    lines = _printed(mc.check_bias, est + 1.2, 0.0, "b")
    assert lines.startswith("SMOKE b standardised bias [0]: 1.2000")
    with pytest.raises(AssertionError, match="SMOKE b standardised bias"):
        mc.check_bias(est + 1.5, 0.0, "b")
    # standard errors: 30% out passes, a factor of 3 fails
    mc.check_bias(est, 0.0, "b", standard_errors=np.full_like(est, 1.3))
    with pytest.raises(AssertionError, match="SMOKE b se / sd"):
        mc.check_bias(est, 0.0, "b", standard_errors=np.full_like(est, 3.0))
    # fits that failed: up to half
    est[:10] = np.nan
    mc.check_bias(est, 0.0, "b")
    est[10] = np.nan
    with pytest.raises(AssertionError, match="11 of 20 fits failed"):
        mc.check_bias(est, 0.0, "b")


def test_the_smoke_mean_tolerance():
    from scipy import stats

    # at least SMOKE_Z standard errors; the t quantile at few replicates
    assert mc.smoke_mean_tolerance(1.0, 10_000) == pytest.approx(mc.SMOKE_Z)
    t3 = stats.t.ppf(1 - mc.SMOKE_TAIL / 2, 3)
    assert mc.smoke_mean_tolerance(0.1, 4, 0.02) == pytest.approx(
        t3 * 0.1 + 0.02
    )
    se = np.array([0.1, 0.2])
    tol = mc.smoke_mean_tolerance(se, 20, 0.01)
    assert tol.shape == (2,)
    # never narrower than the full rule's
    assert np.all(tol >= mc.Z_TOL * se + 0.01)
    with pytest.raises(ValueError, match="2 replicates"):
        mc.smoke_mean_tolerance(0.1, 1)


@pytest.mark.parametrize("reps", [4, 20, 200])
def test_the_smoke_variance_band(reps):
    from scipy import stats

    low, high = mc.smoke_variance_band(reps)
    k = reps - 1
    assert low <= min(0.25, stats.chi2.ppf(mc.SMOKE_TAIL / 2, k) / k) + 1e-12
    assert high >= max(4.0, stats.chi2.ppf(1 - mc.SMOKE_TAIL / 2, k) / k)
    assert low <= 0.25 and high >= 4.0


def test_check_variance_ratio():
    assert "smoke band" in _printed(mc.check_variance_ratio, 1.3, 20, "v")
    mc.check_variance_ratio(0.3, 20, "v")
    with pytest.raises(AssertionError, match="SMOKE v"):
        mc.check_variance_ratio(10.0, 20, "v")
    with pytest.raises(AssertionError):
        mc.check_variance_ratio(0.01, 20, "v")  # a variance that is an se


def test_the_worker_cap(monkeypatch):
    monkeypatch.delenv(mc.WORKERS_ENV, raising=False)
    with mc.process_pool(3) as pool:
        assert pool._max_workers == 3
    monkeypatch.setenv(mc.WORKERS_ENV, "2")
    with mc.process_pool(3) as pool:
        assert pool._max_workers == 2
    with mc.process_pool(1) as pool:
        assert pool._max_workers == 1
    with mc.process_pool() as pool:
        assert pool._max_workers == min(2, os.cpu_count() or 1)
    monkeypatch.setenv(mc.WORKERS_ENV, "0")
    with pytest.raises(ValueError, match="at least 1"):
        mc.process_pool(3)


def test_the_smoke_rule_is_printed():
    assert "SMOKE RUN" in mc.SMOKE_RULE
    assert mc.SMOKE_ENV in mc.SMOKE_RULE
    assert "not" in mc.SMOKE_RULE and "coverage results" in mc.SMOKE_RULE
    assert "mean curve" in mc.SMOKE_RULE
    assert "variance ratio" in mc.SMOKE_RULE


# -- the guard ---------------------------------------------------------------


def _studies():
    return sorted(p.name for p in CALIBRATION.glob("test_*.py"))


def _calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = getattr(func, "id", None) or getattr(func, "attr", None)
            if called == name:
                yield node


def _bare_counts(tree):
    """Replicate counts written as bare integers: a name like ``REPS``
    or a keyword ``reps=`` bound to an integer literal (or a dict of
    them), not to ``smoke_reps(...)``."""

    def literal(value):
        if isinstance(value, ast.Constant) and type(value.value) is int:
            return True
        if isinstance(value, ast.Dict):
            return any(literal(v) for v in value.values)
        return False

    found = []
    for node in ast.walk(tree):
        pairs = []
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            for target in targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, node.value))
                elif isinstance(target, ast.Tuple) and isinstance(
                    node.value, ast.Tuple
                ):
                    for t, v in zip(target.elts, node.value.elts):
                        if isinstance(t, ast.Name):
                            pairs.append((t.id, v))
        elif isinstance(node, ast.Call):
            pairs.extend((k.arg, k.value) for k in node.keywords if k.arg)
        for name, value in pairs:
            if (
                value is not None
                and _REPS_NAME.search(name)
                and literal(value)
            ):
                found.append(f"{name} (line {node.lineno})")
    return found


def test_the_marked_tests_elsewhere_route_their_replicates():
    tests = CALIBRATION.parent
    marked = sorted(
        p.relative_to(tests).as_posix()
        for p in tests.rglob("test_*.py")
        if re.search(r"^\s*@pytest\.mark\.calibration", p.read_text(), re.M)
        and not p.is_relative_to(CALIBRATION)
        and not p.is_relative_to(tests / "conformance")
    )
    assert marked == sorted(ELSEWHERE_REPLICATES + ELSEWHERE_NO_REPLICATES)
    for name in ELSEWHERE_REPLICATES:
        tree = ast.parse((tests / name).read_text())
        assert any(_calls(tree, "smoke_reps")), name


def test_the_lists_name_real_studies():
    studies = set(_studies())
    assert not (set(PENDING) | set(NO_REPLICATES)) - studies
    assert not set(PENDING) & set(NO_REPLICATES)
    assert len(set(PENDING)) == len(PENDING)


@pytest.mark.parametrize("name", _studies())
def test_every_study_routes_its_replicates_through_smoke_reps(name):
    if name in NO_REPLICATES:
        return
    tree = ast.parse((CALIBRATION / name).read_text())
    converted = any(_calls(tree, "smoke_reps"))
    if name in PENDING:
        assert not converted, f"{name} calls smoke_reps: take it off PENDING"
        return
    assert converted, (
        f"{name} does not call smoke_reps: pass each replicate count "
        "through it (_montecarlo.py, 'The smoke run')"
    )
    bare = _bare_counts(tree)
    assert not bare, f"{name}: replicate counts not through smoke_reps: {bare}"


# -- known shortfalls --------------------------------------------------------


class _Item:
    """Enough of a pytest item for the conftest's xfail relaxing."""

    def __init__(self, *marks):
        self.marks = list(marks)

    def get_closest_marker(self, name):
        return next((m for m in self.marks if m.name == name), None)

    def iter_markers(self, name):
        return (m for m in self.marks if m.name == name)

    def add_marker(self, marker, append=True):
        mark = getattr(marker, "mark", marker)
        self.marks.insert(len(self.marks) if append else 0, mark)


def _marks(*marks):
    return [m.mark for m in marks]


@pytest.mark.parametrize("switch", [False, True])
def test_a_smoke_run_makes_known_shortfalls_non_strict(monkeypatch, switch):
    from surpyval.tests import conftest

    if switch:
        monkeypatch.setenv(mc.SMOKE_ENV, "1")
    else:
        monkeypatch.delenv(mc.SMOKE_ENV, raising=False)
    strict = pytest.mark.xfail(strict=True, raises=KeyError, reason="short")
    study = _Item(*_marks(pytest.mark.calibration, strict))
    other = _Item(*_marks(strict))  # not a calibration test
    conftest._relax_strict_xfails_in_a_smoke_run([study, other])
    assert other.marks == _marks(strict)
    first = next(study.iter_markers("xfail"))
    if not switch:
        assert study.marks == _marks(pytest.mark.calibration, strict)
        return
    assert first.kwargs == {
        "strict": False,
        "raises": KeyError,
        "reason": "smoke run, not strict: short",
    }


def _line_rows(misses, reps=1000):
    """``[truth, lower, upper]`` of one label, ``misses`` of them missing."""
    rows = np.tile([0.0, -1.0, 1.0], (reps, 1, 1))
    rows[:misses, 0, 1] = 0.5
    return rows


def test_a_recorded_line_is_excused_alone_and_strictly(full):
    """``check_lines``: a line recorded as a miss is an expected failure
    while it misses as recorded; it fails once it passes or falls further,
    and it excuses no other line. (At 1000 replicates the rule is 0.95 +-
    0.031.)"""
    from surpyval.tests.calibration._functions import check_lines

    recorded = {"a": (0.90, "why it misses")}
    check_lines(_line_rows(50), ["a"], 0.95)
    with pytest.raises(AssertionError, match="a .*0.9000"):
        check_lines(_line_rows(100), ["a"], 0.95)
    with pytest.raises(pytest.xfail.Exception, match="why it misses"):
        check_lines(_line_rows(100), ["a"], 0.95, recorded)
    with pytest.raises(AssertionError, match="now passes"):
        check_lines(_line_rows(50), ["a"], 0.95, recorded)
    with pytest.raises(AssertionError, match="recorded: 0.9000"):
        check_lines(_line_rows(110), ["a"], 0.95, recorded)
    two = np.concatenate([_line_rows(100), _line_rows(100)], axis=1)
    with pytest.raises(AssertionError, match="b .*0.9000"):
        check_lines(two, ["a", "b"], 0.95, recorded)


def test_a_smoke_run_compares_no_record(smoke):
    from surpyval.tests.calibration._functions import check_lines

    check_lines(_line_rows(0, 20), ["a"], 0.95, {"a": (0.90, "why")})
