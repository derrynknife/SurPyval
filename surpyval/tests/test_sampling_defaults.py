"""What the package samples by default: every bootstrap bound and simulated
p-value rests on 1,000 resamples (or 999, where the p-value is then a round
number), and every simulated count on 10,000 histories."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

import surpyval
from surpyval import forecast, forecasting
from surpyval.recurrent import (
    ARA,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
    change_point_test,
)
from surpyval.recurrent.renewal import _ahead_counts
from surpyval.recurrent.renewal._settling import NotResolved
from surpyval.recurrent.simulation import SIMULATED_HISTORIES

ROOT = Path(surpyval.__file__).parent

#: The parameters with a default of their own, and why.
OWN = {
    # The refits of each of its n_sim replicates: n_sim * n_boot in all.
    ("univariate/parametric/parametric.py", "coverage_check"): 200,
    (
        "univariate/regression/parametric_regression_model.py",
        "coverage_check",
    ): 200,
    # A count kept for a warning, 0 where there was no bootstrap.
    ("utils/no_maximum.py", "__init__"): 0,
}


@pytest.fixture(autouse=True)
def _small_diagnostic_bootstraps():
    """The suite's smaller sizes (``conftest``) are not for this module."""


def _sources():
    for path in sorted(ROOT.rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if not name.startswith("tests/"):
            yield name, ast.parse(path.read_text(encoding="utf-8"))


def _defaults(function):
    """The function's parameters which have a default, with it."""
    args = function.args
    named = args.posonlyargs + args.args
    after = named[len(named) - len(args.defaults) :]
    yield from zip(after, args.defaults)
    yield from zip(args.kwonlyargs, args.kw_defaults)


def _is_none_test(node):
    return (
        isinstance(node, ast.Compare)
        and isinstance(node.ops[0], ast.Is)
        and "n_boot" in ast.unparse(node.left)
        and ast.unparse(node.comparators[0]) == "None"
    )


def test_every_bootstrap_makes_a_thousand_resamples_by_default():
    found, wrong = 0, []
    for name, tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg, default in _defaults(node):
                    if arg.arg != "n_boot" or not isinstance(
                        default, ast.Constant
                    ):
                        continue
                    if default.value is None:
                        continue
                    found += 1
                    allowed = OWN.get((name, node.name))
                    if allowed is None:
                        ok = default.value in (999, 1000)
                    else:
                        ok = default.value == allowed
                    if not ok:
                        wrong.append((name, node.name, default.value))
            # n_boot left out as None, and read as a number
            elif isinstance(node, ast.IfExp) and _is_none_test(node.test):
                if isinstance(node.body, ast.Constant):
                    found += 1
                    if node.body.value not in (999, 1000):
                        wrong.append((name, node.lineno, node.body.value))
    assert not wrong
    assert found > 100, found


def test_the_checks_make_a_thousand_resamples_by_default():
    from surpyval.bayes.result import REPLICATES
    from surpyval.diagnostics import aalen_additive, recurrent, univariate

    assert univariate.DEFAULT_N_BOOT == aalen_additive.DEFAULT_N_BOOT == 1000
    assert REPLICATES == 1000
    assert recurrent.N_BOOT == 999
    assert (
        inspect.signature(change_point_test).parameters["n_boot"].default
        == 999
    )


def test_a_simulated_count_averages_ten_thousand_histories():
    model = ARA.from_params([10.0, 2.0], 0.5, m=2)
    asked = model.mcf([10.0, 20.0], items=10_000, random_state=1)
    np.testing.assert_array_equal(
        model.mcf([10.0, 20.0], random_state=1), asked
    )
    assert SIMULATED_HISTORIES == 10_000


FLEET = {"x": [3.0, 9.0, 12.0, 5.0, 12.0, 4.0, 7.0, 12.0]}
FLEET["i"] = [1, 1, 1, 2, 2, 3, 3, 3]
FLEET["c"] = [0, 0, 1, 0, 1, 0, 0, 1]


@pytest.fixture(scope="module")
def fleet():
    return GeneralizedRenewal.fit(**FLEET)


@pytest.fixture
def unsettled(monkeypatch):
    """The calculation of a repair forecast finds no answer, so its counts
    are simulated."""

    def no_answer(*args):
        raise NotResolved

    monkeypatch.setattr(_ahead_counts, "expected_ahead", no_answer)
    monkeypatch.setattr(_ahead_counts, "chances_ahead", no_answer)


@pytest.mark.filterwarnings("ignore:The calculation of the")
def test_a_repair_forecast_simulates_ten_thousand_futures(unsettled):
    """Where its counts cannot be calculated."""
    model = GeneralizedOneRenewal.from_params([10.0, 1.8], 0.1)
    ask = {
        "age": [0.0, 4.0],
        "horizon": [2.0, 5.0],
        "random_state": 1,
        "uncertainty": None,
    }
    left_out = forecast(model, **ask)
    given = forecast(model, **ask, items=10_000)
    assert left_out.simulations == 10_000
    np.testing.assert_array_equal(left_out.variance, given.variance)
    np.testing.assert_array_equal(left_out.upper, given.upper)


def test_a_fleet_simulated_a_few_units_at_a_time(fleet, monkeypatch):
    """The units are independent, so a fleet simulated in groups has the
    same forecast to within the simulation's error, and the expected
    numbers, which are calculated, are the same (at the fitted
    parameters: those drawn from the fit are simulated draw by draw)."""
    ask = {"horizon": [2.0, 5.0], "items": 20_000, "uncertainty": None}
    whole = forecast(fleet, **ask, random_state=1)
    monkeypatch.setattr(forecasting, "_HISTORIES_AT_ONCE", 20_000)
    parts = forecast(fleet, **ask, random_state=1)
    np.testing.assert_array_equal(parts.expected, whole.expected)
    assert not np.array_equal(parts.variance, whole.variance)
    # (the standard error of a variance is about sqrt(2 / items) of it
    # for a near-normal count: 1%, and 1.4% for a difference of two)
    np.testing.assert_allclose(parts.variance, whole.variance, rtol=0.07)
    assert parts.simulations == whole.simulations == 20_000


@pytest.mark.filterwarnings("ignore:The calculation of the")
def test_each_units_average_is_its_own_whatever_the_groups(
    unsettled, monkeypatch
):
    """The averages, reported where the expected numbers are simulated:
    a unit's is the same alone in its group as beside others."""
    model = GeneralizedOneRenewal.from_params([10.0, 1.8], 0.1)
    ask = {
        "age": [0.0, 4.0, 8.0],
        "horizon": [5.0],
        "items": 20_000,
        "uncertainty": None,
    }
    whole = forecast(model, **ask, random_state=1)
    monkeypatch.setattr(forecasting, "_HISTORIES_AT_ONCE", 20_000)
    parts = forecast(model, **ask, random_state=1)
    assert whole.expected_simulated and parts.expected_simulated
    se = np.sqrt(2.0 * whole.variance.max() / 20_000)
    assert np.all(np.abs(parts.per_unit - whole.per_unit) < 4.0 * se)
    np.testing.assert_allclose(parts.per_unit.sum(axis=0), parts.expected)
