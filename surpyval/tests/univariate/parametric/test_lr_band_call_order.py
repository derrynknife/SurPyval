"""A likelihood-ratio band does not depend on what was asked before it.

Each bound of a band is the extreme of the function over the region at
its level, searched from that level's own points (the parameters' walks,
the traced boundary, the estimate), never from another query's answer.
So the same band is the same to the bit computed first on a fresh fit,
point by point on fresh fits, in reverse order, after one side alone, or
after other ``cb`` and ``param_cb`` calls on the same fit; and each side
of a two-sided band is the one-sided band at half its level, the other
side asked for or not.
"""

import functools
import warnings

import numpy as np
import pytest

from surpyval.tests._helpers import lift_weibull_ah_lr_gap
from surpyval.tests.conformance.registry import CASE_BY_NAME

#: (case, level): two-parameter families, whose bands start from the
#: traced boundary; an offset family; a regression; and ExpoWeibull,
#: whose region runs off to its limits.
CASES = [
    ("Weibull", 0.05),
    ("Weibull", 1e-10),
    ("LogNormal", 1e-10),
    ("LogNormal[offset]", 0.05),
    ("WeibullPH", 0.05),
    ("WeibullPH", 1e-10),
    ("ExpoWeibull", 0.05),
    pytest.param("ExpoWeibull", 1e-10, marks=pytest.mark.slow),
]

#: The cases that are here for the searches (``surpyval._likelihood_ratio``),
#: and so are kept in them where their bounds are solved directly
#: (``surpyval.univariate._direct_lr``), by the fixture ``searched_for``. The
#: other cases are as a user has them: solved directly, whatever was asked.
SEARCHED = ("ExpoWeibull", "LogNormal[offset]")


@pytest.fixture(autouse=True)
def _in_the_searches(request):
    asked = getattr(request.node, "callspec", None)
    if asked is not None and asked.params.get("name") in SEARCHED:
        request.getfixturevalue("searched_for")


def _fit(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _band(model, x, Z, alpha, bound="two-sided", on="sf"):
    args = (x,) if Z is None else (x, Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(
            model.cb(*args, method="lr", alpha_ci=alpha, on=on, bound=bound),
            float,
        )


each_case = pytest.mark.parametrize("name, alpha", CASES)


def _asked(name):
    """The case, its five times and a function that gives their rows."""
    case = CASE_BY_NAME[name]
    data = case.data()
    x = np.quantile(data["x"], [0.1, 0.3, 0.5, 0.7, 0.9])
    Z = data.get("Z")
    Z = None if Z is None else np.repeat(Z[:1], x.size, axis=0)

    def rows(i=slice(None)):
        return None if Z is None else Z[i]

    return case, x, rows


@functools.lru_cache(maxsize=None)
def _first(name, alpha):
    """The band computed first on a fresh fit, which each test below asks
    for again. (Each asks one thing: with all of them in one test,
    ExpoWeibull at 1e-10 took up to 39 minutes on a runner, where a test
    is stopped after 40.)"""
    case, x, rows = _asked(name)
    return _band(_fit(case), x, rows(), alpha)


@each_case
def test_a_band_is_its_points_each_alone_on_a_fresh_fit(name, alpha):
    case, x, rows = _asked(name)
    alone = np.vstack(
        [
            _band(_fit(case), x[i : i + 1], rows(slice(i, i + 1)), alpha)
            for i in range(x.size)
        ]
    )
    np.testing.assert_array_equal(alone, _first(name, alpha))


@each_case
def test_a_band_is_the_same_in_reverse_order(name, alpha):
    case, x, rows = _asked(name)
    back = _band(_fit(case), x[::-1], rows(slice(None, None, -1)), alpha)
    np.testing.assert_array_equal(back[::-1], _first(name, alpha))


@each_case
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_a_band_is_the_same_after_one_side_alone(name, alpha, side):
    # the side at the two-sided band's level (alpha / 2), so that the
    # band's search has that side cached and searches the other by itself
    case, x, rows = _asked(name)
    first = _first(name, alpha)
    model = _fit(case)
    alone = _band(model, x, rows(), alpha / 2, bound=side)
    k = ["lower", "upper"].index(side)
    np.testing.assert_array_equal(alone, first[:, k])
    np.testing.assert_array_equal(_band(model, x, rows(), alpha), first)


@each_case
def test_a_band_is_the_same_after_other_calls(name, alpha):
    # on the same fit: every parameter's interval at this level and
    # another, and bands at other times and levels
    case, x, rows = _asked(name)
    model = _fit(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name_ in (
            model.param_names
            if hasattr(model, "param_names")
            else model.parameter_names
        ):
            model.param_cb(name_, method="lr", alpha_ci=alpha)
            model.param_cb(name_, method="lr", alpha_ci=0.2)
    _band(model, x[::2], rows(slice(None, None, 2)), alpha)
    _band(model, x[1:] * 1.01, rows(slice(1, None)), alpha)
    _band(model, x, rows(), 0.2)
    np.testing.assert_array_equal(
        _band(model, x, rows(), alpha), _first(name, alpha)
    )


def _each_alone(fresh, x, Z, alpha, first):
    for i in range(x.size):
        one = slice(i, i + 1)
        alone = _band(fresh(), x[one], Z[one], alpha)
        np.testing.assert_array_equal(alone[0], first[i])


def _in_reverse(fresh, x, Z, alpha, first):
    back = _band(fresh(), x[::-1], Z[::-1], alpha)
    np.testing.assert_array_equal(back[::-1], first)


def _after_one_side(fresh, x, Z, alpha, first):
    for k, side in enumerate(("lower", "upper")):
        model = fresh()
        alone = _band(model, x, Z, alpha / 2, bound=side)
        np.testing.assert_array_equal(alone, first[:, k])
        np.testing.assert_array_equal(_band(model, x, Z, alpha), first)


def _after_other_calls(fresh, x, Z, alpha, first):
    model = fresh()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.param_cb("beta", method="lr", alpha_ci=alpha)
    _band(model, x[:1], Z[:1], alpha)
    _band(model, x * 1.01, Z, alpha)
    _band(model, x, Z, 0.2)
    # (and these times with each other's covariates)
    _band(model, x, Z[::-1], alpha)
    np.testing.assert_array_equal(_band(model, x, Z, alpha), first)


@pytest.mark.parametrize(
    "question", [_each_alone, _in_reverse, _after_one_side, _after_other_calls]
)
def test_a_searched_regressions_band_does_not_depend_on_the_calls(
    question, searched_for
):
    """The four questions above of a regression whose band is searched for
    (the WeibullPH cases are solved directly), at two of its times."""
    case, x, _ = _asked("WeibullPH")
    x, Z = x[[1, 3]], case.data()["Z"][:2]
    first = _band(_fit(case), x, Z, 0.05)
    question(lambda: _fit(case), x, Z, 0.05, first)


#: A LogNormalAH's 1e-10 upper bound on hf (and df) at x = 13.8103 (the
#: 0.9 quantile of the data), Z = [0, 2]. Searched with the lower side, it
#: was 2.1602 (a point of the region the lower side's search evaluated);
#: searched alone, 1.2109. The profile of hf continued from the estimate
#: (each step from the last; closed-form lognormal hazard, ``c1`` solved
#: for, Nelder-Mead over the rest) first crosses the critical value at
#: 1.2108671225; 2.1602 is on another branch of the region, with ``sigma``
#: near 0.05, reached only beyond that crossing (D less crit -18.2 there),
#: which runs to the unbounded ridge of #1790. The bound is the first
#: crossing.
AH_X = 13.8103
AH_Z = [[0.0, 2.0]]
AH_HF_UPPER = 1.2108671225


@pytest.mark.parametrize("on", ["hf", "df"])
def test_a_side_is_the_same_whether_the_other_was_searched(on, monkeypatch):
    # (LogNormalAH refuses method='lr', a documented gap; the engine's own
    # band is what is checked here)
    lift_weibull_ah_lr_gap(monkeypatch)
    case = CASE_BY_NAME["LogNormalAH"]
    x, Z = np.array([AH_X]), np.array(AH_Z)
    two = _band(_fit(case), x, Z, 1e-10, on=on)
    for k, side in enumerate(("lower", "upper")):
        # (the side alone on a fresh fit, and the band after it on that fit)
        model = _fit(case)
        alone = _band(model, x, Z, 5e-11, bound=side, on=on)
        np.testing.assert_array_equal(alone, two[:, k])
        np.testing.assert_array_equal(_band(model, x, Z, 1e-10, on=on), two)
    if on == "hf":
        assert two[0, 1] == pytest.approx(AH_HF_UPPER, rel=1e-8)
