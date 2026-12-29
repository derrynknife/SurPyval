"""The door for a family's own way to a likelihood-ratio bound
(``surpyval/_likelihood_ratio/own_way.py``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.own_way import End
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

#: The covariance: the edge is an ellipse, whose ends are known
COV = np.array([[2.0, 0.6], [0.6, 0.5]])
A = np.array([1.0, -2.0])


def region(own):
    """A region whose family has the own way ``own(row, crit, way)``, ``row``
    what is bounded."""
    H = np.linalg.inv(COV)

    class Family(LikelihoodRegion):
        def _lr_own_end(self, psi, free, crit, way):
            asked.append(way)
            return own(A if callable(psi) else np.eye(2)[psi], crit, way)

    asked = []
    out = Family(
        lambda t: 0.5 * t @ H @ t,
        np.zeros(2),
        ["a", "b"],
        [(None, None)] * 2,
        set(),
        COV,
    )
    out.asked = asked
    return out


def right(row, crit, way, short_by=1e-12):
    theta = way * np.sqrt(crit / (row @ COV @ row)) * COV @ row
    return End(float(row @ theta), theta, short_by)


def bounds(searches, what):
    psi = what if isinstance(what, str) else (lambda t: float(A @ t))
    return profile_bounds(searches, psi, 0.05, "two-sided")


@pytest.fixture
def no_searches(monkeypatch):
    def refuse(*args, **more):
        raise AssertionError("searched for")

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_param_side", refuse)
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_region", refuse)


@pytest.mark.parametrize("what", ["a", "b", None])
def test_an_end_that_holds_is_the_bound(what, no_searches):
    searches = region(right)
    row = {"a": [1, 0], "b": [0, 1], None: A}[what]
    end = np.sqrt(3.841458820694124 * np.dot(row, COV @ row))
    np.testing.assert_allclose(bounds(searches, what), [-end, end], rtol=1e-12)
    assert searches.asked == [-1.0, 1.0]


def _inside(row, crit, way):
    return right(row, 0.99 * crit, way)


def _elsewhere(row, crit, way):
    """On the edge, and not where the function is greatest."""
    end = right(row, crit, way).theta
    beside = end + 0.05 * np.array([1.0, 1.0])
    beside *= np.sqrt(crit / (beside @ np.linalg.inv(COV) @ beside))
    return End(float(row @ beside), beside, 0.1)


def _another_value(row, crit, way):
    end = right(row, crit, way)
    return end._replace(value=1.001 * end.value)


def _too_unsure(row, crit, way):
    return right(row, crit, way, 0.01)


def _the_wrong_side(row, crit, way):
    return right(row, crit, -way)


def _no_number(row, crit, way):
    return End(np.nan, np.full(2, np.nan), 0.0)


def _an_allowance_that_is_no_number(row, crit, way):
    return right(row, crit, way, np.nan)


WRONG = [
    _an_allowance_that_is_no_number,
    _inside,
    _elsewhere,
    _another_value,
    _too_unsure,
    _the_wrong_side,
    _no_number,
    lambda *_: None,
]


@pytest.mark.parametrize("what", ["a", None])
@pytest.mark.parametrize("own", WRONG)
def test_any_other_is_searched_for_as_if_not_asked(own, what, monkeypatch):
    """To the last bit."""
    found = bounds(region(own), what)
    plain = region(own)
    monkeypatch.setattr(type(plain), "_lr_own_end", None)
    np.testing.assert_array_equal(found, bounds(plain, what))


def off_the_top(by):
    """The region with its top beside the fit, and an own way that knows
    nothing of it."""

    class Family(LikelihoodRegion):
        def _lr_own_end(self, psi, free, crit, way):
            asked.append(way)
            theta = way * np.sqrt(crit / 2) * np.array([1.0, -1.0])
            theta = theta + [by, 0]
            return End(float(theta[0] - theta[1]), theta, 0.0)

    asked = []
    out = Family(
        lambda t: 0.5 * ((t[0] - by) ** 2 + t[1] ** 2),
        np.zeros(2),
        ["a", "b"],
        [(None, None)] * 2,
        set(),
        np.eye(2),
    )
    out.asked = asked
    return out


def _heard(ask):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(ask(), dtype=float)
    return out, [str(w.message) for w in caught]


def test_a_fit_that_is_not_at_the_top_is_the_searches(monkeypatch):
    """With what they say of it: the family is not asked."""

    def ask(searches):
        return _heard(
            lambda: profile_bounds(
                searches, lambda t: float(t[0] - t[1]), 0.05, "two-sided"
            )
        )

    searches = off_the_top(0.05)
    found, said = ask(searches)
    assert searches.asked == []
    at_top = off_the_top(0.0)
    ask(at_top)
    assert at_top.asked == [-1.0, 1.0]
    plain = off_the_top(0.05)
    monkeypatch.setattr(type(plain), "_lr_own_end", None)
    before, warned = ask(plain)
    np.testing.assert_array_equal(found, before)
    assert said == warned and "could not be found" in said[0]


def test_a_fit_short_of_the_top_is_told_by_the_slope_alone():
    """At 0.003 standard errors nothing that is looked at is higher than the
    fit by more than rounding, and an end would be off by more than is
    allowed. At 0.0005 it is not."""
    for by, asked in ((0.003, []), (0.0005, [-1.0, 1.0])):
        searches = off_the_top(by)
        assert searches._lr_reference_deviance() == 0
        profile_bounds(
            searches, lambda t: float(t[0] - t[1]), 0.05, "two-sided"
        )
        assert searches.asked == asked


def test_a_fit_below_the_reference_is_the_searches():
    """Another peak, or a limit, that is better: the fit is at a top of its
    own, and the critical value is measured from the other."""
    searches = region(right)
    best = searches._lr_reference_nll()
    type(searches)._lr_reference_nll = lambda self: best - 0.01
    assert searches._lr_reference_deviance() == pytest.approx(0.02)
    bounds(searches, "a")
    assert searches.asked == []


@pytest.mark.parametrize("state", ["local maximum", "unverified"])
def test_a_fit_that_says_so_itself_is_the_searches(state):
    searches = region(right)
    searches.fitted = type("Fit", (), {"maximum": state})()
    bounds(searches, "a")
    assert searches.asked == []


def test_one_side_of_its_own_and_the_other_searched_for():
    searches = region(lambda r, c, way: right(r, c, way) if way > 0 else None)
    for what in ("a", None):
        low, high = bounds(searches, what)
        assert low == pytest.approx(-high, rel=1e-7)


def test_a_distribution_is_asked_of_its_models(monkeypatch):
    """Every kind of bound comes by the door, and what is declined is the
    searches', with their warnings."""
    x = [3.2, 4.1, 5.5, 6.3, 7.7, 8.1, 9.6, 12.4, 13.0, 15.9]
    asks = {
        "alpha": lambda m: m.param_cb("alpha", method="lr"),
        "sf": lambda m: m.cb([6.0], on="sf", method="lr"),
        "qf": lambda m: m.quantile_cb([0.2], method="lr"),
        "mean": lambda m: m.mean_cb(method="lr"),
    }

    def heard(ask):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = np.asarray(ask(sp.Gamma.fit(x)))
        return out, [str(w.message) for w in caught]

    before = {name: heard(ask) for name, ask in asks.items()}
    asked = []

    def own(searches, psi, free, crit, way):
        asked.append((callable(psi), way))
        return None

    monkeypatch.setattr(
        type(sp.Gamma), "_lr_own_end", staticmethod(own), False
    )
    for name, ask in asks.items():
        asked.clear()
        out, said = heard(ask)
        np.testing.assert_array_equal(out, before[name][0])
        assert said == before[name][1]
        assert asked == [(name != "alpha", -1.0), (name != "alpha", 1.0)]
