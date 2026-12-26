"""A regression with a Gompertz baseline says the same of ages in hours and
in years (#2373): its shape is a rate of age, searched in the ages' unit."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisksRegression,
)
from surpyval.utils.covariates import in_age_units

UNITS = (100.0, 1e3, 1e4, 1e5)

_rng = np.random.default_rng([9072, 0])
_u = _rng.gamma(2, 0.5, 20)
GROUPS = np.repeat(np.arange(20), 3)
#: The ages of the issue, from 0.49 to 41.2
X = np.log1p(0.1 * _rng.exponential(1, 60) / (_u[GROUPS] * 0.05)) / 0.1
Z = np.tile([0.0, 1.0, 2.0], 20).reshape(-1, 1)
C = (np.arange(60) % 5 == 0).astype(int)
ENTRY = np.where(np.arange(60) % 4 == 0, 0.4 * X, 0.0)
CAUSE = np.where(np.arange(60) % 2, "a", "b")


def assert_same(one, other, unit, events, theta=True):
    """The model of the ages times ``unit`` is ``one``'s: the parameters, the
    covariance, the label and the likelihood."""
    assert other.maximum == one.maximum == "not proven"
    gone = events * np.log(unit)
    assert other._neg_ll - gone == pytest.approx(one._neg_ll, abs=1e-7)
    if not theta:
        return
    assert other.theta == pytest.approx(one.theta, rel=1e-4)
    scale = np.r_[unit, unit, np.ones(len(one.beta) + 1)]
    se, scaled = (
        np.sqrt(np.diag(m._covariance)) * k
        for m, k in ((one, 1.0), (other, scale))
    )
    np.testing.assert_allclose(
        other.dist_params * unit, one.dist_params, atol=1e-3 * se[0]
    )
    np.testing.assert_allclose(other.beta, one.beta, atol=1e-3)
    np.testing.assert_allclose(scaled, se, rtol=1e-3)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize(
    "family", ["gamma", "lognormal", "inverse_gaussian", "positive_stable"]
)
def test_a_frailty_fit(family, unit):
    fitter = sp.Frailty(sp.Gompertz, family=family)
    one, other = (fitter.fit(X * k, groups=GROUPS) for k in (1.0, unit))
    assert_same(one, other, unit, 60)


@pytest.mark.parametrize("unit", UNITS)
def test_a_frailty_fit_with_late_entry_and_a_covariate(unit):
    fitter = sp.Frailty(sp.Gompertz)
    one, other = (
        fitter.fit(X * k, Z=Z, c=C, groups=GROUPS, tl=ENTRY * k)
        for k in (1.0, unit)
    )
    assert_same(one, other, unit, np.sum(C == 0))


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_a_regression(kind, unit):
    fitter = getattr(sp, kind)(sp.Gompertz)
    one, other = (fitter.fit(X * k, Z, c=C) for k in (1.0, unit))
    assert_same(one, other, unit, np.sum(C == 0), theta=False)


@pytest.mark.parametrize("unit", UNITS)
def test_a_covariate_that_changes_with_age(unit):
    def fit(k):
        x = X * k
        return sp.AFT(sp.Gompertz).fit_tvc(
            np.repeat(np.arange(60), 2),
            np.column_stack([0.0 * x, x / 2]).ravel(),
            np.column_stack([x / 2, x]).ravel(),
            np.column_stack([np.ones(60, dtype=int), C]).ravel(),
            np.column_stack([Z[:, 0], Z[:, 0] + np.arange(60) % 2]).ravel(),
        )

    one, other = fit(1.0), fit(unit)
    assert_same(one, other, unit, np.sum(C == 0), theta=False)


@pytest.mark.parametrize("unit", UNITS)
def test_causes_found_at_inspections(unit):
    """(An interval's chance has no unit.)"""
    low = np.floor(X / X.max() * 10)
    seen = np.column_stack([low, low + 1]) * X.max() / 10

    def fit(k):
        return ParametricCompetingRisksRegression.fit(
            seen * k, Z, CAUSE, c=np.full(60, 2), model=sp.PH(sp.Gompertz)
        )

    one, other = fit(1.0), fit(unit)
    assert other.maximum == one.maximum == "not proven"
    assert other.neg_ll() == pytest.approx(one.neg_ll(), abs=1e-6)


@pytest.mark.parametrize(
    "ages, unit",
    [
        # lives of 60 to 100 years in days
        (np.linspace(60, 100, 50) * 365.25, 1 / 36525),
        # one long after the others, one long before them
        (np.r_[np.linspace(1, 40, 50), 900.0], 1 / 900),
        (np.r_[5.0, np.linspace(300, 315, 49)], 1.0),
        # far from 0, where a shape is of the size of 1 over their range
        (np.linspace(300, 315, 50), 1.0),
        (np.r_[0.0, 0.0, np.linspace(300, 315, 50)], 1.0),
        (np.full(5, 7000.0), 1.0),
        # of ordinary size
        (np.linspace(1, 100, 50), 1.0),
        (np.r_[np.linspace(0.1, 0.5, 5), np.inf], 2.0),
    ],
)
def test_the_unit_of_the_shape(ages, unit):
    floor = in_age_units(np.ones(3), sp.Gompertz, range(3), ages)
    np.testing.assert_allclose(floor, [unit, 1.0, 1.0])


@pytest.mark.parametrize("unit", [1.0, 7.0, 1e3])
def test_a_regression_on_right_truncated_data(unit):
    """In the ages' unit the search came to a limit 2.4 below this, and said
    that there was no maximum."""
    x = np.array([1.4, 6.4, 12.3, 41.1, 11.0, 31.6, 3.7, 2.9])
    end = np.array([55.8, 42.8, 20.3, 59.2, 19.8, 38.3, 41.5, 43.1])
    z = np.array([-1.09, 0.89, 0.43, 1.65, -0.07, -0.4, 1.01, -0.76])
    model = sp.AFT(sp.Gompertz).fit(x * unit, z[:, None], tr=end * unit)
    assert model.maximum == "not proven"
    level = -model._neg_ll + 8 * np.log(unit)
    assert level == pytest.approx(-22.8124, abs=1e-3)
