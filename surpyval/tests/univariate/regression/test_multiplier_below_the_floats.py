"""Failures whose hazard is below the smallest normal float, 2.2e-308,
because ``exp(beta'Z)`` is so small and not the baseline's. The log of such a
product has lost its digits: a likelihood was up to 0.69 too high for each
such failure, or minus infinity."""

import warnings

import autograd
import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.regression.frailty.frailty_fitter import _AUTOGRAD

_ALPHA, _BETA, _AGE = 2.0, 1.5, 8.0


def _log_f0(alpha, beta):
    """The Weibull's log density at 8, and its log odds of failure's slope,
    without autograd's or the package's own functions."""
    y = np.log(_AGE / alpha)
    H = np.exp(beta * y)
    return np.log(beta / _AGE) + beta * y, H


def _right(kind, line):
    log_h0, H = _log_f0(_ALPHA, _BETA)
    if kind == "PH":
        return log_h0 + line
    # f = phi f0 / F0^2, as phi S0 is nothing beside F0
    return line + log_h0 - H - 2 * np.log(-np.expm1(-H))


@pytest.mark.parametrize("line", [-600.0, -709.0, -744.0, -746.0, -5000.0])
@pytest.mark.parametrize("kind", ["PH", "PO"])
def test_a_failure_far_below_the_floats(kind, line):
    fitter = getattr(surv, kind)(surv.Weibull)
    x, Z = np.array([_AGE, 1.0]), np.array([[1.0], [0.0]])

    def value(params):
        return fitter.log_df(x, Z, *params)

    at = np.array([_ALPHA, _BETA, line])
    assert value(at)[0] == pytest.approx(_right(kind, line), rel=1e-14)
    # (the row beside it is as it is alone)
    assert value(at)[1] == fitter.log_df(x[1:], Z[1:], *at)[0]
    slopes = autograd.jacobian(value)(at)[0]
    assert slopes[2] == pytest.approx(1.0)
    step = 1e-6
    up, down = (_log_f0(_ALPHA, _BETA + s)[0] for s in (step, -step))
    if kind == "PH":
        assert slopes[1] == pytest.approx((up - down) / (2 * step), rel=1e-6)
    assert np.isfinite(slopes).all()


@pytest.mark.parametrize("rows", ["exact", "with a late entry"])
def test_a_shared_frailty_reads_the_same(rows):
    """Six units in two groups. As the coefficient falls the two failures
    that it acts on bring the likelihood down, one for one each."""
    x, i = [_AGE, 3.0, 9.0, 2.0, 5.0, 4.0], [0, 0, 0, 1, 1, 1]
    late = {} if rows == "exact" else {"tl": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]}
    Z = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])[:, None]
    fitter = surv.WeibullFrailty
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z=Z, groups=i, **late)
    data = model._fit_data

    def value(line):
        nat = np.array([_ALPHA, _BETA, line, 0.5])
        return -fitter._neg_ll_of(nat, data, 1)

    for line in (-744.0, -746.0, -5000.0):
        assert value(line) - value(-600.0) == pytest.approx(
            2 * (line + 600.0), rel=1e-12
        )
    slopes = autograd.grad(
        lambda v: -fitter._neg_ll_of(v, data, 1, _AUTOGRAD)
    )(np.array([_ALPHA, _BETA, -746.0, 0.5]))
    assert slopes[2] == pytest.approx(2.0)
    assert np.isfinite(slopes).all()


def test_the_likelihood_of_a_fit_that_ran_off():
    """The parameters where a search ended with a likelihood 0.69 too high,
    of one failure at the end of its window."""
    data = surv.SurpyvalData([8.0], t=[[-np.inf, 8.0]], group_and_sort=False)
    data.add_covariates(np.array([[-1.0, -2.8]]))
    params = [2372.86284194, 12.11481823, -287.19018331, 344.20566658]
    # (nearly a power law up to 8, whose density at its end is beta / 8)
    assert -surv.WeibullPH.neg_ll(data, *params) == pytest.approx(
        np.log(params[1] / 8.0), rel=1e-9
    )
