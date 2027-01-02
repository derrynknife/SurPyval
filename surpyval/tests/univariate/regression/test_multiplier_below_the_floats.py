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


@pytest.mark.parametrize("line", [-600.0, -720.0, -745.0, -746.0, -3000.0])
@pytest.mark.parametrize("age", [0.5, 1.0, 1.5])
def test_odds_with_both_terms_below_the_floats(line, age):
    """``F_0 + phi S_0`` with a baseline's chance of failure below the floats
    as well: at 0.5 it was minus the log of a rounded sum, or of 0, so the
    likelihood of an impossible age was plus infinity."""
    mu, sigma = 2.0, 0.05
    mp = pytest.importorskip("mpmath")
    with mp.workdps(50):
        z = (mp.log(age) - mu) / mp.mpf(sigma)
        F0, S0 = mp.erfc(-z / mp.sqrt(2)) / 2, mp.erfc(z / mp.sqrt(2)) / 2
        f0 = mp.exp(-z * z / 2) / (mp.sqrt(2 * mp.pi) * sigma * age)
        phi = mp.exp(line)
        denominator = F0 + phi * S0
        log_f = float(mp.log(phi * f0 / denominator**2))
        log_F = float(mp.log(F0 / denominator))
        by_line = float(1 - 2 * phi * S0 / denominator)
    fitter = surv.PO(surv.LogNormal)
    # (the row at 8, where neither is small, is as it is alone)
    x, Z = np.array([age, 8.0]), np.array([[1.0], [0.0]])
    at = np.array([mu, sigma, line])

    def value(params):
        return fitter.log_df(x, Z, *params)

    assert value(at)[0] == pytest.approx(log_f, rel=1e-12, abs=1e-10)
    assert value(at)[1] == fitter.log_df(x[1:], Z[1:], *at)[0]
    assert fitter.log_ff(x, Z, *at)[0] == pytest.approx(
        log_F, rel=1e-12, abs=1e-10
    )
    slopes = autograd.jacobian(value)(at)
    assert slopes[0, 2] == pytest.approx(by_line, abs=1e-9)
    assert np.isfinite(slopes).all()


def test_hazards_with_one_baseline_below_the_floats_and_one_not():
    """The slopes of a row whose baseline is tiny, beside one whose
    multiplier is: each is as it is alone."""
    fitter = surv.PH(surv.LogNormal)
    x, Z = np.array([0.05, 8.0]), np.array([[800.0], [720.0]])
    at = np.array([2.0, 0.05, -1.0])

    def slopes(rows):
        return autograd.jacobian(
            lambda params: fitter.log_df(x[rows], Z[rows], *params)
        )(at)

    both = slopes([0, 1])
    assert both[:, 2] == pytest.approx([800.0, 720.0])
    assert both[0] == pytest.approx(slopes([0])[0])
    assert both[1] == pytest.approx(slopes([1])[0])


def test_a_lost_multiplier_of_a_large_hazard():
    """``exp(-745)`` is one of the last floats, with no digits, and its
    product with a hazard of 1e40 is an ordinary one."""
    alpha, beta, age = 3.0, 40.0, 10.0
    got = surv.PH(surv.Weibull).log_df(
        np.array([age]), np.array([[1.0]]), alpha, beta, -745.0
    )[0]
    y = np.log(age / alpha)
    log_h = np.log(beta / age) + beta * y - 745.0
    assert got == pytest.approx(log_h, rel=1e-14)
