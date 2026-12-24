"""The log probability of a window far in the upper tail with a limited
share of units that fail, or with zero inflation.

A window closed on both sides, as a truncation's or an interval's, was the
difference of two CDFs. Where both are next to 1 that has few digits left or
none, and a likelihood that divides by it is far too high: the search of a
likelihood-ratio bound took such a point for a better fit than the maximum.
"""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

import surpyval as surv
from surpyval.tests._helpers import quietly

# (one of the ``tests`` extra, which a plain install does not have)
mpmath = pytest.importorskip("mpmath")

# The window, in the times; those of the first three have lost some or all
# of their digits, those of the last two have them all.
RATE = 0.7
WINDOWS = [(60.0, 61.0), (40.0, 47.5), (24.0, 24.5), (9.0, 12.0), (0.5, 2.0)]
SHARES = [(0.0, 0.6), (0.15, 0.8), (0.15, 1.0)]


def _log_window(window, f0, p, gamma, rate=RATE):
    """The log probability of an Exponential's, at 40 digits or more."""
    # (``mpmath.diff`` asks for more than 40, and takes them)
    with mpmath.workdps(max(40, mpmath.mp.dps)):
        lo, hi = (mpmath.mpf(v) - mpmath.mpf(gamma) for v in window)
        k = mpmath.mpf(rate)
        mass = mpmath.exp(-k * lo) - mpmath.exp(-k * hi)
        return mpmath.log((mpmath.mpf(p) - mpmath.mpf(f0)) * mass)


def _of_the_package(window, f0, p, gamma, rate=RATE):
    lo, hi = (np.array([v]) for v in window)
    n = np.array([1])
    return surv.Exponential.ll_interval_or_truncated(
        lo, hi, n, rate, gamma, f0, p
    )


@pytest.mark.parametrize("gamma", [0.0, -3.0])
@pytest.mark.parametrize("f0, p", SHARES)
@pytest.mark.parametrize("window", WINDOWS)
def test_a_window_with_a_share_keeps_its_digits(window, f0, p, gamma):
    exact = float(_log_window(window, f0, p, gamma))
    got = float(_of_the_package(window, f0, p, gamma))
    # (1e-16 beside a window of 1e-7 of the share: a billionth)
    assert got == pytest.approx(exact, abs=4e-9)


@pytest.mark.parametrize("f0, p", SHARES)
@pytest.mark.parametrize("window", WINDOWS)
def test_its_gradient_is_that_of_the_exact_value(window, f0, p):
    at = [RATE, -1.0, f0, p]
    moved = [0, 1, 3] + ([2] if f0 > 0 else [])

    def value(v):
        rate, gamma, zero, share = v
        return _of_the_package(window, zero, share, gamma, rate)

    got = grad(value)(anp.array(at))
    for k in moved:
        with mpmath.workdps(40):

            def along(t, k=k):
                rate, gamma, zero, share = [
                    t if j == k else mpmath.mpf(v) for j, v in enumerate(at)
                ]
                return _log_window(window, zero, share, gamma, rate)

            exact = float(mpmath.diff(along, mpmath.mpf(at[k])))
        assert got[k] == pytest.approx(exact, rel=1e-7), k


def test_no_step_where_the_exact_form_takes_over():
    """Across a ten-millionth of the share, where one form hands over to the
    other, the value goes on as the exact one does."""
    lows = np.linspace(22.0, 23.0, 41)
    got = [_of_the_package((v, v + 5.0), 0.0, 0.6, 0.0) for v in lows]
    exact = [_log_window((v, v + 5.0), 0.0, 0.6, 0.0) for v in lows]
    share = np.exp(np.array(exact, dtype=float)) / 0.6
    assert share[0] > 1e-7 > share[-1]
    assert np.max(np.abs(np.array(got) - np.array(exact, float))) < 4e-9


def test_a_window_that_holds_the_mass_at_zero_is_as_it_was():
    """It is never small: the zeros are in it."""
    lo, hi = np.array([-1.0, 0.0]), np.array([50.0, 50.0])
    got = surv.Exponential.ll_interval_or_truncated(
        lo, hi, np.array([1, 1]), 0.7, 0.0, 0.2, 0.9
    )
    assert got == pytest.approx(2 * np.log(0.9), abs=1e-14)


def test_a_fit_truncated_on_both_sides_is_no_worse_far_from_the_data():
    """A LogNormal with an offset and a limited share, at a point far from
    its 90 lives: a deviance of 37.05 there was read as less than 1."""
    r = np.random.default_rng(52052)
    r.integers(5), r.choice(4), r.choice(3), r.choice(3)
    x = np.round(5 + 8 * np.exp(r.normal(0, 1 / 1.3, 1800)), 2)
    q = np.quantile(x, [0.25, 0.95])
    tl, tr = np.round(r.uniform(4.95, q[0], x.size), 2), round(q[1], 2)
    x, tl = (v[(x > tl) & (x < tr)][:90] for v in (x, tl))
    model = quietly(surv.LogNormal.fit, x, tl=tl, tr=tr, offset=True, lfp=True)
    far = (2.80633, 0.413540428, -439.087664, 0.0, 0.925637272)
    nll = surv.LogNormal._neg_ll_func(model.surv_data, *far)
    with mpmath.workdps(50):
        mu, sigma, gamma, _, p = map(mpmath.mpf, far)

        def upper(t):
            z = (mpmath.log(mpmath.mpf(t) - gamma) - mu) / sigma
            return mpmath.erfc(z / mpmath.sqrt(2)) / 2, z

        ll = mpmath.mpf(0)
        for t, entry in zip(x, tl, strict=True):
            z = upper(t)[1]
            size = sigma * (mpmath.mpf(t) - gamma)
            ll += mpmath.log(p * mpmath.npdf(z) / size)
            ll -= mpmath.log(p * (upper(entry)[0] - upper(tr)[0]))
        exact = float(-ll)
    assert float(nll) == pytest.approx(exact, abs=1e-6)
