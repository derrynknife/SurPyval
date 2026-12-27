"""The log probability of a window far in the upper tail with a limited
share of units that fail, or with zero inflation.

A window closed on both sides, as a truncation's or an interval's, was the
difference of two CDFs. Where both are next to 1 that has few digits left or
none, and a likelihood that divides by it is far too high: the search of a
likelihood-ratio bound took such a point for a better fit than the maximum.
"""

import warnings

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


# -- open on one side, in the lower tail, and next to a share of zeros ------


def _exact(window, dist, f0, p):
    """``log P(l < T <= r)`` at 60 digits: the masses that the window holds
    and the share that fails times the distribution's own window, from the
    side where its two ends are small. ``dist(t)`` is ``(F, S)``."""
    with mpmath.workdps(60):
        lo, hi = window
        F_l, S_l = dist(lo) if lo > 0 else (mpmath.mpf(0), mpmath.mpf(1))
        F_r, S_r = (
            dist(hi) if np.isfinite(hi) else (mpmath.mpf(1), mpmath.mpf(0))
        )
        own = F_r - F_l if F_l < 0.5 else S_l - S_r
        held = mpmath.mpf(f0) * (lo <= 0 <= hi)
        held += (1 - mpmath.mpf(p)) * bool(np.isinf(hi))
        return float(mpmath.log(held + (mpmath.mpf(p) - mpmath.mpf(f0)) * own))


def _weibull(alpha, beta):
    def dist(t):
        z = (mpmath.mpf(t) / mpmath.mpf(alpha)) ** mpmath.mpf(beta)
        return -mpmath.expm1(-z), mpmath.exp(-z)

    return dist


@pytest.mark.parametrize(
    "window, alpha, beta, f0, p",
    [
        # the entry time alone, every unit failing in the end
        ((5.0, np.inf), 1.5, 3.0, 0.1, 1.0),
        ((5.0, np.inf), 0.5, 3.0, 0.1, 1.0),
        ((5.0, np.inf), 8.0, 3.0, 0.1, 1.0),
        # ... and f0 next to 1, where the digits are lost against 1
        ((5.0, np.inf), 8.0, 3.0, 1.0 - 1e-9, 1.0),
        ((5.0, np.inf), 3.0, 3.0, 1.0 - 1e-9, 1.0),
        # ... and a share so near 1 that few units never fail
        ((5.0, np.inf), 1.5, 3.0, 0.0, 1.0 - 1e-14),
        # the lower tail, with and without a lower end
        ((-np.inf, 3.0), 1e200, 2.0, 0.0, 0.6),
        ((1.0, 3.0), 1e200, 2.0, 0.0, 0.6),
        ((1.0, 3.0), 1e12, 2.0, 0.3, 0.8),
        ((1.0, 3.0), 1e200, 2.0, 0.3, 1.0),
        # windows that hold a mass, and are never small
        ((0.0, 3.0), 1e200, 2.0, 0.3, 0.8),
        ((5.0, np.inf), 0.5, 3.0, 0.1, 0.8),
    ],
)
def test_a_window_of_any_kind_keeps_its_digits(window, alpha, beta, f0, p):
    lo, hi = (np.array([v]) for v in window)
    got = surv.Weibull.ll_interval_or_truncated(
        lo, hi, np.array([1]), alpha, beta, 0.0, f0, p
    )
    exact = _exact(window, _weibull(alpha, beta), f0, p)
    assert float(got) == pytest.approx(exact, rel=1e-9, abs=1e-8)


def test_ordinary_windows_beside_a_far_one_are_as_they_were():
    """The far window is taken apart from the rest, in value and slope."""
    lo, hi = np.array([5.0, 0.5, 60.0]), np.array([np.inf, 2.0, 61.0])
    at = anp.array([1.2, 0.0, 0.1, 1.0])

    def rows(v, k):
        keep = np.array(k)
        return surv.Exponential.ll_interval_or_truncated(
            lo[keep], hi[keep], np.ones(len(k)), *v
        )

    together = rows(at, [0, 1, 2])
    assert float(together) == pytest.approx(
        float(sum(rows(at, [k]) for k in range(3))), rel=1e-14
    )
    slope = grad(lambda v: rows(v, [0, 1, 2]))(at)
    apart = sum(grad(lambda v, k=k: rows(v, [k]))(at) for k in range(3))
    np.testing.assert_allclose(slope, apart, rtol=1e-12)


@pytest.mark.parametrize("alpha, exact", [(1.5, -84.3158), (1.4, -104.9556)])
def test_left_truncation_with_zeros_has_no_false_maximum(alpha, exact):
    """It was infinite from alpha = 1.4 down."""
    data = surv.SurpyvalData(x=[6.0, 7.0], tl=5.0)
    nll = surv.Weibull._neg_ll_func(data, alpha, 3.0, 0.0, 0.1, 1.0)
    assert float(nll) == pytest.approx(-exact, abs=1e-4)


def test_right_truncation_with_a_share_has_no_false_maximum():
    """It was infinite from mu = 13 up."""
    data = surv.SurpyvalData(x=[1.0, 2.0], tr=3.0)
    nll = surv.LogNormal._neg_ll_func(data, 13.0, 0.3, 0.0, 0.0, 0.6)
    assert float(nll) == pytest.approx(197.43694, abs=1e-4)


def test_zeros_beside_late_entries_leave_the_bound_of_the_lives():
    """Every life entered late and every zero was seen from the start, so
    the zeros say nothing about ``mu`` and its bound is that of the lives
    alone. Its upper end was infinite, and the lower one 2.278."""
    x = np.array([24.75, 14.897, 18.559, 31.306, 16.312, 10.616, 18.407])
    lives = surv.LogNormal.fit(x, tl=9.53)
    with_zeros = surv.LogNormal.fit(
        np.r_[x, np.zeros(6)],
        tl=np.r_[np.full(7, 9.53), np.full(6, -np.inf)],
        zi=True,
        # (without it these data are refused: the share runs to 1)
        fixed={"f0": 0.9},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = with_zeros.param_cb("mu", method="lr", alpha_ci=0.2)
    alone = lives.param_cb("mu", method="lr", alpha_ci=0.2)
    np.testing.assert_allclose(alone, [2.4360406, 3.0599249], rtol=1e-6)
    np.testing.assert_allclose(got, alone, rtol=1e-6)


def test_a_fit_with_zeros_and_some_late_entries_has_its_maximum():
    """The infinite likelihood far out was taken for a limit that beats
    the fit: "No finite maximum", for eight lives that have one."""
    x = [7.765, 10.585, 12.677, 13.039, 8.04, 8.611, 8.702, 17.798]
    tl = np.full(8, 7.318)
    tl[[3, 5, 6, 7]] = -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.Weibull.fit(
            np.r_[x, 0.0, 0.0], tl=np.r_[tl, -np.inf, -np.inf], zi=True
        )
    assert model.maximum == "verified"
    np.testing.assert_allclose(model.params, [11.396715, 3.015863], rtol=1e-6)


def test_no_end_where_a_double_holds_the_share_of_zeros_up():
    # The best share goes to 0 with the window's probability, and past a
    # sigma of 60 it is below the smallest double. The deviance rose for
    # that from the 4.57 it is level at, and 92.5 was the end, unwarned
    x = [9.7632, 6.6115, 1.0894, 4.8254, 2.1278, 6.4639, 14.223, 1.1317]
    x += [0.9816, 8.8082, 3.5029, 4.9594, 20.3131, 0, 0, 0]
    model = surv.LogNormal.fit(x, tr=21.928, zi=True)
    with pytest.warns(RuntimeWarning, match="has no upper end that could be"):
        ends = model.param_cb("sigma", alpha_ci=0.01, method="lr")
    np.testing.assert_allclose(ends[0], 0.650586, rtol=1e-5)
    assert ends[1] == np.inf


def test_a_scale_far_out_is_no_reason_to_leave_an_end_open():
    # (alpha is 1e8 and more by this end of beta, and the share is not lost)
    x = [10.0664, 7.6381, 2.2685, 10.0492, 1.0113, 10.6071, 3.8714, 1.6224]
    x += [10.1267, 9.2951, 2.7234, 8.1931, 3.0256, 5.1635, 6.0557, 5.072]
    x += [4.4665, 0.5906, 7.6864, 10.5188, 5.6091, 2.9773, 9.7557, 4.966]
    model = quietly(
        surv.Weibull.fit, x + [5.3575] + 7 * [0], tr=10.774, zi=True
    )
    ends = quietly(model.param_cb, "beta", alpha_ci=0.05, method="lr")
    np.testing.assert_allclose(ends, [0.814129, 2.07009], rtol=1e-5)


def test_no_end_where_the_other_parameter_stops_short_on_the_ridge():
    # Out there mu goes as the square of sigma. Its search stopped at 1.0045
    # of that, for 1.228 at the best, and sigma had an upper end of 262,482,
    # unwarned, where the deviance is 3.50 for 3.84
    x = [15.7045, 5.2165, 15.7045, 15.7045, 15.7045, 8.8287, 7.9557, 8.9371]
    x += [13.3707, 10.961, 5.7826, 15.7045, 15.7045, 5.5204, 2.5046]
    c = (np.array(x) == 15.7045).astype(int)
    tr = np.where(c == 1, np.inf, 15.714)
    model = quietly(surv.LogNormal.fit, x, c=c, tr=tr, lfp=True)
    with pytest.warns(RuntimeWarning, match="has no upper end short of"):
        ends = model.param_cb("sigma", alpha_ci=0.05, method="lr")
    np.testing.assert_allclose(ends[0], 0.330821, rtol=1e-5)
    assert ends[1] == np.inf


def test_no_end_where_a_double_holds_a_scale_up():
    # The best alpha of an ExpoWeibull falls to e^-1150 on the way to a beta
    # of 0. It was held at 4.9e-324, and beta had a lower end of 0.0038
    x = [2.572, 16.2096, 1.918, 0.9802, 4.1086, 2.4394, 4.6873, 2.5436]
    x += [0.1128, 9.2658, 4.5979, 5.0966, 11.0649, 16.2343, 3.2866, 3.7788]
    x += [2.885, 9.8594, 3.5632, 10.1015, 1.7518, 15.5071, 3.6498, 9.2232]
    x += [5.24] + 19 * [18.0252]
    c = (np.array(x) == 18.0252).astype(int)
    tr = np.where(c == 1, np.inf, 18.035)
    model = quietly(surv.ExpoWeibull.fit, x, c=c, tr=tr, lfp=True)
    with pytest.warns(RuntimeWarning, match="has no lower end short of"):
        ends = model.param_cb("beta", alpha_ci=0.05, method="lr")
    assert ends[0] == 0.0
    np.testing.assert_allclose(ends[1], 6.718086, rtol=1e-4)
