"""The families' functions at 50 digits (``_mp_log_df``, ``_mp_log_sf``,
``_mp_log_ff``) where an argument is too large for mpmath to compute with.

A Weibull interval fit with a flat ridge sent ``cb(method="lr")`` out to a
``beta`` at which ``exp(-(x / alpha) ** beta)`` asked mpmath for more
digits than memory holds (a ``MemoryError``). Past ``2 ** MP_MOST_BITS``
the families give the limit; below it they compute as before.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio import precision
from surpyval.univariate.parametric.distributions import gamma
from surpyval.univariate.parametric.distributions._mp_limits import (
    MP_MOST_BITS,
    mp_exp,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

pytestmark = [
    pytest.mark.skipif(
        not precision.available(),
        reason="mpmath is not installed (pip install surpyval[precision])",
    ),
    # each of these took all the memory, or did not return
    pytest.mark.timeout(60),
]


@pytest.fixture
def mp():
    import mpmath

    with mpmath.workdps(precision.DIGITS):
        yield mpmath


def test_the_bound_of_a_fit_on_a_flat_ridge():
    data = dict(xl=[1, 3], xr=[3, 5], tl=[0.001, -np.inf])
    with pytest.raises(NoFiniteMaximumError, match="only touch"):
        sp.Weibull.fit(**data)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Weibull.fit(**data)
    lower, upper = model.cb([3.0], method="lr")[0]
    # As beta grows each row's probability is the share p below 3, and
    # 1 - p: the deviance -2 log(4 p (1 - p)) is chi-squared's 3.8415
    p = (1 - np.sqrt(1 - np.exp(-3.841458820694124 / 2))) / 2
    assert lower == pytest.approx(p, rel=1e-6)
    assert upper == pytest.approx(1 - p, rel=1e-6)


def test_exp_is_mpmaths_up_to_the_limit_and_the_limit_past_it(mp):
    for v in ["-1e500", "-800", "-1e-60", "0", "3.5", "1000"]:
        assert mp_exp(mp.mpf(v)) == mp.exp(mp.mpf(v))
    huge = mp.mpf(2) ** (MP_MOST_BITS + 1)
    assert mp_exp(huge) == mp.inf
    assert mp_exp(-huge) == 0


@pytest.mark.parametrize("name", ["Weibull", "ExpoWeibull"])
def test_a_power_of_x_over_alpha_past_the_limit(mp, name):
    family = getattr(sp, name)
    # z = (x / alpha) ** beta = e ** 1e12
    params = [mp.mpf(1), mp.mpf(10) ** 12]
    params += [mp.mpf(2)] if name == "ExpoWeibull" else []
    x = mp.e
    assert family._mp_log_sf(x, *params) == mp.ninf
    assert family._mp_log_df(x, *params) == mp.ninf
    assert family._mp_log_ff(x, *params) == 0
    # and z = e ** -1e1000, where F is 0 to any precision
    params[1] = mp.mpf(10) ** 1000
    assert family._mp_log_ff(1 / mp.e, *params) == mp.ninf
    assert family._mp_log_sf(1 / mp.e, *params) == 0


def test_lognormal_with_a_vanishing_sigma(mp):
    mu, sigma = mp.mpf(0), mp.exp(-(mp.mpf(10) ** 12))
    assert sp.LogNormal._mp_log_sf(mp.e, mu, sigma) == mp.ninf
    assert sp.LogNormal._mp_log_df(mp.e, mu, sigma) == mp.ninf
    assert sp.LogNormal._mp_log_ff(mp.e, mu, sigma) == 0
    assert sp.LogNormal._mp_log_ff(1 / mp.e, mu, sigma) == mp.ninf
    # past where mpmath's erfc fails (z = 1e200), log S is -z^2 / 2
    sigma = mp.mpf(10) ** -200
    log_s = sp.LogNormal._mp_log_sf(mp.e, mu, sigma)
    assert mp.almosteq(log_s, -(sigma**-2) / 2, rel_eps=mp.mpf(10) ** -45)


def test_gamma_with_a_huge_or_vanishing_parameter(mp):
    two, huge = mp.mpf(2), mp.exp(mp.mpf(10) ** 12)
    # beta x huge
    assert sp.Gamma._mp_log_ff(two, two, huge) == 0
    assert sp.Gamma._mp_log_sf(two, two, huge) == mp.ninf
    assert sp.Gamma._mp_log_df(two, two, huge) == mp.ninf
    # alpha huge
    assert sp.Gamma._mp_log_ff(two, huge, two) == mp.ninf
    assert sp.Gamma._mp_log_sf(two, huge, two) == 0
    # alpha vanishing: S is alpha E1(beta x), and F is 1 - S
    for x in [two, mp.mpf(10) ** 100]:
        log_s = sp.Gamma._mp_log_sf(x, 1 / huge, two)
        want = -(mp.mpf(10) ** 12) + mp.log(mp.e1(2 * x))
        assert mp.almosteq(log_s, want, rel_eps=mp.mpf(10) ** -45)
        assert -mp.mpf(10) ** -100 < sp.Gamma._mp_log_ff(x, 1 / huge, two) <= 0


def test_negative_binomial_with_a_huge_r(mp):
    x, half = mp.mpf(3), mp.mpf("0.5")
    huge = mp.exp(mp.mpf(10) ** 12)
    assert sp.NegativeBinomial._mp_log_sf(x, huge, half) == 0
    assert sp.NegativeBinomial._mp_log_ff(x, huge, half) == mp.ninf
    assert sp.NegativeBinomial._mp_log_df(x, huge, half) == mp.ninf
    # p rounds to 1: every failure is at 1
    assert sp.NegativeBinomial._mp_log_ff(x, huge, mp.mpf(1)) == 0
    assert sp.NegativeBinomial._mp_log_sf(x, huge, mp.mpf(1)) == mp.ninf
    # just past the limit, where mpmath can still sum the tail
    r, p = mp.mpf(2) ** (MP_MOST_BITS + 1), 1 - mp.mpf(10) ** -40
    got = sp.NegativeBinomial._mp_log_ff(x, r, p)
    want = mp.log(mp.betainc(r, x, 0, p, regularized=True))
    assert mp.isfinite(got)
    assert mp.almosteq(got, want, rel_eps=mp.mpf(10) ** -45)


@pytest.mark.parametrize("sign", [1, -1])
def test_generalized_f_with_a_vanishing_sigma(mp, sign):
    family = sp.GeneralizedF
    x = mp.exp(sign)
    # Q = 0 and P = 1 are the log-logistic's shapes (1, 1)
    mu, q, p = mp.mpf(0), mp.mpf(0), mp.mpf(1)
    sigma = mp.exp(-(mp.mpf(10) ** 12))
    small, other = family._mp_log_sf, family._mp_log_ff
    if sign < 0:
        small, other = other, small
    assert small(x, mu, sigma, q, p) == mp.ninf
    assert other(x, mu, sigma, q, p) == 0
    assert family._mp_log_df(x, mu, sigma, q, p) == mp.ninf


@pytest.mark.parametrize("sign", [1, -1])
def test_generalized_f_first_term_is_mpmaths_tail(mp, sign):
    # |Q| = 1e20 makes the far tail's shape about 1e-40, so its log stays
    # finite just past the limit, where mpmath can still sum the tail
    mu, q, p = mp.mpf(0), -sign * mp.mpf(10) ** 20, mp.mpf(1)
    x = mp.exp(sign)
    sigma = mp.mpf(10) ** -590
    with mp.extradps(100):
        delta, s1, s2, z = sp.GeneralizedF._mp_parts(x, mu, sigma, q, p)
        v = z + mp.log(s1) - mp.log(s2)
        assert mp.mag(v) > MP_MOST_BITS
        small = s2 if sign > 0 else s1
        other = s1 if sign > 0 else s2
        t = mp.exp(-abs(v))
        want = mp.log(mp.betainc(small, other, 0, t, regularized=True))
    tail = (
        sp.GeneralizedF._mp_log_sf if sign > 0 else sp.GeneralizedF._mp_log_ff
    )
    got = tail(x, mu, sigma, q, p)
    assert mp.isfinite(got)
    assert mp.almosteq(got, want, rel_eps=mp.mpf(10) ** -40)


@pytest.mark.parametrize(
    "name, params",
    [
        ("Weibull", ["1", "1e12"]),
        ("ExpoWeibull", ["1", "1e12", "2"]),
        ("LogNormal", ["0", "1e-999999999999"]),
        ("Gamma", ["2", "1e999999999999"]),
        ("NegativeBinomial", ["1e999999999999", "0.5"]),
        ("GeneralizedF", ["0", "1e-999999999999", "0", "1"]),
    ],
)
def test_the_likelihood_of_every_kind_of_row_returns(mp, name, params):
    # exact, both censorings, an interval and a truncated row: the
    # differences of logs the likelihood takes stay computable
    data = sp.SurpyvalData(
        x=[2, 3, 4, [5, 6], 7], c=[0, 1, -1, 2, 0], tl=[1, 0, 0, 1, 2]
    )
    neg_ll = precision.parametric_neg_ll(getattr(sp, name), data)
    assert neg_ll([mp.mpf(v) for v in params]) > mp.mpf(10) ** 6


@pytest.mark.parametrize("v", [2000, 10**6, 10**13, -2000, -(10**13)])
def test_the_generalized_f_density_below_the_limit_is_the_formula(v):
    """``exp(v)`` is past ``2 ** MP_MOST_BITS`` here and ``v`` is not: it
    is inside ``log1p``, where the density is of an ordinary size and must
    not be taken as 0."""
    from surpyval._likelihood_ratio.precision import mpmath

    mu, sigma, Q, P = 0.0, 1.0, 0.0, 2.0
    with mpmath.workdps(50):
        delta, s1, s2, z = sp.GeneralizedF._mp_parts(
            mpmath.mpf(1), mu, sigma, Q, P
        )
        x = mpmath.exp((v - mpmath.log(s1) + mpmath.log(s2)) / delta)
        # the reference in more digits: its large terms cancel
        with mpmath.extradps(60):
            _, _, _, z = sp.GeneralizedF._mp_parts(x, mu, sigma, Q, P)
            u = z + mpmath.log(s1) - mpmath.log(s2)
            want = (
                mpmath.log(delta)
                - mpmath.log(x)
                + s1 * u
                - (s1 + s2) * mpmath.log1p(mpmath.exp(u))
                - mpmath.loggamma(s1)
                - mpmath.loggamma(s2)
                + mpmath.loggamma(s1 + s2)
            )
        got = sp.GeneralizedF._mp_log_df(x, mu, sigma, Q, P)
        assert mpmath.isfinite(got)
        assert abs(got - want) <= abs(want) * mpmath.mpf(10) ** -40


@pytest.mark.parametrize("log10_z", [-60, -200, -1000])
def test_the_expo_weibull_log_cdf_at_a_tiny_z(log10_z):
    """``log(1 - exp(-z)) = log z - z / 2 + z^2 / 24 - ...``; by ``log1p``
    it was minus infinity once ``exp(-z)`` rounded to 1."""
    from surpyval._likelihood_ratio.precision import mpmath

    with mpmath.workdps(50):
        z = mpmath.mpf(10) ** log10_z
        log_q = mpmath.log(z) - z / 2 + z**2 / 24
        for mu in (mpmath.mpf(1), mpmath.mpf("2.5")):
            got = sp.ExpoWeibull._mp_log_ff(z, 1, 1, mu)
            assert abs(got - mu * log_q) <= abs(mu * log_q) * 1e-45
            # the density is (mu - 1) log q and terms of z, not a nan
            got = sp.ExpoWeibull._mp_log_df(z, 1, 1, mu)
            want = mpmath.log(mu) - z + (mu - 1) * log_q
            assert abs(got - want) <= abs(log_q) * 1e-45


@pytest.mark.parametrize("z", [200, 10**5])
def test_the_expo_weibull_log_cdf_keeps_its_tail_at_a_large_z(z):
    from surpyval._likelihood_ratio.precision import mpmath

    with mpmath.workdps(50):
        tail = mpmath.exp(-z)
        got = sp.ExpoWeibull._mp_log_ff(mpmath.mpf(z), 1, 1, mpmath.mpf(2))
        assert abs(got + 2 * tail + tail**2) <= tail * 1e-45


def test_a_gamma_tail_mpmath_cannot_sum_is_nan(monkeypatch):
    """``nan`` is a check that proves nothing, not an error."""
    import mpmath as real

    def fails(*args, **kwargs):
        raise real.libmp.NoConvergence

    monkeypatch.setattr(real, "gammainc", fails)
    with precision.mpmath.workdps(50):
        assert real.isnan(sp.Gamma._mp_log_ff(2.0, 3.0, 1.0))
        assert real.isnan(sp.Gamma._mp_log_sf(2.0, 3.0, 1.0))


def test_the_gamma_search_scale_is_held_only_where_it_is_none():
    theta = np.array([3.0, 1.0])
    ordinary = np.array([0.4, 90.0])
    np.testing.assert_array_equal(
        sp.Gamma._lr_search_sd(theta, [0, 1], ordinary), ordinary
    )
    np.testing.assert_array_equal(
        sp.Gamma._lr_search_sd(theta, [0, 1], np.array([2500.0, 0.3])),
        [1.0, 0.3],
    )
    # a regression's coefficient is left as it is
    np.testing.assert_array_equal(
        sp.Gamma._lr_search_sd(
            np.r_[theta, 0.5], [0, 1, 2], np.array([0.4, 0.5, 5000.0])
        ),
        [0.4, 0.5, 5000.0],
    )


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_the_bound_on_a_flat_ridge_of_the_gamma():
    """The same two rows as the Weibull's ridge: the intervals alone decide
    the bound, ``-2 log(4 p (1 - p))`` at the critical value. It was
    ``nan``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            model = sp.Gamma.fit(xl=[1, 3], xr=[3, 5], tl=[0.001, -np.inf])
        lower, upper = model.cb([3.0], method="lr")[0]
    p = (1 - np.sqrt(1 - np.exp(-3.841458820694124 / 2))) / 2
    assert lower == pytest.approx(p, abs=1e-5)
    assert upper == pytest.approx(1 - p, abs=1e-5)


@pytest.mark.parametrize("alpha", [5e5, 5e5 + 0.25, 1e6])
@pytest.mark.parametrize("off", [-3.0, 0.0, 2.0])
def test_the_gamma_tails_at_a_large_shape_are_those_of_the_sum(mp, alpha, off):
    # (below where the expansion is used: past 1e6 the sum does not converge)
    a = mp.mpf(alpha)
    y = a + off * mp.sqrt(a)
    for upper in (True, False):
        span = (y, mp.inf) if upper else (0, y)
        whole = mp.log(mp.gammainc(a, *span, regularized=True))
        assert abs(gamma._mp_large_shape(a, y, upper) - whole) < 1e-15


def test_the_gamma_tails_at_a_huge_shape_are_worked_out(mp):
    # On a flat ridge the search of a bound ended here on some processors, and
    # its check never did: mpmath's sum has as many terms as the shape
    alpha = mp.mpf(547029865849478001194052878336)
    beta = alpha / 3 + mp.sqrt(alpha) / 9
    down = sp.Gamma._mp_log_ff(3, alpha, beta)
    up = sp.Gamma._mp_log_sf(3, alpha, beta)
    # (a Normal's, to 1e-15: one over the root of the shape)
    z = (3 * beta - alpha) / mp.sqrt(alpha)
    assert abs(mp.exp(down) - mp.ncdf(z)) < 1e-14
    assert abs(mp.exp(down) + mp.exp(up) - 1) < 1e-40
    assert sp.Gamma._mp_log_ff(1, alpha, beta) < -1e28
    assert sp.Gamma._mp_log_sf(5, alpha, beta) < -1e28
