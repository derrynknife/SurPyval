"""The GeneralizedF at 50 digits, where a shape is huge (P next to 0).

A likelihood-ratio search checks a root far from the fit at 50 digits. The
probabilities came from a sum that cancels there: one was negative, with a
complex log, and the bound ended in a ``TypeError``. From P = 1e-50 they were
wrong by whole units of the log.
"""

import numpy as np
import pytest

from surpyval import GeneralizedF, SurpyvalData
from surpyval._likelihood_ratio import precision
from surpyval.univariate.parametric.distributions import generalized_f

mp = pytest.importorskip("mpmath")

#: 25 units, 12 of them below the detection limit, 6.89
LIMIT = 6.89
SEEN = "9.17 11.76 8.09 13.9 6.9 6.94 20.6 8.07 7.99 8.09 8.3 14.21 16.1"
#: Where the check of the lower 95% bound on ``mu`` went (a bound of two or
#: three minutes, run by hand)
FAR = [1.3702243, 5.2265745e-7, 0.17184923, 2.2250738585072014e-308]


def _sample():
    seen = np.array(SEEN.split(), dtype=float)
    below = 25 - seen.size
    c = np.r_[np.full(below, -1), np.zeros(seen.size, int)]
    return np.r_[np.full(below, LIMIT), seen], c


def _tails(w, Q, P):
    """The package's logs of F and S at ``exp(w / 2)``, for a ``mu`` of 0 and
    a ``sigma`` of 1/2."""
    args = (mp.exp(mp.mpf(w) / 2), 0, mp.mpf(0.5), mp.mpf(Q), mp.mpf(P))
    f, s = GeneralizedF._mp_log_ff(*args), GeneralizedF._mp_log_sf(*args)
    assert not isinstance(f, mp.mpc) and not isinstance(s, mp.mpc)
    return f, s


def _close(got, expected, tolerance):
    return abs(got - expected) <= tolerance * max(1, abs(expected))


def _generalised_gamma(w, Q):
    """The logs of F and S of the limit, P = 0."""
    if Q == 0:
        lower, upper = (mp.erfc(v / mp.sqrt(2)) / 2 for v in (-w, w))
    else:
        q = 1 / mp.mpf(Q) ** 2
        u = q * mp.exp(mp.mpf(Q) * w)
        lower = mp.gammainc(q, 0, u, regularized=True)
        upper = mp.gammainc(q, u, mp.inf, regularized=True)
        if Q < 0:
            lower, upper = upper, lower
    return mp.log(lower), mp.log(upper)


@pytest.mark.parametrize("P", ["1e-20", "1e-50", "1e-100", "2.3e-308"])
@pytest.mark.parametrize("Q", [-2, -0.17, 0, 0.17, 2])
def test_next_to_the_generalised_gamma(Q, P):
    # (it differs from the limit by about P)
    tolerance = max(mp.mpf(P) * 1e4, mp.mpf("1e-45"))
    for w in (-5, -1, 1, 5):
        with mp.workdps(80):
            limit = _generalised_gamma(w, Q)
        with mp.workdps(50):
            for got, expected in zip(_tails(w, Q, P), limit):
                assert _close(got, expected, tolerance), (w, got, expected)


def test_against_the_beta_distribution_in_more_digits():
    rng = np.random.default_rng(20261225)
    for _ in range(40):
        Q = float(rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 0.5))
        P, w = float(10 ** rng.uniform(-4, 3)), float(4 * rng.normal())
        with mp.workdps(120):
            total = mp.mpf(Q) ** 2 + 2 * mp.mpf(P)
            d = mp.sqrt(total)
            s1, s2 = 2 / (total + Q * d), 2 / (total - Q * d)
            odds = s1 / s2 * mp.exp(d * w)
            x, y = odds / (1 + odds), 1 / (1 + odds)
            if x < y:
                lower = mp.betainc(s1, s2, 0, x, regularized=True)
                upper = 1 - lower
            else:
                upper = mp.betainc(s2, s1, 0, y, regularized=True)
                lower = 1 - upper
        with mp.workdps(50):
            f, s = _tails(w, Q, P)
            assert _close(mp.exp(f), lower, mp.mpf("1e-40"))
            assert _close(mp.exp(s), upper, mp.mpf("1e-40"))


@pytest.mark.parametrize("a, b", [(900, 1100), (5000, 3), (1e6, 40)])
def test_the_sum_and_the_integral_agree(a, b):
    with mp.workdps(60):
        a, b = mp.mpf(a), mp.mpf(b)
        y = 1.2 * b / (a + b)
        both = [
            f(a, b, 1 - y, y, 50)
            for f in (
                generalized_f._mp_log_beta_integral,
                generalized_f._mp_log_beta_sum,
            )
            if f is generalized_f._mp_log_beta_integral or a < 1e5
        ]
        other = generalized_f._mp_log_beta_sum(b, a, y, 1 - y, 50)
        for value in both:
            assert _close(mp.exp(value) + mp.exp(other), 1, mp.mpf("1e-45"))


def test_the_likelihood_far_out_is_a_number():
    x, c = _sample()
    neg_ll = precision.parametric_neg_ll(GeneralizedF, SurpyvalData(x, c))
    with mp.workdps(50):
        value = neg_ll([mp.mpf(v) for v in FAR])
        assert isinstance(value, mp.mpf)
        # and at the fit the package's own
        params = [1.7170841, 0.07361612, -5.22795904, 0.09999983]
        value = float(neg_ll([mp.mpf(v) for v in params]))
    data = SurpyvalData(x, c)
    own = GeneralizedF._neg_ll_func(data, *params, 0.0, 0.0, 1.0)
    assert value == pytest.approx(float(own), rel=1e-11)


def test_it_is_a_number_wherever_a_search_goes():
    x, c = _sample()
    neg_ll = precision.parametric_neg_ll(GeneralizedF, SurpyvalData(x, c))
    rng = np.random.default_rng(20261225)
    with mp.workdps(50):
        for _ in range(60):
            sigma, P = 10 ** rng.uniform([-7, -308], [2, 6])
            Q = rng.choice([-1, 1]) * 10 ** rng.uniform(-6, 5)
            at = [rng.uniform(1.2, 3), sigma, Q, P]
            assert isinstance(neg_ll([mp.mpf(v) for v in at]), mp.mpf), at
