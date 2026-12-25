"""The GeneralizedF at a P next to 0, where it is the generalised gamma.

From a P of about 1e-19 on its tails had no value, and its upper quantiles
were wrong (156 for 20.7 at 1e-20, 5e305 at 1e-30); from 1e-304 on so were its
survival function (1.3e-6 for 0.178) and its median. A likelihood-ratio bound
whose region reaches P = 0 is searched for down there: the lower end of a 95%
bound on a survival of 0.18 was 4e-6 where it is 0.073.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval import GeneralizedF, GeneralizedGamma
from surpyval.tests._helpers import quietly

mp = pytest.importorskip("mpmath")

TINY = [1e-16, 1e-18, 1e-20, 1e-50, 1e-200, 1e-300, 1e-305, 2.3e-308, 5e-324]
X = np.array([1.0, 5.0, 14.6, 40.0])
MU, SIGMA = 2.5375, 0.3836


def _tails(x, Q):
    """``(S, F, f)`` of the generalised gamma to 30 digits."""
    with mp.workdps(40):
        w = (mp.log(x) - mp.mpf(MU)) / mp.mpf(SIGMA)
        k = 1 / mp.mpf(Q) ** 2
        u = k * mp.exp(mp.mpf(Q) * w)
        above = mp.gammainc(k, u, mp.inf, regularized=True)
        below = mp.gammainc(k, 0, u, regularized=True)
        log_f = mp.log(abs(mp.mpf(Q))) + k * mp.log(k) - mp.log(SIGMA * x)
        log_f += k * (mp.mpf(Q) * w - mp.exp(mp.mpf(Q) * w)) - mp.loggamma(k)
        S, F = (above, below) if Q > 0 else (below, above)
        return tuple(float(v) for v in (S, F, mp.exp(log_f)))


@pytest.mark.parametrize("Q", [3.0, 1.556, 0.4, -0.4, -1.556])
@pytest.mark.parametrize("P", TINY)
def test_its_functions_are_those_of_the_generalised_gamma(Q, P):
    S, F, f = np.transpose([_tails(x, Q) for x in X])
    args = MU, SIGMA, Q, P
    with np.errstate(over="ignore", under="ignore"):
        assert_allclose(GeneralizedF.sf(X, *args), S, rtol=1e-10, atol=1e-300)
        assert_allclose(GeneralizedF.ff(X, *args), F, rtol=1e-10, atol=1e-300)
        assert_allclose(GeneralizedF.df(X, *args), f, rtol=1e-10, atol=1e-300)
    # The quantiles invert them
    p = np.array([1e-6, 0.01, 0.5, 0.99, 1 - 1e-6])
    x = GeneralizedF.qf(p, *args)
    back = np.array([_tails(t, Q)[:2] for t in x])
    assert_allclose(back[:, 1], p, rtol=1e-9)
    assert_allclose(back[:, 0], 1 - p, rtol=1e-9)
    assert_allclose(
        GeneralizedF.mrl(5.0, *args),
        GeneralizedGamma.mrl(5.0, *args[:3]),
        rtol=1e-9,
    )


def test_it_joins_the_functions_of_a_larger_p():
    """At the shape past which the limit is taken the two agree."""
    for Q in (3.0, 1.556, -1.556):
        # (the larger shape is about 1 / P)
        for x, rtol in ((5.0, 1e-12), (14.6, 1e-12), (25.0, 1e-9)):
            near, past = (
                float(GeneralizedF.sf(x, MU, SIGMA, Q, P))
                for P in (3e-16, 3e-17)
            )
            assert near == pytest.approx(past, rel=rtol)


@pytest.mark.parametrize("Q", [3.0, 1.556, 0.01, 1e-6, 0.0, -1.556])
@pytest.mark.parametrize("P", [1e-10, 1e-14, 1e-100, 5e-324])
def test_the_slopes_of_its_density_there(Q, P):
    """In ``mu``, ``sigma`` and Q the generalised gamma's, and in ``ln P``
    none: it was 1.9 at a P of 1e-14 and 904 at 1e-20, of rounding, for less
    than 1e-10."""
    x = np.array([5.0, 9.0, 14.6, 20.0])
    slopes = GeneralizedF._log_df_gradient(x, MU, SIGMA, Q, P)
    h = 1e-5
    for j in range(3):
        up, down = np.array([MU, SIGMA, Q]), np.array([MU, SIGMA, Q])
        up[j], down[j] = up[j] + h, down[j] - h
        rise = GeneralizedGamma.log_df(x, *up) - GeneralizedGamma.log_df(
            x, *down
        )
        assert_allclose(slopes[j], rise / (2 * h), rtol=1e-5, atol=1e-5)
    assert np.all(np.abs(slopes[3] * P) < 1e-6)


def test_there_is_no_member_at_p_of_0():
    """And the likelihood-ratio searches know that edge by it. On these 16
    lives, whose limit is a power law that is cut off at the last failure, an
    upper bound on Q was 134,220 where it has none, as the walk's searches
    took P to 0 and lost their scale."""
    with np.errstate(all="ignore"):
        assert np.isnan(GeneralizedF.sf(5.0, MU, SIGMA, 1.556, 0.0))
    x = [7.48, 10.86, 6.31, 4.73, 10.46, 2.89, 8.93, 5.87, 4.49, 0.72]
    c = [0] * 10 + [-1] * 6
    model = quietly(GeneralizedF.fit, x + [0.68] * 6, c)
    upper = quietly(model._lr_searches()._lr_param_side, 2, 3.841459, 1.0)
    assert upper == np.inf


def test_a_bound_whose_other_parameters_run_there_is_kept():
    """At a P below the normal numbers a crossing counted as one that doubles
    do not hold, and the lower bound on ``mu`` of these 25 lives was minus
    infinity."""
    x = [6.9, 6.94, 7.99, 8.07, 8.09, 8.09, 8.3, 9.17, 11.76, 13.9, 14.21]
    x, c = x + [16.1, 20.6] + [6.89] * 12, [0] * 13 + [-1] * 12
    model = quietly(GeneralizedF.fit, x, c)
    lower = quietly(model._lr_searches()._lr_param_side, 0, 3.841459, -1.0)
    assert lower == pytest.approx(1.3732, abs=1e-4)
