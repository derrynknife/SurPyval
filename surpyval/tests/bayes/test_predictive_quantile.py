"""The posterior predictive quantile, against bisection on the survival
function. It was bracketed by the draws' own quantiles on the scale of
time: one draw with a nearly level tail put the upper end at 1e30, past
what a root-finder crosses in 100 steps, and one that never reached the
probability made the answer infinite, whatever the others did."""

import numpy as np
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval.bayes._quantile import predictive_quantile

INF = np.inf

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def bisected(sf, p, lo=1e-3, hi=1e9):
    """The time ``sf`` falls to ``1 - p``, on the log of time."""
    lo, hi = np.log(lo), np.log(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(sf(np.exp(mid))) > 1 - p:
            lo = mid
        else:
            hi = mid
    return np.exp(hi)


def test_a_spline_with_a_draw_whose_tail_is_nearly_level():
    x = [2.41, 3.84, 4.96, 5.95, 6.9, 7.85, 8.82, 9.85, 11, 12.35, 14.1, 16.95]
    c = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    tl = [
        -INF,
        1.92,
        -INF,
        2.98,
        -INF,
        3.92,
        -INF,
        4.92,
        -INF,
        6.17,
        -INF,
        8.5,
    ]
    tr = [INF, 5.76, INF, 8.93, INF, 11.77, INF, 14.77, INF, INF, INF, 25.43]
    model = sp.RoystonParmar.fit_bayes(x, c, tl=tl, tr=tr, df=2)
    p = np.array([0.95, 0.99, 0.999])
    # (what made it fail: "Failed to converge after 100 iterations")
    assert model._draw_quantiles(p).max() > 1e25
    want = [bisected(model.sf, pi) for pi in p]
    np.testing.assert_allclose(model.qf(p), want, rtol=1e-9)
    np.testing.assert_allclose(model.sf(model.qf(p)), 1 - p, rtol=1e-9)


def test_a_cured_share_that_some_draws_put_above_one_half():
    # 45% never fail. qf(0.5) was infinite: 2% of the draws have more than
    # half cured, and so no median of their own.
    rng = np.random.default_rng(0)
    fails = np.where(rng.random(60) < 0.45, INF, 10 * rng.weibull(1.5, 60))
    Z = np.tile([[0.0], [1.0]], (30, 1))
    model = sp.WeibullMixtureCure.fit_bayes(
        np.minimum(fails, 40.0), Z, c=(fails > 40).astype(int)
    )
    z = [[0.0]]
    ever = float(model.ff(1e6, z))
    assert np.isinf(model._draw_quantiles(np.array([0.5]), z)).any()
    want = bisected(lambda t: model.sf(t, z), 0.5)
    assert float(model.qf(0.5, z)) == pytest.approx(want, rel=1e-9)
    assert np.isinf(model.qf(min(ever + 0.01, 0.999), z))


# -- mixtures whose curves are written down ---------------------------------
def weibulls(alpha, beta, share):
    """The equal mixture of Weibulls that reach ``share``, as a curve."""

    def curve(name, t):
        F = share * -np.expm1(-((max(t, 0.0) / alpha) ** beta))
        return float(np.mean(F if name == "ff" else 1 - F))

    return curve


def quantiles(alpha, beta, share, p):
    with np.errstate(invalid="ignore", divide="ignore"):
        q = alpha * (-np.log1p(-p / share)) ** (1 / beta)
    return np.where(p >= share, INF, q)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("p", [1e-9, 0.1, 0.5, 0.6, 0.95, 0.999])
def test_a_mixture_of_curves(unit, p):
    alpha = unit * np.array([8.0, 10, 12, 9])
    beta = np.array([1.5, 2.0, 2.5, 0.03])  # the last at 1e25 and more
    curve = weibulls(alpha, beta, 1.0)
    q = quantiles(alpha, beta, 1.0, p)
    got = predictive_quantile(curve, p, q)
    assert q.min() <= got <= q.max()
    side = "ff" if p <= 0.5 else "sf"
    want = p if p <= 0.5 else 1 - p
    assert curve(side, got) == pytest.approx(want, rel=1e-9)


def test_curves_that_level_off():
    alpha, beta = np.array([8.0, 10, 12]), np.array([1.5, 2.0, 2.5])
    share = np.array([0.3, 0.6, 0.9])  # 0.6 of them all
    curve = weibulls(alpha, beta, share)
    for p in (0.2, 0.4, 0.59):
        got = predictive_quantile(curve, p, quantiles(alpha, beta, share, p))
        assert curve("ff", got) == pytest.approx(p, rel=1e-9)
    for p in (0.61, 0.8, 0.95):
        q = quantiles(alpha, beta, share, p)
        assert predictive_quantile(curve, p, q) == INF


@pytest.mark.parametrize("means", [(-5, -3), (-2, 3), (4, 6)])
@pytest.mark.parametrize("p", [0.001, 0.3, 0.5, 0.9])
def test_a_baseline_on_the_whole_line(means, p):
    means = np.array(means, dtype=float)

    def curve(name, t):
        side = norm.cdf if name == "ff" else norm.sf
        return float(np.mean(side(t - means)))

    got = predictive_quantile(curve, p, norm.ppf(p) + means)
    assert curve("ff", got) == pytest.approx(p, rel=1e-9)


def test_an_atom_and_the_ends():
    # Half fail at once: the quantile is there up to one half
    def curve(name, t):
        F = 0.5 + 0.5 * -np.expm1(-t)
        return F if name == "ff" else 1 - F

    assert predictive_quantile(curve, 0.4, np.array([0.0, 0.0, 0.1])) == 0.0
    q = np.array([1.0, 2.0, INF])
    assert predictive_quantile(curve, 0.0, q) == 1.0
    assert predictive_quantile(curve, 1.0, q) == INF
    assert np.isnan(predictive_quantile(curve, 0.7, np.array([np.nan])))
