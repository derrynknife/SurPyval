"""Likelihood-ratio bounds of a ``Beta4`` on truncated data (#2043).

Its likelihood has no limit where an end of the support meets an observation
with a shape below 1. The bounds are over the fits on the estimate's side of
the ridge before that. On truncated data they were not: with an end next to
the largest of 120 draws seen below 0.8, the 95% interval on a survival was
0.401 to 0.632, for 0.454 to 0.597.

Everything is held here to a likelihood of the test's own.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import betainc, betaincc, betaincinv, betaln, expit, logit
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate._lr_edge_start import EdgeStartSearch

CRIT = chi2.ppf(0.95, 1)
#: What a fit that is not at a maximum says of itself
NOT_AT_ONE = ("unverified", "no finite maximum")


def _seen_below():
    x = np.random.default_rng([2037, 902]).beta(3, 4, 400)
    return x[x < 0.8][:120]


@pytest.fixture(scope="module")
def model():
    fitted = sp.Beta4.fit(_seen_below(), tr=0.8)
    assert fitted.maximum not in NOT_AT_ONE
    return fitted


def _neg_ll(alpha, beta, a, b, x, tr=np.inf):
    if not a < x.min() or not b > x.max():
        return np.inf
    size, total = b - a, alpha + beta
    log_f = (alpha - 1) * np.log(x - a) + (beta - 1) * np.log(b - x)
    log_f = log_f - (total - 1) * np.log(size) - betaln(alpha, beta)
    seen = 1.0 if tr >= b else betainc(alpha, beta, (tr - a) / size)
    return -log_f.sum() + x.size * np.log(seen)


def _least(f, start, size=0.1):
    """The minimum on the slope down from ``start``."""
    for step in (size, 0.1 * size):
        start = np.asarray(start, dtype=float)
        simplex = np.vstack([start, start + step * np.eye(start.size)])
        found = minimize(
            lambda v: f(v) if np.abs(v).max() < 40 else np.inf,
            start,
            method="Nelder-Mead",
            options={
                "initial_simplex": simplex,
                "xatol": 1e-9,
                "fatol": 1e-10,
                "maxiter": 4000,
            },
        )
        start = found.x
    return found.fun, start


def _through_one(model, x, end, tr=np.inf):
    """The least deviance with an end of the support on its observation and
    the shape there 1, where the density is finite: the height of the way to
    the likelihood without limit."""
    alpha, beta, a, b = model.params
    hair = 8 * np.spacing(x.max())

    def nll(v):
        shape, gap = np.exp(v)
        if end == "b":
            return _neg_ll(shape, 1.0, x.min() - gap, x.max() + hair, x, tr)
        return _neg_ll(1.0, shape, x.min() - hair, x.max() + gap, x, tr)

    other = (alpha, x.min() - a) if end == "b" else (beta, b - x.max())
    return 2 * (_least(nll, np.log(other))[0] - model.neg_ll())


def test_the_ridges_are_found_on_truncated_data(model):
    # (with the searches' ends moved as themselves the walk stayed at the
    # estimate of the others, and said 23.6)
    x, ridges = _seen_below(), model._lr_searches()._lr_ridges()
    for idx, end in ((2, "a"), (3, "b")):
        height = _through_one(model, x, end, tr=0.8)
        assert ridges[idx][1] == pytest.approx(height, abs=2e-3)
        assert CRIT < height < 4.3


def test_a_bound_leaves_out_the_fits_past_the_ridge(model):
    x, (alpha, beta, a, _) = _seen_below(), model.params
    ridge = model._lr_searches()._lr_ridges()[3][0] - x.max()

    def deviance(survival, start):
        """The least with that survival at 0.4, and where, on the slope down
        from ``start``: it says how far ``b`` is, and no nearer the largest
        observation than the ridge."""

        def nll(v):
            shapes, low = np.exp(v[:2]), x.min() - np.exp(v[2])

            def off(gap):
                high = x.max() + np.exp(gap)
                at = (0.4 - low) / (high - low)
                return betaincc(*shapes, at) - survival

            nearest = np.log(ridge)
            if not off(nearest) < 0 < off(8.0):
                return np.inf
            high = x.max() + np.exp(brentq(off, nearest, 8.0, xtol=1e-12))
            return _neg_ll(*shapes, low, high, x, tr=0.8)

        least, at = _least(nll, start)
        return 2 * (least - model.neg_ll()), at

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        found = [
            float(
                np.ravel(
                    model.cb(
                        0.4, on="sf", alpha_ci=0.025, bound=side, method="lr"
                    )
                )[0]
            )
            for side in ("lower", "upper")
        ]
    # (the general warning of a Beta4 stays, and no other)
    assert all("can be short of the region's" in str(w.message) for w in said)
    assert found == pytest.approx([0.4538231, 0.5974093], rel=1e-6)
    middle = float(model.sf(0.4))
    for end, was in zip(found, (0.4013, 0.6321)):
        at = np.log([alpha, beta, x.min() - a])
        for survival in np.linspace(middle, end, 6)[1:]:
            dev, at = deviance(survival, at)
        assert dev == pytest.approx(CRIT, abs=1e-4)
        for survival in np.linspace(end, was, 5)[1:]:
            dev, at = deviance(survival, at)
            assert dev > CRIT


def test_the_ends_of_the_support_stop_before_their_observations(model):
    x = _seen_below()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.param_cb("b", method="lr")
        first, last = model.param_cb("a", method="lr")
        alpha = model.param_cb("alpha", method="lr")
    # (the lower end of b was minus infinity, and the upper one of a infinity)
    assert x.max() < low < model.params[3] < high
    assert (low, high) == pytest.approx((0.757482971, 0.865585847), rel=1e-8)
    assert first < model.params[2] < last < x.min()
    assert first == pytest.approx(0.0244779, rel=1e-5)
    assert alpha[1] == pytest.approx(2.102765, rel=1e-6)


def test_a_ridge_that_rises_past_the_last_double():
    # The profile rises until the shape is 1, which is nearer the
    # observation than a double can be. The height was that at the last one,
    # 6.35, and the 99% region (6.63) was said to reach the observation
    u = (np.arange(400) + 0.5) / 400
    x = np.round(10 + betaincinv(1.26, 1.26, u), 4)
    model = sp.Beta4.fit(x)
    assert model.maximum not in NOT_AT_ONE
    height = _through_one(model, x, "b")
    assert height == pytest.approx(7.2367, abs=1e-3)
    ridges = model._lr_searches()._lr_ridges()
    assert ridges[2][1] == pytest.approx(height, abs=5e-3)
    assert ridges[3][1] == pytest.approx(height, abs=5e-3)
    assert model._lr_searches()._lr_reached_ends(chi2.ppf(0.99, 1)) == []


@pytest.mark.parametrize(
    "seed, shapes, cut, n, t, low",
    [
        (4101, (2.5, 2.5), 0.75, 90, 0.35, 0.625236),
        (4102, (2, 3), 0.6, 100, 0.3, 0.516032),
    ],
)
def test_a_region_that_runs_off_with_the_support(seed, shapes, cut, n, t, low):
    # The window cuts much away, and the data allow a support without end
    # whose failures are nearly all past it. The search's shapes run off
    # there, to where the square of one is no double: an OverflowError
    x = np.random.default_rng(seed).beta(*shapes, 300)
    x = x[x < cut][:n]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta4.fit(x, tr=cut)
        found = np.ravel(model.cb([t], on="sf", method="lr"))
    assert found == pytest.approx([low, 1.0], abs=2e-6)

    # A member with b far off and a small shape there: 1.55 and 1.77 in
    # deviance, for 3.84 allowed
    def nll(v):
        return _neg_ll(np.exp(v[0]), 2.0, x.min() - np.exp(v[1]), 1e6, x, cut)

    least, at = _least(nll, np.log([model.alpha, x.min() - model.a]))
    assert 2 * (least - model.neg_ll()) < CRIT - 2.0
    start = x.min() - np.exp(at[1])
    past = betaincc(np.exp(at[0]), 2.0, (t - start) / (1e6 - start))
    assert past > 0.9999999


def _moments(alpha, beta, a, b):
    total, size = alpha + beta, b - a
    variance = size**2 * alpha * beta / (total**2 * (total + 1))
    return a + size * alpha / total, variance


@pytest.mark.parametrize(
    "params", [(1.687, 2.41, 0.146, 0.905), (3.12, 7.96e6, 0.056, 2.13e6)]
)
def test_the_members_that_a_search_starts_from_as_well(params):
    # The same mean and variance, one end as it was, and the other at a set
    # distance: further off, or back from where a double ends
    mean, variance = _moments(*params)
    members = sp.Beta4._lr_far_members(params)
    assert len(members) == 6
    for member in members:
        assert min(member[:2]) > 0
        assert _moments(*member) == pytest.approx((mean, variance), rel=1e-6)
        moved = [k for k in (2, 3) if member[k] != params[k]]
        assert len(moved) == 1
        off = abs(member[moved[0]] - mean) / variance**0.5
        assert min(abs(off / k - 1) for k in (10, 100, 3000)) < 1e-9


@pytest.mark.parametrize(
    "params, given",
    [
        ((2.0, 1e200, 0.0, 1e200), 6),
        ((2.0, 3e307, 0.0, 1.7e308), 3),
        ((1e308, 1e308, -1e308, 1e308), 0),
        ((1.0, 2.0, -np.inf, 3.0), 0),
    ],
)
def test_the_members_from_as_far_as_a_double_goes(params, given):
    members = sp.Beta4._lr_far_members(params)
    assert len(members) == given
    for member in members:
        assert np.all(np.isfinite(member))
        assert min(member[:2]) > 0


def test_a_search_goes_on_from_an_answer_where_a_double_ends(monkeypatch):
    # The greatest survival at 0.496 in the region is that of the gamma the
    # family tends to, 0.80137. The search stopped on the boundary with b at
    # 2 million, and the way from there to each member nearer the data is
    # outside the region all along: none was started from, for 0.79523
    r = np.random.default_rng([2043, 905, 3])
    size, shapes = r.choice([80, 120, 200]), r.uniform(2.2, 4.5, 2)
    x = r.beta(*shapes, 12 * size)
    x = x[x < 0.735][:size]
    model = sp.Beta4.fit(x, tr=0.735)

    def psi(theta):
        alpha, beta, a, b = theta
        with np.errstate(over="ignore"):
            return float(logit(betaincc(alpha, beta, (0.496 - a) / (b - a))))

    region = model._lr_searches()
    coords, _ = region._lr_coords()
    search = region._psi_search_class(
        region,
        psi,
        [0, 1, 2, 3],
        CRIT,
        (-708.0, 708.0),
        region._lr_box(coords, [(None, None)] * 4),
    )
    stopped = np.array([1.13819511, 15.89010418, 3.4084899, 14.57141796])
    assert search.dev_u(stopped) == pytest.approx(CRIT, abs=1e-4)

    # (the shared search's answer given, for the time it takes)
    def shared(self, side):
        self.settled_at = stopped
        return self.psi_u(stopped)

    monkeypatch.setattr(EdgeStartSearch, "solve_side", shared)
    assert expit(shared(search, 1.0)) == pytest.approx(0.79523, abs=1e-4)
    assert expit(search.solve_side(1.0)) == pytest.approx(0.801372, abs=5e-5)
    at = search.theta_of(search.settled_at)
    dropped = 2 * (_neg_ll(*at, x, tr=0.735) - model.neg_ll())
    assert dropped == pytest.approx(CRIT, abs=1e-4)
