"""The quick search for a likelihood-ratio bound, asked before the others
(``surpyval/_likelihood_ratio/quick.py``): its ends, its refusals, and what
the searches after it keep to."""

import warnings

import numpy as np
import pytest
from scipy import ndimage

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.quick import NotQuick, extreme, own_state
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
    RegionProblem,
)

CRIT = 3.841458820694124


def region(nll, k=2, cov=None):
    names = ["a", "b", "c", "d"][:k]
    cov = np.eye(k) if cov is None else cov
    at = np.zeros(k)
    return LikelihoodRegion(nll, at, names, [(None, None)] * k, set(), cov)


def quickly(searches, psi, way, free=(0, 1)):
    with own_state(searches):
        return extreme(searches, psi, list(free), CRIT, way)[0]


def heard(call):
    """What it gives, and its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return np.asarray(out, dtype=float), [str(w.message) for w in caught]


def regression(n=60):
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(n, 2))
    x = 20 * rng.weibull(2, n) * np.exp(-0.2 * Z[:, 0])
    end = rng.uniform(15, 60, n)
    return sp.WeibullPO.fit(np.minimum(x, end), Z, c=(x > end).astype(int))


def test_the_ends_of_an_ellipse():
    cov = np.array([[2.0, 0.6], [0.6, 0.5]])
    H = np.linalg.inv(cov)
    searches = region(lambda t: 0.5 * t @ H @ t, cov=cov)
    a = np.array([1.0, -2.0])
    for way in (-1.0, 1.0):
        end = way * np.sqrt(CRIT * a @ cov @ a)
        found = quickly(searches, lambda t: 3 + a @ t, way)
        assert found == pytest.approx(3 + end, rel=1e-8)
        assert quickly(searches, 1, way) == pytest.approx(
            way * np.sqrt(CRIT * 0.5), rel=1e-8
        )


def misleading(kind, rng):
    """Half a deviance whose region is no ellipse."""
    bend, bump, wave, often, turn = rng.uniform(
        [0, 0, 0, 0.5, 0], [1.2, 0.6, 0.45, 4, 6.3]
    )

    def F(t):
        x, y = t[0], t[1]
        r2 = x * x + y * y
        if kind == "banana":
            return 0.5 * x * x + 0.5 * (y - bend * x * x) ** 2
        if kind == "waves":
            both = np.sin(often * x + turn) * np.sin(often * y)
            return 0.5 * r2 * (1 + wave * both)
        if kind == "bulge":
            off = (x - 1.8 * np.cos(turn)) ** 2 + (y - 1.8 * np.sin(turn)) ** 2
            return 0.5 * r2 - bump * np.exp(-off / 0.3) * r2
        return 0.5 * r2 * (1 + wave * np.cos(3 * np.arctan2(y, x) + turn))

    return F


@pytest.mark.parametrize("kind", ["banana", "waves", "bulge", "lobes"])
def test_no_end_of_a_misleading_region_is_short(kind):
    """Beside a fine grid of the piece that holds the estimate. Taken from
    one start, 18 ends of 720 were short."""
    rng = np.random.default_rng(0)
    axis = np.linspace(-9, 9, 901)
    grid = np.meshgrid(axis, axis, indexing="ij")
    answered = 0
    for _ in range(25):
        F = misleading(kind, rng)
        d = rng.normal(size=2)
        d, bent = d / np.linalg.norm(d), rng.uniform(-0.4, 0.4)

        def psi(t):
            across = d[1] * t[0] - d[0] * t[1]
            return d[0] * t[0] + d[1] * t[1] + bent * across**2

        pieces = ndimage.label(F(grid) <= CRIT / 2)[0]
        there = psi(grid)[pieces == pieces[450, 450]]
        h, e = 1e-4, np.eye(2) * 1e-4
        H = [
            [
                (F(a + b) - F(a - b) - F(b - a) + F(-a - b)) / (4 * h * h)
                for b in e
            ]
            for a in e
        ]
        searches = region(F, cov=np.linalg.inv(H))
        for way in (-1.0, 1.0):
            try:
                found = quickly(searches, psi, way)
            except NotQuick:
                continue
            answered += 1
            assert way * found >= np.max(way * there) - 0.05
    assert answered > 10


def test_a_likelihood_above_the_fits_is_noticed():
    """On the edge along the first axis: there is no answer, and the bound is
    the other searches' own."""

    def F(t):
        hole = np.exp(-((t[0] - 1.9) ** 2 + t[1] ** 2) / 0.05)
        return 0.5 * (t @ t) - 4.0 * hole

    with pytest.raises(NotQuick, match="above the fit's"):
        quickly(region(F), 0, 1.0)


def test_an_open_side_is_left_to_the_walk(monkeypatch):
    """The deviance never comes to the critical value on the way up."""

    def F(t):
        a = (
            0.5 * t[0] ** 2
            if t[0] < 0
            else 1.5 * (1 - np.exp(-(t[0] ** 2) / 3))
        )
        return a + 0.5 * t[1] ** 2

    from surpyval._likelihood_ratio.profile import profile_bounds

    def ask():
        return profile_bounds(region(F), "a", 0.05, "two-sided")

    found, said = heard(ask)
    assert np.isinf(found[1])
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_quick", False)
    before, warned = heard(ask)
    np.testing.assert_array_equal(found, before)
    assert said == warned


def test_a_fit_beside_a_better_limit_is_left_to_the_searches():
    """The region is measured from the family's limit, a power law."""
    rng = np.random.default_rng(1)
    x = [20 * rng.weibull(2, 40), 60 * rng.weibull(5, 20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ExpoWeibull.fit(np.concatenate(x))
    found, said = heard(lambda: model.cb([20.0], on="sf", method="lr"))
    np.testing.assert_allclose(found, [[0.58004, 0.77476]], atol=1e-5)
    assert len(said) == 1 and "short of the region's extreme" in said[0]


def test_what_was_asked_before_changes_nothing():
    """To the last bit, in any order and by any way."""
    asks = {
        "coef_0": lambda m: m.param_cb("coef_0", method="lr"),
        "beta": lambda m: m.param_cb("beta", method="lr", bound="upper"),
        "sf": lambda m: m.cb([12.0, 20.0], [[0.5, 0]], on="sf", method="lr"),
        "qf": lambda m: m.quantile_cb([0.1], [[0.5, 0]], method="lr"),
    }
    alone = {name: ask(regression()) for name, ask in asks.items()}
    for order in (list(asks), list(asks)[::-1]):
        model = regression()
        for name in order:
            np.testing.assert_array_equal(asks[name](model), alone[name])


def test_the_searches_after_a_refusal_are_as_if_never_asked(monkeypatch):
    """Where the quick search gives up part of the way, the bounds are
    today's to the last bit."""
    from surpyval._likelihood_ratio import quick

    def bounds():
        model = regression(30)
        return [
            model.cb([12.0], [[0.5, 0]], on="sf", method="lr"),
            model.param_cb("beta", method="lr"),
        ]

    with monkeypatch.context() as patch:
        patch.setattr(LikelihoodRatioSearches, "_lr_quick", False)
        before = bounds()

    def refuse(*_):
        raise NotQuick("at the last check")

    monkeypatch.setattr(quick, "_ends_there", refuse)
    for found, old in zip(bounds(), before, strict=True):
        np.testing.assert_array_equal(found, old)


def test_a_familys_own_way_comes_first():
    class Own(LikelihoodRegion):
        def _lr_quick_end(self, psi, free, crit, way):
            return (7.0, self.params) if way > 0 else None

    own = Own(
        lambda t: 0.5 * t @ t, [0.0], ["a"], [(None, None)], set(), [[1]]
    )
    assert quickly(own, 0, 1.0, [0]) == 7.0
    assert quickly(own, 0, -1.0, [0]) == pytest.approx(-np.sqrt(CRIT))


def test_a_functions_own_slope_and_a_scale_of_its_own():
    H = np.array([[3.0, 1.0], [1.0, 2.0]])
    asked = [0]

    def psi(t):
        asked[0] += 1
        return np.sinh(t[0]) + t[1]

    searches = region(lambda t: 0.5 * t @ H @ t)
    searches.hess_inv = None
    plain = quickly(searches, psi, 1.0)
    before, asked[0] = asked[0], 0
    psi.gradient = lambda t: np.array([np.cosh(t[0]), 1.0])
    assert quickly(searches, psi, 1.0) == pytest.approx(plain, rel=1e-8)
    assert asked[0] < before


def test_the_likelihoods_that_a_bound_costs(monkeypatch):
    calls = [0]
    whole = RegionProblem.full_neg_ll

    def counted(self, theta):
        calls[0] += 1
        return whole(self, theta)

    monkeypatch.setattr(RegionProblem, "full_neg_ll", counted)
    found = regression().param_cb("coef_0", method="lr")
    quick, calls[0] = calls[0], 0
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_quick", False)
    before = regression().param_cb("coef_0", method="lr")
    np.testing.assert_allclose(found, before, rtol=1e-7)
    assert 0 < 3 * quick < calls[0]
