"""The GeneralizedGamma's proof of its maximum next to the Normal: the
shapes with ``|Q| <= _Q0`` bounded in ``Q`` itself, by the dual bound with
the profile's own multipliers (``_generalized_gamma_maximum._q_cells``).
Seeds were fixed before the first run."""

import math
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _generalized_gamma_maximum as G
from surpyval.utils.maximum_proof import PROVEN_WITHIN

mp = pytest.importorskip("mpmath")


def standardised(x):
    w = np.full(len(x), 1 / len(x))
    logs = np.log1p((x - x.min()) / x.min())
    y = logs - np.sum(w * logs)
    return y / np.sqrt(np.sum(w * y * y)), w


def log_normal(size, seed):
    rng = np.random.default_rng([20261230, size, seed])
    return np.exp(rng.normal(4, 0.5, size))


def fitted(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.GeneralizedGamma.fit(x)


def exact_c(Q):
    """(at the caller's precision: mp.diff raises it for its steps)"""
    Q = mp.mpf(Q)
    k = 1 / Q**2
    return mp.log(abs(Q)) + k * mp.log(k) - k - mp.loggamma(k)


@pytest.mark.parametrize(
    "Q", [-0.3, -0.099, -0.05, -1e-3, 1e-3, 0.05, 0.0999, 0.1, 0.3]
)
def test_the_constant_and_its_slope(Q):
    with mp.workdps(40):
        assert G._c(Q) == pytest.approx(float(exact_c(Q)), rel=1e-14)
        slope = mp.diff(exact_c, mp.mpf(Q))
        assert G._c1(Q) == pytest.approx(float(slope), rel=1e-10, abs=1e-15)


def test_the_curvature_of_the_constant_is_bounded():
    """``c'' <= -1/6 + Q^4/12`` for ``|Q| <= 0.5`` (Stirling's series, whose
    remainder alternates)."""
    with mp.workdps(40):
        for Q in np.r_[
            np.linspace(0.005, 0.5, 40), -np.linspace(0.005, 0.5, 40)
        ]:
            curve = mp.diff(exact_c, mp.mpf(Q), 2)
            assert curve <= mp.mpf(-1) / 6 + mp.mpf(Q) ** 4 / 12


@pytest.mark.parametrize("x", [-5.0, -0.5, -0.05, 0.0, 0.05, 0.5, 0.9])
def test_g2_rises_and_is_right(x):
    def g(z):
        if z == 0:
            return mp.mpf(1) / 2
        return (z + (1 - z) * mp.log(1 - z)) / z**2

    with mp.workdps(40):
        exact = mp.diff(g, mp.mpf(x) + (mp.mpf("1e-30") if x == 0 else 0), 2)
        assert G._g2(x) == pytest.approx(float(exact), rel=1e-12)
        assert G._g2(x) < G._g2(x + 0.01)


def profile_at(y, w, Q):
    """The profile a unit at the shape Q (|Q| > 0), by Newton's method."""
    v = y if Q > 0 else -y
    series = G._power_moments(v, w)
    beta, _ = G._best_beta(v, w, 1 / Q**2, series, abs(Q))
    D = G._moments(v, w, np.array([beta]), series)[0][0]
    return float(np.log(beta) + G._h(np.array([1 / Q**2]))[0] - D / Q**2)


def one_cell(y, w, Qa, Qb):
    sizes = G._power_moments(np.abs(y), w)
    branches = {
        s: (v, G._power_moments(v, w), float(v.min()), float(v.max()), sizes)
        for s, v in ((1, y), (-1, -y))
    }
    budget = G._Budget(10**6, len(y))
    W = math.fsum(w)
    off = 1e-13
    guess = {1: (0.0, 0.0), -1: (0.0, 0.0)}
    return G._q_cell(Qa, Qb, w, W, off, branches, guess, budget)


@pytest.mark.parametrize("Q", [-0.08, -0.01, -1e-4, 1e-4, 0.02, 0.09])
def test_a_q_cell_is_above_the_profile_in_it(Q):
    """And on a cell that shrinks to a point, the profile there: the bound
    with the profile's own multipliers is the profile (strong duality)."""
    y, w = standardised(log_normal(500, 0))
    width = 1e-3 * abs(Q)
    ceiling = one_cell(y, w, Q - width, Q + width)
    for q in np.linspace(Q - width, Q + width, 5):
        assert ceiling >= profile_at(y, w, q)
    tiny = one_cell(y, w, Q * (1 - 1e-9), Q * (1 + 1e-9))
    assert tiny == pytest.approx(profile_at(y, w, Q), abs=1e-10)


def test_the_centred_slope_keeps_its_digits_next_to_the_normal():
    """D' less the ages' weighted mean, from the moments: the weighted
    mean's rounding (1e-17 here) would be 1e-11 of D' at beta = 1e-6."""
    y, w = standardised(log_normal(2000, 1))
    series = G._power_moments(y, w)
    with mp.workdps(40):
        W = mp.fsum(mp.mpf(a) for a in w)
        mean = mp.fsum(mp.mpf(a) * mp.mpf(b) for a, b in zip(w, y)) / W
        for beta in (1e-6, 1e-3, 0.1):
            j = np.arange(1, G._TERMS)
            bj = beta**j
            R1 = np.sum(bj * (j + 1) * series[2 : G._TERMS + 1])
            S = np.sum(bj[1:] * series[2 : G._TERMS])
            D1 = (R1 - series[1] * S) / (1 + S)
            b = mp.mpf(beta)
            S0 = mp.fsum(
                mp.mpf(a) * mp.exp(b * mp.mpf(c)) for a, c in zip(w, y)
            )
            S1 = mp.fsum(
                mp.mpf(a) * mp.mpf(c) * mp.exp(b * mp.mpf(c))
                for a, c in zip(w, y)
            )
            exact = S1 / S0 - mean
            assert float(abs((D1 - exact) / exact)) < 1e-14


@pytest.mark.parametrize("size", [100, 1000, 10000])
def test_fits_next_to_the_normal_are_verified(size):
    """LogNormal ages: the fit's Q is next to 0, where the cells in beta
    were of the first order and the fit was "not proven"."""
    seen = 0
    for seed in range(4):
        x = log_normal(size, seed)
        if G.decide(x).exists is not True:
            continue
        model = fitted(x)
        seen += 1
        assert model.maximum == "verified", model.params
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    assert seen


def test_no_member_is_above_the_fit_plus_its_gap():
    """On fits next to the Normal, the profile, searched on both branches
    in 400 points and refined, is never above the fit plus maximum_gap."""
    from scipy.optimize import minimize_scalar

    for seed in range(6):
        x = log_normal(300, seed)
        model = fitted(x)
        if model.maximum != "verified":
            continue
        y, w = standardised(x)
        least = x.min()
        logs = np.log1p((x - least) / least)
        spread = np.sqrt(np.sum(w * (logs - np.sum(w * logs)) ** 2))
        fit, _ = G._fit_value(logs, w, least, spread, tuple(model.params))
        best = -0.5 * np.log(2 * np.pi) - 0.5
        for v in (y, -y):

            def p(b):
                return float(
                    np.log(b) + G._H_above(G._D(v, w, np.array([b])))[0]
                )

            grid = np.geomspace(1e-6, 30 / v.max(), 400)
            values = [p(b) for b in grid]
            i = int(np.argmax(values))
            low, high = grid[max(i - 1, 0)], grid[min(i + 1, 399)]
            found = minimize_scalar(
                lambda b: -p(b), bounds=(low, high), method="bounded"
            )
            best = max(best, -found.fun, max(values))
        assert (best - fit) * len(x) <= model.maximum_gap + 1e-9
