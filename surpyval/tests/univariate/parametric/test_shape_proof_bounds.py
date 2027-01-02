"""Each bound of the proofs for the GeneralizedGamma, the ExpoWeibull and the
GeneralizedF by itself, against members (or laws) inside its own region: a
fit's own proof can hide a bound that is too low. Seeds were fixed before the
first run."""

import numpy as np
import pytest

from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric import _generalized_f_maximum as F
from surpyval.univariate.parametric import _generalized_gamma_censored as G
from surpyval.univariate.parametric import _shape_profile as P


def rows_of(seed):
    """Twelve rows of every kind, with weights from 0.2 to 6, the first
    failure sometimes far below the others."""
    rng = np.random.default_rng([20261248, seed])
    x = np.exp(rng.normal(0, 1, 12))
    if seed % 3 == 0:
        x[0] = x.min() * 10 ** rng.uniform(-3, -0.5)
    low, high = x.copy(), x.copy()
    kind = rng.integers(0, 4, 12) if seed % 2 else np.zeros(12, int)
    kind[:3] = 0
    high[kind == 1] = np.inf
    low[kind == 2] = -np.inf
    high[kind == 3] *= rng.uniform(1.01, 3)
    return P.scaled(low, high, rng.uniform(0.2, 6, 12)).rows, rng


def best(law, rows, shapes):
    """Members' values, less rounding, and where they are."""
    n = len(shapes)
    middle = float(np.mean(np.r_[rows.x, rows.r, rows.l, rows.s, rows.e]))
    top = P.climb(law, rows, shapes, np.ones(n), np.full(n, middle))
    return P.or_less(top.value - top.error), top


@pytest.fixture(autouse=True)
def quiet():
    with np.errstate(all="ignore"):
        yield


@pytest.mark.parametrize("seed", range(12))
def test_between_two_shapes(seed):
    """Wide cells, whose inside is known by eight members each."""
    rows, _ = rows_of(seed)
    tried = 0
    for law, cells, shapes in (
        (G._LAW, G._cells, np.geomspace(8, 0.25, 41)),
        (G._LAW, G._cells, -np.geomspace(8, 0.25, 41)),
        (E.LAW, E._known_low, np.linspace(-5, 1.5, 41)),
        (E.LAW, E._known_high, np.linspace(0, 12, 41)),
    ):
        low, top = best(law, rows, shapes)
        every = slice(None, None, 8)
        s = P.shapes(
            law, rows, shapes[every], top.rho[every], top.a[every], 3e-4
        )
        if law is G._LAW:
            up = cells(rows.units, s)
        else:
            up = E._cells(rows.units, s, cells)
        for j in range(1, 6):
            if np.isfinite(up[j]):
                tried += 1
                assert up[j] >= np.max(low[8 * j - 8 : 8 * j + 1]) - 1e-9
    assert tried >= 15


def test_beyond_a_large_mu():
    tried = 0
    for seed in range(12):
        rows, _ = rows_of(seed)
        for L in (15.0, 20.0, 45.0):
            shapes = np.r_[L, L * np.array([1.05, 1.3, 2, 4, 10])]
            low, top = best(E.LAW, rows, shapes)
            up = E._beyond(rows, L, float(top.rho[0]), float(top.a[0]))
            if np.isfinite(up):
                tried += 1
                assert up >= np.max(low) - 1e-9
    assert tried >= 18


@pytest.mark.parametrize("seed", range(12))
def test_next_to_the_normal(seed):
    rows, rng = rows_of(seed)
    half = 10 ** rng.uniform(-3, -1.1, 6)
    middle = rng.choice([-1, 1], 6) * rng.uniform(half, 0.25 - half)
    _, top = best(G._LAW, rows, middle)
    ends = (middle - half, middle + half)
    up = G._near_normal(rows, ends, top.rho, top.a, 3e-4)[0]
    for i in range(6):
        inside = np.linspace(ends[0][i], ends[1][i], 9)
        assert up[i] >= np.max(best(G._LAW, rows, inside)[0]) - 1e-9


def two_tailed(rows, p, rate, peak):
    """The log-likelihood of the law with two exponential tails."""

    def parts(y):
        z = rate * (y - peak)
        below = (1 - p) * np.exp(p * np.minimum(z, 0))
        above = p * np.exp(-(1 - p) * np.maximum(z, 0))
        log_g = np.log(rate * p * (1 - p))
        log_g = log_g + np.where(z < 0, p * z, -(1 - p) * z)
        return log_g, z, below, above

    log_g = parts(rows.x)[0]
    out = np.sum(rows.n_x * log_g)
    _, z, below, above = parts(rows.r)
    out += np.sum(rows.n_r * np.log(np.where(z > 0, above, 1 - below)))
    _, z, below, above = parts(rows.l)
    out += np.sum(rows.n_l * np.log(np.where(z > 0, 1 - above, below)))
    _, z1, b1, a1 = parts(rows.s)
    _, z2, b2, a2 = parts(rows.e)
    inside = np.where(z1 > 0, a1 - a2, np.where(z2 < 0, b2 - b1, 1 - a2 - b1))
    return out + np.sum(rows.n_i * np.log(inside))


def wide_rows(seed):
    """Failures and intervals up to thirty times as long as the age that they
    begin at: some hold the corner of a law with two tails."""
    rng = np.random.default_rng([20261250, seed])
    low = np.exp(rng.normal(0, 1, 12))
    high = low * (1 + 10 ** rng.uniform(-3, 1.5, 12))
    high[:3] = low[:3]
    return P.scaled(low, high, rng.integers(1, 7, 12)).rows, rng


@pytest.mark.parametrize("rows_from", [rows_of, wide_rows])
@pytest.mark.parametrize("seed", range(6))
def test_the_laws_with_two_tails(seed, rows_from):
    """What bounds them at one share ``p``, from the smallest ``s`` tried and
    the next, against the laws on a grid of places and rates."""
    rows, rng = rows_from(seed)
    x = rng.uniform(-2.5, 2.5, 3)
    _, top = best(G._LAW, rows, np.zeros(1) + 0.01)
    start = np.repeat(top.rho, 3), np.repeat(top.a, 3)
    up = np.minimum(
        F._along(rows, x, 1e9, start), F._along(rows, x, -1e9, start)
    )
    for i in range(3):
        p = 1 / (1 + np.exp(-x[i]))
        values = [
            two_tailed(rows, p, rate, peak)
            for peak in np.r_[rows.x, np.linspace(-3, 3, 61)]
            for rate in np.geomspace(0.3, 30, 60)
        ]
        assert up[i] >= np.nanmax(values) - 1e-9
