"""The Gamma at ages so near 0 that the rate times the age is too small for a
double (#2499). The chance to have failed there was taken as 0, though at a
shape of 0.003 it is 0.09 or more; it is held against 50 digits."""

import warnings

import numpy as np
import pytest
from autograd import grad, hessian
from scipy import special

import surpyval as sp
from surpyval.utils.surpyval_data import SurpyvalData

#: Shape, rate, age: the product is 0 or has lost its digits. (The square of
#: the rate has not: a second slope in it is one over that.)
FAR = [
    (0.0029, 8.5e-62, 1e-300),
    (0.0029, 1.0, 1e-320),
    (1e-9, 2e-100, 1e-210),
    (0.4, 1e-30, 1e-290),
    (3.0, 1e-140, 1e-190),
]

AGES = [1e-300, 1e-200, 1e-100, 1.0]
#: One set of each kind of row
ROWS = {
    "running": {"x": AGES, "c": [1, 0, 0, 1]},
    "found failed": {"x": AGES, "c": [-1, 0, 0, 1]},
    "range": {
        "x": [[1e-300, 1e-290], [1e-200] * 2, [1e-100] * 2, [1.0] * 2],
        "c": [2, 0, 0, 1],
    },
    "late entry": {
        "x": [1e-280, 1e-200, 1e-100, 1.0],
        "c": [0, 0, 0, 1],
        "tl": [1e-300, 0.0, 1e-290, 0.0],
    },
    "window": {
        "x": [1e-290, 1e-200, 1e-100, 1.0],
        "c": [0, 0, 0, 1],
        "tl": [1e-300, 1e-300, 0.0, 0.0],
        "tr": [1e-250, np.inf, np.inf, np.inf],
    },
}


def _failed(mp, shape, y):
    return mp.gammainc(shape, 0, y, regularized=True)


def _log_likelihood(mp, rows, shape, rate, factors=(1, 1, 1, 1)):
    """At 50 digits, each row's rate times its factor."""
    n = len(rows["c"])
    x = [np.broadcast_to(v, 2) for v in rows["x"]]
    left, right = rows.get("tl", [0.0] * n), rows.get("tr", [np.inf] * n)
    a, total = mp.mpf(shape), mp.mpf(0)
    for (low, high), c, tl, tr, factor in zip(
        x, rows["c"], left, right, factors
    ):
        b = mp.mpf(rate) * factor

        def F(age, b=b):
            return 1 if np.isinf(age) else _failed(mp, a, b * mp.mpf(age))

        if c == 0:
            t = mp.mpf(low)
            total += a * mp.log(b) - mp.loggamma(a) + (a - 1) * mp.log(t)
            total -= b * t
        else:
            ends = {1: (low, np.inf), -1: (0.0, low), 2: (low, high)}[c]
            total += mp.log(F(ends[1]) - F(ends[0]))
        total -= mp.log(F(tr) - F(tl))
    return float(total)


def _data(kind):
    return {
        k: v if k == "c" else np.array(v, dtype=float)
        for k, v in ROWS[kind].items()
    }


@pytest.mark.parametrize("shape, rate, age", FAR)
def test_the_functions_against_50_digits(shape, rate, age):
    mp = pytest.importorskip("mpmath")
    with mp.workdps(50):
        F = _failed(mp, mp.mpf(shape), mp.mpf(rate) * mp.mpf(age))
        want = [F, 1 - F, mp.log1p(-F), -mp.log1p(-F), mp.log(F)]
        want = [float(v) for v in want]
    G = sp.Gamma
    for x in (age, np.array([1.0, age])):
        got = [
            np.ravel(f(x, shape, rate))[-1]
            for f in (G.ff, G.sf, G.log_sf, G.Hf, G.log_ff)
        ]
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)
    # (and the others of the array are as they are alone)
    pair = np.array([1.0, age])
    for f in (G.ff, G.log_sf, G.log_ff):
        assert f(pair, shape, rate)[0] == f(pair[:1], shape, rate)[0]


@pytest.mark.parametrize("shape, rate, age", FAR[:4])
@pytest.mark.parametrize("name", ["log_sf", "log_ff"])
def test_the_slopes_against_50_digits(name, shape, rate, age):
    mp = pytest.importorskip("mpmath")
    x = np.array([age, 1.0])

    def tail(p):
        return getattr(sp.Gamma, name)(x, p[0], np.exp(p[1]))[0]

    with mp.workdps(50):

        def exact(a, log_b):
            F = _failed(mp, a, mp.exp(log_b) * mp.mpf(age))
            return mp.log(F) if name == "log_ff" else mp.log1p(-F)

        at = mp.mpf(shape), mp.mpf(np.log(rate))
        # (in shares of the shape, for the steps of the differences)
        by_share = [
            mp.diff(lambda s, t: exact(at[0] * (1 + s), t), (0, at[1]), k)
            for k in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
        ]
        want = [float(v) for v in by_share]
    p = np.array([shape, np.log(rate)])
    g, H = grad(tail)(p), hessian(tail)(p)
    got = [
        g[0] * shape,
        g[1],
        H[0, 0] * shape**2,
        H[0, 1] * shape,
        H[1, 1],
    ]
    # (what is left of the log's own second slopes is rounding)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kind", ROWS)
@pytest.mark.parametrize("shape, rate", [(0.0029, 8.5e-62), (0.02, 1e-40)])
def test_every_kind_of_row(kind, shape, rate):
    mp = pytest.importorskip("mpmath")
    rows = _data(kind)
    model = sp.Gamma.from_params([shape, rate])
    with mp.workdps(50):
        want = _log_likelihood(mp, rows, shape, rate)
    data = SurpyvalData(**rows)
    got = -sp.Gamma._neg_ll_func(data, *model.params, 0.0, 0.0, 1.0)
    assert got == pytest.approx(want, abs=1e-9)


def test_a_fit_is_the_best_there_is():
    # It ended elsewhere, not verified, 0.09 too high in what it said of
    # itself and 0.009 below this
    mp = pytest.importorskip("mpmath")
    rows = _data("running")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gamma.fit(**rows)
    assert model.maximum in ("verified", "not proven")
    np.testing.assert_allclose(model.params[0], 0.00314938, rtol=1e-4)
    with mp.workdps(50):
        here = _log_likelihood(mp, rows, *model.params)
        assert model.log_likelihood == pytest.approx(here, abs=1e-9)
        for by in (0.99, 1.01):
            a, b = model.params
            assert _log_likelihood(mp, rows, a * by, b) < here
            assert _log_likelihood(mp, rows, a, b * by**100) < here


@pytest.mark.parametrize("kind", ["found failed", "range", "late entry"])
def test_an_accelerated_life_too(kind):
    # Its factor times the age is out of range before the rate is seen
    mp = pytest.importorskip("mpmath")
    rows, Z = _data(kind), np.array([[0.0], [1.0], [0.5], [-0.3]])
    at = [0.0037, 1.6e-11, 480.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GammaAFT.fit(Z=Z, **rows)
        fitted = -model.neg_ll()
    with mp.workdps(50):
        for params, got in (
            (model.params, fitted),
            (at, None),
        ):
            shape, rate, coefficient = (mp.mpf(float(v)) for v in params)
            factors = [mp.exp(coefficient * mp.mpf(z)) for z in Z[:, 0]]
            if got is not None:
                want = _log_likelihood(mp, rows, shape, rate, factors)
                assert got == pytest.approx(want, abs=1e-8)
                continue
            for z, factor in zip(Z, factors):
                y = rate * factor * mp.mpf(1e-300)
                want = float(mp.log1p(-_failed(mp, shape, y)))
                got = -sp.GammaAFT.Hf(np.array([1e-300]), z[None], *params)
                np.testing.assert_allclose(got, want, rtol=1e-11)


@pytest.mark.parametrize(
    "log_shape", [-690.0, -691.5, -709.7, -709.79, -735.0]
)
def test_a_shape_next_to_0(log_shape):
    """``Gamma(alpha)`` is ``1 / alpha`` there, and ``S`` is ``alpha E_1(y)``.
    From 5.6e-309 down the density and ``F`` were 0, and the odds model made
    of them had a likelihood that no data can have (#2532)."""
    x, shape, rate = np.array([0.3, 2.0, 9.0]), np.exp(log_shape), 0.7
    tail = np.log(shape) + np.log(special.exp1(rate * x))
    # (a shape below 2.2e-308 has fewer digits)
    rtol = {"rtol": 1e-12}
    np.testing.assert_allclose(sp.Gamma.log_sf(x, shape, rate), tail, **rtol)
    density = np.log(shape) - np.log(x) - rate * x
    np.testing.assert_allclose(
        sp.Gamma.log_df(x, shape, rate), density, **rtol
    )
    assert np.all(np.abs(sp.Gamma.log_ff(x, shape, rate)) < 1e-298)
