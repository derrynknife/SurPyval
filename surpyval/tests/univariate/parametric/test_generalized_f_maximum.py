"""Whether a GeneralizedF has a maximum (``_generalized_f_maximum``): the
bounds of its proof against searches of their own, and its answers. Seeds were
fixed before the first run."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _generalized_f_maximum as F
from surpyval.univariate.parametric import _shape_profile as P
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric.distributions._laplace_limit import (
    _rows,
    best_laplace,
    laplace_log_likelihood,
)
from surpyval.univariate.parametric.distributions.generalized_f import _shapes

GF = sp.GeneralizedF


def sample(seed):
    """Lives whose logs have two exponential tails or lighter ones, half of
    the samples with running units."""
    rng = np.random.default_rng([20261235, seed])
    size = (60, 150)[seed % 2]
    z = rng.logistic(size=size)
    if seed % 3 == 0:
        z = np.log(rng.gamma(0.7, size=size) / rng.gamma(0.9, size=size))
    x, c = np.exp(2 + 0.4 * z), np.zeros(size, int)
    if seed % 4 > 1:
        end = np.exp(2 + 0.8 * rng.logistic(size=size))
        x, c = np.minimum(x, end), (x > end).astype(int)
    return sp.SurpyvalData(x, c)


def fitted(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GF._fit_from_surpyval_data(data, how="MLE")


def seen(data):
    return P.scaled(*failure_ranges(GF, data)[:3])


def on_the_ages(data, value):
    """A log-likelihood on the scaled log ages as one of the ages."""
    exact = data.c == 0
    n, x = data.n[exact], data.x[exact]
    return value - np.sum(n * np.log(x)) - n.sum() * np.log(seen(data).spread)


def two_tails(data):
    """The best law with two exponential tails that the package finds: its
    log-likelihood of the ages."""
    value = laplace_log_likelihood(_rows(data), *best_laplace(data))[0]
    exact = data.c == 0
    return value - np.sum(data.n[exact] * np.log(data.x[exact]))


@pytest.mark.parametrize(
    "s1, s2", [(0.7, 1.9), (0.02, 0.03), (12.0, 3.0), (1.2e-4, 8.9e-5)]
)
def test_the_tails(s1, s2):
    """Against the integral of the density in 30 digits, into tails where
    the other one is a power: one read as 1 there made a log-likelihood 2.7
    too high."""
    mp = pytest.importorskip("mpmath")
    law, x = F._TwoShapes(s1 + s2), np.log(s1 / s2)
    _, _, mean, sd = law._of(np.array([x]))
    for z in (-3.0 / s1, -50.0, -2.0, 0.5, 40.0, 2.0 / s2):
        w = (np.array([z]) - mean) / sd
        log_s, log_f = law.tails(w, np.array([x]))
        with mp.workdps(30):
            a, b, z = mp.mpf(s1), mp.mpf(s2), mp.mpf(z)

            def below(a, b, z):
                # int e^{a t} (1 + e^t)^-(a + b) from -inf, by its series
                # where e^t < 1/2, the rest by quadrature
                turn = min(z, mp.mpf(-1))
                out = mp.exp(a * turn) / a
                out *= mp.hyp2f1(a + b, a, a + 1, -mp.exp(turn))
                if z > turn:
                    cuts = [turn] + [v for v in (0, 5, 20, 60) if turn < v < z]
                    out += mp.quad(
                        lambda t: (
                            mp.exp(a * t - (a + b) * mp.log1p(mp.exp(t)))
                            if t < 0
                            else mp.exp(
                                -b * t - (a + b) * mp.log1p(mp.exp(-t))
                            )
                        ),
                        [*cuts, z],
                    )
                return out

            total = mp.beta(a, b)
            if z < 0:
                f = below(a, b, z) / total
                right = mp.log1p(-f), mp.log(f)
            else:
                s = below(b, a, -z) / total
                right = mp.log(s), mp.log1p(-s)
            assert abs(log_s[0] - right[0]) <= 1e-11 * abs(right[0]) + 1e-14
            assert abs(log_f[0] - right[1]) <= 1e-11 * abs(right[1]) + 1e-14


@pytest.mark.parametrize("seed", range(8))
def test_the_laws_with_two_tails_are_below_their_bound(seed):
    """The best that the package's own search finds is not above the bound,
    asked for 0.05 above it, and the bound is found."""
    data = sample(seed)
    found = two_tails(data)
    rows = seen(data).rows
    scaled = found - on_the_ages(data, 0.0)
    shown = F.two_tails(rows, scaled + 0.05)
    assert shown is not None
    assert scaled - 1e-7 <= shown < scaled + 0.05
    assert F.two_tails(rows, scaled - 0.01) is None


@pytest.mark.parametrize("seed", range(8))
def test_a_member_above_every_limit_shows_a_maximum(seed):
    """``True`` only where the fit beats the best law with two tails and the
    best GeneralizedGamma that the package finds; and the value it is judged
    by is the fitter's."""
    data = sample(seed)
    model = fitted(data)
    s = seen(data)
    value = F._value(s.rows, s, model.params)
    if np.isfinite(value):
        assert on_the_ages(data, value) == pytest.approx(
            model.log_likelihood, abs=1e-6
        )
    said = F.exists(s, model.params)
    assert said.exists in (True, None)
    if said.exists:
        assert model.log_likelihood > two_tails(data)
        gamma = GF._gg_fit(data)
        assert model.log_likelihood > -gamma._neg_ll


def test_the_shapes_are_the_familys():
    """``_value`` reads ``(Q, P)`` as the family does."""
    x = np.array([1.0, 2.0, 3.0, 5.0, 9.0])
    data = sp.SurpyvalData(x)
    for params in ([1.0, 0.7, 0.5, 1.0], [1.2, 0.4, -1.5, 0.3]):
        s = seen(data)
        value = on_the_ages(data, F._value(s.rows, s, params))
        assert value == pytest.approx(np.sum(np.log(GF.df(x, *params))))
        _, s1, s2 = _shapes(*(np.float64(v) for v in params[2:]))
        assert s1 > 0 and s2 > 0


def test_the_tails_keep_their_digits_or_say_nothing():
    """Small shapes far out, where ``expit(z)`` is next to 1 and the tail is
    still falling: they were out by up to 1e-3 of the log. Each is within what
    the proof allows of the value in 60 digits, or is no number."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261247)
    given = 0
    with mp.workdps(60):
        for i in range(600):
            s = (0.0015, 0.0125, 0.1, 0.8, 30.0, 1500.0)[i % 6]
            law, x = F._TwoShapes(s), np.array([rng.uniform(-6, 6)])
            s1, s2, mean, sd = (float(v[0]) for v in law._of(x))
            w = np.array([(rng.uniform(-45, 45) - mean) / sd])
            z = mp.mpf(float(mean + sd * w[0]))
            low = mp.betainc(s1, s2, 0, 1 / (1 + mp.exp(-z)), regularized=True)
            high = mp.betainc(s2, s1, 0, 1 / (1 + mp.exp(z)), regularized=True)
            for got, this, rest in zip(
                law.tails(w, x), (high, low), (low, high)
            ):
                if not np.isfinite(got[0]):
                    continue
                exact = mp.log(this) if this < 0.5 else mp.log1p(-rest)
                assert abs(got[0] - exact) <= law.tail * (1 + abs(exact))
                given += 1
    assert given > 1000
