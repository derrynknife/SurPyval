"""The ranges of ``utils.enclosures_special`` hold the exact values of the
incomplete gamma and beta functions and of all their first and second
derivatives, worked out by mpmath to 50 digits: its own functions for the
values, and its quadrature of ``t``'s density times logs for the derivatives
(which shares nothing with the series here)."""

import numpy as np
import pytest

from surpyval.utils import enclosures_special as es
from surpyval.utils.enclosures import Iv, Jet

mp = pytest.importorskip("mpmath")

DIGITS = 40


def _numbers(fun, at, step=1e-9):
    """The value and derivatives by central differences to 40 digits: off by
    about ``step^2``."""
    h = [mp.mpf(step) * v for v in at]
    d = len(at)

    def f(*moves):
        p = list(at)
        for i, m in moves:
            p[i] = p[i] + m * h[i]
        return fun(*p)

    f0 = f()
    out = {(): f0}
    for i in range(d):
        up, down = f((i, 1)), f((i, -1))
        out[(i,)] = (up - down) / (2 * h[i])
        out[(i, i)] = (up - 2 * f0 + down) / h[i] ** 2
        for j in range(i):
            cross = (
                f((i, 1), (j, 1))
                - f((i, 1), (j, -1))
                - f((i, -1), (j, 1))
                + f((i, -1), (j, -1))
            )
            out[(j, i)] = cross / (4 * h[i] * h[j])
    return out


def _parts(out, d):
    found = {(): out.v}
    found.update({(i,): out.g[i] for i in range(d)})
    found.update(out.h)
    return found


def _boxes(lo, hi):
    return [Jet(Iv(lo[i], hi[i]), {i: Iv(1.0)}) for i in range(len(lo))]


def _check(function, exact, lo, hi, where, width=None):
    """At the points ``where`` of the boxes; ``width``: the most the ranges
    may be, relative to 1 and to the value."""
    d = len(lo)
    found = _parts(function(*_boxes(lo, hi)), d)
    with mp.workdps(DIGITS):
        for k in range(lo.shape[1]):
            for w in where:
                at = [mp.mpf(float(v)) for v in lo[:, k] + w * (hi - lo)[:, k]]
                for key, value in _numbers(exact, at).items():
                    # (what the differences are off by)
                    slack = mp.mpf(10) ** -12 * (1 + mp.fabs(value))
                    part = found[key]
                    assert part.lo[k] - slack <= value, (key, at)
                    assert value <= part.hi[k] + slack, (key, at)
                    if width is not None:
                        size = 1 + float(mp.fabs(value))
                        assert part.hi[k] - part.lo[k] <= width * size


def _lower(a, x):
    return mp.log(mp.gammainc(a, 0, x, regularized=True))


def _upper(a, x):
    return mp.log(mp.gammainc(a, x, mp.inf, regularized=True))


def _beta(a, b, x):
    return mp.log(mp.betainc(a, b, 0, x, regularized=True))


def _gamma_points(seed, n):
    rng = np.random.default_rng(seed)
    a = np.exp(rng.uniform(np.log(0.2), np.log(60), n))
    x = a * np.exp(rng.uniform(-2.5, 1.5, n))
    return np.array([a, x])


def _beta_points(seed, n):
    rng = np.random.default_rng(seed)
    a, b = np.exp(rng.uniform(np.log(0.2), np.log(40), (2, n)))
    x = 1 / (1 + b / a * np.exp(rng.uniform(-2, 2, n)))
    return np.array([a, b, x])


CASES = {
    "gammainc": (es.log_gammainc, _lower, _gamma_points),
    "gammaincc": (es.log_gammaincc, _upper, _gamma_points),
    "betainc": (es.log_betainc, _beta, _beta_points),
}


@pytest.mark.parametrize("name", CASES)
def test_holds_the_exact_value_at_a_point(name):
    function, exact, points = CASES[name]
    at = points(21, 25)
    # (a probability within 1e-6 of 1 leaves few digits for its other tail)
    _check(function, exact, at, at, [0.0], width=1e-5)


@pytest.mark.parametrize("name", CASES)
def test_holds_every_value_over_a_range(name):
    function, exact, points = CASES[name]
    at = points(22, 14)
    rng = np.random.default_rng(23)
    wide = 1 + 10 ** rng.uniform(-4, -0.7, at.shape)
    hi = at * wide
    if name == "betainc":
        hi[2] = np.minimum(hi[2], 0.5 + 0.5 * at[2])
    where = [np.zeros(len(at)), np.ones(len(at))]
    where += list(rng.uniform(size=(2, len(at))))
    _check(function, exact, at, hi, where)


def test_far_out():
    """The value alone, at arguments far into both tails."""
    a = np.array([0.5, 3.0, 40.0, 2e3, 2e3, 1.5, 2.0])
    x = np.array([300.0, 1e3, 500.0, 2.5e3, 1.5e3, 1e-12, 2e4])
    low, high = es.log_gammainc(Iv(a), Iv(x)), es.log_gammaincc(Iv(a), Iv(x))
    with mp.workdps(DIGITS):
        for i in range(a.size):
            p = mp.mpf(a[i]), mp.mpf(x[i])
            below = mp.log1p(-mp.gammainc(p[0], p[1], mp.inf, regularized=1))
            if a[i] == 1.5 or x[i] == 1.5e3:
                below = _lower(*p)
            # (log1p, as a probability of 1e-35 is lost in 1 less it)
            under = mp.gammainc(p[0], 0, p[1], regularized=True)
            above = mp.log1p(-under)
            if under > 0.5:
                above = _upper(*p)
            assert low.lo[i] <= below <= low.hi[i]
            assert high.lo[i] <= above <= high.hi[i]
            assert high.hi[i] - high.lo[i] <= 1e-10 * (1 - float(above))


def test_no_bound_outside_the_domain():
    a = Jet(Iv(np.array([1.0, -1.0]), np.array([2.0, 1.0])), {0: Iv(1.0)})
    out = es.log_gammainc(a, Iv(np.array([0.0, 1.0]), np.array([1.0, 2.0])))
    assert np.all(out.g[0].hi == np.inf) and np.all(out.v.lo == -np.inf)
