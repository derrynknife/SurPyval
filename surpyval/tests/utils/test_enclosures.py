"""The ranges of ``utils.enclosures`` hold the exact values, worked out by
mpmath to 60 digits, of each function and of its first two derivatives, and
are not much wider than they have to be."""

import numpy as np
import pytest

from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv, Jet

mp = pytest.importorskip("mpmath")

DIGITS = 60


def _bump(x):
    return mp.exp(-x) / (1 + mp.exp(-x)) ** 2


def _hazard(z):
    return mp.npdf(z) / mp.ncdf(z)


# (function, value, slope, second derivative, where to try it)
FUNCTIONS = {
    "exp": (en.exp, mp.exp, mp.exp, mp.exp, (-700, 700)),
    "expm1": (en.expm1, mp.expm1, mp.exp, mp.exp, (-40, 40)),
    "log": (
        en.log,
        mp.log,
        lambda x: 1 / x,
        lambda x: -1 / x**2,
        ("log", -200, 200),
    ),
    "log1p": (
        en.log1p,
        mp.log1p,
        lambda x: 1 / (1 + x),
        lambda x: -1 / (1 + x) ** 2,
        ("log", -30, 200),
    ),
    "log1mexp": (
        en.log1mexp,
        # (log1p keeps the digits of a value of 1e-70)
        lambda x: (mp.log(-mp.expm1(-x)) if x < 1 else mp.log1p(-mp.exp(-x))),
        lambda x: 1 / mp.expm1(x),
        lambda x: -1 / (mp.expm1(x) * -mp.expm1(-x)),
        ("log", -40, 6),
    ),
    "softplus": (
        en.softplus,
        lambda x: mp.log1p(mp.exp(x)),
        lambda x: 1 / (1 + mp.exp(-x)),
        _bump,
        (-100, 100),
    ),
    "log_ndtr": (
        en.log_ndtr,
        lambda z: mp.log(mp.ncdf(z)),
        _hazard,
        lambda z: -_hazard(z) * (_hazard(z) + z),
        (-60, 12),
    ),
    "gammaln": (
        en.gammaln,
        mp.loggamma,
        mp.digamma,
        lambda x: mp.psi(1, x),
        ("log", -20, 15),
    ),
    "log1p_ratio": (
        en.log1p_ratio,
        lambda y: mp.log1p(y) / y,
        lambda y: (1 / (1 + y) - mp.log1p(y) / y) / y,
        lambda y: (-1 / (1 + y) ** 2 - 2 * (1 / (1 + y) - mp.log1p(y) / y) / y)
        / y,
        ("log", -25, 20),
    ),
    "exp_ratio": (
        en.exp_ratio,
        lambda y: -mp.expm1(-y) / y,
        lambda y: (mp.exp(-y) + mp.expm1(-y) / y) / y,
        lambda y: (-mp.exp(-y) - 2 * (mp.exp(-y) + mp.expm1(-y) / y) / y) / y,
        ("log", -25, 6),
    ),
}


def _points(where, rng, size):
    if where[0] == "log":
        return np.exp(rng.uniform(where[1], where[2], size))
    return rng.uniform(where[0], where[1], size)


def _parts(f, lo, hi):
    out = f(Jet(Iv(lo, hi), {0: Iv(1.0)}))
    return out.v, out.g[0], out.h[0, 0]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_holds_the_exact_value_at_a_number(name):
    f, *exact, where = FUNCTIONS[name]
    x = _points(where, np.random.default_rng(1), 300)
    with mp.workdps(DIGITS):
        for part, true in zip(_parts(f, x, x), exact):
            for i, xi in enumerate(x):
                value = true(mp.mpf(float(xi)))
                assert mp.mpf(float(part.lo[i])) <= value
                assert value <= mp.mpf(float(part.hi[i]))
                if mp.fabs(value) > 1e-290:
                    width = float(part.hi[i]) - float(part.lo[i])
                    assert width <= 1e-10 * max(1, float(mp.fabs(value)))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_holds_every_value_over_a_range(name):
    f, *exact, where = FUNCTIONS[name]
    rng = np.random.default_rng(2)
    a, b = _points(where, rng, 60), _points(where, rng, 60)
    # half of them wide, half narrow
    b[::2] = a[::2] + 0.03 * (b[::2] - a[::2])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    with mp.workdps(DIGITS):
        for part, true in zip(_parts(f, lo, hi), exact):
            for i in range(lo.size):
                low, high = mp.mpf(float(lo[i])), mp.mpf(float(hi[i]))
                for s in np.r_[0.0, rng.uniform(size=6), 1.0]:
                    value = true(low + (high - low) * mp.mpf(float(s)))
                    assert mp.mpf(float(part.lo[i])) <= value
                    assert value <= mp.mpf(float(part.hi[i]))


def test_the_gamma_functions_lowest_point():
    out = en.gammaln(Iv(np.array([1.2]), np.array([1.9])))
    with mp.workdps(DIGITS):
        lowest = mp.loggamma(mp.findroot(mp.digamma, 1.46))
    assert out.lo[0] <= lowest
    assert float(lowest) - out.lo[0] < 1e-14


def test_arithmetic_holds_the_exact_value():
    from fractions import Fraction

    rng = np.random.default_rng(3)
    a, b = (
        rng.normal(size=500) * 10.0 ** rng.integers(-9, 9, 500)
        for _ in range(2)
    )
    x, y = Iv(a), Iv(b)
    pairs = [
        (x + y, lambda p, q: p + q),
        (x - y, lambda p, q: p - q),
        (x * y, lambda p, q: p * q),
        (x / y, lambda p, q: p / q),
        (x.square(), lambda p, q: p * p),
    ]
    for found, exact in pairs:
        for i in range(a.size):
            value = exact(Fraction(a[i]), Fraction(b[i]))
            assert Fraction(float(found.lo[i])) <= value
            assert value <= Fraction(float(found.hi[i]))


def test_arithmetic_over_ranges():
    rng = np.random.default_rng(4)
    ends = np.sort(rng.normal(size=(4, 2000, 2)), axis=-1)
    x, y = Iv(*np.moveaxis(ends[0], -1, 0)), Iv(*np.moveaxis(ends[1], -1, 0))
    for _ in range(20):
        p = x.lo + rng.uniform(size=2000) * (x.hi - x.lo)
        q = y.lo + rng.uniform(size=2000) * (y.hi - y.lo)
        assert np.all((x + y).holds(p + q))
        assert np.all((x - y).holds(p - q))
        assert np.all((x * y).holds(p * q))
        assert np.all((x / y).holds(p / q))
        assert np.all(x.square().holds(p * p))


def test_infinite_ends():
    whole = Iv(-np.inf, np.inf)
    zero = Iv(0.0)
    assert (whole * zero).lo == 0 or (whole * zero).lo > -1e-300
    assert (whole * zero).hi < 1e-300
    assert Iv(0.0, 2.0).inverse().hi == np.inf
    assert Iv(0.0, 2.0).inverse().lo <= 0.5
    assert Iv(-1.0, 2.0).inverse().lo == -np.inf
    nothing = en.log(Iv(-2.0, -1.0))
    assert nothing.lo == nothing.hi == -np.inf
    some = en.log(Jet(Iv(-2.0, 1.0), {0: Iv(1.0)}))
    assert some.v.lo == -np.inf and some.g[0].hi == np.inf
    assert some.h[0, 0].lo == -np.inf
    # A row that cannot happen anywhere in the box takes the sum with it
    total = Iv(np.array([-np.inf, 3.0]), np.array([-np.inf, 5.0])).sum()
    assert total.hi < -1e200


@pytest.mark.parametrize("size", [1, 7, 4096, 4097, 9000])
def test_sums_hold_the_exact_sum(size):
    from fractions import Fraction

    rng = np.random.default_rng(size)
    x = rng.normal(size=size) * 10.0 ** rng.integers(-8, 8, size)
    total = Iv(x).sum()
    exact = sum(map(Fraction, x.tolist()))
    assert Fraction(float(total.lo)) <= exact <= Fraction(float(total.hi))
    starts = np.unique(np.r_[0, rng.integers(0, size, 5)])
    groups = Iv(x).groups(starts)
    for k, part in enumerate(np.split(x, starts[1:])):
        exact = sum(map(Fraction, part.tolist()))
        assert Fraction(float(groups.lo[k])) <= exact
        assert exact <= Fraction(float(groups.hi[k]))


def test_derivatives_of_a_likelihood():
    """The derivatives of a formula with every operation in it, against
    mpmath's numerical ones to 60 digits."""

    def formula(a, b, c, m):
        u = m.log(a * b + 2) - c / a + (1 - b) * (a - c * c)
        return m.exp(-u * u / 9) * b + 1 / (a + m.exp(c)) - a * a * b

    class Ours:
        log, exp = staticmethod(en.log), staticmethod(en.exp)

    rng = np.random.default_rng(5)
    at = rng.uniform(0.5, 2.0, (3, 12))
    jets = [Jet(Iv(at[i]), {i: Iv(1.0)}) for i in range(3)]
    out = formula(*jets, Ours)
    with mp.workdps(DIGITS):
        for j in range(at.shape[1]):
            point = tuple(mp.mpf(float(v)) for v in at[:, j])

            def exact(a, b, c):
                return formula(a, b, c, mp)

            found = [((0, 0, 0), out.v)]
            for i in range(3):
                n = [0, 0, 0]
                n[i] = 1
                found.append((tuple(n), out.g[i]))
            for (i, k), h in out.h.items():
                n = [0, 0, 0]
                n[i] += 1
                n[k] += 1
                found.append((tuple(n), h))
            assert len(found) == 10
            for n, part in found:
                value = mp.diff(exact, point, n) if any(n) else exact(*point)
                slack = mp.mpf(10) ** -14 * (1 + mp.fabs(value))
                assert part.lo[j] - slack <= value <= part.hi[j] + slack
                assert part.hi[j] - part.lo[j] < 1e-11


def test_between_and_powers():
    a, b = np.array([-9.0, -1.0, 6.0]), np.array([-8.5, 2.0, 6.5])
    out = en.log_ndtr_between(Iv(a), Iv(b))
    p = en.power(Iv(b + 10), Iv(a))
    with mp.workdps(DIGITS):
        for i in range(3):
            lo, hi = mp.mpf(a[i]), mp.mpf(b[i])
            exact = mp.log(mp.ncdf(-lo) - mp.ncdf(-hi))
            assert out.lo[i] <= exact <= out.hi[i]
            assert out.hi[i] - out.lo[i] < 1e-9
            assert p.lo[i] <= (hi + 10) ** lo <= p.hi[i]


def test_a_power_of_two_parameters_down_to_0():
    """``x ** p`` over boxes in both, some with ``x`` from 0 on: its value
    and derivatives, wherever the exact ones have a bound."""
    rng = np.random.default_rng(6)
    n = 60
    lo = np.where(np.arange(n) % 2, 0.0, np.exp(rng.uniform(-4, 1, n)))
    hi = lo + np.exp(rng.uniform(-5, 1, n))
    a = np.exp(rng.uniform(-1.5, 1.5, n))
    b = a + np.exp(rng.uniform(-5, 0, n))
    x = Jet(Iv(lo, hi), {0: Iv(1.0)})
    p = Jet(Iv(a, b), {1: Iv(1.0)})
    out = en.power(x, p)
    only_x, only_p = en.power(x, Iv(a)), en.power(Iv(lo, hi), p)
    parts = [
        (out.v, lambda x, p: x**p),
        (out.g[0], lambda x, p: p * x ** (p - 1)),
        (out.g[1], lambda x, p: x**p * mp.log(x)),
        (out.h[0, 0], lambda x, p: p * (p - 1) * x ** (p - 2)),
        (out.h[0, 1], lambda x, p: x ** (p - 1) * (1 + p * mp.log(x))),
        (out.h[1, 1], lambda x, p: x**p * mp.log(x) ** 2),
    ]
    finite = 0
    with mp.workdps(DIGITS):
        for i in range(n):
            for s, t in np.r_[
                rng.uniform(size=(6, 2)), [[1e-9, 0.0], [1.0, 1.0]]
            ]:
                xi = lo[i] + mp.mpf(s) * (mp.mpf(hi[i]) - lo[i])
                pi = a[i] + mp.mpf(t) * (mp.mpf(b[i]) - a[i])
                for part, true in parts:
                    assert part.lo[i] <= true(xi, pi) <= part.hi[i]
                    finite += bool(np.isfinite(part.hi[i]) and lo[i] == 0)
                assert only_x.v.lo[i] <= xi ** mp.mpf(a[i]) <= only_x.v.hi[i]
                assert only_p.g[1].lo[i] <= xi**pi * mp.log(xi)
                assert xi**pi * mp.log(xi) <= only_p.g[1].hi[i]
    assert finite > 500


@pytest.mark.parametrize("starts", [None, [0, 1, 5]])
def test_the_log_of_a_sum(starts):
    """Against the sum written out, to 60 digits, over boxes and at points."""
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=9) * 3, rng.normal(size=9)
    lo = rng.normal(size=(30, 2))
    hi = lo + np.exp(rng.uniform(-12, 0, (30, 2)))

    def formula(p, m, x, y):
        return p[0] * p[1] * x + m.exp(p[1]) * y

    def out(lo, hi):
        p = [
            Jet(Iv(lo[:, i : i + 1], hi[:, i : i + 1]), {i: Iv(1.0)})
            for i in range(2)
        ]
        return en.log_sum_exp(formula(p, en, x, y), starts)

    wide, point = out(lo, hi), out(lo, lo)
    runs = np.split(np.arange(9), [] if starts is None else starts[1:])
    keys = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    with mp.workdps(DIGITS):
        for r, rows in enumerate(runs):

            def exact(a, b):
                return mp.log(
                    sum(mp.exp(formula((a, b), mp, x[k], y[k])) for k in rows)
                )

            for k in range(30):
                inner = lo[k] + rng.uniform(size=2) * (hi[k] - lo[k])
                for part, at in ((point, lo[k]), (wide, lo[k]), (wide, inner)):
                    found = [part.v, part.g[0], part.g[1]]
                    found += [part.h[0, 0], part.h[0, 1], part.h[1, 1]]
                    at = tuple(mp.mpf(float(a)) for a in at)
                    for n, f in zip(keys, found):
                        value = mp.diff(exact, at, n) if any(n) else exact(*at)
                        slack = mp.mpf(10) ** -14 * (1 + mp.fabs(value))
                        assert f.lo[k, r] - slack <= value
                        assert value <= f.hi[k, r] + slack
                        if part is point:
                            assert f.hi[k, r] - f.lo[k, r] < 1e-10


def test_the_normal_between_two_points_far_out():
    """Both in one tail, near and far apart, on either side."""
    a = np.array([8.0, 30.0, 30.0, 200.0, -30.1, -200.5, 5.0])
    b = a + np.array([1e-6, 0.1, 50.0, 1e-3, 0.1, 0.5, 1e-9])
    out = en.log_ndtr_between(
        Jet(Iv(a), {0: Iv(1.0)}), Jet(Iv(b), {1: Iv(1.0)})
    )
    with mp.workdps(DIGITS):
        for i in range(a.size):
            # (erfc keeps its digits far out, from the side of the tail)
            near, far = sorted(abs(mp.mpf(v)) for v in (a[i], b[i]))
            root = mp.sqrt(2)
            mass = (mp.erfc(near / root) - mp.erfc(far / root)) / 2
            exact = mp.log(mass)
            assert out.v.lo[i] - 1e-20 <= exact <= out.v.hi[i] + 1e-20
            assert out.v.hi[i] - out.v.lo[i] < 1e-5
            slope = -mp.npdf(mp.mpf(a[i])) / mass
            assert out.g[0].lo[i] <= slope * (1 - mp.mpf(10) ** -20)
            assert slope * (1 + mp.mpf(10) ** -20) <= out.g[0].hi[i]
