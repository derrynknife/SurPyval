"""The copulas' log-likelihoods in mpmath, written from their definitions and
sharing nothing with the package: ``row(name, code_u, code_v, u, v, theta)``,
with an interval as a pair. The rows are differences of ``C`` and of its
derivative, taken with enough digits that the cancellation costs nothing."""

import functools

import mpmath as mp

mp.mp.dps = 60


def C(name, u, v, t):
    if u <= 0 or v <= 0:
        return mp.mpf(0)
    if u >= 1:
        return v
    if v >= 1:
        return u
    if name == "Clayton":
        return u * v if t == 0 else (u**-t + v**-t - 1) ** (-1 / t)
    if name == "Gumbel":
        return mp.exp(-(((-mp.log(u)) ** t + (-mp.log(v)) ** t) ** (1 / t)))
    if name == "Joe":
        a, b = (1 - u) ** t, (1 - v) ** t
        return 1 - (a + b - a * b) ** (1 / t)
    if name == "Frank":
        if t == 0:
            return u * v
        return (
            -mp.log1p(mp.expm1(-t * u) * mp.expm1(-t * v) / mp.expm1(-t)) / t
        )
    if name == "AMH":
        return u * v / (1 - t * (1 - u) * (1 - v))
    raise ValueError(name)


def Cu(name, u, v, t):
    """dC/du."""
    if v <= 0:
        return mp.mpf(0)
    if v >= 1:
        return mp.mpf(1)
    if name == "Clayton":
        if t == 0:
            return v
        return u ** (-t - 1) * (u**-t + v**-t - 1) ** (-1 / t - 1)
    if name == "Gumbel":
        x, y = -mp.log(u), -mp.log(v)
        A = (x**t + y**t) ** (1 / t)
        return mp.exp(-A) * (A / x) ** (1 - t) / u
    if name == "Joe":
        a, b = (1 - u) ** t, (1 - v) ** t
        return (a + b - a * b) ** (1 / t - 1) * (1 - b) * (1 - u) ** (t - 1)
    if name == "Frank":
        if t == 0:
            return v
        p, q = mp.expm1(-t * u), mp.expm1(-t * v)
        return (p + 1) * q / (mp.expm1(-t) + p * q)
    if name == "AMH":
        return v * (1 - t * (1 - v)) / (1 - t * (1 - u) * (1 - v)) ** 2
    raise ValueError(name)


def density(name, u, v, t):
    if name == "Clayton":
        s = 1 if t == 0 else (u**-t + v**-t - 1) ** (-1 / t - 2)
        return s if t == 0 else (1 + t) * (u * v) ** (-t - 1) * s
    if name == "Gumbel":
        x, y = -mp.log(u), -mp.log(v)
        A = (x**t + y**t) ** (1 / t)
        return (
            mp.exp(-A) * (x * y) ** (t - 1) * A ** (1 - 2 * t) * (A + t - 1)
        ) / (u * v)
    if name == "Joe":
        a, b = 1 - u, 1 - v
        A = a**t + b**t - (a * b) ** t
        return (a * b) ** (t - 1) * A ** (1 / t - 2) * (t - 1 + A)
    if name == "Frank":
        if t == 0:
            return mp.mpf(1)
        e = mp.expm1(-t)
        S = e + mp.expm1(-t * u) * mp.expm1(-t * v)
        return -t * e * mp.exp(-t * (u + v)) / S**2
    if name == "AMH":
        a, b = 1 - u, 1 - v
        D = 1 - t * a * b
        # d/dv of v (1 - t b)/D^2
        return ((1 - 2 * t * b + t) * D - 2 * v * (1 - t * b) * t * a) / D**3
    raise ValueError(name)


def _score(p):
    return _score_at(p, mp.mp.prec)


@functools.lru_cache(maxsize=10000)
def _score_at(p, bits):
    return mp.sqrt(2) * mp.erfinv(2 * p - 1)


def _gauss(kind, u, v, t):
    a, b = _score(u), _score(v)
    s = mp.sqrt(1 - t * t)
    if kind == "density":
        return (
            mp.exp(-(t * t * (a * a + b * b) - 2 * t * a * b) / (2 * s * s))
            / s
        )
    return mp.ncdf((b - t * a) / s)


def row(name, a, b, u, v, t):
    """The log-likelihood of a row with censoring codes ``a`` and ``b``."""
    ends = []
    for c, x in ((a, u), (b, v)):
        if c == 2:
            ends.append(tuple(map(mp.mpf, x)))
        else:
            x = mp.mpf(x)
            ends.append({0: x, -1: (mp.mpf(0), x), 1: (x, mp.mpf(1))}[c])
    t = mp.mpf(t)
    U, V = ends
    if name == "Gaussian":
        if a == 0 and b == 0:
            return mp.log(_gauss("density", U, V, t))
        if b == 0:
            U, V, a, b = V, U, b, a
        if a != 0:
            raise ValueError("no two censored series here")

        def h(x):
            if x in (0, 1):
                return x
            return _gauss("h", U, x, t)

        if V[1] == 1:  # (the complement by itself: 1 less it loses it)
            c, d = _score(U), _score(V[0])
            return mp.log(mp.ncdf((t * c - d) / mp.sqrt(1 - t * t)))
        return mp.log(h(V[1]) - h(V[0]))
    if a == 0 and b == 0:
        return mp.log(density(name, U, V, t))
    if a == 0:
        return mp.log(Cu(name, U, V[1], t) - Cu(name, U, V[0], t))
    if b == 0:
        return mp.log(Cu(name, V, U[1], t) - Cu(name, V, U[0], t))
    return mp.log(
        C(name, U[1], V[1], t)
        - C(name, U[0], V[1], t)
        - C(name, U[1], V[0], t)
        + C(name, U[0], V[0], t)
    )
