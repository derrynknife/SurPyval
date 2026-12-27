"""The log-likelihood of the plain families, against their definitions at
high precision (mpmath).

A fit can be no better than its likelihood. Here each kind of row (an exact
failure, a unit still running, one found failed, one that failed between two
ages) is put in each kind of window (none, a late entry, a last age, both), at
ages from where one unit in 1e60 has failed to where one in 1e60 is left,
and its log-likelihood held to ``WITHIN`` of the value worked out below. So
are laws of extreme shapes and scales, and a limited share, zeros, an offset
and a known hazard ratio.

What is below is written from the families' definitions, and uses nothing of
SurPyval's but the quantiles that place the ages. (The regressions have
theirs in ``univariate/regression/test_window_tails.py``.)
"""

import warnings
from typing import Any

import numpy as np
import pytest

import surpyval as sp

mp = pytest.importorskip("mpmath")

#: The most that a row's log-likelihood may be off by.
WITHIN = 1e-7
#: Enough that a unit in 1e60 keeps its digits next to 1.
DIGITS = 100
INF = np.inf


@pytest.fixture(autouse=True)
def _many_digits():
    with mp.workdps(DIGITS):
        yield


# -- the families: (F, S, f) at an age ----------------------------------------


def _hazard(H, h):
    return -mp.expm1(-H), mp.exp(-H), h * mp.exp(-H)


def _normal(z, slope):
    root = mp.sqrt(2)
    density = mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
    return mp.erfc(-z / root) / 2, mp.erfc(z / root) / 2, density * slope


def _odds(odds, slope):
    """From ``F / S`` and the slope of its log."""
    F, S = odds / (1 + odds), 1 / (1 + odds)
    return F, S, F * S * slope


def _gamma(y, a, slope):
    F = mp.gammainc(a, 0, y, regularized=True)
    S = mp.gammainc(a, y, mp.inf, regularized=True)
    f = mp.exp((a - 1) * mp.log(y) - y - mp.loggamma(a))
    return F, S, f * slope


def _beta(u, v, a, b, slope):
    """At ``u``, with ``v = 1 - u``."""
    F = mp.betainc(a, b, 0, u, regularized=True)
    S = mp.betainc(b, a, 0, v, regularized=True)
    return F, S, u ** (a - 1) * v ** (b - 1) / mp.beta(a, b) * slope


def _weibull(x, alpha, beta):
    H = (x / alpha) ** beta
    return _hazard(H, beta / x * H)


def _largest(x, mu, sigma):
    H = mp.exp((mu - x) / sigma)
    S, F, f = _hazard(H, H / sigma)
    return F, S, f


def _expo_weibull(x, alpha, beta, mu):
    F, S, f = _weibull(x, alpha, beta)
    log_F = mp.log1p(-S) if S < 0.5 else mp.log(F)
    F_mu = mp.exp(mu * log_F)
    return F_mu, -mp.expm1(mu * log_F), mu * F_mu * f / F


def _birnbaum_saunders(x, alpha, beta):
    up, down = mp.sqrt(x / beta), mp.sqrt(beta / x)
    return _normal((up - down) / alpha, (up + down) / (2 * alpha * x))


def _inverse_gaussian(x, mu, lam):
    q = mp.sqrt(lam / x)
    F, S, f = _normal(q * (x / mu - 1), q / x)
    more = mp.exp(2 * lam / mu) * _normal(-q * (x / mu + 1), 1)[0]
    return F + more, S - more, f


def _generalized_gamma(x, mu, sigma, Q):
    w, k = (mp.log(x) - mu) / sigma, 1 / Q**2
    y = k * mp.exp(Q * w)
    F, S, f = _gamma(y, k, abs(Q) * y / (sigma * x))
    return (F, S, f) if Q > 0 else (S, F, f)


def _generalized_f(x, mu, sigma, Q, P):
    """Prentice's (1975) parametrisation, as R's flexsurv has it."""
    delta = mp.sqrt(Q * Q + 2 * P)
    a = 2 / (Q * Q + 2 * P + Q * delta)
    b = 2 / (Q * Q + 2 * P - Q * delta)
    odds = a / b * mp.exp((mp.log(x) - mu) * delta / sigma)
    u, v = odds / (1 + odds), 1 / (1 + odds)
    return _beta(u, v, a, b, u * v * delta / (sigma * x))


def _two_stages(x, a, b):
    S = (b * mp.exp(-a * x) - a * mp.exp(-b * x)) / (b - a)
    f = a * b * (mp.exp(-a * x) - mp.exp(-b * x)) / (b - a)
    return 1 - S, S, f


#: Each family, and parameters: usual ones first, then far from usual.
FAMILIES: dict[str, tuple[Any, list]] = {
    "Exponential": (
        lambda x, rate: _hazard(rate * x, rate),
        [(0.1,), (1e6,)],
    ),
    "Weibull": (_weibull, [(10.0, 1.7), (1e-6, 0.2), (3e5, 45.0)]),
    "Rayleigh": (
        lambda x, s: _hazard(x * x / (2 * s * s), x / s**2),
        [(7.0,), (1e-5,)],
    ),
    "Gumbel": (
        lambda x, m, s: _hazard(mp.exp((x - m) / s), mp.exp((x - m) / s) / s),
        [(10.0, 3.0), (-1e4, 0.5)],
    ),
    "GumbelLEV": (_largest, [(10.0, 3.0), (-1e4, 0.5)]),
    "Normal": (
        lambda x, m, s: _normal((x - m) / s, 1 / s),
        [(10.0, 3.0), (-1e4, 0.5)],
    ),
    "LogNormal": (
        lambda x, m, s: _normal((mp.log(x) - m) / s, 1 / (s * x)),
        [(2.0, 0.6), (-20.0, 4.0), (12.0, 0.02)],
    ),
    "Logistic": (
        lambda x, m, s: _odds(mp.exp((x - m) / s), 1 / s),
        [(10.0, 2.0), (-1e4, 0.5)],
    ),
    "LogLogistic": (
        lambda x, a, b: _odds((x / a) ** b, b / x),
        [(10.0, 3.0), (1e-6, 0.3), (3e5, 45.0)],
    ),
    "Gamma": (
        lambda x, a, b: _gamma(b * x, a, b),
        [(2.5, 0.3), (0.05, 1e-4), (3e3, 2.0)],
    ),
    "Beta": (
        lambda x, a, b: _beta(x, 1 - x, a, b, 1),
        [(2.0, 3.5), (0.2, 0.3), (400.0, 90.0)],
    ),
    "Beta4": (
        lambda x, a, b, low, high: _beta(
            (x - low) / (high - low),
            (high - x) / (high - low),
            a,
            b,
            1 / (high - low),
        ),
        [(2.0, 3.5, 1.0, 9.0), (0.2, 0.3, -1e3, 1e3)],
    ),
    "Uniform": (
        lambda x, a, b: ((x - a) / (b - a), (b - x) / (b - a), 1 / (b - a)),
        [(2.0, 9.0)],
    ),
    "ExpoWeibull": (
        _expo_weibull,
        [(10.0, 1.4, 2.2), (3.0, 0.3, 20.0), (1e4, 9.0, 0.1)],
    ),
    "Gompertz": (
        lambda x, shape, rate: _hazard(
            rate / shape * mp.expm1(shape * x), rate * mp.exp(shape * x)
        ),
        [(0.2, 0.03), (3.0, 1e-12), (1e-5, 0.4)],
    ),
    "BirnbaumSaunders": (
        _birnbaum_saunders,
        [(0.7, 9.0), (0.01, 2e4), (20.0, 1e-3)],
    ),
    "InverseGaussian": (
        _inverse_gaussian,
        [(9.0, 20.0), (1e3, 0.5), (2.0, 4e3)],
    ),
    "GeneralizedGamma": (
        _generalized_gamma,
        [(2.0, 0.6, 0.7), (2.0, 0.6, -0.7), (5.0, 1.5, 0.1)],
    ),
    "GeneralizedF": (
        _generalized_f,
        [(2.0, 0.6, 0.5, 0.8), (5.0, 0.1, 1.5, 0.1)],
    ),
    "Hypoexponential": (_two_stages, [(0.2, 0.5), (1e-3, 4.0)]),
}


def _counted(of_whole):
    """A law of whole numbers, from its ``(F, S)`` at one of them."""
    return lambda x, *params: of_whole(int(x), *params)


#: The laws of counts: ``(F, S)`` at a whole number.
COUNTS: dict[str, tuple[Any, list]] = {
    "Poisson": (
        lambda k, mu: (
            mp.gammainc(k + 1, mu, mp.inf, regularized=True),
            mp.gammainc(k + 1, 0, mu, regularized=True),
        ),
        [(4.0,), (400.0,)],
    ),
    "Geometric": (
        lambda k, p: _hazard(-k * mp.log1p(-p), 0)[:2],
        [(0.2,), (1e-4,)],
    ),
    "NegativeBinomial": (
        # (of k - 1 failures before the r-th success)
        lambda k, r, p: (
            mp.betainc(r, k, 0, p, regularized=True),
            mp.betainc(k, r, 0, 1 - p, regularized=True),
        ),
        [(3.0, 0.3), (40.0, 0.05)],
    ),
    "DiscreteWeibull": (
        lambda k, q, beta: _hazard(-(mp.mpf(k) ** beta) * mp.log(q), 0)[:2],
        [(0.9, 1.3), (0.999, 0.6)],
    ),
    "BetaGeometric": (
        lambda k, a, b: (
            1 - mp.beta(a, b + k) / mp.beta(a, b),
            mp.beta(a, b + k) / mp.beta(a, b),
        ),
        [(2.0, 5.0), (8.0, 300.0)],
    ),
    "Discretize(LogNormal)": (
        lambda k, *p: FAMILIES["LogNormal"][0](mp.mpf(k), *p)[:2],
        [(2.0, 0.6)],
    ),
}


def _dist(name):
    if name == "Hypoexponential":
        return sp.Hypoexponential.fit([3.0, 5, 8, 2, 9], stages=2).dist
    if name.startswith("Discretize"):
        return sp.Discretize(sp.LogNormal)
    return getattr(sp, name)


# -- the likelihood -----------------------------------------------------------


class Law:
    """The chance of each row under a family at ``params`` with an offset
    ``gamma``, ``f0`` of the units failing at 0, a share ``p`` that fail at
    all, and a hazard ``hr`` times as high."""

    def __init__(self, at, params, support, counts, options, hr):
        self.at, self.counts = at, counts
        self.params = [mp.mpf(v) for v in params]
        self.low, self.high = (float(v) for v in support)
        self.gamma, self.f0, self.p = (mp.mpf(v) for v in options)
        self.hr = mp.mpf(hr)

    def _without_hr(self, t, just_before=False):
        """``(F, S)`` at ``t``, of all the units."""
        y = mp.mpf(float(t)) - self.gamma
        if y <= self.low and not (self.counts and y >= 0 and self.low < 0):
            F, S = mp.mpf(0), mp.mpf(1)
        elif y >= self.high:
            F, S = mp.mpf(1), mp.mpf(0)
        else:
            F, S = self.at(y, *self.params)[:2]
        zeros = self.f0 if (t > 0 if just_before else t >= 0) else mp.mpf(0)
        share = self.p - self.f0
        never = (1 - self.p) + (self.f0 - zeros)
        return zeros + share * F, never + share * S

    def sides(self, t, just_before=False):
        """The chances of a failure by ``t`` and of none (a window that
        opens at 0 holds the zeros: ``just_before``)."""
        if np.isinf(t):
            return (mp.mpf(0), mp.mpf(1))[:: 1 if t < 0 else -1]
        F, S = self._without_hr(t, just_before)
        log_S = mp.log1p(-F) if F < 0.5 else mp.log(S)
        return -mp.expm1(self.hr * log_S), mp.exp(self.hr * log_S)

    def log_density(self, x):
        f = self.at(mp.mpf(x) - self.gamma, *self.params)[2]
        S = self._without_hr(x)[1]
        return mp.log(self.hr * (self.p - self.f0) * f) + (
            self.hr - 1
        ) * mp.log(S)

    def log_chance(self, a, b):
        """From two :meth:`sides`: of a failure between them."""
        return mp.log(b[0] - a[0] if a[0] < 0.5 else a[1] - b[1])


def _ages(dist, params, support, gamma, counts):
    with np.errstate(all="ignore"):
        ages = [float(dist.qf(u, *params)) for u in (1e-60, 1e-8, 0.3)]
        ages += [float(dist.isf(u, *params)) for u in (0.2, 1e-12, 1e-60)]
    ages = dict.fromkeys(ages)
    if counts:
        return [v for v in ages if 1 <= v < 1e12]
    low, high = (float(v) for v in support)
    # (above the offset too, once it is added)
    first = low + gamma
    return [v + gamma for v in ages if v < high and v + gamma > first]


def _rows(law, ages):
    """``(x, c, tl, tr, its log-likelihood)`` for every kind of row in every
    kind of window."""
    before = not law.counts
    for i, x in enumerate(ages):
        at = law.sides(x)
        for tl in [-INF, *ages[max(0, i - 1) : i], *ages[: i > 1]]:
            opens = law.sides(tl, just_before=before)
            for tr in [INF, *ages[i + 1 : i + 2], *ages[i + 2 :][-1:]]:
                closes = law.sides(tr)
                window = law.log_chance(opens, closes)
                if law.counts:
                    exact = law.log_chance(law.sides(x - 1), at)
                else:
                    exact = law.log_density(x)
                yield x, 0, tl, tr, exact - window
                if tr > x:
                    yield x, 1, tl, tr, law.log_chance(at, closes) - window
                yield x, -1, tl, tr, law.log_chance(opens, at) - window
                until = [y for y in ages[i + 1 : i + 2] if y <= tr]
                if not law.counts and x < x * 1.001 < min(tr, law.high):
                    until.append(x * 1.001)
                for y in until:
                    inside = law.log_chance(at, law.sides(y))
                    yield [x, y], 2, tl, tr, inside - window


def _held(name, at, params, options=(0.0, 0.0, 1.0), hr=1.0, counts=False):
    dist = _dist(name)
    support = dist.support
    if name in ("Uniform", "Beta4"):
        support = params[-2:]
    law = Law(at, params, support, counts, options, hr)
    rows = list(_rows(law, _ages(dist, params, support, options[0], counts)))
    assert len(rows) > 10

    def value(rows):
        x, c, tl, tr, _ = zip(*rows)
        x = [v if isinstance(v, list) else [v, v] for v in x]
        data = sp.SurpyvalData(x=x, c=c, tl=tl, tr=tr)
        return -float(dist._neg_ll_func(data, *params, *options, hr=hr))

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for row in rows:
            assert abs(value([row]) - float(row[-1])) <= WITHIN, row
        # (and together, where one row's age can stand in for another's)
        total = float(mp.fsum(row[-1] for row in rows))
        assert abs(value(rows) - total) <= WITHIN * len(rows)


@pytest.mark.parametrize(
    "name, params",
    [(name, params) for name in FAMILIES for params in FAMILIES[name][1]],
)
def test_every_kind_of_row_and_window(name, params):
    _held(name, FAMILIES[name][0], params)


@pytest.mark.parametrize(
    "name, params",
    [(name, params) for name in COUNTS for params in COUNTS[name][1]],
)
def test_counts(name, params):
    """A window far in the upper tail was the difference of two chances of
    a failure next to 1: 2e-5 to 2e-4 off where one in 1e12 was left, and
    infinite where one in 1e17 was."""
    _held(name, _counted(COUNTS[name][0]), params, counts=True)


@pytest.mark.parametrize(
    "options",
    [
        (0.0, 0.0, 0.4),
        (0.0, 0.3, 1.0),
        (0.0, 0.2, 0.7),
        (25.0, 0.0, 1.0),
        (25.0, 0.0, 0.6),
    ],
    ids=["share", "zeros", "both", "offset", "offset and share"],
)
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_with_an_offset_a_share_or_zeros(name, options):
    at, params = FAMILIES[name]
    _held(name, at, params[0], options)


@pytest.mark.parametrize("name", ["Geometric", "DiscreteWeibull"])
def test_counts_with_a_share(name):
    at, params = COUNTS[name]
    _held(name, _counted(at), params[0], (0.0, 0.0, 0.7), counts=True)


@pytest.mark.parametrize(
    "options, hr",
    [
        ((0.0, 0.0, 1.0), 2.5),
        ((0.0, 0.0, 1.0), 0.1),
        ((0.0, 0.2, 0.7), 1.7),
        ((0.0, 0.0, 0.6), 40.0),
    ],
    ids=["higher", "lower", "share and zeros", "share, much higher"],
)
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_with_a_known_hazard_ratio(name, options, hr):
    """With a share, a window far out was the difference of two logs next
    to that of the units that never fail: 1e-4 off, then infinite."""
    at, params = FAMILIES[name]
    _held(name, at, params[0], options, hr)


def test_the_families_are_all_here():
    """Every distribution on its own but the ones named."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    public = {
        fitter.name
        for fitter in (getattr(sp, name) for name in dir(sp))
        if isinstance(fitter, ParametricFitter)
    }
    aliases = {"Galton", "Gauss"}
    # (no lifetimes with rows and windows)
    others = {
        "Bernoulli",
        "Binomial",
        "FixedEventProbability",
        "ExactEventTime",
    }
    assert public - aliases - others == {*FAMILIES, *COUNTS} - {
        "Discretize(LogNormal)"
    }


def test_one_count_far_out_does_not_carry_the_fit_away():
    """Beside 300 counts of mean 5, one known only to lie between 45 and
    60. Its chance was the difference of two that both round to 1, so any
    mean under 9.8 was given no likelihood, and the fit stopped there."""
    counts = np.random.default_rng(2).poisson(5, 300).astype(float)
    x = [[v, v] for v in counts] + [[45.0, 60.0]]
    model = sp.Poisson.fit(x, c=[0] * 300 + [2])
    assert model.maximum == "verified"
    # the mean where its slope is 0, the far one counted as its expected
    # value given where it lies
    mu = mp.mpf(float(model.params[0]))
    chance = [mu**k / mp.factorial(k) for k in range(46, 61)]
    far = mp.fsum(k * v for k, v in zip(range(46, 61), chance))
    mean = (counts.sum() + far / mp.fsum(chance)) / 301
    assert abs(mu - mean) < 1e-5
