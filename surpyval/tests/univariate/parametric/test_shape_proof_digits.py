"""The proofs for the GeneralizedGamma and the ExpoWeibull where digits are
easily lost: one or two failures up to 1e12 times younger or older than the
others, or counted once beside 100,000 of each. Every value is held against
the definition in 60 digits. Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric import _generalized_f_maximum as F
from surpyval.univariate.parametric import _generalized_gamma_censored as G
from surpyval.univariate.parametric import _shape_profile as P
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

FAR = (1e-6, 1e6, 1e-12, 1e12, 1e-3, 1e3)


def generalized_gamma(w, Q):
    """The density, and the chances past ``w`` and up to it."""
    k = 1 / Q**2
    g = k * mp.exp(Q * w)
    log_f = mp.log(abs(Q)) + k * mp.log(k) - mp.loggamma(k) + k * Q * w - g
    low = mp.gammainc(k, 0, g, regularized=True)
    high = mp.gammainc(k, g, mp.inf, regularized=True)
    return (log_f, high, low) if Q > 0 else (log_f, low, high)


def expo_weibull(w, lam):
    """The same, ``w = h (z - z_m)`` as the module places it."""
    h, z_m = (mp.mpf(float(v[0])) for v in E._place(np.array([float(lam)])))
    z = w / h + z_m
    v = mp.exp(z)
    log_1 = mp.log(-mp.expm1(-v)) if v < 1 else mp.log1p(-mp.exp(-v))
    log_big_f = mp.exp(lam) * log_1
    log_f = lam - mp.log(h) + z - v + log_big_f - log_1
    return log_f, -mp.expm1(log_big_f), mp.exp(log_big_f)


FAMILIES = {
    "GeneralizedGamma": (generalized_gamma, G, G._LAW, sp.GeneralizedGamma),
    "ExpoWeibull": (expo_weibull, E, E.LAW, sp.ExpoWeibull),
}
SHAPES = {
    "GeneralizedGamma": (-6, -1, -0.15, 0.04, 0.3, 1.7, 20),
    "ExpoWeibull": (-6, -1, 0.5, 3, 9, 30),
}


def exact(law, rows, at):
    """The log-likelihood at ``(shape, rho, a)`` in 60 digits."""
    shape, rho, a = (mp.mpf(float(v)) for v in at)

    def of(y):
        return law(rho * mp.mpf(float(y)) - a, shape)

    out = mp.mpf(0)
    for y, n in zip(rows.x, rows.n_x):
        out += float(n) * (of(y)[0] + mp.log(rho))
    for y, n in zip(rows.r, rows.n_r):
        out += float(n) * mp.log(of(y)[1])
    for y, n in zip(rows.l, rows.n_l):
        out += float(n) * mp.log(of(y)[2])
    for s, e, n in zip(rows.s, rows.e, rows.n_i):
        first, last = of(s), of(e)
        out += float(n) * mp.log(max(first[1] - last[1], last[2] - first[2]))
    return out


def sample(i):
    """Eight units, the first or the first two ``FAR`` from the others:
    failures, with running units, or intervals."""
    rng = np.random.default_rng([20261242, i])
    x = rng.weibull(1.5, 8) * 10
    low, high = x.copy(), x.copy()
    far = 1 + i // 18 % 2
    if i % 3 == 1:
        high[-3:] = np.inf
    if i % 3 == 2:
        low = np.floor(x) + 0.01
        high = low + 1
    low[:far] = high[:far] = x[:far] * FAR[i // 3 % 6]
    if i % 6 == 5:
        high[0] = low[0] * 1.001
    if i % 6 == 1:
        low[3] = -np.inf
    return low, high


@pytest.mark.parametrize("name", FAMILIES)
def test_the_rounding_is_within_its_bound(name):
    law, _, fast, _ = FAMILIES[name]
    checked = 0
    with mp.workdps(60), np.errstate(all="ignore"):
        for i in range(36):
            low, high = sample(i)
            rows = P.scaled(low, high, np.ones(8)).rows
            Q = np.array(SHAPES[name][i % 2 :: 2], dtype=float)
            best = P.climb(fast, rows, Q, np.ones(len(Q)), np.zeros(len(Q)))
            rng = np.random.default_rng([20261243, i])
            rho = best.rho * np.exp(0.5 * rng.normal(size=len(Q)))
            a = best.a * rho / best.rho + 0.5 * rng.normal(size=len(Q))
            t = P.terms(fast, rows, Q, rho, a)
            for j, at in enumerate(zip(Q, rho, a)):
                if not np.isfinite(t.value[j] + t.error[j]):
                    continue
                off = abs(mp.mpf(float(t.value[j])) - exact(law, rows, at))
                assert off <= t.error[j], (i, at)
                checked += 1
    assert checked > 90


@pytest.mark.parametrize("name", FAMILIES)
def test_what_is_proven_holds_in_60_digits(name):
    """Against the best member at each of 50 shapes: none is above a fit that
    is proven by more than is said, nor above the best limit law where there
    is proven to be no maximum."""
    law, module, fast, dist = FAMILIES[name]
    Q = np.linspace(-8, 14, 50)
    if name == "GeneralizedGamma":
        Q = np.geomspace(0.05, 30, 25)
        Q = np.r_[-Q, Q]
    settled = 0
    for i in (*range(0, 36, 4), 36, 39, 40, 43):
        low, high = sample(i)
        # (the last ones count the far failure once beside many)
        n = np.r_[1.0, np.full(7, 1.0 if i < 36 else 10.0 ** (1 + i % 5))]
        data = P.scaled(low, high, n)
        with mp.workdps(60), np.errstate(all="ignore"):
            best = P.climb(fast, data.rows, Q, np.ones(50), np.zeros(50))
            sound = np.where(best.error < 1e-3, best.value, -np.inf)
            j = int(np.nanargmax(sound))
            top = exact(law, data.rows, (Q[j], best.rho[j], best.a[j]))
        there_is = module.exists(data).exists
        if there_is is False:
            settled += 1
            limit = module.best_limit(data)
            assert data.on_the_ages(float(top)) <= limit + 1e-9 * abs(limit)
        if there_is is not True:
            continue
        x = np.stack([low, high], 1)
        c = np.where(low == high, 0, 2)
        c = np.where(np.isinf(high), 1, np.where(np.isinf(low), -1, c))
        x = np.where(np.isinf(x), x[:, ::-1], x)
        surv_data = sp.SurpyvalData(x, c=c, n=n.astype(int))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = dist._fit_from_surpyval_data(surv_data, how="MLE")
            except NoFiniteMaximumError:
                pytest.fail(f"sample {i} is refused, and has a maximum")
        gap = module.gap(data, model.params, 1e-6)
        if gap is None and model.maximum != "verified":
            continue
        settled += 1
        with mp.workdps(60):
            fit = exact(law, data.rows, module.member(data, model.params))
        assert top - fit <= 1e-6
    assert settled >= 6


def two_shapes(w, x, law):
    """The GeneralizedF's chances past ``w`` and up to it, as ``law`` places
    ``w``: one by the incomplete beta at an argument up to 1/2, where it keeps
    its digits, and the other as what is left."""
    s1, s2, mean, sd = (float(v[0]) for v in law._of(np.array([x])))
    z = mp.mpf(mean) + mp.mpf(sd) * w
    if z < 0:
        low = mp.betainc(s1, s2, 0, 1 / (1 + mp.exp(-z)), regularized=True)
        return 1 - low, low
    high = mp.betainc(s2, s1, 0, 1 / (1 + mp.exp(z)), regularized=True)
    return high, 1 - high


def chances(name, law, w, shape):
    if name == "GeneralizedF":
        return two_shapes(w, shape, law)
    return FAMILIES[name][0](w, mp.mpf(shape))[1:]


@pytest.mark.parametrize(
    "name", ["GeneralizedGamma", "ExpoWeibull", "GeneralizedF"]
)
def test_the_chance_of_an_interval(name):
    """Intervals from very narrow to wide about the corner of the density,
    where its slopes at both ends are small: 24 nodes gave a log chance up to
    6.5e-4 out there, and said that it was exact."""
    rng = np.random.default_rng([20261249, len(name)])
    shapes = {
        "GeneralizedGamma": (0.02, 0.5, 3.0, 30.0, -100.0),
        "ExpoWeibull": (-12.0, -8.0, -3.0, 0.0, 6.0),
        "GeneralizedF": (0.0015, 0.0125, 0.1, 3.0, 300.0),
    }[name]
    given = 0
    with mp.workdps(60), np.errstate(all="ignore"):
        for i in range(250):
            shape = shapes[i % 5]
            law = P.Law()
            if name == "GeneralizedF":
                law, shape = F._TwoShapes(shape), rng.uniform(-3, 3)
            else:
                law = FAMILIES[name][2]
            width = 10 ** rng.uniform(-5, 0.5)
            first = rng.normal(0, 1) - width * rng.uniform()
            ends = np.array([first]), np.array([first + width])
            got, error = law.between(*ends, np.array([shape]))
            if not np.isfinite(got[0] + error[0]):
                continue
            one, two = (
                chances(name, law, mp.mpf(float(w[0])), shape) for w in ends
            )
            inside = max(one[0] - two[0], two[1] - one[1])
            if not inside > mp.mpf(10) ** -40:
                continue
            assert abs(got[0] - mp.log(inside)) <= error[0], (shape, *ends)
            given += 1
    assert given > 150
