"""Whether an ExpoWeibull has a maximum, and whether a fit is it, on rows of
every kind (``_expo_weibull_maximum``): the inequalities of its proof, and its
answers against a likelihood written here, searched from many starts. Seeds
were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric import _shape_profile as P
from surpyval.univariate.parametric._maximum_exists import (
    chance_rises,
    failure_ranges,
    meeting_time,
    read_data,
)
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

EW = sp.ExpoWeibull
KINDS = ["failed", "running", "intervals", "mixed"]


def sample(kind, size, seed):
    """Lives from a Weibull, LogNormal or Gamma, seen as ``kind`` says."""
    rng = np.random.default_rng([20261231, KINDS.index(kind), size, seed])
    x = (
        rng.weibull(1.5, size) * 10,
        np.exp(rng.normal(2, 0.8, size)),
        rng.gamma(3, 2, size),
    )[seed % 3]
    if kind == "failed":
        return sp.SurpyvalData(x)
    if kind == "running":
        end = rng.uniform(2, 25, size)
        return sp.SurpyvalData(np.minimum(x, end), c=(x > end).astype(int))
    if kind == "intervals":
        low = np.maximum(np.floor(x / 2) * 2, 0.01)
        return sp.SurpyvalData(xl=low, xr=np.floor(x / 2) * 2 + 2)
    seen = rng.integers(0, 4, size)
    end = rng.uniform(2, 20, size)
    low = np.select([seen == 0, seen == 3], [x, 0.8 * x], end)
    high = np.where(seen == 3, 1.2 * x, low)
    c = np.select([seen == 0, seen == 3], [0, 2], np.where(x > end, 1, -1))
    return sp.SurpyvalData(np.stack([low, high], 1), c=c)


def rows_of(data):
    return failure_ranges(EW, data)


def log_likelihood(data, log_alpha, beta, mu):
    """From the definition."""
    rows = rows_of(data)
    with np.errstate(all="ignore"):
        # (in log z, as z itself underflows far below the ages)
        la, lb = (
            beta * (np.log(v) - log_alpha)
            for v in (rows.start.clip(0), rows.end)
        )

        def log_f(log_z):
            z = np.exp(log_z)
            log_g = np.where(
                z > 1, np.log1p(-np.exp(-z)), np.log(-np.expm1(-z))
            )
            return mu * np.where(log_z < -30, log_z, log_g)

        fa, fb = log_f(la), log_f(lb)
        # F(b) - F(a), from the side on which it keeps its digits
        chance = np.where(
            rows.start == -np.inf,
            fb,
            np.where(
                np.isinf(rows.end),
                np.log(-np.expm1(fa)),
                fb + np.log(-np.expm1(np.minimum(fa - fb, 0))),
            ),
        )
        density = (
            np.log(mu * beta / rows.start)
            + la
            - np.exp(la)
            + (1 - 1 / mu) * fa
        )
        terms = np.where(rows.start == rows.end, density, chance)
    return float(np.sum(rows.weight * terms))


def searched(data, seed, starts=6):
    """The best that a direct search finds, ``log mu`` from -8 to 12."""
    rng = np.random.default_rng([20261232, seed])
    ages = np.log(np.asarray(data.x, dtype=float).ravel())
    ages = ages[np.isfinite(ages)]
    best = -np.inf

    def neg(v):
        if not -8 < v[2] < 12:
            return 1e10
        value = log_likelihood(data, v[0], np.exp(v[1]), np.exp(v[2]))
        return -value if np.isfinite(value) else 1e10

    for _ in range(starts):
        start = [rng.choice(ages), rng.normal(), 2 * rng.normal()]
        found = minimize(
            neg,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-10, "maxfev": 900},
        )
        best = max(best, -found.fun)
    return best


def fitted(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return EW._fit_from_surpyval_data(data, how="MLE")


def test_the_density_less_its_known_part_is_jointly_concave():
    """In ``(mu, u)``, ``z = u / mu + log mu``: at the middle of a chord it is
    not below the mean of the ends, in 30 digits."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261233)

    def less(p):
        mu, u = mp.mpf(float(p[0])), mp.mpf(float(p[1]))
        z = u / mu + mp.log(mu)
        v = mp.exp(z)
        known = mu * mp.log(mu) - mu
        return (mu - 1) * mp.log(-mp.expm1(-v)) + z - v - known

    with mp.workdps(30):
        for _ in range(400):
            ends = [
                np.array([rng.lognormal(0, 2), rng.normal(0, 4)])
                for _ in range(2)
            ]
            a, b, middle = less(ends[0]), less(ends[1]), less(sum(ends) / 2)
            size = 1 + abs(a) + abs(b)
            assert middle - (a + b) / 2 >= -mp.mpf(10) ** -20 * size


@pytest.mark.parametrize("known", [E._known_low, E._known_high])
def test_a_cell_is_above_every_profile_of_its_kind(known):
    """The highest value over ``rho`` and ``a`` is ``N`` times the known
    function plus a concave one of ``mu``. With one that has a corner inside
    a cell, the cell's bound is not below the value there: it was, by up to
    all of what the known function bends, while the ``N`` was left out."""
    rng = np.random.default_rng(20261245)
    for _ in range(200):
        lam = np.sort(rng.uniform(0.0, 4.0, 6))
        mu, units = np.exp(lam), 10 ** rng.uniform(0, 4)
        corner = rng.uniform(mu[2], mu[3])
        up, down = units * rng.exponential(1, 2) / corner

        def profile(k):
            bent = np.where(k < corner, up * (k - corner), down * (corner - k))
            return units * known(k) + bent

        value = profile(mu)
        s = P.Shapes(lam, 0 * lam, 0 * lam, value, value)
        top = E._cells(units, s, known)
        assert top[3] >= profile(corner)
        for j in range(1, 6):
            inside = np.linspace(mu[j - 1], mu[j], 50)
            assert top[j] >= np.max(profile(inside)) - 1e-12 * units


def test_the_second_bound_holds_in_every_cell():
    """``v - c r + g (p D V - c) >= 0`` for ``p D <= 1`` and ``1 <= v_0 <=
    162``: with ``v = v_0 e^D`` and each of its parts taken at the end of a
    cell that makes it least. (``c`` rises with ``v`` and ``r`` falls; ``V = c
    m r + v``, ``m = mu - 1``, has ``m r`` at its own least.) The margin
    is far above the rounding of doubles."""

    def r(v):
        return v / np.expm1(v)

    def least(low, high, u1, u2):
        """At least the left side for ``v_0`` from ``low`` to ``high`` and
        ``p D`` from ``u1`` to ``u2``. ``p`` rises with ``v_0``, so ``D`` is
        from ``u1`` over that of ``high`` to ``u2`` over that of ``low``."""

        def p(v0):
            log_mu = np.log1p((v0 - 1) * np.expm1(v0) / v0)
            return E._A0 - 1 + E._A1 * log_mu

        D1, D2 = u1 / p(high), u2 / p(low)
        v1, v2 = low * np.exp(D1), high * np.exp(D2)
        # m r = (v_0 - 1) r(v) / r(v_0), and r(v) / r(v_0) falls with v_0
        # at a D
        ratio = np.exp(D2 - high * np.expm1(D2)) * (
            np.expm1(-high) / np.expm1(-v2)
        )
        m_r = (low - 1) * ratio * (1 - 1e-12)
        g2 = np.maximum(v2 - 1 - m_r, 0)
        c1, c2 = v1 - 1 + r(v1), v2 - 1 + r(v2)
        V1 = c1 * m_r + v1
        return v1 - c2 * r(v1) + g2 * np.minimum(u1 * V1 - c2, 0)

    edges, steps = np.geomspace(1, 162, 200), np.linspace(0, 1, 21)
    assert np.log1p(161 * np.expm1(162) / 162) > 160
    a, b = (np.repeat(v, 20) for v in (edges[:-1], edges[1:]))
    c, d = (np.tile(v, 199) for v in (steps[:-1], steps[1:]))
    seen = 0
    while len(a):
        seen += len(a)
        assert seen < 3_000_000
        left = least(a, b, c, d) <= 1e-3
        a, b, c, d = (v[left] for v in (a, b, c, d))
        m, n = 0.5 * (a + b), 0.5 * (c + d)
        a, b, c, d = (
            np.r_[a, a, m, m],
            np.r_[m, m, b, b],
            np.r_[c, n, c, n],
            np.r_[n, d, n, d],
        )


def test_the_laws_are_the_familys():
    """The closed forms against the density in 60 digits, and their slopes
    against differences."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261234)
    for lam in (-6.0, -1.0, 0.0, 0.7, 4.0, 25.0, 90.0):
        w = np.sort(rng.uniform(-3, 6, 9))
        shape = np.full(9, lam)
        h, z_m = (float(v) for v in E._place(np.array(lam)))
        got = E.LAW.log_g(w, shape)
        log_s, log_f = E.LAW.tails(w, shape)
        with mp.workdps(60):
            mu = mp.exp(mp.mpf(lam))
            for i in range(9):
                z = mp.mpf(float(w[i])) / mp.mpf(h) + mp.mpf(z_m)
                v = mp.exp(z)
                log_1 = (
                    mp.log1p(-mp.exp(-v)) if v > 1 else mp.log(-mp.expm1(-v))
                )
                right = lam + (mu - 1) * log_1 + z - v - mp.log(mp.mpf(h))
                if right < -1e300:
                    continue
                size = 1 + abs(right) + abs(lam)
                assert abs(got[i] - right) < 1e-13 * size
                off = abs(log_f[i] - mu * log_1)
                assert off <= 1e-13 * abs(mu * log_1) + 1e-290
                right = mp.log(-mp.expm1(mu * log_1))
                off = abs(log_s[i] - right)
                assert off <= 1e-13 * abs(right) + 1e-290
        step = 1e-5
        up, down = (E.LAW.log_g(w + d, shape) for d in (step, -step))
        slope = E.LAW.slope(w, shape)
        near = np.abs(slope) < 1e3
        np.testing.assert_allclose(
            slope[near],
            ((up - down) / (2 * step))[near],
            rtol=1e-4,
            atol=1e-6,
        )


@pytest.mark.parametrize("L", [15.0, 45.0])
def test_beyond_a_large_mu(L):
    """The bound for every ``mu >= e^L`` is above the law's density and
    chances at each ``mu`` tried, and is log-concave."""
    mp = pytest.importorskip("mpmath")
    w = np.linspace(-6, 9, 31)
    at = np.full(31, L)
    log_g = E._BEYOND.log_g(w, at)
    past, up_to = E._BEYOND.past(w, at), E._BEYOND.up_to(w, at)
    for part in (E._BEYOND.curve(w, at), past[2], up_to[2]):
        assert np.all(part <= 0)
    for lam in (L, 1.3 * L, 3 * L):
        with mp.workdps(int(40 + lam)):
            for i in range(31):
                z = mp.mpf(float(w[i])) / lam + mp.log(mp.mpf(lam))
                v, mu = mp.exp(z), mp.exp(mp.mpf(lam))
                log_1 = mp.log1p(-mp.exp(-v))
                density = (mu - 1) * log_1 + lam - v + mp.mpf(w[i]) / lam
                slack = 1e-12
                assert density <= log_g[i] + slack * (1 + abs(log_g[i]))
                assert mu * log_1 <= up_to[0][i] + slack * abs(up_to[0][i])
                chance = mp.log(-mp.expm1(mu * log_1))
                assert chance <= past[0][i] + slack


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size", [25, 80])
def test_a_fit_is_proven_with_any_censoring(kind, size):
    """Where a member is above every limit law, the fit is within
    ``PROVEN_WITHIN`` of the maximum by the ceiling over every parameter
    value, and nothing a direct search finds is above it by more."""
    proven = 0
    for seed in range(3):
        data = sample(kind, size, seed)
        try:
            model = fitted(data)
        except NoFiniteMaximumError:
            continue
        seen = P.scaled(*rows_of(data)[:3])
        shown = E.gap(seen, model.params, PROVEN_WITHIN)
        if shown is None:
            continue
        assert 0 <= shown <= PROVEN_WITHIN
        assert E.exists(seen, model.params).exists is True
        proven += 1
        alpha, beta, mu = model.params
        fit = log_likelihood(data, np.log(alpha), beta, mu)
        assert fit == pytest.approx(model.log_likelihood, abs=1e-7)
        assert searched(data, seed) <= fit + shown + 1e-7
    assert proven >= 1


def test_a_member_off_the_top_is_not_proven():
    data = sample("running", 80, 0)
    alpha, beta, mu = fitted(data).params
    seen = P.scaled(*rows_of(data)[:3])
    for off in [(1.02 * alpha, beta, mu), (alpha, beta, 1.1 * mu)]:
        assert E.gap(seen, off, PROVEN_WITHIN) is None


@pytest.mark.parametrize("kind", KINDS)
def test_whether_there_is_a_maximum(kind):
    """On small samples: ``True`` comes with a member above the power law and
    the Frechet law, and under ``False`` a direct search finds nothing above
    the power law, which is above the Frechet."""
    counts = {True: 0, False: 0, None: 0}
    for seed in range(12):
        data = sample(kind, 6 + seed, seed)
        rows = rows_of(data)
        if meeting_time(rows) is not None:
            continue
        if rows.one_sided and not chance_rises("log", rows):
            continue
        said = E.exists(P.scaled(*rows[:3]))
        counts[said.exists] += 1
        power = best_cut_off_law(data, logs=True, sides=(-1,)).log_likelihood
        y = sp.SurpyvalData(
            np.log(np.asarray(data.x, dtype=float)), c=data.c, n=data.n
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frechet = sp.GumbelLEV._fit_from_surpyval_data(y)
        exact = rows.start == rows.end
        jacobian = np.sum((rows.weight * np.log(rows.end))[exact])
        limit = max(power, frechet.log_likelihood - jacobian)
        if said.exists:
            alpha, beta, mu = said.member
            if alpha > 0 and mu < 1e8:
                assert log_likelihood(data, np.log(alpha), beta, mu) > limit
        elif said.exists is False:
            assert limit == power
            assert searched(data, seed, 4) <= limit + 1e-7
    assert counts[True] >= 4


def test_data_without_a_maximum_are_refused():
    """Eight failures: the likelihood rises to a power law that stops at the
    last, whose log-likelihood is worked out here by hand."""
    x = np.array([14.58, 9.25, 6.87, 9.03, 8.61, 12.1, 13.78, 4.29])
    with pytest.raises(NoFiniteMaximumError) as refused:
        EW.fit(x)
    said = str(refused.value)
    assert "a power law that stops at the last failure" in said
    assert "Fit surpyval.Weibull, the ExpoWeibull with mu = 1" in said
    before = np.sum(np.log(14.58 / x))
    power = 8 * np.log(8 / before) - 8 - np.sum(np.log(x))
    law = best_cut_off_law(sp.SurpyvalData(x), True, sides=(-1,))
    assert law.log_likelihood == pytest.approx(power)
    assert searched(sp.SurpyvalData(x), 0) < power


def test_none_is_not_said_where_there_is_one():
    """Sixty units, 18 still running at one age. The best member is above the
    power law that the family tends to by 3e-7 only. The search ran off
    towards it, and the fit said "No finite maximum"."""
    rng = np.random.default_rng([20261240, 197])
    x = rng.weibull(1.5, 60) * 10
    end = np.quantile(x, 0.7)
    data = np.minimum(x, end), (x > end).astype(int)
    with pytest.warns(UserWarning) as said:
        model = EW.fit(data[0], c=data[1])
    assert model.maximum == "unverified" and len(said) == 1
    assert "proven to have a maximum, and the search stopped" in str(
        said[0].message
    )


# -- one age ------------------------------------------------------------------


def _log_likelihood(member, x, c):
    """Of rows found failed by ``x``, still running there, or, with a pair,
    failed between."""
    total = 0.0
    for at, kind in zip(x, c):
        low, high = at if np.ndim(at) else (at, at)
        F = sp.ExpoWeibull.ff(np.array([low, high]), *member)
        total += np.log({-1: F[0], 1: 1 - F[0], 2: F[1] - F[0]}[kind])
    return total


def test_units_all_seen_at_one_age_have_many_best_members():
    """The likelihood depends on F(5) alone: it was refused as one that keeps
    rising."""
    x, c = [5, 5], [-1, 1]
    for beta, mu in ((1, 1), (2, 0.5), (3, 2)):
        alpha = 5 / (-np.log1p(-(0.5 ** (1 / mu)))) ** (1 / beta)
        value = _log_likelihood((alpha, beta, mu), x, c)
        assert value == pytest.approx(2 * np.log(0.5), abs=1e-12)
    answer = read_data(sp.ExpoWeibull, sp.SurpyvalData(x, c))
    assert answer.level
    with pytest.raises(
        NoFiniteMaximumError, match="no single best"
    ) as refused:
        sp.ExpoWeibull.fit(x, c=c)
    # and what it says to do instead gives a fit
    held = "fix beta and mu with `fixed={'beta': ..., 'mu': ...}`"
    assert held in str(refused.value)
    model = sp.ExpoWeibull.fit(x, c=c, fixed={"beta": 1.0, "mu": 2.0})
    assert model.neg_ll() == pytest.approx(-2 * np.log(0.5), abs=1e-9)


def test_ranges_that_only_touch_have_a_limit_and_no_best_member():
    """One failed between 3 and 5, one was still running at 5: half of the
    mass on either side of 5 is as good as it gets, and no member has it."""
    x, c = [[3, 5], [5, 5]], [2, 1]
    answer = read_data(sp.ExpoWeibull, sp.SurpyvalData(x, c))
    assert not answer.level
    assert "intervals that only touch" in answer.refusal
    assert answer.limit.log_likelihood == pytest.approx(2 * np.log(0.5))
    values = []
    for beta in (2, 8, 32):
        member = (5 / np.log(2) ** (1 / beta), beta, 1)
        values.append(_log_likelihood(member, x, c))
    assert values[0] < values[1] < values[2] < answer.limit.log_likelihood
    assert values[2] == pytest.approx(answer.limit.log_likelihood, abs=1e-6)


# -- a search that goes on from one that ran off ------------------------------


def test_a_search_higher_on_the_same_slope_still_ran_off():
    """The fit goes on from a more likely member, stopped at a mu of 1e17 for
    1e9, and was "unverified". A regression then took that for a start, and a
    proportional odds fit took 40 seconds for 7."""
    x = [
        21.71,
        21.06,
        11.2,
        6.58,
        8.08,
        12.15,
        7.34,
        9.07,
        5.76,
        19.03,
        17.66,
        17.81,
        3.21,
        10.83,
        13.81,
        10.8,
        23.05,
        3.14,
        11.23,
        19.88,
        10.44,
        13.02,
        9.02,
        3.6,
    ]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = EW.fit(x, c=[1, -1, -1, -1] * 6)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1
    assert str(said[0].message).startswith("No finite maximum found: ")


@pytest.mark.parametrize(
    "ran_off, first, second, kept",
    [
        (["mu"], (1, 0.1, 1e9), (1, 0.01, 1e17), True),
        (["mu"], (1, 9, 1e-3), (1, 90, 1e-9), True),
        (["beta", "mu"], (1, 0.1, 1e9), (1, 0.01, 1e17), True),
        # not from one end to the other, nor back, nor one of the two alone
        (["mu"], (1, 0.1, 0.0156), (1, 0.1, 4.5e30), False),
        (["mu"], (1, 0.1, 1e9), (1, 0.1, 1e-17), False),
        (["mu"], (1, 0.1, 1e9), (1, 0.1, 1e5), False),
        (["beta", "mu"], (1, 0.1, 1e9), (1, 0.2, 1e17), False),
        # (of alpha, which has a unit, nothing is said)
        (["alpha"], (1e-3, 1, 1), (1e-9, 1, 1), False),
    ],
)
def test_only_the_same_way_and_further(ran_off, first, second, kept):
    ended = {"params": np.array(first, dtype=float), "_runaway": ran_off}
    found = {"params": np.array(second, dtype=float), "_runaway": []}
    EW._still_runs_off(ended, found)
    assert found["_runaway"] == (ran_off if kept else [])
    arrived = {**found, "_runaway": [], "_verified": True}
    EW._still_runs_off(ended, arrived)
    assert arrived["_runaway"] == []
