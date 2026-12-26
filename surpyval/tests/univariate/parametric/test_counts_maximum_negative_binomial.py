"""The proof that a NegativeBinomial fit is the maximum over every ``r`` and
``p`` (``_negative_binomial_maximum``), each of its steps against a reference
of its own, and the whole against a separate search."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _negative_binomial_maximum as nbm
from surpyval.univariate.parametric._chord_ceiling import ceiling, over_ranges
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

KINDS = {
    "exact": [0],
    "right": [0, 0, 0, 1],
    "left and right": [0, 0, 0, 1, -1],
    "any": [0, 0, 1, -1, 2],
    "inspected": [1, -1],
    "intervals": [2, 2, 1],
}


def sample(rng, kinds, size):
    """``(first, last, n)`` of ``y = k - 1`` for the rows of a sample, and
    the same as data."""
    r, m = np.exp(rng.uniform(-1.5, 2.5)), np.exp(rng.uniform(0.0, 2.5))
    k = 1 + rng.negative_binomial(r, r / (r + m), size)
    k = np.minimum(k, 40)
    c = rng.choice(kinds, size)
    wide = np.where(c == 2, rng.integers(1, 6, size), 0)
    n = rng.integers(1, 4, size)
    first = np.where(c == 1, k, np.where(c == 0, k - 1, 0))
    first = np.where(c == 2, k, first)
    last = np.where(c == 1, np.inf, k + wide - 1.0)
    x = np.column_stack([k, k + wide])
    return (first, last, n), sp.SurpyvalData(x, c, n)


def by_scipy(rows, log_r, log_odds):
    """The log-likelihood from scipy's distribution."""
    first, last, n = rows
    r, p = np.exp(log_r), 1.0 / (1.0 + np.exp(log_odds))
    law = stats.nbinom(r, p)
    chance = np.where(
        first == last,
        law.pmf(first),
        np.where(
            np.isinf(last),
            law.sf(first - 1),
            law.cdf(np.where(np.isinf(last), 0, last)) - law.cdf(first - 1),
        ),
    )
    with np.errstate(divide="ignore"):
        return float(n @ np.log(chance))


def highest(rows):
    """The highest log-likelihood that a grid and a search from its three
    best points find."""
    grid = [
        (by_scipy(rows, a, m - a), a, m - a)
        for a in np.linspace(-5, 7, 17)
        for m in np.linspace(-1.5, 5, 14)
    ]
    best = sorted(grid, reverse=True)[:3]
    found = best[0][0]
    for _, a, o in best:
        res = minimize(
            lambda v: -by_scipy(rows, *v),
            [a, o],
            method="Nelder-Mead",
            options=dict(xatol=1e-8, fatol=1e-11, maxiter=800),
        )
        found = max(found, -res.fun)
    return found


def quiet_fit(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return sp.NegativeBinomial.fit(data, **options)
        except NoFiniteMaximumError:
            return None


@pytest.mark.parametrize("kinds", KINDS)
def test_a_proven_fit_is_the_best_a_search_finds(kinds):
    rng = np.random.default_rng([20271, list(KINDS).index(kinds)])
    proven = 0
    for size in (3, 4, 5, 6, 8, 12, 25) * 2:
        rows, data = sample(rng, KINDS[kinds], size)
        model = quiet_fit(data)
        if model is None or model.maximum != "verified":
            continue
        proven += 1
        assert model.maximum_gap <= PROVEN_WITHIN
        r, p = model.params
        at = by_scipy(rows, np.log(r), np.log1p(-p) - np.log(p))
        assert -model.neg_ll() == pytest.approx(at, abs=1e-7)
        assert highest(rows) <= at + PROVEN_WITHIN
    assert proven >= 4


def test_every_fit_above_the_poisson_is_proven():
    """Where the fit is not proven it is the limit's: nothing is given up
    for want of a sharper bound."""
    rng = np.random.default_rng(20272)
    for _ in range(40):
        _, data = sample(rng, KINDS["any"], 15)
        model = quiet_fit(data)
        if model is not None:
            assert model.maximum in ("verified", "no finite maximum")


def _exact(rows, theta, s):
    """The log-likelihood at 40 digits, at ``theta`` and the log odds."""
    r, odds = 1 / mp.mpf(theta), mp.exp(mp.mpf(s)) * mp.mpf(theta)
    log_p = -mp.log1p(odds)
    log_q = mp.log(odds) + log_p
    total, mass, below = mp.mpf(0), [], [mp.mpf(0)]
    most = int(max(np.max(rows[0]), np.max(rows[1][np.isfinite(rows[1])])))
    for y in range(most + 1):
        log_f = mp.loggamma(r + y) - mp.loggamma(r) - mp.loggamma(y + 1)
        mass.append(mp.exp(log_f + r * log_p + y * log_q))
        below.append(below[-1] + mass[-1])
    for a, b, n in zip(*rows):
        upper = 1 if np.isinf(b) else below[int(b) + 1]
        total += int(n) * mp.log(upper - below[int(a)])
    return total


def test_the_log_likelihood_is_within_the_rounding_allowed_for():
    rng = np.random.default_rng(20273)
    with mp.workdps(60):
        for _ in range(60):
            rows, data = sample(rng, KINDS["any"], 6)
            packed = nbm._rows(data)
            if packed is None:
                continue
            theta = float(np.exp(rng.uniform(-9, 7)))
            # (means far beyond the counts at the small sizes, where the
            # best ones are)
            s = float(rng.uniform(-1, 4) + rng.uniform(0, 0.7) * theta)
            at = np.array([theta])
            value, slope, _, off = packed.at(
                packed._table(at), at, np.array([s])
            )
            if not np.isfinite(off[0]):
                continue
            exact = _exact(rows, theta, s)
            assert abs(float(value[0] - exact)) <= off[0]
            h = mp.mpf(10) ** -15
            ahead = _exact(rows, theta, mp.mpf(s) + h)
            behind = _exact(rows, theta, mp.mpf(s) - h)
            rise = float((ahead - behind) / (2 * h))
            assert slope[0] == pytest.approx(rise, rel=1e-7, abs=1e-6)


def test_the_poisson_is_the_end_of_the_sizes():
    rng = np.random.default_rng(20274)
    for _ in range(10):
        _, data = sample(rng, KINDS["any"], 8)
        packed = nbm._rows(data)
        if packed is None:
            continue
        at, near = packed.profile(np.array([0.0, 1e-9]))
        assert at == pytest.approx(near, abs=1e-5)


def _second(rows, x, s, in_theta):
    """The second derivative of the log-likelihood in ``theta`` at a given
    mean, or in ``r`` at given odds, at 60 digits."""
    h = mp.mpf(10) ** -12

    def at(v):
        if in_theta:
            return _exact(rows, v, s)
        # (the log mean with the same odds)
        return _exact(rows, 1 / v, s + mp.log(v))

    x = mp.mpf(x)
    return float((at(x + h) - 2 * at(x) + at(x - h)) / h**2)


@pytest.mark.parametrize("in_theta", [True, False])
def test_no_range_bends_down_faster_than_the_bound(in_theta):
    rng = np.random.default_rng([20275, in_theta])
    closest = np.inf
    with mp.workdps(60):
        for _ in range(60):
            rows, data = sample(rng, KINDS["any"], 5)
            packed = nbm._rows(data)
            if packed is None:
                continue
            x0 = float(np.exp(rng.uniform(-4, -0.1)))
            x1 = float(min(x0 * np.exp(rng.uniform(0, 0.5)), 1.0))
            ends = np.array([x0, x1])
            packed.profile(ends if in_theta else 1.0 / ends)
            x = float(rng.uniform(x0, x1))
            if in_theta:
                K = packed.bend_in_theta(ends[:1], ends[1:])[0]
                low, high = packed._means_over(ends[:1], ends[1:])
                m = np.array([x])
                packed.profile(m)
                best = np.exp(packed.found.get(x, np.log(packed.least)))
                assert low[0] * (1 - 1e-9) <= best <= high[0] * (1 + 1e-9)
                s = float(np.log(rng.uniform(low[0], high[0])))
            else:
                K = packed.bend_in_r(ends[:1], ends[1:])[0]
                s = float(rng.uniform(-3, 5))
            second = _second(rows, x, s, in_theta)
            assert second >= -K * (1 + 1e-9) - 1e-9
            closest = min(closest, (K + second) / abs(K))
    # (and is not so far above it as to be of no use)
    assert closest < 0.5


def test_the_smallest_sizes_are_too_low():
    rng = np.random.default_rng(20276)
    for kinds in KINDS.values():
        for _ in range(6):
            rows, data = sample(rng, kinds, 6)
            packed = nbm._rows(data)
            if packed is None:
                continue
            level = float(np.max(packed.profile(np.geomspace(1e-3, 30, 30))))
            r = packed.least_r(level)
            if r is None:
                continue
            for a in np.log(r) - np.array([0.0, 0.5, 3.0]):
                for w in np.linspace(0.02, 0.98, 25):
                    # p**r = w
                    with np.errstate(over="ignore"):
                        log_odds = np.log(np.expm1(-np.log(w) * np.exp(-a)))
                    if np.isfinite(log_odds):
                        assert by_scipy(rows, a, log_odds) <= level + 1e-9


def test_a_ceiling_holds_between_its_points():
    rng = np.random.default_rng(20277)
    for _ in range(200):
        # (a quadratic and a convex part: it bends down by K at most)
        K = rng.uniform(0, 3)
        a, b, c = rng.normal(size=3)
        lo, hi = np.sort(rng.uniform(-2, 2, 2))
        x = np.linspace(lo, hi, 101)
        f = -0.5 * K * x**2 + a * x + abs(b) * np.exp(c * x)
        top = over_ranges(f[:1], f[-1:], np.array([hi - lo]), np.array([K]))
        assert np.max(f) <= top[0] + 1e-12
    ends = np.linspace(-3, 3, 5)
    assert ceiling(np.cos, lambda a, b: 0 * a + 1, ends, 0.5) is None


def test_a_fit_that_is_short_is_not_proven():
    data = sp.SurpyvalData([1, 2, 2, 5, 9, 14], c=[0, 0, 0, 0, 0, 1])
    r, p = sp.NegativeBinomial.fit(data).params
    assert nbm.shortfall(data, [r, p]) <= PROVEN_WITHIN
    assert nbm.shortfall(data, [1.02 * r, p]) is None
    assert nbm.shortfall(data, [np.nan, p]) is None


@pytest.mark.parametrize("r", [0.3, 1.0, 4.0])
def test_a_fit_with_a_fixed_size_is_proven(r):
    rng = np.random.default_rng(20278)
    proven = 0
    for _ in range(12):
        rows, data = sample(rng, KINDS["any"], 6)
        model = quiet_fit(data, fixed={"r": r})
        if model is None or model.maximum != "verified":
            # (every row allows a 1, or none has an end)
            assert not np.any(rows[0]) or np.all(np.isinf(rows[1]))
            continue
        proven += 1
        most = max(
            by_scipy(rows, np.log(r), o) for o in np.linspace(-9, 9, 721)
        )
        assert most <= -model.neg_ll() + 1e-6
    assert proven >= 8


def test_zeros_split_off():
    k = [1, 2, 2, 5, 9, 14]
    plain = sp.NegativeBinomial.fit(k)
    model = sp.NegativeBinomial.fit([0, 0, *k], zi=True)
    assert model.maximum == plain.maximum == "verified"
    assert model.f0 == pytest.approx(0.25, rel=1e-6)
    assert model.params == pytest.approx(plain.params, rel=1e-3)


@pytest.mark.parametrize(
    "x, c, fixed",
    [
        ([4, 6], [1, 1], {"r": 2.0}),
        ([4, 6], [1, 1], {"p": 0.2}),
    ],
)
def test_a_held_parameter_with_no_unit_failed_is_refused(x, c, fixed):
    with pytest.raises(NoFiniteMaximumError):
        sp.NegativeBinomial.fit(x, c=c, fixed=fixed)


def test_what_is_not_proven_is_said_to_be_so():
    k = [1, 2, 2, 5, 9, 14, 30]
    late = sp.NegativeBinomial.fit(k, tl=[0, 0, 1, 2, 3, 4, 8])
    held = sp.NegativeBinomial.fit(k, fixed={"p": 0.2})
    assert late.maximum == held.maximum == "not proven"


@pytest.mark.parametrize("last", [8, 30, 62, 2900])
def test_a_late_failure_among_units_that_ran_past_the_first_trial(last):
    """The best mean at a small ``r`` is far beyond every count: the search
    for it stopped on the way, and the proof was lost."""
    data = sp.SurpyvalData([1, 1, last], c=[1, 0, 0], n=[3, 3, 1])
    model = sp.NegativeBinomial.fit(data)
    assert model.maximum == "verified"
    rows = nbm._rows(data)
    r = np.geomspace(1e-5, 1.0, 30)
    with np.errstate(all="ignore"):
        assert np.all(np.isfinite(rows.profile(1.0 / r)))


def test_every_row_counts_near_a_size_of_0():
    """One interval past the first trial: held to that row alone, the least
    ``r`` was 1.6e-15, where the likelihood has no digits."""
    x = [[0, 2], [47, 51], [1, 1], [5, 5], [6, 6], [8, 8]]
    data = sp.SurpyvalData(x, [2, 2, 1, 1, 1, 1], [26, 1, 14, 1, 1, 3])
    model = sp.NegativeBinomial.fit(data)
    assert model.maximum == "verified"
    least = nbm._rows(data).least_r(-model.neg_ll())
    assert 1e-6 < least < model.params[0]


@pytest.mark.parametrize("kinds", KINDS)
def test_no_law_with_a_smaller_size_reaches_the_level(kinds):
    rng = np.random.default_rng([20275, list(KINDS).index(kinds)])
    for _ in range(12):
        rows, data = sample(rng, KINDS[kinds], 8)
        packed = nbm._rows(data)
        if packed is None:
            continue
        for level in (-8.0, -20.0, -45.0):
            least = packed.least_r(level)
            if least is None:
                continue
            for r in least * np.array([1.0, 0.7, 0.1, 1e-3]):
                # the odds at which a share fails at the first trial
                share = np.linspace(0.02, 0.98, 25)
                log_odds = -np.log(share) / r
                odds = log_odds + np.log(-np.expm1(-log_odds))
                value = [by_scipy(rows, np.log(r), min(o, 700)) for o in odds]
                assert np.nanmax(value) < level
