"""An exact failure at the very end of its own window (``x`` equal to its
``tr``) can leave a likelihood without an upper limit, though no one age
explains every row.

A law that starts just after that failure gives it, given a failure by then,
a density without end, and still explains the units that failed later. The
rules that say when are checked on every small case against members far out,
from closed forms written here. Then what the fits make of them."""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

INF = np.inf
AGES = [1.0, 2.0, 3.5]


def every_row():
    """Every row that says something, on three ages: ``(start, end, tl, tr,
    exact)``."""
    out = []
    for tl, tr in itertools.product([-INF, 1.0, 2.0], [1.0, 2.0, 3.5, INF]):
        if not tl < tr:
            continue
        inside = [x for x in AGES if tl < x <= tr]
        out += [(x, x, tl, tr, True) for x in inside]
        ends = sorted({tl, tr, *inside})
        out += [
            (a, b, tl, tr, False)
            for a, b in itertools.combinations(ends, 2)
            if (a, b) != (tl, tr)
        ]
    return out


EVERY_ROW = every_row()
AT_OWN_END = [k for k, r in enumerate(EVERY_ROW) if r[4] and r[1] == r[3]]


def rows_from(chosen, n):
    table = np.array([row[:4] for row in chosen], dtype=float)
    exact = np.array([row[4] for row in chosen])
    return Rows(*table.T, np.asarray(n, dtype=float), exact)


def one_age(chosen):
    """Whether one age explains every row (refused for that already)."""
    late = [start for start, _, tl, _, _ in chosen if start > tl]
    early = [end for _, end, _, tr, _ in chosen if end < tr]
    return max(late, default=-INF) <= min(early, default=INF)


# Members far out, in closed form. ``far`` is how far
# ---------------------------------------------------


def less(a, b):
    """``log(exp(a) - exp(b))``."""
    with np.errstate(all="ignore"):
        out = a + np.log(-np.expm1(np.where(np.isneginf(b), -INF, b - a)))
    return np.where(b < a, out, -INF)


def places(width):
    """Where the laws are put, on the logs of the ages."""
    y = np.log(AGES)
    beside = np.array([-20, -3, -1, -0.3, 0, 0.3, 1, 2, 4]) * width
    between = [y[0] - 1, (y[0] + y[1]) / 2, (y[1] + y[2]) / 2, y[2] + 1]
    return np.concatenate([(y[:, None] + beside).ravel(), between])


def power_laws(far):
    """What a GeneralizedF tends to: the logs of ``F``, ``S`` and the density
    at the three ages, on their logs, of a law that rises at the rate ``r`` up
    to an age and falls at ``q`` after it."""
    r = np.concatenate([[0.05, 0.3, 1, 3, 10, 40], [far, far**0.5]])
    m, r, q = (v.ravel() for v in np.meshgrid(places(1 / far), r, r))
    d = np.log(AGES)[:, None] - m
    with np.errstate(all="ignore"):
        rising = np.log(q / (r + q)) + r * d
        falling = np.log(r / (r + q)) - q * d
        below = np.where(d < 0, rising, less(np.zeros_like(d), falling))
        above = np.where(d < 0, less(np.zeros_like(d), rising), falling)
        density = np.log(r * q / (r + q)) + np.where(d < 0, r * d, -q * d)
    return below, above, density


def terms_of(laws):
    """The log-likelihood of each row of ``EVERY_ROW`` under each law."""
    below, above, density = laws
    zero, one = np.full(below.shape[1:], -INF), np.zeros(below.shape[1:])
    at = {-INF: 0, 1.0: 1, 2.0: 2, 3.5: 3, INF: 4}
    below = np.array([zero, *below, one])
    above = np.array([one, *above, zero])

    def chance(low, high):
        a, b = at[low], at[high]
        in_lower = less(below[b], below[a])
        return np.where(below[b] < -0.7, in_lower, less(above[a], above[b]))

    out = []
    with np.errstate(all="ignore"):
        for start, end, tl, tr, exact in EVERY_ROW:
            window = chance(tl, tr)
            top = density[at[end] - 1] if exact else chance(start, end)
            out.append(np.where(np.isneginf(window), -INF, top - window))
    return np.nan_to_num(np.array(out), nan=-1e200, neginf=-1e200)


def frechet_terms(far):
    """The same for what an ExpoWeibull tends to, ``F = exp(-u)`` with ``u =
    exp(-(y - m) / s)``, from differences of the ``u``: they can be as large
    as exp(far)."""
    s = np.array([1 / far, far**-0.5, 1 / np.log(far), 0.1, 1.0])
    m, s = (v.ravel() for v in np.meshgrid(places(1 / far), s))
    with np.errstate(all="ignore"):
        z = (np.log(AGES)[:, None] - m) / s
        z = np.array([np.full(len(m), -INF), *z, np.full(len(m), INF)])
        u = np.exp(-z)
        at = {-INF: 0, 1.0: 1, 2.0: 2, 3.5: 3, INF: 4}

        def between(low, high):
            """The log of ``1 - F(low) / F(high)``."""
            a, b = at[low], at[high]
            # (both without end: the lower age's is by far the larger)
            apart = np.where(np.isinf(u[a]), INF, u[a] - u[b])
            small = -z[a] + np.log(-np.expm1(z[a] - z[b]))
            return np.where(apart < 1e-9, small, np.log(-np.expm1(-apart)))

        out = []
        for start, end, tl, tr, exact in EVERY_ROW:
            density = -z[at[end]] - np.log(s)
            row = density if exact else between(start, end)
            if end < tr:
                lost = u[at[end]] - u[at[tr]]
                row = row - np.where(np.isnan(lost), INF, lost)
            out.append(row - between(tl, tr))
    return np.nan_to_num(np.array(out), nan=-1e200, neginf=-1e200)


@pytest.fixture(scope="module")
def far_out():
    """The rows' log-likelihoods under each family's laws, at two distances:
    where there is no upper limit the best grows by 13.8 or more from the one
    to the other, the log of a million."""
    return {
        "power laws": [terms_of(power_laws(f)) for f in (1e8, 1e14)],
        "frechets": [frechet_terms(f) for f in (1e8, 1e14)],
    }


def grows(terms, chosen, n):
    near, far = (np.max(np.asarray(n) @ t[list(chosen)]) for t in terms)
    return far - near > 7


# The rules, by the definition
# ----------------------------


def starts_before(chosen, n):
    """By counting what each row gains or loses, once for each unit, as the
    rate at which the density rises to an age ``x`` grows: with ``x`` each age
    at which some failure is at its own end, or between two ages. (Its log: a
    loss that grows with the rate itself is no number of them.)"""
    ages = [Fraction(a) for a in AGES]
    between = [(a + b) / 2 for a, b in zip(ages, ages[1:])]
    for x in sorted([*ages, *between, ages[-1] + 1]):
        total = 0
        for (start, end, _, tr, exact), k in zip(chosen, n):
            if exact and end == tr and end <= x:
                total += k
            elif end < tr and end < x:
                total = -INF
            elif not exact and end == x < tr:
                total -= k
        if total > 0:
            return True
    return False


def outgrows(chosen, n):
    """By the powers of the ages, with the mode at each age."""
    for e in map(Fraction, AGES):
        gain = Fraction(1)
        for (start, end, tl, tr, exact), k in zip(chosen, n):
            if end < tr and end < e:
                gain = Fraction(0)
            elif exact and end == tr and end < e:
                gain *= (e / Fraction(end)) ** int(k)
            elif start > tl and start > e:
                since = e if tl == -INF else max(e, Fraction(tl))
                gain /= (Fraction(start) / since) ** int(k)
        some = any(r[4] and r[1] == r[3] < e for r in chosen)
        if gain >= 1 and some:
            return True
    return False


def check(far_out, picked, n, tally):
    chosen = [EVERY_ROW[k] for k in picked]
    if one_age(chosen):
        return
    rows = rows_from(chosen, n)
    says = tm._gathers_before(rows)
    assert says == starts_before(chosen, n), (chosen, n)
    assert says == grows(far_out["power laws"], picked, n), (chosen, n)
    logs = tm._outgrows(rows, logs=True)
    assert logs == outgrows(chosen, n), (chosen, n)
    assert logs == grows(far_out["frechets"], picked, n), (chosen, n)
    tally[says, logs] = tally.get((says, logs), 0) + 1


def test_every_set_of_two_and_three_rows(far_out):
    tally: dict = {}
    for k in (2, 3):
        for picked in itertools.combinations_with_replacement(
            range(len(EVERY_ROW)), k
        ):
            check(far_out, picked, [1] * k, tally)
    assert tally == {
        (False, False): 5967,
        (True, False): 135,
        (True, True): 90,
    }


def test_random_sets_with_several_units_a_row(far_out):
    rng = np.random.default_rng(20261225)
    tally: dict = {}
    for _ in range(1500):
        k = int(rng.integers(3, 7))
        others = rng.integers(len(EVERY_ROW), size=k - 1)
        picked = [int(rng.choice(AT_OWN_END)), *map(int, others)]
        check(far_out, picked, rng.integers(1, 5, size=k).tolist(), tally)
    assert tally[True, False] > 100 and tally[False, False] > 500


@pytest.mark.parametrize(
    "last, proven", [(3.0, True), (3.0 - 1e-15, True), (3.0 + 1e-15, False)]
)
def test_a_gain_that_just_makes_up_the_loss_is_settled_exactly(last, proven):
    """At 1, 2 and 3 the first gains 1 and the last loses 1: the likelihood
    still rises, as the log of ``1 / s`` for each failure. (Next to that it is
    the last digit that decides.)"""
    chosen = [
        (1.0, 1.0, -INF, 1.0, True),
        (2.0, 2.0, -INF, INF, True),
        (last, last, -INF, INF, True),
    ]
    assert last != 3.0 or tm._outgrows(rows_from(chosen, [1, 1, 1]))
    assert tm._outgrows(rows_from(chosen, [1, 1, 1])) == proven
    # The same on the logs, at 1, 2 and 4
    chosen[2] = (last + 1, last + 1, -INF, INF, True)
    assert tm._outgrows(rows_from(chosen, [1, 1, 1]), logs=True) == proven
    with mp.workdps(50):

        def at(s):
            z = [(mp.mpf(x) - 2) / s for x in (1, 2, last)]
            own = -z[0] - mp.log(s)
            return own + sum(-v - mp.exp(-v) - mp.log(s) for v in z[1:])

        values = [at(mp.mpf(10) ** -k) for k in (4, 10, 18, 26)]
    assert (values[3] > values[2] > values[1] > values[0]) == proven


def test_a_generalised_gamma_on_the_way_up():
    """``y = m - b log G``, ``G ~ Gamma(b)``, with ``m`` between 1 and 3: the
    package's likelihood, against 60 digits."""
    x, tr = [1.0, 3.0, 5.0, 8.0], [1.0, INF, INF, INF]
    data = sp.SurpyvalData(x, tr=tr)

    def in_digits(b, m):
        with mp.workdps(60):
            b, m = mp.mpf(b), mp.mpf(m)

            def log_density(v):
                g = mp.exp((m - mp.log(v)) / b)
                return b * mp.log(g) - g - mp.log(b * mp.gamma(b) * v)

            first = mp.exp(m / b)
            total = log_density(1)
            total -= mp.log(mp.gammainc(b, first, mp.inf, regularized=True))
            return float(total + sum(log_density(v) for v in x[1:]))

    values = []
    for b in (0.5, 0.2, 0.1):
        sigma, Q = b**0.5, -(b**-0.5)
        params = (0.5 - b * np.log(b), sigma, Q)
        own = -sp.GeneralizedGamma._neg_ll_func(data, *params, 0.0, 0.0, 1.0)
        assert own == pytest.approx(in_digits(b, 0.5), abs=1e-7)
        values.append(own)
    values.append(in_digits(0.02, 0.5))
    assert values[0] < values[1] < values[2] < values[3]
    assert values[3] > 15


def refused(name, x, **options):
    with pytest.raises(NoFiniteMaximumError, match="without end") as error:
        getattr(sp, name).fit(x, **options)
    return str(error.value)


LATER = {"x": [1, 3, 5, 8, 9], "tr": [1, INF, INF, INF, INF]}


@pytest.mark.parametrize("name", ["GeneralizedGamma", "GeneralizedF"])
def test_the_generalised_families_are_refused(name):
    said = refused(name, **LATER)
    assert "x and its tr both 1" in said
    assert "Give such a failure as an interval" in said
    # With each option that leaves the family those laws
    for options in ({"lfp": True}, {"offset": True}, {"hr": 0.5}):
        refused(name, **LATER, **options)
    # Another failure at 1, in a longer window, takes nothing away
    refused(name, [1, 1, 3, 5, 8], tr=[1, INF, INF, INF, INF])
    # One unit known only to have failed by 1 does, and two gain more
    c = [0, 0, -1, 0, 0]
    c, tr = [*c, 0], [1, 1, INF, INF, INF, INF]
    refused(name, [1, 1, 1, 3, 5, 8], c=c, tr=tr)


def test_what_is_not_proven_is_fitted():
    """By every reason that ends the argument."""
    fit = sp.GeneralizedGamma.fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # As an interval that ends there
        x = [[0.5, 1], [3, 3], [5, 5], [8, 8]]
        c, tr = [2, 0, 0, 0], [1, INF, INF, INF]
        assert np.isfinite(fit(x, c=c, tr=tr).neg_ll())
        # With an earlier failure in a longer window
        x, tr = [0.5, 1, 3, 5, 8], [INF, 1, INF, INF, INF]
        assert np.isfinite(fit(x, tr=tr).neg_ll())
        # With as many known only to have failed by then
        c, tr = [0, -1, 0, 0, 0], [1, INF, INF, INF, INF]
        assert np.isfinite(fit([1, 1, 3, 5, 8], c=c, tr=tr).neg_ll())


def test_an_exponentiated_weibull_is_refused_where_its_limit_is():
    said = refused("ExpoWeibull", [1, 3, 3.2, 3.5], tr=[1, INF, INF, INF])
    assert "the failures gather at 3, later than that time" in said
    refused("ExpoWeibull", [1, 2, 4], tr=[1, INF, INF])
    refused("GumbelLEV", [1, 2, 3], tr=[1, INF, INF])
    refused("GumbelLEV", [1, 5, 6], tr=[1, INF, INF], lfp=True)
    data = sp.SurpyvalData(**LATER)
    # (the later failures lose more than the first gains)
    assert tm.own_end_proves_none(sp.ExpoWeibull, data) is None


def test_a_support_that_starts_at_the_failure():
    """A ``Uniform`` gave a log-likelihood of infinity, "verified"."""
    refused("Uniform", **LATER)
    refused("Exponential", **LATER, offset=True)
    refused("Rayleigh", **LATER, offset=True)
    assert sp.Exponential.fit(**LATER).maximum != "no finite maximum"

    def says(name, x, c, tr):
        data = sp.SurpyvalData(x, c=c, tr=tr)
        dist = getattr(sp, name)
        return (
            tm.own_end_proves_none(dist, data, name != "Uniform") is not None
        )

    # Another failure at 1 in a longer window: a density that is 0 where the
    # support starts loses what the first gains
    x, tr = [1, 1, 3, 5], [1, INF, INF, INF]
    names = ["Uniform", "Exponential", "Rayleigh"]
    assert [says(n, x, [0] * 4, tr) for n in names] == [True, True, False]
    assert [says(n, x, [0, -1, 0, 0], tr) for n in names] == [False] * 3
    # A window that ends before 1 would be left with no chance at all
    x, tr = [1, [0.2, 0.5], 3, 5], [1, 0.5, INF, INF]
    x = [[1, 1], [0.2, 0.5], [3, 3], [5, 5]]
    assert [says(n, x, [0, 2, 0, 0], tr) for n in names] == [False] * 3
    data = sp.SurpyvalData(x, c=[0, 2, 0, 0], tr=tr)
    assert tm.own_end_proves_none(sp.GeneralizedGamma, data) is not None


@pytest.mark.parametrize("seed", range(3))
def test_a_beta4_is_fitted_to_a_failure_at_its_own_end(seed):
    """Where the ends of its support ran off it was refused, for a ``tl``
    that the data do not have: in a mirror image of them made inside the
    fit."""
    rng = np.random.default_rng([5, seed])
    x, tr = rng.normal(10, 1, 40), rng.uniform(9, 15, 40)
    x, tr = x[x < tr], tr[x < tr]
    tr[4] = x[4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta4.fit(x, tr=tr)
    with mp.workdps(30):
        alpha, beta, low, high = map(mp.mpf, model.params)

        def below(v):
            share = (min(mp.mpf(v), high) - low) / (high - low)
            return mp.betainc(alpha, beta, 0, share, regularized=True)

        total = mp.mpf(0)
        for v, end in zip(x, tr):
            share = (mp.mpf(v) - low) / (high - low)
            total += (alpha - 1) * mp.log(share)
            total += (beta - 1) * mp.log(1 - share)
            total -= mp.log(mp.beta(alpha, beta) * (high - low) * below(end))
    assert -model.neg_ll() == pytest.approx(float(total), abs=1e-5)
