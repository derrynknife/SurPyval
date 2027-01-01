"""Whether truncated data leave a location-scale family with a maximum.

Three things are checked against a second derivation: what the rows settle
(against the definition, in exact arithmetic), the likelihood of a member far
out (against 60-digit arithmetic) and the limits that a fit has to beat
(against a direct search far out, on every small case). Then what the fits
make of them."""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr

import surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters import mle
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)

mp = pytest.importorskip("mpmath")

INF = np.inf
SEVEN = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
#: One family for each law, on the ages themselves
FOUR = {
    "Normal_": "normal",
    "Logistic_": "logistic",
    "Gumbel_": "smallest",
    "GumbelLEV_": "largest",
}
AGES = [1.0, 2.0, 3.5]


def every_row():
    """Every row that says something, on three ages: ``(start, end, tl, tr,
    exact)``."""
    out = []
    for tl, tr in itertools.product([-INF, 1.0, 2.0], [2.0, 3.5, INF]):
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


def rows_from(chosen, n=None):
    table = np.array([row[:4] for row in chosen], dtype=float)
    exact = np.array([row[4] for row in chosen])
    n = np.ones(len(chosen)) if n is None else np.asarray(n, dtype=float)
    return Rows(*table.T, n, exact)


def passed(model):
    """Whether a fit is the maximum by every check of it, proven or not."""
    return model.maximum in PASSED_CHECKS


def fitted(name, **data):
    """The model, and what its fit warned."""
    dist = name if not isinstance(name, str) else getattr(sp, name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(**data)
    return model, [str(w.message) for w in caught]


# What the rows settle, by the definition, in exact arithmetic
# ------------------------------------------------------------


def explained(row, age):
    """How a law with every failure at ``age`` explains ``row``: 2 where a
    law close to it gives the row all of its window's probability (or an
    exact failure's density without end), 1 where it gives it a share, 0
    where it gives it none."""
    start, end, tl, tr, exact = row
    # The failures inside the window gather where it is nearest to the age
    if age <= tl:
        return 2 if start == tl else 0
    if age >= tr:
        return 2 if end == tr else 0
    if exact:
        return 2 if start == age else 0
    if start < age < end:
        return 2
    return 1 if age in (start, end) else 0


def ages_to_try(rows):
    """Every age that the rows can tell from the others, as fractions."""
    ends = {Fraction(v) for row in rows for v in row[:4] if np.isfinite(v)}
    ends = sorted(ends)
    between = [(a + b) / 2 for a, b in zip(ends, ends[1:])]
    return [ends[0] - 1, *ends, *between, ends[-1] + 1]


def settled_by_definition(rows):
    if any(
        all(explained(row, age) == 2 for row in rows)
        or (
            any(row[4] for row in rows)
            and all(explained(row, age) > 0 for row in rows)
        )
        for age in ages_to_try(rows)
    ):
        return False
    if any(
        all(explained(row, age) > 0 for row in rows)
        for age in ages_to_try(rows)
    ):
        return None
    ran = any(tl == -INF and start > -INF for start, _, tl, _, _ in rows)
    failed = any(tr == INF and end < INF for _, end, _, tr, _ in rows)
    between = any(
        start > -INF and end < INF and (tl == -INF or tr == INF)
        for start, end, tl, tr, _ in rows
    )
    return True if ran and failed and between else None


def test_what_the_rows_settle_is_what_the_definition_says():
    """On every set of one, two and three rows."""
    counts = {True: 0, False: 0, None: 0}
    for k in (1, 2, 3):
        for rows in itertools.combinations_with_replacement(EVERY_ROW, k):
            says = tm.settled(rows_from(rows))
            assert says is settled_by_definition(rows), rows
            counts[says] += 1
    assert counts == {True: 3561, False: 5338, None: 3441}


def likelihood(rows, law):
    """Of ranges, exactly, under a law that is the weight of the failures in
    each stretch between the ages of ``EVERY_ROW``."""
    ages = sorted({v for row in EVERY_ROW for v in row[:4]})

    def between(start, end):
        return sum(
            w
            for a, b, w in zip(ages, ages[1:], law)
            if start <= a and b <= end
        )

    out = Fraction(1)
    for start, end, tl, tr, _ in rows:
        out *= Fraction(between(start, end), between(tl, tr))
    return out


def test_each_reason_to_refuse_holds_for_every_row():
    """A law spread ever wider, and ranges that only touch, on every set of
    one, two and three rows: the first checked row by row, the second on 300
    laws, most with nearly all failures in a stretch or two."""
    rng = np.random.default_rng(20261226)
    stretches = len({v for row in EVERY_ROW for v in row[:4]}) - 1
    every_law = [
        [int(v) for v in 1 + np.floor(10 ** rng.uniform(0, 9, stretches))]
        for _ in range(300)
    ]
    wide = touch = 0
    for k in (1, 2, 3):
        for rows in itertools.combinations_with_replacement(EVERY_ROW, k):
            read = rows_from(rows)
            side = tm.spread_out_fits(read)
            if side:
                wide += 1
                # Inside a window with one limit the law is level, so all of
                # a range without a second end is in it; outside, everything
                # is on one side
                for start, end, tl, tr, _ in rows:
                    assert tl == -INF or tr == INF
                    assert start == -INF or end == INF
                    if tl == -INF and tr == INF:
                        assert (end == INF) == (side == "after")
            if tm._only_touch(read):
                touch += 1
                (age,) = {
                    age
                    for age in ages_to_try(rows)
                    if all(explained(row, age) > 0 for row in rows)
                }
                shares = [row for row in rows if explained(row, age) == 1]
                before = sum(row[1] == age for row in shares)
                after = len(shares) - before
                assert before and after
                # No law with failures at every age reaches the shares
                best = Fraction(before, before + after) ** before
                best *= Fraction(after, before + after) ** after
                for law in every_law:
                    assert likelihood(rows, law) < best, (rows, law)
    assert (wide, touch) == (355, 420)


# A member's likelihood far out, in 60 digits
# -------------------------------------------


def in_digits(law, m, s, hr=1.0):
    """``(below, above, density)`` of an age under the law, by mpmath, with
    ``hr`` times its hazard."""
    m, s = mp.mpf(m), mp.mpf(s)
    gumbel = (
        lambda z: -mp.expm1(-mp.exp(z)),
        lambda z: mp.exp(-mp.exp(z)),
        lambda z: mp.exp(z - mp.exp(z)),
    )
    below, above, density = {
        "normal": (
            lambda z: mp.erfc(-z / mp.sqrt(2)) / 2,
            lambda z: mp.erfc(z / mp.sqrt(2)) / 2,
            lambda z: mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi),
        ),
        "logistic": (
            lambda z: 1 / (1 + mp.exp(-z)),
            lambda z: 1 / (1 + mp.exp(z)),
            lambda z: mp.exp(-z) / (1 + mp.exp(-z)) ** 2,
        ),
        "smallest": gumbel,
        "largest": (
            lambda z: gumbel[1](-z),
            lambda z: gumbel[0](-z),
            lambda z: gumbel[2](-z),
        ),
    }[law]
    if hr != 1:
        below, above, density = with_ratio(below, above, density, mp.mpf(hr))

    def at(f, low, high):
        def value(y):
            if mp.isinf(y):
                return mp.mpf(high if y > 0 else low)
            return f((y - m) / s)

        return value

    return at(below, 0, 1), at(above, 1, 0), at(lambda z: density(z) / s, 0, 0)


def with_ratio(below, above, density, hr):
    """The three with a survival of ``above`` to the power ``hr``."""

    def failed(z):
        # (from the smaller of the two, which has all its digits)
        if below(z) < 0.5:
            return -mp.expm1(hr * mp.log1p(-below(z)))
        return 1 - above(z) ** hr

    return (
        failed,
        lambda z: above(z) ** hr,
        lambda z: hr * density(z) * above(z) ** (hr - 1),
    )


def likelihood_in_digits(name, rows, m, s, digits=60, hr=1.0):
    law, logs = tm._FAMILIES[name][:2]
    with mp.workdps(digits):
        below, above, density = in_digits(law, m, s, hr)

        def scale(v):
            if np.isinf(v):
                return mp.mpf(v)
            return mp.log(mp.mpf(v)) if logs else mp.mpf(v)

        def mass(low, high):
            # (the tail in which the two are the smaller)
            if above(low) < below(high):
                return above(low) - above(high)
            return below(high) - below(low)

        total = mp.mpf(0)
        for start, end, tl, tr, n, exact in zip(*rows):
            a, b, low, high = (scale(v) for v in (start, end, tl, tr))
            if exact:
                top = density(a) / (mp.mpf(start) if logs else 1)
            else:
                top = mass(a, b)
            total += mp.mpf(n) * (mp.log(top) - mp.log(mass(low, high)))
        return float(total) if mp.isfinite(total) else -INF


@pytest.mark.parametrize("name", tm._FAMILIES)
def test_a_members_likelihood_holds_far_out(name):
    """At spreads from a hundredth of the ages' to 1e12 times it, and
    locations up to a million spreads away."""
    rng = np.random.default_rng([1, sorted(tm._FAMILIES).index(name)])
    checked = 0
    for _ in range(120):
        chosen = [EVERY_ROW[k] for k in rng.integers(len(EVERY_ROW), size=3)]
        rows = rows_from(chosen, rng.integers(1, 4, size=3))
        s = 10 ** rng.uniform(-2, 12)
        away = rng.choice([-1, 0, 1]) * s * 10 ** rng.uniform(-2, 6)
        m = rng.uniform(0, 2) + away
        expected = likelihood_in_digits(name, rows, m, s)
        if expected < -1e6:
            continue
        found = tm.log_likelihood_of(name, rows, m, s)[0]
        np.testing.assert_allclose(found, expected, rtol=1e-11, atol=1e-11)
        checked += 1
    assert checked > 60


@pytest.mark.parametrize("hr", [0.1, 0.7, 6.0])
@pytest.mark.parametrize("name", tm._FAMILIES)
def test_a_members_likelihood_holds_with_a_hazard_ratio(name, hr):
    rng = np.random.default_rng([2, sorted(tm._FAMILIES).index(name)])
    checked = 0
    for _ in range(60):
        chosen = [EVERY_ROW[k] for k in rng.integers(len(EVERY_ROW), size=3)]
        rows = rows_from(chosen, rng.integers(1, 4, size=3))
        s = 10 ** rng.uniform(-2, 12)
        away = rng.choice([-1, 0, 1]) * s * 10 ** rng.uniform(-2, 5)
        m = rng.uniform(0, 2) + away
        expected = likelihood_in_digits(name, rows, m, s, 60, hr)
        if expected < -1e6:
            continue
        found = tm.log_likelihood_of(name, rows, m, s, hr)[0]
        np.testing.assert_allclose(found, expected, rtol=1e-10, atol=1e-10)
        checked += 1
    assert checked > 30


@pytest.mark.parametrize("hr", [1.0, 0.1, 6.0])
@pytest.mark.parametrize("name", ["Normal_", "LogNormal_"])
def test_a_normals_likelihood_holds_on_the_way_to_a_law(name, hr):
    """Where the density falls or rises at one rate across the ages, the mean
    is up to 1e6 spreads away and the logs of the chances are of the size of
    1e12: their difference was 2e-4 out, and a fit was sent there."""
    chosen = [(1.0, 1.0, -INF, 3.5), (1.0, 2.0, -INF, 3.5)]
    chosen += [(2.0, 2.0, 1.0, 3.5), (1.0, 2.0, 1.0, 3.5)]
    exact = np.array([True, False, True, False])
    rows = Rows(*np.array(chosen).T, np.array([1.0, 2.0, 1.0, 3.0]), exact)
    for s in 10.0 ** np.arange(1, 7):
        for rate in (-3.0, -0.5, 0.5, 3.0):
            m = rate * s**2
            expected = likelihood_in_digits(name, rows, m, s, 60, hr)
            found = tm.log_likelihood_of(name, rows, m, s, hr)[0]
            if expected > -1e6:
                np.testing.assert_allclose(found, expected, rtol=1e-10)


@pytest.mark.parametrize("hr", [1.0, 0.3, 4.0])
def test_it_is_the_packages_likelihood_near_the_data(hr):
    data = sp.SurpyvalData(
        x=[[3, 3], [4, 4], [5, 7], [6, 6], [2.5, 2.5], [8, 8]],
        c=[0, 0, 2, 1, -1, 0],
        n=[2, 1, 1, 3, 1, 1],
        tl=[1, 0, 2, 1.5, -INF, 2],
        tr=[9, INF, 8, 7, 4, INF],
    )
    params = {"LogNormal": (1.5, 0.6), "Weibull": (5.0, 2.0)}
    params["LogLogistic"] = (5.0, 3.0)
    for name in SEVEN:
        dist, at = getattr(sp, name), params.get(name, (5.0, 2.0))
        package = -dist._neg_ll_func(data, *at, 0.0, 0.0, 1.0, hr=hr)
        found = tm.likelihood_at(dist, data, at, hr)
        np.testing.assert_allclose(found, package, rtol=1e-12)
    counts = sp.SurpyvalData([2, 3, 5], c=[0, 1, -1], tl=[0, 2, 1], tr=9)
    for dist, at in (
        (sp.DiscreteWeibull, (0.9, 1.4)),
        (sp.Discretize(sp.LogNormal), (1.2, 0.5)),
    ):
        package = -dist._neg_ll_func(counts, *at, 0.0, 0.0, 1.0, hr=hr)
        found = tm.likelihood_at(dist, counts, at, hr)
        np.testing.assert_allclose(found, package, rtol=1e-12)


# The limits, against a direct search far out
# -------------------------------------------

#: The factors by which a density in a window falls from one unit of age to
#: the next that the search far out goes through, in logs
FALLS = np.geomspace(1e-4, 1e4, 97)


def far_out(law, tiny):
    """``(slope, level)`` of members ``z = slope y + level`` far out: spread
    ``1 / tiny`` times the ages', or with the ages far in one tail."""
    level = np.linspace(-9, 9, 73)
    parts = [(np.full(73, tiny), level)]
    far = 40.0 if tiny > 1e-4 else 400.0
    wide = FALLS / FALLS[-1] / tiny
    for side in (1, -1):
        if law == "normal":
            parts.append((np.full(97, tiny), side * FALLS / tiny))
        elif law == "logistic":
            parts += [(FALLS, np.full(97, side * far))]
            parts += [(wide, np.full(97, side * far))]
        elif (law == "smallest") == (side > 0):
            parts.append((np.full(97, tiny), side * np.log(FALLS / tiny)))
        else:
            parts += [(FALLS, np.full(97, side * far))]
            parts += [(wide, np.full(97, side * far))]
    return (np.concatenate(v) for v in zip(*parts))


def best_far_out(name, rows, tiny):
    """The highest log-likelihood that a search far out finds."""
    ends = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    middle, wide = (ends.min() + ends.max()) / 2, np.ptp(ends)

    def improved(m, s, along):
        values = tm.log_likelihood_of(name, rows, m, s)
        k = int(np.argmax(values))
        if not np.isfinite(values[k]):
            return values[k]
        moved = minimize_scalar(
            lambda t: -tm.log_likelihood_of(name, rows, *along(k, t))[0],
            bounds=(-0.3, 0.3),
            method="bounded",
        )
        return max(values[k], -moved.fun)

    slope, level = far_out(FOUR[name], tiny)

    def along(k, t):
        # (in the one that sets how fast the density falls)
        a, b = slope[k], level[k]
        if abs(b) in (40.0, 400.0):
            a = a * np.exp(t)
        else:
            b = b * np.exp(t) if abs(b) > 20 else b + t
        return middle - wide * b / a, wide / a

    spread = improved(middle - wide * level / slope, wide / slope, along)
    narrow = tiny * wide
    places = np.concatenate(
        [age + np.linspace(-6, 6, 49) * narrow for age in np.unique(ends)]
        + [np.linspace(ends.min() - wide, ends.max() + wide, 61)]
    )
    spike = improved(
        places,
        np.full(len(places), narrow),
        lambda k, t: (places[k] + t * narrow, narrow),
    )
    return max(spread, spike)


def by_the_data(name, rows):
    """The highest log-likelihood on a grid next to the data."""
    ends = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    middle, wide = (ends.min() + ends.max()) / 2, np.ptp(ends)
    s, m = np.meshgrid(np.geomspace(0.02, 20, 30), np.linspace(-3, 3, 41))
    return tm.log_likelihood_of(
        name, rows, middle + wide * m.ravel(), wide * s.ravel()
    ).max()


def check_far_out(rows, tally):
    says, limit = tm.settled(rows), tm.number_to_beat(rows, False)
    best = limit.log_likelihood
    # What the rows say and the number agree
    assert (best == -INF) == (says is True) and (best == INF) == (
        says is False and bool(rows.exact.any())
    )
    if says is None and not rows.exact.any():
        assert (best == 0) == bool(tm.spread_out_fits(rows))
    for name in FOUR:
        if name == "GumbelLEV_" and tm.at_own_end(rows):
            continue
        near, far = (best_far_out(name, rows, t) for t in (1e-3, 1e-6))
        if best == -INF:
            # The likelihood falls on every way out
            assert far < near and far < by_the_data(name, rows)
        elif best == INF:
            assert far > near + 1
        else:
            # It gets as close to the number as this search does, and no
            # member this far out is above it
            assert abs(far - best) < 1e-4 * np.sum(rows.n)
        tally[limit.kind] = tally.get(limit.kind, 0) + 1


def tells_two_ages(rows):
    """Whether the rows and their windows have more than one age between
    them: with one, the likelihood depends on one number alone."""
    ends = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    return np.ptp(ends) > 0


@pytest.mark.parametrize("part", range(4))
def test_the_limits_are_what_a_search_far_out_finds(part):
    """On every fifth pair of rows. (All 820 held when this was written.)"""
    pairs = list(itertools.combinations_with_replacement(EVERY_ROW, 2))
    tally: dict = {}
    for pair in pairs[part::20]:
        rows = rows_from(pair, (1, 2))
        if tells_two_ages(rows):
            check_far_out(rows, tally)
    assert set(tally) == {"", "one age", "flat", "power"}


@pytest.mark.parametrize("size", [3, 5])
def test_the_limits_on_larger_sets(size):
    rng = np.random.default_rng([2, size])
    tally: dict = {}
    for _ in range(25):
        chosen = rng.integers(len(EVERY_ROW), size=size)
        rows = rows_from(
            [EVERY_ROW[k] for k in chosen], rng.integers(1, 4, size=size)
        )
        check_far_out(rows, tally)
    assert len(tally) >= 3


def test_late_entry_with_exact_failures_has_a_formula():
    """Units that all entered late, failed or running: a power law on the
    logs with ``h`` the failures over the time watched, on the logs."""
    x = np.array([30.0, 42.0, 55.0, 61.0, 78.0])
    c, tl = np.array([0, 0, 1, 0, 0]), np.array([10.0, 20, 25, 40, 50])
    d, y = np.sum(c == 0), np.log(x)
    h = d / np.sum(y - np.log(tl))
    data = sp.SurpyvalData(x, c, tl=tl)
    for name in ("Weibull", "LogNormal", "LogLogistic"):
        limit = tm.best_limit(getattr(sp, name), data)
        assert (limit.kind, limit.side) == ("power", 1)
        np.testing.assert_allclose(
            limit.log_likelihood,
            d * (np.log(h) - 1) - np.sum(y[c == 0]),
            rtol=1e-13,
        )
    h = d / np.sum(x - tl)
    limit = tm.best_limit(sp.Gumbel, data)
    np.testing.assert_allclose(
        limit.log_likelihood, d * (np.log(h) - 1), rtol=1e-13
    )


def late_entry(k):
    """Sample ``k`` of units that all entered late, 2 to 8 rows of them,
    failed or running, some of several units: ``y``, ``c``, ``n`` and the
    entries. (For a LogNormal, the logs of the ages.)"""
    rng = np.random.default_rng([7, k])
    size = int(rng.integers(2, 9))
    entry = rng.uniform(0, 3, size)
    y = entry + rng.choice([0.2, 1.0, 3.0]) * rng.exponential(size=size)
    c = (rng.random(size) < rng.choice([0.0, 0.4, 0.7])).astype(int)
    c[0] = 0
    return y, c, rng.choice([1, 1, 1, 2, 5], size), entry


#: The two laws whose hazard rises and is convex: the log of it at ``z``,
#: and of the chance of lasting from ``z`` a further ``t``.
RISING = {
    "normal": (
        lambda z: -0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(-z),
        lambda z, t: log_ndtr(-z - t) - log_ndtr(-z),
    ),
    "smallest": (lambda z: z, lambda z, t: -np.exp(z) * np.expm1(t)),
}


def searched(law, y, c, n, entry):
    """The highest log-likelihood a direct search finds of a location-scale
    ``law`` on ``y``: a grid over the whole plane, climbed from its three
    best points. No further out than 300 scales, where the digits run
    short."""
    log_hazard, log_lasting = RISING[law]

    def value(log_s, a):
        s = np.exp(np.asarray(log_s))[..., None]
        z, seen = (np.asarray(a)[..., None] + v / s for v in (y, entry))
        far = np.maximum(np.abs(z), np.abs(seen)).max(axis=-1) > 300
        z, seen = (np.clip(v, -300, 300) for v in (z, seen))
        rows = np.where(c == 0, log_hazard(z) - np.log(s), 0.0)
        rows = rows + log_lasting(seen, np.minimum((y - entry) / s, 300))
        return np.where(far, -np.inf, rows @ n)

    across = np.concatenate(
        [np.linspace(-20, 20, 81), np.geomspace(20, 290, 25)]
    )
    grid = np.meshgrid(np.linspace(-6, 6, 49), across, indexing="ij")
    high = np.argsort(value(*grid), axis=None)[-3:]
    found = [
        minimize(
            lambda q: -float(value(*q)),
            [axis.flat[k] for axis in grid],
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-9, "fatol": 1e-13},
        )
        for k in high
    ]
    return max(-f.fun for f in found)


@pytest.mark.parametrize("name", ["Normal", "LogNormal", "Gumbel", "Weibull"])
def test_units_that_all_entered_late_and_failed_early(name):
    """Failures no later on average than the middle of the time watched
    leave no maximum: a direct search finds nothing as high as the law with
    a constant hazard. Later ones leave one, which is above it."""
    law, logs, _, _ = tm._FAMILIES[name + "_"]
    tally = {True: 0, False: 0}
    # (sixty samples of its own for each family, 0 to 239)
    first = 60 * ["Normal", "LogNormal", "Gumbel", "Weibull"].index(name)
    for k in range(first, first + 60):
        y, c, n, entry = late_entry(k)
        x, tl = (np.exp(v) if logs else v for v in (y, entry))
        data = sp.SurpyvalData(x, c, n=n, tl=tl)
        rows = tm.truncated_rows(getattr(sp, name), data)
        failed, watched = np.where(c == 0, n, 0), n * (y - entry)
        middle = np.sum(n * (y**2 - entry**2)) / (2 * np.sum(watched))
        later = failed @ y / np.sum(failed) - middle
        # (no sample is a tie)
        came = tm.failures_came(rows, logs)
        assert came == ("early" if later < 0 else "late")
        d = np.sum(failed)
        constant = d * np.log(d / np.sum(watched)) - d
        if tm.settled(rows) is False:  # (one age explains every row)
            continue
        if later < 0:
            # (the search climbs to that law itself, in the last digits)
            assert searched(law, y, c, n, entry) < constant + 1e-9
        elif later > 0.02:
            assert searched(law, y, c, n, entry) > constant + 1e-9
        tally[later < 0] += 1
    assert min(tally.values()) >= 10


#: Units that all entered late, with the failures' mean the middle of the
#: time watched exactly: on the ages, and on their logs to the base 2.
TIED = {
    **dict.fromkeys(["Normal", "Gumbel"], ([2.0, 4, 4.5], [1.0, 3, 3.5])),
    **dict.fromkeys(
        ["LogNormal", "Weibull"], ([16.0, 256, 512], [4, 64, 128])
    ),
}


@pytest.mark.parametrize("name", TIED)
def test_early_failures_are_refused_and_a_tie_is_left_to_the_checks(name):
    dist, (x, tl) = getattr(sp, name), TIED[name]
    fit = dict(c=[0, 0, 1], tl=tl)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert dist.fit(x, **fit).maximum == "no finite maximum"
    assert any("No finite maximum" in str(w.message) for w in caught)
    # one failure a little earlier, with a weight or a hazard ratio too
    logs, spread = tm._FAMILIES[name + "_"][1], dist.parameter_names[1]
    rate = "falls as one over the age" if logs else "constant"
    early = [x[0], x[1] * (1 - 1e-6), x[2]]
    for more in ({}, {"n": [3, 3, 3]}):
        with pytest.raises(NoFiniteMaximumError, match="entered late") as e:
            dist.fit(early, **fit, **more)
        assert rate in str(e.value) and f"fix {spread}" in str(e.value)
    data = sp.SurpyvalData(early, fit["c"], tl=tl)
    assert tm.windows_prove_none(dist, data, 2.5).limit is not None
    # a weight counts as so many units: three more running units, seen late
    rows = tm.truncated_rows(dist, sp.SurpyvalData(x, fit["c"], tl=tl))
    assert tm.failures_came(rows, logs) == ""
    more = rows._replace(n=np.array([1, 1, 4]))
    assert tm.failures_came(more, logs) == "early"
    # the scale held: there is a maximum
    dist.fit(early, **fit, fixed={spread: 1.0})


def above_the_constant_hazard(name, x, tl, c, n):
    """How much more likely the best of some members of ``name`` is than the
    law with a constant hazard, in 60 digits."""
    logs = tm._FAMILIES[name + "_"][1]
    with mp.workdps(60):
        y, entry = ([mp.mpf(float(v)) for v in w] for w in (x, tl))
        if logs:
            y, entry = ([mp.log(v) for v in w] for w in (y, entry))
        n, units = [mp.mpf(int(k)) for k in n], range(len(y))
        failed = [i for i in units if c[i] == 0]
        d = mp.fsum(n[i] for i in failed)
        seen = mp.fsum(n[i] * (y[i] - entry[i]) for i in units)
        h, mid = d / seen, (max(y) + min(entry)) / 2

        def member(e):
            """The one whose log hazard rises by about ``e`` a unit of y."""
            if name in ("Gumbel", "Weibull"):
                lasted = [
                    mp.exp(e * (a - mid)) - mp.exp(e * (b - mid))
                    for a, b in zip(y, entry)
                ]
                # (with the best scale for the shape, which has a formula)
                a = d * e / mp.fsum(k * v for k, v in zip(n, lasted))
                rise = mp.fsum(n[i] * e * (y[i] - mid) for i in failed)
                return d * (mp.log(a) - 1) + rise
            sigma = mp.sqrt(h / e) / h
            z = h * sigma

            def at(z):
                past = [z + (v - mid) / sigma for v in y]
                met = [z + (v - mid) / sigma for v in entry]
                total = mp.fsum(
                    k
                    * (
                        (mp.log(mp.npdf(a) / sigma) if i in failed else 0)
                        + (0 if i in failed else mp.log(mp.ncdf(-a)))
                        - mp.log(mp.ncdf(-b))
                    )
                    for i, k, a, b in zip(units, n, past, met)
                )
                return total

            # (the best level for the scale, by a parabola twice)
            for step in (mp.mpf("1e-2"), mp.mpf("1e-6")):
                low, here, high = at(z - step), at(z), at(z + step)
                z += step * (low - high) / (2 * (low - 2 * here + high))
            return at(z)

        best = max(member(mp.mpf(10) ** (-k / mp.mpf(2))) for k in range(24))
        return float(best - d * (mp.log(h) - 1))


#: Rows as in ``TIED`` with the failures' mean later than the middle of the
#: time watched, by this share of the second age.
LATER = [1e-3, 1e-5]


@pytest.mark.parametrize("later", LATER)
@pytest.mark.parametrize("name", TIED)
def test_failures_that_came_later_leave_a_maximum(name, later):
    """However little later than the middle of the time watched: a member of
    the family is more likely than the law with a constant hazard (in 60
    digits), so a fit does not say that there is no maximum, though it
    cannot see the difference."""
    dist, (x, tl) = getattr(sp, name), TIED[name]
    x, c, n = [x[0], x[1] * (1 + later), x[2]], [0, 0, 1], [1, 1, 1]
    above = above_the_constant_hazard(name, x, tl, c, n)
    assert 0 < above < 1e-4
    tied = above_the_constant_hazard(name, TIED[name][0], tl, c, n)
    assert tied <= 0
    data = sp.SurpyvalData(x, c, tl=tl)
    limit = tm.best_limit(dist, data)
    assert limit.passed and (limit.kind, limit.side) == ("power", 1)
    assert tm.limit_to_beat(dist, data) is None
    for hr in (1.0, 2.5):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = dist.fit(x, c, tl=tl, hr=hr)
        assert fit.maximum in ("verified", "not proven", "unverified")
        said = [str(w.message) for w in caught]
        assert not any("No finite maximum" in m for m in said)
        # one warning, also of a fit that passes the checks but is no more
        # likely than that law: its mu was -266 where the best is -8,000
        level = not limit.beaten_by(-fit.neg_ll())
        warned = (
            level
            if fit.maximum == "not proven"
            else (fit.maximum == "unverified")
        )
        assert len(said) == warned
        if said and fit.maximum == "not proven":
            assert "the parameters can change by far" in said[0]
        assert all(
            "so there is a maximum, but it can be far from the data" in m
            and "may have no maximum" not in m
            and f"fix {dist.parameter_names[1]} with" in m
            for m in said
        )
        # and no parameter is said to have run off
        assert not fit._runaway
        if name == "Gumbel" and hr == 1:
            # (its proof is tried from far out too, however level it is)
            law = tm.number_to_beat(tm.truncated_rows(dist, data), False)
            assert -fit.neg_ll() > law.log_likelihood - 1e-7


@pytest.mark.parametrize("name", TIED)
def test_no_origin_or_unit_makes_a_fit_refused(name):
    """Failures not early in one unit, or from one origin, are not early in
    another, whatever the digits lost on the way: random samples, some with
    ages a millionth apart, and ties with one age moved by next to nothing."""
    logs, dist = tm._FAMILIES[name + "_"][1], getattr(sp, name)

    def early(x, c, n, tl):
        rows = tm.truncated_rows(dist, sp.SurpyvalData(x, c, n=n, tl=tl))
        return tm.failures_came(rows, logs) == "early"

    if logs:
        moves = [(k, 0.0) for k in (1e-200, 1e-9, 1 / 3, 86400.0, 1e200)]
    else:
        moves = [(1.0, a) for a in (-1e3, 1 / 3, 1e6, 1e9, 1.7e12)]
        moves += [(k, 0.0) for k in (1e-200, 1e-9, 1 / 3, 1e200)]
        moves += [(1e-9, 7.0), (1e3, -1e12)]
    asked, refused = 0, 0
    for k in range(150):
        y, c, n, tl = late_entry(1000 + k)
        if logs:
            # (the ages about 1, or about 1e9 with 3e-6 of it between them)
            narrow = k % 3 == 0
            y, tl = (
                1.3e9 * (1 + 1e-6 * v) if narrow else np.exp(v)
                for v in (y, tl)
            )
        samples = [(y, c, n, tl)]
        if k < 60:
            x, tie = (np.array(v, float) for v in TIED[name])
            x[1] *= 1 + (k - 30) * 1e-15 * 4.0 ** (k % 7)
            samples.append((x, np.array([0, 0, 1]), np.ones(3, int), tie))
        for y, c, n, tl in samples:
            at_first = early(y, c, n, tl)
            for unit, origin in moves:
                x, entry = unit * y + origin, unit * tl + origin
                if not np.all(x > entry):  # (no digits left between them)
                    continue
                now = early(x, c, n, entry)
                assert at_first or not now
                asked, refused = asked + 1, refused + now
    assert asked > 800 and refused > 200


def test_early_failures_prove_nothing_of_other_rows():
    """The proof is of exact failures and running units that all entered
    late, seen without an upper limit."""
    x, c, tl = [2.1, 3.2, 5.1, 10.0, 12.0], [0, 0, 0, 1, 1], [2, 3, 5, 4, 3]

    def early(x=x, c=c, tl=tl, tr=None):
        data = sp.SurpyvalData(x, c, tl=tl, tr=tr)
        rows = tm.truncated_rows(sp.Normal, data)
        return tm.failures_came(rows, False) == "early"

    assert early()
    assert not early(tl=[2, 3, 5, 4, -INF])
    assert not early(tr=[INF, 9, INF, INF, INF])
    assert not early(c=[0, 0, 0, 1, -1])
    assert not early(x=[*x[:4], [12.0, 13.0]], c=[0, 0, 0, 1, 2])
    # and of a family whose hazard is not convex, or falls
    data = sp.SurpyvalData(x, c, tl=tl)
    for name in ("Logistic", "LogLogistic", "GumbelLEV"):
        assert tm.windows_prove_none(getattr(sp, name), data) is None


def late_entry_in_digits(x, tl, n, logs):
    """The formula in 60 digits, for failures alone."""
    with mp.workdps(60):
        x, tl, n = ([mp.mpf(float(v)) for v in w] for w in (x, tl, n))
        seen = [
            mp.log(a) - mp.log(b) if logs else a - b for a, b in zip(x, tl)
        ]
        d = mp.fsum(n)
        h = d / mp.fsum(k * v for k, v in zip(n, seen))
        taken = mp.fsum(k * mp.log(a) for k, a in zip(n, x)) if logs else 0
        return float(d * (mp.log(h) - 1) - taken)


@pytest.mark.parametrize("logs", [False, True])
def test_the_limits_hold_for_ages_close_together_and_far_apart(logs):
    """A search over a grid of rates missed the best where each unit entered
    just before it failed, in ages far apart. And the ages' differences are
    taken before they are scaled: up to 1e-13 of them, and 1e8 units a row."""
    dist = sp.Weibull if logs else sp.Normal
    if logs:
        x = np.array([1.0, 2.0, 1000.0])
        tl, value = x * np.exp(-1e-5), 23.937873935
    else:
        x, value = np.array([10.0, 1e5, 5e5]), -3.0
        tl = x - 1
    limit = tm.best_limit(dist, sp.SurpyvalData(x, tl=tl))
    assert limit.log_likelihood == pytest.approx(value, rel=1e-10)
    rng = np.random.default_rng([5, int(logs)])
    checked = 0
    for _ in range(200):
        size = rng.integers(1, 7)
        x = 10 ** rng.uniform(0, rng.choice([1, 3, 6]), size)
        tl = x * (1 - 10 ** rng.uniform(-13, -0.1, size))
        n = (10 ** rng.uniform(0, rng.choice([1, 8]), size)).astype(int)
        limit = tm.best_limit(dist, sp.SurpyvalData(x, n=n, tl=tl))
        if limit.kind != "power" or limit.side < 0:
            continue
        exact = late_entry_in_digits(x, tl, n, logs)
        assert limit.log_likelihood == pytest.approx(exact, rel=1e-12)
        checked += 1
    assert checked > 150


def test_ages_a_millionth_apart_settle_as_any_others():
    """A linear programme's tolerance is about that, and it read them as
    one age."""
    data = sp.SurpyvalData(
        [1, 1 + 1e-7, 1000], c=[0, 0, -1], tl=[-INF, -INF, 0.5]
    )
    assert tm.settled(tm.truncated_rows(sp.Weibull, data)) is True


def test_a_limit_allows_for_the_rounding_of_many_units():
    """Where 30 million units share a row, its last digits add up to more
    than the margin of the comparison."""
    n = [693, 30099360, 2, 1]
    data = sp.SurpyvalData(
        x=[[1.37, 44313.0], [2.11, 45.9], [2.13, 2.13], [1.39, 1.39]],
        c=[2, 2, 0, 0],
        n=n,
        tl=[1.37, 2.11, 1.37, 1.37],
        tr=[INF, 787376.0, 787376.0, INF],
    )
    limit = tm.best_limit(sp.Normal, data)
    best = limit.log_likelihood
    assert limit.rounding == pytest.approx(1e-14 * sum(n))
    assert not limit.beaten_by(best + 1e-7)
    assert limit.beaten_by(best + 1e-6)


def test_the_limit_as_the_law_to_beat():
    """In the form of the law that data without windows give."""
    late = {"x": [12, 23, 27, 95, 140], "c": [0, 0, 0, 1, 1]}
    data = sp.SurpyvalData(**late, tl=[10, 20, 25, 40, 50])
    law = tm.limit_to_beat(sp.LogNormal, data)
    assert law.log_likelihood == pytest.approx(-11.11085, abs=1e-5)
    assert law.what.startswith("a density that falls as a power of the age")
    assert not law.beaten_by(-11.11094) and law.beaten_by(-11.1108)
    law = tm.limit_to_beat(sp.Gumbel, data)
    assert "falls exponentially with the age" in law.what
    # None where the rows settle it, with an option, and for other data
    assert tm.limit_to_beat(sp.LogNormal, data, offset=True) is None
    assert tm.limit_to_beat(sp.Gamma, data) is None
    assert tm.limit_to_beat(sp.LogNormal, sp.SurpyvalData(**late)) is None
    settles = sp.SurpyvalData([1, 5], c=[0, 1], tl=[0, 1])
    assert tm.limit_to_beat(sp.LogNormal, settles) is None


# What the fits make of it
# ------------------------


def test_the_examples():
    # Refused: nothing reaches a log-likelihood of 0
    with pytest.raises(NoFiniteMaximumError, match="spread ever wider"):
        sp.LogLogistic.fit(x=[3, 1], c=[1, -1], n=[3, 3], tr=[INF, 7])
    # No maximum that a wide search finds, and never "verified"
    model, said = fitted(
        "Normal",
        x=[[1, 2], [2, 2], [2, 2], [2, 2]],
        c=[2, 1, 1, -1],
        n=[1, 3, 2, 2],
        tl=[1, 0, -INF, -INF],
        tr=[3, INF, INF, INF],
    )
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    # Fitted, with one failure time
    for name, data, params, value in (
        (
            "LogNormal",
            {"x": [1, 5], "c": [0, 1], "n": [3, 2], "tl": [0, 1]},
            [0.69457, 1.36170],
            -6.11150,
        ),
        (
            "Weibull",
            {"x": [[1, 5], [6, 6]], "c": [2, 1], "n": [2, 2], "tl": [0, 4]},
            [4.97400, 1.20931],
            -2.35644,
        ),
    ):
        model, said = fitted(name, **data)
        assert passed(model) and said == []
        np.testing.assert_allclose(model.params, params, rtol=1e-5)
        assert -model.neg_ll() == pytest.approx(value, abs=5e-6)
        # From the definition, about the fit: it is the highest point
        dist = model.dist
        if name == "LogNormal":

            def ll(p):
                return 3 * dist.log_df(1.0, *p) + 2 * (
                    dist.log_sf(5.0, *p) - dist.log_sf(1.0, *p)
                )

        else:

            def ll(p):
                failed = dist.ff(5.0, *p) - dist.ff(1.0, *p)
                return 2 * np.log(failed) + 2 * (
                    dist.log_sf(6.0, *p) - dist.log_sf(4.0, *p)
                )

        assert ll(model.params) == pytest.approx(-model.neg_ll(), rel=1e-12)
        best = minimize(
            lambda p: -ll(p),
            model.params * [1.3, 0.8],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-13},
        )
        np.testing.assert_allclose(best.x, model.params, rtol=1e-5)


def test_the_examples_that_were_right_stay_as_they_are():
    late = [10, 20, 25, 40, 50]
    lives = {"x": [12, 23, 27, 95, 140], "c": [0, 0, 0, 1, 1], "tl": late}
    with pytest.raises(NoFiniteMaximumError, match="every unit entered late"):
        sp.LogNormal.fit(**lives)
    # One unit more, watched from new, and there is a maximum
    model, _ = fitted(
        "LogNormal",
        x=lives["x"] + [15],
        c=lives["c"] + [1],
        tl=late + [0],
    )
    assert passed(model)
    np.testing.assert_allclose(model.params, [2.449, 1.558], rtol=1e-3)
    x = [30, 42, 55, 61, 78]
    for more, params in (
        ({"c": [0, 0, 1, 0, 0]}, [55.09, 2.561]),
        ({"tr": [60, 70, 75, 90, 100]}, [60.31, 2.631]),
    ):
        model, said = fitted("Weibull", x=x, tl=late, **more)
        assert passed(model) and said == []
        np.testing.assert_allclose(model.params, params, rtol=1e-3)


def test_a_fit_that_beats_every_law_has_not_run_off():
    """A likelihood so level that Newton's method does not converge on it
    was taken for a run-off, with its maximum 5e-5 above every law: found
    here with the likelihood in 60 digits."""
    data = sp.SurpyvalData(
        x=[1, 6, 5, 3],
        c=[0, 0, 0, 1],
        n=[1, 2, 1, 2],
        tl=[0, -INF, 2, 0],
        tr=[3, 7, 7, INF],
    )
    model, said = fitted("GumbelLEV", x=data)
    assert passed(model) and said == []
    rows = tm.truncated_rows(sp.GumbelLEV, data)
    top = likelihood_in_digits("GumbelLEV_", rows, 1674.42865, 319.964838)
    around = [
        likelihood_in_digits(
            "GumbelLEV_", rows, 1674.42865 * a, 319.964838 * b
        )
        for a in (0.9, 1.0, 1.1)
        for b in (0.99, 1.0, 1.01)
    ]
    assert max(around) == top
    # (what a fit that passes is within: some processors stop 4.5e-7 below)
    assert -model.neg_ll() == pytest.approx(top, abs=PROVEN_WITHIN)
    limit = tm.best_limit(sp.GumbelLEV, data).log_likelihood
    assert limit < top - 4e-5


def test_rounding_does_not_show_that_there_is_a_maximum():
    """A fit that ran out to a spread of 1e9 is 1.8e-7 below the law that the
    family tends to, and by its own likelihood 2.8e-7 above it: that shows
    nothing, and ``maximum_exists`` said that there was a best answer."""
    data = sp.SurpyvalData(
        x=[2, 2, 1, 1],
        c=[0, 1, -1, -1],
        n=[2, 2, 1, 3],
        tl=[1, -INF, -INF, -INF],
        tr=[3.5, INF, 2, 3.5],
    )
    model, _ = fitted("GumbelLEV", x=data)
    limit = tm.best_limit(sp.GumbelLEV, data)
    assert not limit.beaten_by(
        tm.likelihood_at(sp.GumbelLEV, data, model.params)
    )
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None


def test_a_verified_fit_beats_every_law():
    """On random small samples of every kind of row: what the fit says
    agrees with the rows, the number to beat and a search of its own."""
    rng = np.random.default_rng(3)
    seen: dict = {}
    for k in range(140):
        chosen = [
            EVERY_ROW[j]
            for j in rng.integers(len(EVERY_ROW), size=rng.integers(1, 6))
        ]
        start, end, tl, tr, exact = (np.array(v) for v in zip(*chosen))
        name = SEVEN[k % 7]
        # (a range that reaches the end of its window is written as censored)
        c = np.where(exact, 0, np.where(end == tr, 1, 2))
        c = np.where((c == 2) & (start == tl), -1, c)
        x = np.stack(
            [np.where(c == -1, end, start), np.where(c == 1, start, end)], 1
        )
        data = sp.SurpyvalData(
            x=x, c=c, n=rng.integers(1, 4, size=len(c)), tl=tl, tr=tr
        )
        dist = getattr(sp, name)
        rows = tm.truncated_rows(dist, data)
        if rows is None or not tells_two_ages(rows):
            continue
        if name == "GumbelLEV" and tm.at_own_end(rows):
            continue
        says = tm.settled(rows)
        try:
            model, _ = fitted(name, x=data)
        except NoFiniteMaximumError:
            state = "refused"
            assert (
                says is False
                or tm.spread_out_fits(rows)
                or tm._only_touch(rows)
            ), chosen
        else:
            state = "passed" if passed(model) else model.maximum
            assert says is not False, chosen
            limit = tm.best_limit(dist, data)
            value = tm.likelihood_at(dist, data, model.params)
            assert (state == "passed") == limit.beaten_by(value), chosen
            assert state in ("passed", "no finite maximum")
            # (one is said to exist only by a fit that is better than the
            # limit, whatever the fit's own rounding makes of it)
            assert model.maximum_exists is (
                True if state == "passed" else None
            )
            if says:
                assert state == "passed", chosen
            if state == "no finite maximum":
                assert tm.member_above(dist, data) is None
        seen[state] = seen.get(state, 0) + 1
    assert seen == {"refused": 73, "passed": 42, "no finite maximum": 6}


#: Family, data, what the refusal says, and the least upper bound of the
#: log-likelihood, worked out by hand
REFUSED = {
    "an exact failure that a later age explains too": (
        "Gumbel",
        # The first failure is at the end of its own window
        {
            "x": [[3, 3], [5, 5], [3, 5], [2, 5]],
            "c": [0, 1, 2, 2],
            "tl": [2, 4, 1, -INF],
            "tr": [3, 6, 5, INF],
        },
        r"single failure time \(5\) is consistent with every observation",
        INF,
    ),
    "only running units and later ones": (
        "Weibull",
        {"x": [3, 4], "c": [1, 1], "tl": [1, 2], "tr": [9, INF]},
        r"any time after 4\) is consistent",
        0.0,
    ),
    "ranges that only touch": (
        "Normal",
        {
            "x": [[1, 3], [3, 5], [2, 2]],
            "c": [2, 2, 1],
            "tl": [-INF, -INF, 1],
        },
        "ends at 3, starts there or contains it",
        2 * np.log(0.5),
    ),
    "a law spread ever wider, all failures before": (
        "Logistic",
        {"x": [1, 5], "c": [-1, 1], "tl": [-INF, 3]},
        "nearly all of its failures before every time",
        0.0,
    ),
    "a failure at the end of its own window": (
        "GumbelLEV",
        {"x": [1, 5, 6], "tr": [1, INF, INF]},
        "failure at the end of its own window",
        INF,
    ),
    "one count": (
        "DiscreteWeibull",
        {"x": [4, 4, 6], "c": [0, 0, -1], "tl": [2, 1, 1]},
        r"a single failure time \(4\) is consistent",
        0.0,
    ),
    "counts up to one": (
        "DiscreteWeibull",
        {"x": [4, 6], "c": [-1, -1], "tl": [2, -INF], "tr": [6, 8]},
        r"failure time \(any value up to 4\) is consistent",
        0.0,
    ),
    "counts from one": (
        "DiscreteWeibull",
        {"x": [4, 6], "c": [1, 1], "tl": [2, 3], "tr": [9, INF]},
        r"failure time \(any value after 6\) is consistent",
        0.0,
    ),
    "counts in a range": (
        "DiscreteWeibull",
        {"x": [4, 6], "c": [1, -1], "tl": [2, 3], "tr": [9, INF]},
        r"failure time \(any value in \(4, 6\]\) is consistent",
        0.0,
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_data_with_no_maximum_are_refused_before_the_search(case):
    name, data, said, top = REFUSED[case]
    dist = getattr(sp, name)
    with pytest.raises(NoFiniteMaximumError, match=said) as refused:
        dist.fit(**data)
    message = str(refused.value)
    assert message.startswith(f"The {name} likelihood has no maximum")
    assert "Provide" in message or "Give" in message
    # The reason holds. No member of the family reaches the bound ...
    rows = tm.truncated_rows(dist, sp.SurpyvalData(**data))
    behind = tm._law_behind(dist)
    ends = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    ends = np.unique(np.log(ends) if tm._FAMILIES[behind][1] else ends)
    middles = (ends[1:] + ends[:-1]) / 2
    ages = np.concatenate([ends[:1] - 1, ends, middles, ends[-1:] + 1])

    def best(s):
        places = np.concatenate(
            [age + np.linspace(-60, 60, 601) * s for age in ages]
        )
        return tm.log_likelihood_of(behind, rows, places, s).max()

    values = [best(s) for s in np.geomspace(1e-9, 1e9, 37)]
    for s in (0.5, 1.0, 2.0):
        assert tm.log_likelihood_of(behind, rows, ages, s).max() < top
    # ... and those further out come closer to it, or go up for ever
    out = values[::-1] if "wider" in case else values
    if np.isinf(top):
        assert out[0] > out[4] > out[8] > 0
    else:
        # (to rounding: a probability of 1 - 1e-20 is 1)
        assert max(values) <= top + 1e-15
        assert out[0] == pytest.approx(top, abs=1e-5)


def test_the_rate_at_which_a_failure_at_its_own_end_outgrows_the_rest():
    """The example that a ``GumbelLEV`` ran up without end: 1.6, 35.9 and
    312.8 at a spread of 1, 0.1 and 0.01 about 5."""
    data = sp.SurpyvalData([1, 5, 6], tr=[1, INF, INF])
    rows = tm.truncated_rows(sp.GumbelLEV, data)
    spreads = [1.0, 0.1, 0.01]
    values = tm.log_likelihood_of("GumbelLEV_", rows, 5.0, spreads)
    np.testing.assert_allclose(values, [1.6, 35.9, 312.8], atol=0.06)
    # (a difference of two numbers next to exp(400) for the last)
    in_full = [
        likelihood_in_digits("GumbelLEV_", rows, 5, s, 250) for s in spreads
    ]
    np.testing.assert_allclose(values, in_full, rtol=1e-12)
    assert tm._outgrows(rows)
    # On the logs, 1 and 3 at the ends of their windows and one failed by 2
    data = sp.SurpyvalData(
        np.log([1, 2, 3]), c=[0, -1, 0], tr=np.log([1, 3, 3])
    )
    rows = tm.truncated_rows(sp.GumbelLEV, data)
    far = tm.log_likelihood_of("GumbelLEV_", rows, np.log(2), 1e-5)[0]
    assert far == pytest.approx(28790, abs=10)
    assert tm._outgrows(rows) and not tm.limits_bound(sp.GumbelLEV, data)
    with pytest.raises(NoFiniteMaximumError, match="without end"):
        sp.GumbelLEV.fit(x=data)
    # A failure at 10 in place of 6 loses more than the first gains
    data = sp.SurpyvalData([1, 5, 10], tr=[1, INF, INF])
    assert not tm._outgrows(tm.truncated_rows(sp.GumbelLEV, data))
    model, _ = fitted("GumbelLEV", x=data)
    assert passed(model)
    # And no other family has it
    model, _ = fitted("Normal", x=[1, 5, 6], tr=[1, INF, INF])
    assert passed(model) or model.maximum == "no finite maximum"


@pytest.mark.parametrize("hr, proven", [(0.2, True), (3, True), (5, False)])
def test_a_known_hazard_ratio_multiplies_what_is_lost(hr, proven):
    """The first failure of 1, 5 and 6 gains 4 for each 1 that the last
    loses, times the hazard ratio."""
    data = sp.SurpyvalData([1, 5, 6], tr=[1, INF, INF])
    rows = tm.truncated_rows(sp.GumbelLEV, data)
    assert tm._outgrows(rows, hr) == proven

    def at(s):
        """The log-likelihood at a mode of 5, in 100 digits."""
        with mp.workdps(100):
            s, total = mp.mpf(s), mp.mpf(0)
            for x in (1, 5, 6):
                z = (x - 5) / s
                failed = mp.exp(-mp.exp(-z))
                density = hr * failed * mp.exp(-z) / s
                total += mp.log(density) + (hr - 1) * mp.log1p(-failed)
                if x == 1:
                    total -= mp.log(-mp.expm1(hr * mp.log1p(-failed)))
            return float(total)

    values = [at(s) for s in (0.2, 0.1, 0.05)]
    rises = values[0] < values[1] < values[2]
    assert rises == proven
    if proven:
        with pytest.raises(NoFiniteMaximumError, match="without end"):
            sp.GumbelLEV.fit(data, hr=hr)
    else:
        # There is one, 9.63 at 5.451 and 0.236. (The search stops short of
        # it, and says so.)
        model, said = fitted("GumbelLEV", x=data, hr=hr)
        assert model.maximum == "unverified" and len(said) == 1
        assert -model.neg_ll() < 9.63


def test_a_fit_with_a_hazard_ratio_is_held_to_the_laws():
    """They have the same log-likelihoods, whatever the ratio."""
    model, said = fitted(
        "LogNormal",
        x=[3, 6, 8],
        c=[1, 0, 1],
        n=[1, 1, 3],
        tl=[-INF, 4, -INF],
        tr=[6, 7, 11],
        hr=0.2,
    )
    limit = tm.best_limit(model.dist, model.surv_data)
    assert model.maximum == "no finite maximum" and len(said) == 1
    assert "no LogNormal the search reached fits the data better" in said[0]
    assert 0 < limit.log_likelihood + model.neg_ll() < 0.01


def test_counts_are_fitted_with_one_failure_time():
    # Failed by 5 while in from 1 on, and running at 4, 6 and 7
    data = {
        "x": [7, 6, 5, 4],
        "c": [1, 1, -1, 1],
        "n": [1, 2, 3, 2],
        "tl": [2, 3, 1, 0],
    }

    def neg_ll(p):
        q, beta = p
        if not (0 < q < 1 and beta > 0):
            return INF
        log_sf = [k**beta * np.log(q) for k in (1, 2, 3, 4, 5, 6, 7)]
        failed = 1 - np.exp(log_sf[4] - log_sf[0])
        return -(
            log_sf[6]
            - log_sf[1]
            + 2 * (log_sf[5] - log_sf[2])
            + 3 * np.log(failed)
            + 2 * log_sf[3]
        )

    model, said = fitted("DiscreteWeibull", **data)
    assert passed(model) and said == []
    best = minimize(
        neg_ll,
        [0.8, 1.3],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-13},
    )
    np.testing.assert_allclose(model.params, best.x, rtol=1e-5)
    model, _ = fitted(
        sp.Discretize(sp.LogNormal), x=[5, 9], c=[0, 1], n=[3, 2], tl=[2, 4]
    )
    assert passed(model)


ONE_FAILURE_TIME = {"x": [4, 7, 9], "c": [0, 1, 1], "n": [2, 2, 1]}


@pytest.mark.parametrize(
    "name, unit", [("Gamma", 1.0), ("Beta", 0.1), ("Gompertz", 1.0)]
)
def test_the_other_families_that_the_rows_settle(name, unit):
    x = np.array(ONE_FAILURE_TIME["x"]) * unit
    c, n = ONE_FAILURE_TIME["c"], np.array(ONE_FAILURE_TIME["n"])
    late = np.array([0, 5, 8]) * unit
    model, said = fitted(name, x=x, c=c, n=n, tl=late)
    assert passed(model) and said == []
    dist = model.dist

    def neg_ll(u):
        p = (u[0], np.exp(u[1])) if name == "Gompertz" else np.exp(u)
        with np.errstate(all="ignore"):
            running = dist.log_sf(x[1:], *p) - dist.log_sf(late[1:], *p)
            value = 2 * dist.log_df(x[0], *p) + np.sum(n[1:] * running)
        return -value if np.isfinite(value) else 1e9

    at = np.array(model.params, dtype=float)
    first = (
        [at[0], np.log(at[1])] if name == "Gompertz" else np.log(at)
    ) + np.array([0.2, -0.3])
    best = minimize(neg_ll, first, method="Nelder-Mead")
    assert model.neg_ll() == pytest.approx(best.fun, abs=1e-6)


@pytest.mark.parametrize(
    "options, data",
    [
        ({"lfp": True}, {"x": [4, 7], "n": [3, 3], "tr": [9, INF]}),
        (
            {"zi": True},
            {
                "x": [0, 4, 4, 1, 3],
                "c": [0, 1, -1, 1, 1],
                "n": [3, 3, 2, 1, 3],
                "tl": [-INF, 2, 3, 0, 2],
                "tr": [INF, 7, INF, 7, 9],
            },
        ),
    ],
)
def test_a_limited_share_or_zeros_with_few_failure_times(options, data):
    """Fitted where the rows that neither explains settle a maximum: no
    higher point is found from 40 starts."""
    model, _ = fitted("LogNormal", **data, **options)
    assert passed(model)
    dist, rng = model.dist, np.random.default_rng(4)
    share = model.lfp_p if "lfp" in options else model.f0

    def neg_ll(u):
        with np.errstate(all="ignore"):
            part = 1 / (1 + np.exp(-u[2]))
            extra = (0.0, part) if "lfp" in options else (part, 1.0)
            value = dist._neg_ll_func(
                model.surv_data, u[0], np.exp(u[1]), 0.0, *extra
            )
        return float(value) if np.isfinite(value) else 1e9

    least = min(
        minimize(neg_ll, start, method="Nelder-Mead").fun
        for start in rng.uniform([0, -4, -3], [3, 1, 4], size=(40, 3))
    )
    assert model.neg_ll() <= least + 1e-6
    assert 0 <= share <= 1


def test_data_with_one_distinct_failure_and_a_best_answer():
    """The product of spacings has one here too, and is fitted (the count of
    distinct failures used to refuse it)."""
    data = {"x": [4, 4, 7], "c": [0, 0, 1], "tl": 1}
    model, _ = fitted("Weibull", **data)
    assert passed(model)
    spaced = sp.Weibull.fit(**data, how="MPS")
    assert spaced.maximum_exists is True
    assert spaced.maximum_check().status == "proven"


def test_ages_that_differ_by_rounding_are_the_same():
    """Edges worked out as a width times a count: 0.1 * 3 is one digit above
    0.3, so no age would lie in both ranges, and the fit would run to a
    spread of 1e-17."""
    x = [[0.1, 0.3], [0.1 * 3, 0.5]]
    assert x[0][1] < x[1][0]
    late = {"x": [0.2], "c": [1], "tl": [0.15]}
    data = {
        "x": [*x, [0.2, 0.2]],
        "c": [2, 2, 1],
        "tl": [-INF, -INF, late["tl"][0]],
    }
    for name in ("Weibull", "Normal", "Gumbel"):
        with pytest.raises(NoFiniteMaximumError, match="that only touch"):
            getattr(sp, name).fit(**data)
    # So are an exact failure and a range that starts there
    rows = tm.truncated_rows(
        sp.Normal,
        sp.SurpyvalData([[0.3, 0.3], [0.1 * 3, 0.5]], c=[0, 2], tl=[0.1, 0.2]),
    )
    assert tm._shared_age(rows) == (0.3, 0.3)
    assert tm.settled(rows) is False
    # but not two that a unit's own digits tell apart
    rows = tm.truncated_rows(
        sp.Normal, sp.SurpyvalData([0.3, 0.3 + 1e-9], tl=[0.1, 0.2])
    )
    assert tm._shared_age(rows) == (0.3 + 1e-9, 0.3)


#: About 2023, in nanoseconds since 1970, where doubles are 256 apart, and a
#: millisecond there
NOW, MILLISECOND = 1.7e18, 1e6
#: Samples with a maximum, and two without
NEAR_0 = {
    "settled": {
        "x": [7, 3, 5, 6, 2],
        "c": [0, -1, 1, 0, 1],
        "tl": [4, -INF, 2, 3, -INF],
    },
    "ages next to each other": {
        "x": [2, 5, 4],
        "c": [1, 1, -1],
        "n": [3, 2, 2],
        "tl": [-INF, -INF, 2],
    },
    "ranges that only touch": {
        "x": [[1, 3], [3, 5], [2, 2]],
        "c": [2, 2, 1],
        "tl": [-INF, -INF, 1],
    },
    "one age": {"x": [4, 6, 3], "c": [0, -1, 1], "tl": [2, 1, 1]},
}


@pytest.mark.parametrize("case", NEAR_0)
@pytest.mark.parametrize("name", ["Normal", "Logistic", "Gumbel", "GumbelLEV"])
def test_the_answer_does_not_depend_on_where_the_ages_lie(name, case):
    """A millisecond is 6e-13 of an age there. Taken as rounding, it made
    one age of the second sample's, which has a maximum."""
    dist, near = getattr(sp, name), NEAR_0[case]
    far = {
        k: NOW + MILLISECOND * np.array(v) if k in ("x", "tl") else v
        for k, v in near.items()
    }
    near, far = (sp.SurpyvalData(**data) for data in (near, far))
    rows, there = (tm.truncated_rows(dist, data) for data in (near, far))
    assert tm.settled(rows) == tm.settled(there)
    exact = np.sum(rows.n[rows.exact])
    limits = [tm.best_limit(dist, data).log_likelihood for data in (near, far)]
    if np.isfinite(limits[0]):
        limits[1] += exact * np.log(MILLISECOND)
        assert limits[1] == pytest.approx(limits[0], abs=2e-3)
    else:
        assert limits[0] == limits[1]
    if case in ("ranges that only touch", "one age"):
        for data in (near, far):
            with pytest.raises(NoFiniteMaximumError):
                dist.fit(data)
        return
    # (the search cannot place the maximum to its usual tolerance there)
    (model, _), (late, _) = (fitted(name, x=data) for data in (near, far))
    assert passed(model)
    assert passed(late) or late.maximum == "unverified"
    found = -late.neg_ll() + exact * np.log(MILLISECOND)
    assert found == pytest.approx(-model.neg_ll(), abs=0.6)


def test_data_that_say_nothing_are_refused():
    """Every unit known only to have failed inside its window."""
    data = {"x": [[2, 5], [3, 3]], "c": [2, -1], "tl": [2, -INF], "tr": [5, 3]}
    with pytest.raises(NoFiniteMaximumError, match="its own truncation"):
        sp.Weibull.fit(**data)
    # And units told apart at one age only, but for one that says nothing
    data = {
        "x": [[4, 4], [4, 4], [2, 5]],
        "c": [-1, 1, 2],
        "n": [1, 3, 2],
        "tl": [-INF, -INF, 2],
        "tr": [INF, INF, 5],
    }
    with pytest.raises(
        NoFiniteMaximumError, match="chance of failure of 0.25"
    ):
        sp.LogNormal.fit(**data)


def test_data_outside_the_support_are_refused_as_such():
    for x in ([-1, 3, 5], [0, 3, 5]):
        with pytest.raises(ValueError, match="outside the support"):
            sp.Weibull.fit(x=x, tr=9)


def test_a_lognormal_with_one_failure_time_and_a_fixed_parameter():
    """Its start is a Normal's fit to the logs, which refused them."""
    model, _ = fitted(
        "LogNormal", x=[5, 7], c=[0, 1], n=[2, 1], fixed={"sigma": 0.5}
    )
    assert passed(model)
    slope = minimize_scalar(
        lambda mu: (
            -2 * sp.LogNormal.log_df(5.0, mu, 0.5)
            - sp.LogNormal.log_sf(7.0, mu, 0.5)
        ),
        bounds=(1, 3),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert model.params[0] == pytest.approx(slope.x, abs=1e-6)


def test_a_search_on_its_way_to_a_law_stops():
    """No rung of the search can verify a maximum there, and they went on:
    7.5 s on these eight units."""
    model, said = fitted(
        sp.Discretize(sp.LogNormal),
        x=[1, 1, 2, 1],
        c=[1, -1, 1, -1],
        n=[3, 1, 3, 1],
        tl=[-INF, -INF, -INF, 0],
        tr=[5, 7, 7, 3],
    )
    assert model.maximum == "no finite maximum" and len(said) == 1
    assert model.optimizer in ("BFGS", "TNC")
    limit = tm.best_limit(model.dist, model.surv_data)
    assert 0 < limit.log_likelihood + model.neg_ll() < 1e-2


def test_a_search_stops_on_the_best_point_it_reached():
    """Its first rung ended 0.31 below the law it was on its way to, its
    second 0.004 below, and the fit reported the first. (A bootstrap's
    refit: the user's own is refused.)"""
    data = sp.SurpyvalData(
        [6, 5, 6], c=[1, -1, -1], n=[3, 4, 1], tl=[5, -INF, -INF]
    )
    limit = tm.best_limit(sp.Logistic, data)
    with quiet_maximum_warnings():
        model = sp.Logistic.fit(data)
    assert model.maximum == "no finite maximum"
    assert 0 < limit.log_likelihood + model.neg_ll() < 1e-2


#: The cases above that a bootstrap's refit is made for all the same
RUN_TO_A_LAW = [
    "ranges that only touch",
    "a law spread ever wider, all failures before",
]


@pytest.mark.parametrize("case", REFUSED)
def test_a_bootstraps_refit_runs_to_a_law_where_there_is_one(case):
    """A bootstrap reads its refits' ``maximum``, and one left out would take
    with it the end of the bounds that it reaches."""
    name, data, said, top = REFUSED[case]
    dist, data = getattr(sp, name), sp.SurpyvalData(**data)
    answer = tm.windows_prove_none(dist, data)
    assert (answer.limit is not None) == (case in RUN_TO_A_LAW)
    if answer.limit is None:
        with quiet_maximum_warnings(), pytest.raises(NoFiniteMaximumError):
            dist.fit(data)
        return
    assert answer.limit.log_likelihood == pytest.approx(top, abs=1e-12)
    with quiet_maximum_warnings():
        model = dist.fit(data)
    assert model.maximum == "no finite maximum"
    # (at the law's own value where every row's probability rounds to 1)
    assert 0 <= top + model.neg_ll() < 1e-2
    # (no value of any parameter: they are where the search stopped)
    assert np.all(np.isnan(list(model._runaway.values())))
    assert list(model._runaway) == list(dist.parameter_names)


def test_a_bootstrap_counts_the_truncated_resamples_that_run_to_a_law():
    data = {
        "x": [3, 4, 5, 6, 7, 8, 9, 10],
        "c": [1, 1, -1, 1, -1, 1, -1, -1],
        "tl": [1, 2, 3, 2, -INF, 4, -INF, 2],
    }
    model, said = fitted(sp.Normal, **data)
    assert passed(model) and not said
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low, high = np.ravel(
            model.cb(6.0, method="bootstrap", n_boot=60, random_state=3)
        )
    assert 0 <= low < model.sf(6.0) < high <= 1
    text = " ".join(str(w.message) for w in caught)
    assert "with no finite maximum, kept at the estimate they reach" in text


#: Samples with two peaks: the family, the data, the peak that the search
#: from the data ends on, the higher one, and the log-likelihood of each
TWO_PEAKS = {
    "a law seen through windows": (
        "LogNormal",
        {
            "x": [[5, 5], [1, 1], [1, 1], [1, 2]],
            "c": [1, 0, 1, 2],
            "n": [1, 1, 3, 2],
            "tl": [4, 0, 0, 1],
            "tr": [INF, 5, INF, 4],
        },
        ([0.38911, 0.50139], -3.19931),
        ([14.95294, 5.96163], -3.17875),
    ),
    "rows that settle that there is a maximum": (
        "Gumbel",
        {
            "x": [[2, 2], [6, 9], [1, 3], [4, 9], [6, 6], [2, 2]],
            "c": [0, 2, 2, 2, 0, 1],
            "n": [1, 3, 1, 3, 3, 3],
            "tl": [-INF, 3, -INF, -INF, 3, 1],
            "tr": [3, INF, 3, 9, 7, 7],
        },
        ([7.74052, 0.76321], -4.31743),
        ([6.17305, 0.24960], -3.53508),
    ),
    "rows that do not": (
        "Gumbel",
        {
            "x": [2, 3, 5, 3],
            "c": [-1, 1, -1, 0],
            "n": [1, 3, 1, 3],
            "tl": [0, 1, 2, 2],
            "tr": [9, 9, INF, 4],
        },
        ([3.14128, 0.37870], -5.22295),
        ([3.61370, 1.91264], -5.03050),
    ),
}


@pytest.mark.parametrize("case", TWO_PEAKS)
def test_a_fit_on_the_lower_of_two_peaks_goes_on_to_the_higher(case):
    """Each was verified on the lower one. That one is as near as the data
    can tell, and is kept and told of (#2390)."""
    name, data, low, high = TWO_PEAKS[case]
    dist = getattr(sp, name)
    model, said = fitted(name, **data)
    assert passed(model)
    assert len(said) == 1 and "nearly as well" in said[0]
    (other,) = model.other_peaks
    np.testing.assert_allclose(other.params, low[0], atol=2e-4)
    assert other.below == pytest.approx(high[1] - low[1], abs=1e-5)
    assert -model.neg_ll() == pytest.approx(high[1], abs=1e-5)
    np.testing.assert_allclose(model.params, high[0], atol=2e-4)
    # Both are peaks: the likelihood is lower all round each
    for params, value in (low, high):
        place, spread = params
        at = tm.likelihood_at(dist, model.surv_data, params)
        assert at == pytest.approx(value, abs=1e-5)
        for turn in np.linspace(0, 2 * np.pi, 13):
            beside = [
                place + 0.05 * spread * np.cos(turn),
                spread * np.exp(0.05 * np.sin(turn)),
            ]
            assert tm.likelihood_at(dist, model.surv_data, beside) < at


#: Data with a known hazard ratio from which the search runs off to a density
#: that falls or rises at one rate: the family, the data, the log-likelihood
#: of that law, and the maximum with its own
RATIO_PEAKS = {
    "ten times the hazard, seen through windows": (
        "Weibull",
        {
            "x": [3, 3, 5, 6, 8, 25],
            "tl": 1,
            "tr": [29, 32, 32, 29, 32, 32],
            "hr": 10,
        },
        -18.26629,
        ([93.727, 0.93001], -17.82304),
    ),
    "a tenth of it, all entered at 5": (
        "GumbelLEV",
        {"x": [7, 8, 9, 11], "n": [3, 2, 1, 2], "tl": 5, "hr": 0.1},
        -18.02210,
        ([6.88233, 0.14992], -12.64832),
    ),
    "on the logs of the ages": (
        "LogLogistic",
        {"x": [3, 4, 11], "n": [3, 2, 1], "tl": 2, "hr": 0.1},
        -12.47782,
        ([2.86228, 32.00800], -9.05099),
    ),
    "some of them running": (
        "Logistic",
        {
            "x": [6, 7, 8, 13, 7, 8],
            "c": [1, 0, 0, 0, 1, 1],
            "n": [1, 3, 1, 1, 1, 1],
            "tl": 5,
            "hr": 0.1,
        },
        -12.63028,
        ([6.78439, 0.15974], -9.08007),
    ),
}


@pytest.mark.parametrize("case", RATIO_PEAKS)
def test_a_fit_with_a_hazard_ratio_goes_on_to_the_maximum(case):
    """Each had "no finite maximum", 0.5 to 5.4 below it: the look for a
    better member knew no ratio."""
    name, data, level, (params, value) = RATIO_PEAKS[case]
    model, said = fitted(name, **data)
    limit = tm.best_limit(model.dist, model.surv_data)
    assert limit.log_likelihood == pytest.approx(level, abs=1e-5)
    assert model.maximum == "not proven" and not said
    np.testing.assert_allclose(model.params, params, rtol=1e-4)
    assert -model.neg_ll() == pytest.approx(value, abs=1e-5)
    # The same by 60-digit arithmetic, and lower all round it
    rows = tm.truncated_rows(model.dist, model.surv_data)
    kind = type(model.dist).__name__

    def exactly(place, spread):
        return likelihood_in_digits(kind, rows, place, spread, hr=data["hr"])

    place, spread = tm.place_and_spread(model.dist, model.params)
    top = exactly(place, spread)
    assert top == pytest.approx(value, abs=1e-5)
    for turn in np.linspace(0, 2 * np.pi, 13):
        aside = place + 0.05 * spread * np.cos(turn)
        assert exactly(aside, spread * np.exp(0.05 * np.sin(turn))) < top


#: Truncated data of every kind, and whether each family has a maximum on
#: them, or is refused
PLAIN = [
    (
        {"x": [3, 3, 5, 6, 8, 25], "tl": 1, "tr": [29, 32, 32, 29, 32, 32]},
        {"Weibull": True, "Gumbel": False},
    ),
    (
        {"x": [7, 8, 9, 11], "n": [3, 2, 1, 2], "tl": 5},
        {"Weibull": True, "Gumbel": True},
    ),
    (
        {"x": [3, 4, 11], "n": [3, 2, 1], "tl": 2},
        {"Weibull": True, "Gumbel": None},
    ),
    ({"x": [2, 5, 7, 8], "tr": 9}, {"Weibull": True, "Gumbel": True}),
    (
        {"x": [4, 5, 7, 7.5], "c": [0, 0, 1, -1], "tl": 2, "tr": 10},
        {"Weibull": True, "Gumbel": True},
    ),
]


@pytest.mark.parametrize("hr", [1.0, 0.1, 0.6, 3.0, 10.0])
@pytest.mark.parametrize("name", ["Weibull", "Gumbel"])
def test_a_weibull_with_a_hazard_ratio_is_a_weibull(name, hr):
    """``hr`` times its hazard is that of another with the same shape: the fit
    with the ratio is the fit without it, at another scale."""
    for data, exists in PLAIN:
        if exists[name] is None:
            with pytest.raises(NoFiniteMaximumError):
                fitted(name, **data, hr=hr)
            continue
        model, _ = fitted(name, **data, hr=hr)
        assert (model.maximum != "no finite maximum") == exists[name]
        if exists[name]:
            plain, _ = fitted(name, **data)
            assert model.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-8)
            t = np.linspace(3, 12, 7)
            np.testing.assert_allclose(model.sf(t), plain.sf(t), rtol=1e-4)


#: Rows by the law that is the best far out: a density that falls, that
#: rises, one that is flat, and one age, and the ``kind`` and ``side``
WAYS = {
    ("power", 1): {"x": [6, 7, 9, 12], "tl": 5},
    ("power", -1): {"x": [2, 5, 7, 8], "tr": 9},
    ("flat", 0): {"x": [3, 4, 6, 7], "tl": 2, "tr": 8},
    ("one", 0): {"x": [5, 5, 5], "c": [-1, 1, 1], "tr": [9, 9, 8]},
}


@pytest.mark.parametrize("hr", [1.0, 0.2, 5.0])
@pytest.mark.parametrize("name", FOUR)
@pytest.mark.parametrize("way", WAYS)
def test_the_way_to_each_law_with_a_hazard_ratio(way, name, hr):
    """The members on it that are the furthest out are as likely as the
    law."""
    dist = getattr(sp, name[:-1])
    data = sp.SurpyvalData(**WAYS[way])
    rows = tm.truncated_rows(dist, data)
    limit = tm.number_to_beat(rows, False)
    assert limit.kind.startswith(way[0]) and limit.side == way[1]
    scaled, _, middle, wide, _ = tm._scaled(rows, False)
    with np.errstate(all="ignore"):
        slope, level = tm._on_the_way(
            FOUR[name], limit, tm._shared_age(scaled)[0], 12, hr
        )
        found = tm.log_likelihood_of(
            name, rows, middle - wide * level / slope, wide / slope, hr
        )
    gap = np.min(np.abs(found - limit.log_likelihood))
    assert gap < 1e-3


def test_a_fit_that_the_look_finds_nothing_above_stays_as_it_is(monkeypatch):
    # (a LogLogistic's, and without its ceiling: a proven fit needs no look)
    monkeypatch.setattr(mle, "_ceiling_on_the_curve", lambda *args: None)
    rng = np.random.default_rng(20261225)
    lives = 100 * rng.weibull(2, 90)
    entry = rng.uniform(0, 80, 90)
    seen = lives > entry
    x, tl = lives[seen][:30], entry[seen][:30]
    data = {"x": np.minimum(x, 120), "c": (x > 120).astype(int), "tl": tl}
    asked = []

    def look(*args, **options):
        asked.append((args, options, tm.member_above(*args, **options)))
        return asked[-1][-1]

    monkeypatch.setattr(mle, "member_above", look)
    model, said = fitted("LogLogistic", **data)
    assert model.maximum == "not proven" and not said
    # Asked once, with the fit's own log-likelihood, and without the climb
    (_, _, value, _), options, found = asked[0]
    assert len(asked) == 1 and found is None
    assert options == {"climb": False, "hr": 1.0}
    assert value == pytest.approx(-model.neg_ll(), rel=1e-12)
    monkeypatch.setattr(mle, "member_above", lambda *args, **options: None)
    before, _ = fitted("LogLogistic", **data)
    assert model.params.tolist() == before.params.tolist()
    assert model.neg_ll() == before.neg_ll()
    assert model.covariance().tolist() == before.covariance().tolist()


#: Units that entered late and were seen only if they failed by a limit: the
#: life (or the two inspections around it), its code, and the window
SLOW = [
    ((120, 130), 2, 77.8, 249.3),
    (104.9, 0, 51.8, 152),
    (22, 0, 15.5, 162.8),
    (76.2, 0, 36, 188.9),
    (95.1, 0, 42.3, 183.8),
    (28.9, 0, 10.3, 124.6),
    (70.6, 0, 69.1, 217.4),
    (59.3, 1, 5.2, 172.6),
    (143.6, 0, 72.5, 219),
    (112.6, 1, 72.4, 236.2),
    (29.9, 0, 7.9, 108),
    (49.1, 0, 23.3, 114.7),
    (5.2, 0, 2.7, 161.7),
    ((120, 130), 2, 36, 212.7),
    (60.2, 1, 38.2, 232.4),
    (164.9, 0, 78.4, 180.4),
    (95.3, 0, 63.4, 112.2),
    (64.6, 1, 64, 203.6),
    (38.6, 0, 15.6, 156.4),
    (92.7, 1, 41.6, 168.2),
    (110.8, 0, 17.2, 171.9),
    ((80, 90), 2, 24.7, 201.7),
    (88.4, 0, 31.4, 90.5),
    (122.9, 0, 64.8, 200),
    (77, 0, 65.2, 179.1),
    (1.6, 0, 0.4, 79.5),
    (58.6, 1, 6.4, 244.2),
    (53.2, 0, 11.4, 86.5),
    (40.1, 0, 34.9, 97.4),
    ((100, 110), 2, 19.9, 183.3),
    (32.3, 0, 13.4, 171.3),
    (109, 0, 70.2, 180.8),
    (41.2, 1, 23.4, 170.1),
    ((130, 140), 2, 40.1, 154.4),
    (106.5, 0, 21.9, 233.9),
]


def test_newtons_method_is_not_run_on_the_way_to_a_law(monkeypatch):
    """The first two searches stop 0.21 and 0.02 below the power law, and
    Newton's method then crept along the ridge for 12 s, to end no nearer.
    The next search gets there in 0.4 s."""
    ran = []
    run = mle._run_rung

    def rung(fun, method, *args, **options):
        ran.append(method)
        return run(fun, method, *args, **options)

    monkeypatch.setattr(mle, "_run_rung", rung)
    lives, codes, tl, tr = zip(*SLOW)
    x = [v if isinstance(v, tuple) else (v, v) for v in lives]
    model, said = fitted("Weibull", x=x, c=codes, tl=tl, tr=tr)
    assert "Newton-CG" not in ran
    assert model.maximum == "no finite maximum" and len(said) == 1
    limit = tm.best_limit(model.dist, model.surv_data)
    assert limit.kind == "power"
    at = tm.likelihood_at(model.dist, model.surv_data, model.params)
    if ran[-1] == "Nelder-Mead":
        assert at == pytest.approx(limit.log_likelihood, abs=1e-6)
    else:
        # (on some processors the second gets as near as a search has to)
        assert ran[-1] == "TNC"
        assert 0 <= limit.log_likelihood - at < mle._NEAR_A_LAW


@pytest.mark.parametrize("seed", [4, 5, 12, 29, 45, 60])
def test_no_unit_of_time_leaves_a_fit_short_of_its_law(seed):
    """The rows in another order and the times in another unit: with a tenth
    of these a search came to a shape of 2e-15, where the likelihood is
    rounding, 1.06 above the law; that was the answer, 0.21 below it."""
    rng = np.random.default_rng(seed)
    rows = [SLOW[i] for i in rng.permutation(len(SLOW))]
    unit = float(rng.uniform(0.9, 1.1))
    lives, codes, tl, tr = zip(*rows)
    x = [v if isinstance(v, tuple) else (v, v) for v in lives]
    model, said = fitted(
        "Weibull",
        x=[(low * unit, high * unit) for low, high in x],
        c=codes,
        tl=np.array(tl) * unit,
        tr=np.array(tr) * unit,
    )
    assert model.maximum == "no finite maximum" and len(said) == 1
    limit = tm.best_limit(model.dist, model.surv_data)
    at = tm.likelihood_at(model.dist, model.surv_data, model.params)
    assert -1e-6 < limit.log_likelihood - at < mle._NEAR_A_LAW
    assert -model.neg_ll() == pytest.approx(at, abs=1e-6)


#: For the families that units all looked at once leave with no single best
#: answer: the parameter that the refusal says to fix, and two values of it
#: at each of which the share that failed by 5 can be had
LEVEL = {
    "Weibull": ("beta", 3, 6),
    "LogLogistic": ("beta", 3, 6),
    "LogNormal": ("sigma", 0.2, 0.4),
    "Normal": ("sigma", 0.8, 1.5),
    "Logistic": ("sigma", 0.4, 0.8),
    "Gumbel": ("sigma", 0.5, 1),
    "GumbelLEV": ("sigma", 0.5, 1),
    "DiscreteWeibull": ("beta", 3, 6),
    "Gamma": ("alpha", 8, 20),
    "Beta": ("alpha", 5, 9),
    "Gompertz": ("shape", 0.8, 1.5),
    "BirnbaumSaunders": ("alpha", 0.2, 0.4),
    "InverseGaussian": ("lam", 60, 150),
    "NegativeBinomial": ("r", 8, 20),
    "BetaGeometric": ("a", 3, 6),
}


@pytest.mark.parametrize("name", LEVEL)
def test_units_looked_at_once_have_no_single_best_answer(name):
    """Two of five found failed at 5, all seen through one window: the
    likelihood depends on one number, and is as high at two members."""
    dist, unit = getattr(sp, name), 0.1 if name == "Beta" else 1.0
    spread, *values = LEVEL[name]
    x, c = np.full(5, 5.0) * unit, [-1, -1, 1, 1, 1]
    best = 2 * np.log(0.4) + 3 * np.log(0.6)
    windows = {
        "": {},
        "for a unit still running at 2": {"tl": 2.0},
        "for a unit that fails by 9": {"tr": 9.0},
        "for a unit that fails between 2 and 9": {"tl": 2.0, "tr": 9.0},
    }
    for said, window in windows.items():
        limits = {k: np.full(5, v) * unit for k, v in window.items()}
        if name == "BetaGeometric" and "tr" in window:
            # its failures only fall: fewer than two in five fail so soon
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = dist.fit(x, c=c, **limits)
            assert model.maximum in ("no finite maximum", "unverified")
            assert -model.neg_ll() < best - 1e-3
            continue
        if name != "Beta":
            said = said and f"0.4 by 5, {said}, fits equally well"
        else:
            said = "fits equally well"
        with pytest.raises(NoFiniteMaximumError) as error:
            dist.fit(x, c=c, **limits)
        text = str(error.value)
        assert "has no single best answer" in text and said in text
        assert f"fix {spread} with `fixed={{'{spread}': ...}}`" in text
        # with that fixed, as it says, it is fitted
        for value in values:
            model = dist.fit(x, c=c, fixed={spread: value}, **limits)
            assert model.maximum in ("verified", "not proven")
            assert abs(-model.neg_ll() - best) < 1e-6


def test_another_window_or_age_is_not_level():
    x, c = [5.0, 5.0, 5.0], [-1, 1, 1]
    # A unit that entered earlier lasted longer than that share has it: no
    # member does as well as failures ever closer to 5
    with pytest.raises(NoFiniteMaximumError, match="concentrated at 5"):
        sp.Weibull.fit(x, c=c, tl=[2.0, 1.0, 2.0])
    # The one that failed entered first: some members are above that, and a
    # power law, with that failure before 2, above them all
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Weibull.fit(x, c=c, tl=[1.0, 2.0, 2.0])
    assert -model.neg_ll() > np.log(1 / 3) + 2 * np.log(2 / 3) + 1e-3


#: Late entries and one failure, with a unit seen running later: too few
#: distinct failures for two parameters, by the count, and yet one best fit
ONE_FAILURE = dict(
    x=[1.4, 2.1, 3.0, 3.6, 3.7, 3.8, 5.6],
    c=[1, 1, 1, 1, 0, 1, 1],
    tl=[0, 0, 1.55, 0, 0, 0, 0],
)
#: Of the families whose truncated data have no proof of their own
GATHER = ("InverseGaussian", "BirnbaumSaunders", "Gamma", "Beta")


@pytest.mark.parametrize("name", GATHER)
def test_one_failure_among_late_entries_is_fitted(name):
    dist, unit = getattr(sp, name), 0.1 if name == "Beta" else 1.0
    data = {k: np.array(v, dtype=float) for k, v in ONE_FAILURE.items()}
    data["x"], data["tl"] = data["x"] * unit, data["tl"] * unit
    model = dist.fit(**data)
    assert model.maximum in ("verified", "not proven")
    if name == "InverseGaussian":
        np.testing.assert_allclose(model.params, [5.91, 53.2], rtol=2e-3)
        assert model.neg_ll() == pytest.approx(2.83463, abs=1e-5)
    # no point of a wide grid is higher, and it falls away on every side
    held = sp.SurpyvalData(**data)
    best, params = model.neg_ll(), np.asarray(model.params)
    with np.errstate(all="ignore"):
        for a, b in itertools.product(np.geomspace(1e-3, 1e3, 25), repeat=2):
            value = dist._neg_ll_func(
                held, params[0] * a, params[1] * b, 0, 0, 1
            )
            assert not value < best - 1e-9
            if not (0.1 < a < 10 and 0.1 < b < 10):
                assert not value < best + 1e-3


@pytest.mark.parametrize("name", GATHER)
def test_one_time_that_explains_every_row_is_refused_there_too(name):
    # (the failure at 0.37 is later than every unit still running)
    data = dict(
        x=[0.14, 0.21, 0.3, 0.36, 0.37, 0.33],
        c=[1, 1, 1, 1, 0, 1],
        tl=[0, 0, 0.155, 0, 0, 0.2],
    )
    with pytest.raises(NoFiniteMaximumError, match="single failure time"):
        getattr(sp, name).fit(**data)
