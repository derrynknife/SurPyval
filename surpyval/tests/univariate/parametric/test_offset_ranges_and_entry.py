"""The peaks of a Weibull with an offset on intervals, inspection data and
late entries (``docs/proofs/offsets_mixtures.rst``, Theorems 8a to 11b),
against a likelihood and a search written here."""

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval import LogNormal, SurpyvalData, Weibull, from_dict
from surpyval.univariate.parametric.fitters import (
    offset_cells,
    offset_ends,
    offset_kinks,
    offset_late,
    offset_pairs,
    offset_profile,
)
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak
from surpyval.univariate.parametric.fitters.offset_verdict import (
    offset_verdict,
)
from surpyval.utils import theorems
from surpyval.utils.enclosures import Iv
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.solution import OptimaCount

ALL_OF_THEM = "all offset Weibulls with a shape (beta) of 1 or more"


def log_likelihood(rows, gamma, alpha, beta):
    """``rows`` are ``(low, high, entry, count)``: a failure at an age where
    low is high, one still running where high is infinite."""

    def H(t):
        return (np.maximum(t - gamma, 0.0) / alpha) ** beta

    total = 0.0
    for low, high, entry, count in rows:
        at_entry = 0.0 if entry == -np.inf else H(entry)
        if low == high:
            w = (low - gamma) / alpha
            if w <= 0:
                return -np.inf
            one = np.log(beta / alpha) + (beta - 1) * np.log(w) - w**beta
        elif high == np.inf:
            one = -H(low)
        else:
            before = 0.0 if low == -np.inf else H(low)
            between = H(high) - before
            if not between > 0:
                return -np.inf
            one = -before + np.log(-np.expm1(-between))
        total += count * (one + at_entry)
    return total


def searched(rows, first, least=0.0):
    """The highest that Nelder-Mead finds from several starts, by the log of
    the time from the offset to ``first``; and the best of those that ended at
    a peak."""

    def f(p):
        with np.errstate(all="ignore"):
            v = log_likelihood(
                rows, first - np.exp(p[0]), np.exp(p[1]), least + np.exp(p[2])
            )
        return -v if np.isfinite(v) else 1e10

    top, peak = -np.inf, None
    for g in (-3.0, 0.0, 2.0, 4.0):
        start = [g, np.log(np.exp(g) + 5), np.log(np.exp(g) / 10 + 0.3)]
        found = minimize(
            f,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 1500},
        )
        top = max(top, -found.fun)
        ended = -20 < found.x[0] < 7
        if ended and (peak is None or -found.fun > peak):
            peak = -found.fun
    return top, peak


def as_data(rows):
    x = [
        [low, high] if high < np.inf else [low, low] for low, high, *_ in rows
    ]
    x = [[high, high] if low == -np.inf else [low, high] for low, high in x]
    c = []
    for low, high, *_ in rows:
        kind = 0 if low == high else 2
        kind = 1 if high == np.inf else kind
        c.append(-1 if low == -np.inf else kind)
    tl = [row[2] for row in rows]
    late = {"tl": tl} if np.any(np.isfinite(tl)) else {}
    return SurpyvalData(x, c=c, n=[row[3] for row in rows], **late)


def inspected(seed, n, step, shape):
    """Units looked at every ``step``, a quarter of them last seen running."""
    rng = np.random.default_rng(seed)
    low = np.floor((20 + 10 * rng.weibull(shape, n)) / step) * step
    high = np.where(rng.random(n) < 0.25, np.inf, low + step)
    return [(a, b, -np.inf, 1.0) for a, b in zip(low, high)]


def mixed(seed, n, exact_first):
    """Failures at known ages and between two, by an age, and units running;
    the first failure at a known age, or not."""
    rng = np.random.default_rng(seed)
    t = np.sort(20 + 10 * rng.weibull(2.0, n))
    rows = []
    for i, age in enumerate(t):
        kind = rng.integers(4) if i > 1 else (0 if exact_first else 2)
        if exact_first and i == 1:
            kind = 0
        away = rng.uniform(0.2, 4.0)
        rows.append(
            [
                (age, age),
                (age, np.inf),
                (age - away, age + away),
                (-np.inf, age + away),
            ][kind]
        )
    first = min(high for _, high in rows)
    if exact_first:
        rows = [(a, max(b, first)) if a != b else (a, b) for a, b in rows]
    return [(a, b, -np.inf, float(rng.integers(1, 3))) for a, b in rows]


def first_of(rows):
    return min(high for low, high, *_ in rows if high < np.inf)


@pytest.mark.parametrize(
    "seed, n, step, shape",
    [(1, 25, 2, 2.5), (2, 40, 1, 1.0), (3, 12, 4, 3.0), (4, 60, 3, 1.5)],
)
def test_inspection_data(seed, n, step, shape):
    rows = inspected(seed, n, step, shape)
    found = highest_peak(Weibull, as_data(rows))
    top, peak = searched(rows, first_of(rows))
    assert found.bounded
    assert found.peaks and peak is not None
    assert found.log_likelihood == pytest.approx(peak, abs=1e-6)
    assert found.log_likelihood >= top - 1e-6
    at = found.gamma, *found.params
    assert log_likelihood(rows, *at) == pytest.approx(
        found.log_likelihood, abs=1e-8
    )


@pytest.mark.parametrize("exact_first", [True, False])
@pytest.mark.parametrize("seed, n", [(1, 12), (2, 20), (3, 30), (5, 16)])
def test_intervals_among_other_rows(seed, n, exact_first):
    rows = mixed(seed, n, exact_first)
    found = highest_peak(Weibull, as_data(rows))
    top, peak = searched(rows, first_of(rows))
    assert found is not None and found.bounded == (not exact_first)
    if found.peaks:
        at = found.gamma, *found.params
        assert log_likelihood(rows, *at) == pytest.approx(
            found.log_likelihood, abs=1e-8
        )
        # (a search may stop at a lower peak, or at none)
        assert peak is None or found.log_likelihood >= peak - 1e-6
    else:
        assert peak is None


def late_entries(seed, n, share):
    rng = np.random.default_rng(seed)
    t = 20 + 10 * rng.weibull(2.0, n)
    entry = np.where(
        rng.random(n) < share, t - rng.uniform(0.5, 15, n), -np.inf
    )
    entry[np.argmin(t)] = min(entry[np.argmin(t)], t.min() - 1.0)
    high = np.where(rng.random(n) < 0.2, np.inf, t)
    high[np.argmin(t)] = t.min()
    return [(a, b, e, 1.0) for a, b, e in zip(t, high, entry)]


@pytest.mark.parametrize("share", [0.4, 1.0])
@pytest.mark.parametrize("seed, n", [(1, 25), (2, 40), (3, 60)])
def test_late_entries(seed, n, share):
    rows = late_entries(seed, n, share)
    found = highest_peak(Weibull, as_data(rows))
    # (shapes above 1 alone: below it the search runs to the first failure)
    top, _ = searched(rows, first_of(rows), least=1.0)
    assert found is not None and found.least_shape == 1.0
    if found.peaks:
        at = found.gamma, *found.params
        assert found.params[1] > 1
        assert log_likelihood(rows, *at) == pytest.approx(
            found.log_likelihood, abs=1e-8
        )
    edge = offset_shapes_edge(as_data(rows))
    assert top <= max(edge, found.log_likelihood or -np.inf) + 1e-6


def offset_shapes_edge(data):
    from surpyval.univariate.parametric.fitters.offset_shapes import best_edge

    return best_edge(Weibull, data).most


# -- a peak just where the offset passes an age ------------------------------


def corner_data():
    # Decreasing hazard from about 10: most fail in the first interval
    n = [30, 12, 8, 5, 4, 2, 2, 1]
    return [
        (10.0 + i, 11.0 + i, -np.inf, float(count))
        for i, count in enumerate(n)
    ]


def test_a_corner_is_a_peak_at_the_age_itself():
    rows = corner_data()
    found = highest_peak(Weibull, as_data(rows))
    assert found.peaks == 1
    assert found.gamma == 10.0
    assert found.params[1] < 1
    assert found.short_by < 1e-6
    here = log_likelihood(rows, 10.0, *found.params)
    assert here == pytest.approx(found.log_likelihood, abs=1e-9)
    # It falls on both sides, however near, at the same scale and shape
    for off in (1e-9, 1e-6, 1e-3):
        assert log_likelihood(rows, 10.0 - off, *found.params) < here
        assert log_likelihood(rows, 10.0 + off, *found.params) < here


@pytest.mark.parametrize("steps", [2, 3, 4])
def test_a_corner_is_counted_once_wherever_it_is(steps):
    # (ages at 1, 1/2 and 1/4 of the range before the first known failure
    # would be on an edge between two cells)
    n = [30, 12, 8, 5, 4, 2, 2, 1][: steps + 1]
    rows = [
        (10.0 + i, 11.0 + i, -np.inf, float(count))
        for i, count in enumerate(n)
    ]
    found = highest_peak(Weibull, as_data(rows))
    assert found.peaks == 1
    # (with a shape above 1 it is next to the age, before it)
    if found.params[1] < 1:
        assert found.gamma == 10.0
    else:
        assert 0 < 10.0 - found.gamma < 1e-4


def test_a_corner_before_an_exact_first_failure():
    """20 units were last seen running at 8, and the slope of the profile
    there jumps from one side to the other."""
    x, c = [10, 18, 20, 20, 8, 11], [0, 0, 0, 1, 1, -1]
    data = SurpyvalData(x, c=c, n=[5, 20, 2, 1, 20, 50])
    found = highest_peak(Weibull, data)
    assert found.peaks == 1 and not found.bounded
    assert found.gamma == 8.0
    assert found.params[1] == pytest.approx(0.6974, abs=1e-4)
    held = [
        -Weibull.fit(data, offset=True, fixed={"gamma": gamma}).neg_ll()
        for gamma in (7.999, 8.0, 8.001)
    ]
    assert held[1] == pytest.approx(found.log_likelihood, abs=1e-6)
    assert held[1] > max(held[0], held[2])


@pytest.mark.parametrize("last", [20, 200, 2000])
def test_the_start_of_an_interval_that_ends_at_the_first_age(last):
    """The offset passes it, and the best is just there: it is not taken to be
    past it before it is."""
    data = SurpyvalData(
        [[0, 1], 0.95 * last, last, 0.75 * last],
        c=[2, 0, 0, 1],
        n=[3, 1, 2, 5],
    )
    found = highest_peak(Weibull, data)
    # (the furthest is not settled)
    assert (found is None) == (last == 2000)
    if found is not None:
        assert found.peaks == 1
        assert found.gamma == pytest.approx(0.0, abs=1e-9)


def test_two_peaks_with_a_bend_before_the_furthest():
    """The slope of the profile rises there, though that with the scale and
    shape held falls (one was once counted)."""
    data = SurpyvalData(
        [2.26, 2.4, 5.2, 4.0, 4.8, 1.04],
        c=[-1, 0, 0, 1, 1, 1],
        n=[3000, 3000, 3000, 2000, 2000, 191],
    )
    found = highest_peak(Weibull, data)
    assert found.peaks == 2
    tops = [top.gamma for top in found.tops]
    assert tops == pytest.approx([2.06206, 1.01891], abs=1e-4)
    for gamma in tops:
        held = [
            -Weibull.fit(data, offset=True, fixed={"gamma": at}).neg_ll()
            for at in (gamma - 0.004, gamma, gamma + 0.004)
        ]
        assert held[1] > max(held[0], held[2])


def few_failed_by_the_first_age(more):
    """The more units fail later, the closer the best offset is to 22."""
    return SurpyvalData(
        [[0, 22], [22, 44], [44, 66], 22, 66],
        c=[2, 2, 2, 1, 1],
        n=[1, more, 1, 11, 33],
    )


@pytest.mark.parametrize("more, below", [(14, 1e-9), (18, 1e-6)])
def test_a_peak_as_close_to_the_first_age_as_a_number_can_be(more, below):
    data = few_failed_by_the_first_age(more)
    model = Weibull.fit(data, offset=True, solve=True)
    assert 0 < 22 - model.gamma < 1e-9
    known = highest_peak(Weibull, data)
    assert known.log_likelihood - model.log_likelihood < below
    assert known.short_by < below
    assert model.maximum == "verified"


def test_a_peak_closer_to_the_first_age_than_a_number_can_be():
    """It is 3e-18 before 22, and was once rounded to it, where the unit that
    had failed by 22 has no chance."""
    data = few_failed_by_the_first_age(22)
    known = highest_peak(Weibull, data)
    assert known.log_likelihood == pytest.approx(-47.24413, abs=1e-5)
    with pytest.warns(UserWarning, match="closer to the first known failure"):
        model = Weibull.fit(data, offset=True, solve=True)
    assert model.gamma == np.nextafter(22.0, 0.0)
    assert model.log_likelihood == pytest.approx(-47.25997, abs=1e-5)
    assert model.maximum == "not proven"
    assert model.maximum_check().status != "proven"
    # The best shape and scale for that offset
    held = Weibull.fit(data, offset=True, fixed={"gamma": model.gamma})
    assert model.log_likelihood >= held.log_likelihood - 1e-9


def test_later_ages_that_are_close_together():
    """No peak: the likelihood is the higher the further the offset is."""
    data = SurpyvalData(
        [[0, 10], 100, 101, 102, 103], c=[2, 0, 0, 0, 1], n=[2, 3, 4, 3, 2]
    )
    found = highest_peak(Weibull, data)
    assert found.peaks == 0 and not found.rises_from_the_limit
    held = [
        Weibull.fit(data, offset=True, fixed={"gamma": gamma}).log_likelihood
        for gamma in (-1000, -100, 0, 5, 9, 9.9, 9.999)
    ]
    assert np.all(np.diff(held) < 0)


def test_failures_at_one_age_among_intervals():
    data = SurpyvalData(
        [5, [7, 9], [6, 11], [1, 8]], c=[0, 2, 2, 2], n=[3, 2, 4, 3]
    )
    found = highest_peak(Weibull, data)
    assert found.peaks == 0 and found.rises_from_the_limit
    held = [
        -Weibull.fit(data, offset=True, fixed={"gamma": gamma}).neg_ll()
        for gamma in (-500, -50, -5, 0, 0.9, 1.1, 2, 4, 4.9, 4.99, 4.9999)
    ]
    assert np.all(np.diff(held) > 0)


def test_a_corner_is_claimed_of_a_weibull_alone():
    """The slope of a LogNormal's profile is the same on both sides of the
    age at which 20 units were last seen running (3 were once counted)."""
    x = [5, 5.05608051893352, 5.3331515599970505, 5.598830533782791]
    data = SurpyvalData(
        [*x, 4.980232893606324, 5.445477202525634],
        c=[0, 0, 0, 0, 1, -1],
        n=[2, 1, 5, 1, 20, 1],
    )
    found = highest_peak(LogNormal, data)
    assert found is None or found.peaks == 2
    if found is not None:
        assert all(abs(top.gamma - 4.98023) > 1e-3 for top in found.tops)


@pytest.mark.parametrize(
    "n, step",
    [(200, 1.0), (2_000, 0.5), (50_000, 2.0)],
)
def test_many_units_with_few_failed_by_the_first_age(n, step):
    """The best shape falls below 1 only where the offset is a number like
    ``exp(-n)`` before that age, which is 0 to a computer."""
    t = 20 + 10 * np.random.default_rng(4).weibull(2.2, n)
    x, count = np.unique(np.floor(t / step) * step, return_counts=True)
    rows = [(a, a + step, -np.inf, float(k)) for a, k in zip(x, count)]
    found = highest_peak(Weibull, as_data(rows))
    assert found.bounded and found.peaks == 1
    top, peak = searched(rows, first_of(rows))
    assert found.log_likelihood == pytest.approx(peak, rel=1e-9)
    assert found.log_likelihood >= top - 1e-9 * abs(top)


def test_the_way_from_the_first_age_where_the_offset_is_out_of_range():
    ages = [1.0, 2.0, 5.0, 9.0]
    data = as_data([(a, b, -np.inf, 3.0) for a, b in zip(ages, ages[1:])])
    pairs = offset_profile._read(Weibull, data, 1.0).rows.pairs
    q = np.array([20.0, 31.0, 700.0, 800.0, 1e5])
    way = offset_cells._Near.way(pairs, q, pairs.low.lo[None] >= 0)
    # (the first age is that at which the first units are found failed)
    second = np.flatnonzero(pairs.low.size == 0)
    assert second.size == 1
    gap = pairs.gap.mid[second[0]]
    at = np.log(gap + np.exp(-q)) + q
    assert np.all(way.lo[:, second[0]] <= at * (1 + 1e-14))
    assert np.all(way.hi[:, second[0]] >= at * (1 - 1e-14))
    assert np.all((way.hi - way.lo)[:, second[0]] < 1e-12 * at)


def test_a_cell_with_the_age_on_its_edge_is_not_claimed():
    d = Iv(np.array([-0.5]))
    ones = np.ones((1, 1))
    items = [
        offset_kinks.Items(ones > 0, d, Iv(np.ones(1)), 0.01 * ones, None)
    ]
    cells = offset_kinks.Cells(
        Iv(np.zeros(1)),
        Iv(np.array([1.0])),
        np.eye(2)[None],
        Iv(np.array([-0.1])),
        Iv(np.array([0.1])),
        Iv(np.array([1.0])),
    )
    # s = 1 / 0.5: the shape is b / s, a half
    inside = np.array([1.99]), np.array([2.01])
    edge = np.array([1.99]), np.array([2.0])
    assert offset_kinks.claims(cells, items, True, *inside)[0] == (
        offset_kinks.CORNER
    )
    assert offset_kinks.claims(cells, items, True, *edge)[0] == 0


@pytest.mark.parametrize("far", [True, False])
@pytest.mark.parametrize("later", [None, 0.7])
@pytest.mark.parametrize("beta", [0.4, 0.8, 1.2, 1.7])
def test_claims_hold_of_the_second_derivative(far, later, beta):
    """Of what a unit adds before the offset passes its age, or the start of
    its interval, by differences: a claim is never made against them."""
    d, middle = -0.5, 2.0 if far else -np.log(0.5)
    for half in (1e-3, 1e-4, 1e-5):
        low, high = np.array([middle - half]), np.array([middle + half])
        b = beta * middle if far else beta
        a = 0.3

        def term(s):
            w = (lambda x: 1 + s * x) if far else (lambda x: x + np.exp(-s))
            c = 1 / s if far else 1.0
            u = np.exp(a + b * c * np.log(w(d)))
            if later is None:
                return -u
            v = np.exp(a + b * c * np.log(w(later)))
            alone = np.log(-np.expm1(-v))
            return -u + np.log(-np.expm1(-(v - u))) - alone

        shape = np.ones((1, 1))
        parts = None
        if later is not None:
            chart = offset_cells._Far if far else offset_cells._Near
            ages = chart.ages(Iv(np.array([later])), low, high)
            z = a + b * ages.y
            parts = z, *(Iv(one.size) for one in ages)
        W = 1 + low * d if far else d + np.exp(-low)
        items = [
            offset_kinks.Items(
                shape > 0,
                Iv(np.array([d])),
                Iv(np.ones(1)),
                W[:, None] * (1 + 1e-12),
                parts,
            )
        ]
        cells = offset_kinks.Cells(
            Iv(np.array([a])),
            Iv(np.array([b])),
            np.zeros((1, 2, 2)),
            Iv(np.zeros(1)),
            Iv(np.zeros(1)),
            Iv(np.ones(1)),
        )
        claim = offset_kinks.claims(cells, items, far, low, high)[0]
        assert claim == (
            offset_kinks.CORNER if beta < 1 else offset_kinks.BEND
        )
        for at in np.linspace(0.02, 0.95, 7):
            s = low[0] + at * half
            # (a smaller step leaves rounding)
            h = 0.03 * (middle - s)
            bent = (term(s + h) - 2 * term(s) + term(s - h)) / h**2
            assert bent > 0 if beta < 1 else bent < 0


# -- the parts ---------------------------------------------------------------


def test_the_interval_term_and_its_derivatives():
    rng = np.random.default_rng(5)
    z, w = rng.uniform(-6, 3, 200), 10 ** rng.uniform(-3, 1, 200)
    terms = offset_pairs.terms(Iv(z), Iv(w), Iv(z - w))
    zero, one = Iv(np.zeros(200)), Iv(np.ones(200))
    along_z, along_w = (one, zero, one), (zero, one, -one)
    _, first_z, first_w, zz, zw, ww = offset_pairs.numbers(z, w)
    for found, number in (
        (terms.slope(*along_z), first_z),
        (terms.slope(*along_w), first_w),
        (terms.square(along_z), zz),
        (terms.bent(along_z, along_w), zw),
        (terms.square(along_w), ww),
    ):
        room = 1e-9 * (1 + np.abs(number))
        assert np.all(found.lo <= number + room)
        assert np.all(found.hi >= number - room)
        assert np.all(found.hi - found.lo < 1e-9 * (1 + np.abs(number)))


def rows_of(rows):
    return offset_profile._read(Weibull, as_data(rows), 1.0).rows


@pytest.mark.parametrize("exact_first", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_next_to_the_first_failure_the_slopes_are_within_their_bounds(
    seed, exact_first
):
    """Also for intervals whose start the offset is past, by differences of
    the likelihood written here."""
    given = mixed(seed, 14, exact_first)
    rows, first = rows_of(given), first_of(given)
    unit = offset_profile._read(Weibull, as_data(given), 1.0).unit
    rng = np.random.default_rng(seed)
    h = 1e-5
    for q in (4.0, 8.0):
        for beta in (0.2, 0.75):
            near = offset_ends._Next(rows, q, beta)
            for _ in range(5):
                a, v = rng.uniform(-2, 1), np.exp(-q) * rng.uniform(0.01, 1)

                def at(a_, b_):
                    return log_likelihood(
                        given, first - v * unit, unit * np.exp(-a_ / b_), b_
                    )

                slope = (at(a + h, beta) - at(a - h, beta)) / (2 * h)
                bound = near.in_a(a)
                assert bound.lo - 1e-4 <= slope <= bound.hi + 1e-4
                slope = (at(a, beta + h) - at(a, beta - h)) / (2 * h)
                bound = near.in_b(Iv(a))
                assert bound.lo - 1e-3 <= slope <= bound.hi + 1e-3


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_the_sign_that_tells_a_shape_above_1(seed):
    rows = rows_of(late_entries(seed, 30, 1.0))
    s = np.linspace(0.05, 1.0, 8)
    start = np.tile(offset_profile._start(rows), (len(s), 1))
    best = offset_cells._solved(rows, offset_cells._Far, start, s)
    beta = best[:, 1] / s
    above = offset_late.above_one(rows, True, s, s)
    below = offset_late.below_one(rows, True, s, s)
    assert np.all(beta[above] > 1) and np.all(beta[below] < 1)
    assert np.all(above | below)


# -- what a user sees --------------------------------------------------------


def fitted(rows, **options):
    data = as_data(rows)
    return Weibull.fit(data, offset=True, **options)


def test_the_best_of_all_on_inspection_data():
    rows = inspected(1, 25, 2, 2.5)
    model = fitted(rows, solve=True)
    check = model.maximum_check()
    assert (check.status, check.maximum_exists) == ("proven", True)
    assert check.region == ""
    assert model.maximum == "verified"
    # And of a fit that was searched for
    check = fitted(rows).maximum_check()
    assert (check.status, check.maximum_exists) == ("proven", True)
    assert check.region == "" and "falls without limit" in check.why
    assert len(model.solution.optima) == 1


def test_no_offset_weibull_is_the_best_where_a_gumbel_is():
    # (a tail to the left: the further out the offset the better)
    n = [1, 1, 2, 4, 8, 14, 9]
    rows = [(10.0 + i, 11.0 + i, -np.inf, float(k)) for i, k in enumerate(n)]
    with pytest.raises(NoFiniteMaximumError, match="Fit a Gumbel"):
        fitted(rows, solve=True)


def test_the_count_says_which_peaks_with_late_entries():
    model = fitted(late_entries(2, 40, 0.4), solve=True)
    check = model.maximum_check()
    assert check.status == "proven" and check.region == ALL_OF_THEM
    assert "with a shape (beta) of 1 or more" in check.why
    again = from_dict(model.to_dict())
    text = "with a shape (beta) of 1 or more"
    assert text in str(model.solution)
    assert text in str(again.solution)


def test_nothing_is_proven_by_what_nobody_has_read(monkeypatch):
    rows = inspected(1, 25, 2, 2.5)
    model = fitted(rows)
    known = model.solution.count_optima()
    assert known.how == "exactly" and "10b" in known.theorem
    left = theorems.READ - {"proofs/offsets_mixtures: Theorem 10b"}
    monkeypatch.setattr(theorems, "READ", left)
    model = fitted(rows)
    count = model.solution.count_optima()
    assert (count.number, count.how, count.theorem) == (1, "at least", "")
    assert "not read yet" in count.why and "10b" in count.why
    assert "proven" not in str(count)
    assert model.maximum_check().status == "peak"
    # And no data are refused by it
    n = [1, 1, 2, 4, 8, 14, 9]
    data = as_data(
        [(10.0 + i, 11.0 + i, -np.inf, float(k)) for i, k in enumerate(n)]
    )
    assert offset_verdict(Weibull, data) is None


def test_which_peaks_in_words():
    some = OptimaCount(1, "exactly", "why", "", "with a shape of 1 or more")
    assert "with a shape of 1 or more" in str(some)
