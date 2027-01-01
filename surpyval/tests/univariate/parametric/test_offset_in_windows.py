"""The best Weibull with an offset and a shape of 1 or more on data in
windows (``docs/proofs/offsets_mixtures.rst``, Theorems 11c to 11h): that the
ceilings hold at random points of random cells, that the answer is that of a
search of its own, and what is said where there is no best."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from surpyval import Exponential, Gumbel, SurpyvalData, Weibull
from surpyval.univariate.parametric.fitters.offset_windows import (
    Cells,
    _Frame,
    best_scale,
    ceiling,
    read_rows,
)
from surpyval.univariate.parametric.fitters.offset_windows_best import (
    best_in_windows,
    is_windowed,
    level_at,
    windowed_rows,
)
from surpyval.univariate.parametric.fitters.offset_windows_edges import (
    corner,
    large_shapes,
)

#: What the kinds of data have: windows that end (r), at one age (R), late
#: entry (l), some of it (L), units still running (c), intervals (i), only
#: those (I), and units found failed by an age (b)
KINDS = ["r", "R", "lr", "rc", "Lrc", "li", "lib", "lrib", "lI", "rI"]


def draw(rng, kind, n):
    """Random rows ``l, p, q, r, n, exact`` of units with an offset of 5."""
    k = 60 * n
    x = 5 + 10 * rng.weibull(rng.uniform(0.9, 4), k)
    low, high = np.full(k, -np.inf), np.full(k, np.inf)
    if "l" in kind or "L" in kind:
        low = 5 + 10 * rng.uniform(-0.8, 0.9, k)
    if "L" in kind:
        low = np.where(rng.random(k) < 0.5, -np.inf, low)
    if "r" in kind:
        high = 5 + 10 * rng.uniform(0.6, 2.2, k)
    if "R" in kind:
        high = np.full(k, 17.0)
    seen = np.flatnonzero((x > low) & (x <= high))[:n]
    x, low, high = x[seen], low[seen], high[seen]
    p, q, exact = x.copy(), x.copy(), np.ones(len(x), bool)
    if "c" in kind:
        stop = 5 + 10 * rng.uniform(0.4, 1.6, len(x))
        cut = (stop < x) & (stop > low)
        p, q = np.where(cut, stop, p), np.where(cut, high, q)
        exact &= ~cut
    if "i" in kind or "I" in kind:
        cut = exact & ((rng.random(len(x)) < 0.5) | ("I" in kind))
        p = np.where(cut, np.maximum(np.floor(x / 2) * 2, low), p)
        q = np.where(cut, np.minimum(np.floor(x / 2) * 2 + 2, high), q)
        exact &= ~cut
    if "b" in kind:
        cut = exact & (rng.random(len(x)) < 0.4)
        p = np.where(cut, low, p)
        q = np.where(cut, np.minimum(x + 5 * rng.random(len(x)), high), q)
        exact &= ~cut
    says = exact | (p > low) | (q < high)
    n_ = rng.integers(1, 3, len(x)).astype(float)
    return [v[says] for v in (low, p, q, high, n_, exact)]


def any_rows(rng):
    """Random rows of every kind at once, with ties, units that entered long
    before the first failure, windows that end just after one, and weights."""
    n = int(rng.integers(4, 14))
    low = np.where(rng.random(n) < 0.5, rng.uniform(-60, 0, n), -np.inf)
    low = np.where(rng.random(n) < 0.3, rng.uniform(0, 12, n), low)
    x = np.round(5 + rng.gamma(2, 3, n), int(rng.integers(0, 3)))
    x = np.where(x <= low, low + 1, x)
    high = np.where(rng.random(n) < 0.5, x + 10 ** rng.uniform(-3, 1, n), x)
    high = np.where(rng.random(n) < 0.4, np.inf, high)
    what = rng.integers(0, 4, n)
    before = np.maximum(x - rng.exponential(3, n), low)
    after = np.minimum(x + rng.exponential(3, n), high)
    p = np.select([what == 0, what == 2], [x, low], before)
    q = np.select([what == 0, what == 3], [x, high], after)
    exact = what == 0
    says = (exact & (x > low)) | (~exact & (q > p) & ((p > low) | (q < high)))
    return [v[says] for v in (low, p, q, high, rng.gamma(2, 0.5, n), exact)]


def log_likelihood(rows, gamma, place, log_h, beta):
    """Of the Weibull whose cumulative hazard is ``e^{log_h}`` at ``place``,
    written out here and not by way of the coordinates of the cells. (Ages
    are compared as ``log1p`` of their distance, which keeps its digits for an
    offset far before them, where the shape is large.)"""
    low, p, q, high, n, exact = rows

    def since(t, other):
        """``log((t - gamma) / (other - gamma))``."""
        with np.errstate(all="ignore"):
            part = np.log1p(np.maximum((t - other) / (other - gamma), -1.0))
        return np.where(t <= gamma, -np.inf, part)

    def between(t1, t2):
        with np.errstate(all="ignore"):
            top = np.exp(log_h + beta * since(t2, place))
            back = np.where(np.isneginf(t1) | (t1 <= gamma), -np.inf, t1)
            part = top * -np.expm1(beta * since(back, t2))
        # (a number this small has next to no digits: not one to go by)
        part = np.where(part < 1e-290, np.nan, part)
        return np.where((t2 <= gamma) | (t1 == t2), 0.0, part)

    with np.errstate(all="ignore"):
        age = np.log(np.maximum(place - gamma, 0))
        at = np.where(beta == 1, 0.0, (beta - 1) * since(p, place))
        density = log_h + np.log(beta) - age + at
        chance = np.log(-np.expm1(-between(p, q)))
        seen = np.log(-np.expm1(-between(low, high)))
        each = np.where(exact, density, np.where(np.isinf(q), 0.0, chance))
        each = each - between(low, p) - np.where(np.isinf(high), 0.0, seen)
        total = float(np.sum(n * each))
    return total if np.isfinite(total) else -1e300


def at_the_best_scale(rows, gamma, beta):
    """The most of these over the scale: unimodal in it."""
    ages = np.concatenate([rows[1], rows[2]])
    last = np.max(ages[np.isfinite(ages)])

    def less(v):
        return -log_likelihood(rows, gamma, last, v, beta)

    at = np.linspace(-25, 12, 75)
    k = int(np.argmin([less(v) for v in at]))
    ends = at[max(k - 1, 0)], at[min(k + 1, 74)]
    found = minimize_scalar(less, bounds=ends, method="bounded")
    return -min(found.fun, less(at[k]))


def law_at(cells_rows, s, c):
    """The offset and the shape at the numbers of a cell."""
    return cells_rows.middle - cells_rows.unit / s, 1 + c / s


def as_data(rows):
    low, p, q, high, n, exact = rows
    c = np.where(exact, 0, np.where(q == high, 1, np.where(p == low, -1, 2)))
    x = np.stack([np.where(c == -1, q, p), np.where(c == 1, p, q)], 1)
    return SurpyvalData(x=x, c=c, n=n.astype(int), tl=low, tr=high)


def usable(rows):
    """The rows for the cells, or none where one age explains all of them."""
    if len(rows[0]) < 3 or not np.any(np.isfinite(rows[2])):
        return None
    return read_rows(*rows)


def holds(rows, read, top, points):
    """That no law at the points is above ``top``."""
    exact = float(np.sum(rows[4][rows[5]]))
    for s, c in points:
        if 1e-9 * read.end < s < read.end * (1 - 1e-9):
            value = at_the_best_scale(rows, *law_at(read, s, c))
            value += exact * np.log(read.unit)
            assert value <= top + 1e-7 * (1 + abs(value))


@pytest.mark.parametrize("seed", range(8))
def test_no_law_on_a_cell_is_above_its_ceiling(seed):
    """Theorems 11d and 11e, on cells of any size and place, many of them
    next to an offset at which a unit entered."""
    rng = np.random.default_rng(1100 + seed)
    rows = any_rows(rng) if seed % 2 else draw(rng, KINDS[seed], 12)
    read = usable(rows)
    if read is None:
        pytest.skip("no age after the first failure")
    size, end = 12, read.end
    middle = rng.uniform(0, end, size)
    early = read.d.mid[: read.first]
    if early.size:
        near = -1 / rng.choice(early, size)
        middle = np.where(rng.random(size) < 0.5, near, middle)
    wide = 10 ** rng.uniform(-3, -0.5, size) * end
    s1, s2 = np.maximum(middle - wide, 0), np.minimum(middle + wide, end)
    A, B = 10 ** rng.uniform(-0.5, 1, size), rng.uniform(0, 1, size) / end
    e1 = rng.uniform(0, 1.5, size)
    e2 = e1 + 10 ** rng.uniform(-3, -0.5, size)
    more = np.random.default_rng(1150 + seed)
    C = np.where(more.random(size) < 0.5, 0.0, more.uniform(0, 15, size))
    D = C * more.uniform(-0.8, 1.5, size) / end
    cells = Cells(s1, s2, (s1 + s2) / 2, e1, e2, (e1 + e2) / 2, A, B, C, D)
    shown = 0
    for rate in (False, True):
        found = ceiling(read, cells, rate)
        for i in np.flatnonzero(np.isfinite(found.top)):
            shown += 1
            s = rng.uniform(s1[i], s2[i], 4)
            e = np.array([e1[i], e2[i], *rng.uniform(e1[i], e2[i], 2)])
            c = C[i] + D[i] * s + e * (A[i] + B[i] * s)
            holds(rows, read, found.top[i], zip(s, c))
    assert shown >= 8


@pytest.mark.parametrize("seed", range(6))
def test_no_law_is_above_the_ceilings_at_the_edges(seed):
    """Theorems 11f, for all shapes past one, and 11g, next to a law that is
    level over all ages."""
    rng = np.random.default_rng(1200 + seed)
    rows = any_rows(rng) if seed % 2 else draw(rng, KINDS[seed + 1], 12)
    read = usable(rows)
    if read is None:
        pytest.skip("no age after the first failure")
    low, p, _, _, _, exact = rows
    end = read.end * (1 - np.array([1, 0.7, 0.4, 0.15, 0.03, 0]))
    for b in (4.0, 15.0, 60.0):
        least = np.maximum(b, end[1:])
        top = large_shapes(read, end[:-1], end[1:], least)
        for i in np.flatnonzero(np.isfinite(top)):
            s = rng.uniform(end[i], end[i + 1], 3)
            c = least[i] * np.array([1, 1.5, 4]) - s
            holds(rows, read, top[i], zip(s, np.maximum(c, 0)))
    size = 8
    none, one = np.zeros(size), np.ones(size)
    s2 = 10 ** rng.uniform(-3, -0.3, size) * read.end
    e2 = 10 ** rng.uniform(-3, 0, size)
    cells = Cells(none, s2, s2 / 2, none, e2, e2 / 2, one, none, none, none)
    if np.any(np.isneginf(low) & (exact | np.isfinite(p))):
        top = corner(read, cells)
    else:
        top = ceiling(read, cells, True, corner=True).top
    for i in np.flatnonzero(np.isfinite(top)):
        s = rng.uniform(0, s2[i], 4)
        holds(rows, read, top[i], zip(s, e2[i] * rng.random(4) ** 2))


def test_a_corner_where_the_offset_passes_an_entry_has_a_ceiling_that_holds():
    """Units found failed and units running on, some of which entered long
    before the first failure: once the offset is past their entry they were
    watched from the start, and then count as such."""
    rng = np.random.default_rng(1250)
    passed = 0
    for _ in range(12):
        size = 12
        low = np.where(rng.random(size) < 0.5, -np.inf, 0.0)
        low = np.where(low == 0, rng.uniform(-60, 0, size), low)
        found = np.arange(size) % 2 == 0
        t = np.where(
            found, rng.uniform(5, 20, size), rng.uniform(-50, 20, size)
        )
        t = np.where(np.isfinite(low), np.maximum(t, low + 1), t)
        p, q = np.where(found, low, t), np.where(found, t, np.inf)
        high, exact = np.full(size, np.inf), np.zeros(size, bool)
        rows = [low, p, q, high, np.ones(size), exact]
        read = read_rows(*rows)
        none, one = np.zeros(size), np.ones(size)
        s2 = 10 ** rng.uniform(-1.2, -0.02, size) * read.end
        e2 = 10 ** rng.uniform(-3, -0.3, size)
        cells = Cells(
            none, s2, s2 / 2, none, e2, e2 / 2, one, none, none, none
        )
        top = ceiling(read, cells, True, corner=True).top
        for i in np.flatnonzero(np.isfinite(top)):
            passed += bool(1 + s2[i] * read.d.lo[0] < 0)
            s = s2[i] * rng.random(6)
            holds(rows, read, top[i], zip(s, e2[i] * rng.random(6) ** 2))
    assert passed >= 10


def test_a_corner_whose_hazards_run_over_the_numbers_has_a_ceiling():
    """Theorem 11g (b) and (c): one unit was found failed and one had run on
    long before, both watched from the start, and the largest shape of the
    cell sets their hazards further apart than a number can be."""
    inf = np.inf
    late = np.array([99.85, 99.9, 99.88, 99.93, 99.95])
    at = np.array([99.92, 99.97, 100.0, 100.03, 100.08])
    exact = np.arange(7) < 5
    rows = [
        np.r_[late, -inf, -inf],
        np.r_[at, -inf, 10],
        np.r_[at, 100, inf],
        np.full(7, inf),
        np.ones(7),
        exact,
    ]
    read = read_rows(*rows)
    none, one = np.zeros(6), np.ones(6)
    b = np.array([10.0, 100, 350, 360, 500, 700])
    s2 = np.full(6, 1e-3)
    e2 = b - s2
    box = Cells(none, s2, s2 / 2, none, e2, e2 / 2, one, none, none, none)
    top = ceiling(read, box, True, corner=True).top
    assert np.all(np.isfinite(top))
    for i in range(6):
        for share in (0.05, 0.5, 1):
            s = 0.999 * s2[i]
            value = at_the_best_scale(rows, *law_at(read, s, share * e2[i]))
            value += 5 * np.log(read.unit)
            assert value <= top[i] + 1e-7


def test_a_cell_on_which_the_offset_passes_an_entry_after_its_middle():
    """Theorem 11e (c), for shapes just past 2: at the middle of such a cell
    the age that units entered at is where it is, with the slope that it has
    there."""
    rng = np.random.default_rng(1265)
    shown = 0
    for _ in range(40):
        entry, size = 0.0, 6
        first = rng.uniform(0.05, 1)
        by, ran = first + rng.uniform(0.01, 2, 2)
        # failures at two known ages and units that ran on
        low = np.full(3, entry)
        p, q = np.array([first, by, ran]), np.array([first, by, np.inf])
        n = np.ceil([30 * rng.random(), 300 * rng.random(), 1])
        n[2] = np.ceil(10 ** rng.uniform(0, 4))
        exact = np.array([True, True, False])
        rows = [low, p, q, np.full(3, np.inf), n, exact]
        read = read_rows(*rows)
        passed = -1 / read.d.mid.min()
        half = 10 ** rng.uniform(-3, -1, size) * passed
        s = passed - rng.uniform(0.5, 1, size) * half
        s1, s2 = s - half, s + half
        # (the shape is 2 or more on all of the cell, and hardly more)
        c = (2 * s2 - s1) * (1 + 10 ** rng.uniform(-6, -3, size))
        none, one = np.zeros(size), np.ones(size)
        box = Cells(s1, s2, s, c, c, c, one, none, none, none)
        found = ceiling(read, box, follow=True)
        for i in np.flatnonzero(np.isfinite(found.top)):
            shown += 1
            for at in np.linspace(s1[i], s2[i], 5):
                value = at_the_best_scale(rows, *law_at(read, at, c[i]))
                value += n[exact].sum() * np.log(read.unit)
                assert value <= found.top[i] + 1e-9 * (1 + abs(value))
    assert shown >= 200


def test_a_range_from_an_entry_that_is_passed_to_an_age_that_is_held():
    """Theorem 11e (b) and (c) at once: at the middle of a cell the range ends
    where its end is held, and starts where the entry is."""
    inf = np.inf
    read = read_rows(
        np.array([0.0, 0, 0]),
        np.array([0.0, 1, 2]),
        np.array([0.01, 1, 2]),
        np.array([inf, inf, inf]),
        np.ones(3),
        np.array([False, True, True]),
    )
    entry = int(np.argmin(read.d.mid))
    passed, end = -1 / read.d.mid[entry], read.end
    s1, s2 = np.array([0.98 * passed]), np.array([0.9999 * end])
    s = (s1 + s2) / 2
    none, one = np.zeros(1), np.ones(1)
    c = 3 * s2
    cell = Cells(s1, s2, s, c, c, c, one, none, none, none)
    lo, hi = np.array([entry]), np.array([read.first])
    with np.errstate(all="ignore"):  # as ``ceiling`` has it
        frame = _Frame(read, cell, False)
        found = frame.between(lo, hi)[0]
    assert frame.soft[0, lo] and frame.passing[0, lo] and frame.passing[0, hi]
    assert s[0] < passed < s2[0]
    at_entry = 1 + s[0] * read.d.mid[entry]
    size = np.log1p(s1[0] * read.d.mid[read.first]) / s1[0]
    size -= np.log(at_entry) / s[0]
    assert found.y.mid[0, 0] == pytest.approx(size, rel=1e-9)
    slope = np.log(at_entry) / s[0] ** 2
    slope -= read.d.mid[entry] / (s[0] * at_entry)
    assert found.one.mid[0, 0] == pytest.approx(slope, rel=1e-9)


@pytest.mark.parametrize("width", [3, 30, 100])
def test_the_scale_looked_at_first_is_the_best_one(width):
    """Also where the chances in some stretches and in their windows are next
    to nothing, and differ by less than the rounding of 1."""
    rng = np.random.default_rng(1260 + width)
    for _ in range(8):
        size = 4
        part = rng.uniform(-width, width, size)
        window = part + rng.exponential(width / 10, size)
        run = rng.uniform(-width, width, 2)
        logs = np.concatenate([run, part, window])
        before = np.repeat([1.0, 0.0], [2, 2 * size])
        across = np.repeat([0.0, 1.0, -1.0], [2, size, size])
        a, none = best_scale(logs[None], before[None], across[None], 0.0)

        def level(a):
            with localcontext() as exactly:
                exactly.prec = 200
                v = [Decimal(float(k) + float(a)).exp() for k in logs]
                out = -sum(v[:2])
                for k in range(size):
                    with_ = [v[2 + k], v[2 + size + k]]
                    one, all_ = (1 - (-x).exp() for x in with_)
                    out += (one / all_).ln()
                return out

        at = float(a[0, 0])
        if none[0, 0]:
            assert level(at) <= level(at - 5)
        else:
            assert level(at) >= max(level(at - 0.01), level(at + 0.01))


@pytest.mark.parametrize("kind", KINDS)
def test_the_best_is_that_of_a_search_of_its_own(kind):
    """On small data of each kind: nothing found by many climbs is above the
    most that is given, and they come to as high as the best found."""
    rng = np.random.default_rng(1300 + KINDS.index(kind))
    rows = draw(rng, kind, 9)
    found = best_in_windows(Weibull, as_data(rows))
    assert found.settled and found.most - found.level < 1e-6
    first = np.min(rows[2])
    last = np.max(
        [np.max(v[np.isfinite(v)], initial=first) for v in rows[1:4]]
    )

    def less(u):
        beta = 1 + np.exp(min(u[1], 30))
        back = np.exp(min(u[0], 30))
        return -log_likelihood(rows, first - back, last, u[2], beta)

    highest = -np.inf
    for _ in range(8):
        starts = rng.normal([1, 0, 0], [3, 2, 2], (25, 3))
        u = starts[np.argmin([less(v) for v in starts])]
        for _ in range(3):
            u = minimize(less, u, method="Nelder-Mead", tol=1e-10).x
        highest = max(highest, -less(u))
    assert highest <= found.most + 1e-9
    # (a limit that no Weibull reaches is only come close to)
    assert highest >= found.level - (
        1e-6 if found.params is not None else 0.01
    )
    if found.params is not None:
        gamma, alpha, beta = found.params
        log_h = beta * np.log((last - gamma) / alpha)
        value = log_likelihood(rows, gamma, last, log_h, beta)
        assert value == pytest.approx(found.level, abs=1e-9)
        assert gamma < first and beta >= 1


def test_the_best_is_that_of_the_peaks_on_data_without_windows():
    """Where the peaks can be counted (Theorem 11b) both ways agree."""
    rng = np.random.default_rng(1400)
    x = np.round(20 + 10 * rng.weibull(2.5, 15), 2)
    c = (rng.random(15) < 0.3).astype(int)
    data = SurpyvalData(x, c=c)
    assert not is_windowed(data)
    model = Weibull.fit(x, c=c, offset=True)
    check = model.maximum_check()
    found = best_in_windows(Weibull, data)
    assert check.status == "proven" and found.settled
    assert found.params == pytest.approx([model.gamma, *model.params], 1e-5)
    assert found.level == pytest.approx(-model.neg_ll(), abs=1e-8)


def test_a_best_gumbel_is_named():
    x = [10, 14, 16, 17, 18, 18.5, 19, 19.5, 20]
    tr = [22, 25, 21, 24, 23, 26, 22, 24, 25]
    found = best_in_windows(Weibull, SurpyvalData(x, tr=tr))
    assert found.name == "Gumbel" and found.settled and found.params is None
    gumbel = Gumbel.fit(x, tr=tr)
    assert found.level == pytest.approx(-gumbel.neg_ll(), abs=1e-7)
    fit = Weibull.fit(x, tr=tr, offset=True)
    assert "Gumbel" in fit.maximum_check().why


def test_a_best_exponential_is_named():
    x = [10.0, 10.4, 11.0, 12.1, 13.9, 17.0]
    tr = [30.0, 31.0, 42.0, 33.0, 45.0, 36.0]
    found = best_in_windows(Weibull, SurpyvalData(x, tr=tr))
    assert found.name == "Exponential" and found.settled
    # (from the first failure on, each in a window from there)
    ages, ends = np.array(x) - 10, np.array(tr) - 10

    def less(rate):
        seen = np.sum(np.log(-np.expm1(-rate * ends)))
        return rate * np.sum(ages) + seen - len(x) * np.log(rate)

    best = minimize_scalar(less, bounds=(1e-3, 2), method="bounded").fun
    assert found.level == pytest.approx(-best, abs=1e-8)
    fit = Exponential.fit(x, tr=tr, offset=True)
    assert found.level == pytest.approx(-fit.neg_ll(), abs=1e-7)


@pytest.mark.parametrize(
    "x",
    [[6, 8, 9, 9.5, 9.8], [4, 9, 9.3, 9.5, 9.7, 9.8, 9.9], [2, 8.5, 9, 9.5]],
)
def test_a_best_law_within_the_windows_is_named(x):
    """Where the scale runs off, the chance is shared out within each window
    as a power of the age since an offset (Theorem 11h): here against a search
    among those themselves, in windows from 0 to 10."""
    x = np.array(x)
    data = SurpyvalData(x, tl=np.zeros(len(x)), tr=np.full(len(x), 10.0))
    found = best_in_windows(Weibull, data)

    def less(u):
        offset, beta = x[0] - np.exp(min(u[0], 16)), 1 + np.exp(min(u[1], 30))
        wide = 10 - offset
        early = np.exp(beta * np.log1p(-10 / wide)) if offset < 0 else 0.0
        each = np.log(beta / wide) + (beta - 1) * np.log1p((x - 10) / wide)
        return -np.sum(each - np.log1p(-early))

    grid = [(v, w) for v in np.linspace(-30, 16, 47) for w in range(-25, 17)]
    u = min(grid, key=less)
    for _ in range(4):
        u = minimize(less, u, method="Nelder-Mead", tol=1e-12).x
    assert found.settled
    assert found.level == pytest.approx(-less(u), abs=1e-6)
    name = "growth" if u[0] > 12 else "power"
    assert found.name == ("level" if u[1] < -15 else name)


@pytest.mark.parametrize(
    "x, c, n, tl, tr, without_limit",
    [
        # all at one age; ranges that share what is between 4 and 5
        ([5, 5, 5], [0] * 3, None, None, [8, 9, 10], True),
        ([[3, 5], [4, 6], [2, 7]], [2] * 3, None, [1, 0, 0], [9] * 3, False),
        # more failed at the first age, seen only by then, than were found
        # failed by then
        ([5, 8, 9], [0] * 3, None, None, [5, 12, 13], True),
        (
            [5, 5, 8, 9],
            [0, -1, 0, 0],
            [2, 1, 1, 1],
            None,
            [5, 12, 13, 13],
            True,
        ),
    ],
)
def test_data_without_a_best_say_so(x, c, n, tl, tr, without_limit):
    """Theorem 11c: and laws on the way there are ever more likely."""
    data = SurpyvalData(x, c=c, n=n, tl=tl, tr=tr)
    found = best_in_windows(Weibull, data)
    assert found.nothing and not found.settled
    assert ("without limit" in found.why) == without_limit
    rows = windowed_rows(data)
    if "one age" in found.why:
        at = 5 if without_limit else 4.5
        laws = [(0, at, beta) for beta in (1, 10, 100, 1000, 1e4)]
    else:
        laws = [(5 - v, 6, 1) for v in (1, 0.1, 1e-3, 1e-6, 1e-9)]
    levels = [level_at(rows, law).mid for law in laws]
    assert np.all(np.diff(levels) >= 0)
    assert levels[-1] > 5 if without_limit else -1e-9 < levels[-1] <= 1e-12


def test_data_that_are_not_settled_say_so():
    """As many were found failed by the first age as failed just then; an age
    on the end of two ranges; and too little work allowed."""
    held = SurpyvalData([5, 5, 8], c=[0, -1, 0], tr=[5, 12, 13])
    found = best_in_windows(Weibull, held)
    assert not found.settled and not found.nothing and found.why
    touch = SurpyvalData([[3, 5], [5, 7]], c=[2, 2], tl=[1, 1], tr=[9, 9])
    found = best_in_windows(Weibull, touch)
    assert not found.settled and not found.nothing and "end of" in found.why
    data = as_data(draw(np.random.default_rng(1500), "r", 12))
    found = best_in_windows(Weibull, data, work=1)
    assert not found.settled and "work" in found.why


def test_an_age_that_touches_two_ranges_is_not_said_to_have_no_best():
    """No age is known after 5, by which some were found failed and at which
    others were running: every Weibull with an offset from 4 on and a hazard
    of ``-log(3 / 8)`` at 5 is the best (Theorem 11c (b) asks for an age that
    is on no end)."""
    data = SurpyvalData(
        [[3, 5], [5, 5], [4, 5], [2, 5], [5, 5]],
        c=[2, -1, 2, 2, 1],
        n=[1, 2, 1, 1, 3],
        tl=[1, 2, 1, 0, 1],
    )
    found = best_in_windows(Weibull, data)
    assert not found.nothing and not found.settled
    top = 5 * np.log(5 / 8) + 3 * np.log(3 / 8)
    law = [4.5, 0.5 / -np.log(3 / 8), 1.0]
    level = level_at(windowed_rows(data), law).mid
    assert level == pytest.approx(top, abs=1e-12)
    for law in ([4.2, 0.8, 3.0], [3.9, 1.1, 4.0], [4.9, 0.1, 1.2]):
        assert level_at(windowed_rows(data), law).lo <= top


def test_ages_far_from_0_are_not_taken_as_the_same():
    """Ages in nanoseconds since 1970, a few milliseconds apart at most."""
    x, tr = np.array([2, 10, 11, 13, 14.0]), np.array([5, 30, 30, 40, 22.0])
    c = [1, 0, 0, 0, 0]
    near = best_in_windows(Weibull, SurpyvalData(x, c=c, tr=tr))
    far = [256e3 * v + 1.7e18 for v in (x, tr)]
    found = best_in_windows(Weibull, SurpyvalData(far[0], c=c, tr=far[1]))
    assert near.settled and found.settled
    assert found.most == pytest.approx(near.most - 4 * np.log(256e3), abs=1e-6)
    # (the offset is not rounded onto the first known failure)
    assert found.most - found.level < 1e-3 and found.params[0] < far[1][0]


def test_few_failures_among_millions_do_not_make_the_scale_run_off():
    """A failure whose window has no end keeps the scale from running off
    (Theorem 11h (b)), however small the best hazard is."""
    share = (np.arange(12) + 0.6) / 12
    high = np.append(np.round(20 + 80 * share ** (1 / 3), 1), 100.0)
    low = high - np.array([3, 0, 0, 2] + [0] * 9)
    c = [2, 0, 0, 2] + [0] * 8 + [1]
    levels = []
    for ran in (10**6, 8 * 10**6, 10**9):
        data = SurpyvalData(
            np.stack([low, high], 1),
            c=c,
            n=[1] * 12 + [ran],
            tl=np.full(13, 10.0),
        )
        found = best_in_windows(Weibull, data)
        assert found.settled and found.name == "Weibull"
        level = level_at(windowed_rows(data), found.params).mid
        assert found.most == pytest.approx(level, abs=1e-6)
        levels.append(level)
    # (12 failures, and next to nothing else, in the scale)
    fall = -12 * np.diff(np.log([10**6, 8 * 10**6, 10**9]))
    assert np.diff(levels) == pytest.approx(fall, abs=1e-3)


def test_why_data_were_not_settled_is_passed_on():
    rng = np.random.default_rng(1550)
    x = np.sort(5 + 10 * rng.weibull(2.5, 1500))
    low = x - rng.random(1500)
    x = np.stack([low, low + 1.5], 1)
    model = Weibull.fit(x, c=[2] * 1500, tr=x[:, 1] + 5, offset=True)
    assert "too many rows" in model.maximum_check().why


def test_units_still_running_in_windows_alone_are_sure():
    """Theorem 11c (b): an offset between is as good as can be."""
    data = SurpyvalData([5, 6, 7], c=[1, 1, 1], tr=[9, 10, 11])
    found = best_in_windows(Weibull, data)
    assert found.settled and found.level == 0.0
    level = level_at(windowed_rows(data), found.params)
    assert level.mid == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("kind", ["r", "lib"])
def test_units_and_shifts_change_the_parameters_alone(kind):
    rng = np.random.default_rng(1600)
    rows = draw(rng, kind, 12)
    found = best_in_windows(Weibull, as_data(rows))
    exact = float(np.sum(rows[4][rows[5]]))
    for unit, shift in ((365.25, 0.0), (1e-3, 0.0), (1.0, 1000.0), (3.0, -40)):
        moved = [unit * v + shift for v in rows[:4]] + rows[4:]
        other = best_in_windows(Weibull, as_data(moved))
        assert other.name == found.name and other.settled
        level = found.level - exact * np.log(unit)
        assert other.level == pytest.approx(level, abs=1e-7)
        if found.params is not None:
            gamma, alpha, beta = found.params
            expected = [unit * gamma + shift, unit * alpha, beta]
            assert other.params == pytest.approx(expected, rel=1e-4)


def test_counts_are_rows_said_again_and_a_ratio_is_a_scale():
    data = as_data(draw(np.random.default_rng(1700), "lr", 12))
    once = best_in_windows(Weibull, data)
    again = [np.repeat(v, data.n, axis=0) for v in (data.x, data.c)]
    tl, tr = (np.repeat(v, data.n) for v in (data.tl, data.tr))
    rows = SurpyvalData(again[0], c=again[1], tl=tl, tr=tr)
    other = best_in_windows(Weibull, rows)
    assert other.level == pytest.approx(once.level, abs=1e-9)
    ratio = best_in_windows(Weibull, data, hr=2.5)
    assert ratio.level == pytest.approx(once.level, abs=1e-9)
    if once.params is not None:
        gamma, alpha, beta = once.params
        expected = [gamma, alpha * 2.5 ** (1 / beta), beta]
        assert ratio.params == pytest.approx(expected, rel=1e-6)


X = [12, 15, 17, 18, 19, 20, 21, 22, 23, 25]
TR = [20, 30, 32, 31, 34, 29, 35, 33, 37, 40]


def test_a_fit_is_shown_to_be_the_best_of_these():
    model = Weibull.fit(X, tr=TR, offset=True)
    check = model.maximum_check()
    assert check.status == "proven" and check.gap <= 1e-6
    assert "shape (beta) of 1 or more" in check.region
    assert "11h" in check.theorem
    # (these theorems are in Lean, and were read against the page)
    answer = repr(check).split("Answer")[1].split("\n")[0]
    assert answer.endswith(", proven")
    # The likelihood of shapes below 1 has no upper limit (Theorem 5)
    assert check.maximum_exists is False


def test_a_fit_that_is_beaten_is_told_by_what():
    model = Weibull.fit(X, tr=TR, offset=True)
    best = np.array([model.gamma, *model.params])
    other = Weibull.fit(X, tr=TR, offset=True)
    other.params = other.params * np.array([1.05, 1.0])
    found = best_in_windows(Weibull, other.surv_data)
    at = windowed_rows(other.surv_data)
    values = [other.gamma, *other.params]
    assert float(level_at(at, values).hi) < found.level - 1e-3
    assert found.params == pytest.approx(best, rel=1e-5)


def test_a_fit_that_ran_off_is_taken_to_the_best():
    """A search that ends on the first failure, or runs off, is taken to the
    best with a shape above 1 where there is one."""
    rng = np.random.default_rng(1800)
    taken = 0
    for _ in range(6):
        data = as_data(draw(rng, "r", 15))
        found = best_in_windows(Weibull, data)
        if found.params is None:
            continue
        model = Weibull._fit_from_surpyval_data(data, offset=True)
        level = float(
            level_at(windowed_rows(data), [model.gamma, *model.params]).mid
        )
        assert level == pytest.approx(found.level, abs=1e-6)
        taken += 1
    assert taken


def _with_a_filled_window(end):
    """Twelve failures watched from the start, and a unit that was seen only
    if it failed in the two years until ``end``, and did."""
    late = [5.1, 6.9, 8.4, 9.6, 11.3, 12.1, 13.8, 15.2, 16.9, 19.0, 22.4, 27.5]
    ages = [[end - 2, end], *([a, a] for a in late)]
    return late, dict(
        x=ages,
        c=[2] + [0] * 12,
        tl=[end - 2] + [-np.inf] * 12,
        tr=[end] + [np.inf] * 12,
    )


@pytest.mark.parametrize("end", [2.0, 4.0, 4.9])
def test_a_unit_that_fills_its_window_holds_the_offset_back(end):
    """Its chance is 1 under every law with an offset before the end of its
    window, and it has none under the others: of the likelihood only the limit
    on the offset is left. The best offset of the others alone is 4.52."""
    late, data = _with_a_filled_window(end)
    late = np.array(late)
    model = Weibull.fit(**data, offset=True)
    check = model.maximum_check()

    def level(p, until=end):
        # (by the definition; the filled window's row is a factor of 1)
        gamma, beta = until - np.exp(p[0]), 1 + np.exp(p[2])
        z = (late - gamma) / np.exp(p[1])
        with np.errstate(all="ignore"):
            density = np.log(beta) - p[1] + (beta - 1) * np.log(z) - z**beta
        return -np.sum(density)

    starts = [(a, b, c) for a in (-2, 1, 3) for b in (2, 3) for c in (-1, 1)]
    how = dict(method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-9))
    best = min(
        (minimize(level, s, **how) for s in starts), key=lambda r: r.fun
    )
    free = min(
        (minimize(level, s, args=(5.1,), **how) for s in starts),
        key=lambda r: r.fun,
    )
    assert model.gamma < end
    if end - np.exp(best.x[0]) > end - 1e-4:
        # the offset runs up to the end of that window: others are as near to
        # the best as one likes, and none is it
        assert check.status == "not known"
        assert "the end of the window of a unit" in check.why
        assert free.fun < best.fun - 1e-3
    else:
        assert check.status == "proven"
        assert model.neg_ll() == pytest.approx(best.fun, abs=1e-6)


def test_no_offset_past_a_filled_window_is_called_better():
    """The best for the rows that say something is past the first window,
    where its unit could not have been seen."""
    ages = [12, 13, 15, 16, 17, 19, 21, 24, 28]
    x = [[1, 3], *([a, a] for a in ages)]
    tl, tr = [1] + [10] * 9, [3] + [np.inf] * 9
    data = SurpyvalData(x, c=[2] + [0] * 9, tl=tl, tr=tr)
    found = best_in_windows(Weibull, data)
    assert not found.settled and "(3)" in found.why
    alone = best_in_windows(Weibull, SurpyvalData(ages, tl=10))
    assert alone.name == "Exponential"  # (from 12 on)
    assert best_in_windows(Weibull, data, until=2.0).settled is False
