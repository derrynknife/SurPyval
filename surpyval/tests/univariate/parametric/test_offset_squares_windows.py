"""A Weibull with an offset by least squares to units seen through windows
(``fitters.offset_squares_windows``, Theorems 43 to 48 of
``docs/proofs/other_measures.rst``): that the bounds hold at random laws of
random cells, that no search of its own is lower than a fit that is proven,
and what is said where there is no best one."""

import warnings

import numpy as np
import pytest
from scipy.optimize import least_squares

import surpyval as sp
from surpyval.univariate._other_theorems import of_squares
from surpyval.univariate.parametric._other_measures import (
    check_squares,
    squares_exist,
)
from surpyval.univariate.parametric.fitters import (
    _offset_squares_again as again,
)
from surpyval.univariate.parametric.fitters import (
    _offset_squares_cells as cells_of,
)
from surpyval.univariate.parametric.fitters import mse, offset_squares
from surpyval.univariate.parametric.fitters import (
    offset_squares_windows as look,
)
from surpyval.univariate.parametric.fitters.squares_in_a_window import (
    Seen,
    seen_points,
)
from surpyval.utils import theorems
from surpyval.utils.no_maximum import estimates_only

#: What the answers rest on, as they name it: a theorem that somebody has read
NAMED = of_squares(sp.Weibull, windowed=True, offset=True)[1]

#: The kinds of data: one late entry for all, entries of their own, entries
#: just before the first failure, units that stop running before it, ties,
#: intervals with entries, ends of their own, one window for all, and two
#: groups of units, of which one is seen from a later age on
KINDS = [
    "one entry",
    "own entries",
    "just before",
    "running first",
    "ties",
    "intervals",
    "ends",
    "one window",
    "two groups",
]


def draw(rng, kind):
    """Ages, censoring, and the windows."""
    shape, n = np.exp(rng.uniform(-0.5, 1.5)), int(rng.integers(8, 20))
    x = 3 + 10 * rng.weibull(shape, 400)
    entry = 3 + 10 * rng.uniform(0.1, 0.5)
    tl = np.full(x.size, entry)
    if kind in ("own entries", "running first", "ends"):
        tl = 3 + 10 * rng.uniform(0, 1, x.size)
    elif kind == "just before":
        tl = entry + 5 * rng.uniform(0, 1, x.size) ** 2
    x, tl = x[x > tl][:n], tl[x > tl][:n]
    c, tr = np.zeros(x.size, dtype=int), np.full(x.size, np.inf)
    if kind == "just before":
        tl[np.argmin(x)] = np.min(x) - 1e-3
        tl = np.minimum(np.maximum(tl, np.min(tl)), x - 1e-3)
    elif kind == "running first":
        # (the ages at which units that are still running were last seen)
        at = np.min(tl) + (np.min(x) - np.min(tl)) * rng.uniform(0.2, 0.9, 2)
        x, tl = np.r_[x, at], np.r_[tl, np.min(tl), np.min(tl)]
        c, tr = np.r_[c, 1, 1], np.full(x.size, np.inf)
    elif kind == "ties":
        x, tl = np.ceil(x), np.floor(tl)
    elif kind == "intervals":
        wide = rng.random(x.size) < 0.4
        low = np.where(wide, np.maximum(np.floor(x), tl), x)
        x = np.column_stack([low, np.where(wide, low + 1.5, x)])
        c = np.where(wide, 2, 0)
    elif kind == "ends":
        tr = tl + 10 * rng.uniform(0.8, 2.5, x.size)
        x, tl, c, tr = (v[x < tr] for v in (x, tl, c, tr))
    elif kind == "one window":
        tr = np.full(x.size, np.max(x) + rng.uniform(0.1, 4))
    elif kind == "two groups":
        # (the first is seen until an age, the second from a later one on)
        until, since = entry + 4.0, entry + 5.0
        more = 3 + 10 * rng.weibull(shape, 2000)
        more = more[more > since][:n]
        c = np.r_[(x > until).astype(int), np.zeros(more.size, dtype=int)]
        x = np.r_[np.minimum(x, until), more]
        tl, tr = np.r_[tl, np.full(more.size, since)], np.full(x.size, np.inf)
    return x, c, tl, tr


def points_of(x, c, tl, tr):
    data = sp.SurpyvalData(x, c=c, tl=tl, tr=tr)
    split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    return seen_points(sp.Weibull, split, True)


def first_known(x, c):
    """The first age by which a unit is known to have failed."""
    x, c = np.asarray(x, dtype=float), np.asarray(c)
    ends = x if x.ndim == 1 else x[:, 1]
    return float(np.min(ends[c != 1]))


def squares(seen, gamma, alpha, beta):
    """By the definition."""

    def hazard(age):
        if age <= gamma:
            return 0.0
        return np.exp(beta * (np.log(age - gamma) - np.log(alpha)))

    total = 0.0
    for x, p, start, end in zip(*seen):
        if x <= gamma:
            total += p**2
            continue
        F = -np.expm1(hazard(start) - hazard(x))
        if np.isfinite(end):
            F = F / -np.expm1(hazard(start) - hazard(end))
        total += (F - p) ** 2
    return total


def search(seen, first, rng, starts=12):
    """The least sum of squares that a search of its own meets."""
    x, p, start, end = (np.asarray(v, dtype=float) for v in seen)
    ended, begun = np.isfinite(end), np.isfinite(start)
    # (by what is between the ages: two can be next to each other)
    since = x - np.where(begun, start, x)
    until = np.where(ended, end, x) - x

    def off(q):
        before, log_alpha, beta = np.exp(q[0]), q[1], np.exp(q[2])
        with np.errstate(all="ignore"):
            at = (x - first) + before
            from_ = np.where(begun, (start - first) + before, -1.0)
            H = np.exp(beta * (np.log(at) - log_alpha))
            more = np.exp(beta * np.log1p(until / at))
            part, whole = (
                np.where(
                    from_ > 0, -np.expm1(-beta * np.log1p(age / from_)), 1.0
                )
                for age in (since, since + until)
            )
            D, E = H * part, H * more * whole
            given = np.where(E < 1e-8, D / E, np.expm1(-D) / np.expm1(-E))
            F = np.where(ended, given, -np.expm1(-D))
            F = np.where(at > 0, F, 0.0)
        return np.where(np.isfinite(F), F - p, 1.0)

    wide, lowest = np.log(np.max(x) - first), np.inf
    limits = ([-25.0, -20.0, -5.0], [12.0, 20.0, 9.0])
    for _ in range(starts):
        at = [wide + rng.normal(0, 2), wide + rng.normal(0, 1)]
        at.append(rng.normal(0.4, 0.8))
        found = least_squares(off, at, bounds=limits, x_scale="jac")
        lowest = min(lowest, float(np.sum(found.fun**2)))
    return lowest


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_is_settled_and_no_search_is_lower(kind, monkeypatch):
    rng = np.random.default_rng([48, KINDS.index(kind)])
    said, looked, plain = [], [], look.best_offset

    def kept(*given, **work):
        looked.append(plain(*given, **work))
        return looked[-1]

    monkeypatch.setattr(look, "best_offset", kept)
    for _ in range(2):
        looked.clear()
        x, c, tl, tr = draw(rng, kind)
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            model = sp.Weibull.fit(
                x, c=c, tl=tl, tr=tr, how="MSE", offset=True
            )
        check = model.maximum_check()
        said.append(check.status)
        seen = points_of(x, c, tl, tr)
        own = squares(seen, model.gamma, *model.params)
        lowest = search(seen, first_known(x, c), rng)
        if check.status == "proven":
            assert not warned and model.maximum_exists is True
            assert 0 <= check.gap <= 1e-5
            assert own <= lowest + check.gap + 1e-10
            assert check.theorem == NAMED
        else:
            assert check.status == "none" and not check.maximum_exists
            assert check.theorem == NAMED
            assert len(warned) == 1
            assert "No best least-squares fit" in str(warned[0].message)
            # the limit that is named is below every member that is met
            assert looked[0].squares <= min(own, lowest) + 1e-10
    assert "proven" in said


def test_an_offset_that_falls_without_bound_is_named():
    """The farther the offset, the better the best Weibull with it."""
    x, tl = np.array([1, 7, 10, 12, 13, 14, 14.5, 15]), 0.5
    with pytest.warns(UserWarning, match="gamma falls without bound and it"):
        model = sp.Weibull.fit(x, tl=tl, how="MSE", offset=True)
    check = model.maximum_check()
    assert check.status == "none" and check.theorem == NAMED
    assert "gamma falls without bound and it is a Gumbel" in check.why
    seen = points_of(x, np.zeros(x.size, int), tl, np.inf)
    levels = []
    for gamma in (-30.0, -300.0, -3000.0):
        held = sp.Weibull.fit(
            x, tl=tl, how="MSE", offset=True, fixed={"gamma": gamma}
        )
        levels.append(squares(seen, gamma, *held.params))
    assert levels == sorted(levels, reverse=True)
    limit = look.best_offset(sp.Weibull, seen, 1.0).squares
    assert 0 < levels[-1] - limit < 1e-4


def test_an_offset_that_closes_on_the_first_failure_is_named():
    """The chance that is plotted at the first failure is small there and the
    next ones are well above it, for units of which two entered late."""
    x = np.array([6.7, 11.7, 12.7, 16.8, 22.2])
    p = np.array([0.01, 0.315, 0.5, 0.685, 0.87])
    start = np.array([2.0, 2.0, 2.0, 8.0, 8.0])
    seen = Seen(x, p, start, np.full(5, np.inf))
    found = look.best_offset(sp.Weibull, seen, 6.7)
    assert (found.exists, found.side) == (False, offset_squares.NEAR)
    assert found.params is None
    levels = []
    for away in (1e-1, 1e-2, 1e-4):

        def off(q):
            whole = ((x - 6.7 + away) / np.exp(q[0])) ** np.exp(q[1])
            since = np.maximum(start - 6.7 + away, 0.0) / np.exp(q[0])
            return -np.expm1(since ** np.exp(q[1]) - whole) - p

        best = least_squares(off, [2.0, 0.4], xtol=1e-14, ftol=1e-14)
        levels.append(float(np.sum(best.fun**2)))
        own = squares(seen, 6.7 - away, *np.exp(best.x))
        assert own == pytest.approx(levels[-1], abs=1e-12)
    assert levels == sorted(levels, reverse=True)
    assert 0 < levels[-1] - found.squares < 1e-4


def test_the_best_offset_can_be_the_start_of_a_window():
    """The sum has a corner there, with a shape below 1: it rises on both
    sides of it as a power of how far the offset is from it."""
    x = np.array([6.0, 7.0, 9.0, 12.0, 15.0, 20.0])
    start = np.array([2.0, 5.0, 5.0, 5.0, 2.0, 5.0])
    F = -np.expm1(
        np.maximum(start - 5.0, 0.0) ** 0.5 / 2 - np.sqrt(x - 5.0) / 2
    )
    none = np.full(6, np.inf)
    seen = Seen(x, F + 0.01 * np.array([1, -1, 1, -1, 1, -1]), start, none)
    found = look.best_offset(sp.Weibull, seen, 6.0)
    assert found.exists is True
    lowest = search(seen, 6.0, np.random.default_rng(3), starts=30)
    assert found.squares <= lowest + found.short_by + 1e-10
    # (each start of its own held too: the offset goes to no better one)
    for gamma in (2.0, 5.0, np.nextafter(5.0, 0), np.nextafter(5.0, 9)):
        own = squares(seen, gamma, found.params[1], found.params[2])
        assert own >= found.squares - found.short_by


def test_an_offset_beside_a_start_stays_on_its_side():
    """A member and the place of it in the box are one law, also with the
    offset at a start or at the number next to it."""
    seen = Seen(
        np.array([6.0, 9.0, 12.0, 15.0]),
        np.array([0.1, 0.4, 0.6, 0.9]),
        np.array([2.0, 5.0, 5.0, 2.0]),
        np.full(4, np.inf),
    )
    points = look.places(seen, 6.0)
    pieces = look._pieces(points)
    for gamma in (1.0, 2.0, 5.0, np.nextafter(5, 0), np.nextafter(5, 9), 5.5):
        at = [gamma, 7.0, 0.6]
        law = look._law_of(points, pieces, at)
        own = squares(seen, *at)
        assert law.squares == pytest.approx(own, rel=1e-9)
        back = look._in_numbers(pieces, law)
        assert (back[0] >= 5.0) == (gamma >= 5.0)
        assert (back[0] >= 2.0) == (gamma >= 2.0)
        assert back == pytest.approx(at, rel=1e-9)
        # (an age is given back as it is)
        assert back[0] == gamma or gamma not in (2.0, 5.0)


def _true_squares(seen, gamma, alpha, beta):
    """The sum of squares of a Weibull in 50 digits, from the definition."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(50):
        g, al, be = (mp.mpf(float(v)) for v in (gamma, alpha, beta))

        def H(age):
            after = mp.mpf(float(age)) - g
            return (after / al) ** be if after > 0 else mp.mpf(0)

        out = mp.mpf(0)
        for x, p, a, b in zip(*seen):
            begun = H(a) if np.isfinite(a) else mp.mpf(0)
            F = -mp.expm1(begun - H(x))
            if np.isfinite(b):
                F = F / -mp.expm1(begun - H(b))
            out += (F - mp.mpf(float(p))) ** 2
        return float(out)


#: Late entries just before an age; and a best offset that is the start of the
#: windows, next to the first failure. The law that somebody else found, and
#: what was said before of each: no best one, or a best one four times as far
BESIDE = [
    (
        [2.2, 2.3, 2.35, 2.4, 2.45, 2.5, 8, 30],
        [0.5] * 6 + [7.999999999999999] * 2,
        (-2.086, 4.4915, 40.273),
    ),
    (
        [2.185, 2.2669, 2.311, 2.3538, 2.3806, 2.4201, 2.4555, 2.5081]
        + [8.3, 10000],
        [0.5] * 8 + [8.299999999999956] * 2,
        (-0.13883, 2.53694, 24.13),
    ),
    ([1e-12, 1e-3, 0.1, 1, 10], 0, (0.0, 0.188802, 0.15248)),
]


@pytest.mark.parametrize("x, tl, law", BESIDE)
def test_ages_next_to_each_other_keep_how_far_they_are_apart(x, tl, law):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, tl=tl, how="MSE", offset=True)
    data = np.array(x, dtype=float), np.zeros(len(x), int)
    seen = points_of(*data, np.broadcast_to(tl, len(x)), np.inf)
    true = _true_squares(seen, model.gamma, *model.params)
    # (what the model says of itself is so)
    assert model.res.fun == pytest.approx(true, rel=1e-9)
    check = model.maximum_check()
    assert check.status == "proven" and check.gap < 1e-5 * true
    assert true <= _true_squares(seen, *law) + check.gap


def test_the_best_offset_is_given_back_as_the_start_that_it_is():
    """A number after it has a sum 23 gaps higher, where a shape is small."""
    model = sp.Weibull.fit(BESIDE[2][0], tl=0, how="MSE", offset=True)
    assert model.gamma == 0.0


@pytest.mark.parametrize("seed", range(6))
def test_no_search_is_lower_with_ages_next_to_each_other(seed):
    """Entries from the last digit of a number to a billionth of the ages
    before a failure, and ends as near after one."""
    rng = np.random.default_rng([49, seed])
    n = int(rng.integers(4, 9))
    x = np.round(3 + 10 * rng.weibull(rng.uniform(0.5, 4), n), 3)
    x = np.sort(np.r_[x, np.max(x) + 1 + 9 * rng.random(3)])
    near = 10 * 10 ** rng.uniform(-16, -9, 2)
    tl = np.where(x < x[n], 2.0, x[n] - max(near[0], np.spacing(x[n])))
    if seed % 2:
        # (the first failure just after its own entry)
        tl[:n] = x[0] - max(near[1], np.spacing(x[0]))
    else:
        # (or two starts that are next to each other)
        tl[:n:2] = np.nextafter(2.0, 3.0)
    seen = points_of(x, np.zeros(x.size, int), tl, np.inf)
    found = look.best_offset(sp.Weibull, seen, float(x[0]))
    assert found.exists is not None or found.tied
    least = search(seen, float(x[0]), rng)
    short_by = found.short_by or 0.0
    assert least >= found.squares - short_by - 1e-12
    if found.exists:
        true = _true_squares(seen, *found.params)
        assert found.squares == pytest.approx(true, rel=1e-9, abs=1e-13)


def test_a_sum_that_is_another_the_second_time_is_no_proof(monkeypatch):
    """Nothing is said of a best one where the two ways to work its sum out
    do not agree, and the reason is that."""
    plain = look.squares_of_law
    monkeypatch.setattr(
        look, "squares_of_law", lambda *law: plain(*law) * (1 + 1e-5)
    )
    model = sp.Weibull.fit(X, tl=1, how="MSE", offset=True)
    check = model.maximum_check()
    assert check.status == "not known" and "a second time" in check.why


def test_no_limit_is_named_that_the_fit_is_below(monkeypatch):
    x, tl = [3, 5, 6, 8, 9, 13, 21], 1
    seen = points_of(np.array(x, float), np.zeros(7, int), tl, np.inf)
    best = look.best_offset(sp.Weibull, seen, 3.0)
    limit = offset_squares.Look(False, 2 * best.squares, None, 1e-9, "far")
    monkeypatch.setattr(mse, "_over_every_offset", lambda *_: limit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(x, tl=tl, how="MSE", offset=True)
    assert model.maximum_check().status != "none"
    # and not by the look itself, of a fit in hand that is below it
    monkeypatch.setattr(look, "_by_pivots", lambda *_: limit)
    found = look.best_offset(sp.Weibull, seen, 3.0, best.params)
    assert found.exists is None and found.unsure


def test_a_level_law_can_have_units_that_came_later_and_an_end():
    """With a shape of 0 the chance of those rises as the log of the age from
    the offset, and not as the offset that is the next age has it."""
    start, end = np.array([5.0, 5.0]), np.array([11.0, 11.0])
    x = np.array([6.0, 8.0])
    given = np.log((x - 1) / (start - 1)) / np.log((end - 1) / (start - 1))
    none = np.full(2, np.inf)
    seen = Seen(
        np.r_[4.0, 9.0, x],
        np.r_[0.3, 0.3, given],
        np.r_[-none, start],
        np.r_[none, end],
    )
    pieces = look._pieces(look.places(seen, 4.0))
    with np.errstate(all="ignore"):
        assert look._if_level(pieces) < 1e-6


def test_simpler_laws_as_good_are_not_told_from():
    """Where the chances of a law that jumps at one age are as near as any,
    no cover ends, and that is said at once."""
    x = np.array([2.5, 3.0, 9.0, 9.5])
    none = np.full(4, np.inf)
    start = np.array([1.0, 1.0, 1.0, 2.0])
    seen = Seen(x, np.array([0.0, 0.0, 0.3, 0.3]), start, none)
    found = look.best_offset(sp.Weibull, seen, 9.0)
    assert found.exists is None and found.tied


def test_a_member_without_numbers_is_as_near_as_a_simpler_law(monkeypatch):
    """A search can end at a member next to such a law whose ``alpha`` is past
    the largest number: where it ends goes by the processor, and the law is as
    near either way."""
    x = np.array([2.5, 3.0, 9.0, 9.5])
    none = np.full(4, np.inf)
    start = np.array([1.0, 1.0, 1.0, 2.0])
    seen = Seen(x, np.array([0.0, 0.0, 0.3, 0.3]), start, none)
    points = look.places(seen, 9.0)
    met = []

    def member(points, pieces, starts):
        # (a share of 0.3 fails at the offset, of the units seen from 1)
        last = max(one.number for one in pieces if one.far > 0)
        met.append(look._at(pieces, last, -np.log(0.7), 4e-25, 1.0))
        return met[-1]

    monkeypatch.setattr(look, "_lowest_met", member)
    with np.errstate(all="ignore"):
        found = look.look(points)
        assert met[0].side == ""
        assert np.isinf(look._in_numbers(look._pieces(points), met[0])[1])
        assert found.params is None and found.exists is None and found.tied
        # (with no work to do it is the lowest that was met, and no more)
        assert not look.look(points, most=0).tied


def _random_points(rng):
    """Points through windows of their own, some of them one window."""
    n = int(rng.integers(4, 10))
    x = np.sort(rng.uniform(4, 14, n))
    p = np.sort(rng.uniform(0, 1, n))
    start = x - rng.exponential(3, n) - 1e-3
    start = np.where(rng.random(n) < 0.4, 2.0, np.round(start, 1))
    start = np.where(rng.random(n) < 0.2, -np.inf, np.minimum(start, x - 0.1))
    end = np.where(rng.random(n) < 0.4, x + rng.exponential(3, n), np.inf)
    first = float(x[int(rng.integers(0, 2))])
    return Seen(x, p, start, end), first


def _next_to_each_other(rng, seen):
    """The same with some starts and ends next to an age, and a start next to
    another: by from the last digit of a number to a billionth of them all."""
    x, p, start, end = (v.copy() for v in seen)

    def beside(age, side):
        off = 10.0 * 10 ** rng.uniform(-17, -8)
        if rng.random() < 0.3:
            return np.nextafter(age, side * np.inf)
        return age + side * off

    for i in range(x.size):
        if rng.random() < 0.4:
            # (of all those that were seen from then on)
            start[start == start[i]] = beside(x[i], -1)
        if rng.random() < 0.3:
            end[i] = beside(x[i], 1)
    i, j = rng.integers(x.size, size=2)
    if np.isfinite(start[j]):
        start[i] = beside(start[j], rng.choice([-1, 1]))
    return Seen(
        *(x, p, np.where(start < x, start, -np.inf)),
        np.where(end > x, end, np.inf),
    )


def _a_piece(rng):
    """One of the pieces that the laws of some points are in."""
    while True:
        seen, first = _random_points(rng)
        if rng.random() < 0.6:
            seen = _next_to_each_other(rng, seen)
        points = cells_of.places(seen, first)
        if points is not None:
            pieces = [p for p in look._pieces(points) if p.far > 0]
            return pieces[int(rng.integers(len(pieces)))]


def _a_cell(rng, piece):
    """A cell of the laws with an offset between two ages, as small or as far
    out as one of a cover can be, now and then at a side."""

    def size(least, most):
        return float(np.exp(rng.uniform(least, most)))

    h = 0.0 if rng.random() < 0.2 else size(-14, 5)
    c = 0.0 if rng.random() < 0.2 else size(-12, 9)
    wide = size(-12, 9)
    if piece.kind == cells_of.SLOW:
        c, top = np.sort(rng.random(2) ** rng.choice([0.1, 1.0, 6.0]))
        top = 1.0 if rng.random() < 0.2 else top
        wide = top - c
    # (how far the offset is from the age that it comes to)
    whole = piece.far if np.isfinite(piece.far) else piece.unit
    near, far = np.sort([min(whole * size(-30, 1), piece.far) for _ in "ab"])
    near = 0.0 if rng.random() < 0.4 else near
    far = piece.far if rng.random() < 0.2 else far
    return np.array([h, h + size(-14, 5), c, c + wide, far, near])


def _laws_of(rng, piece, cell, count=40):
    """Laws of a cell, its corners among them, but for those at which a start
    that the offset has passed can make the chance jump (a shape of 0)."""
    low, high = cell[0::2], cell[1::2]
    ends = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
    # (half of them near one of the sides)
    near = rng.random((count, 3)) ** rng.choice([1, 8], (count, 1))
    parts = np.concatenate([near, ends])
    laws = np.empty_like(parts)
    laws[:, :2] = low[:2] + (high[:2] - low[:2]) * parts[:, :2]
    laws[:, :2] = np.minimum(laws[:, :2], high[:2])
    far = min(cell[4], 100.0) + 0.0
    some = np.clip(cell[5] + (far - cell[5]) * parts[:, 2], cell[5], cell[4])
    some = np.where(parts[:, 2] == 1, cell[4], some)
    laws[:, 2] = np.where(parts[:, 2] == 0, cell[5], some)
    jumps = np.any(piece.passed) | np.any(piece.lost) & (laws[:, 2] == 0)
    lam = np.array([look._Law(0.0, piece, law).lam for law in laws])
    return laws[~(jumps & (lam == 0))]


def _exact(piece, law):
    """The sum of squares of a law in 50 digits, from the ages as they are."""
    mp = pytest.importorskip("mpmath")
    points = piece.points
    h, c, d = (mp.mpf(float(each)) for each in law)
    stop, last, wide = map(mp.mpf, (piece.stop, points.last, points.wide))
    far = law[2] == np.inf
    off = stop - mp.mpf(piece.before) if law[2] == piece.far else d * wide
    s = mp.mpf(0) if far else wide / (last - stop + off)
    lam = {cells_of.FAST: c + s, cells_of.SLOW: (1 - c) * s}.get(piece.kind, c)
    v, a = points.x[points.k], points.start[points.k]

    def after(age):
        return mp.mpf(float(age)) - stop + off

    def e(age):
        if np.isneginf(age) or not far and after(age) <= 0:
            return mp.mpf(0)
        if far:
            return mp.exp(lam * (mp.mpf(float(age)) - mp.mpf(float(v))) / wide)
        return (after(age) / after(v)) ** (lam / s)

    def way(age, start):
        if far:
            return (mp.mpf(float(age)) - mp.mpf(float(start))) / wide
        return mp.log(after(age) / after(start)) / s

    def share(age, start):
        if lam == 0:
            own = np.isfinite(start) and (far or after(start) > 0)
            return way(age, start) / way(v, a) if own else mp.inf
        return (e(age) - e(start)) / (1 - e(a))

    def F(x, start, end, ended):
        if e(x) == 0:
            return 0
        D, C = share(x, start), share(end, start) if ended else None
        if h == 0:
            return D / C if ended else 0
        if D == mp.inf:
            return 1
        return -mp.expm1(-h * D) / (-mp.expm1(-h * C) if ended else 1)

    each = zip(points.x, points.start, points.end, points.ended)
    off_ = [F(*one) - mp.mpf(float(p)) for one, p in zip(each, points.p)]
    return mp.mpf(points.rest) + mp.fsum(
        mp.mpf(float(n)) * v**2 for n, v in zip(points.n, off_)
    )


@np.errstate(all="ignore")
def test_the_chances_are_right_all_over_the_box():
    """In 50 digits, also where a hazard is too large or a share too small for
    a number, and with an offset or a start beside an age."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(46)
    checked = steep = near = 0
    with mp.workdps(50):
        while checked < 500:
            piece = _a_piece(rng)
            laws = _laws_of(rng, piece, _a_cell(rng, piece), 1)
            for law in laws[:2]:
                value = look._squares(piece, law[None])[0]
                true = float(_exact(piece, law))
                assert value == pytest.approx(true, rel=1e-11, abs=1e-11)
                found = look._Law(value, piece, law)
                if not np.isnan(again.squares_of_law(piece.points, found)):
                    other = again.squares_of_law(piece.points, found)
                    assert other == pytest.approx(true, rel=1e-13, abs=1e-30)
                checked += 1
                steep += law[1] > 500
                near += law[2] < 1e-9
    assert steep > 20 and near > 20


@np.errstate(all="ignore")
def test_no_law_of_a_cell_is_below_its_bounds():
    """Theorems 44, 46 and 47: the bound by the corners and that by the
    parabola, also with the start that the offset comes to as a number of its
    own, and which way the sum goes. In 50 digits, and with no allowance."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng(44)
    checked = free_ones = signs = 0
    with mp.workdps(50):
        while checked < 250:
            piece = _a_piece(rng)
            cell = _a_cell(rng, piece)
            laws = _laws_of(rng, piece, cell, 4)
            if not len(laws):
                continue
            least = min(_exact(piece, law) for law in laws)
            assert cells_of._Chances(piece, cell[None]).least[0] <= least
            rows = [False]
            if piece.touches(cell[None])[0] and np.any(piece.lost):
                rows.append(True)
            for free in rows:
                chances = cells_of._Chances(piece, cell[None])
                found = cells_of._below(piece, chances, free)
                assert found.least[0] <= least
                free_ones += free
                # (next to a shape of 0 the chance can jump)
                if piece.corners(cell[None])[1][0][0][0, 0] == 0:
                    continue
                for k in range(3):
                    up = found.slopes[0][0, k] > 0
                    down = found.slopes[1][0, k] < 0
                    ends = cell[2 * k : 2 * k + 2]
                    if not (up or down) or ends[0] == ends[1]:
                        continue
                    a, b = laws[rng.integers(len(laws), size=2)]
                    a = a.copy()
                    b = a.copy()
                    a[k], b[k] = ends
                    if k == 2 and rng.random() < 0.5:
                        b[k] = piece.halfway(ends[:1], ends[1:])[0]
                    rise = _exact(piece, b) - _exact(piece, a)
                    assert rise >= 0 if up else rise <= 0
                    signs += 1
            checked += 1
    assert free_ones > 20 and signs > 100


#: Ages, chances, starts and ends; the first failure, which of the stretches of
#: the offset, and a law there whose hazards are next to the smallest or to the
#: largest number. The ratio of two of them had lost its digits, or was 0 as
#: one was infinite, and so was what a chance was said to be between
AT_THE_ENDS = {
    "small": (
        [7771.351799472123, 1385105.483515599, 35300666.39065401]
        + [35300666.39065402],
        [0.06, 0.07, 0.67, 0.74],
        [-np.inf] + [-32044283.04047555] * 3,
        [7771.351799479355, 1385105.4835534876, 35300666.39065786]
        + [72184668.68778215],
        *(7771.351799472123, 1),
        [3.4791574029418447e-06, 471.5109042998378, 0.1521640443001434],
    ),
    "large": (
        [10000001.96726427, 10000002.685490191, 10000002.685490208]
        + [10005403.025764616, 10007993.91649399],
        [0.02, 0.09, 0.36, 0.37, 0.78],
        [-np.inf, 10000001.967241637, 10000001.967241637]
        + [10005403.025764614] * 2,
        [np.inf, np.inf, 10000031.523374092, 10005403.025808144, np.inf],
        *(10000002.685490191, 2),
        [0.0, 33.497377057630324, 2.228362190360029e-10],
    ),
}


@pytest.mark.parametrize("name", AT_THE_ENDS)
def test_a_hazard_at_the_ends_of_the_numbers_is_no_bound(name):
    mp = pytest.importorskip("mpmath")
    *rows, first, number, law = AT_THE_ENDS[name]
    points = cells_of.places(Seen(*(np.array(v) for v in rows)), first)
    points = points._replace(k=2) if name == "large" else points
    piece = [p for p in look._pieces(points) if p.number == number][-1]
    law = np.array(law)
    with np.errstate(all="ignore"), mp.workdps(50):
        value = look._squares(piece, law[None])[0]
        assert value == pytest.approx(float(_exact(piece, law)), rel=1e-10)


@np.errstate(all="ignore")
def test_no_law_outside_the_box_is_lower():
    """Theorem 45."""
    rng = np.random.default_rng(45)
    checked = 0
    while checked < 60:
        seen, first = _random_points(rng)
        points = cells_of.places(seen, first)
        if points is None or points.x.size < 3:
            continue
        pieces = look._pieces(points)
        above = points.rest + 0.5 * rng.random() * look._if_level(pieces)
        box = look._box(points, above)
        if box is None:
            continue
        h, lam = box
        for piece in pieces:
            d = look._at_parts(piece, rng.random(200))
            s = piece.s(d)
            steep = lam * (1 + rng.exponential(0.3, 200))
            if piece.kind == cells_of.FAST:
                steep = steep - s
            if piece.kind != cells_of.SLOW:
                laws = np.column_stack([rng.exponential(1, 200), steep, d])
                assert np.min(look._squares(piece, laws)) >= above - 1e-12
            c = rng.random(200) * (1 if piece.kind == cells_of.SLOW else lam)
            sides = [h[0] * rng.random(200)] if h[0] > 0 else []
            if np.isfinite(h[-1]):
                sides.append(h[-1] * (1 + rng.exponential(1, 200)))
            for outside in sides:
                laws = np.column_stack([outside, c, d])
                assert np.min(look._squares(piece, laws)) >= above - 1e-12
        checked += 1


def test_points_of_one_age_and_window_are_taken_together():
    rng = np.random.default_rng(43)
    for _ in range(60):
        seen, first = _random_points(rng)
        twice = Seen(*(np.repeat(v, 2) for v in seen))
        twice = twice._replace(p=np.sort(rng.random(twice.p.size)))
        points = cells_of.places(twice, first)
        if points is None:
            continue
        at = [first - np.exp(rng.normal(0, 1.5)), *np.exp(rng.normal(1, 1, 2))]
        law = look._law_of(points, look._pieces(points), at)
        if law is None or not np.isfinite(law.squares):
            continue
        own = squares(twice, *at)
        assert points.x.size <= len(seen.x)
        assert law.squares == pytest.approx(own, abs=1e-9)
        again = look.squares_at(sp.Weibull, twice, at)
        assert again == pytest.approx(own, abs=1e-12)


X = [3, 5, 6, 8, 9, 13, 21]


def test_a_worse_answer_is_told_by_what():
    model = sp.Weibull.fit(X, tl=1.0, how="MSE", offset=True)
    best = np.array([model.gamma, *model.params])
    model.__dict__.pop("_proof", None)
    assert model.maximum_check().status == "proven"
    model.params = model.params * np.array([1.05, 1.0])
    check = check_squares(model)
    assert check.status == "beaten"
    assert np.asarray(check.params) == pytest.approx(best, rel=1e-4)


def test_a_late_entry_before_any_law_starts_changes_nothing():
    """With an entry at which no unit has failed by the best law the fit is
    that of units seen from the start."""
    x = [8, 10, 11, 12, 14, 19, 31]
    plain = sp.Weibull.fit(x, how="MSE", offset=True)
    assert plain.gamma > 1
    late = sp.Weibull.fit(x, tl=1.0, how="MSE", offset=True)
    assert late.gamma == pytest.approx(plain.gamma, rel=1e-5)
    assert late.params == pytest.approx(plain.params, rel=1e-5)


def test_a_bootstrap_only_searches(monkeypatch):
    model = sp.Weibull.fit(X, tl=1.0, how="MSE", offset=True)

    def never(*_):
        raise AssertionError("asked in a refit")

    monkeypatch.setattr(look._Cover, "holds", never)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.cb(8.0, method="bootstrap", n_boot=5, random_state=1)
    assert 0 <= low <= high <= 1


def test_a_theorem_is_named_once_all_that_it_rests_on_is_read(monkeypatch):
    """Theorem 48 rests on 43 to 47."""
    page = "proofs/other_measures: Theorem"
    all_ = {f"{page} {number}" for number in range(43, 49)}
    for read, by in ((all_, f"{page} 48"), (all_ - {f"{page} 45"}, "")):
        monkeypatch.setattr(theorems, "READ", frozenset(read))
        assert of_squares(sp.Weibull, True, offset=True) == (by, by)


def test_what_is_not_looked_for():
    given = dict(tl=1.0, how="MSE", offset=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = sp.Weibull.fit(X, fixed={"beta": 1.5}, **given)
        other = sp.LogNormal.fit(X, **given)
    for model in (held, other):
        assert model.maximum_check().status == "not known"
    seen = points_of(X, np.zeros(7, int), 1.0, np.inf)
    assert look.best_offset(sp.LogNormal, seen, 3.0) is None
    # (no age is after the first)
    one = Seen(*(np.array([v, v]) for v in (3.0, 0.5, 1.0, np.inf)))
    assert look.best_offset(sp.Weibull, one, 3.0) is None


@pytest.mark.parametrize(
    "least, next_, back",
    [(1e9, 0.001, 1e-3), (1e9, 0.001, [50.0, 0.5]), (1e6, 0.01, 1.0)],
)
def test_the_gap_is_that_of_the_numbers_given_back(least, next_, back):
    """The best offset is nearer to the first failure than a number can tell:
    the gap that is stated has in it what the sum at the nearest one is above
    the best, or nothing is said."""
    away = np.array([0.0, next_, 0.1, 1.0, 10.0, 100.0])
    n = np.array([1, 500, 500, 500, 500, 500])
    tl = least - np.resize(np.atleast_1d(back), 6)
    data = sp.SurpyvalData(least + away, n=n, tl=tl)
    split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    seen = seen_points(sp.Weibull, split, True)
    found = look.best_offset(sp.Weibull, seen, least)
    own = look.squares_at(sp.Weibull, seen, found.params)
    assert found.squares == own
    # (the same laws with the ages from the first failure on, where an offset
    # just before 0 has all its digits)
    from_0 = Seen(seen.x - least, seen.p, seen.start - least, seen.end)
    free = look.best_offset(sp.Weibull, from_0, 0.0)
    assert own > free.squares
    if found.exists:
        assert own - free.squares <= found.short_by
    else:
        assert found.exists is None


def test_a_cell_next_to_what_is_asked_is_cut_across_its_wide_sides():
    """One half of it across ``h`` is always settled there, and what is left
    was cut that way without end."""
    given = dict(c=[0, 0, 1, 0, 1], tl=[1, 1.75, 2.25, 3, 3.75])
    model = sp.Weibull.fit([4, 7, 9, 12, 15], how="MSE", offset=True, **given)
    assert model.maximum_check().status == "proven"


def test_a_poor_start_is_not_taken_for_a_tie():
    """A Weibull meets these three failures, and a law with a shape of 0 was
    nearer than the best that was met from the first few laws."""
    x, tl = [1183989998.0, 1163226957.0, 2112596086.0], 846818304.0
    found = look.best_offset(
        sp.Weibull, points_of(x, np.zeros(3, int), tl, np.inf), min(x)
    )
    assert found.exists and found.squares < 1e-12 and not found.tied


def test_a_steep_law_is_looked_for_where_a_step_is_nearer():
    """Here an entry 5e-9 before the last age asks for a hazard that is large
    there. What was met first had a sum of 0.434, that of a step is 0.387, and
    it was said that the two are not told apart."""
    x = np.array([4.475, 12.8813, 17.2297, 20.7784, 86.0471, 91.131471148541])
    tl = np.r_[np.full(5, 4.1824), 91.13147114304833]
    seen = points_of(x, np.zeros(6, int), tl, np.inf)
    found = look.best_offset(sp.Weibull, seen, 4.475)
    assert found.exists is False and found.side == "far"
    assert found.squares < 0.095


def test_work_that_runs_out_is_said_to_be_why(monkeypatch):
    """Thousands of rounds of a few cells count as work too, as where the ages
    span many powers of ten."""
    monkeypatch.setattr(look, "IN_A_FIT", 200_000)
    x = [3e-15, 1.7e-13, 7.5e-10, 9.4e-9, 2.8e-8, 1.4e-6]
    x += [1.26e-4, 1.36e-4, 6.6e-3, 0.0552, 0.0571, 1.0]
    with estimates_only():
        model = sp.Weibull.fit(x, tl=1e-15, how="MSE", offset=True)
    found = squares_exist(model)
    assert found.exists is None and "before every one was settled" in found.why
