"""A Weibull with an offset by least squares to units seen through windows
(``fitters.offset_squares_windows``, Theorems 43 to 48 of
``docs/proofs/other_measures.rst``): that the bounds hold at random laws of
random cells, that no search of its own is lower than a fit that is proven,
and what is said where there is no best one."""

import warnings

import mpmath as mp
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
    _offset_squares_cells as cells_of,
)
from surpyval.univariate.parametric.fitters import offset_squares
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
    ended = np.isfinite(end)
    till = np.where(ended, end, x)

    def off(q):
        gamma, alpha, beta = first - np.exp(q[0]), np.exp(q[1]), np.exp(q[2])
        with np.errstate(all="ignore"):
            to, since, last = (
                (np.maximum(v - gamma, 0.0) / alpha) ** beta
                for v in (x, np.maximum(start, gamma), till)
            )
            whole = np.where(ended, -np.expm1(-(last - since)), 1.0)
            F = -np.expm1(-(to - since)) / whole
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
def test_a_fit_is_settled_and_no_search_is_lower(kind):
    rng = np.random.default_rng([48, KINDS.index(kind)])
    said = []
    for _ in range(2):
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
            assert check.status == "none" and model.maximum_exists is False
            assert check.theorem == NAMED
            assert len(warned) == 1
            assert "No best least-squares fit" in str(warned[0].message)
            # the limit that is named is below every member that is met
            first = first_known(x, c)
            found = look.best_offset(sp.Weibull, seen, first)
            assert found.squares <= min(own, lowest) + 1e-10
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
        back = look._params(points, law)
        assert (back[0] >= 5.0) == (gamma >= 5.0)
        assert (back[0] >= 2.0) == (gamma >= 2.0)
        assert back == pytest.approx(at, rel=1e-9)


def test_simpler_laws_as_good_are_not_told_from():
    """Where the chances of a law that jumps at one age are as near as any,
    no cover ends, and that is said at once."""
    x = np.array([2.5, 3.0, 9.0, 9.5])
    none = np.full(4, np.inf)
    start = np.array([1.0, 1.0, 1.0, 2.0])
    seen = Seen(x, np.array([0.0, 0.0, 0.3, 0.3]), start, none)
    found = look.best_offset(sp.Weibull, seen, 9.0)
    assert found.exists is None and found.tied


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


def _a_cell(rng, piece):
    """A cell of the laws with an offset between two ages, as small or as far
    out as one of a cover can be, now and then at a side."""
    low, high = piece.low, piece.high

    def size(least, most):
        return float(np.exp(rng.uniform(least, most)))

    h = 0.0 if rng.random() < 0.2 else size(-14, 5)
    c = 0.0 if rng.random() < 0.2 else size(-12, 9)
    wide = size(-12, 9)
    if piece.kind == cells_of.SLOW:
        c, top = np.sort(rng.random(2) ** rng.choice([0.1, 1.0, 6.0]))
        top = 1.0 if rng.random() < 0.2 else top
        wide = top - c
    s = low + (high - low) * rng.random()
    s = s, min(s + (high - low) * size(-16, 0), high)
    if rng.random() < 0.3:
        s = high - (high - low) * size(-20, 0), high
    return np.array([h, h + size(-14, 5), c, c + wide, *s])


def _laws_of(rng, cell, count=40):
    """Laws of a cell, its corners among them."""
    low, high = cell[0::2], cell[1::2]
    ends = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
    # (half of them near one of the sides)
    near = rng.random((count, 3)) ** rng.choice([1, 8], (count, 1))
    parts = np.concatenate([near, ends])
    return np.minimum(low + (high - low) * parts, high)


def _exact(piece, law):
    """The sum of squares of a law in 50 digits: the cumulative hazard is
    ``{(1 - s u) / (1 - s v)}^(lambda / s)`` at the place ``u`` of an age, in
    that at ``v`` of the pivot."""
    points = piece.points
    h, c, s = (mp.mpf(float(each)) for each in law)
    lam = {cells_of.FAST: c + s, cells_of.SLOW: (1 - c) * s}.get(piece.kind, c)
    v = mp.mpf(float(points.u[points.k]))

    def e(u):
        u = float(u)
        if np.isinf(u) or s * u >= 1:
            return mp.mpf(0)
        return ((1 - s * mp.mpf(u)) / (1 - s * v)) ** (lam / s)

    def F(u, since, till, ended):
        D, C = (h * (e(b) - e(since)) / whole for b in (u, till))
        if u * s >= 1:
            return 0
        return -mp.expm1(-D) / (-mp.expm1(-C) if ended else 1)

    whole = 1 - e(points.since[points.k])
    each = zip(points.u, points.since, points.till, points.ended)
    off = [F(*one) - float(p) for one, p in zip(each, points.p)]
    return float(
        points.rest + mp.fsum(n * v**2 for n, v in zip(points.n, off))
    )


@np.errstate(all="ignore")
def test_the_chances_are_right_all_over_the_box():
    """In 50 digits, also where a hazard is too large or a share too small
    for a number."""
    rng = np.random.default_rng(46)
    checked = steep = 0
    with mp.workdps(50):
        while checked < 300:
            points = cells_of.places(*_random_points(rng))
            if points is None:
                continue
            pieces = [p for p in look._pieces(points) if p.low < p.high]
            piece = pieces[int(rng.integers(len(pieces)))]
            law = _laws_of(rng, _a_cell(rng, piece), 1)[0]
            # (not next to a side, where a last digit of s is a lot)
            by = np.r_[points.u, points.since, points.till]
            at_0 = law[0] == 0 or law[2] == 0
            at_0 |= piece.kind != cells_of.FAST and law[1] in (0, 1)
            if at_0 or np.any(np.abs(1 - law[2] * by) < 1e-7):
                continue
            value = look._squares(piece, law[None])[0]
            assert value == pytest.approx(_exact(piece, law), abs=1e-9)
            checked += 1
            steep += law[1] > 500
    assert steep > 20


@np.errstate(all="ignore")
def test_no_law_of_a_cell_is_below_its_bounds():
    """Theorems 44, 46 and 47: the bound by the corners and that by the
    parabola, also with the start that the offset comes to as a number of its
    own, and the range of each slope."""
    rng = np.random.default_rng(44)
    checked = free_ones = 0
    while checked < 400:
        seen, first = _random_points(rng)
        points = cells_of.places(seen, first)
        if points is None:
            continue
        pieces = [p for p in look._pieces(points) if p.low < p.high]
        piece = pieces[int(rng.integers(len(pieces)))]
        cell = _a_cell(rng, piece)
        laws = _laws_of(rng, cell)
        values = look._squares(piece, laws)
        chances = cells_of._Chances(piece, cell[None])
        assert chances.least[0] <= np.min(values) + 1e-11
        rows = [False]
        if piece.touches(cell[None])[0] and np.any(piece.lost):
            rows.append(True)
        for free in rows:
            chances = cells_of._Chances(piece, cell[None])
            found = cells_of._below(piece, chances, free)
            assert found.least[0] <= np.min(values) + 1e-11
            free_ones += free
            # (next to a shape of 0 the chance can jump)
            at_0 = piece.corners(cell[None])[1][0][0][0, 0] == 0
            for k in range(0 if at_0 else 3):
                # what the sum rises by, along a line of the cell
                ends = np.sort(
                    rng.uniform(*cell[2 * k : 2 * k + 2], (len(laws), 2)),
                    axis=1,
                )
                a, b = laws.copy(), laws.copy()
                a[:, k], b[:, k] = ends.T
                rise = look._squares(piece, b) - look._squares(piece, a)
                by = ends[:, 1] - ends[:, 0]
                low, high = found.slopes[0][0, k], found.slopes[1][0, k]
                slack = 1e-10 + 1e-9 * np.abs(rise)
                assert np.all(rise >= np.where(by > 0, low * by, 0) - slack)
                assert np.all(rise <= np.where(by > 0, high * by, 0) + slack)
        checked += 1
    assert free_ones > 20


@np.errstate(all="ignore")
def test_no_law_outside_the_box_is_lower():
    """Theorem 45."""
    rng = np.random.default_rng(45)
    checked = 0
    while checked < 60:
        seen, first = _random_points(rng)
        points = cells_of.places(seen, first)
        if points is None or points.u.size < 3:
            continue
        pieces = look._pieces(points)
        above = points.rest + 0.5 * rng.random() * look._if_level(pieces)
        box = look._box(points, above)
        if box is None:
            continue
        h, lam = box
        for piece in pieces:
            s = piece.low + (piece.high - piece.low) * rng.random(200)
            steep = lam * (1 + rng.exponential(0.3, 200))
            if piece.kind == cells_of.FAST:
                steep = steep - s
            if piece.kind != cells_of.SLOW:
                laws = np.column_stack([rng.exponential(1, 200), steep, s])
                assert np.min(look._squares(piece, laws)) >= above - 1e-12
            c = rng.random(200) * (1 if piece.kind == cells_of.SLOW else lam)
            sides = [h[0] * rng.random(200)] if h[0] > 0 else []
            if np.isfinite(h[-1]):
                sides.append(h[-1] * (1 + rng.exponential(1, 200)))
            for outside in sides:
                laws = np.column_stack([outside, c, s])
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
        assert points.u.size <= len(seen.x)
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


@pytest.mark.parametrize("back", [1.0, 1e-3, [50.0, 0.5]])
@pytest.mark.parametrize("least, next_", [(1e9, 0.001), (1e6, 0.01)])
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


def test_ages_that_span_many_powers_of_ten_end_in_time_and_say_why():
    """Thousands of rounds of a few cells count as work too."""
    x = [3e-15, 1.7e-13, 7.5e-10, 9.4e-9, 2.8e-8, 1.4e-6]
    x += [1.26e-4, 1.36e-4, 6.6e-3, 0.0552, 0.0571, 1.0]
    with estimates_only():
        model = sp.Weibull.fit(x, tl=1e-15, how="MSE", offset=True)
    found = squares_exist(model)
    assert found.exists is None and "before every one was settled" in found.why
