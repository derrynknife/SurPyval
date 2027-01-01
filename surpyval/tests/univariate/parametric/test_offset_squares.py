"""A Weibull with an offset by least squares (``fitters.offset_squares``,
Theorems 40 to 42 of ``docs/proofs/other_measures.rst``): that the bounds
hold at random laws of random cells, that no search of its own is lower than a
fit that is proven, and what is said where there is no best one."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric._other_measures import (
    check_squares,
    squares_exist,
)
from surpyval.univariate.parametric.fitters import offset_squares as look
from surpyval.univariate.parametric.fitters.mse import plotted_points

#: The kinds of data: failures at known ages, units still running, ties,
#: units found failed by an age, and intervals
KINDS = ["complete", "running", "ties", "found failed", "intervals"]


def draw(rng, kind):
    n = int(rng.integers(5, 26))
    shape = np.exp(rng.uniform(-0.7, 1.8))
    x = rng.choice([0, 5, 100]) + 10 * rng.weibull(shape, n)
    c = np.zeros(n, dtype=int)
    if kind == "running":
        c = (rng.random(n) < 0.3).astype(int)
    elif kind == "ties":
        x = np.ceil(x)
    elif kind == "found failed":
        c = np.where(rng.random(n) < 0.2, -1, 0)
    elif kind == "intervals":
        wide = rng.random(n) < 0.5
        low = np.where(wide, np.floor(x / 2) * 2, x)
        high = np.where(wide, low + 2, x)
        return np.column_stack([low, high]), np.where(wide, 2, 0)
    return x, c


def points_of(x, c):
    data = sp.SurpyvalData(x, c=c)
    return plotted_points(data.x, data.c, data.n, data.t)


def first_known(x, c):
    """The first age by which a unit is known to have failed."""
    x, c = np.asarray(x, dtype=float), np.asarray(c)
    ends = x if x.ndim == 1 else x[:, 1]
    return float(np.min(ends[c != 1]))


def squares(ages, chances, gamma, alpha, beta):
    """By the definition."""
    own = [
        1 - np.exp(-(((a - gamma) / alpha) ** beta)) if a > gamma else 0.0
        for a in ages
    ]
    return float(sum((f - p) ** 2 for f, p in zip(own, chances)))


def search(ages, chances, first, rng, starts=6):
    """The least sum of squares that a search of its own meets."""

    def level(q):
        with np.errstate(all="ignore"):
            values = first - np.exp(q[0]), np.exp(q[1]), np.exp(q[2])
            out = squares(ages, chances, *values)
        return out if np.isfinite(out) else 1e6

    wide = np.log(np.ptp(ages))
    lowest = np.inf
    for _ in range(starts):
        at = [wide + rng.normal(0, 2), wide + rng.normal(0, 1.5)]
        at.append(rng.normal(0.7, 0.8))
        how = {"maxiter": 2000, "fatol": 1e-14, "xatol": 1e-9}
        found = minimize(level, at, method="Nelder-Mead", options=how)
        lowest = min(lowest, float(found.fun))
    return lowest


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_is_settled_and_no_search_is_lower(kind):
    rng = np.random.default_rng(KINDS.index(kind))
    said = []
    for _ in range(8):
        x, c = draw(rng, kind)
        if len(np.unique(x[c != 1], axis=0)) < 4:
            continue
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            model = sp.Weibull.fit(x, c=c, how="MSE", offset=True)
        check = model.maximum_check()
        said.append(check.status)
        ages, chances = points_of(x, c)
        own = squares(ages, chances, model.gamma, *model.params)
        lowest = search(ages, chances, first_known(x, c), rng)
        if check.status == "proven":
            assert not warned and model.maximum_exists is True
            assert 0 <= check.gap <= 1e-5
            assert own <= lowest + check.gap + 1e-10
            assert "Theorem 42" in check.theorem
        else:
            assert check.status == "none" and model.maximum_exists is False
            assert len(warned) == 1
            assert "No best least-squares fit" in str(warned[0].message)
    assert said.count("proven") >= 3


def test_an_offset_that_falls_without_bound_is_named():
    """The farther the offset, the better the best Weibull with it, and the
    Gumbel is better than all."""
    x = [1, 7, 10, 12, 13, 14, 14.5, 15]
    with pytest.warns(UserWarning, match="gamma falls without bound and it"):
        model = sp.Weibull.fit(x, how="MSE", offset=True)
    check = model.maximum_check()
    assert check.status == "none" and "Theorem 42" in check.theorem
    assert "gamma falls without bound and it is a Gumbel" in check.why
    ages, chances = points_of(x, [0] * len(x))
    levels = []
    for gamma in (-30.0, -300.0, -3000.0):
        held = sp.Weibull.fit(
            x, how="MSE", offset=True, fixed={"gamma": gamma}
        )
        levels.append(squares(ages, chances, gamma, *held.params))
    gumbel = sp.Gumbel.fit(x, how="MSE")
    levels.append(float(np.sum((gumbel.ff(ages) - chances) ** 2)))
    assert levels == sorted(levels, reverse=True)
    assert levels[-2] - levels[-1] < 1e-4


def test_an_offset_that_closes_on_the_first_failure_is_named():
    """The chance that is plotted at the first failure is small there and the
    next ones are well above it: the nearer the offset, the better."""
    x = [6.7, 11.7, 12.7, 16.8, 22.2]
    chances = [0.01, 0.315, 0.5, 0.685, 0.87]
    found = look.best_offset(sp.Weibull, x, chances, 6.7)
    assert (found.exists, found.side) == (False, look.NEAR)
    levels = []
    for away in (1e-1, 1e-2, 1e-4):
        gamma = 6.7 - away

        def level(q):
            return squares(x, chances, gamma, *np.exp(q))

        best = minimize(level, [2.0, 0.4], method="Nelder-Mead")
        levels.append(float(best.fun))
    assert levels == sorted(levels, reverse=True)
    assert 0 < levels[-1] - found.squares < 1e-5


def test_a_shape_below_1_has_a_best_offset_just_before_the_first_failure():
    """Theorem 42, 5: the offset at that age is never the best then, though
    the best can be so near it that no number tells them apart."""
    rng = np.random.default_rng(12)
    near = 0
    for _ in range(40):
        ages = 5 + 10 * np.sort(rng.weibull(0.6, 6))
        chances = np.array([0.01, 0.27, 0.42, 0.58, 0.73, 0.89])
        found = look.best_offset(sp.Weibull, ages, chances, ages[0])
        if found.params is None or found.params[2] >= 1:
            # (a limit, or not of these shapes)
            continue
        assert found.exists is True and found.params[0] < ages[0]
        own = squares(ages, chances, *found.params)
        assert own <= found.squares + found.short_by
        lowest = search(ages, chances, ages[0], rng, starts=1)
        assert found.squares - found.short_by <= lowest
        near += ages[0] - found.params[0] < 1e-3
    assert near >= 3


def test_the_best_offset_can_be_the_age_of_a_unit_still_running():
    """The sum has a corner there, with a shape below 1, and the first valley
    that is met is another: a step is nearer the points than its bottom."""
    x, c = [3.6, 13.8, 16.9, 3.4], [0, 0, 0, 1]
    model = sp.Weibull.fit(x, c=c, how="MSE", offset=True)
    assert model.gamma == pytest.approx(3.4, abs=1e-12)
    assert model.beta < 1
    check = model.maximum_check()
    assert check.status == "proven"
    ages, chances = points_of(x, c)
    own = squares(ages, chances, model.gamma, *model.params)
    for gamma in (3.4 - 1e-3, 3.4 - 1e-9, 3.4 + 1e-9, 3.4 + 1e-3):

        def level(q):
            return squares(ages, chances, gamma, *np.exp(q))

        at = np.log(model.params)
        best = minimize(level, at, method="Nelder-Mead", tol=1e-12)
        assert best.fun > own - check.gap
    assert search(ages, chances, 3.6, np.random.default_rng(6)) >= own - 1e-8


def test_an_offset_beside_an_age_stays_on_its_side():
    """The places give back the offset they were made of, and an age that it
    has come to has no chance."""
    ages = np.array([3.4, 3.5, 3.6, 13.8, 16.9])
    points = look.places(ages, [0, 0, 0.3, 0.6, 0.8], 3.6)
    for gamma in (3.4, 3.5, np.nextafter(3.5, 0), np.nextafter(3.5, 4)):
        at = points.of([gamma, 6.0, 0.3])
        back = points.params(at)
        assert np.all((ages <= back[0]) == (ages <= gamma))
        with np.errstate(all="ignore"):
            n = look._lengths(points, at[2:])[0][0]
        assert np.all(np.isinf(n) == (ages <= gamma))
        assert back == pytest.approx([gamma, 6.0, 0.3], rel=1e-9)


def test_steps_and_level_laws_as_good_are_not_told_from():
    """With failures at two ages and the rest still running a law that jumps
    at one age is as good as any, and no cover ends."""
    ages, chances = [2.0, 4.0, 9.0, 9.5], [0.0, 0.0, 0.3, 0.3]
    found = look.best_offset(sp.Weibull, ages, chances, 9.0)
    assert found.exists is None and found.tied


def _random_points(rng):
    n = int(rng.integers(4, 12))
    ages = np.sort(rng.uniform(0, 10, n))
    if rng.random() < 0.5:
        ages = np.round(ages)
    chances = np.sort(rng.uniform(0, 1, n))
    first = np.unique(ages)[int(rng.integers(0, 2))]
    return ages, chances, look.places(ages, chances, first)


def test_points_at_one_age_are_taken_together():
    rng = np.random.default_rng(3)
    seen = 0
    for _ in range(200):
        ages, chances, points = _random_points(rng)
        if points is None:
            continue
        gamma = points.first - np.exp(rng.normal(0, 1))
        alpha, beta = np.exp(rng.normal(1, 1)), np.exp(rng.normal(0, 1))
        at = points.of([gamma, alpha, beta])
        by_places = float(look._squares(points, at[None, :])[0])
        own = squares(ages, chances, gamma, alpha, beta)
        assert by_places == pytest.approx(own, abs=1e-10)
        again = look.squares_at(ages, chances, gamma, [alpha, beta])
        assert again == pytest.approx(own, abs=1e-12)
        assert points.params(at) == pytest.approx([gamma, alpha, beta])
        seen += points.u.size < len(ages)
    assert seen > 20


def test_no_law_of_a_cell_is_below_its_bounds():
    """Theorem 40, 3, and Theorem 41, with cells at the sides too."""
    rng = np.random.default_rng(4)
    checked = 0
    for _ in range(300):
        points = _random_points(rng)[2]
        if points is None:
            continue
        low = np.array([rng.normal(-1, 1.5), rng.exponential(2), rng.random()])
        wide = np.exp(rng.normal(-1.5, 1.2, 3))
        high = low + wide
        if rng.random() < 0.3:
            low[2], high[2] = 0.0, min(wide[2], 1.0)
        elif rng.random() < 0.4:
            low[2], high[2] = max(1.0 - wide[2], 0.0), 1.0
        high[2] = min(high[2], 1.0)
        cell = np.column_stack([low, high]).ravel()[None, :]
        with np.errstate(all="ignore"):
            cells = look._Cells(points, cell)
            by_parabola, _, slope = cells.parabola()
        laws = low + (high - low) * rng.random((200, 3))
        # (and its corners)
        ends = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
        laws = np.concatenate([laws, low + (high - low) * ends])
        with np.errstate(all="ignore"):
            values = look._squares(points, laws)
        assert cells.least[0] <= np.min(values) + 1e-12
        assert by_parabola[0] <= np.min(values) + 1e-9
        # the slope in s, by differences inside the cell
        h = 1e-6
        inside = laws[(laws[:, 2] > h) & (laws[:, 2] < 1 - h)][:200]
        up, down = inside.copy(), inside.copy()
        up[:, 2] += h
        down[:, 2] -= h
        with np.errstate(all="ignore"):
            change = look._squares(points, up) - look._squares(points, down)
        by = change / (2 * h)
        size = 1e-4 * (1 + np.abs(by))
        # (not where the offset passes an age between the two)
        smooth = np.all(
            np.abs(inside[:, 2:3] * points.u[None, :] - 1) > 1e-3, axis=1
        )
        assert np.all((by - size <= slope[0, 1])[smooth])
        assert np.all((by + size >= slope[0, 0])[smooth])
        checked += 1
    assert checked > 200


@np.errstate(all="ignore")
def test_no_law_outside_the_box_is_lower():
    """Theorem 41a."""
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(300):
        points = _random_points(rng)[2]
        if points is None or points.u.size < 3:
            continue
        lam = np.exp(rng.uniform(-1, 6))
        bound = look._if_steep(points, lam)
        laws = np.column_stack(
            [
                rng.normal(0, 1 + lam, 300),
                lam * (1 + rng.exponential(0.3, 300)),
                rng.random(300),
            ]
        )
        with np.errstate(all="ignore"):
            assert bound <= np.min(look._squares(points, laws)) + 1e-12
            level = look._flat_or_steep(points) - points.rest
            above = points.rest + 0.9 * level
            if not above > points.rest + 1e-9:
                continue
            box = look._box(points, above)
            if box is None:
                continue
            for sign, edge in ((-1, box[0]), (1, box[1])):
                laws[:, 0] = edge + sign * rng.exponential(2, 300)
                laws[:, 1] = box[3] * rng.random(300)
                values = look._squares(points, laws)
                assert np.min(values) >= above - 1e-12
        checked += 1
    assert checked > 50


def test_a_worse_answer_is_told_by_what():
    x = [3, 5, 6, 8, 9, 13, 21]
    model = sp.Weibull.fit(x, how="MSE", offset=True)
    best = np.array([model.gamma, *model.params])
    model.__dict__.pop("_proof", None)
    assert model.maximum_check().status == "proven"
    model.params = model.params * np.array([1.05, 1.0])
    check = check_squares(model)
    assert check.status == "beaten"
    assert np.asarray(check.params) == pytest.approx(best, rel=1e-4)


def test_a_bootstrap_only_searches(monkeypatch):
    model = sp.Weibull.fit([3, 5, 6, 8, 9, 13, 21], how="MSE", offset=True)

    def never(*_):
        raise AssertionError("asked in a refit")

    monkeypatch.setattr(look, "_cover", never)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.cb(
            8.0, method="bootstrap", n_boot=10, random_state=1
        )
    assert 0 <= low <= high <= 1


def test_what_is_not_looked_for():
    x = [3, 5, 6, 8, 9, 13, 21]
    held = sp.Weibull.fit(x, how="MSE", offset=True, fixed={"beta": 1.5})
    other = sp.LogNormal.fit(x, how="MSE", offset=True)
    for model in (held, other):
        assert model.maximum_check().status == "not known"
    assert look.best_offset(sp.LogNormal, x, [0.1] * 7, 3) is None
    assert look.best_offset(sp.Weibull, [3, 3], [0.5, 0.5], 3) is None


@pytest.mark.parametrize(
    "least, next_, units", [(1e9, 0.001, 500), (1e6, 0.01, 500)]
)
def test_the_gap_is_that_of_the_numbers_given_back(least, next_, units):
    """The best offset is nearer to the first failure than a number can tell.
    The nearest one that can be told has a sum that is further above the best
    than the cover's own gap, and the gap that is stated has that in it: a
    member with more digits is no lower than it allows. The check does not
    call the fit beaten by its own parameters."""
    away = np.array([0.0, next_, 0.1, 1.0, 10.0, 100.0])
    n = np.array([1, *[units] * 5])
    model = sp.Weibull.fit(least + away, n=n, how="MSE", offset=True)
    x, p = points_of(np.repeat(least + away, n), np.zeros(n.sum(), int))
    own = look.squares_at(x, p, model.gamma, model.params)
    # (the same laws with the ages from the first failure on, where an offset
    # just before 0 has all its digits)
    free = look.best_offset(sp.Weibull, x - least, p, 0.0)
    assert free.exists and free.params[0] < 0
    said = model.maximum_check()
    assert said.status == "proven"
    assert own - free.squares > 1e-7 * own
    assert own - free.squares <= said.gap


def test_a_check_of_many_ages_far_from_0_is_not_beaten_by_itself():
    x = 1e6 + 10 * np.random.default_rng(2).weibull(0.2, 600)
    said = sp.Weibull.fit(x, how="MSE", offset=True).maximum_check()
    assert said.status == "proven" and said.gap < 1e-6


def test_ages_that_span_many_powers_of_ten_end_in_time_and_say_why():
    """Thousands of rounds of a few cells count as work too."""
    x = [3e-15, 1.7e-13, 7.5e-10, 9.4e-9, 2.8e-8, 1.4e-6]
    x += [1.26e-4, 1.36e-4, 6.6e-3, 0.0552, 0.0571, 1.0]
    model = sp.Weibull.fit(x, how="MSE", offset=True)
    found = squares_exist(model)
    assert found.exists is None and "before every one was settled" in found.why
