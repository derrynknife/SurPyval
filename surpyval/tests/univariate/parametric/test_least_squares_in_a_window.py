"""Fits by least squares (``how="MSE"``) to units seen through windows: the
points, the limits of the families and the look over all of them (Theorems 35
and 36 of ``docs/proofs/other_measures.rst``)."""

import warnings

import numpy as np
import pytest
from scipy import optimize, stats

import surpyval as sp
from surpyval.univariate.parametric.fitters import windowed_edges as edges
from surpyval.univariate.parametric.fitters import (
    windowed_squares_proof as proof,
)
from surpyval.univariate.parametric.fitters.squares_in_a_window import (
    Seen,
    chance,
    chance_of_many,
    seen_points,
)

INF = np.inf
X = [12, 15, 17, 21, 24, 30, 33]
LOOKED = ["Weibull", "Gumbel", "GumbelLEV", "Exponential", "Rayleigh"]
TILTED = ["Normal", "Logistic", "LogNormal", "LogLogistic"]
OF_THE_LOG = TILTED[2:]


def points_of(x, **data):
    data = sp.SurpyvalData(x, **data)
    return seen_points(sp.Weibull, {k: getattr(data, k) for k in "xcnt"})


def quiet(dist, x, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(x, how="MSE", **options)


def some_points(rng, count, kind):
    """Points in one window (``"late"``, ``"ended"``, ``"both"``) or in
    several (``"two"``)."""
    x = np.sort(rng.uniform(2, 20, count))
    p = np.sort(rng.uniform(0.02, 0.98, count))
    start, end = np.full(count, -INF), np.full(count, INF)
    if kind in ("late", "both"):
        start[:] = x[0] * rng.uniform(0.1, 0.9)
    if kind in ("ended", "both"):
        end[:] = x[-1] * rng.uniform(1.05, 2)
    if kind == "two":
        k = count // 2
        gap = x[k] - x[k - 1]
        end[:k], start[k:] = x[k - 1] + 0.3 * gap, x[k - 1] + 0.6 * gap
        end[k:] = rng.choice([INF, 1.3 * x[-1]])
        p[:k], p[k:] = np.sort(rng.random(k)), np.sort(rng.random(count - k))
    return Seen(x, p, start, end)


KINDS = ["late", "ended", "both", "two"]


# -- the points ---------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"c": [0, 1, 0, 0, 1, 0, 0]},
        {"c": [1, 0, 0, 0, 1, 0, 1], "n": [1, 3, 1, 2, 1, 1, 1]},
        {"c": [0, -1, 0, 0, 1, 0, 0]},
    ],
    ids=["failures", "running", "counts", "found failed"],
)
@pytest.mark.parametrize(
    "window", [{"tl": 1e-6}, {"tr": 1e6}, {"tl": 1e-6, "tr": 1e6}]
)
def test_a_window_that_cuts_nothing_off_changes_nothing(data, window):
    plain = sp.Weibull.fit(X, how="MSE", **data).params
    seen = sp.Weibull.fit(X, how="MSE", **data, **window).params
    assert seen == pytest.approx(plain, rel=1e-6)


def test_late_entries_at_the_end_of_a_stay_join_it():
    # the third unit's life is given as two stays: to 14 and from there
    split = {"c": [0, 1] + [0] * 6, "tl": [0, 0, 14] + [0] * 5}
    plain = sp.Weibull.fit(X, how="MSE").params
    seen = sp.Weibull.fit([12, 14, *X[1:]], how="MSE", **split).params
    assert seen == pytest.approx(plain, rel=1e-6)


def test_the_points_are_given_the_window():
    seen = points_of([4, 6, 9], tl=[1, 5, 2])
    assert seen.start.tolist() == [1, 1, 1] and np.all(seen.end == INF)
    # at risk: the first and the third, then all that are left
    assert seen.p == pytest.approx(1 - np.exp(-np.cumsum([1 / 2, 1 / 2, 1])))


def test_ages_at_which_nobody_was_seen_part_the_units():
    data = {"tl": [0, 0, 8, 8, 8], "tr": [5, 5, 20, 20, 20]}
    seen = points_of([2, 4, 9, 12, 15], **data)
    assert seen.start.tolist() == [-INF] * 2 + [8] * 3
    assert seen.end.tolist() == [5] * 2 + [20] * 3
    apart = [
        points_of([2, 4], tr=5).p,
        points_of([9, 12, 15], tl=8, tr=20).p,
    ]
    assert seen.p == pytest.approx(np.concatenate(apart))
    # and if the later ones came as the earlier were last heard of, not
    ongoing = points_of([2, 5, 9, 12], c=[0, 1, 0, 0], tl=[0, 0, 5, 5])
    assert np.all(ongoing.start == -INF)


@pytest.mark.parametrize(
    "x, tl, tr",
    [([2, 7], [0, 4], [5, 9]), ([2, 4.5, 7], [0, 0, 4], [5, 5, 9])],
)
def test_windows_that_settle_no_curve_are_refused(x, tl, tr):
    with pytest.raises(ValueError, match="do not settle the curve") as refused:
        sp.Weibull.fit(x, tl=tl, tr=tr, how="MSE")
    assert "how='MLE' or how='MPS'" in str(refused.value)
    quiet(sp.Normal, [1, 2, 4], tl=0)


@pytest.mark.parametrize("name", [*LOOKED, *TILTED, "Gamma"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_chance_given_a_window(name, kind):
    rng = np.random.default_rng(3)
    dist, seen = getattr(sp, name), some_points(rng, 6, kind)
    params = {
        "Exponential": (0.1,),
        "Rayleigh": (9,),
        "LogNormal": (2, 0.6),
        "Gamma": (2, 0.2),
    }.get(name, (9, 2.5))

    def by(ages):
        inside = np.where(np.isfinite(ages), ages, 1.0)
        return np.where(
            np.isfinite(ages), dist.ff(inside, *params), 1.0 * (ages > 0)
        )

    low, high = by(seen.start), by(seen.end)
    if name in ("Normal", "Logistic", "Gumbel", "GumbelLEV"):
        low = np.where(np.isfinite(seen.start), low, 0.0)
    wanted = (by(seen.x) - low) / (high - low)
    assert chance(dist, seen, params) == pytest.approx(wanted, rel=1e-9)
    many = chance_of_many(dist, seen, np.array([params, params], dtype=float))
    assert many == pytest.approx(np.array([wanted, wanted]), rel=1e-9)


@pytest.mark.parametrize(
    "name, x, window, params, wanted",
    [
        # 38 spreads after the window, where the hazard rounds to 0 ...
        (
            "Normal",
            [6.5, 7.6, 7.8],
            (5, 8),
            (1392.7, 36.8),
            [0.17723482741199738, 0.6477835109018176, 0.8059447849578167],
        ),
        # ... and so wide that it is the same number at every age
        (
            "LogLogistic",
            [9.5, 10.5, 11, 11.5],
            (8, 12),
            (1, 3.5e-15),
            [
                0.423834883668499,
                0.67067106403419314,
                0.78540353966433513,
                0.8950350756015177,
            ],
        ),
    ],
)
def test_far_laws_keep_their_digits(name, x, window, params, wanted):
    """Against 60 digits. The chances were noise, in which a search found
    squares below those of every law there is."""
    x = np.array(x, dtype=float)
    seen = Seen(x, x, *(np.full(x.size, float(v)) for v in window))
    got = chance(getattr(sp, name), seen, params)
    assert got == pytest.approx(np.array(wanted), abs=1e-14)


@pytest.mark.parametrize("name", TILTED)
def test_the_chance_keeps_its_digits_wherever_the_law_lies(name):
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([12, TILTED.index(name)])
    dist, logs = getattr(sp, name), name in OF_THE_LOG

    def below(z):
        normal = name.endswith("Normal")
        return mp.erfc(-z / mp.sqrt(2)) / 2 if normal else 1 / (1 + mp.exp(-z))

    with mp.workdps(300):
        for _ in range(25):
            seen = some_points(rng, 4, "two")
            start = np.where(rng.random(4) < 0.3, -INF, seen.start)
            seen = seen._replace(start=start)
            s = 10 ** rng.uniform(-1, 5)
            m = rng.normal() * max(s, 1) ** rng.uniform(1, 1.5)
            params = (np.exp(m), 1 / s) if name == "LogLogistic" else (m, s)
            if name == "LogLogistic" and not 0 < params[0] < INF:
                continue
            m, s = (mp.mpf(float(v)) for v in params)
            if name == "LogLogistic":
                m, s = mp.log(m), 1 / s

            def at(age, turn=1):
                if np.isinf(age):
                    return mp.mpf(int(age * turn > 0))
                y = mp.mpf(float(age))
                return below(turn * ((mp.log(y) if logs else y) - m) / s)

            wanted = []
            for x, _, a, b in zip(*seen):
                # (by the chances of failure after an age, where small)
                turn = -1 if at(a) > 0.5 else 1
                low, here, high = (at(age, turn) for age in (a, x, b))
                wanted.append(float((here - low) / (high - low)))
            got = chance(dist, seen, params)
            assert got == pytest.approx(np.array(wanted), abs=1e-13)


@pytest.mark.parametrize("name", ["Weibull", *OF_THE_LOG])
def test_an_offset_keeps_how_far_a_window_is_from_an_age(name):
    """A start just before an age, or an end just after one: what is between
    them is not to be lost as the offset is taken from each."""
    mp = pytest.importorskip("mpmath")
    x, gamma = np.array([8.0, 8.0, 8.0, 30.0]), -2.086
    near = np.nextafter(8, 0)
    seen = Seen(
        *(x, x, np.array([near, near, 2.0, near])),
        np.array([INF, np.nextafter(8, 9), np.nextafter(8, 9), INF]),
    )
    place, spread = (4.4915, 40.273) if name == "Weibull" else (1.5, 0.025)
    if name == "LogLogistic":
        place, spread = np.exp(place), 1 / spread

    with mp.workdps(60):
        a, b, g = (mp.mpf(float(v)) for v in (place, spread, gamma))

        def after(age):
            """The chance to live longer."""
            y = mp.mpf(float(age)) - g
            if name == "Weibull":
                return mp.exp(-((y / a) ** b))
            if name == "LogLogistic":
                return 1 / (1 + (y / a) ** b)
            return mp.erfc((mp.log(y) - a) / b / mp.sqrt(2)) / 2

        wanted = []
        for age, _, start, end in zip(*seen):
            to = after(end) if np.isfinite(end) else mp.mpf(0)
            wanted.append((after(start) - after(age)) / (after(start) - to))
        wanted = np.array([float(each) for each in wanted])
    got = chance(getattr(sp, name), seen, (place, spread), gamma)
    assert np.sum((wanted > 0.01) & (wanted < 0.99)) >= 1
    assert got == pytest.approx(wanted, rel=1e-9)


@pytest.mark.parametrize(
    "name, x, options",
    [
        ("Normal", [6.5, 7.6, 7.8], {"tl": 5, "tr": 8}),
        (
            "LogLogistic",
            [1, 9.5, 10.5, 11, 11.5],
            {"tl": [0, 8, 8, 8, 8], "tr": [INF, 12, 12, 12, 12]},
        ),
    ],
)
def test_rounding_makes_no_best_answer(name, x, options):
    """A limit is nearer these points than every member (by a look over the
    members in 50 digits). The fits said that there was a best answer."""
    with pytest.warns(UserWarning, match="No best least-squares fit"):
        model = getattr(sp, name).fit(x, how="MSE", **options)
    assert model.maximum_exists is None


# -- the look over every law and every limit ----------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", LOOKED[:3])
def test_bounds_hold_over_rectangles(name, kind):
    """Parts 1 and 2 of Theorem 36, at laws from all over the rectangle."""
    rng = np.random.default_rng([11, LOOKED.index(name), KINDS.index(kind)])
    dist = getattr(sp, name)
    for _ in range(12):
        seen = some_points(rng, int(rng.integers(3, 8)), kind)
        plane = proof._Plane(proof.windowed_points(dist, *seen))
        h = np.exp(rng.uniform(-4, 3)) * np.array([1, 1 + rng.uniform(0, 2)])
        b = np.exp(rng.uniform(-3, 2)) * np.array([1, 1 + rng.uniform(0, 2)])
        sides = (h[:1], h[1:]), (b[:1], b[1:])
        low, high = plane.chances(*sides)
        inside = rng.uniform(h[0], h[1], 400), rng.uniform(b[0], b[1], 400)
        F = plane.chance(*inside)
        assert np.all(F >= low - 1e-12) and np.all(F <= high + 1e-12)
        values = plane.least(F, F)
        assert np.all(values >= plane.least(low, high) - 1e-12)
        there, slope, (hh, bb, *mixed) = (v[0] for v in plane.slopes(*sides))
        a, c = 0.5 * np.diff(h)[0], 0.5 * np.diff(b)[0]
        both = np.sqrt(max(hh, 0) * max(bb, 0))
        least = there - abs(slope[0]) * a - abs(slope[1]) * c
        least -= 0.5 * (max(-hh, 0) * a**2 + max(-bb, 0) * c**2)
        least -= max(np.max(np.abs(mixed)) - both, 0) * a * c
        assert np.all(values >= least - 1e-12)


@pytest.mark.parametrize("name", LOOKED)
@pytest.mark.parametrize("kind", KINDS)
def test_no_law_is_nearer_than_the_answer(name, kind):
    rng = np.random.default_rng([7, LOOKED.index(name), KINDS.index(kind)])
    dist, found = getattr(sp, name), set()
    for _ in range(6):
        seen = some_points(rng, int(rng.integers(3, 9)), kind)
        answer = proof.answer(dist, seen)
        found.add(answer.exists)
        plane = proof._Plane(proof.windowed_points(dist, *seen))
        if answer.exists is None:
            # as near as a limit is a member well away from it
            assert answer.limit
            limit = proof.lowest(plane.points)
            if min(limit.at) > 0:
                continue
            near = optimize.minimize_scalar(
                lambda h: plane.squares(h, limit.at[1] + 0.05),
                bounds=(0.0, 2 * limit.at[0]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            assert near.fun == pytest.approx(limit.value, rel=1e-9)
            continue
        h, b = np.exp(rng.uniform(-9, 6, 4000)), np.exp(
            rng.uniform(-6, 5, 4000)
        )
        if plane.points.only is not None:
            b[:] = plane.points.only
        F = plane.chance(h, b)
        least = np.min(plane.least(F, F))
        if answer.exists:
            own = np.sum((chance(dist, seen, answer.params) - seen.p) ** 2)
            assert answer.squares == pytest.approx(own, rel=1e-9)
            assert least >= answer.squares - answer.short_by - 1e-12
    assert found & {True, False}


@pytest.mark.parametrize(
    "name, x, window, towards",
    [
        ("Weibull", [4, 5, 6], (3.9, 6.1), "falls as one over the age"),
        ("Gumbel", [4, 4.1, 4.3, 5], (3.9, INF), "the same hazard at every"),
        ("Weibull", [4, 8, 12, 15, 15.5], (3.9, 16), "rises as a power"),
        ("Exponential", [4, 9, 12, 14, 15], (0, 16), "rises evenly with the"),
        ("Rayleigh", [9, 13, 15, 15.5], (0, 16), "rises as the square of"),
    ],
)
def test_data_without_a_best_answer_name_the_limit(name, x, window, towards):
    dist = getattr(sp, name)
    with pytest.warns(UserWarning, match=towards) as caught:
        model = dist.fit(x, tl=window[0], tr=window[1], how="MSE")
    assert "No best least-squares fit" in str(caught[0].message)
    assert model.maximum_exists is False
    check = model.maximum_check()
    assert check.status == "none" and check.theorem.endswith("Theorem 36c")
    # the squares go on falling: laws further out are nearer the points
    seen = points_of(x, tl=window[0], tr=window[1])
    own = float(np.sum((chance(dist, seen, model.params) - seen.p) ** 2))
    plane = proof._Plane(proof.windowed_points(dist, *seen))
    limit = proof.lowest(plane.points)
    assert min(limit.at) == 0 and limit.value <= own * (1 + 1e-9)


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh", "Weibull"])
@pytest.mark.parametrize("parts", [4, 5, 10, 11])
def test_points_on_a_limit_have_no_best_answer(name, parts):
    """Chances that rise evenly (as the square, for a Rayleigh) over a window
    from 0 are those of a limit. Rounding can leave a law of a scale of 1e15
    next to it, which is not to be taken for a best answer."""
    at = np.arange(1, parts) / parts
    p = at**2 if name == "Rayleigh" else at
    seen = Seen(10 * at, p, np.zeros(at.size), np.full(at.size, 10.0))
    found = proof.answer(getattr(sp, name), seen)
    assert found.exists is not True
    assert "a chance of failure that rises" in found.why


@pytest.mark.parametrize("name", ["Exponential", "Weibull", "Rayleigh"])
def test_a_law_near_a_limit_is_told_from_it(name):
    """A point moved by 1e-4 from a limit, either way: what the look says is
    what the slope of the squares at that limit says."""
    dist = getattr(sp, name)
    at = np.array([2.0, 4.0, 6.0, 8.0])
    said = []
    for by in (1e-4, -1e-4):
        on_it = (at / 10) ** (2 if name == "Rayleigh" else 1)
        p = on_it + by * (at == 4.0)
        seen = Seen(at, p, np.zeros(4), np.full(4, 10.0))
        found = proof.answer(dist, seen)
        said.append(found.exists)
        if found.exists:
            plane = proof._Plane(proof.windowed_points(dist, *seen))
            h, beta = plane.of(found.params)
            sides = plane.squares(0.0, beta), plane.squares(h, 0.0)
            assert found.squares < min(sides)
    assert None not in said
    if name != "Weibull":
        # (the one parameter has one way to go from the limit)
        assert said == [True, False]


def test_a_gumbel_lev_is_a_gumbel_turned_round():
    rng = np.random.default_rng(5)
    for kind in KINDS:
        x, p, start, end = some_points(rng, 6, kind)
        one = proof.answer(sp.GumbelLEV, Seen(x, p, start, end))
        other = proof.answer(sp.Gumbel, Seen(-x, 1 - p, -end, -start))
        assert one.exists == other.exists
        if one.exists:
            turned = other.params * [-1, 1]
            assert one.params == pytest.approx(turned, rel=1e-6)


# -- the limits of the other families -----------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", TILTED)
def test_far_laws_are_no_nearer_than_the_nearest_limit(name, kind):
    rng = np.random.default_rng([9, TILTED.index(name), KINDS.index(kind)])
    dist, logs = getattr(sp, name), name in OF_THE_LOG
    for _ in range(4):
        seen = some_points(rng, int(rng.integers(3, 8)), kind)
        edge = edges.nearest_edge(dist, seen, 0.0)
        k = rng.normal(0, 1.5, 300)
        if name.endswith("Normal"):
            s = np.full(k.size, 1e3)
            m = k * s**2
        else:
            s = 1 / np.abs(k)
            m = np.sign(k) * 60 * s + np.where(k > 0, 45, 0)
        if logs:
            k = k * 5
            s, m = s / 5, m / 5
        if name == "LogLogistic":
            m, s = np.exp(m), 1 / s
            s, m = s[(m > 0) & (m < INF)], m[(m > 0) & (m < INF)]
        with np.errstate(all="ignore"):
            F = chance_of_many(dist, seen, np.column_stack([m, s]))
        F = F[np.all(np.isfinite(F), axis=1)]
        assert len(F) > 50
        far = np.sum((F - seen.p) ** 2, axis=1)
        assert np.min(far) >= edge.squares - 1e-3


@pytest.mark.parametrize("name", TILTED)
def test_limits_of_points_without_a_window_beside_others(name):
    """Units watched from the start and last seen at 5, and others from 8 on:
    as the law widens the first can have any one chance."""
    dist, logs = getattr(sp, name), name in OF_THE_LOG
    data = sp.SurpyvalData(
        [2, 3, 5, 9, 10, 12],
        tl=[0 if logs else -INF] * 3 + [8] * 3,
        tr=[INF] * 3 + [14] * 3,
    )
    seen = seen_points(dist, {k: getattr(data, k) for k in "xcnt"})
    free = np.isinf(seen.end)
    assert free.tolist() == [True] * 3 + [False] * 3
    with np.errstate(divide="ignore"):
        y, a, b = (np.log(v) if logs else v for v in (seen.x, *seen[2:]))
    even = np.where(free, 0.4, (y - a) / np.where(free, 1, b - a))
    law = stats.norm if name.endswith("Normal") else stats.logistic
    spread = 1e7
    near = (-spread * law.ppf(0.4), spread)
    if name != "LogLogistic":  # (its scale would be past the largest number)
        assert chance(dist, seen, near) == pytest.approx(even, abs=1e-5)
    # Plotted there nothing is nearer than the limit: no best answer is claimed
    edge = edges.nearest_edge(dist, seen._replace(p=even), 1e-3)
    assert edge.squares == pytest.approx(0.0, abs=1e-12)
    assert not edge.none_as_near
    # and off it every limit is looked at
    off = seen._replace(p=even + np.where(free, 0, [0, 0, 0, 0.2, -0.2, 0.2]))
    edge = edges.nearest_edge(dist, off, 1e-3)
    assert edge.none_as_near and edge.squares > 1e-3


@pytest.mark.parametrize("name", TILTED)
def test_a_fit_nearer_than_every_limit_has_a_best_answer(name):
    model = getattr(sp, name).fit(X, tl=10, tr=40, how="MSE")
    assert model.maximum_exists is True
    check = model.maximum_check()
    assert check.status == "exists" and check.theorem.endswith("Theorem 36d")


def test_a_steep_law_whose_hazard_rounds_to_0_is_within_its_bounds():
    x = np.array([0.9995, 1.0, 1.0005])
    seen = Seen(x, x, np.full(3, 0.999), np.full(3, 1.001))
    plane = proof._Plane(proof.windowed_points(sp.Weibull, *seen))
    F = chance(sp.Weibull, seen, (1.5, 900))
    wide = plane.points.wide
    m, beta = np.array([np.log(3 / 1.0005) / wide]), np.array([900 * wide])
    low, high = plane.steep((m, m), (beta, beta))
    assert np.all(low[0] <= F + 1e-9) and np.all(high[0] >= F - 1e-9)


def test_a_wide_side_of_heights_is_halved_too():
    """Only the side of the shapes was, for ever, and the fit took a minute and
    did not know."""
    model = sp.Weibull.fit(
        [1, 2, 3, 30, 40],
        tl=[0, 0, 0, 10, 10],
        tr=[INF, INF, INF, 50, 50],
        how="MSE",
    )
    assert model.maximum_exists is True
    assert model.params == pytest.approx([4.78284702, 0.24385367], rel=1e-6)


# -- the fit ------------------------------------------------------------------


@pytest.mark.parametrize("name", LOOKED)
@pytest.mark.parametrize(
    "window", [{"tl": 10}, {"tr": 60}, {"tl": 10, "tr": 60}]
)
def test_a_fit_is_the_answer_of_the_look(name, window):
    dist = getattr(sp, name)
    model = quiet(dist, X, **window)
    answer = proof.answer(dist, points_of(X, **window))
    assert model.maximum_exists is answer.exists
    if not answer.exists:
        return
    assert model.params == pytest.approx(answer.params, rel=1e-6)
    check = model.maximum_check()
    assert check.status == "proven" and check.theorem.endswith("Theorem 36")
    back = sp.Parametric.from_dict(model.to_dict(with_data=True))
    assert back.maximum_check().status == "proven"


def test_a_model_moved_from_the_answer_is_not_the_best():
    held = proof.held_against(sp.Weibull, points_of(X, tl=10), 1.0)
    assert held.exists and held.short_by is None
    model = sp.Weibull.fit(X, tl=10, how="MSE")
    assert held.better == pytest.approx(model.params, rel=1e-6)
    model.params = model.params * 1.1
    assert model.maximum_check().status != "proven"


def test_the_limits_settle_it_where_laws_are_nearly_tied():
    """Two groups, and a valley along which a second law is nearly as near:
    that the lowest is above every limit is shown by the limits alone."""
    x = [2.0, 5.0, 9.0, 10.0, 12.0]
    p = [0.1, 0.3, 0.1, 0.3, 0.9]
    seen = Seen(
        *(
            np.array(v, dtype=float)
            for v in (x, p, [-INF] * 2 + [8] * 3, [6] * 2 + [INF] * 3)
        )
    )
    plane = proof._Plane(proof.windowed_points(sp.Weibull, *seen))
    lowest = proof.lowest(plane.points)
    assert min(lowest.at) > 0
    assert proof._off_the_limits(plane, lowest.value)
    limits = [plane.squares(h, 0.0) for h in (0.1, 1, 9)]
    limits += [plane.squares(0.0, b) for b in (0.1, 1, 9)]
    for limit in limits:
        assert not proof._off_the_limits(plane, limit + 1e-9)


def test_it_goes_to_the_truth_where_the_plain_fit_does_not():
    """10,000 lives of a Weibull of 10 and 2, each in a window of its own."""
    rng = np.random.default_rng(20270101)
    life = 10 * rng.weibull(2, 60_000)
    start = rng.uniform(0, 10, life.size)
    end = start + rng.uniform(5, 15, life.size)
    seen = np.flatnonzero((life > start) & (life <= end))[:10_000]
    x, tl, tr = np.round(life[seen], 1), start[seen], end[seen]
    keep = (x > tl) & (x <= tr)
    x, tl, tr = x[keep], tl[keep], tr[keep]
    model = quiet(sp.Weibull, x, tl=tl, tr=tr)
    assert model.params == pytest.approx([10, 2], rel=0.05)
    plain = quiet(sp.Weibull, x)
    assert abs(plain.params[1] / 2 - 1) > 0.15


@pytest.mark.parametrize(
    "name, options",
    [
        ("Weibull", {"fixed": {"beta": 2}}),
        ("LogNormal", {"offset": True}),
        ("Gamma", {}),
        ("Poisson", {}),
        ("DiscreteWeibull", {}),
    ],
)
def test_other_fits_are_searched_for(name, options):
    x = [2, 3, 3, 4, 6, 9, 13]
    model = quiet(getattr(sp, name), x, tl=1, **options)
    own = quiet(getattr(sp, name), x, **options)
    assert model.maximum_check().status == "not known"
    data = points_of(x, tl=1)
    gamma = getattr(model, "gamma", 0.0)

    def squares(params, offset):
        F = chance(model.dist, data, params, offset)
        return float(np.sum((F - data.p) ** 2))

    fitted = squares(model.params, gamma)
    assert fitted <= squares(own.params, getattr(own, "gamma", 0.0)) + 1e-12
    free = [
        k
        for k, name in enumerate(model.dist.parameter_names)
        if name not in options.get("fixed", {})
    ]
    for step in np.linspace(-1e-2, 1e-2, 5):
        for k in free:
            moved = np.array(model.params, dtype=float)
            moved[k] *= 1 + step
            assert fitted <= squares(moved, gamma) + 1e-7


def test_the_exponential_in_a_window_by_hand():
    """One failure at 3 in (1, 7], so a chance of 1 - exp(-1) of... the
    estimate puts 1 - exp(-1) at 3, and one rate gives that."""
    seen = points_of([3], tl=1, tr=7)
    model = quiet(sp.Exponential, [3], tl=1, tr=7)
    rate = float(model.params[0])
    wanted = stats.expon.cdf(2, scale=1 / rate) / stats.expon.cdf(
        6, scale=1 / rate
    )
    assert seen.p[0] == pytest.approx(wanted, abs=1e-6)


# -- where the numbers are far apart ------------------------------------------


def _in_digits(mp, y, a, b, log_h, beta):
    """The chance by ``y`` given the window for the cumulative hazard
    ``exp(beta t + log_h)``, in the digits of ``mp``."""

    def by(t):
        low = mp.mpf(0)
        if not np.isinf(a):
            low = mp.log(-mp.expm1(beta * (mp.mpf(a) - mp.mpf(t))))
        e = beta * mp.mpf(t) + log_h + low
        return mp.mpf(1) if e > 6 else -mp.expm1(-mp.exp(e))

    return by(float(y)) / (1 if np.isinf(b) else by(float(b)))


def _some_plane(rng, name, kind):
    seen = some_points(rng, int(rng.integers(3, 7)), kind)
    if kind == "two" and rng.random() < 0.4:
        start = np.where(np.isinf(seen.start), 0.5 * seen.x[0], seen.start)
        seen = seen._replace(start=start)
    points = proof.windowed_points(getattr(sp, name), *seen)
    return proof._Plane(points)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "GumbelLEV"])
def test_bounds_hold_over_rectangles_of_any_size(name, kind):
    """Up to hazards and slopes of ``exp(25)`` and with sides at 0 and at
    infinity, against the chance in 60 digits."""
    mp = pytest.importorskip("mpmath")
    names = ["Weibull", "Gumbel", "GumbelLEV"]
    rng = np.random.default_rng([31, names.index(name), KINDS.index(kind)])

    def some(low, high):
        if high == INF:
            return low * np.exp(rng.exponential(3))
        if low == 0:
            return high * rng.random() ** 3
        return low * (high / low) ** rng.random()

    with mp.workdps(60), np.errstate(all="ignore"):
        for _ in range(250):
            plane = _some_plane(rng, name, kind)
            y, a, b = plane.points.y, plane.points.a, plane.points.b
            low = np.exp(rng.uniform([-25, -6], [25, 6]))
            high = low * np.exp(rng.uniform(0, 3, 2))
            low = np.where(rng.random(2) < 0.2, 0.0, low)
            high = np.where((rng.random(2) < 0.2) & (low > 0), INF, high)
            least, most = plane.chances(
                (low[:1], high[:1]), (low[1:], high[1:])
            )
            h, beta = (mp.mpf(some(*side)) for side in zip(low, high))
            log_h = mp.log(h)
            if np.isfinite(plane.first):
                log_h -= mp.log(-mp.expm1(beta * mp.mpf(float(plane.first))))
            F = [_in_digits(mp, *row, log_h, beta) for row in zip(y, a, b)]
            F = np.array(F, dtype=float)
            assert np.all(least[0] - 1e-9 <= F) and np.all(F <= most[0] + 1e-9)

            place = np.sort(rng.uniform(-3, 0, 2))
            steep = np.exp(rng.uniform(1, 7))
            to = INF if rng.random() < 0.2 else steep * np.exp(rng.random())
            least, most = plane.steep(
                (place[:1], place[1:]), (np.array([steep]), np.array([to]))
            )
            m, beta = mp.mpf(rng.uniform(*place)), mp.mpf(some(steep, to))
            F = [_in_digits(mp, *row, -beta * m, beta) for row in zip(y, a, b)]
            F = np.array(F, dtype=float)
            assert np.all(least[0] - 1e-9 <= F) and np.all(F <= most[0] + 1e-9)


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "GumbelLEV"])
def test_the_derivatives_are_bounded_next_to_an_even_hazard(name, far):
    """Also of points with a start beside others without, and where a window
    ends so far out that the hazard there is past the largest number."""
    mp = pytest.importorskip("mpmath")
    names = ["Weibull", "Gumbel", "GumbelLEV"]
    rng, d = np.random.default_rng([32, names.index(name), far]), 1e-12
    with mp.workdps(50), np.errstate(all="ignore"):
        for _ in range(300):
            plane = _some_plane(rng, name, "two")
            if far:
                b = plane.points.b * 10 ** rng.uniform(
                    1, 4, plane.points.b.size
                )
                b, old = np.abs(b), plane.points
                ends = {"till": b - old.y, "span": b - old.a}
                plane = proof._Plane(old._replace(b=b, **ends))
            y, a, b = plane.points.y, plane.points.a, plane.points.b
            low = np.exp(rng.uniform([-5, -5], [3, 2]))
            high = low * np.exp(rng.random(2))
            low[1] *= rng.random() < 0.5
            _, one, two = plane._derivatives(
                (low[:1], high[:1]), (low[1:], high[1:])
            )
            h, beta = (max(v, 3 * d) for v in rng.uniform(low, high))
            i = rng.integers(y.size)

            def chance_at(u, v):
                slope, log_h = mp.mpf(beta) + v * d, mp.log(mp.mpf(h) + u * d)
                if np.isfinite(plane.first):
                    first = mp.mpf(float(plane.first))
                    log_h -= mp.log(-mp.expm1(slope * first))
                return _in_digits(mp, y[i], a[i], b[i], log_h, slope)

            f = {
                (u, v): chance_at(u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)
            }
            twice = 2 * f[0, 0]
            corners = f[1, 1] + f[-1, -1] - f[1, -1] - f[-1, 1]
            wanted = [
                (f[1, 0] - f[-1, 0]) / 2 / d,
                (f[0, 1] - f[0, -1]) / 2 / d,
                (f[1, 0] + f[-1, 0] - twice) / d**2,
                corners / 4 / d**2,
                (f[0, 1] + f[0, -1] - twice) / d**2,
            ]
            for value, (least, most) in zip(map(float, wanted), one + two):
                # (far out the range can be of all numbers)
                assert np.isfinite([least, most]).all() or far
                near = 1e-7 * (1 + abs(value))
                assert least[0, i] - near <= value <= most[0, i] + near


@pytest.mark.parametrize("name", LOOKED)
def test_the_weibull_and_its_kin_keep_their_digits(name):
    """Wherever the law lies, for shapes down to 1e-12."""
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([33, LOOKED.index(name)])
    dist, logs = getattr(sp, name), name not in ("Gumbel", "GumbelLEV")
    with mp.workdps(60):
        for _ in range(60):
            x = rng.uniform(4, 12, 4)
            start, end = x - rng.uniform(0.01, 4, 4), x + rng.uniform(
                0.01, 5, 4
            )
            start = np.where(rng.random(4) < 0.4, 0.0 if logs else -INF, start)
            end = np.where(rng.random(4) < 0.4, INF, end)
            if name in ("Exponential", "Rayleigh"):
                params = (10 ** rng.uniform(-3, 3),)
                m, beta = -mp.log(mp.mpf(params[0])), mp.mpf(1)
                if name == "Rayleigh":
                    m, beta = mp.log(2) / 2 - m, mp.mpf(2)
            elif name == "Weibull":
                shape = 10 ** rng.uniform(-12, 2)
                by = rng.normal() * 3 / shape ** rng.random()
                params = (float(np.exp(np.clip(2 + by, -600, 600))), shape)
                m, beta = mp.log(mp.mpf(params[0])), mp.mpf(shape)
            else:
                spread = 10 ** rng.uniform(-1, 8)
                params = (8 + 3 * rng.normal() * spread, spread)
                m, beta = mp.mpf(params[0]), 1 / mp.mpf(spread)
            with np.errstate(divide="ignore"):
                y, a, b = (np.log(v) if logs else v for v in (x, start, end))
            # (the last digit of a log counts for nothing at these shapes)
            if name == "GumbelLEV":
                F = [
                    1 - _in_digits(mp, -v, -to, -of, beta * m, beta)
                    for v, of, to in zip(y, a, b)
                ]
            else:
                F = [
                    _in_digits(mp, *row, -beta * m, beta)
                    for row in zip(y, a, b)
                ]
            got = chance(dist, Seen(x, x, start, end), params)
            wanted = np.array(F, dtype=float)
            assert got == pytest.approx(wanted, abs=1e-11)


def test_a_bound_that_was_too_low_hides_no_better_law():
    """A wrong law was once called the best here."""
    x = [6.138, 2.286, 1.95, 9.234, 9.24, 9.241, 9.259, 9.244]
    tl, tr = [0] * 3 + [9.233] * 5, [6.172] * 3 + [10.738] * 5
    model = sp.Weibull.fit(x, tl=tl, tr=tr, how="MSE")
    assert model.params == pytest.approx([2.45147, 4.04525], rel=1e-5)
    assert model.maximum_exists is True
    found = proof.answer(sp.Weibull, points_of(x, tl=tl, tr=tr))
    assert found.squares == pytest.approx(0.05807, abs=1e-5)


def test_points_at_one_age_are_no_step():
    seen = Seen(
        np.full(2, 5.0),
        np.full(2, 0.5),
        np.array([-INF, 2.0]),
        np.array([INF, 9.0]),
    )
    assert proof.answer(sp.Weibull, seen).exists is not False


@pytest.mark.parametrize(
    "name, x, window, least",
    [
        ("Weibull", [1, 32], {"tl": [0, 28], "tr": [INF, 32.5]}, 0.0696165),
        (
            "Weibull",
            [3, 9, 13.2, 12.2, 13.5],
            {"tl": [0, 6, 6, 6, 6], "tr": [INF, 14, 14, 14, 14]},
            0.301761,
        ),
        (
            "Gumbel",
            [1, 32],
            {"tl": [-INF, 28], "tr": [INF, 32.5]},
            0.0659300,
        ),
    ],
)
def test_one_new_unit_before_the_others_come_in(name, x, window, least):
    """The limit has no slope towards the members, so nothing is said of a
    best answer; but the fit warns that it ran to the limit."""
    with pytest.warns(UserWarning, match="No best least-squares fit"):
        model = getattr(sp, name).fit(x, how="MSE", **window)
    assert model.maximum_exists is None
    data = sp.SurpyvalData(x, **window)
    data = {k: getattr(data, k) for k in "xcnt"}
    found = proof.answer(model.dist, seen_points(model.dist, data))
    assert found.params is None
    assert found.squares == pytest.approx(least, rel=1e-5)


def test_an_even_hazard_beside_new_units_is_settled():
    """New units that fail late and often, and older ones in a window: the
    nearest law has the even hazard for these, and no member is as near."""
    x = np.array([3.0, 9.0, 11.0, 12.5, 13.5])
    p = np.array([0.55, 0.5, 0.35, 0.45, 0.8])
    start, end = np.array([-INF] * 2 + [10.0] * 3), np.array(
        [INF] * 2 + [14.0] * 3
    )
    found = proof.answer(sp.Weibull, Seen(x, p, start, end))
    assert found.exists is False
    assert found.why == (
        "the units without a late entry (tl) failing at once or never, and a "
        "hazard that falls as one over the age, next to 0, for the others"
    )


def test_a_look_that_cannot_end_is_given_up():
    """New units that fail at once beside an even hazard are about as near
    as the best here, and look the same however large the hazard."""
    x = [10.976611948092817, 1.4403216079180194, 13.293358290412604]
    x += [12.616277526012125, 12.88323517053967, 14.272754356627587]
    p = [0.8051446836306826, 0.916273498844108, 0.7517923449686961]
    p += [0.7877643328533581, 0.8931116387332523, 0.3963214528703338]
    start = np.array([-INF] * 2 + [10.91666041791976] * 4)
    end = np.array([INF] * 2 + [15.526922797033329] * 4)
    seen, work = Seen(np.array(x), np.array(p), start, end), []
    look = proof._look

    def counted(*args):
        work.append(look(*args))
        return work[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proof, "_look", counted)
        found = proof.answer(sp.Weibull, seen)
    assert found.exists is None and "was not settled" in found.why
    # (a round of cuts counts as ``_A_ROUND`` at least)
    assert sum(done for _, done in work) < proof._MOST / 10


def test_a_height_without_an_end_is_cut_by_the_slope_too():
    """It was once cut by the height alone, without end."""
    x = [2.93465, 4.87063, 6.5151, 9.95866, 11.57042, 11.70027]
    x += [20.6915, 21.30803, 21.97772]
    p = [0.48828, 0.1, 0.1, 0.2, 0.4, 1, 0.54207, 0.58597, 0.85226]
    start = np.array([-INF] + [4.23134] * 5 + [19.79408] * 3)
    end = np.array([3.0] + [14.23134] * 5 + [22.79408] * 3)
    seen = Seen(np.array(x), np.array(p), start, end)
    found = proof.answer(sp.Weibull, seen)
    assert found.exists is True
    assert found.squares == pytest.approx(0.43399, abs=1e-4)


NEW_ONE = {"tl": [0, 6.821, 6.821, 2.204, 2.204, 2.204]}


def test_a_limit_that_hides_the_rest_is_still_warned_of():
    """The lowest known has the unit watched from new failing at once and an
    even hazard for the others. The fit came back without a word."""
    x = [1.642, 7.898, 7.721, 2.349, 2.277, 2.362]
    with pytest.warns(UserWarning, match="without a late entry .tl. failing"):
        model = sp.Weibull.fit(x, how="MSE", **NEW_ONE)
    assert model.maximum_exists is None


def test_it_is_given_up_early_where_that_limit_is_the_lowest():
    x = [0.669, 1.857, 1.89, 1.719, 1.905, 1.943]
    x += [9.717, 9.319, 9.751, 9.118, 9.748]
    tl = [-INF] + [1.675] * 5 + [8.878] * 5
    tr = [1.357] + [INF] * 5 + [9.835] * 5
    plane = proof._Plane(
        proof.windowed_points(sp.Gumbel, *points_of(x, tl=tl, tr=tr))
    )
    work, look = [], proof._look

    def counted(*args):
        work.append(look(*args))
        return work[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proof, "_look", counted)
        assert proof.lowest(plane.points) is None
    assert sum(done for _, done in work) < 2e5


@pytest.mark.parametrize("end", [300, 1000, 1e6])
def test_an_end_far_out_changes_nothing(end):
    """The bends were once lost where the hazard at the end is infinite, and
    the look ran out of work."""
    x = [100.03, 97.69, 93.65, 91.81, 101.04, 101.78, 99.86, 100.54]
    seen = points_of(x, tr=end)
    found = proof.answer(sp.Gumbel, seen)
    assert found.exists is True
    np.testing.assert_allclose(found.params, [100.02156897, 3.11528779])


def test_the_bottom_of_a_steep_valley_is_reached():
    """Where ``h`` is large the steps are along its log."""
    x = [1.0, 20.0, 20.5, 21.0, 21.4, 21.8]
    points = proof.windowed_points(sp.Gumbel, *points_of(x, tl=0.5, tr=40))
    plane, best = proof._Plane(points), proof.lowest(points)
    h, beta = best.at
    assert best.alone and h > 1 and beta > 5
    for by in (0.5, 0.8, 1.25, 2.0):
        # (along the valley, and off it)
        there = proof._polished(plane, (h**by, beta * by))
        assert plane.squares(*there) <= best.value * (1 + 1e-9)


@pytest.mark.parametrize(
    "name, x, c, tl, tr",
    [
        (
            "Gumbel",
            [0.945, 3.212, 2.938, 2.355, 2.076, 2.054, 2.045, 2.064],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [-INF] + [1.391] * 4 + [2.04] * 3,
            [INF] + [3.246] * 4 + [2.117] * 3,
        ),
        (
            "Weibull",
            [1.069, 3.558, 3.494, 2.234, 2.142],
            [0, 1, 0, 0, 0],
            [0] + [1.85] * 4,
            [INF] + [4.121] * 4,
        ),
    ],
)
def test_a_law_next_to_the_limit_of_new_units_is_not_the_best(
    name, x, c, tl, tr
):
    """The lowest limit has an even hazard next to 0 and some chance for the
    unit watched from new. The other limits were looked at without it, and a
    law beside it, with a slope of 1e-10, was called the best."""
    with pytest.warns(UserWarning, match="failing at once or never"):
        model = getattr(sp, name).fit(x, c=c, tl=tl, tr=tr, how="MSE")
    assert model.maximum_exists is None
    assert model.maximum_check().status != "proven"
    points = proof.windowed_points(
        getattr(sp, name), *points_of(x, c=c, tl=tl, tr=tr)
    )
    plane = proof._Plane(points)
    least, h = proof._along_a_side(plane, 1)
    assert not proof._off_the_limits(plane, least)
    # (the squares rise from there, and no other limit is as low)
    assert plane.squares(h, 1e-3) > least
    assert proof._nearest_limit(points, points_of(x, c=c, tl=tl, tr=tr))[
        0
    ] == pytest.approx(least)


def test_a_fit_that_ends_in_a_step_is_warned_of():
    with pytest.warns(UserWarning, match="all of its mass at 2.244"):
        model = sp.Weibull.fit(
            [2.236, 2.244, 3.124],
            c=[1, 0, 0],
            tl=[0, 0, 2.889],
            tr=[2.375, 2.375, INF],
            how="MSE",
        )
    assert model.maximum_exists is None


@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "GumbelLEV"])
def test_no_fit_is_called_the_best_that_is_not_below_every_limit(name):
    """Units watched from new beside others, and the limits of Theorem 35
    worked out on their own, densely."""
    rng = np.random.default_rng([35, len(name)])
    dist, seen_all = getattr(sp, name), set()
    for _ in range(40):
        count = int(rng.integers(3, 7))
        x = np.sort(rng.uniform(2, 5, count))
        lone = np.arange(count) < rng.integers(1, count)
        start = np.where(lone, 0.0, x - rng.uniform(0.1, 1, count))
        end = np.where(rng.random(count) < 0.5, INF, x + rng.random(count))
        end = np.where(lone, INF, end)
        p = rng.random(count)
        if name != "Weibull":
            start = np.where(lone, -INF, start)
        if name == "GumbelLEV":
            x, start, end = -x, -end, -start
        answer = proof.answer(dist, Seen(x, p, start, end), 400_000)
        seen_all.add(answer.exists)
        if answer.exists is not True:
            continue
        y, a, b = (
            np.log([x, start, end])
            if name == "Weibull"
            else (np.array([x, start, end]))
        )
        q = p
        if name == "GumbelLEV":
            y, a, b, q = -y, -b, -a, 1 - p
        free = np.isneginf(a)
        # even hazards, beside units that fail at once
        rate = np.logspace(-6, 6, 4000)[:, None]
        with np.errstate(all="ignore"):
            F = np.expm1(-rate * (y - a)) / np.expm1(-rate * (b - a))
            share = np.where(np.isinf(b), 0.0, (y - a) / (b - a))
        F = np.where(free, 1.0, F)
        # ... or next to none, beside units with one chance for all
        one = np.linspace(0, 1, 4001)[:, None]
        level = np.where(free, one, share)
        # ... and every step
        steps = [
            np.where(y == at, np.mean(q[y == at]), 1.0 * (y > at)) for at in y
        ]
        for laws in (F, level, np.array(steps)):
            least = np.min(np.sum((laws - q) ** 2, axis=1))
            assert answer.squares < least
    assert True in seen_all


@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "Normal"])
@pytest.mark.parametrize("count", [400, 520])
def test_ages_far_apart_still_name_the_limit(name, count):
    """Ages from 2 to 1e15. Measured from the last one the others were the
    same number: the Gumbel ended next to an even hazard without a word, and
    the Normal was called nearer than every limit. With more than 500 ages no
    fit named any limit but a step."""
    spread = np.random.default_rng(1).weibull(0.6, count)
    x = 2 * np.exp(np.r_[spread, 34.0])
    with pytest.warns(
        UserWarning, match="same at every|same hazard at|one over the"
    ):
        model = getattr(sp, name).fit(x, tl=2, how="MSE")
    assert model.maximum_exists is not True
    assert model.maximum_check().status != "proven"


def test_the_spans_of_points_are_from_the_ages_as_given():
    """At a range of 1e15 the distances 0.5 and 0.25 are not lost."""
    x, a, b = np.array([3, 1e15]), np.array([2.5, 2]), np.array([3.25, 2e15])
    for name in ("Gumbel", "GumbelLEV", "Weibull"):
        points = proof.windowed_points(getattr(sp, name), x, [0.2, 0.7], a, b)
        ends = [x - a, b - x, b - a]
        if name == "Weibull":
            ends = [np.log(x / a), np.log(b / x), np.log(b / a)]
        if name == "GumbelLEV":
            # (turned round)
            ends = ends[1], ends[0], ends[2]
        for own, wanted in zip((points.since, points.till, points.span), ends):
            np.testing.assert_allclose(own * points.wide, wanted, rtol=1e-14)
    # ages a second apart, in seconds since 1970
    x, a = np.array([1.7e9, 1.7e9 + 5]), np.array([1.7e9 - 1, 1.7e9])
    points = proof.windowed_points(sp.Weibull, x, [0.2, 0.7], a, [INF, INF])
    wanted = np.array([float(-np.log1p(-1 / 1.7e9)), np.log1p(5 / 1.7e9)])
    np.testing.assert_allclose(points.since * points.wide, wanted, rtol=1e-13)


def test_no_tilt_is_as_near_only_where_that_was_shown():
    """The nearest tilt was known to seven digits, and the fit was held
    against it to nine: a Logistic next to a tilt that was not met was called
    nearer than every limit."""
    seen = Seen(
        np.array(
            [0.19455904403093283, 0.5393659748448193, 0.5393704592425302]
        ),
        np.array([0.3462772752635134, 0.5111771515047678, 0.39642667987668]),
        np.array([0.1945400600540149, 0.5393637505786343, -INF]),
        np.array([0.1945872890750829, INF, 0.5393718613135459]),
    )
    edge = edges.nearest_edge(sp.Logistic, seen, 0.38121002603)
    assert not edge.none_as_near
    assert edge.squares == pytest.approx(0.38121002602, abs=1e-11)
    assert "exponential" in edge.what
    assert edges.nearest_edge(sp.Logistic, seen, 0.3812).none_as_near


def test_the_nearest_tilt_at_every_scale():
    """Against a dense look of its own."""
    rng, shown = np.random.default_rng(77), 0
    rate = np.logspace(-16, 4, 20_001)[:, None]
    for _ in range(60):
        count = int(rng.integers(2, 6))
        scale = 10 ** rng.uniform(0, rng.choice([0.5, 3, 12]), count)
        x = 1 + rng.random(count) * scale
        a = np.where(rng.random(count) < 0.3, -INF, x - rng.random() * scale)
        b = np.where(np.isinf(a), x + scale, x + rng.random(count) * scale)
        b = np.where(np.isfinite(a) & (rng.random(count) < 0.4), INF, b)
        p, reached = rng.random(count), rng.uniform(0, 0.6)
        edge = edges.nearest_edge(sp.Normal, Seen(x, p, a, b), reached)
        with np.errstate(all="ignore"):
            down = np.expm1(-rate * (x - a)) / np.expm1(-rate * (b - a))
            up = np.exp(-rate * (b - x)) * down
        F = np.r_[np.where(np.isinf(a), 1, down), np.where(b < INF, up, 0)]
        least = np.min(np.sum((F - p) ** 2, axis=1))
        shown += edge.none_as_near
        assert least > reached or not edge.none_as_near
        if reached > least:
            assert edge.squares <= least * (1 + 1e-6) + 1e-12
    assert shown > 5


def test_the_same_look_is_made_once(monkeypatch):
    made = []

    def counted(*args, **keywords):
        made.append(args)
        return lowest(*args, **keywords)

    lowest = proof.lowest
    monkeypatch.setattr(proof, "lowest", counted)
    proof._looked_up.cache_clear()
    model = sp.Weibull.fit([3.1, 4.7, 5.9, 8.3], tl=2.5, how="MSE")
    assert model.maximum_exists and model.maximum_check().status == "proven"
    assert len(made) == 1
    # (and what it gave cannot be changed by who asked)
    seen = points_of([3.1, 4.7, 5.9, 8.3], tl=2.5)
    proof.answer(sp.Weibull, seen).params[:] = 0
    assert np.all(proof.answer(sp.Weibull, seen).params > 0)
    assert len(made) == 1


@pytest.mark.parametrize("name", ["LogNormal", "LogLogistic"])
def test_an_inspection_from_age_0_hides_no_limit(name):
    # The age 0 has no log: the limits were all "no number", and passed over
    dist = getattr(sp, name)
    x, n = [[0, 2], [2, 4], [4, 6], [6, 7.9]], [10, 9, 8, 12]
    with pytest.warns(UserWarning, match="No best"):
        model = dist.fit(x, n=n, tr=8, how="MSE")
    assert model.maximum_exists is None
    seen = seen_points(dist, model.data, 0.0)
    assert seen.x[0] == 0
    late = Seen(*(v[1:] for v in seen))
    found, same = (edges.nearest_edge(dist, s, 0.0) for s in (seen, late))
    assert found.squares == pytest.approx(same.squares, rel=1e-9)
    assert found.what == same.what


def test_ages_that_differ_in_their_last_digits_are_one():
    """0.1 + 0.2 is the next number after 0.3, and no law can be told at a
    place between them."""
    x = [0.1 + 0.2, 0.3, 0.7, 1.1, 1.5, 2, 2.2]
    assert x[0] != x[1]
    model = sp.Weibull.fit(x, tl=0.05, how="MSE")
    assert model.maximum_exists and model.maximum_check().status == "proven"
    seen = points_of(x, tl=0.05)
    points = proof.windowed_points(sp.Weibull, *seen)
    assert points.y.size == 6 and points.finest > 0.01
    # (not where that would take one out of its window)
    ages, start = np.array([x[0], 0.3, 1]), np.array([0.3, 0, 0])
    late = Seen(ages, np.array([0.2, 0.3, 0.5]), start, np.full(3, INF))
    assert proof.windowed_points(sp.Weibull, *late).y.size == 3


@pytest.mark.parametrize(
    "name, x",
    [
        ("Gumbel", [2, 2.5, 5e16, 1e17]),
        ("Weibull", [1, 1 + 3e-14, 2, 3]),
        ("Exponential", [1, 1 + 3e-14, 2, 3]),
    ],
)
def test_ages_too_near_each_other_for_steep_laws(name, x):
    """2 and 2.5 are one number, measured from 1e17. A family with one slope
    has no steep laws, and is looked at all the same."""
    dist, seen = getattr(sp, name), points_of(x, tl=0.5)
    assert proof.windowed_points(dist, *seen).finest < 1e-13
    found = proof.answer(dist, seen)
    if name == "Exponential":
        assert found.exists is True
    else:
        assert found.exists is None and "too near each other" in found.why
        assert found.limit is not None


@pytest.mark.parametrize(
    "name", ["Weibull", "Gumbel", "GumbelLEV", "Exponential", "Rayleigh"]
)
def test_the_bottom_near_a_fit(name):
    """What is done for more ages than are looked at as the fit is made: the
    search can stop a few digits short."""
    dist, seen = getattr(sp, name), points_of([3.1, 4.7, 5.9, 8.3], tl=2.5)
    best = proof.answer(dist, seen)
    assert best.exists
    near = proof.bottom_near(dist, seen, best.params * (1 + 2e-4))
    np.testing.assert_allclose(near, best.params, rtol=1e-7)
    assert proof.bottom_near(sp.Gamma, seen, [1, 1]) is None
    assert proof.bottom_near(dist, seen, best.params * np.nan) is None


def test_a_fit_to_many_ages_is_the_best():
    x = 1 + 10 * np.random.default_rng(1).weibull(1.5, 510)
    for dist in (sp.Exponential, sp.Weibull):
        model = dist.fit(x, tl=1, how="MSE")
        assert model.maximum_check().status == "proven"


@pytest.mark.parametrize(
    "x, c, options",
    [
        # (no failure at all, and the one failure at the end of its window)
        ([2.0, 4.0, 7.0], [1, 1, 1], dict(tr=9)),
        ([2.9, 6.3, 8.6], [1, 1, 0], dict(tl=2.5, tr=8.6)),
    ],
)
@pytest.mark.parametrize(
    "name", ["Weibull", "Exponential", "Rayleigh", "Gumbel", "GumbelLEV"]
)
def test_points_that_are_all_0_have_a_limit(name, x, c, options):
    """No law has a chance of 0 at an age inside its window: the fit tends to
    one that has, or to as near as its family comes to it."""
    with pytest.warns(UserWarning, match="No best"):
        model = getattr(sp, name).fit(x, c=c, how="MSE", **options)
    assert not model.maximum_exists


@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "Normal"])
@pytest.mark.parametrize("n", [[20, 20, 1], [4, 1, 4], [1, 1, 1]])
def test_ages_all_but_the_same_are_fitted_as_one(name, n):
    """The fit, its limits and its check are all of the data with one age."""
    dist, some = getattr(sp, name), dict(tl=0.15, how="MSE")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = dist.fit([0.1 + 0.2, 0.3, 1], n=n, **some)
        one = dist.fit([0.3, 1], n=[n[0] + n[1], n[2]], **some)
    assert two.maximum_exists == one.maximum_exists
    assert two.maximum_check().status == one.maximum_check().status
    for model in (two, one):
        seen = seen_points(dist, model.data, 0.0)
        assert seen.x.tolist() == [0.3, 1]
    # (not where that would take one out of its window, or make a range none)
    late = points_of([0.1 + 0.2, 0.3, 1], tl=[0.3, 0.1, 0.1])
    assert np.unique(late.x).size == 3


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh", "Weibull"])
def test_failures_at_the_ends_of_their_windows_alone_are_refused(name):
    """Every law is as near to them: the start of the search was returned."""
    data = dict(x=[5, 5, 9, 9], tl=[1, 1, 6, 6], tr=[5, 5, 9, 9])
    with pytest.raises(ValueError, match=f"say nothing of the {name}"):
        getattr(sp, name).fit(**data, how="MSE")


def test_a_steep_fit_to_many_ages_gives_no_warning_of_numpy():
    x = np.r_[1 + np.random.default_rng(1).weibull(2, 510), 1e3, 1e4]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp.Gumbel.fit(x, tl=0.5, how="MSE")


def test_an_inspection_from_0_to_the_end_of_the_window_is_refused():
    """The chance is 0 at 0 and 1 at the end, whatever the distribution; not
    where the family has a chance at 0."""
    for dist in (sp.Exponential, sp.Rayleigh):
        with pytest.raises(ValueError, match="say nothing of the"):
            dist.fit([[0, 5], [0, 5]], tr=5, how="MSE")
    model = quiet(sp.Poisson, [0, 0, 3], tr=3)
    assert np.isfinite(model.params).all()


@pytest.mark.parametrize("name", ["Gumbel", "Logistic", "Weibull"])
def test_one_age_of_failure_written_in_two_ways(name):
    """The likelihood has no maximum there, and the start from it is left
    out: an IndexError came out of numdifftools."""
    ages = dict(x=[0.3, 0.1 + 0.2, 1], c=[0, 0, 1], tl=0.1)
    with pytest.warns(UserWarning, match="No best"):
        model = getattr(sp, name).fit(**ages, how="MSE")
    assert not model.maximum_exists


def test_a_look_that_goes_out_without_end_gives_no_warning_of_numpy():
    x = [1.217, 1.321, 4.796, 7.038, 7.888, 8.264, 8.782]
    c, n = [0, 1, 0, 1, 0, 1, 0], [4, 5, 3, 4, 4, 4, 4]
    near = [v * (1 - 1e-9) for v in x]
    start = [0.609, near[1], 0.609, *near[3:]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        model = sp.GumbelLEV.fit(x, c=c, n=n, tl=start, how="MSE")
    assert model.maximum_exists is None


def test_the_three_functions_to_the_last_digits():
    """``log((1 - exp(-t)) / t)`` and its two slopes, held against exact sums
    of fractions: by a short form near 0, where the plain one cancels."""
    from fractions import Fraction
    from math import factorial

    def sums(t):
        # (1 - exp(-t)) / t = a and its slopes: sums of (-t)^k / (k + 1)!
        t, terms = Fraction(t), range(60)
        a = sum((-t) ** k / factorial(k + 1) for k in terms)
        b = sum(-k * (-t) ** (k - 1) / factorial(k + 1) for k in terms[1:])
        c = sum(
            k * (k - 1) * (-t) ** (k - 2) / factorial(k + 1) for k in terms[2:]
        )
        # log(a) = 2 artanh((a - 1) / (a + 1))
        z = (a - 1) / (a + 1)
        log = 2 * sum(z ** (2 * k + 1) / (2 * k + 1) for k in range(25))
        return float(log), float(b / a), float(c / a - (b / a) ** 2)

    for t in (1e-9, 9.9e-6, 1.1e-5, 1e-3, 0.099, 0.11, 0.249, 0.251, 0.7, 2.0):
        at = np.array([t])
        found = proof._log_share(at), proof._slope(at), proof._bend(at)
        for value, true in zip(found, sums(t)):
            assert abs(value[0] - true) < 1.2e-14, t


def test_an_answer_says_whether_it_rests_on_the_limits():
    """Theorem 36 for what the look over every law shows, and 36c for what
    takes the limits: that there is no best, and that there is one where
    another law is nearly as near."""
    x, late, inf = np.array([5.6, 5.7, 12.3]), np.full(3, 4.5), np.full(3, INF)
    seen = Seen(x, np.array([0.1, 0.51, 0.77]), late, inf)
    found = proof.answer(sp.Weibull, seen)
    assert found.exists is True and found.by_limits
    points = proof.windowed_points(sp.Weibull, *seen)
    assert proof._nearest_limit(points, seen)[0] > found.squares
    held = proof.held_against(sp.Weibull, seen, found.squares)
    assert held.exists and held.by_limits
    seen = seen._replace(p=np.array([0.1, 0.3, 0.77]))
    found = proof.answer(sp.Weibull, seen)
    assert found.exists is True and not found.by_limits
    # a step passes through every point
    seen = seen._replace(p=np.array([0.0, 0.3, 1.0]))
    found = proof.answer(sp.Weibull, seen)
    assert found.exists is False and found.by_limits


def test_a_slope_left_along_a_limit_is_held_against_the_one_up_from_it():
    """Theorem 36c, part 1: that the squares bend up all over does not show
    that they rise from a limit, where they still fall along it."""

    class Bowl:
        """Second derivatives 1 and 1, and the mixed one 1/2."""

        points = proof.windowed_points(
            sp.Weibull,
            [4, 6, 9],
            [0.2, 0.5, 0.8],
            np.full(3, 2),
            np.full(3, 99),
        )

        def __init__(self, along):
            self.along = along

        def slopes(self, h, beta):
            bends = np.array([[1.0, 1.0, 0.5, 0.5]])
            return np.zeros(1), np.array([[self.along, 0.1]]), bends

    at = np.array([1.0, 0.0])
    wide = proof._valley(Bowl(0.0), at)[0]
    near = proof._valley(Bowl(0.2), at)[0]
    # (by the slope up alone: 0.1 is more than 1/2 of half the side)
    assert wide[0] > 0.2 > near[0] > 0
