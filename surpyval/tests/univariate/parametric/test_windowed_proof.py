"""A ceiling on a truncated likelihood over every member of a family of a place
and a spread (``fitters.windowed_proof``): each bound against random members,
the shares against 60 digits, and what is proven against a separate search.

The seeds were fixed before any result was seen.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters import windowed_gompertz as wg
from surpyval.univariate.parametric.fitters import windowed_proof as wp
from surpyval.univariate.parametric.fitters._windowed_laws import (
    LAWS,
    LOGISTIC,
    NORMAL,
    SMALLEST,
    Units,
    shares,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

# (one of the ``tests`` extra, which a plain install does not have)
mp = pytest.importorskip("mpmath")

INF = np.inf
SEVEN = (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
)


def sample(rng, most=8):
    """Rows of every kind, on a few ages, in windows of every kind."""
    ages = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 9.0])
    rows = []
    size = int(rng.integers(2, most + 1))
    while len(rows) < size:
        tl = rng.choice([-INF, -INF, 0.0, 1.0, 2.0, 4.0])
        tr = rng.choice([INF, INF, 3.0, 5.0, 7.0, 9.0])
        inside = ages[(ages > tl) & (ages <= tr)]
        if not (tl < tr and inside.size):
            continue
        c = int(rng.choice([0, 0, 1, -1, 2]))
        low = high = float(rng.choice(inside))
        if c in (1, -1) and high == tr:
            continue
        if c == 2:
            ends = np.unique(np.r_[inside, max(tl, 0.0)])
            if ends.size < 2:
                continue
            low, high = np.sort(rng.choice(ends, 2, replace=False))
        rows.append((low, high, c, int(rng.integers(1, 4)), tl, tr))
    low, high, c, n, tl, tr = np.array(rows).T
    return sp.SurpyvalData(
        x=np.column_stack([low, high]),
        c=c.astype(int),
        n=n.astype(int),
        tl=tl,
        tr=tr,
    )


def problem(dist, data):
    """The two problems, one the mirror image of the other, that a proof on
    ``data`` looks at; ``None`` where there is nothing to prove."""
    rows = tm.truncated_rows(dist, data)
    if rows is None or not len(rows.n):
        return None
    name, logs = tm._FAMILIES[type(dist).__name__][:2]
    scaled = tm._scaled(rows, logs)
    if not scaled.wide > 0:
        return None
    units, law = wp._units(scaled), LAWS[name]
    if name == "largest":
        units, law = units.mirrored(), SMALLEST
    if law is SMALLEST:
        up, low = 1.5 if np.isfinite(units.l).all() else 3.25, 2.0
    else:
        up = low = 6.0 if law is NORMAL else 2.0
    p = wp._Problem(law, units, up)
    return p, wp._Problem(p.mirror, units.mirrored(), low)


# The shares, and their slopes
# ----------------------------


def in_digits(name, a, b, row):
    """The share of ``row``, ``(p, q, l, r, exact)``, and its slopes in ``a``
    and ``b``, by mpmath."""

    def above(z):
        if name == "normal":
            return mp.ncdf(-z)
        if name == "logistic":
            return 1 / (1 + mp.exp(z))
        if name == "smallest":
            return mp.exp(-mp.exp(z))
        return -mp.expm1(-mp.exp(-z))

    def below(z):
        if name == "smallest":
            return -mp.expm1(-mp.exp(z))
        if name == "largest":
            return mp.exp(-mp.exp(-z))
        return above(-z)

    def log_density(z):
        if name == "normal":
            return -z * z / 2 - mp.log(2 * mp.pi) / 2
        if name == "logistic":
            return -z - 2 * mp.log1p(mp.exp(-z))
        z = z if name == "smallest" else -z
        return z - mp.exp(z)

    def slope(z):
        if name == "normal":
            return -z
        if name == "logistic":
            return -mp.tanh(z / 2)
        return -mp.expm1(z) if name == "smallest" else mp.expm1(-z)

    def mass(u, v):
        ends = [(y, a * y + b) for y in (u, v) if np.isfinite(y)]
        if not ends:
            return mp.mpf(0), mp.mpf(0), mp.mpf(0)
        if len(ends) == 1:
            ((y, z),) = ends
            whole = above(z) if y == u else below(z)
            sign = [-1 if y == u else 1]
        else:
            upper = ends[0][1] + ends[1][1] > 0
            one, two = (above, above) if upper else (below, below)
            whole = one(ends[0][1]) - two(ends[1][1])
            whole, sign = abs(whole), [-1, 1]
        density = [k * mp.exp(log_density(z)) for k, (_, z) in zip(sign, ends)]
        return (
            mp.log(whole),
            sum(g * y for g, (y, _) in zip(density, ends)) / whole,
            sum(density) / whole,
        )

    p, q, l, r, exact = row  # noqa: E741
    window = mass(l, r)
    if exact:
        z = a * p + b
        part = mp.log(a) + log_density(z), 1 / a + slope(z) * p, slope(z)
    else:
        part = mass(p, q)
    return [u - v for u, v in zip(part, window)]


def a_row(rng):
    """``(p, q, l, r, exact)``, some ends close together."""
    ages = np.sort(rng.integers(0, 2**20, 4)) / 2**20
    if rng.random() < 0.3:
        ages[1] = min(ages[0] + 2.0 ** -int(rng.integers(8, 20)), 1.0)
        ages.sort()
    l, p, q, r = (float(v) for v in ages)  # noqa: E741
    l = -INF if rng.random() < 0.3 else l  # noqa: E741
    r = INF if rng.random() < 0.3 else r
    kind = int(rng.integers(4))
    if kind == 0:
        q = p
    elif kind == 1:
        q = r
    elif kind == 2:
        p = l
    says = (p > l or q < r) and p < q
    return (p, q, l, r, kind == 0) if says or kind == 0 else None


@pytest.mark.parametrize("name", list(LAWS))
def test_the_shares_are_right_to_the_digits_they_say(name):
    """In value and slopes, near the mode and far out: within a sixth of the
    rounding that the proof allows for."""
    rng = np.random.default_rng([20261226, 1, list(LAWS).index(name)])
    done = 0
    while done < 250:
        row = a_row(rng)
        a = float(np.exp(rng.uniform(-9, 7)))
        b = float(
            rng.choice(
                [
                    -a * rng.uniform(-0.3, 1.3),
                    rng.choice([-1, 1]) * np.exp(rng.uniform(-3, 8)),
                    3.0 * rng.normal(),
                ]
            )
        )
        extreme = name in ("smallest", "largest")
        far = max(abs(b), abs(a + b))
        if row is None or not row[2] < row[3] or (extreme and far > 100):
            continue
        p, q, l, r, exact = row  # noqa: E741
        lengths = [
            np.array([0.0 if u == v else v - u])
            for u, v in ((l, p), (p, q), (q, r), (l, r))
        ]
        units = Units(
            *(np.array([v]) for v in (p, q, l, r)),
            np.ones(1),
            np.array([exact]),
            *lengths,
        )
        with np.errstate(all="ignore"):
            found = shares(LAWS[name], units, np.array([a]), np.array([b]))
        with mp.workdps(60 + int(far if extreme else 0)):
            right = in_digits(name, mp.mpf(a), mp.mpf(b), row)
            if not all(mp.isfinite(v) for v in right):
                continue
            off = [
                float(abs(v - float(w[0, 0])))
                for v, w in zip(right, found[:3])
            ]
        allowed = wp._ROUNDING / 4.0
        assert off[0] <= allowed * found.off[0, 0], (name, a, b, row)
        slopes = allowed * found.slope_off[0, 0]
        assert max(off[1:]) <= slopes, (name, a, b, row)
        done += 1


# Each bound against random members
# ---------------------------------


def log_likelihoods(p, a, b):
    """At least the log-likelihood of members, by the last digits."""
    found = shares(p.law, p.units, np.ravel(a), np.ravel(b))
    return (found.value - wp._ROUNDING * found.off) @ p.units.n


def holds(p, a, b, top):
    value = log_likelihoods(p, a, b)
    known = np.isfinite(value) & ~np.isnan(top)
    assert (value <= np.broadcast_to(top, value.shape))[known].all()
    return int(np.sum(known & np.isfinite(top)))


def inside(rng, boxes):
    """A point of each box, some on its sides."""
    at = rng.random((2, len(boxes)))
    at = np.where(rng.random(at.shape) < 0.3, np.round(at), at)
    at = np.clip(at, 1e-6, 1.0 - 1e-9)
    x1, x2, y1, y2 = boxes.T
    return x1 + (x2 - x1) * at[0], y1 + (y2 - y1) * at[1]


def a_stretch(rng, size, end, zero):
    """Ends of stretches from 0 to about ``end``, a share from 0 itself."""
    low = np.where(rng.random(size) < zero, 0.0, end * rng.random(size))
    return low, low + (end - low) * rng.random(size) ** 2


SIZE = 60


def look_at_the_tail(rng, p):
    """Boxes in the tail of ``p``, members of them, and a far one."""
    start = 25.0 * rng.random(SIZE) ** 2
    start = np.where(rng.random(SIZE) < 0.3, 0.0, start)
    end = start + np.exp(rng.uniform(-6, 1.5, SIZE))
    if p.law is NORMAL:
        low, high = a_stretch(rng, SIZE, (end / p.up) ** 2, 0.5)
        boxes = np.column_stack([start, end, low, high])
        h, k = inside(rng, boxes)
        a, b = np.sqrt(k), h / np.sqrt(k)
        found = wp._tail_of_normal(p, boxes)
        edge = h, np.full(SIZE, 1e-9)
        edge = np.sqrt(edge[1]), h / np.sqrt(edge[1])
    elif p.law is SMALLEST:
        low, high = a_stretch(rng, SIZE, end * np.exp(-p.up), 0.5)
        boxes = np.column_stack([start, end, low, high])
        h, a = inside(rng, boxes)
        b = np.log(h / a)
        found = wp._tail_by_rate(p, boxes)
        edge = np.full(SIZE, 1e-7), np.log(h / 1e-7)
    else:
        low, high = a_stretch(rng, SIZE, np.exp(-p.up), 0.5)
        boxes = np.column_stack([start, end, low, high])
        a, e = inside(rng, boxes)
        b = -np.log(e)
        found = wp._tail_by_slope(p, boxes)
        edge = a, np.full(SIZE, 18.0)
    tail = b >= p.up
    count = holds(p, a[tail], b[tail], found.top[tail])
    # (next to the edge is as good as on it)
    down = found.down
    if down is not None:
        down = down & tail & (boxes[:, 0] > 0) & (boxes[:, 2] == 0)
        lower = log_likelihoods(p, a, b)[down]
        assert (lower <= log_likelihoods(p, *edge)[down] + 1e-5).all()
    if p.law in (NORMAL, SMALLEST):
        A = float(np.exp(rng.uniform(0, 4)))
        H = float(np.exp(rng.uniform(1, 7)))
        far = rng.random(SIZE) < 0.8
        h = H * (1.0 + rng.exponential(1.0, SIZE) * far)
        most = h * np.exp(-p.up) if p.law is SMALLEST else h / p.up
        a = np.minimum(A, most) * np.clip(rng.random(SIZE) ** 2, 1e-6, 1)
        b = h / a if p.law is NORMAL else np.log(h / a)
        count += holds(p, a, b, wp._far_tail(p, A, H))
    return count


def look_by_the_mode(rng, p):
    """Steep members, by the place of their mode."""
    ages = np.concatenate(p.units[:4])
    ages = ages[np.isfinite(ages)]
    low = np.r_[rng.uniform(-1, 2, 20), rng.choice(ages, 8)]
    high = low + np.exp(rng.uniform(-6, 0, 28))
    cells = np.column_stack([np.r_[-INF, low, 1.5], np.r_[-0.5, high, INF]])
    count = 0
    for octave in (True, False):
        A = float(np.exp(rng.uniform(0, 6)))
        top = wp._steep_cells(p, A, cells, octave)
        at = rng.random(len(cells))
        at = np.where(rng.random(len(cells)) < 0.4, np.round(at), at)
        far = rng.exponential(1.0, len(cells))
        x = np.where(np.isinf(cells[:, 0]), cells[:, 1] - far, cells[:, 0])
        y = np.where(np.isinf(cells[:, 1]), cells[:, 0] + far, cells[:, 1])
        mode = x + (y - x) * at
        more = rng.random(len(cells)) * (1.0 if octave else 4.0)
        a = A * (1.0 + more * (rng.random(len(cells)) < 0.8))
        count += holds(p, a, -a * mode, top)
    return count


def look_at_the_touching(rng, p):
    touching = wp._touching(p.units)
    if touching is None or p.units.exact.any():
        return 0
    a1 = np.exp(rng.uniform(0, 3, SIZE)) / touching.near
    s1 = 2.0 * rng.normal(size=SIZE)
    s2 = s1 + rng.random(SIZE)
    a = a1 * np.exp(rng.exponential(0.3, SIZE))
    s = s1 + (s2 - s1) * rng.random(SIZE)
    boxes = np.column_stack([a1, 2.0 * a1, s1, s2])
    count = holds(p, a, s - a * touching.c, touching.over(p, boxes))
    A = 5.0 / touching.near
    a = A * np.exp(rng.exponential(0.3, SIZE))
    apart = rng.uniform(-0.5, 0.5, SIZE) * touching.near
    return count + holds(
        p, a, -a * (touching.c + apart), touching.beyond(p, A)
    )


@pytest.mark.parametrize("name", ["Normal", "LogLogistic", "Weibull"])
def test_no_member_is_above_a_ceiling(name):
    """Random boxes, stretches and members, for each of the three laws (a
    ``GumbelLEV`` is the mirror image of a Gumbel)."""
    rng = np.random.default_rng([20261226, 2, SEVEN.index(name)])
    dist = getattr(sp, name)
    counts = np.zeros(4, int)
    with np.errstate(all="ignore"):
        for _ in range(150):
            both = problem(dist, sample(rng))
            if both is None:
                continue
            p = both[0]
            for c in (0.0, float(rng.random())):
                a1 = np.exp(rng.uniform(-4, 5, SIZE))
                a1 = np.where((rng.random(SIZE) < 0.3) & (c == 0), 0, a1)
                a2 = a1 + np.exp(rng.uniform(-7, 1, SIZE)) * (1 + a1 / 4)
                b1 = rng.uniform(-2 - a2 * (1 - c), 2 + a2 * c)
                b2 = b1 + np.exp(rng.uniform(-6, 1.3, SIZE))
                boxes = np.column_stack([a1, a2, b1, b2])
                a, s = inside(rng, boxes)
                found = wp._plane(p, boxes, c)
                counts[0] += holds(p, a, s - a * c, found.top)
                if found.down is not None and found.down.any():
                    down = found.down
                    flat = log_likelihoods(p, 1e-7 + 0 * a, s)[down]
                    lower = log_likelihoods(p, a, s)[down]
                    assert (lower <= flat + 1e-5).all()
            for q in both:
                counts[1] += look_at_the_tail(rng, q)
            counts[2] += look_by_the_mode(rng, p)
            counts[3] += look_at_the_touching(rng, p)
    assert (counts > [10_000, 10_000, 4_000, 200]).all(), counts


# What is proven, against a search
# --------------------------------


def fitted(dist, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(data)


def best_found(dist, data, seed):
    """The highest log-likelihood of a search of its own, on the package's
    likelihood: from the best of 4,000 random members."""
    rng = np.random.default_rng(seed)
    rows = tm.truncated_rows(dist, data)
    logs = tm._FAMILIES[type(dist).__name__][1]
    ends = np.concatenate(rows[:4])
    ends = ends[np.isfinite(ends) & (ends > 0 if logs else True)]
    ends = np.log(ends) if logs else ends
    wide = np.ptp(ends)
    places = rng.uniform(ends.min() - wide, ends.max() + wide, 4000)
    spreads = wide * np.exp(rng.uniform(-5, 2, 4000))
    name = type(dist).__name__
    values = tm.log_likelihood_of(name, rows, places, spreads)
    best = -INF
    for k in np.argsort(-values)[:6]:
        found = minimize(
            lambda u: -tm.log_likelihood_of(name, rows, u[0], np.exp(u[1]))[0],
            [places[k], np.log(spreads[k])],
            method="Nelder-Mead",
            options={"maxfev": 400, "xatol": 1e-8, "fatol": 1e-11},
        )
        best = max(best, -float(found.fun))
    return best


@pytest.mark.parametrize("name", SEVEN)
def test_what_is_proven_agrees_with_a_search(name):
    """On random samples: nothing is above a proven fit, a member that is not
    the best is never proven, and where no maximum is claimed none is found
    above the limit."""
    rng = np.random.default_rng([20261226, 3, SEVEN.index(name)])
    dist = getattr(sp, name)
    seen = {"proven": 0, "none": 0, "open": 0}
    for k in range(40):
        data = sample(rng)
        if tm.truncated_rows(dist, data) is None:
            continue
        try:
            model = fitted(dist, data)
        except NoFiniteMaximumError:
            assert wp.has_maximum(dist, data)[0] is not True
            continue
        exists, why = wp.has_maximum(dist, data)
        found = wp.check_fit(dist, data, model.params)
        search = best_found(dist, data, k)
        value = tm.likelihood_at(dist, data, model.params)
        if found.gap is not None:
            seen["proven"] += 1
            assert exists is True and found.gap <= 1e-6
            assert search <= value + found.gap
            # A member a little lower is not proven
            moved = np.asarray(model.params) * [1.0, 1.02]
            assert tm.likelihood_at(dist, data, moved) < value - 1e-6
            assert wp.check_fit(dist, data, moved).gap is None
        elif exists is False:
            seen["none"] += 1
            assert why and model.maximum == "no finite maximum"
            limit = tm.best_limit(dist, data).log_likelihood
            assert search <= limit + 1e-9 * (1.0 + abs(limit))
        else:
            seen["open"] += 1
            assert exists is None and model.maximum == "no finite maximum"
    assert seen["proven"] >= 15 and seen["open"] <= 2, seen


# Single cases
# ------------


def test_a_lower_peak_is_not_proven():
    """Late entry alone gives a Logistic two peaks, at -29.8649 and -36.5454;
    from the lower one the proof finds a member that is higher."""
    data = sp.SurpyvalData([2, 9, 10], n=[1, 1, 20], tl=[0, 8, 8])
    top = fitted(sp.Logistic, data)
    assert_allclose(top.neg_ll(), 29.86493, atol=1e-5)
    found = wp.check_fit(sp.Logistic, data, top.params)
    assert found.gap == wp.WITHIN and found.why == ""
    low = minimize(
        lambda u: -tm.likelihood_at(sp.Logistic, data, [u[0], np.exp(u[1])]),
        [1.4, 0.64],
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-13},
    )
    params = [low.x[0], np.exp(low.x[1])]
    assert_allclose(low.fun, 36.54536, atol=1e-5)
    found = wp.check_fit(sp.Logistic, data, params)
    assert found.gap is None
    assert tm.likelihood_at(sp.Logistic, data, found.higher) > -36.5453


def test_a_maximum_just_above_ranges_that_touch():
    """Its log-likelihood is 1.3e-7 above that of failures gathered at 2,
    where one range ends and the other starts. There is a maximum, and the
    fit says nothing else. (So low a peak is not told from rounding at the
    fit: it is proven the best on request.)"""
    data = sp.SurpyvalData(
        [[1, 2], [2, 9]], c=[2, 2], n=[3, 3], tl=[1, -INF], tr=[7, 9]
    )
    model = sp.GumbelLEV.fit(data)
    limit = tm.best_limit(sp.GumbelLEV, data)
    assert limit.kind == "one age"
    assert 1e-7 < -model.neg_ll() - limit.log_likelihood < 2e-7
    assert model.maximum == "not proven" and model.maximum_exists is True
    assert model.maximum_check().status == "proven"
    found = wp.check_fit(sp.GumbelLEV, data, model.params)
    assert found.gap is not None
    assert wp.has_maximum(sp.GumbelLEV, data)[0] is True


def test_a_failure_at_the_end_of_its_own_window():
    """A GumbelLEV can have no upper limit then. Here the units still running
    outweigh the failure, there is a maximum, and the fit is proven."""
    data = sp.SurpyvalData(
        x=[5, 3, 6, 9], c=[0, 0, -1, 1], n=[1, 2, 1, 5], tr=[5, INF, INF, INF]
    )
    assert tm.at_own_end(tm.truncated_rows(sp.GumbelLEV, data))
    assert tm.limits_bound(sp.GumbelLEV, data)
    model = fitted(sp.GumbelLEV, data)
    assert wp.check_fit(sp.GumbelLEV, data, model.params).gap is not None
    assert best_found(sp.GumbelLEV, data, 1) <= -model.neg_ll() + 1e-6


def test_ages_far_from_0_and_in_any_unit():
    """What is proven does not depend on the unit of time, nor on where the
    ages of a family on the ages themselves begin."""
    x, tl = np.array([12.0, 30.0, 31.5, 44.0, 45.0]), np.zeros(5) + 10.0
    tr = np.array([50.0, 50.0, 60.0, 60.0, 47.0])
    for name in SEVEN:
        dist = getattr(sp, name)
        shifts = [0.0] if tm._FAMILIES[f"{name}_"][1] else [0.0, 1e6]
        for unit in (1e-6, 1.0, 1e9):
            for shift in shifts:
                data = sp.SurpyvalData(
                    unit * x + shift * unit,
                    tl=unit * tl + shift * unit,
                    tr=unit * tr + shift * unit,
                )
                model = fitted(dist, data)
                found = wp.check_fit(dist, data, model.params)
                known = wp.has_maximum(dist, data)[0]
                assert (found.gap is not None) == known, (name, unit, shift)


@pytest.mark.parametrize("counts", [1, 10**6])
def test_counts_are_units(counts):
    data = sp.SurpyvalData(
        [3, 5, 8, 9], c=[0, 0, 1, 0], n=np.array([2, 3, 1, 2]) * counts,
        tl=[1, 2, 2, 4], tr=[20, 15, INF, 20],
    )  # fmt: skip
    model = fitted(sp.LogLogistic, data)
    found = wp.check_fit(sp.LogLogistic, data, model.params)
    # (with millions of units a fit is that far from its maximum)
    assert found.gap is not None or counts > 1


def test_other_data_and_families_are_not_judged():
    plain = sp.SurpyvalData([1, 2, 3])
    late = sp.SurpyvalData([1, 2, 3], tl=[0.5, 1, 1])
    assert wp.check_fit(sp.Weibull, plain, [2, 1]).why == "not such data"
    assert wp.has_maximum(sp.Weibull, plain) == (None, "not such data")
    assert wp.check_fit(sp.Uniform, late, [2, 1]).why == "not such data"
    assert wp.check_fit(sp.Weibull, late, [np.nan, 1]).gap is None


def test_a_refusal_is_no_maximum():
    """Ranges that only touch at 5, one of them seen through a longer window:
    refused before the search, for the families that can gather there."""
    x, tl, tr = [[1, 5], [5, 9], [2, 8]], [1, 1, 0], [9, 9, INF]
    data = sp.SurpyvalData(x, c=[2, 2, 2], tl=tl, tr=tr)
    for name in (*SEVEN, "Gamma", "BirnbaumSaunders", "InverseGaussian"):
        dist = getattr(sp, name)
        with pytest.raises(NoFiniteMaximumError, match="at 5"):
            dist.fit(data)
    assert wp.has_maximum(sp.Weibull, data)[0] is False


def test_the_logistic_law_is_its_own_mirror_image():
    rng = np.random.default_rng([20261226, 4])
    p, m = problem(sp.Logistic, sample(rng))
    assert p.law is m.law is LOGISTIC
    a, b = np.exp(rng.normal(size=20)), 3 * rng.normal(size=20)
    with np.errstate(all="ignore"):
        assert_allclose(
            log_likelihoods(p, a, b), log_likelihoods(m, a, -a - b), rtol=1e-11
        )


# The Gompertz
# ------------


def gompertz(data):
    """The rows of ``data`` from 0, scaled, as a proof looks at them."""
    rows = wg.rows_from_0(data)
    if not len(rows.n):
        return None
    scaled = tm._scaled(rows, False)
    if not scaled.wide > 0:
        return None
    return wp._Problem(SMALLEST, wp._units(scaled), 0.0)


def test_the_gompertz_shares_are_those_of_the_family():
    rng = np.random.default_rng([20261226, 5])
    done = 0
    while done < 60:
        data = sample(rng)
        rows = wg.rows_from_0(data)
        p = gompertz(data)
        if p is None:
            continue
        scaled = tm._scaled(rows, False)
        first = scaled.middle - scaled.wide / 2.0
        h, a = np.exp(rng.normal()), 6.0 * rng.normal()
        value, in_h, in_a, *_ = (
            v[0] @ p.units.n
            for v in wg._shares(p.units, np.array([[h]]), np.array([[a]]))
        )
        params = wg._params(h, a, first, scaled.wide)
        with np.errstate(all="ignore"):
            right = -sp.Gompertz._neg_ll_func(data, *params, 0.0, 0.0, 1.0)
        assert_allclose(value + scaled.density, right, rtol=1e-8, atol=1e-8)
        step = 1e-5
        for k, slope in ((0, in_h), (1, in_a)):
            ends = [
                wg._shares(
                    p.units,
                    np.array([[h * (1 + (k == 0) * s)]]),
                    np.array([[a + (k == 1) * s]]),
                )[0][0]
                @ p.units.n
                for s in (-step, step)
            ]
            by = 2 * step * (h if k == 0 else 1.0)
            near = (ends[1] - ends[0]) / by
            assert_allclose(slope, near, rtol=1e-5, atol=1e-4)
        done += 1


def test_no_gompertz_is_above_a_ceiling():
    """With a hazard that falls: boxes, and what lies beyond them."""
    rng = np.random.default_rng([20261226, 6])
    count = 0

    def under(p, h, a, top):
        value, _, _, off, _ = wg._shares(p.units, h[:, None], a[:, None])
        value = (value - wp._ROUNDING * off) @ p.units.n
        known = np.isfinite(value)
        assert (value <= np.broadcast_to(top, value.shape))[known].all()
        return int(known.sum())

    with np.errstate(all="ignore"):
        for _ in range(250):
            p = gompertz(sample(rng))
            if p is None:
                continue
            u = p.units
            h1 = 60.0 * rng.random(SIZE) ** 3 * (rng.random(SIZE) > 0.2)
            h2 = h1 + np.exp(rng.uniform(-6, 2, SIZE))
            a2 = -15.0 * rng.random(SIZE) ** 2 * (rng.random(SIZE) > 0.2)
            a1 = a2 - np.exp(rng.uniform(-6, 1, SIZE))
            boxes = np.column_stack([h1, h2, a1, a2])
            h, a = inside(rng, boxes)
            count += under(p, h, a, wg._box_bounds(p, boxes).top)
            A = float(np.exp(rng.uniform(0, 4)))
            ends = (np.isfinite(u.q) | np.isfinite(u.r)) & (u.late > 0)
            a = -A * np.exp(rng.exponential(0.5, SIZE))
            h = np.exp(rng.uniform(-6, 9, SIZE))
            count += under(p, h, a, wg._beyond(u, A, ends))
            H = float(np.exp(rng.uniform(0, 6)))
            ages = np.where(np.isfinite(u.p), u.p, 0.0)
            top = wg._beyond(u, H * np.exp(-A * ages), u.late > 0)
            h = H * np.exp(rng.exponential(0.5, SIZE))
            count += under(p, h, -A * rng.random(SIZE), top)
    assert count > 30_000


def test_a_gompertz_is_proven_or_a_better_one_found():
    """Against a search of many starts, on the package's likelihood."""
    rng = np.random.default_rng([20261226, 7])
    seen = {"proven": 0, "not": 0}
    for _ in range(30):
        data = sample(rng, most=6)
        try:
            model = fitted(sp.Gompertz, data)
        except NoFiniteMaximumError:
            continue
        found = wp.check_fit(sp.Gompertz, data, model.params)
        if found.gap is None:
            seen["not"] += 1
            assert model.maximum == "no finite maximum" or found.why
            continue
        seen["proven"] += 1

        def neg_ll(u):
            params = u[0] / 9.0, np.exp(u[1]) / 9.0
            with np.errstate(all="ignore"):
                value = sp.Gompertz._neg_ll_func(data, *params, 0.0, 0.0, 1.0)
            return float(np.nan_to_num(value, nan=1e300, posinf=1e300))

        best = min(
            minimize(
                neg_ll,
                rng.normal(size=2) * [4.0, 2.0],
                method="Nelder-Mead",
                options={"maxfev": 300, "fatol": 1e-10},
            ).fun
            for _ in range(8)
        )
        assert best >= model.neg_ll() - found.gap
    assert seen["proven"] > 12, seen


def test_the_higher_of_two_gompertz_peaks():
    """Windows that end for some units only: the search from a growing hazard
    stopped 0.44 below the peak with a falling one."""
    data = sp.SurpyvalData(
        [[5, 5], [3, 3], [5, 5], [4, 4], [2, 6], [1, 1], [5, 5]],
        c=[0, 0, 1, 0, 2, 0, 1],
        n=[2, 3, 2, 3, 1, 1, 1],
        tl=[2, 2, -INF, 2, 2, -INF, 0],
        tr=[9, 9, INF, 5, INF, 5, INF],
    )
    model = fitted(sp.Gompertz, data)
    assert_allclose(model.neg_ll(), 16.0394976, atol=1e-6)
    assert model.params[0] < 0
    assert wp.check_fit(sp.Gompertz, data, model.params).gap is not None
    lower = wp.check_fit(sp.Gompertz, data, [0.59463842, 0.03476467])
    assert lower.gap is None and lower.higher is not None


def test_a_gompertz_whose_units_hardly_ever_fail_is_no_maximum():
    """Units still running late, in windows without an end, are the more
    likely the lower the rate, and the failures are in windows that end."""
    data = sp.SurpyvalData(
        [3, 5, 3, 3], c=[0, 1, -1, 0], n=[3, 3, 1, 1],
        tl=[1, 4, 0, 1], tr=[4, INF, 9, 5],
    )  # fmt: skip
    model = fitted(sp.Gompertz, data)
    assert model.maximum == "no finite maximum"
    found = wp.check_fit(sp.Gompertz, data, model.params)
    assert found.gap is None and found.why == "no higher than a limit"


def test_a_gompertz_on_failures_that_one_age_explains_is_refused():
    data = sp.SurpyvalData([4, 4, 2], c=[0, -1, 1], tl=[1, 2, 0])
    with pytest.raises(NoFiniteMaximumError):
        sp.Gompertz.fit(data)


def test_whether_a_gompertz_has_a_maximum():
    data = sp.SurpyvalData([2, 5, 4], c=[0, 0, 1], tl=[0, 1, 0])
    assert wp.has_maximum(sp.Gompertz, data)[0] is True
    data = sp.SurpyvalData([2, 5, 4], tl=[0, 1, 0], tr=[9, 7, 8])
    assert wp.has_maximum(sp.Gompertz, data) == (None, "")
    model = fitted(sp.Gompertz, data)
    known = wp.has_maximum(sp.Gompertz, data, model.params)[0]
    assert known is (None if model.maximum == "no finite maximum" else True)


def test_a_gompertz_whose_units_fail_at_entry_or_never():
    """The limit as the hazard falls ever faster: with units found failed and
    still running from the start alone it is their best split, and where it
    explains every row there is no maximum."""
    data = sp.SurpyvalData([5, 3, 9], c=[-1, 1, 1], tl=[0, 0, 8])
    limit = wg.limit_of(wg.rows_from_0(data))
    assert limit.kind == "at entry"
    assert_allclose(limit.log_likelihood, -2 * np.log(2))
    # (running before the other was found failed: a member is above it)
    model = fitted(sp.Gompertz, data)
    assert -model.neg_ll() > limit.log_likelihood
    assert wp.has_maximum(sp.Gompertz, data)[0] is None
    assert wp.has_maximum(sp.Gompertz, data, model.params)[0] is True
    data = sp.SurpyvalData([2, 5], c=[-1, 1], tl=[0, 0], tr=[6, INF])
    assert wp.has_maximum(sp.Gompertz, data)[0] is False


def test_no_gompertz_far_out_is_above_its_limits():
    """Members on the way to every edge, against the best limit: a hazard as
    ``e^(a y)`` for a steep ``a`` either way, next to no failures at any
    ``a``, and a large constant hazard.

    Two ages are at least 1/9 apart on the scale of ``a``. So where no limit
    is left some row loses 600/9 or more at a slope of 600, and four others
    gain ``log 700`` at most."""
    rng = np.random.default_rng(27)
    reached = looked = 0
    sizes = np.geomspace(1e-9, 1e2, 80)
    while looked < 150:
        rows = wg.rows_from_0(sample(rng, 5))
        if (rows.exact & (rows.start == rows.tl)).any():
            continue
        with np.errstate(all="ignore"):
            if not len(rows.n) or tm.settled(rows) is False:
                continue
            scaled = tm._scaled(rows, False)
            if not scaled.wide > 0:
                continue
            best = wg.limit_of(rows).log_likelihood - scaled.density
            units = wp._units(scaled)
            ages = np.unique(np.concatenate(units[:4]))
            ages = ages[np.isfinite(ages)]
            members = [(np.array([1e4]), 0.0)]
            for a in (-700.0, -600.0, 600.0, 700.0):
                # (what the hazard sums to from an age on, or up to it)
                h = sizes * abs(a) * np.exp(-a * ages[:, None])
                members.append((h.ravel(), a))
            for a in np.linspace(-60.0, 60.0, 241):
                members.append((np.array([1e-12 * np.exp(-max(a, 0.0))]), a))
            value = -INF
            for h, a in members:
                h = h[(h > 0) & np.isfinite(h)][:, None]
                found = wg._shares(units, h, np.full_like(h, a))[0] @ units.n
                value = max(value, np.nanmax(found, initial=-INF))
        looked += 1
        if best == -INF:
            assert value < -10.0
        else:
            assert value < best + 0.05 * (1.0 + abs(best))
            reached += value > best - 0.05 * (1.0 + abs(best))
    assert reached > 40


# Other families, and zeros
# -------------------------


@pytest.mark.parametrize("name", ["Gamma", "Beta"])
def test_rows_that_leave_a_gamma_or_a_beta_with_a_maximum(name):
    """Where the rows rule every limit out, no member far out in any
    direction is as likely as the best one near the data."""
    rng = np.random.default_rng([20261226, 8, len(name)])
    dist, unit = getattr(sp, name), 0.1 if name == "Beta" else 1.0
    done = 0

    def values(data, u):
        with np.errstate(all="ignore"):
            out = [
                -float(dist._neg_ll_func(data, *np.exp(v), 0.0, 0.0, 1.0))
                for v in u
            ]
        return np.array(out)

    while done < 25:
        drawn = sample(rng)
        data = sp.SurpyvalData(
            x=drawn.x * unit,
            c=drawn.c,
            n=drawn.n,
            tl=drawn.tl * unit,
            tr=drawn.tr * unit,
        )
        known = wp.has_maximum(dist, data)[0]
        if known is not True:
            continue
        done += 1
        near = values(data, rng.normal(size=(150, 2)) * 1.5)
        best = np.nanmax(near)
        # one or both shapes next to 0, the other anywhere
        for far in ([-14.0, 0.0], [0.0, -14.0], [-14.0, -14.0]):
            at = np.tile(far, (25, 1))
            free = np.array(far) == 0
            at[:, free] = rng.uniform(-3, 3, (25, int(free.sum())))
            there = values(data, at)
            assert not (there[np.isfinite(there)] > best).any()
    assert done == 25


def test_a_fit_with_zeros_is_proven_without_them():
    x = [0, 3, 5, 6, 9, 8]
    data = sp.SurpyvalData(
        x, c=[0, 0, 0, 0, 1, 0], n=[2, 1, 2, 1, 1, 1],
        tl=[-INF, 0, 2, 3, 0, 1], tr=[INF, INF, 9, INF, INF, 12],
    )  # fmt: skip
    model = sp.LogLogistic.fit(data, zi=True)
    found = wp.check_fit_with_zeros(
        sp.LogLogistic, data, model.params, model.f0
    )
    assert found.gap is not None and found.gap <= 1e-6
    # another share of zeros is not the best
    other = wp.check_fit_with_zeros(
        sp.LogLogistic, data, model.params, model.f0 + 0.05
    )
    assert other.gap is None
    # a unit found failed by some age may be a zero
    data = sp.SurpyvalData([0, 3, 5], c=[0, 0, -1], tl=[-INF, 1, -INF])
    found = wp.check_fit_with_zeros(sp.LogLogistic, data, [3, 2], 0.3)
    assert found.gap is None and "split" in found.why
