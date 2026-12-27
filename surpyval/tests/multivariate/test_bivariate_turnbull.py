"""The bivariate Turnbull estimate (``BivariateTurnbull``).

References, none of which uses the estimate's own algorithms:

- the maximal intersections by brute force: which rows hold each of a set
  of points that meets every place the rows' ends make;
- the maximum by a general constrained optimiser (scipy's SLSQP) over the
  brute-force support, and the certificate worked out row by row;
- the range over every maximum by listing the vertices of the set;
- ``Turnbull`` where one series says nothing, or is one time for all;
- the empirical joint survival with no censoring;
- examples worked by hand;
- recovery of a Clayton copula's joint survival from inspected pairs.
"""

import itertools
import json
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval import multivariate as mv
from surpyval.multivariate import (
    BivariateTurnbull,
    Dabrowska,
    MultivariateSurpyvalData,
)


def _fit(lower, upper, n=None, **kwargs):
    """The fit to the boxes ``(lower, upper]`` (exact where equal), its
    warnings dropped."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    c = np.full(lower.shape, 2)
    c[np.isneginf(lower)] = -1
    c[np.isposinf(upper)] = 1
    c[lower == upper] = 0
    x = np.where(c == -1, upper, lower)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BivariateTurnbull.fit(x, c=c, n=n, xl=lower, xr=upper, **kwargs)


def _random(rng, N, m):
    """``N`` boxes on the whole times below ``2 m``, every kind of
    censoring in each series, many ends tied."""
    lower = rng.integers(0, m, (N, 2)).astype(float)
    upper = lower + rng.integers(1, m, (N, 2))
    kind = rng.choice(4, (N, 2), p=[0.25, 0.2, 0.2, 0.35])
    upper = np.where(kind == 0, lower, upper)
    upper = np.where(kind == 1, np.inf, upper)
    lower = np.where(kind == 2, -np.inf, lower)
    return lower, upper


def _holds(lower, upper, points):
    """Whether row ``i`` holds point ``j``, by the definition."""
    p = points[None]
    a, b = lower[:, None], upper[:, None]
    return np.where(a == b, p == a, (p > a) & (p <= b)).all(axis=2)


def _brute(lower, upper):
    """``{rows: rectangle}`` of the maximal intersections: the largest
    sets of rows that share one of a grid of points (every end and a point
    between each two)."""
    grid = []
    for d in range(2):
        ends = np.unique(np.concatenate([lower[:, d], upper[:, d]]))
        ends = ends[np.isfinite(ends)]
        ends = ends if len(ends) else np.zeros(1)
        between = (ends[1:] + ends[:-1]) / 2
        grid.append(
            np.concatenate([[ends[0] - 1], ends, between, [ends[-1] + 1]])
        )
    points = np.array(list(itertools.product(*grid)))
    held = _holds(lower, upper, points)
    sets = {frozenset(np.flatnonzero(col)) for col in held.T} - {frozenset()}
    out = {}
    for s in sets:
        if any(s < other for other in sets):
            continue
        rows = sorted(s)
        out[s] = tuple(zip(lower[rows].max(axis=0), upper[rows].min(axis=0)))
    return out


@pytest.mark.parametrize("seed", range(150))
def test_the_rectangles_are_the_maximal_intersections(seed):
    rng = np.random.default_rng(seed)
    lower, upper = _random(rng, rng.integers(1, 13), rng.integers(2, 9))
    model = _fit(lower, upper)
    found = sorted(
        tuple(map(tuple, rectangle)) for rectangle in model.rectangles.tolist()
    )
    assert found == sorted(_brute(lower, upper).values())


@pytest.mark.parametrize("seed", range(40))
def test_the_masses_reach_the_maximum_a_general_optimiser_finds(seed):
    rng = np.random.default_rng(1000 + seed)
    N = int(rng.integers(3, 11))
    lower, upper = _random(rng, N, 6)
    n = rng.integers(1, 4, N)
    model = _fit(lower, upper, n)
    assert model.maximum == "verified"
    cliques = list(_brute(lower, upper))
    A = np.array([[i in s for s in cliques] for i in range(N)], dtype=float)
    K = len(cliques)

    def neg_ll(p):
        return -float(n @ np.log(np.maximum(A @ p, 1e-300)))

    def slope(p):
        return -(n / np.maximum(A @ p, 1e-300)) @ A

    best = min(
        minimize(
            neg_ll,
            start,
            jac=slope,
            bounds=[(0, 1)] * K,
            constraints={"type": "eq", "fun": lambda p: p.sum() - 1},
            options={"maxiter": 1000, "ftol": 1e-13},
        ).fun
        for start in rng.dirichlet(np.ones(K), 3)
    )
    assert model.log_likelihood >= -best - 1e-6
    # (SLSQP's sum of masses holds to about 1e-9)
    assert model.log_likelihood == pytest.approx(-best, abs=1e-6)
    # The certificate, row by row, at the brute-force rectangles
    order = [tuple(map(tuple, r)) for r in model.rectangles.tolist()]
    p = np.array(
        [model.mass[order.index(_brute(lower, upper)[s])] for s in cliques]
    )
    assert p.sum() == pytest.approx(1, abs=1e-12)
    D = -slope(p) / n.sum()
    assert D.max() <= 1 + 1e-9
    assert model.gap == pytest.approx(max(D.max() - 1, 0) * n.sum(), abs=1e-10)


def _vertices(A, u):
    """The vertices of ``{p >= 0 : A p = u}``: every basic solution."""
    K = A.shape[1]
    r = np.linalg.matrix_rank(A)
    out = []
    for cols in itertools.combinations(range(K), r):
        B = A[:, cols]
        if np.linalg.matrix_rank(B) < r:
            continue
        p = np.zeros(K)
        p[list(cols)] = np.linalg.lstsq(B, u, rcond=None)[0]
        if p.min() > -1e-9 and np.abs(A @ p - u).max() < 1e-9:
            out.append(p)
    return np.array(out)


def test_masses_the_data_do_not_determine():
    # Two horizontal bars and two vertical ones: each crossing is a maximal
    # intersection, and each bar needs half the probability, so the
    # crossings on a diagonal have the same mass, anything from 0 to 1/2
    lower = [[0, 0], [0, 2], [0, 0], [2, 0]]
    upper = [[3, 1], [3, 3], [1, 3], [3, 3]]
    c = np.full((4, 2), 2)
    with pytest.warns(UserWarning, match="do not determine 4 of the 4"):
        model = BivariateTurnbull.fit(
            np.array(lower, float), c=c, xl=np.array(lower), xr=np.array(upper)
        )
    assert model.maximum == "verified"
    assert not model.unique and not model.identified.any()
    np.testing.assert_allclose(model.mass, 0.25, atol=1e-9)
    np.testing.assert_allclose(
        model.mass_range(), np.tile([0, 0.5], (4, 1)), atol=1e-9
    )
    # Past (1, 1) lies the top right crossing alone, whole; past (0.5, 0.5)
    # the others only in part; each series' own survival is determined
    pts = [[1, 1], [0.5, 0.5], [1, -np.inf], [-np.inf, 1.0]]
    np.testing.assert_allclose(
        model.sf_range(pts),
        [[0, 0.5], [0, 1], [0.5, 0.5], [0.5, 0.5]],
        atol=1e-9,
    )
    np.testing.assert_allclose(model.sf(pts), [0.25, 1, 0.5, 0.5], atol=1e-9)
    assert "4 not determined by the data" in repr(model)


def _some_not_unique(count):
    found = []
    for seed in range(10_000):
        rng = np.random.default_rng(seed)
        lower, upper = _random(rng, 9, 6)
        model = _fit(lower, upper)
        if not model.unique:
            found.append((lower, upper, model))
        if len(found) == count:
            break
    return found


def test_the_range_is_the_extremes_over_every_maximum():
    q = np.array([[1, 1], [2, 3], [3.5, 2], [0.5, 4], [2, -np.inf], [5, 5]])
    for lower, upper, model in _some_not_unique(12):
        A = np.array(
            [
                _brute_holds(lower[i], upper[i], model.rectangles)
                for i in range(len(lower))
            ],
            dtype=float,
        )
        corners = _vertices(A, A @ model.mass)
        assert len(corners) > 1
        np.testing.assert_allclose(
            model.mass_range(),
            np.column_stack([corners.min(axis=0), corners.max(axis=0)]),
            atol=1e-7,
        )
        np.testing.assert_array_equal(
            model.identified, np.ptp(corners, axis=0) < 1e-7
        )
        # Where each mass lies: at a point just inside either end
        a, b = model.rectangles[..., 0], model.rectangles[..., 1]
        first = np.where(a == b, a, np.where(np.isinf(a), -1e9, a + 1e-9))
        last = np.where(np.isinf(b), 1e9, b)
        for on, low, high in (("sf", first, last), ("ff", last, first)):
            values = []
            for at in (low, high):
                past = (
                    (at[None] > q[:, None])
                    if on == "sf"
                    else (at[None] <= q[:, None])
                ).all(axis=2)
                values.append(past @ corners.T)
            np.testing.assert_allclose(
                model.sf_range(q, on=on),
                np.column_stack(
                    [values[0].min(axis=1), values[1].max(axis=1)]
                ),
                atol=1e-7,
            )


def _brute_holds(lower, upper, rectangles):
    """Whether the box of one row holds each rectangle."""
    a, b = rectangles[..., 0], rectangles[..., 1]
    inside = np.where(
        lower == upper,
        (a == lower) & (b == upper),
        np.where(a == b, (a > lower) & (b <= upper), a >= lower)
        & (b <= upper),
    )
    return inside.all(axis=1)


def test_unique_agrees_with_the_vertices():
    some = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        lower, upper = _random(rng, 8, 5)
        model = _fit(lower, upper)
        A = np.array(
            [
                _brute_holds(lower[i], upper[i], model.rectangles)
                for i in range(len(lower))
            ],
            dtype=float,
        )
        if A.shape[1] > 9:
            continue
        corners = _vertices(A, A @ model.mass)
        assert model.unique == (np.ptp(corners, axis=0).max() < 1e-6), seed
        some += not model.unique
    assert some  # (both answers were met)


@pytest.mark.parametrize("trivial", ["nothing known", "one time for all"])
@pytest.mark.parametrize("series", [0, 1])
@pytest.mark.parametrize("seed", range(5))
def test_with_one_series_trivial_it_is_turnbull(seed, series, trivial):
    rng = np.random.default_rng(50 + seed)
    N = 40
    T = rng.weibull(1.5, N) * 10
    width = rng.integers(1, 6, N)
    kind = rng.choice(4, N, p=[0.2, 0.2, 0.2, 0.4])
    a = np.floor(T / width) * width
    b = a + width
    a, b = np.where(kind == 2, -np.inf, a), np.where(kind == 1, np.inf, b)
    exact = np.round(T)
    a, b = np.where(kind == 0, exact, a), np.where(kind == 0, exact, b)
    n = rng.integers(1, 3, N)
    lower, upper = np.full((N, 2), 7.0), np.full((N, 2), 7.0)
    if trivial == "nothing known":
        lower[:], upper[:] = -np.inf, np.inf
        upper[::2] = np.inf
    lower[:, series], upper[:, series] = a, b
    model = _fit(lower, upper, n)
    c = np.select([kind == 0, kind == 1, kind == 2], [0, 1, -1], 2)
    x = np.column_stack([np.where(kind == 2, b, a), np.where(kind == 1, a, b)])
    # The masses' own survival, not Turnbull's default, the Fleming-Harrington
    # curve of its expected counts
    one = sp.Turnbull.fit(
        x=x,
        c=c,
        n=n,
        turnbull_estimator="Kaplan-Meier",
        tol=1e-12,
        max_iter=20_000,
    )
    assert model.unique  # (as one lifetime's masses always are)
    q = np.linspace(-1, 30, 400)
    q = np.concatenate([q, np.unique(x[np.isfinite(x)])])
    q = q[q <= one.x.max()]
    np.testing.assert_allclose(
        model.margins[series].sf(q), one.sf(q), atol=1e-6
    )
    # The survival at the start and the end of each piece
    pts = np.full((len(one.x), 2), -np.inf)
    pts[:, series] = one.x
    low, high = model.sf_range(pts).T
    at = one.bounds[1:][: len(one.x)]
    np.testing.assert_array_equal(at, one.x)
    np.testing.assert_allclose(high, one.sf(one.x), atol=1e-6)
    assert (low <= high + 1e-12).all()


@pytest.mark.parametrize("seed", range(3))
def test_uncensored_is_the_empirical_joint_survival(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 8, (30, 2)).astype(float)
    n = rng.integers(1, 4, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = BivariateTurnbull.fit(x, n=n)
    assert model.unique and model.maximum == "verified"
    q = rng.uniform(0, 9, (100, 2))
    q[:30] = x  # (at the exact times too)
    past = (x[None] > q[:, None]).all(axis=2) @ n / n.sum()
    by = (x[None] <= q[:, None]).all(axis=2) @ n / n.sum()
    np.testing.assert_allclose(model.sf(q), past, atol=1e-10)
    np.testing.assert_allclose(model.ff(q), by, atol=1e-10)
    # Nothing is left open
    np.testing.assert_allclose(
        model.sf_range(q), np.column_stack([past, past]), atol=1e-10
    )
    np.testing.assert_allclose(model.sf(q), Dabrowska.fit(x, n=n).sf(q))


def test_where_intervals_meet_exact_times():
    # (1, 2] holds an exact 2 and not an exact 1, as for one lifetime
    lower = [[1, 1], [2, 2], [1, 1]]
    upper = [[2, 2], [2, 2], [1, 1]]
    model = _fit(lower, upper)
    assert model.rectangles.tolist() == [
        [[1.0, 1.0], [1.0, 1.0]],
        [[2.0, 2.0], [2.0, 2.0]],
    ]
    np.testing.assert_allclose(model.mass, [1 / 3, 2 / 3], atol=1e-10)


def test_every_row_right_censored_leaves_mass_past_the_last_time():
    model = _fit([[1, 2], [3, 1]], [[np.inf] * 2] * 2)
    assert model.rectangles.tolist() == [[[3.0, np.inf], [2.0, np.inf]]]
    assert model.sf([100.0, 100.0]) == 1
    np.testing.assert_array_equal(model.sf_range([100.0, 100.0]), [0, 1])
    np.testing.assert_array_equal(model.sf_range([3.0, 2.0]), [1, 1])


def test_order_and_counts():
    # The reported maximum is the same one, where there are many
    q = np.random.default_rng(8).uniform(0, 12, (30, 2))
    for lower, upper, _ in _some_not_unique(6):
        rng = np.random.default_rng(len(lower))
        N = len(lower)
        n = rng.integers(1, 4, N)
        model = _fit(lower, upper, n)
        order = rng.permutation(N)
        other = _fit(lower[order], upper[order], n[order])
        np.testing.assert_allclose(other.mass, model.mass, atol=1e-7)
        rows = np.repeat(np.arange(N), n)
        each = _fit(lower[rows], upper[rows])
        np.testing.assert_allclose(each.sf(q), model.sf(q), atol=1e-7)
        np.testing.assert_allclose(
            each.sf_range(q), model.sf_range(q), atol=1e-6
        )


def _inspected(rng, copula, N, visits=4, end=20.0):
    """Pairs from ``copula``, each lifetime seen only at its unit's own
    ``visits`` inspections, at uniform times before ``end``."""
    T = copula.random(N, random_state=rng)
    seen = np.sort(rng.uniform(0, end, (N, 2, visits)), axis=2)
    seen = np.concatenate(
        [np.zeros((N, 2, 1)), seen, np.full((N, 2, 1), np.inf)], axis=2
    )
    k = (seen < T[..., None]).sum(axis=2)[..., None]
    lower = np.take_along_axis(seen, k - 1, axis=2)[..., 0]
    upper = np.take_along_axis(seen, k, axis=2)[..., 0]
    return lower, upper


def test_recovers_a_copula_from_inspected_pairs():
    # Set before the first run: 40 data sets at each size, three points,
    # the mean range must hold the truth to within 3 standard errors, and
    # the error of its middle must fall with the sample
    truth = mv.Clayton.from_params(
        [2.0],
        [sp.Weibull.from_params([10, 2]), sp.Weibull.from_params([12, 3])],
    )
    q = np.array([[5.0, 7.0], [8.0, 10.0], [12.0, 13.0]])
    s = truth.sf(q)
    rmse = {}
    for N in (50, 200):
        rng = np.random.default_rng(20261224)
        ranges = np.array(
            [_fit(*_inspected(rng, truth, N)).sf_range(q) for _ in range(40)]
        )
        mean = ranges.mean(axis=0)
        se = ranges.std(axis=0, ddof=1) / np.sqrt(40)
        assert (mean[:, 0] - 3 * se[:, 0] <= s).all(), (N, mean, se, s)
        assert (mean[:, 1] + 3 * se[:, 1] >= s).all(), (N, mean, se, s)
        middle = ranges.mean(axis=2)
        rmse[N] = np.sqrt(np.mean((middle - s) ** 2))
    assert rmse[200] < rmse[50], rmse
    assert rmse[200] < 0.08, rmse


def _pairs(seed=4, N=30):
    lower, upper = _random(np.random.default_rng(seed), N, 8)
    exact = (lower == upper).any(axis=1)
    return lower[~exact], upper[~exact]


def test_bootstrap_bounds():
    lower, upper = _pairs()
    model = _fit(lower, upper)
    q = np.array([[2.0, 3.0], [4.0, 1.0], [5.0, -np.inf]])
    for on in ("sf", "ff"):
        kw = dict(on=on, n_boot=40, random_state=3)
        both = model.cb(q, **kw)
        assert both.shape == (3, 2)
        assert (both[:, 0] <= both[:, 1]).all()
        # An end is the one-sided bound at half the level
        for j, side in enumerate(("lower", "upper")):
            np.testing.assert_allclose(
                model.cb(q, bound=side, alpha_ci=0.025, **kw), both[:, j]
            )
    assert model.cb(q[0], n_boot=10, random_state=1).shape == (2,)
    np.testing.assert_array_equal(
        model.cb(q[0], n_boot=10, random_state=1),
        model.cb(q[:1], n_boot=10, random_state=1)[0],
    )
    with pytest.raises(ValueError, match="cube root"):
        model.cb(q, method="wald")
    with pytest.raises(ValueError, match="critical value"):
        model.cb(q, method="lr")


def test_a_search_that_stops_early_says_so():
    lower, upper = _pairs()
    # (the helper drops warnings, so the fit is made here)
    x = np.where(np.isneginf(lower), upper, lower)
    c = np.select([np.isneginf(lower), np.isposinf(upper)], [-1, 1], 2)
    with pytest.warns(UserWarning, match="verified maximum.*raise max_iter"):
        model = BivariateTurnbull.fit(x, c=c, xl=lower, xr=upper, max_iter=1)
    assert model.maximum == "unverified"
    # Its certificate is still true
    best = _fit(lower, upper)
    assert best.log_likelihood > model.log_likelihood
    assert best.log_likelihood <= model.log_likelihood + model.gap
    with pytest.raises(ValueError, match="max_iter"):
        _fit(lower, upper, max_iter=0)


def test_right_censoring_alone_points_to_dabrowska():
    rng = np.random.default_rng(1)
    x = rng.weibull(2, (30, 2))
    c = np.zeros((30, 2), int)
    c[:7, 0] = 1
    with pytest.warns(UserWarning, match="7 of the 30.*Dabrowska.fit"):
        BivariateTurnbull.fit(x, c=c)
    # Both or neither censored: no line, and no warning of one
    c[:7] = 1
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        BivariateTurnbull.fit(x, c=c)
    assert not [w for w in said if "inconsistent" in str(w.message)]


def test_exact_in_one_series_and_censored_in_the_other():
    x = np.array([[1.0, 2.0], [3.0, 1.0], [2.5, 2.0], [2.5, 4.0]])
    c = np.array([[0, 2], [2, 2], [0, 2], [0, 1]])
    xl, xr = x - 1, x + 1
    # The exact 2.5 is shared; the exact 1 is one unit's own
    with pytest.warns(UserWarning, match="1 of the 4 units.*c=2, with xl"):
        BivariateTurnbull.fit(x, c=c, xl=xl, xr=xr)


def test_refusals():
    x = np.array([[1.0, 2.0], [3.0, 1.0]])
    t = np.zeros((2, 2, 2))
    t[..., 1] = np.inf
    with pytest.raises(ValueError, match="truncated.*Clayton"):
        BivariateTurnbull.fit(x, t=t)
    with pytest.raises(ValueError, match="truncated"):
        BivariateTurnbull.fit(MultivariateSurpyvalData(x, t=t))
    with pytest.raises(ValueError, match="have 3 series"):
        BivariateTurnbull.fit(np.ones((4, 3)))
    with pytest.raises(ValueError, match="not both"):
        BivariateTurnbull.fit(MultivariateSurpyvalData(x), c=[0, 0])
    df = pd.DataFrame(np.hstack([x, x - 1]), columns=["a", "b", "ta", "tb"])
    with pytest.raises(ValueError, match="truncated .tl_cols"):
        BivariateTurnbull.fit_from_df(
            df, x_cols=["a", "b"], tl_cols=["ta", "tb"]
        )


def test_margins():
    lower, upper = _pairs()
    model = _fit(lower, upper)
    t = np.array([[1.0, 4.0], [6.0, np.nan]])
    for d, margin in enumerate(model.margins):
        pts = np.full((2, 2, 2), -np.inf)
        pts[..., d] = t
        np.testing.assert_array_equal(margin.sf(t), model.sf(pts))
        np.testing.assert_array_equal(margin.ff(t), 1 - model.sf(pts))
        np.testing.assert_array_equal(margin.sf_range(t), model.sf_range(pts))
        assert margin.sf_range(3.0).shape == (2,)
        assert f"series {d}" in repr(margin)


def test_the_data_object_gives_the_fit_of_its_arrays():
    lower, upper = _pairs()
    x = np.where(np.isneginf(lower), upper, lower)
    c = np.select([np.isneginf(lower), np.isposinf(upper)], [-1, 1], 2)
    data = MultivariateSurpyvalData(
        x, c=c, xl=lower, xr=upper, names=("pump", "motor")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = BivariateTurnbull.fit(data)
    np.testing.assert_array_equal(model.mass, _fit(lower, upper).mass)
    np.testing.assert_array_equal(model.c, c)
    assert "pump" in repr(model)


def test_saved_and_read_back():
    lower, upper = _pairs()
    model = _fit(lower, upper)
    text = json.dumps(model.to_dict(), allow_nan=False)
    again = sp.from_dict(json.loads(text))
    assert type(again) is type(model)
    q = np.random.default_rng(0).uniform(0, 12, (30, 2))
    np.testing.assert_array_equal(again.sf(q), model.sf(q))
    np.testing.assert_allclose(again.sf_range(q), model.sf_range(q))
    np.testing.assert_array_equal(again.identified, model.identified)
    assert again.maximum == model.maximum == "verified"
    assert again.gap == model.gap and again.maximum_gap == model.maximum_gap
    np.testing.assert_array_equal(
        again.cb(q[:2], n_boot=5, random_state=1),
        model.cb(q[:2], n_boot=5, random_state=1),
    )


def test_plot():
    pytest.importorskip("matplotlib").use("Agg")
    lower, upper = _pairs()
    ax = _fit(lower, upper).plot()
    assert ax.get_title() == "Joint survival (Bivariate Turnbull)"


# -- the proof of the maximum ------------------------------------------------
def _exact_excess(model, lower, upper, n):
    """The certificate in exact arithmetic, over every point where the rows'
    ends could put any mass (not the fit's own rectangles)."""
    A = np.array(
        [[i in s for s in _brute(lower, upper)] for i in range(len(lower))]
    )
    mass = [Fraction(float(p)) for p in model.mass]
    middle = [
        tuple(
            b if np.isfinite(b) else (a + 1 if np.isfinite(a) else 0.0)
            for a, b in rectangle
        )
        for rectangle in model.rectangles.tolist()
    ]
    held = _holds(lower, upper, np.array(middle))
    u = [
        sum((p for p, h in zip(mass, row) if h), Fraction(0)) / sum(mass)
        for row in held
    ]
    slopes = [
        sum(Fraction(int(n[i])) / u[i] for i in np.flatnonzero(column))
        for column in A.T
    ]
    return max(slopes) - int(n.sum())


@pytest.mark.parametrize("most", [3, 1000, 100000])
@pytest.mark.parametrize("seed", range(8))
def test_the_gap_covers_the_exact_one(seed, most):
    rng = np.random.default_rng(7100 + seed)
    N = int(rng.integers(3, 14))
    lower, upper = _random(rng, N, 6)
    n = rng.integers(1, most, N)
    model = _fit(lower, upper, n)
    assert model.maximum == "verified"
    assert model.gap <= model.maximum_gap <= 1e-6
    assert _exact_excess(model, lower, upper, n) <= model.maximum_gap


def test_too_many_units_are_not_said_to_be_proven():
    """The rounding of the certificate grows with the number of units: past
    some 10 million it is above the 0.000001 that is promised."""
    lower = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    upper = np.array([[2.0, 2.0], [3.0, 3.0], [4.0, 1.0]])
    model = _fit(lower, upper, np.full(3, 10**9))
    assert model.maximum == "not proven" and model.maximum_gap is None


def test_a_search_out_of_steps_is_not_proven():
    lower, upper = _random(np.random.default_rng(3), 12, 6)
    model = _fit(lower, upper, max_iter=1)
    assert model.maximum == "unverified" and model.maximum_gap is None
