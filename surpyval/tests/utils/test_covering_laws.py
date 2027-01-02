"""The bounds of ``covering_laws`` against the likelihood itself at random
points: every plane is above it, the second derivative and the slopes are
within what is said of them. (Seeds fixed before the first run; the same checks
on many more samples are in the research notes.)"""

from fractions import Fraction

import numpy as np
import pytest

from surpyval.utils.covering_laws import LAWS, _normal_hazard, natural


def rows(seed, law, kind, units=8, covariates=1):
    """Random rows of every sort, their ages on [0, 1]."""
    rng = np.random.default_rng([seed, 40])
    X = np.column_stack(
        [np.ones(units), np.round(rng.normal(size=(units, covariates)), 2)]
    )
    y = 0.5 * X[:, 1:].sum(1) + 0.6 * rng.logistic(size=units)
    entry, end = np.full(units, -np.inf), np.full(units, np.inf)
    if kind != "ends":
        entry = y - rng.exponential(1.5, units)
    if kind != "late":
        end = y + rng.exponential(1.5, units)
    if kind == "both":
        entry = np.where(rng.random(units) < 0.2, -np.inf, entry)
        end = np.where(rng.random(units) < 0.2, np.inf, end)
    u = rng.random((2, units))
    first = np.where(np.isfinite(entry), entry, y - 1)
    last = np.where(np.isfinite(end), end, y + 1)
    low, high = first + u[0] * (y - first), last - u[1] * (last - y)
    sort = rng.integers(0, 5, units)
    # exact (0, 1), found failed (2), a range (3), still running (4)
    s = np.where(sort == 2, entry, np.where(sort == 3, low, y))
    e = np.where((sort == 2) | (sort == 3), high, np.where(sort == 4, end, y))
    ages = np.concatenate([a[np.isfinite(a)] for a in (entry, s, e, end)])
    ends = [(a - ages.min()) / np.ptp(ages) for a in (entry, s, e, end)]
    return LAWS[law](X, *ends, np.ones(units)), rng


CASES = [
    (law, kind)
    for law in ("logit", "cloglog", "probit")
    for kind in ("late", "ends", "both")
]


def each_plane_is_above(one, rng, cells=30):
    """The planes of a law with one row, on random cells, some of whose
    corners are directions and some at ``b = 0``. How many were asked."""
    d, asked = one.X.shape[1] + 1, 0
    T = rng.normal(size=(cells, d + 1, d))
    T *= np.exp(1.5 * rng.normal(size=(cells, 1, 1)))
    fin = rng.random((cells, d + 1)) < rng.choice([0.5, 1.0], size=(cells, 1))
    fin[:, 0] = True
    # (some corners and directions with b = 0)
    T[..., -1] = np.abs(T[..., -1]) * (rng.random((cells, d + 1)) < 0.75)
    mu, b = (T[..., :-1] @ one.G.T)[..., one.g], T[..., -1]
    weight = rng.dirichlet(np.ones(d + 1) * 0.7, cells)
    weight /= np.where(fin, weight, 0).sum(1)[:, None]
    mix = rng.dirichlet(np.ones(d + 1) * 0.5, (cells, 40))
    whole = np.sum(mix * fin[:, None], -1, keepdims=True)
    out = mix * np.exp(3 * rng.normal(size=(cells, 40, 1)))
    mix = np.where(fin[:, None], mix / whole, out)
    points = np.einsum("ckv,cvd->ckd", mix, T).reshape(-1, d)
    with np.errstate(all="ignore"):
        planes = one.ceilings(mu, b, fin, weight)
        value = one.value(points).reshape(cells, 40)
        noise = one.noise(points).reshape(cells, 40)
    known = np.isfinite(value) & (points[:, -1] > 0).reshape(cells, 40)
    for plane in planes:
        there = known & (np.abs(plane) < 1e100).all(1)[:, None]
        above = np.einsum("ckv,cv->ck", mix, plane) - value + noise
        assert np.min(above[there], initial=0.0) >= 0
        asked += int(there.sum())
    return asked


@pytest.mark.parametrize("law, kind", CASES)
@pytest.mark.parametrize("seed", [0, 1])
def test_a_plane_is_above_the_likelihood_on_its_cell(law, kind, seed):
    every, rng = rows(seed, law, kind)
    parts = every.X, every.l, every.s, every.e, every.r, every.n
    for i in range(len(every.n)):
        # each row by itself: in a sum one row's fault can hide
        each_plane_is_above(LAWS[law](*(v[[i]] for v in parts)), rng)


INF = np.inf


@pytest.mark.parametrize(
    "law, ages",
    [
        # the factor T^2 / q of the hazard over a range was left out once
        ("probit", (0.1, 0.3, 0.9, INF)),
        ("probit", (-INF, -INF, 0.9, INF)),
        # and the constant that goes with log b, of a unit found failed that
        # was watched from the start in a window that ends
        ("cloglog", (-INF, -INF, 0.5, 0.9)),
        # a range that starts where its window does
        ("cloglog", (0.2, 0.2, 0.6, 0.9)),
    ],
)
def test_the_rows_that_a_plane_was_once_below(law, ages):
    rng = np.random.default_rng([3, 40])
    row = [np.array([v]) for v in ages]
    one = LAWS[law](np.array([[1.0, 0.7]]), *row, np.ones(1))
    assert each_plane_is_above(one, rng, 150) > 1000


def test_the_normal_hazard_to_the_last_digits():
    mpmath = pytest.importorskip("mpmath")
    z = np.r_[np.linspace(-8, 45, 107), 5.000001]
    h, _, slope = _normal_hazard(z)
    with mpmath.workdps(60):
        for x, h0, slope0 in zip(z.tolist(), h, slope):
            chance = mpmath.erfc(mpmath.mpf(x) / mpmath.sqrt(2)) / 2
            exact = mpmath.npdf(mpmath.mpf(x)) / chance
            assert abs(h0 / exact - 1) < 1e-13
            assert abs(slope0 - exact * (exact - x)) < 1e-13


@pytest.mark.parametrize("law, kind", CASES)
def test_the_second_derivative_is_below_its_bound(law, kind):
    M, rng = rows(2, law, kind)
    for _ in range(4):
        at = np.r_[rng.normal(size=2) * 2, np.exp(rng.normal())]
        at = natural(at) if law == "probit" else at
        S = np.diag(0.15 * np.r_[1, 1, at[-1]])
        # (over a wide region the Normal has none: the tail left out of its
        # integrals could come in)
        R, above = 1.0, M.above(at, S, 1.0)
        while above is None and R > 1e-4:
            R, S = R / 4, S / 4
            above = M.above(at, S, 1.0)
        assert above is not None
        for _ in range(15):
            w = rng.normal(size=3)
            w *= rng.random() / np.linalg.norm(w)
            with np.errstate(all="ignore"):
                least = np.linalg.eigvalsh(above - M.bend(at + S @ w))[0]
            assert least > -1e-5 * np.abs(above).max()


@pytest.mark.parametrize("law, kind", CASES)
def test_the_slopes_are_within_their_ranges(law, kind):
    M, rng = rows(3, law, kind)
    cells, size = 200, len(M.n)
    middle = 4 * rng.normal(size=(cells, 1)) + rng.normal(size=(cells, size))
    width = np.exp(2 * rng.normal(size=(cells, 1)) - 2)
    low = middle - width * rng.random((cells, size))
    high = middle + width * rng.random((cells, size))
    b = np.sort(np.exp(2 * rng.normal(size=(cells, 2))), 1)
    with np.errstate(all="ignore"):
        ends = M.slope_ranges(low, high, b[:, 0], b[:, 1])
        for _ in range(20):
            mu = low + rng.random((cells, size)) * (high - low)
            at = b[:, 0] + rng.random(cells) * (b[:, 1] - b[:, 0])
            slopes = M.slopes(mu, at[:, None])
            lost = 1e-9 * (1 + np.abs(mu) + at[:, None])
            for x, least, most in zip(slopes, ends[::2], ends[1::2]):
                assert np.all((x >= least - lost) & (x <= most + lost))


@pytest.mark.parametrize("law", ["logit", "cloglog"])
@pytest.mark.parametrize("kind", ["late", "ends", "both"])
def test_the_slope_far_out_is_within_its_range(law, kind):
    M, rng = rows(4, law, kind)
    for _ in range(10):
        way = M.G @ rng.normal(size=2)
        side = np.broadcast_to(np.sign(way), (30, len(way)))
        near = -6 * rng.random(side.shape)
        b = np.sort(np.exp(rng.normal(size=(30, 2))), 1)
        with np.errstate(all="ignore"):
            least, most = M.tails(side, near, b[:, 0], b[:, 1])
            minus = near - 3 * rng.exponential(size=near.shape)
            at = b[:, 0] + rng.random(30) * (b[:, 1] - b[:, 0])
            slope = M.slopes((-minus * side)[:, M.g], at[:, None])[0]
        slope = M._by_group(slope) * side / np.exp(minus)
        known = np.isfinite(least) & np.isfinite(most)
        slope, least, most = slope[known], least[known], most[known]
        lost = 1e-9 * (1 + np.abs(least) + np.abs(most))
        lost = lost + 1e-14 / np.exp(minus[known])
        assert np.all((slope >= least - lost) & (slope <= most + lost))


def test_the_logistic_likelihood_in_exact_numbers():
    # odds of whole numbers: z = log 2 at 0 and log 6 at 1 (b = log 3), a
    # unit that entered at 0 and failed between there and 1
    law = LAWS["logit"](
        np.ones((1, 1)), *(np.array([v]) for v in (0.0, 0.0, 0.5, 1.0)), [1.0]
    )
    at = np.array([np.log(2.0), np.log(3.0)])
    survives = [1 / (1 + 2 * 3.0**v) for v in (0.0, 0.5, 1.0)]
    assert survives[0] == pytest.approx(float(Fraction(1, 3)))
    chance = (survives[0] - survives[1]) / (survives[0] - survives[2])
    assert law.value(at)[0] == pytest.approx(np.log(chance), abs=1e-14)


def test_slopes_have_no_bound_where_the_spread_goes_on_for_ever():
    # watched from the start: the hazard grows without end with b
    row = [np.array([v]) for v in (-INF, 0.1011, 0.1011, 0.6281)]
    M = LAWS["cloglog"](np.ones((1, 1)), *row, np.ones(1))
    low, high = np.array([[-2.14]]), np.array([[INF]])
    with np.errstate(all="ignore"):
        ends = M.slope_ranges(low, high, np.array([1.299]), np.array([INF]))
        slopes = M.slopes(np.array([[10.806]]), np.array([[3.639]]))
    for x, least, most in zip(slopes, ends[::2], ends[1::2]):
        assert least <= x <= most
