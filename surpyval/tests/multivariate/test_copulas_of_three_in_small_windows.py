"""The likelihood of three series or more where a truncation window, or an
interval, holds next to none of a margin (#2430): against hundreds of digits
or another integral, and the fits and the reasons that it misled."""

import itertools
import warnings

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp, ndtri_exp

import surpyval as sp
from surpyval.multivariate import (
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Joe,
    MultivariateSurpyvalData,
    StudentT,
)
from surpyval.multivariate.parametric.copula import _small_rectangle
from surpyval.multivariate.parametric.copula._scores import _log_diff_ndtr
from surpyval.multivariate.parametric.copula.archimedean_nd import (
    for_axes as archimedean,
)
from surpyval.multivariate.parametric.copula.elliptical_nd import (
    for_axes as elliptical,
)

WEIBULLS = [(1.0, 1.3), (1.1, 0.9), (0.9, 1.0), (1.2, 1.1)]
MARGINS = [sp.Weibull.from_params(list(p)) for p in WEIBULLS]
#: Windows that hold next to nothing: in the middle of the margin, far in
#: either tail, and past a late age alone; and none at all
WINDOWS = {
    "middle": (1.0, 1.0 + 3e-9),
    "late": (40.0, 41.0),
    "late and narrow": (40.0, 40.0 + 1e-6),
    "early": (1e-30, 3e-30),
    "past": (30.0, np.inf),
    "none": (0.0, np.inf),
}
SETS = [
    ("late", "late", "late"),
    ("late", "none", "past"),
    ("early", "early", "early"),
    ("middle", "middle", "late and narrow"),
    ("past", "early", "none"),
    ("past", "past", "past"),
]
CODES = [(0, 0, 0), (0, 2, 1), (-1, 0, 2), (2, 2, 2)]
#: With far more digits than the terms of a box of three sides agree to
DIGITS = 1000


def _points(window):
    """A value and an interval inside a window."""
    low, high = (0.4, 1.6) if window == (0.0, np.inf) else window
    high = high if np.isfinite(high) else 1.02 * low
    return tuple(low + k * (high - low) for k in (0.4, 0.2, 0.7))


def _row(codes, windows):
    """One row's data, each value and interval inside its window."""
    x, xl, xr = np.array([_points(w) for w in windows], dtype=float).T[:, None]
    t = np.array([[(w[0] or -np.inf, w[1]) for w in windows]])
    return MultivariateSurpyvalData(x, np.array([codes]), t=t, xl=xl, xr=xr)


def _taken(copula, params, codes, windows):
    data = _row(codes, windows)
    dims = [
        copula._prepare_dim(MARGINS[d], *data.dimension(d))
        for d in range(len(codes))
    ]
    known = np.ones(1, dtype=bool)
    with np.errstate(all="ignore"):
        out = copula._rows_loglik(params, dims, known)
    assert known[0]
    return out[0]


def _exact(mp, name, theta, codes, windows):
    """The row's log-likelihood from the copula's CDF alone."""
    t = mp.mpf(theta)
    generator, inverse = {
        "Clayton": (
            lambda u: (u**-t - 1) / t,
            lambda s: (1 + t * s) ** (-1 / t),
        ),
        "Gumbel": (
            lambda u: (-mp.log(u)) ** t,
            lambda s: mp.exp(-(s ** (1 / t))),
        ),
        "Frank": (
            lambda u: -mp.log(mp.expm1(-t * u) / mp.expm1(-t)),
            lambda s: -mp.log(1 + mp.exp(-s) * mp.expm1(-t)) / t,
        ),
        "Joe": (
            lambda u: -mp.log(1 - (1 - u) ** t),
            lambda s: 1 - (1 - mp.exp(-s)) ** (1 / t),
        ),
    }[name]

    def F(d, x):
        alpha, beta = (mp.mpf(p) for p in WEIBULLS[d])
        if x <= 0 or x == np.inf:
            return mp.mpf(int(x > 0)), None
        s = (mp.mpf(float(x)) / alpha) ** beta
        slope = beta * s / mp.mpf(float(x)) * mp.exp(-s)
        return -mp.expm1(-s), slope

    def box(sides):
        total = mp.mpf(0)
        for ends in itertools.product((0, 1), repeat=len(sides)):
            at = [side[end] for side, end in zip(sides, ends)]
            if min(at) > 0:
                sign = (-1) ** (len(sides) - sum(ends))
                total += sign * inverse(sum(generator(u) for u in at))
        return total

    sides, scale = [], mp.mpf(1)
    whole = [tuple(F(d, e)[0] for e in w) for d, w in enumerate(windows)]
    for d, (code, window) in enumerate(zip(codes, windows)):
        x, low, high = _points(window)
        u, f = F(d, x)
        if code == 0:
            # (the density as a small box over its size)
            h = min(u, 1 - u) * mp.mpf(10) ** -60
            sides.append((u - h, u + h))
            scale *= f / (2 * h)
        elif code == 2:
            sides.append((F(d, low)[0], F(d, high)[0]))
        else:
            # (a censored value lies inside its window)
            at = (u, whole[d][1]) if code == 1 else (whole[d][0], u)
            sides.append(at)
    return float(mp.log(scale * box(sides) / box(whole)))


@pytest.mark.parametrize("names", SETS, ids=" ".join)
@pytest.mark.parametrize(
    "name, theta",
    [
        ("Clayton", 2.0),
        ("Clayton", 1e-3),
        ("Gumbel", 3.0),
        ("Frank", 8.0),
        ("Joe", 1.5),
    ],
)
def test_a_row_against_the_cdf_in_exact_arithmetic(name, theta, names):
    mp = pytest.importorskip("mpmath")
    windows = [WINDOWS[w] for w in names]
    with mp.workdps(DIGITS):
        for codes in CODES:
            exact = _exact(mp, name, theta, codes, windows)
            got = _taken(archimedean(name, 3), [theta], codes, windows)
            assert got == pytest.approx(exact, rel=1e-8, abs=1e-8)


def _score_of(d, x):
    """The normal score of ``x`` in the margin ``d``."""
    alpha, beta = WEIBULLS[d]
    if x <= 0 or x == np.inf:
        return np.inf if x > 0 else -np.inf
    s = (x / alpha) ** beta
    log_F = np.log(-np.expm1(-s))
    return ndtri_exp(log_F) if log_F < -0.7 else -ndtri_exp(-s)


def _one_factor(loads, seen, z, low, high):
    """The log of the normal density of the ``seen`` at ``z`` times the chance
    that the others are between ``low`` and ``high``, where the correlations
    are ``loads`` times ``loads``: an integral over the one factor that the
    series share, by 40,000 points about its top."""
    sd = np.sqrt(1.0 - loads**2)

    def log_f(w):
        toward = loads * w[:, None]
        near = ((z - toward) / sd) ** 2 + np.log(2.0 * np.pi * sd**2)
        with np.errstate(invalid="ignore"):
            chance = _log_diff_ndtr((low - toward) / sd, (high - toward) / sd)
        each = np.where(seen, -0.5 * near, chance)
        out = each.sum(axis=1) - 0.5 * (w * w + np.log(2.0 * np.pi))
        return np.where(np.isnan(out), -np.inf, out)

    low_end, high_end = -80.0, 80.0
    for _ in range(3):
        w = np.linspace(low_end, high_end, 40_001)
        logs = log_f(w)
        near = np.flatnonzero(logs > logs.max() - 50.0)
        low_end = w[max(near[0] - 1, 0)]
        high_end = w[min(near[-1] + 1, w.size - 1)]
    return logsumexp(logs) + np.log(w[1] - w[0])


@pytest.mark.parametrize("names", SETS[:2] + SETS[4:], ids=" ".join)
@pytest.mark.parametrize("loads", [(0.5, 0.8, 0.9), (0.9, -0.6, 0.3, 0.7)])
def test_a_gaussian_row_against_another_integral(loads, names):
    loads = np.array(loads)
    D = loads.size
    names = (*names, "past")[:D]
    windows = [WINDOWS[w] for w in names]
    family = elliptical("Gaussian", D, "unstructured")
    R = np.outer(loads, loads)
    params = [R[i, j] for i, j in family.pairs]
    edges = np.array(
        [[_score_of(d, e) for e in w] for d, w in enumerate(windows)]
    )
    none = np.zeros(D, dtype=bool)
    for codes in ((0, 0, 0, 0), (0, 1, -1, 2), (1, 1, 1, 0), (2, 0, 1, 1)):
        codes = np.array(codes[:D])
        x, a, b = np.array(
            [
                [_score_of(d, p) for p in _points(w)]
                for d, w in enumerate(windows)
            ]
        ).T
        low = np.select([codes == 1, codes == -1], [x, edges[:, 0]], a)
        high = np.select([codes == 1, codes == -1], [edges[:, 1], x], b)
        seen = codes == 0
        own = _one_factor(loads, seen, x, low, high)
        exact = own - _one_factor(loads, none, x, *edges.T)
        for d in np.flatnonzero(seen):
            alpha, beta = WEIBULLS[d]
            age = _points(windows[d])[0] / alpha
            exact += np.log(beta / alpha) + (beta - 1) * np.log(age)
            exact += 0.5 * (x[d] ** 2 + np.log(2.0 * np.pi)) - age**beta
        got = _taken(family, params, codes, windows)
        assert got == pytest.approx(exact, rel=1e-6, abs=1e-6)


def test_a_student_t_row_nears_the_gaussians():
    # (with nu of a million, as far out as the two are still alike)
    windows = [(1.5, 1.5 + 1e-8), (0.5, 0.5 + 1e-8), (1.0, 1.0 + 1e-8)]
    params = [0.3, 0.5, 0.6]
    gaussian, student = (
        elliptical(name, 3, "unstructured")
        for name in ("Gaussian", "StudentT")
    )
    for codes in CODES:
        normal = _taken(gaussian, params, codes, windows)
        t = _taken(student, [*params, 1e6], codes, windows)
        assert t == pytest.approx(normal, abs=1e-4)


LATE = np.array([[42.0, 43, 41], [44, 41, 42], [41, 46, 45], [43, 42, 47]])
UNIT = sp.Weibull.from_params([1.0, 1.0])


def _fitted(family, x):
    """The fit to units seen only between 40 and 50, and its warnings."""
    t = np.full((*x.shape, 2), [40.0, 50.0])
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        model = family.fit(x, t=t, margins=[UNIT] * x.shape[1])
    return model, " ".join(str(w.message) for w in told)


@pytest.mark.parametrize("series", (2, 3))
@pytest.mark.parametrize(
    "family", (Clayton, Frank, Gumbel, Joe, Gaussian, StudentT)
)
def test_the_fit_to_a_late_window(family, series):
    """Three unit exponentials seen only between 40 and 50: -240.7 for Clayton
    and Frank and +3,270 for the Student-t, and "every pair of the series is
    perfectly concordant", of series that are not."""
    x = LATE[:, :series]
    model, told = _fitted(family, x)
    alone = -float((x - 40.0).sum()) - x.size * np.log(-np.expm1(-10.0))
    # A dependence that is next to none is among each family's
    assert -model.neg_ll() > alone - 1e-6
    assert -model.neg_ll() < alone + 15.0
    assert "concordant" not in told
    if family in (Clayton, Frank):
        # (with more of it each is less likely: so far out they have none)
        assert -model.neg_ll() == pytest.approx(alone, abs=1e-5)


@pytest.mark.parametrize("family", (Clayton, Frank, Gumbel, Gaussian))
def test_late_units_that_fail_together_are_still_told_of(family):
    ages = np.array([41.0, 44.0, 42.5, 47.0, 43.3])
    _, told = _fitted(family, np.column_stack([ages] * 3))
    assert "No finite maximum" in told and "perfectly concordant" in told
    if family is Gaussian:
        # (so near to it, its matrix of correlations is singular as a float)
        return
    # A thousandth of a year apart, they do not fail together
    x = np.column_stack([ages + 1e-3 * k * (ages > 46) for k in range(3)])
    _, told = _fitted(family, x)
    assert "concordant" not in told


def test_late_rows_are_not_proven_by_their_cut_probabilities():
    # (the proof works with the probabilities, which are all one number)
    for family in (Clayton, Frank, Gaussian):
        model, _ = _fitted(family, LATE)
        assert model.maximum != "proven"


def test_the_likelihood_is_one_through_the_change_of_method():
    # A window that gets narrower: from the probabilities, then in logs
    for family, params in (
        (archimedean("Clayton", 3), [2.0]),
        (elliptical("Gaussian", 3, "unstructured"), [0.3, 0.5, 0.6]),
    ):
        values = []
        for width in np.geomspace(1e-3, 1e-7, 30):
            windows = [(1.0, 1.0 + width), (0.5, 0.9), (0.0, np.inf)]
            own = _taken(family, params, (0, 0, 0), windows)
            values.append(own + np.log(width))
        # (the window's chance is its width times what does not change)
        assert np.ptp(values) < 2e-3
        assert np.abs(np.diff(values[12:])).max() < 2e-5


@pytest.mark.parametrize("shared", (0.3, 0.9, 0.999))
@pytest.mark.parametrize("D", (2, 3, 4, 5))
def test_the_chance_of_a_box_against_another_integral(D, shared):
    """However small: many are below every float."""
    rng = np.random.default_rng(1_000 * D + int(1e3 * shared))
    loads = np.sqrt(shared) * rng.choice([-1.0, 1.0], D)
    R = np.outer(loads, loads)
    np.fill_diagonal(R, 1.0)
    size = {2: 20, 3: 20, 4: 6, 5: 3}[D]
    centre = rng.multivariate_normal(np.zeros(D), R, size)
    centre = centre * np.geomspace(1.0, 30.0, size)[:, None]
    width = 10.0 ** rng.uniform(-2.0, 0.5, (size, D))
    low = centre - width * rng.random((size, D))
    high = np.where(rng.random((size, D)) < 0.3, np.inf, low + width)
    low = np.where(rng.random((size, D)) < 0.2, -np.inf, low)
    with np.errstate(all="ignore"):
        got = _small_rectangle.log_normal_rectangle(low, high, R)
    none = np.zeros(D, dtype=bool)
    exact = [
        _one_factor(loads, none, np.zeros(D), a, b) for a, b in zip(low, high)
    ]
    assert min(exact) < -100.0
    np.testing.assert_allclose(got, exact, atol=1e-4, rtol=1e-6)
    near = shared < 0.99 and D < 5
    if near:
        np.testing.assert_allclose(got, exact, atol=1e-6, rtol=1e-9)


def test_a_box_that_holds_nothing_or_everything():
    R = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.4], [0.2, 0.4, 1.0]])
    inf = np.full((1, 3), np.inf)
    with np.errstate(all="ignore"):
        box = _small_rectangle.log_normal_rectangle
        assert box(-inf, inf, R)[0] == pytest.approx(0.0, abs=1e-9)
        # (one series alone, the others free)
        low = np.array([[9.0, -np.inf, -np.inf]])
        assert box(low, inf, R)[0] == pytest.approx(log_ndtr(-9.0), rel=1e-10)


@pytest.mark.parametrize(
    "name, theta, seen, low, high, left, right, exact",
    [
        (
            "Joe",
            9.287869806583993,
            [False] * 3,
            [-np.inf] * 3,
            [-24.356390057716162] * 3,
            [-24.35639006190265, -24.35639033275221, -24.356390068630677],
            [np.inf, -24.356389970272268, np.inf],
            -585.3673148866727,
        ),
        (
            "Joe",
            1.0763388520299166,
            [False, False, False, True],
            [-29.923055113708187, -np.inf, 24.16394788193294, 0.0],
            [np.inf, -16.933174215349304, np.inf, 27.46931877234776],
            [-29.925485182193835, -np.inf, 24.16345264170823, 27.469312292339],
            [-29.919159617180064, -16.81197317587516, 24.16411037251, np.inf],
            837.1783022308839,
        ),
        (
            "Clayton",
            0.0012077347449897717,
            [False, True, False, False],
            [12.997220985437412, 0.0, -np.inf, 7.978435818564047],
            [np.inf, 17.649790356475215, -28.341561336813218, np.inf],
            [12.760261895739895, 17.649790295250, -28.3415613376, 7.978430004],
            [np.inf] * 4,
            -250.8767386559137,
        ),
    ],
)
def test_a_long_box_that_left_the_floats_is_known(
    name, theta, seen, low, high, left, right, exact
):
    # The series about the middle of a box was taken to have settled where it
    # was not a number. (``exact`` by mpmath, with 1,500 digits.)
    seen = np.array([seen])
    low, high, left, right = (
        np.array([v], dtype=float) for v in (low, high, left, right)
    )
    with np.errstate(all="ignore"):
        ends = {
            "seen": seen,
            "z": np.where(seen, high, 0.0),
            "low": low,
            "high": high,
            "chance": np.full(low.shape, np.nan),
            "window": (left, right, _log_diff_ndtr(left, right)),
        }
        family = archimedean(name, seen.shape[1])
        got, sure = family._in_logs([theta], ends, True)
    assert sure[0]
    assert got[0] == pytest.approx(exact, rel=1e-5)
