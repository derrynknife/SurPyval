"""A copula's likelihood where a truncation window, or an interval, holds
next to none of a margin: against 50 digits, and the fits it misled."""

import itertools
import warnings

import numpy as np
import pytest
from scipy.special import log_ndtr

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    CopulaRegression,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    MultivariateSurpyvalData,
    StudentT,
)
from surpyval.multivariate.parametric.copula import _scores
from surpyval.multivariate.parametric.copula._proof import rows_of
from surpyval.multivariate.parametric.copula._regression_engine import (
    Series,
)
from surpyval.multivariate.parametric.copula._small_windows import SMALL
from surpyval.multivariate.parametric.copula.archimedean_nd import for_axes
from surpyval.multivariate.parametric.copula.copula import RotatedCopula
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

WEIBULLS = [(1.0, 1.3), (1.1, 0.9)]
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

# mpmath's logarithm keeps a table of its own below 2,500 bits, which loses
# digits after many calls (1.4.1); and the four terms of the CDF agree to
# hundreds of digits here.
DIGITS = 800


def _cdf(name, theta):
    t = None if theta is None else mp.mpf(theta)
    return {
        "Clayton": lambda u, v: (u**-t + v**-t - 1) ** (-1 / t),
        "Gumbel": lambda u, v: mp.exp(
            -(((-mp.log(u)) ** t + (-mp.log(v)) ** t) ** (1 / t))
        ),
        "Frank": lambda u, v: -mp.log(
            1 + mp.expm1(-t * u) * mp.expm1(-t * v) / mp.expm1(-t)
        )
        / t,
        "Joe": lambda u, v: 1
        - ((1 - u) ** t + (1 - v) ** t - ((1 - u) * (1 - v)) ** t) ** (1 / t),
        "AMH": lambda u, v: u * v / (1 - t * (1 - u) * (1 - v)),
        "Independence": lambda u, v: u * v,
    }[name]


def _margin(d, x):
    """``F`` and ``f`` of the margin ``d``."""
    alpha, beta = (mp.mpf(p) for p in WEIBULLS[d])
    if x <= 0:
        return mp.mpf(0), None
    if x == np.inf:
        return mp.mpf(1), None
    s = mp.mpf(float(x)) / alpha
    return -mp.expm1(-(s**beta)), beta / alpha * s ** (beta - 1) * mp.exp(
        -(s**beta)
    )


def _exact(name, theta, codes, points, windows, digits=DIGITS):
    """The row's log-likelihood from the copula's CDF alone."""
    with mp.workdps(digits):
        copula = _cdf(name, theta)

        def C(u, v):
            return mp.mpf(0) if u == 0 or v == 0 else copula(u, v)

        def box(first, second):
            (a, b), (c, d) = first, second
            return C(b, d) - C(a, d) - C(b, c) + C(a, c)

        ends, scale = [], mp.mpf(1)
        whole = [
            tuple(_margin(d, t)[0] for t in w) for d, w in enumerate(windows)
        ]
        for d, (code, (x, low, high)) in enumerate(zip(codes, points)):
            F, f = _margin(d, x)
            if code == 0:
                # (the density as a small box over its size)
                h = min(F, 1 - F) * mp.mpf(10) ** -60
                ends.append((F - h, F + h))
                scale *= f / (2 * h)
            else:
                ends.append(
                    {
                        # (a censored value lies inside its window)
                        1: (F, whole[d][1]),
                        -1: (whole[d][0], F),
                        2: (_margin(d, low)[0], _margin(d, high)[0]),
                    }[code]
                )
        return float(mp.log(scale * box(*ends) / box(*whole)))


def _points(window):
    """A value and an interval inside a window."""
    low, high = (0.4, 1.6) if window == (0.0, np.inf) else window
    high = high if np.isfinite(high) else 1.02 * low
    return tuple(low + k * (high - low) for k in (0.4, 0.2, 0.7))


def _prepared(copula, codes, points, windows):
    x, xl, xr = np.array(points, dtype=float).T[:, None]
    t = np.array([[(w[0] or -np.inf, w[1]) for w in windows]])
    data = MultivariateSurpyvalData(x, np.array([codes]), t=t, xl=xl, xr=xr)
    return [
        copula._prepare_dim(MARGINS[d], *data.dimension(d)) for d in range(2)
    ]


def _taken(copula, params, codes, points, windows):
    known = np.ones(1, dtype=bool)
    dims = _prepared(copula, codes, points, windows)
    with np.errstate(all="ignore"):
        out = copula._pair_loglik(params, *dims, known)
    assert known[0]
    return out[0]


FAMILIES = [
    (Clayton, "Clayton", 2.0),
    (Gumbel, "Gumbel", 3.0),
    (Frank, "Frank", 8.0),
    (Frank, "Frank", -20.0),
    (Joe, "Joe", 3.0),
    (AMH, "AMH", 0.5),
    (Independence, "Independence", None),
]
CODES = [(0, 0), (0, 2), (1, 0), (-1, 1), (2, 2), (2, -1)]


@pytest.mark.parametrize("second", WINDOWS)
@pytest.mark.parametrize("first", [w for w in WINDOWS if w != "none"])
@pytest.mark.parametrize(
    "copula, name, theta", FAMILIES, ids=lambda p: str(p)[:12]
)
def test_a_truncated_row_against_the_cdf_in_exact_arithmetic(
    copula, name, theta, first, second
):
    windows = WINDOWS[first], WINDOWS[second]
    points = [_points(w) for w in windows]
    params = [] if theta is None else [theta]
    for codes in CODES:
        assert _taken(copula, params, codes, points, windows) == (
            pytest.approx(
                _exact(name, theta, codes, points, windows),
                rel=1e-10,
                abs=1e-9,
            )
        ), codes


def test_a_window_whose_chance_is_below_every_float():
    # (S(300) of the first margin is e^-1662)
    windows = [(300.0, 310.0)] * 2
    points = [_points(w) for w in windows]
    for codes in ((0, 0), (2, 1)):
        assert _taken(Clayton, [2.0], codes, points, windows) == pytest.approx(
            _exact("Clayton", 2.0, codes, points, windows, 3200), rel=1e-10
        )


@pytest.mark.parametrize("window", ["middle", "late", "early"])
@pytest.mark.parametrize(
    "copula, name, theta", FAMILIES, ids=lambda p: str(p)[:12]
)
def test_an_interval_against_the_cdf_in_exact_arithmetic(
    copula, name, theta, window
):
    # The interval is the narrow window itself, and nothing is truncated
    low, high = WINDOWS[window]
    points = [(low, low, high), (0.8, 0.7, 0.9)]
    windows = [WINDOWS["none"]] * 2
    params = [] if theta is None else [theta]
    for codes in [(2, 0), (2, 1), (2, -1), (2, 2)]:
        assert _taken(copula, params, codes, points, windows) == (
            pytest.approx(
                _exact(name, theta, codes, points, windows),
                rel=1e-10,
                abs=1e-9,
            )
        ), codes


#: Intervals that hold much of their margin, with an end closer to 0 or 1
#: than a number holds it, and values of the other series that far out: from
#: its number such an end is read as 1e-10
FAR_ENDS = {
    "low end": (1e-8, 1.3),
    "high end": (0.9, 60.0),
    "both": (1e-8, 60.0),
}


@pytest.mark.parametrize("ends", FAR_ENDS)
@pytest.mark.parametrize("other", (1e-9, 1e-7, 0.8, 40.0))
@pytest.mark.parametrize(
    "copula, name, theta", FAMILIES, ids=lambda p: str(p)[:12]
)
def test_a_wide_interval_with_an_end_far_out(copula, name, theta, other, ends):
    low, high = FAR_ENDS[ends]
    params = [] if theta is None else [theta]
    windows = [WINDOWS["none"]] * 2
    points = [(low, low, high), (other, 0.7 * other, 1.3 * other)]
    for codes in ((2, 0), (2, 1), (2, -1), (2, 2)):
        exact = _exact(name, theta, codes, points, windows, 400)
        assert _taken(copula, params, codes, points, windows) == pytest.approx(
            exact, rel=1e-9, abs=1e-8
        ), codes


def test_a_wide_interval_from_far_below_its_other_series_failure():
    # (exact: -506.13, where the end at 1e-10 gave -14505)
    margin = sp.Weibull.from_params([1.0, 3.0])
    x = np.array([[2.5, 1e-110]])
    data = MultivariateSurpyvalData(
        x,
        np.array([[2, 0]]),
        t=np.array([[(1e-200, np.inf), (-np.inf, np.inf)]]),
        xl=np.array([[1e-110, 1e-110]]),
        xr=np.array([[5.0, 1e-110]]),
    )
    copula = RotatedCopula(Gumbel, 180)
    dims = [copula._prepare_dim(margin, *data.dimension(d)) for d in (0, 1)]
    known = np.ones(1, dtype=bool)
    with np.errstate(all="ignore"):
        got = copula._pair_loglik([20.0], *dims, known)
    assert known[0]
    assert got[0] == pytest.approx(-506.13, abs=0.006)


#: Rows of the elliptical copulas in the same windows (nu = 4 for the
#: Student-t), each the integral over the first series of its density times
#: the conditional distribution of the second, by quadrature in 40 digits
ELLIPTICAL = [
    (Gaussian, 0.5, "middle", "middle", (0, 0), 39.24930707962565),
    (Gaussian, 0.5, "middle", "late", (0, 2), 18.951445933140427),
    (Gaussian, 0.5, "late", "late", (1, 0), -1.7207591044569341),
    (Gaussian, 0.5, "late", "past", (1, 1), -1.6524916614143417),
    (Gaussian, 0.5, "past", "past", (0, 1), 0.40378095836966477),
    (Gaussian, 0.5, "early", "none", (2, 1), -33.47242384924732),
    (Gaussian, 0.5, "early", "early", (2, 2), -1.3868119877705023),
    (Gaussian, 0.5, "past", "none", (1, -1), -29.697174257923308),
    (Gaussian, -0.8, "middle", "middle", (0, 0), 39.2493070804358),
    (Gaussian, -0.8, "middle", "late", (0, 2), 18.932123055043782),
    (Gaussian, -0.8, "late", "late", (1, 0), -6.157476280728753),
    (Gaussian, -0.8, "late", "past", (1, 1), -6.874962144606498),
    (Gaussian, -0.8, "past", "past", (0, 1), -1.7105716434106994),
    (Gaussian, -0.8, "early", "none", (2, 1), -0.7016459214734364),
    (Gaussian, -0.8, "early", "early", (2, 2), -2.5323900464712032),
    (Gaussian, -0.8, "past", "none", (1, -1), -0.8665843526649161),
    (StudentT, 0.5, "middle", "middle", (0, 0), 39.24930707963895),
    (StudentT, 0.5, "middle", "late", (0, 2), 18.95131396681891),
    (StudentT, 0.5, "late", "late", (1, 0), -2.029285733845433),
    (StudentT, 0.5, "late", "past", (1, 1), -1.6534641610083403),
    (StudentT, 0.5, "past", "past", (0, 1), 0.4185295751993876),
    (StudentT, 0.5, "early", "none", (2, 1), -2.768487200616393),
    (StudentT, 0.5, "early", "early", (2, 2), -1.4446036876660964),
    (StudentT, 0.5, "past", "none", (1, -1), -2.9334256314938916),
]


@pytest.mark.parametrize(
    "copula, rho, first, second, codes, exact", ELLIPTICAL
)
def test_an_elliptical_row_against_quadrature_in_40_digits(
    copula, rho, first, second, codes, exact
):
    windows = WINDOWS[first], WINDOWS[second]
    points = [_points(w) for w in windows]
    params = [rho] if copula is Gaussian else [rho, 4.0]
    assert _taken(copula, params, codes, points, windows) == pytest.approx(
        exact, rel=1e-10, abs=1e-9
    )


@pytest.mark.parametrize("copula, params", [(Clayton, [2.0]), (Joe, [3.0])])
def test_a_rotated_copula_is_the_same_seen_from_the_other_end(copula, params):
    # The pair (u, v) of the family turned by 180 degrees is (1 - u, 1 - v)
    # of the family: a window late in the one is early in the other
    class Turned:
        """The Weibull margin run backwards from 0."""

        def __init__(self, margin):
            self.margin = margin

        def ff(self, x):
            return self.margin.sf(-np.asarray(x))

        def sf(self, x):
            return self.margin.ff(-np.asarray(x))

        def df(self, x):
            return self.margin.df(-np.asarray(x))

        def hf(self, x):
            return self.df(x) / self.sf(x)

    one = np.ones(1)
    low, high = 40.0, 41.0
    ahead = [
        copula._prepare_dim(
            m, one * 40.4, np.zeros(1), one, one, one * low, one * high
        )
        for m in MARGINS
    ]
    behind = [
        copula._prepare_dim(
            Turned(m),
            one * -40.4,
            np.zeros(1),
            -one,
            -one,
            one * -high,
            one * -low,
        )
        for m in MARGINS
    ]
    turned = copula.rotated(180)
    assert turned._pair_loglik(params, *behind)[0] == pytest.approx(
        copula._pair_loglik(params, *ahead)[0], abs=1e-9
    )


@pytest.mark.parametrize("copula, name, theta", FAMILIES[:3])
def test_nothing_jumps_where_a_window_becomes_small(copula, name, theta):
    # On either side of ``SMALL`` the likelihood is taken in another way
    density = float(MARGINS[0].df(1.0))
    for times in (0.999, 1.001):
        width = times * SMALL / density
        window = (1.0, 1.0 + width)
        points = [_points(window), (0.8, 0.7, 0.9)]
        windows = [window, WINDOWS["none"]]
        dims = _prepared(copula, (0, 0), points, windows)
        assert ("windows" in dims[0]) == (times < 1)
        for codes in ((0, 0), (2, 1)):
            assert _taken(copula, [theta], codes, points, windows) == (
                pytest.approx(
                    _exact(name, theta, codes, points, windows), abs=1e-7
                )
            )


def _seen_only_together():
    """75 pairs of lives, and a covariate of each: 60 running or failed since
    0, and 15 seen only because both ended between 60 and 65, under a hazard
    that falls."""
    rng = np.random.default_rng([289, 0])
    Z = rng.integers(0, 2, 75).astype(float)
    left = 1 + 0.3 * np.log(rng.random(60)) / (0.2 * np.exp(0.4 * Z[:60]))
    life = np.where(left > 0, np.log(np.maximum(left, 1e-300)) / -0.3, np.inf)
    end = rng.uniform(5, 15, 60)
    late = 60 + np.log(1 - rng.random(15) * (1 - np.exp(-1.5))) / -0.3
    x = np.round(np.r_[np.minimum(life, end), late], 3)
    c = np.r_[life > end, np.zeros(15)].astype(int)
    tl = np.repeat([0.0, 60.0], [60, 15])
    tr = np.repeat([np.inf, 65.0], [60, 15])
    o = np.r_[np.arange(59, -1, -1), np.arange(74, 59, -1)]
    return {
        "x": np.c_[x, x[o]],
        "c": np.c_[c, c[o]],
        "t": np.stack([np.c_[tl, tl], np.c_[tr, tr]], axis=2),
    }, [Z[:, None], Z[o][:, None]]


@pytest.mark.parametrize(
    "how, at_least", [("IFM", -263.409), ("MLE", -263.405)]
)
def test_a_regression_fit_with_a_window_that_holds_nothing(how, at_least):
    # The joint fit had a log-likelihood of +9503, with margins all but flat
    # from 60 to 65: each of the 15 pairs was divided by a floor of 1e-300
    data, Z = _seen_only_together()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = CopulaRegression.fit(
            data["x"],
            Z=Z,
            c=data["c"],
            t=data["t"],
            copula=Clayton,
            margins=[sp.PH(sp.Gompertz)] * 2,
            how=how,
        )
    assert model.maximum in ("verified", "not proven")
    assert at_least < -model.neg_ll() < -263.4


@pytest.mark.parametrize("copula", [Clayton, Gumbel])
def test_a_plain_copula_fit_with_a_window_that_holds_nothing(copula):
    # (+9443 and +9503)
    data, _ = _seen_only_together()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = copula.fit(**data, margins=[sp.Gompertz] * 2, how="MLE")
    assert model.maximum in ("verified", "not proven")
    assert -265.0 < -model.neg_ll() < -264.98


def test_the_rows_of_many_parameters_together_have_the_same_windows():
    # The gradient of a regression takes the data once per parameter vector
    from surpyval.multivariate.parametric.copula._regression_engine import (
        _SeriesAtEach,
    )

    fitter = sp.PH(sp.Gompertz)
    Z = np.array([[0.0], [1.0], [1.0]])
    series = Series(fitter, Z)
    each = np.array([[-0.25, 0.28, 0.37], [-0.3, 0.33, 0.3]])
    x, tl, tr = (
        np.array([61.0, 62.0, 3.0]),
        [60, 60, -np.inf],
        [65, 65, np.inf],
    )
    dimension = (x, np.zeros(3), x, x, np.array(tl), np.array(tr))
    together = _SeriesAtEach(series, each, 3).prepare(
        *(np.concatenate([v, v]) for v in dimension)
    )
    for k, params in enumerate(each):
        alone = series.at(params).prepare(*dimension)
        rows = slice(3 * k, 3 * k + 3)
        assert alone["small"].tolist() == [True, True, False]
        np.testing.assert_array_equal(together["small"][rows], alone["small"])
        for name, value in alone["windows"].items():
            np.testing.assert_allclose(
                together["windows"][name][rows], value, rtol=1e-13
            )


def test_a_small_window_is_left_out_of_the_proof():
    windows = [WINDOWS["none"]] * 2
    for high, covered in ((1.0 + 3e-9, False), (1.3, True)):
        points = [(1.0, 1.0, high), (0.8, 0.7, 0.9)]
        dims = _prepared(Clayton, (2, 0), points, windows)
        assert (rows_of(dims, np.ones(1), False, False) is None) != covered


@pytest.mark.parametrize(
    "how, value", [("IFM", 62.188816), ("MLE", 62.041856)]
)
def test_pairs_seen_from_new_and_pairs_seen_late(how, value):
    # Twelve pairs followed from new to an age of 10, and five whose
    # failures were recorded between ages 100 and 105 alone. The joint fit
    # had a log-likelihood of +3171, and the default one of -61.199. The
    # values are the likelihood in 400 digits at the fits' own parameters.
    followed = [
        [1.2, 2.1],
        [2.4, 1.9],
        [3.1, 4.4],
        [0.8, 0.5],
        [5.2, 6.3],
        [7.7, 5.9],
        [9.1, 8.0],
        [4.0, 2.7],
        [10, 10],
        [6.6, 10],
        [10, 8.8],
        [1.5, 3.0],
    ]
    late = [
        [100.4, 101.2],
        [101.7, 100.9],
        [102.6, 103.3],
        [100.2, 100.6],
        [103.8, 102.1],
    ]
    x = np.array(followed + late)
    t = np.array(
        [[[0, np.inf]] * 2] * 12 + [[[100, 105]] * 2] * 5, dtype=float
    )
    model = Clayton.fit(
        x,
        c=(x == 10).astype(int),
        t=t,
        margins=[sp.Weibull, sp.Weibull],
        how=how,
    )
    assert model.neg_ll() == pytest.approx(value, abs=1e-4)


def test_an_interval_across_which_the_density_falls_by_powers_of_ten():
    # A Gaussian copula with a correlation of 0.999: given the other life,
    # the chance of the interval is a difference of two normal chances
    rho, points = 0.999, [(5.0, 5.0, 5.0), (20.0, 20.0, 23.0)]
    windows = [WINDOWS["none"]] * 2
    with mp.workdps(60):

        def score(d, x):
            F = _margin(d, x)[0]
            return mp.findroot(lambda z: mp.log(mp.ncdf(-z) / (1 - F)), 5)

        root = mp.sqrt(1 - mp.mpf(rho) ** 2)
        z = score(0, 5.0)
        ends = [(mp.mpf(rho) * z - score(1, t)) / root for t in (20.0, 23.0)]
        exact = _margin(0, 5.0)[1] * (mp.ncdf(ends[0]) - mp.ncdf(ends[1]))
        exact = float(mp.log(exact))
    got = _taken(Gaussian, [rho], (0, 2), points, windows)
    assert got == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal, sp.Gamma])
def test_margins_with_an_offset_or_failures_at_0(dist):
    # Against the margin without them: an offset moves the times, and a
    # window from 0 on leaves out those that failed at 0
    plain = dist.from_params([1.0, 1.3])
    windows = [(40.0, 41.0), (1.0, 1.0 + 1e-8), (0.0, 1e-6), (0.0, 1e-12)]
    for low, high in windows:
        x = low + 0.4 * (high - low)
        one = np.ones(1)

        def value(margin, move=0.0, start=0.0):
            dim = Clayton._prepare_dim(
                margin,
                one * (x + move),
                np.zeros(1, dtype=int),
                *[one * (x + move)] * 2,
                one * (low + move if low > 0 else start),
                one * (high + move),
            )
            known = np.ones(1, dtype=bool)
            with np.errstate(all="ignore"):
                out = Independence._pair_loglik([], dim, dim, known)
            return out[0], known[0]

        whole = value(plain)
        assert whole[1]
        zero = dist.from_params([1.0, 1.3], f0=0.2)
        assert value(zero) == (
            pytest.approx(whole[0], rel=1e-9, abs=1e-9),
            True,
        )
        if low == 40.0:
            offset = dist.from_params([1.0, 1.3], gamma=2.0)
            assert value(offset, 2.0) == (
                pytest.approx(whole[0], rel=1e-9, abs=1e-9),
                True,
            )


def test_a_window_with_no_chance_as_a_float_is_known_by_its_density():
    # F(3e-300) of the first margin is e^-900, which its functions give as
    # 0: its log is from the log density
    windows = [(1e-300, 3e-300)] * 2
    points = [_points(w) for w in windows]
    for codes in ((0, 0), (0, 2), (2, 2)):
        dims = _prepared(Clayton, codes, points, windows)
        known = np.ones(1, dtype=bool)
        with np.errstate(all="ignore"):
            got = Clayton._pair_loglik([2.0], *dims, known)
        assert known[0]
        exact = _exact("Clayton", 2.0, codes, points, windows)
        np.testing.assert_allclose(got, exact, rtol=1e-8)


def test_a_window_with_no_chance_in_any_form_is_not_known():
    # The first margin's hazard at 1e300 is no float, nor its log
    windows = [(1e300, np.inf), WINDOWS["none"]]
    dims = _prepared(Clayton, (0, 0), [(2e300,) * 3, (0.8,) * 3], windows)
    known = np.ones(1, dtype=bool)
    with np.errstate(all="ignore"):
        got = Clayton._pair_loglik([2.0], *dims, known)
    assert not known[0]
    assert got[0] < -1e100


@pytest.mark.parametrize("width", [1e-1, 1e-2, 1e-3, 3e-4, 3e-5, 3e-6])
@pytest.mark.parametrize("copula, name, theta", FAMILIES[:4])
def test_two_windows_of_every_width(copula, name, theta, width):
    # The mass of two windows of 5e-6 each, 2e-11, kept five digits where
    # only a window of less than 1e-6 was taken in logs
    windows = [(1.0, 1.0 + width)] * 2
    points = [_points(w) for w in windows]
    for codes in ((0, 0), (0, 2), (2, 2)):
        assert _taken(copula, [theta], codes, points, windows) == (
            pytest.approx(
                _exact(name, theta, codes, points, windows), abs=1e-8
            )
        )


#: Values far in a margin's tail, no window about them
FAR_VALUES = {"late": 30.0, "later": 90.0, "early": 1e-13, "body": 0.8}


@pytest.mark.parametrize("second", FAR_VALUES)
@pytest.mark.parametrize("first", ["late", "later", "early"])
@pytest.mark.parametrize(
    "copula, name, theta", FAMILIES, ids=lambda p: str(p)[:12]
)
def test_values_far_in_the_tails_against_the_cdf(
    copula, name, theta, first, second
):
    # Each margin was read as if no fewer than one in 1e10 went that far
    points = [(FAR_VALUES[k],) * 3 for k in (first, second)]
    windows = [WINDOWS["none"]] * 2
    params = [] if theta is None else [theta]
    for a in (0, 1, -1):
        for b in (0, 1, -1):
            assert _taken(copula, params, (a, b), points, windows) == (
                pytest.approx(
                    _exact(name, theta, (a, b), points, windows),
                    rel=1e-10,
                    abs=1e-9,
                )
            ), (a, b)


@pytest.mark.parametrize(
    "codes, value", [((1, 1), 70.0), ((0, 1), 70.0), ((0, 0), 70.0)]
)
def test_pairs_still_running_long_after_the_others(codes, value):
    # By hand: S(30) S(40) of two unit exponentials, and their densities the
    # same. It was 46.05 for a pair censored there, twice the log of 1e10
    unit = sp.Weibull.from_params([1.0, 1.0])
    model = Independence.fit(
        np.array([[30.0, 40.0]] * 3),
        c=np.array([codes] * 3),
        margins=[unit, unit],
    )
    assert model.neg_ll() == pytest.approx(3 * value, rel=1e-13)


def test_a_time_at_the_start_of_the_lives_is_as_it_was():
    unit = sp.Exponential.from_params([1.0])
    dim = Clayton._prepare_dim(
        unit,
        np.zeros(1),
        np.zeros(1, dtype=int),
        *[np.zeros(1)] * 2,
        np.array([-np.inf]),
        np.array([np.inf]),
    )
    assert "windows" not in dim


def test_a_regressions_margin_reads_its_tails_as_a_plain_one():
    # (at a covariate of 0 the hazards are the baseline's)
    x, none = np.array([90.0, 1e-13, 0.8]), np.full(3, np.inf)
    dimension = (x, np.array([1, 0, -1]), x, x, -none, none)
    series = Series(sp.PH(sp.Weibull), np.zeros((3, 1)))
    got = series.at(np.array([*WEIBULLS[0], 0.4])).prepare(*dimension)
    plain = Clayton._prepare_dim(MARGINS[0], *dimension)
    assert got["small"].tolist() == [True, True, False]
    np.testing.assert_array_equal(got["small"], plain["small"])
    np.testing.assert_allclose(
        got["windows"]["z"][:2], plain["windows"]["z"][:2], rtol=1e-13
    )


#: Rows on which a Clayton's likelihood has no highest point, and which hold
#: values far in a margin's tail, or a window next to nothing: each seen in
#: one series, the other running past an earlier age; and both on one line
RUN_OFF = {
    "limit": ([[2, 1e-12], [3, 1e-9], [1e-12, 2], [1e-9, 3]], True, None),
    "unbounded": ([[0.5, 0.5], [2, 2], [22, 22]], False, None),
    "late entry": ([[0.5, 0.5], [2, 2], [22, 22.0]], False, 11.0),
}


@pytest.mark.parametrize("start", [None, [0.01], [1.0], [50.0]])
@pytest.mark.parametrize("rows", RUN_OFF)
def test_values_far_in_the_tails_keep_a_proof_of_no_maximum(rows, start):
    # The proof asks which of a row's two is the larger, not how likely it is
    x, censored, entry = RUN_OFF[rows]
    x = np.array(x, dtype=float)
    c = (x < 0.1).astype(int) if censored else np.zeros(x.shape, int)
    unit = sp.Weibull.from_params([1.0, 1.0])
    t = np.full((*x.shape, 2), [0.0, np.inf])
    if entry is not None:
        t[-1, :, 0] = entry
    with pytest.raises(NoFiniteMaximumError, match="same (order|probability)"):
        Clayton.fit(x, c=c, t=t, margins=[unit, unit], init=start)


def test_a_value_cut_off_is_not_proven_by_its_number():
    # (the proof of the highest point reads the numbers; from 1e-10 on they
    # are not the row's)
    for far, covered in ((32.0, True), (45.0, False)):
        x = np.array([0.8, 1.7, far])
        none = np.full(3, np.inf)
        dims = [
            Clayton._prepare_dim(
                MARGINS[1], y, np.zeros(3, dtype=int), y, y, -none, none
            )
            for y in (x, x[[1, 0, 2]])
        ]
        assert dims[0]["small"][2]
        found = rows_of(dims, np.ones(3), False, False)
        assert (found is not None) == covered
        assert rows_of(dims, np.ones(3), False, False, order=True)
        # (and the same of an interval's end, however wide it is)
        interval = np.array([0, 0, 2])
        dims = [
            Clayton._prepare_dim(
                MARGINS[1],
                y,
                interval,
                np.where(interval == 2, 1.0, y),
                y,
                -none,
                none,
            )
            for y in (x, x[[1, 0, 2]])
        ]
        assert dims[0]["small"][2]
        found = rows_of(dims, np.ones(3), False, False)
        assert (found is not None) == covered


UNDERFLOWN = {
    "Clayton": (Clayton, 2.0),
    "Clayton, 90": (RotatedCopula(Clayton, 90), 2.0),
    "Gumbel": (Gumbel, 2.0),
    "Gumbel, 180": (RotatedCopula(Gumbel, 180), 2.0),
    "Frank": (Frank, 2.0),
    "Joe": (Joe, 2.0),
    "Joe, 180": (RotatedCopula(Joe, 180), 2.0),
    "AMH": (AMH, 0.5),
    "Gaussian": (Gaussian, 0.5),
    "StudentT": (StudentT, 0.5),
}


@pytest.mark.parametrize("entry", (False, True))
@pytest.mark.parametrize("name", UNDERFLOWN)
def test_failures_whose_chance_underflows_are_no_peak(name, entry):
    """Values of 5 to 12 of a Weibull of scale 1000 and shape 1e4 have a
    chance of e^(-4e4) to have failed: a likelihood of e^(5e11) for each
    such row, from a score of minus infinity (0.36 had it right)."""
    family, theta = UNDERFLOWN[name]
    x = np.array([[5.0, 6.0], [7.0, 9.0], [8.0, 7.0], [9.0, 12.0], [6.0, 5.5]])
    t = np.array([[[3.0, np.inf], [4.0, np.inf]]] * len(x)) if entry else None
    model = family.fit(x, margins=[sp.Weibull] * 2, how="MLE", t=t)
    neg_ll = model._lr_region().neg_ll
    for shape in (1e4, 1e8, 1e17):
        # (a Student-t's degrees of freedom stay between)
        far = model._lr_region().params.copy()
        far[0], far[-4:] = theta, [1e3, shape, 1e3, shape]
        assert neg_ll(far) > 1e3
    # and with margins given, which a fit takes as they are
    margin = sp.Weibull.from_params([1e3, 1e5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert family.fit(x, margins=[margin, margin], t=t).neg_ll() > 1e3


def test_a_regressions_failures_whose_chance_underflows_are_no_peak():
    x = np.array([[5.0, 6.0], [7.0, 9.0], [8.0, 7.0], [9.0, 12.0], [6.0, 5.5]])
    Z = np.array([[-1.0], [0.5], [0.0], [1.0], [-0.5]])
    model = CopulaRegression.fit(
        x,
        Z=[Z, None],
        copula=Clayton,
        margins=[sp.WeibullPH, sp.Weibull],
        how="MLE",
    )
    for shape in (1e4, 1e5):
        far = np.array([2.0, 1e3, shape, 0.1, 1e3, shape])
        # (1e12 by the score of minus infinity)
        assert 1e3 < model._lr_region().neg_ll(far) < 1e8


def _far_t_tail(nu, log_t):
    """``log T_nu(-t)`` as the density times its series in ``1 / t^2``, or
    by the hypergeometric function where that is quick."""
    a, r = mp.mpf(nu) / 2, nu / mp.exp(2 * mp.mpf(log_t))
    term = total = mp.mpf(1)
    k = 0
    while abs(term) > mp.mpf(10) ** -45:
        term = -term * (k + mp.mpf(1) / 2) * r / (a + 1 + k)
        total, k = total + term, k + 1
    if nu < 1000:
        total = mp.hyp2f1(1, mp.mpf(1) / 2, a + 1, -r)
    head = mp.log(total / 2 / a) - mp.log(mp.pi) / 2
    head += mp.loggamma(a + mp.mpf(1) / 2) - mp.loggamma(a)
    return head - a * mp.log1p(1 / r) + mp.log1p(r) / 2


@pytest.mark.parametrize("nu", (100.0, 1e3, 1e5, 1e8, 1e10, 1e12, 1e14, 1e16))
def test_a_far_t_tail_in_50_digits(nu):
    """Below ``exp(-700)``, for as many degrees of freedom as a fit runs off
    to: 5,000 terms and 4e-8 off at 1e15 by the continued fraction."""
    log_t = np.array([3.7, 4.0, 5.0, 8.0, 15.0, 30.0])
    with mp.workdps(50):
        exact = np.array([float(_far_t_tail(nu, s)) for s in log_t])
    far = exact < -700
    assert far.any()
    got = _scores._log_t_tail(nu, log_t)[far]
    np.testing.assert_allclose(got, exact[far], rtol=1e-14)
    # and back to the score it is of
    z = -np.array([37.5, 45.0, 100.0, 1e3])
    sign, log_score = _scores._t_scores(z, nu)
    back = _scores._log_t_tail(nu, log_score)
    np.testing.assert_array_equal(sign, -1.0)
    np.testing.assert_allclose(back, log_ndtr(z), rtol=1e-13)


#: A window, and a Weibull whose hazard overflows at its start (no float for
#: the chance of living to it, nor for that of the row), or whose F
#: underflows at its end; and the digits that the exact value takes, 0 where
#: not even mpmath has it
PAST_A_FLOAT = {
    "past its scores": ((2.2, np.inf), (1.0, 35.0), 0),
    "past its floats": ((2.2, np.inf), (1.0, 1e4), 0),
    "past, closed": ((2.2, 20.0), (1.0, 1e4), 0),
    "before, late entry": ((2.2, np.inf), (1e280, 1.2), 3000),
    "before, closed": ((2.2, 20.0), (1e280, 1.2), 3000),
    "before, from 0": ((0.0, 20.0), (1e280, 1.2), 3000),
}
#: What a row at 6.5 is known by, and the part of the window that it is
KINDS = {
    "failed": (0, 6.5, 6.5),
    "past 6.5": (2, 6.5, None),
    "before 6.5": (2, None, 6.5),
    "between": (2, 5.5, 6.5),
}


def _log_of_a_row(name, theta, margin, kind, window, digits):
    """The log-likelihood of the row by the copula's definition: the mass of
    its box (a small one about a failure) over that of its window."""
    with mp.workdps(digits):
        cdf = _cdf(name, theta)

        def F(p, t):
            if t == np.inf:
                return mp.mpf(1)
            t = mp.mpf(t)
            return -mp.expm1(-((t / mp.mpf(p[0])) ** p[1])) if t else t

        def mass(xs, ys):
            u, v = [F(margin, a) for a in xs], [F((9.0, 1.8), b) for b in ys]
            both = {
                (i, j): cdf(u[i], v[j]) if u[i] and v[j] else mp.mpf(0)
                for i in (0, 1)
                for j in (0, 1)
            }
            return both[1, 1] - both[0, 1] - both[1, 0] + both[0, 0]

        small = mp.mpf(10) ** (-digits // 4)
        code, low, high = KINDS[kind]
        low, high = low or window[0], high or window[1]
        box = (low, low + small if code == 0 else high)
        out = mass(box, (5.0, mp.mpf(5) + small)) / mass(window, (1.1, np.inf))
        return float(mp.log(out) - (2 if code == 0 else 1) * mp.log(small))


@pytest.mark.parametrize("name", ("Clayton", "Frank"))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("where", PAST_A_FLOAT)
def test_a_window_past_a_margins_floats(where, kind, name):
    """The chance of the row and that of its window were both the least
    float, and the row as likely as 1, or e^665 times that if censored."""
    window, margin, digits = PAST_A_FLOAT[where]
    family, theta = {"Clayton": (Clayton, 2.0), "Frank": (Frank, 3.0)}[name]
    code, low, high = KINDS[kind]
    low, high = low or window[0], high or window[1]
    if kind == "past 6.5" and window[1] == np.inf:
        code, high = 1, low  # (as the data have it)
    one = np.ones(1)
    dims = [
        family._prepare_dim(
            sp.Weibull.from_params(list(p)),
            x * one,
            np.array([c]),
            xl * one,
            xr * one,
            tl * one,
            tr * one,
        )
        for p, x, c, xl, xr, tl, tr in (
            (margin, 6.5, code, low, high, window[0] or -np.inf, window[1]),
            ((9.0, 1.8), 5.0, 0, 5.0, 5.0, 1.1, np.inf),
        )
    ]
    known = np.ones(1, dtype=bool)
    got = family._pair_loglik((theta,), *dims, known)[0]
    if digits:
        exact = _log_of_a_row(name, theta, margin, kind, window, digits)
        assert known[0]
        np.testing.assert_allclose(got, exact, rtol=1e-9)
    elif kind == "before 6.5":
        # The whole of the window, which is over at once: the other series
        # has its law given that this one is past everything
        assert known[0]
        exact = _log_of_a_row(name, theta, (1.0, 7.0), kind, window, 4000)
        np.testing.assert_allclose(got, exact, rtol=1e-9)
    else:
        assert got < -1e20


@pytest.mark.parametrize("censored", (False, True))
@pytest.mark.parametrize("family", (Clayton, Gumbel, Frank, AMH, Gaussian))
def test_margins_given_past_their_floats_are_no_peak(family, censored):
    """A fit with the margin given as a Weibull(1, 1e4), of lives observed
    from 2.2 on, had a log-likelihood of 1,321.7."""
    x = np.array([[15.0, 8.0], [11.0, 14.6], [3.5, 5.0], [6.5, 9.4], [9, 3.0]])
    c = np.zeros(x.shape, dtype=int)
    c[1::2, 0] = censored
    t = np.array([[[2.2, np.inf], [1.1, np.inf]]] * len(x))
    other = sp.Weibull.from_params([9.0, 1.8])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        far = family.fit(
            x, c=c, t=t, margins=[sp.Weibull.from_params([1.0, 1e4]), other]
        )
        joint = family.fit(x, c=c, t=t, margins=[sp.Weibull] * 2, how="MLE")
    assert far.neg_ll() > 1e100
    region = joint._lr_region()
    for scale, shape in ((1.0, 1e4), (4e-15, 1.86e16)):
        one = np.array(region.params, dtype=float)
        one[-4:-2] = scale, shape
        assert region.neg_ll(one) > 1e100 > region.neg_ll(region.params)


def test_a_regressions_margin_past_its_floats_is_no_peak():
    x = np.array([[15.0, 8.0], [11.0, 14.6], [3.5, 5.0], [6.5, 9.4], [9, 3.0]])
    c = np.zeros(x.shape, dtype=int)
    c[1::2, 0] = 1
    t = np.array([[[2.2, np.inf], [1.1, np.inf]]] * len(x))
    Z = np.array([[-1.0], [0.5], [0.0], [1.0], [-0.5]])
    model = CopulaRegression.fit(
        x,
        c=c,
        t=t,
        Z=[Z, None],
        copula=Frank,
        margins=[sp.WeibullPH, sp.Weibull],
        how="MLE",
    )
    region = model._lr_region()
    far = np.array(region.params, dtype=float)
    far[1:4] = 1.0, 1e4, 0.1
    assert region.neg_ll(far) > 1e100


@pytest.mark.parametrize("nu", (30.0, 300.0, 1e4, 1e8, 1e14))
def test_the_two_forms_of_a_t_tail_meet(nu):
    """On either side of ``exp(-700)``, where the series takes over from
    ``stdtr``."""
    low, high = 1.0, 60.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        with mp.workdps(50):
            deep = _far_t_tail(nu, middle) < -700
        low, high = (low, middle) if deep else (middle, high)
    log_t = low + np.array([-1e-3, -1e-6, 1e-6, 1e-3])
    with mp.workdps(50):
        exact = np.array([float(_far_t_tail(nu, s)) for s in log_t])
    assert (exact[:2] > -700).all() and (exact[2:] < -700).all()
    got = _scores._log_t_tail(nu, log_t)
    np.testing.assert_allclose(got, exact, rtol=1e-12)


@pytest.mark.parametrize("name", UNDERFLOWN)
def test_failures_whose_hazard_overflows_are_no_peak(name):
    """No window at all: values of 3 to 15 of a Weibull(1, 1e4) have a
    hazard that is no float, and the copula's density at the last score was
    e^(5e11) for each."""
    family = UNDERFLOWN[name][0]
    x = np.array([[15.0, 8.0], [11.0, 14.6], [3.0, 5.0], [6.5, 9.4], [9, 3.5]])
    margin = sp.Weibull.from_params([1.0, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(x, margins=[margin, margin])
    assert 1e3 < model.neg_ll() < 1e5


@pytest.mark.parametrize("censored", (False, True))
@pytest.mark.parametrize("family", (Clayton, Frank, Gaussian, StudentT))
def test_three_series_with_a_margin_past_its_floats(family, censored):
    """Late entry with one margin's hazard past the scores, and past the
    floats: a Gaussian's log-likelihood was +2,621 with these censored."""
    x = np.array(
        [
            [5.1, 4.2, 7.7],
            [11.3, 9.0, 14.1],
            [3.4, 6.6, 2.9],
            [8.2, 12.5, 6.0],
            [6.9, 3.8, 5.2],
            [14.0, 8.8, 9.9],
        ]
    )
    c = np.zeros(x.shape, dtype=int)
    c[::3, 0] = censored
    t = np.full((*x.shape, 2), [2.2, np.inf])
    near = sp.Weibull.from_params([9.0, 1.8])
    for shape in (35.0, 1e4):
        far = sp.Weibull.from_params([1.0, shape])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = family.fit(x, c=c, t=t, margins=[far, near, near])
        assert 1e20 < model.neg_ll() < np.inf


def test_an_interval_past_a_margins_scores():
    """A cumulative hazard of 3e13 at its start, with no window: the row's
    chance is that of the interval."""
    one, none = np.ones(1), np.full(1, np.inf)
    margins = [
        sp.Weibull.from_params(p) for p in ([280.7, 0.996], [1.27, 9.84])
    ]
    dims = [
        Gumbel._prepare_dim(m, x * one, np.array([c]), lo, hi, -none, none)
        for m, x, c, lo, hi in (
            (margins[0], 21.0, 0, 21.0 * one, 21.0 * one),
            (margins[1], 30.6, 2, 30.0 * one, 31.0 * one),
        )
    ]
    known = np.ones(1, dtype=bool)
    got = Gumbel._pair_loglik((2.0,), *dims, known)[0]
    # (and what a Gumbel's dependence adds that far out, which is not known)
    assert not known[0]
    np.testing.assert_allclose(got, -float(margins[1].Hf(30.0)), rtol=1e-2)


def test_a_density_that_is_no_float_keeps_the_share_that_fails():
    """The log density past the smallest float (``e^-900``), of a margin of
    which one in ten fails at 0."""
    params = [1.0, np.log(900.0) / np.log(6.5)]
    margin = sp.Weibull.from_params(params, f0=0.1)
    one, none = np.ones(1), np.full(1, np.inf)
    dim = Clayton._prepare_dim(
        margin, 6.5 * one, np.zeros(1, int), one, one, -none, none
    )
    exact = sp.Weibull.log_df(6.5 * one, *params) + np.log(0.9)
    assert exact[0] < -880
    np.testing.assert_allclose(dim["logf"], exact, rtol=1e-12)


#: Margins of which some fail at 0 (``f0``) and some never (``p`` is the
#: share that fails), with a cumulative hazard of 900 at 6.5
SHARES = {"f0": (0.1, 1.0), "p": (0.0, 0.6), "both": (0.1, 0.6)}
TABLE_WINDOWS = {
    "no window": (0.0, np.inf),
    "late entry": (2.2, np.inf),
    "closed": (2.2, 20.0),
}


def _log_of_rows(name, theta, rows):
    """The log-likelihood of a row of any number of series, each ``(F, code,
    low, high, window)``, by the definition: the mass of its box over that
    of its window, each a sum over corners."""

    def generator(u):
        if name == "Clayton":
            return u**-theta - 1 if u else mp.inf
        return -mp.log(mp.expm1(-theta * u) / mp.expm1(-theta))

    def joint(us):
        if min(us) == 0:
            return mp.mpf(0)
        s = sum(generator(u) for u in us)
        if name == "Clayton":
            return (1 + s) ** (-1 / mp.mpf(theta))
        return -mp.log1p(mp.exp(-s) * mp.expm1(-theta)) / theta

    def mass(boxes):
        ends = [(F(a), F(b)) for F, a, b in boxes]
        return sum(
            (-1) ** (len(pick) - sum(pick))
            * joint([e[i] for e, i in zip(ends, pick)])
            for pick in itertools.product((0, 1), repeat=len(ends))
        )

    small = mp.mpf(10) ** -300
    boxes, scale = [], mp.mpf(0)
    for F, code, low, high, _ in rows:
        boxes.append((F, mp.mpf(low), low + small if code == 0 else high))
        scale += mp.log(small) if code == 0 else 0
    whole = mass([(F, *window) for F, _, _, _, window in rows])
    return float(mp.log(mass(boxes)) - mp.log(whole) - scale)


@pytest.mark.parametrize("series", (2, 3))
@pytest.mark.parametrize("name", ("Clayton", "Frank"))
@pytest.mark.parametrize("window", TABLE_WINDOWS)
@pytest.mark.parametrize("share", SHARES)
def test_margins_with_a_share_that_fails_at_0_or_never(
    share, window, name, series
):
    """Every kind of row, against the definition in 2,000 digits. (Three
    series take a chance no nearer to 0 or 1 than 1e-12, so that only their
    failures are out there; the other rows are in the margin's body.)"""
    (f0, p), (start, stop) = SHARES[share], TABLE_WINDOWS[window]
    family, theta = {"Clayton": (Clayton, 2.0), "Frank": (Frank, 3.0)}[name]
    if series > 2:
        family = for_axes(name, series)
    shape = float(np.log(900.0) / np.log(6.5))
    out, body = (1.0, shape), (1.0, shape) if series == 2 else (5.0, 1.8)
    near = sp.Weibull.from_params([9.0, 1.8])

    def own(a, b, share, at_0):
        def F(t):
            if t == np.inf:
                return mp.mpf(1)
            if t < 0:
                return mp.mpf(0)
            weibull = -mp.expm1(-((mp.mpf(t) / a) ** mp.mpf(b)))
            return at_0 + (mp.mpf(share) - at_0) * weibull

        return F

    one = np.ones(1)
    before = start if start else -1.0
    # (as the data have them: censored to the window's end where it has one)
    past = (1, 6.5, np.inf) if stop == np.inf else (2, 6.5, stop)
    kinds = [(0, 6.5, 6.5), past, (2, 5.5, 6.5), (2, 3.0, 5.0)]
    kinds.append((2, start, 6.5) if start else (-1, before, 6.5))
    for code, low, high in kinds:
        values = [(5.0, near)] * (series - 1)
        at = out if code == 0 else body
        far = sp.Weibull.from_params(list(at), lfp_p=p, f0=f0)
        dims = [
            family._prepare_dim(
                margin,
                x * one,
                np.array([c]),
                a * one,
                b * one,
                (tl or -np.inf) * one,
                tr * one,
            )
            for margin, x, c, a, b, tl, tr in [
                (far, 6.5, code, low, high, start, stop),
                *[(m, y, 0, y, y, 1.1, np.inf) for y, m in values],
            ]
        ]
        known = np.ones(1, dtype=bool)
        got = family._rows_loglik((theta,), dims, known)[0]
        with mp.workdps(2000):
            exact = _log_of_rows(
                name,
                theta,
                [
                    (own(*at, p, f0), code, low, high, (before, stop)),
                    *[
                        (own(9.0, 1.8, 1.0, 0.0), 0, y, y, (1.1, np.inf))
                        for y, _ in values
                    ],
                ],
            )
        if known[0]:
            row = str((code, low, high))
            np.testing.assert_allclose(got, exact, rtol=1e-7, err_msg=row)
        else:
            # (an interval of no width in F: at the floor, and said to be)
            assert code == 2 and got < -600 and exact < -450


@pytest.mark.parametrize(
    "family, theta, exact",
    [
        (Gaussian, 0.5, -7.08e11),
        (Gaussian, 0.05, -5.3e9),
        (RotatedCopula(Clayton, 180), 2.0, -4.2e12),
        (Frank, 3.0, -3.3972406),
        (Clayton, 2.0, -3.7813423),
    ],
)
def test_a_dependence_that_goes_on_past_the_scores(family, theta, exact):
    """A first series that is over at once after an entry past its scores,
    and what it says of the second, a failure at 5: a value where the copula
    comes to an end there, and else none (-5.27, known, for a Gaussian of
    0.05)."""
    one, none = np.ones(1), np.full(1, np.inf)
    far = sp.Weibull.from_params([1.0, 36.0])
    near = sp.Weibull.from_params([9.0, 1.8])
    dims = [
        family._prepare_dim(
            far, one, np.array([2]), 2.2 * one, 6.5 * one, 2.2 * one, none
        ),
        family._prepare_dim(
            near, 5 * one, np.array([0]), 5 * one, 5 * one, -none, none
        ),
    ]
    known = np.ones(1, dtype=bool)
    got = family._pair_loglik((theta,), *dims, known)[0]
    if exact > -10:
        assert known[0]
        np.testing.assert_allclose(got, exact, atol=1e-6)
    else:
        assert not known[0] and got < -1e6


@pytest.mark.parametrize("family", (Gumbel, Joe, Gaussian, StudentT))
def test_a_chance_held_at_the_last_score_is_no_peak(family):
    """A life known to be past its entry, just inside the last score, beside
    an ordinary failure: e^(2.2e10) for a Gumbel, and known."""
    one, none = np.ones(1), np.full(1, np.inf)
    margins = [
        sp.Weibull.from_params(p) for p in ([280.7, 0.996], [1.27, 9.84])
    ]
    dims = [
        family._prepare_dim(
            m, x * one, np.array([c]), x * one, x * one, lo, hi
        )
        for m, x, c, lo, hi in (
            (margins[0], 21.0, 0, -none, 31.5 * one),
            (margins[1], 18.36, 1, 18.36 * one, none),
        )
    ]
    theta = {Gumbel: (2.0,), Joe: (2.0,), Gaussian: (0.95,)}
    known = np.ones(1, dtype=bool)
    got = family._pair_loglik(theta.get(family, (0.95, 4.0)), *dims, known)
    assert got[0] < -100
    if family in (Gumbel, Joe):
        assert not known[0]


@pytest.mark.parametrize("entry", (-np.inf, 13.0, 14.2, 16.0))
@pytest.mark.parametrize("family", (Clayton, Frank, Gumbel, Gaussian))
def test_one_unit_past_the_scores_leaves_the_fit_to_the_others(family, entry):
    """One unit of 61 still running at a cumulative hazard of 1e12 or 1e13
    of the margin given: next to it, the others' likelihood keeps its digits
    and theta moves from where its search began.

    With an entry past the last score (16, a hazard of 1.1e12) what the row
    says is worked out, and for a Gumbel or a Gaussian outweighs the sixty: so
    long a life beside an ordinary one is e^(1e13 (theta - 1)) or e^(1e13
    rho^2 / 2) times less likely than with no dependence. The Clayton and the
    Frank have none that far out."""
    margins = [sp.Weibull.from_params(p) for p in ([10.0, 2.0], [1.0, 10.0])]
    x = Clayton.from_params([1.5], margins).random(60, random_state=3)
    x = np.vstack([x, [8.0, 16.0 if entry < 0 else 20.0]])
    c = np.zeros(x.shape, dtype=int)
    c[-1, 1] = 1
    t = np.full((*x.shape, 2), [-np.inf, np.inf])
    t[-1, 1, 0] = entry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(x, c=c, t=t, margins=margins)
        ordinary = family.fit(x[:-1], margins=margins)
    tau, others = model.kendall_tau(), ordinary.kendall_tau()
    if entry == 16.0 and family in (Gumbel, Gaussian):
        assert abs(tau) < 1e-4
    else:
        assert 0.1 < tau < others + 0.1


@pytest.mark.parametrize("entry, end", [(15.0, 20.0), (1e35, 1e40)])
@pytest.mark.parametrize("family", (Clayton, Frank))
def test_a_window_past_a_given_margins_scores_leaves_the_search(
    family, entry, end
):
    """One unit in 61 known to be past its entry, where the margin given has a
    cumulative hazard of 6e11 or none that a float holds, and still running:
    its log-likelihood, -1e13 or not known, moves with nothing that is
    estimated. The other rows were lost in the digits of the sum: the search
    for ``theta`` stayed where it began, with no bounds. These two copulas
    have no dependence that far out in the second series, so that the unit
    says of ``theta`` what one still running at 2.5 says."""
    margins = [sp.Weibull.from_params(p) for p in ([10.0, 2.0], [1.0, 10.0])]
    pairs = Clayton.from_params([1.5], margins).random(60, random_state=3)
    c = np.zeros((61, 2), dtype=int)
    c[-1, 1] = 1

    def fitted(since, last):
        t = np.full((61, 2, 2), [-np.inf, np.inf])
        t[-1, 1, 0] = since
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = family.fit(
                np.vstack([pairs, [8.0, last]]), c=c, t=t, margins=margins
            )
            bounds = [
                model.param_cb("theta", method=how) for how in ("wald", "lr")
            ]
        return model, bounds

    model, bounds = fitted(entry, end)
    near, known = fitted(-np.inf, 2.5)
    np.testing.assert_allclose(model.params, near.params, rtol=1e-6)
    np.testing.assert_allclose(bounds, known, rtol=1e-5)
    assert model.neg_ll() > 1e12


@pytest.mark.parametrize("family", (Clayton, Frank, Gumbel, Gaussian))
def test_a_margin_given_far_from_late_entries_is_not_likely(family):
    """The example of #2518: the first margin has a hazard that no float holds
    at the age of entry. The log-likelihood was +1321.7."""
    x = np.array([[15, 8], [11, 14.6], [3.5, 5], [6.5, 9.4], [9, 3]])
    c = np.array([[0, 0], [1, 0], [0, 0], [1, 0], [0, 0]])
    t = np.array([[[2.2, np.inf], [1.1, np.inf]]] * 5)
    far = sp.Weibull.from_params([1.0, 1e4])
    near = sp.Weibull.from_params([9.0, 1.8])
    with pytest.warns(UserWarning, match="check that the row is right"):
        model = family.fit(x, c=c, t=t, margins=[far, near])
    assert -model.neg_ll() < -1e13
