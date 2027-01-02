"""Bounds of a promotion-time cure regression whose data show no plateau, so
that ``theta`` runs off and the share that never fails is as good as 0.

Some units never fail at any parameters, so the mean life is infinite, and so
are its bounds; they were those of an integral that did not see the share.
And a parameter's likelihood-ratio bound is where its profile, the best over
every ``theta``, crosses the critical value; the search stayed where the fit
is, at a ``theta`` without end, though a ``theta`` of a few units does better
away from the estimate."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import precision
from surpyval._likelihood_ratio.search import _LRPath
from surpyval.univariate.regression._likelihood_ratio import lr_search

X = [1.0, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9]
Z = [[0], [1]] * 6
LEFT = [0, 0, -1, 0, 0, -1] * 2
BASELINES = {"LogLogistic": None, "Weibull": LEFT, "Exponential": LEFT}


@pytest.fixture(scope="module", params=list(BASELINES))
def fitted(request):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = sp.PromotionTimeCure(getattr(sp, request.param))
        return fitter.fit(X, Z=Z, c=BASELINES[request.param])


@pytest.mark.parametrize("alpha", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_the_bounds_of_an_infinite_mean_are_infinite(fitted, bound, alpha):
    assert fitted.params[list(fitted.parameter_names).index("theta")] > 1e6
    assert np.isinf(fitted.mean([0]))
    for rows in ([[0]], Z[:2]):
        got = fitted.mean_cb(rows, alpha_ci=alpha, bound=bound, method="lr")
        assert np.all(np.isposinf(got))


def test_the_other_methods_say_so_too(fitted):
    for method in ("bootstrap", "bca"):
        got = fitted.mean_cb(
            [0], method=method, n_boot=20, random_state=1, alpha_ci=0.2
        )
        assert np.all(np.isposinf(got))
    with warnings.catch_warnings():
        # (the fit has no maximum, and so no covariance)
        warnings.simplefilter("ignore")
        assert not np.any(np.isfinite(fitted.mean_cb([0])))
    # (the mean up to a time is finite)
    assert 0 < fitted.rmst(9.0, [0])["rmst"] < 9


def test_a_good_fit_with_a_share_too_small_to_see():
    """The Wald bounds were [6.53, 12.80], on a fit verified to be the
    best (#2526)."""
    x = [8.4, 10.7, 7.9, 5.1, 4.2, 5.9, 8.0, 2.9, 16.2, 2.8, 6.7, 2.2]
    rows = [[0], [0], [0], [0], [1], [1], [0], [1], [0], [1], [1], [1]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.PromotionTimeCure(sp.LogNormal).fit(
            x, Z=rows, c=[0] * 5 + [1] + [0] * 6
        )
        assert model.maximum == "verified"
        assert np.isinf(model.mean([0]))
        for method in ("wald", "lr"):
            assert np.all(np.isposinf(model.mean_cb([0], method=method)))


def _profile(model, shape):
    """The deviance of the best parameters with ``shape`` held, searched from
    many places: ``theta`` from 4 to 1e10 and the time scale that goes with
    it."""
    data, neg_ll = model.data, model.model.neg_ll

    def deviance(q):
        # (q: log theta, the log of what theta F0 is at 4, the coefficient)
        if abs(q[0]) > 25:  # (past there the time scale leaves the doubles)
            return 1e6
        alpha = 4.0 * np.exp((q[0] - q[1]) / shape)
        with np.errstate(all="ignore"):
            nll = neg_ll(data, alpha, shape, np.exp(q[0]), q[2])
        d = 2 * (float(nll) - float(model.neg_ll()))
        return d if np.isfinite(d) else 1e6

    best = np.inf
    for log_theta in (1.5, 4.0, 14.0, 23.0):
        q = np.array([log_theta, 0.0, -0.2])
        for _ in range(2):
            found = minimize(
                deviance,
                q,
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 600},
            )
            q = found.x
        best = min(best, found.fun)
    return best


@pytest.mark.parametrize("alpha", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("fitted", ["LogLogistic", "Weibull"], indirect=True)
def test_the_shape_is_bounded_where_its_profile_crosses(fitted, alpha):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ends = fitted.param_cb("beta", alpha_ci=alpha, method="lr")
    crit = chi2.ppf(1 - alpha, 1)
    assert 0 < ends[0] < fitted.params[1] < ends[1]
    assert not said
    for end in ends:
        np.testing.assert_allclose(_profile(fitted, end), crit, rtol=1e-4)


def test_a_crossing_far_along_the_level_is_seen_from_nearer(fitted):
    """The walk to an end goes along the level in ``theta``, how far is of
    rounding: past 1e8 times the fit's, the end was left open (0) on one
    version of Python and given on another."""
    searches = lr_search(fitted, False)
    names = list(fitted.parameter_names)
    idx, k = names.index("theta_coef_0"), names.index("theta")
    far = np.array(fitted.params, dtype=float)
    far[k] *= 1e10
    if "alpha" in names:
        far[0] *= 1e10 ** (1 / far[1])
    else:
        far[0] /= 1e10
    far[idx] += 0.5
    near = searches._lr_problem().nearer()(searches, far, idx)
    assert near[idx] == far[idx]
    assert near[k] < 1e9
    crit = 2 * (searches._lr_neg_ll(near) - searches._lr_reference_nll())
    assert crit > 0.1
    assert searches._lr_same_nearer(far, idx, crit)
    assert not searches._lr_same_nearer(far, idx, crit + 0.01)
    # (one that is not far is for the doubles, and theta has none nearer)
    assert not searches._lr_same_nearer(near, idx, crit)
    assert not searches._lr_same_nearer(far, k, crit)


def test_a_walk_goes_on_past_a_point_far_along_the_level(fitted):
    """Where the walk to an end is at a step, far along that level, it
    stopped, and left the side open, as often as rounding had taken it there:
    a lower bound of 0 on the release run's Python 3.11, and for one in five
    of data that differ in their twelfth digit."""
    searches = lr_search(fitted, False)
    names = list(fitted.parameter_names)
    idx, k = names.index("theta_coef_0"), names.index("theta")
    theta = np.array(fitted.params, dtype=float)
    theta[k] *= 1e10
    if "alpha" in names:
        theta[0] *= 1e10 ** (1 / theta[1])
    else:
        theta[0] /= 1e10
    theta[idx] += 0.5
    coords, _ = searches._lr_coords()
    path = _LRPath()
    free = [j for j in range(len(theta)) if j != idx]

    def stops(at):
        u = np.array([coords[j].to_u(at[j]) for j in free])
        path.w, path.u, path.f = [], [], []
        w = coords[idx].to_u(at[idx])
        path.add(w, u, searches._lr_neg_ll(at))
        return searches._lr_far_test(idx, coords[idx], path)(w)

    assert precision.is_far(theta, np.asarray(fitted.params, dtype=float))
    # (the best there, as the walk's own points are)
    near = searches._lr_problem().nearer()(searches, theta, idx)
    unit = near[k] / theta[k]
    theta[0] = near[0] * (
        unit if "alpha" not in names else unit ** (-1 / near[1])
    )
    for j in set(free) - {0, k}:
        theta[j] = near[j]
    assert precision.is_far(theta, np.asarray(fitted.params, dtype=float))
    assert not stops(theta)
    # One that is far for the coefficient's sake has none nearer
    theta[idx] = 1e10
    assert stops(theta)


def test_the_short_bound_of_twelve_rows():
    """It was 3.164, where the deviance is 2.54 of the 3.84 allowed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.PromotionTimeCure(sp.LogLogistic).fit(X, Z=Z)
    ends = model.param_cb("beta", method="lr")
    np.testing.assert_allclose(ends, [1.263234, 3.496482], rtol=1e-5)
    np.testing.assert_allclose(
        model.param_cb("beta", method="lr", alpha_ci=0.025, bound="upper"),
        ends[1],
        rtol=1e-9,
    )


UNITS_X = [
    12.67,
    11.79,
    10.56,
    18.0,
    11.26,
    5.18,
    18.0,
    14.36,
    3.2,
    10.89,
    8.61,
    4.79,
    13.64,
    4.8,
    4.48,
    2.85,
    3.31,
    4.74,
    14.48,
    13.13,
    7.3,
    16.72,
    13.24,
    10.04,
    4.14,
]
UNITS_Z = [
    [1.19, 0.15],
    [1.0, 0.34],
    [-0.58, 1.49],
    [1.7, -0.68],
    [-0.86, 0.55],
    [-0.36, -1.26],
    [-0.05, 0.69],
    [0.37, 1.53],
    [-0.8, 0.11],
    [-0.67, -1.73],
    [-0.67, -0.25],
    [0.05, 0.57],
    [-0.6, 0.51],
    [-0.51, -1.16],
    [-1.61, -0.58],
    [-0.93, 0.2],
    [0.1, -1.53],
    [-0.3, 0.63],
    [0.6, 0.83],
    [0.11, 1.49],
    [-1.2, -0.99],
    [0.37, -0.25],
    [0.52, -0.79],
    [0.34, 1.42],
    [-0.17, -0.39],
]


@pytest.mark.parametrize("unit", [1e4, 1e-4])
def test_the_unit_of_a_covariate_does_not_move_a_bound(unit):
    """In a unit of 1e4 the search for a start of its own did not leave its
    first place, and this upper bound was open, with a warning."""

    def ends(unit):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.PromotionTimeCure(sp.LogLogistic).fit(
                UNITS_X,
                Z=np.array(UNITS_Z) * unit,
                c=[int(x == 18.0) for x in UNITS_X],
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            coef = model.param_cb(
                "theta_coef_1", alpha_ci=0.01, bound="upper", method="lr"
            )
            beta = model.param_cb("beta", method="lr")
        return [*np.ravel(coef) * unit, *beta]

    here = ends(1.0)
    np.testing.assert_allclose(here, [0.276, 1.681, 3.409], atol=2e-3)
    np.testing.assert_allclose(ends(unit), here, rtol=1e-6)


GAMMAS = {
    # the start's own search met a theta of 0, and divided by it
    "twelve": (
        [
            2.99,
            0.71,
            14.31,
            14.01,
            5.48,
            8.75,
            27.44,
            13.28,
            4.91,
            5.83,
            9.23,
            16.84,
        ],
        [
            -1.54,
            0.06,
            1.29,
            -0.53,
            -0.65,
            1.0,
            0.35,
            0.33,
            -0.98,
            -0.57,
            -1.52,
            -0.42,
        ],
        [0, 0, -1, -1, -1, 0, -1, -1, 0, 0, -1, 0],
        0.2,
    ),
    # a start past the region sent the walk on along the level in theta, to
    # where doubles cannot confirm the crossing, and the upper end was open
    "twenty-five": (
        [
            2.21,
            17.19,
            8.84,
            3.77,
            2.19,
            12.67,
            17.91,
            14.68,
            10.87,
            2.8,
            4.57,
            15.66,
            5.08,
            7.39,
            9.94,
            6.03,
            10.67,
            4.23,
            8.58,
            9.41,
            2.0,
            13.91,
            0.68,
            6.06,
            12.46,
        ],
        [
            1.42,
            -0.99,
            -1.77,
            1.66,
            1.08,
            -0.27,
            -0.69,
            -0.44,
            0.24,
            2.58,
            2.43,
            -0.04,
            1.48,
            0.16,
            -0.67,
            -0.4,
            -0.38,
            0.22,
            1.38,
            1.06,
            0.76,
            -0.13,
            0.97,
            0.27,
            -0.67,
        ],
        [
            -1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            -1,
            -1,
            -1,
            0,
            0,
            0,
            0,
            -1,
            0,
            0,
            0,
            0,
            0,
            -1,
            -1,
            -1,
            0,
        ],
        0.2,
    ),
}


@pytest.mark.parametrize(
    "name, end", [("twelve", 2.629180), ("twenty-five", 2.210304)]
)
def test_the_upper_end_of_a_gammas_shape_is_found(name, end):
    x, z, c, alpha = GAMMAS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.PromotionTimeCure(sp.Gamma).fit(
            x, Z=np.array(z)[:, None], c=c
        )
        found = model.param_cb("alpha", alpha_ci=alpha, method="lr")
    np.testing.assert_allclose(found[1], end, rtol=1e-5)


def test_a_fit_with_a_plateau_is_searched_as_it_was():
    rng = np.random.default_rng(1)
    x, c = 10 * rng.weibull(1.7, 40), np.zeros(40, dtype=int)
    x[:10], c[:10] = 60.0, 1
    rows = np.arange(40.0)[:, None] % 2
    model = sp.PromotionTimeCure(sp.Weibull).fit(x, Z=rows, c=c)
    from surpyval.univariate.regression._likelihood_ratio import lr_search

    search = lr_search(model, reported=True)
    for idx in range(4):
        at = np.asarray(model.params, dtype=float)
        assert model.model.dist._lr_profile_starts(search, at, idx) == []
