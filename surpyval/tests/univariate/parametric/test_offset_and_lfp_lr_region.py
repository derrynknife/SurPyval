"""Likelihood-ratio bounds of offset and limited-failure models where the
other parameters have two best fits (#2074), or where the likelihood is
unbounded at the first failure and the region ends before it (#2075).

The expected ends of the offset models were worked out apart from the
package: a parameter, a quantile or ``sf`` held at a value, the best of the
rest from a grid over the two coordinates left and a zoom on its five
highest points, on likelihoods written out in numpy, and the first crossing
of the critical value going out from the estimate, with the offset kept on
the estimate's side of the highest point of its own profile."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2, weibull_min

import surpyval as sp
from surpyval.univariate.parametric import _bound_check
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    ExtendedLikelihoodRatio,
)

# 20 failures among 56 units, 36 of them running at 234.93
FAILED = [
    149.12, 165.81, 219.4, 210.77, 214.44, 206.08, 151.28, 165.56, 167.39,
    153.32, 197.59, 130.5, 128.27, 192.02, 160.86, 148.77, 183.75, 154.82,
    157.82, 133.52,
]  # fmt: skip
# 17 failures among 35 units
TWO_FITS_X = [
    0.9312, 0.7748, 0.9749, 1.0689, 0.7625, 1.0416, 0.7691, 0.8071, 0.9214,
    0.865, 1.2344, 1.0626, 0.8328, 1.3122, 1.1037, 1.0225, 1.0694, 1.3936,
    1.1229, 1.1177, 1.4109, 1.2205, 0.7145, 1.1593, 0.9355, 1.2959, 1.4054,
    0.9334, 0.7165, 0.9072, 1.3424, 0.8805, 1.0104, 1.0655, 1.2306,
]  # fmt: skip
TWO_FITS_C = [
    0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
    1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1,
]  # fmt: skip
# 18 failures; and 17 among 33 units
COMPLETE_X = [
    12.84, 7.97, 13.73, 17.83, 20.22, 10.06, 14.31, 9.33, 14.74, 13.19,
    15.36, 12.94, 14.82, 14.29, 11.87, 10.57, 13.12, 12.12,
]  # fmt: skip
CENSORED_X = [
    24.77, 26.96, 23.42, 29.38, 24.02, 24.89, 26.39, 19.9, 25.84, 25.71,
    22.56, 23.97, 28.35, 21.99, 20.27, 23.3, 21.79, 20.0, 23.07, 23.35,
    22.89, 25.2, 24.19, 19.25, 30.83, 22.95, 21.69, 22.34, 29.33, 26.48,
    19.87, 26.93, 21.25,
]  # fmt: skip
CENSORED_C = [
    0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0,
    0, 1, 0, 1, 1, 1, 1, 0, 1,
]  # fmt: skip


def lfp_model():
    x = FAILED + [234.93] * 36
    return sp.Weibull.fit(x, c=[0] * 20 + [1] * 36, lfp=True)


MODELS = {
    "two fits": lambda: sp.Weibull.fit(TWO_FITS_X, c=TWO_FITS_C, offset=True),
    "complete": lambda: sp.Weibull.fit(COMPLETE_X, offset=True),
    "censored": lambda: sp.Weibull.fit(CENSORED_X, c=CENSORED_C, offset=True),
}


@pytest.mark.parametrize(
    "data, name, alpha_ci, bound, end, expected",
    [
        ("two fits", "alpha", 0.2, "two-sided", 1, 0.78018621),
        ("complete", "alpha", 0.05, "two-sided", 1, 34.662245),
        ("complete", "beta", 0.01, "two-sided", 0, 1.1033941),
        ("censored", "alpha", 0.01, "lower", 0, 6.2098667),
        ("censored", "beta", 0.01, "lower", 0, 1.0195106),
        ("censored", "alpha", 0.05, "upper", 0, 38.820316),
        ("censored", "alpha", 0.05, "two-sided", 1, 847.30281),
    ],
)
def test_an_offset_models_bound_ends_with_its_region(
    data, name, alpha_ci, bound, end, expected
):
    model = MODELS[data]()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(name, alpha_ci=alpha_ci, bound=bound, method="lr")
    assert got[end] == pytest.approx(expected, rel=1e-5)


def test_the_limited_share_past_the_crossing_of_the_first_fit():
    # Held at the bound, the best fit of the rest (Nelder-Mead from the
    # two of them, on the likelihood written out) is at the critical value;
    # at 0.53305, where the search used to stop, it is 6.075.
    model = lfp_model()
    x = np.array(FAILED)

    def neg_ll(alpha, beta, p):
        life = weibull_min(beta, scale=alpha)
        failed = np.log(p) + life.logpdf(x)
        return -failed.sum() - 36 * np.log1p(-p * life.cdf(234.93))

    top = neg_ll(*model.params, model.lfp_p)

    def drop(p):
        fits = [
            minimize(
                lambda u: 2 * (neg_ll(*np.exp(u), p) - top),
                np.log(start),
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 5000},
            ).fun
            for start in ((183.0, 6.2), (213.0, 4.3))
        ]
        return min(fits)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        upper = model.param_cb("lfp_p", alpha_ci=0.01, method="lr")[1]
    critical = chi2.ppf(0.99, 1)
    assert drop(upper) == pytest.approx(critical, abs=1e-5)
    assert drop(0.53305) == pytest.approx(6.0752, abs=1e-3)
    assert upper == pytest.approx(0.564712, rel=1e-5)


@pytest.mark.parametrize(
    "on, at, bound, expected",
    [
        ("sf", 24.0, "lower", 0.49367898),
        ("sf", 24.0, "upper", 0.85003555),
        ("quantile", 0.1, "lower", 19.090126),
        ("quantile", 0.1, "upper", 23.180591),
    ],
)
def test_a_function_has_a_bound_where_the_region_ends_before_the_corner(
    on, at, bound, expected
):
    # The offset's profile deviance is highest at 5.579, 2.5e-5 from the
    # first failure, and the critical value is 5.412. These were nan.
    model = MODELS["censored"]()
    ask = model.cb if on == "sf" else model.quantile_cb
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = ask([at], alpha_ci=0.01, bound=bound, method="lr")
    assert got[0] == pytest.approx(expected, rel=1e-5)


def test_the_region_that_does_reach_the_corner_keeps_its_answers():
    # At 99% two-sided the critical value, 6.635, is above that 5.579
    model = MODELS["censored"]()
    np.testing.assert_array_equal(
        model.param_cb("beta", alpha_ci=0.01, method="lr")[0], 0.0
    )
    np.testing.assert_array_equal(
        model.param_cb("alpha", alpha_ci=0.01, method="lr"), [0.0, np.inf]
    )
    with pytest.warns(RuntimeWarning, match="reaches the first failure"):
        got = model.cb([24.0], alpha_ci=0.01, method="lr")
    assert np.isnan(got).all()


def test_the_order_of_the_levels_does_not_matter():
    # The walks share their points between levels: not across the level at
    # which the region reaches the corner.
    levels = (0.2, 0.05, 0.01)
    down, up = MODELS["censored"](), MODELS["censored"]()
    first = [down.param_cb("alpha", alpha_ci=a, method="lr") for a in levels]
    then = [
        up.param_cb("alpha", alpha_ci=a, method="lr") for a in levels[::-1]
    ]
    np.testing.assert_array_equal(first, then[::-1])


def test_the_shares_upper_bound_does_not_depend_on_the_level_before():
    # The 99% region reaches the first failure, where a share of 1 is
    # allowed, and the 80% one ends before it: the deviance at a share of
    # 1 is another one there (1.4 at the least, the critical value 0.708).
    # After the 99% bound the 80% one was 1, with no warning.
    failed = [
        24.374, 14.325, 22.477, 28.421, 24.354, 23.49, 20.982, 15.537,
        16.142, 21.61, 19.08, 20.8, 21.089, 20.718, 19.896, 29.342, 22.078,
    ]  # fmt: skip
    x, c = failed + [31.274] * 26, [0] * 17 + [1] * 26
    asked = {"bound": "upper", "method": "lr"}
    model = sp.Weibull.fit(x, c=c, offset=True, lfp=True)
    first = model.param_cb("lfp_p", alpha_ci=0.2, **asked)
    assert first == pytest.approx(0.4718144, rel=1e-4)
    model = sp.Weibull.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert model.param_cb("lfp_p", alpha_ci=0.01, **asked) == 1.0
    after = model.param_cb("lfp_p", alpha_ci=0.2, **asked)
    assert after == pytest.approx(first, rel=1e-9)


def test_a_first_failure_known_to_an_interval_is_no_corner():
    # The likelihood is bounded as the offset nears the end of the first
    # interval, a probability and not a density: the bounds were [0, inf].
    edges = np.array([8.4, 12.6, 16.8, 20.9])
    counts = [12, 14, 2]
    x = np.repeat(np.column_stack([edges[:-1], edges[1:]]), counts, axis=0)
    x = np.vstack([x, [[20.9, 20.9]] * 2])
    c = [2] * 28 + [1] * 2
    model = sp.Weibull.fit(x, c=c, offset=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower, upper = model.param_cb("alpha", alpha_ci=0.05, method="lr")
    hi = edges[1]
    n = np.array([*counts, 2])

    def drop(alpha):
        # the best of the rest, on a grid: a check from outside
        gap = np.exp(np.linspace(np.log(1e-9), np.log(60.0), 1500))[:, None]
        beta = np.exp(np.linspace(np.log(0.02), np.log(30.0), 1200))
        t = np.maximum(edges[:, None, None] - hi + gap, 0.0)
        sf = np.exp(-((t / alpha) ** beta))
        cells = np.concatenate([sf[:-1] - sf[1:], sf[-1:]])
        with np.errstate(divide="ignore"):
            ll = np.tensordot(n, np.log(cells), axes=1)
        return 2 * (-model.neg_ll() - ll.max())

    assert 0 < lower < model.alpha < upper < np.inf
    for end in (lower, upper):
        assert drop(end) == pytest.approx(chi2.ppf(0.95, 1), abs=2e-2)


@pytest.mark.parametrize(
    "make, name, alpha_ci, short",
    [
        (lfp_model, "lfp_p", 0.01, 0.53305),
        (MODELS["two fits"], "alpha", 0.2, 0.764),
    ],
    ids=["lfp", "offset"],
)
def test_bound_check_finds_the_second_fit(
    make, name, alpha_ci, short, monkeypatch
):
    model = make()
    check = model.bound_check(name, alpha_ci=alpha_ci)
    assert check.status == ["agrees", "agrees"], check
    right = model.param_cb(name, alpha_ci=alpha_ci, method="lr")
    monkeypatch.setattr(
        type(model), "param_cb", lambda *a, **k: np.array([right[0], short])
    )
    check = model.bound_check(name, alpha_ci=alpha_ci)
    assert check.status == ["agrees", "short"], check


def test_bound_check_is_not_led_into_the_corner():
    # Held at 38.82, the ordinary refit runs on to the first failure,
    # where the likelihood is unbounded, and beats the fit itself.
    model = MODELS["censored"]()
    check = model.bound_check("alpha", alpha_ci=0.05, bound="upper")
    assert check.status == ["agrees"], check


def share_and_offset():
    """#2106: 60 units, about half of which ever fail."""
    r = np.random.default_rng(11)
    x = np.where(r.random(60) < 0.5, 10 + 20 * r.weibull(1.8, 60), 1e9)
    c = (x > 60).astype(int)
    return sp.Weibull.fit(np.minimum(x, 60.0), c=c, offset=True, lfp=True)


def test_bound_check_sets_a_refit_that_slid_to_the_first_failure_aside():
    # Held at 27.6224, the ordinary refit slides to within 1e-6 of the
    # first failure, where the likelihood has no upper limit, and stops
    # there with a drop of 1.17: "short", for a bound that is right.
    model = share_and_offset()
    check = model.bound_check(
        "alpha", alpha_ci=0.2, bound="two-sided", values=[27.0, 28.5]
    )
    assert check.status == ["agrees", "agrees", "inside", "outside"], check
    # The offset's own likelihood falls by more than an 80% level allows
    # on the way to the first failure, by the check's calculation and the
    # searches'
    rise = _bound_check._plain_problem(model, "alpha").rise()
    assert rise == pytest.approx(
        model._lr_extended()._lr_offset_pass()[0], 0.01
    )
    assert rise > chi2.ppf(0.8, 1)


@pytest.mark.parametrize("found", [True, False], ids=["", "none found"])
def test_a_slid_refit_says_nothing_by_itself(found, monkeypatch):
    model = share_and_offset()
    ends = np.array([15.2543, 26.0 if found else 27.6224])
    monkeypatch.setattr(type(model), "param_cb", lambda *a, **k: ends)
    if not found:
        # (no refit reaches a maximum)
        monkeypatch.setattr(
            _bound_check, "_second_starts", lambda *a: lambda: []
        )
    check = model.bound_check("alpha", alpha_ci=0.2)
    want = "short" if found else "not confirmed"
    assert check.status[1] == want, check


def test_a_region_that_reaches_the_first_failure_takes_the_slid_refit_in():
    # At 95% the region goes on to the first failure, whatever alpha is
    model = share_and_offset()
    check = model.bound_check("alpha", alpha_ci=0.05, values=[27.6224])
    assert check.status[2] == "inside", check
    assert check.drop[2] < 1.2


def test_a_fit_whose_offset_ran_off_is_searched_near_the_data_too():
    # The offset runs to minus infinity (the family's limit, the Logistic,
    # fits better than any member). The search of a function started 1e18
    # below the data, where the times are all one double: 0 for the lower
    # end of the quantile and 0.5 for sf's. And its upper end is reached
    # with the offset at 5.8, not beside the limit, which gave 39.050.
    x = [
        26.71, 32.15, 31.39, 28.56, 32.76, 24.57, 30.56, 37.78, 33.91, 29.46,
        34.29, 22.88, 31.31, 35.35,
    ]  # fmt: skip
    c = [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.LogLogistic.fit(x, c=c, offset=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta = model.param_cb("beta", alpha_ci=0.05, method="lr")
        quantile = model.quantile_cb(0.8, alpha_ci=0.05, method="lr")
        sf = model.cb(30.0, on="sf", alpha_ci=0.05, method="lr")
    assert beta[0] == pytest.approx(4.47735, rel=1e-5)
    assert beta[1] == np.inf
    np.testing.assert_allclose(np.ravel(quantile), [33.30965, 39.34842], 1e-5)
    np.testing.assert_allclose(np.ravel(sf), [0.547780, 0.927884], 1e-5)


def test_a_far_fits_bounds_reach_the_second_maximum():
    # #1926: with a function held, this fit's likelihood has a maximum by
    # the limit and one at a moderate offset. The bounds were 14.8458 and
    # 0.16273; the region reaches 15.2447 and 0.16601.
    x = [
        13.0102, 7.8023, 9.1005, 12.2346, 12.6036, 12.505, 12.957, 11.844,
    ] + [13.2959] * 12  # fmt: skip
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Weibull.fit(x, c=[0] * 8 + [1] * 12, offset=True)
    median = model.quantile_cb(0.5, alpha_ci=0.2, method="lr")
    hazard = model.cb(11.57, on="hf", alpha_ci=0.2, method="lr")
    assert np.ravel(median)[1] == pytest.approx(15.2447, rel=1e-5)
    assert np.ravel(hazard)[1] == pytest.approx(0.16601, rel=1e-4)


def test_a_far_fits_shape_ends_with_its_region():
    # A member of the family near the data, placed by hand (a gap of 25 to
    # the first failure), is inside the region at a shape far below the
    # thousands that the walk from the fit stopped at.
    rng = np.random.default_rng(4)
    x = np.round(np.sort(30.0 + 3.0 * np.log(-np.log(rng.random(30)))), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(x, offset=True)
        assert x[0] - model.gamma > 100 * np.ptp(x), model.gamma
        lower, upper = model.param_cb("beta", alpha_ci=0.05, method="lr")

    def drop(beta):
        # the offset on a grid, the scale in closed form
        gap = np.geomspace(1e-3, 1e5, 40_001)[:, None]
        t = np.log(x - x[0] + gap)
        top = t.max(axis=1, keepdims=True)
        scale = np.exp(beta * (t - top)).mean(axis=1)
        log_a = top[:, 0] + np.log(scale) / beta
        n = len(x)
        ll = n * np.log(beta) - n * beta * log_a - n
        ll = ll + (beta - 1) * t.sum(axis=1)
        limit = model._lr_extended()._lr_limit_nll()
        return 2 * (-limit - ll.max())

    assert upper == np.inf
    assert lower < 100
    assert drop(lower) == pytest.approx(chi2.ppf(0.95, 1), abs=1e-3)


# Two LogNormal fits with an offset and a limited share (scipy alone puts the
# region's ends where the tests have them: the parameter held, the rest from
# many starts). On the first, mu's walk follows a fit whose share is 1.
TO_A_SHARE_OF_ONE = [
    13.282, 13.437, 16.834, 15.784, 16.916, 18.295, 16.718, 13.174, 25.413,
    22.053, 11.13, 22.743, 12.608, 15.879, 13.435, 10.747, 13.997, 18.974,
    15.587, 13.281, 11.548,
]  # fmt: skip
SHARE_INSIDE = [
    33.032, 27.98, 21.02, 49.234, 26.638, 27.655, 20.468, 43.304, 31.973,
    22.028, 20.975, 35.472, 19.121, 52.075, 28.486, 41.903, 31.769, 22.2,
    30.76, 42.5, 65.003, 35.181, 20.333,
]  # fmt: skip


def offset_and_share(failed, end, units):
    still = units - len(failed)
    x = failed + [end] * still
    c = [0] * len(failed) + [1] * still
    return sp.LogNormal.fit(x, c=c, offset=True, lfp=True)


def test_a_second_fit_away_from_a_share_of_one():
    # The share is searched in its logit, flat at 1: the scan for a second
    # fit stayed there, and the bound was 3.16183.
    model = offset_and_share(TO_A_SHARE_OF_ONE, 25.86, 33)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("mu", alpha_ci=0.01, method="lr")
    assert got[1] == pytest.approx(4.24427, rel=1e-5)


@pytest.mark.parametrize(
    "name, bound, expected",
    [
        ("sigma", "two-sided", 3.03177185),
        ("sigma", "upper", 2.67870602),
        ("gamma", "two-sided", 19.11941),
    ],
)
def test_a_profile_whose_share_is_one_is_settled(name, bound, expected):
    # Its minimum slid along the flat logit and was read as unsettled: nan
    model = offset_and_share(SHARE_INSIDE, 68.28, 42)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(name, alpha_ci=0.2, bound=bound, method="lr")
    assert got[-1] == pytest.approx(expected, rel=1e-6)


def test_a_bound_warns_where_the_region_reaches_the_first_failure():
    # At 99% one-sided (5.412) the region is past the offset's highest
    # deviance, 3.457, and goes on beyond this number (held there, the
    # deviance is at most 2.70).
    model = offset_and_share(SHARE_INSIDE, 68.28, 42)
    with pytest.warns(RuntimeWarning) as caught:
        got = model.param_cb("mu", alpha_ci=0.01, bound="lower", method="lr")
    assert np.isfinite(got).all()
    (warning,) = caught
    text = str(warning.message)
    assert "can be short of the region's extreme at its lower end" in text
    assert "reaches the first failure" in text
    assert "bound_check('mu', alpha_ci=0.01, bound='lower')" in text
    # Not at a level whose region ends before the first failure, and not on
    # a side that is the edge of its range
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.param_cb("mu", alpha_ci=0.2, method="lr")
        plain = MODELS["censored"]()
        got = plain.param_cb("alpha", alpha_ci=0.01, method="lr")
    np.testing.assert_array_equal(got, [0.0, np.inf])


def test_a_bound_of_a_local_maximum_is_warned_of_once():
    # A fit that a limit of its family is better than warns of each of its
    # bounds already, with the same advice (the fit is only labelled so
    # here).
    model = offset_and_share(SHARE_INSIDE, 68.28, 42)
    model.maximum = "local maximum"
    with pytest.warns(RuntimeWarning) as caught:
        model.param_cb("mu", alpha_ci=0.01, bound="lower", method="lr")
    (warning,) = caught
    assert "a limit of the family fits better" in str(warning.message)


def test_a_second_fit_far_from_the_walks():
    # mu's walk ends a hair from the first failure; the other fit has the
    # offset 40 below it, and mu has no upper end: with mu held at 12 the
    # deviance is 6.2671, below 6.6349 (a grid and a zoom on a likelihood
    # apart from the package's). The bound was 3.97278, with no warning.
    failed = [
        21.748, 26.69, 26.957, 24.024, 19.56, 22.434, 22.675, 24.398,
        31.643, 19.503, 33.757, 21.543, 23.596, 22.067, 22.837,
        29.959, 23.691, 28.188, 23.008, 28.71, 22.65, 34.497, 22.577,
        19.71, 28.181, 25.942, 26.541,
    ]  # fmt: skip
    model = offset_and_share(failed, 36.829, 53)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("mu", alpha_ci=0.01, method="lr")
    assert got[1] == np.inf


OPEN_MU = [
    27.681, 26.252, 23.18, 24.787, 26.545, 26.046, 26.389, 24.448, 27.955,
    28.026, 28.359, 26.251, 26.742, 26.971, 28.232, 28.234, 24.601,
    28.263, 25.183, 27.421, 24.849, 24.815, 26.395, 27.78, 26.138, 27.427,
    26.506, 27.925, 27.881, 25.477, 26.841,
]  # fmt: skip
OPEN_BETA = [
    22.964, 19.71, 24.005, 24.424, 20.884, 26.021, 25.06, 20.547, 22.874,
    21.935, 28.616, 27.339, 27.988, 27.853, 24.218, 25.031, 27.476,
    23.712, 26.708, 25.0, 25.56, 20.956, 25.202, 24.091, 25.625, 20.082,
    23.298,
]  # fmt: skip


@pytest.mark.parametrize(
    "dist, failed, end, units, name, alpha_ci",
    [
        (sp.LogNormal, OPEN_MU, 28.458, 52, "mu", 0.2),
        (sp.Weibull, OPEN_BETA, 29.335, 30, "beta", 0.05),
    ],
    ids=["LogNormal", "Weibull"],
)
def test_a_side_that_runs_off_with_the_offset_is_open(
    dist, failed, end, units, name, alpha_ci
):
    # The profile levels off at 0.275 (LogNormal) and 3.19 (Weibull), below
    # the critical values 1.642 and 3.841, as the offset runs off. The walks
    # went on to where the times less the offset have no digits left, and
    # read a crossing in the rounding: nan, and 85,378.
    still = units - len(failed)
    x = failed + [end] * still
    c = [0] * len(failed) + [1] * still
    model = dist.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(name, alpha_ci=alpha_ci, method="lr")
    assert got[1] == np.inf


TWO_NEAR_FITS = [
    22.86, 13.535, 16.234, 20.352, 24.431, 14.324, 17.867, 24.814, 21.884,
    12.428, 15.11, 12.863, 21.328, 22.322, 14.614, 20.004, 21.133, 14.296,
    17.972, 16.98, 26.446, 16.385, 23.937, 16.405, 18.857, 26.249, 28.286,
    17.784, 30.143, 22.075, 22.297, 18.469, 18.463, 16.64, 27.509, 23.353,
]  # fmt: skip
CROSSES_LATE = [
    23.161, 20.158, 25.005, 22.837, 25.025, 19.289, 26.543, 20.879, 24.71,
    22.281, 20.928, 20.2, 21.021, 19.15, 19.987, 22.593, 24.532, 22.347,
    23.225, 26.054, 24.609, 22.436, 21.189, 19.818, 19.517, 24.532,
]  # fmt: skip


@pytest.mark.parametrize(
    "dist, failed, end, units, name, side, expected",
    [
        (sp.LogLogistic, TWO_NEAR_FITS, 30.243, 52, "alpha", 1, 18.53434),
        (sp.LogNormal, CROSSES_LATE, 27.251, 29, "gamma", 0, -906.0624),
    ],
    ids=["two near fits", "crosses late"],
)
def test_a_side_the_walk_did_not_settle(
    dist, failed, end, units, name, side, expected
):
    # The LogLogistic's two fits are close in deviance, and the walk's
    # profile went from one to the other (15.17, or left open). The
    # LogNormal's offset levels off at 3.863, just above 3.841, and was read
    # as level: minus infinity, in silence. The ends are a grid and a zoom's.
    # (On a processor without AVX-512 the LogNormal's walk stops on the way,
    # and says so.)
    still = units - len(failed)
    x = failed + [end] * still
    c = [0] * len(failed) + [1] * still
    model = dist.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.param_cb(name, alpha_ci=0.05, method="lr")
    if caught and name == "gamma":
        assert "has no lower end" in str(caught[0].message)
        assert got[side] == -np.inf
    else:
        assert not caught
        assert got[side] == pytest.approx(expected, rel=1e-6)


SHARE_OF_ONE_AT_THE_FIT = [
    27.178, 23.437, 32.254, 37.309, 69.978, 19.614, 45.463, 50.006, 64.238,
    36.702, 38.581, 39.894, 46.481, 35.933, 51.888, 27.977, 32.592, 58.198,
    47.355, 42.088, 70.1, 37.129, 50.922, 41.247, 54.149, 65.201, 37.996,
    45.358, 51.216, 53.585, 35.553, 26.806, 33.551, 23.269, 63.461, 53.515,
    59.669, 69.203, 69.304, 48.492, 51.077, 40.121, 62.254, 46.798,
]  # fmt: skip
FAR_LOGLOGISTIC = [
    21.112, 15.866, 15.389, 11.772, 15.541, 16.169, 20.806, 17.127, 18.633,
    16.942, 20.879, 9.136, 15.291, 19.562, 15.309,
]  # fmt: skip
FAR_WEIBULL = [
    14.919, 14.268, 14.672, 8.234, 12.539, 9.52, 14.95, 14.553, 13.847,
    14.18, 13.53, 14.048, 15.38, 13.037, 9.566, 14.107, 15.293, 11.871,
    13.855, 12.795, 11.967, 12.647, 13.587, 15.013, 11.463, 12.45, 12.823,
    14.778, 16.128, 15.445, 8.87, 12.646, 14.528, 11.656, 14.618, 12.1,
    13.582, 12.3, 15.27, 15.761, 14.028,
]  # fmt: skip
FEWER_AND_CLOSER = [
    20.602, 20.47, 23.868, 30.058, 27.387, 26.815, 29.406, 28.337, 29.588,
    25.071, 19.682, 21.736, 27.058, 28.37, 27.713, 24.92, 24.49, 29.489,
    31.275, 21.171, 26.09, 24.253, 27.64, 27.569, 30.372, 22.256, 27.944,
    26.886,
]  # fmt: skip


@pytest.mark.parametrize(
    "dist, failed, end, units, name, alpha_ci, side, expected",
    [
        # The fit's share is exactly 1, and its lower bound was 1 as well
        (
            sp.Gamma,
            SHARE_OF_ONE_AT_THE_FIT,
            71.336,
            49,
            "lfp_p",
            0.2,
            0,
            0.92895912,
        ),
        # With the share held low the best offset is minus infinity
        (
            sp.LogLogistic,
            FAR_LOGLOGISTIC,
            22.116,
            25,
            "lfp_p",
            0.01,
            0,
            0.37748378,
        ),
        # The highest deviance towards the first failure is 26.7. A search
        # that stuck read 4.08 on the way, and the shape's end was 0
        (sp.Weibull, FAR_WEIBULL, 16.15, 65, "beta", 0.2, 0, 3.57569),
        # The second fit has a smaller share and a smaller spread: 17.06901
        (sp.Weibull, FEWER_AND_CLOSER, 31.282, 46, "alpha", 0.2, 1, 17.45756),
    ],
    ids=["share of 1", "far offset", "highest deviance", "smaller spread"],
)
def test_a_limited_shares_fits_far_from_each_other(
    dist, failed, end, units, name, alpha_ci, side, expected
):
    # The ends are a grid and a zoom's, on a likelihood apart from the
    # package's.
    still = units - len(failed)
    x = failed + [end] * still
    c = [0] * len(failed) + [1] * still
    model = dist.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(name, alpha_ci=alpha_ci, method="lr")
    # (the far offset's is 8e-5 off on a processor without AVX-512)
    rel = 1e-4 if dist is sp.LogLogistic else 1e-5
    assert got[side] == pytest.approx(expected, rel=rel)


def test_an_offset_whose_far_fits_share_is_below_one_is_open():
    # The fit's share is 1 to 1e-9 and the best one far out is not. Its
    # deviance there levels off at 3.055 (a grid and a zoom on a likelihood
    # apart from the package's), below 3.841.
    failed = [
        20.255, 16.903, 22.191, 17.789, 16.85, 23.127, 22.889, 20.148,
        22.89, 19.634, 23.298, 16.303, 21.319, 18.949, 19.891, 22.365,
        18.589, 23.939, 21.736, 19.319, 21.998, 21.84, 19.853, 20.048,
        16.877, 18.101, 21.357, 22.772, 22.162, 23.529, 17.972, 23.58,
        20.747, 18.496, 22.209, 22.774, 20.991,
    ]  # fmt: skip
    still = 62 - len(failed)
    x = failed + [24.208] * still
    c = [0] * len(failed) + [1] * still
    model = sp.LogLogistic.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("gamma", alpha_ci=0.05, method="lr")
    assert got[0] == -np.inf


@pytest.mark.parametrize(
    "alpha_ci, expected", [(0.2, 0.4834074), (0.05, 0.3901118)]
)
def test_a_share_found_only_on_a_second_walk_warns(
    alpha_ci, expected, monkeypatch
):
    # With the offset kept near the data the walk did not settle, and gave
    # nan. The expected ends are a grid and a zoom's. Whether it settles
    # depends on the processor, as the fifth digit found does, so the warning
    # is looked for with a first walk that does not.
    failed = [
        21.576, 20.705, 21.122, 17.643, 17.432, 19.75, 20.649, 22.487,
        22.633, 16.557, 22.255, 20.399, 22.503, 21.556, 19.867, 18.17,
        15.995, 20.897, 21.43, 20.131,
    ]  # fmt: skip
    still = 43 - len(failed)
    x = failed + [22.767] * still
    c = [0] * len(failed) + [1] * still
    model = sp.Weibull.fit(x, c=c, offset=True, lfp=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.param_cb("lfp_p", alpha_ci=alpha_ci, method="lr")
    assert got[0] == pytest.approx(expected, rel=1e-4)

    walk = ExtendedLikelihoodRatio._lr_extended_side
    failed_walks = []

    def first_walk_fails(self, idx, crit, direction):
        if direction < 0 and not failed_walks:
            failed_walks.append(idx)
            return np.nan
        return walk(self, idx, crit, direction)

    monkeypatch.setattr(
        ExtendedLikelihoodRatio, "_lr_extended_side", first_walk_fails
    )
    model = sp.Weibull.fit(x, c=c, offset=True, lfp=True)
    with pytest.warns(RuntimeWarning) as caught:
        got = model.param_cb("lfp_p", alpha_ci=alpha_ci, method="lr")
    assert got[0] == pytest.approx(expected, rel=1e-4)
    (warning,) = caught
    text = str(warning.message)
    assert "can be short of the region's extreme at its lower end" in text
    assert "found only on a second search" in text
    assert f"bound_check('lfp_p', alpha_ci={alpha_ci})" in text


def test_the_way_to_the_first_failure_is_not_walked_past_the_level(
    monkeypatch,
):
    # Walked past its highest point, 0.018 before the first failure, and on
    # to the next double, this LogNormal's offset profile took 35,000 of the
    # 50,000 likelihoods of the bound.
    r = np.random.default_rng(0)
    x = np.round(4 + r.lognormal(2.5, 0.7, 400), 2)
    x = x[x < 30][:40]
    model = sp.LogNormal.fit(x, tr=30.0, offset=True)
    searches = type(model._lr_extended())
    solve, count = searches._lr_neg_ll, []

    def counted(self, *args, **kwargs):
        count.append(1)
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(searches, "_lr_neg_ll", counted)
    got = model.param_cb("mu", method="lr")
    # (as with the whole of the way walked)
    np.testing.assert_allclose(got, [2.18126902, 3.86018137], rtol=1e-7)
    assert len(count) < 25_000
    # Where the offset is kept, its profile is above the level, and the
    # region's end is before it
    kept = model._lr_extended()._lr_offset_stop(chi2.ppf(0.95, 1))
    assert model.param_cb("gamma", method="lr")[1] < kept < x.min()
