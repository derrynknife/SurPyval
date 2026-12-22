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
