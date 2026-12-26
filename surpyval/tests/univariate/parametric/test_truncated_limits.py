"""Fits to truncated data next to a limit of their family (#2043).

Inside a window, members of a family far from the data can all look alike.
A search verified a point on the way out there as a maximum, or stopped at
a maximum lower than the limit, and said nothing."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_limits import (
    _gamma_law,
    another_peak,
    birnbaum_saunders_limit,
    exponential_limit,
    past_the_family,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)

GUMBEL = {
    "x": [-2.758365, -2.459589, -2.459589, -3.419851, -2.459589, -2.459589]
    + [-2.850967, -3.503545, -3.367084]
    + [-2.459589] * 6
    + [-3.358549, -2.459589],
    "c": [0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1],
    "tl": -3.552689,
}
RIDGE = {
    "x": [441.8205, 632.2887, 339.438, 485.9522, 399.0704, 579.462, 379.6766]
    + [540.8235, 591.4993, 421.2944, 579.9385, 606.3466, 318.8467, 409.3256]
    + [333.766, 504.0225, 418.698, 377.5557, 608.1317, 392.7232, 546.5727]
    + [340.3671, 332.6924, 640.5645, 475.9559, 583.3174, 639.4599, 549.2454]
    + [419.4804, 340.8115, 422.9486],
    "tl": 316.2362,
    "tr": 649.0664,
}
LEFT = {
    "x": [10.67745, 60.08225, 30.42392, 4.569218, 22.90514, 37.23087]
    + [14.89891, 21.81796, 18.45108, 96.58408, 4.676251, 13.52056, 9.179043]
    + [9.533733, 31.51687, 63.26946, 5.647375, 43.36079, 14.07773, 60.763]
    + [12.61703, 11.46698, 12.9179, 15.71158, 8.092986, 36.76979, 9.054474]
    + [62.15289, 21.33209],
    "tl": 4.453723,
}
RIGHT = {
    "x": [1.812434, 1.251402, 0.2737881, 0.4776529, 2.751331, 0.4673116]
    + [1.84204, 1.017021, 0.3868691, 0.4385406, 1.514701, 3.113589, 1.868969]
    + [1.624881, 1.177849, 1.023782, 1.086834, 0.3711248, 0.3180869]
    + [0.8941146, 1.075133, 0.5395783, 0.9954166, 0.3811721, 3.37574]
    + [0.8028178, 2.723289],
    "tr": 3.395864,
}


def fitted(dist, **data):
    """The model, and what its fit warned."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(**data)
    return model, [str(w.message) for w in caught]


def test_a_gumbel_on_its_way_to_a_constant_rate_says_so():
    with pytest.raises(NoFiniteMaximumError, match="every unit entered late"):
        sp.Gumbel.fit(**GUMBEL)
    with fit_anyway():
        model, said = fitted(sp.Gumbel, **GUMBEL)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    assert "as mu (" in said[0] and "sigma (" in said[0]
    # The constant rate: the failures over the time after the truncation
    x, c = np.array(GUMBEL["x"]), np.array(GUMBEL["c"])
    d, total = np.sum(c == 0), np.sum(x - GUMBEL["tl"])
    limit, side = exponential_limit(model.surv_data, False)
    np.testing.assert_allclose(limit, d * (1 + np.log(total / d)), rtol=1e-9)
    assert side == 1
    assert 0.002 < model.neg_ll() - limit < 0.004


RUN_OFFS = {
    "Normal": (
        {
            "x": [50.73947, 49.84042, 46.94233, 47.49306, 50.1839]
            + [50.8096, 47.60121],
            "tl": 46.63398,
            "tr": 51.01719,
        },
        5.0,
    ),
    "LogNormal": (
        {
            "x": [920.7642, 726.4016, 920.8445, 853.0154, 736.7911]
            + [952.7017, 928.1622, 772.5372, 979.1501, 960.0875],
            "tl": 713.2877,
            "tr": 999.2736,
        },
        5.0,
    ),
    "GumbelLEV": (
        {
            "x": [50.96622, 52.72517, 51.57087, 51.46496, 46.49602],
            "tr": [52.65108, 52.89908, 51.71097, 52.29973, 48.91437],
        },
        5.0,
    ),
}


@pytest.mark.parametrize("name", RUN_OFFS)
def test_a_run_off_that_was_verified_says_so(name):
    data, far = RUN_OFFS[name]
    model, said = fitted(getattr(sp, name), **data)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    # A member further out on the same way is more likely than the fit
    mu = far * model.params[0]

    def neg_ll(log_sigma):
        return model.dist._neg_ll_func(
            model.surv_data, mu, np.exp(log_sigma), 0.0, 0.0, 1.0
        )

    at = np.log(model.params[1])
    best = minimize_scalar(neg_ll, bounds=(at, at + 3), method="bounded")
    limit = exponential_limit(model.surv_data, name == "LogNormal")[0]
    assert limit - 1e-9 < best.fun < model.neg_ll() - 1e-5


def test_a_gamma_whose_rate_runs_off_to_0_says_so():
    # Verified at a rate of 7.6e-5, and a variance of the shape of 1.18
    # where the curvature gives 37
    rng = np.random.default_rng(10130)
    shape, n = 10 ** rng.uniform(-0.5, 1.5), int(rng.choice([30, 100, 300]))
    x = rng.gamma(shape, 10, n)
    tl, tr = np.quantile(
        x, [0.05 + 0.25 * rng.random(), 0.75 + 0.2 * rng.random()]
    )
    x = x[(x > tl) & (x < tr)]
    model, said = fitted(sp.Gamma, x=x, tl=tl, tr=tr)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    assert "as beta (" in said[0]

    # At a rate of 0 the density is a power of the time inside the window
    def neg_ll(a):
        mass = (tr**a - tl**a) / a
        return len(x) * np.log(mass) - (a - 1) * np.sum(np.log(x))

    best = minimize_scalar(neg_ll, bounds=(1e-3, 5.0), method="bounded")
    limit = exponential_limit(model.surv_data, True)[0]
    np.testing.assert_allclose(limit, best.fun, rtol=1e-11)
    assert model.neg_ll() > limit + 1e-5
    # and there the likelihood still rises as the rate falls past 0: its
    # slope is the mean of the times less their mean by that law
    a = best.x
    mean = a / (a + 1) * (tr ** (a + 1) - tl ** (a + 1)) / (tr**a - tl**a)
    assert np.mean(x) > mean


def test_a_gamma_short_of_a_maximum_above_the_law_goes_to_it():
    # 600 lives whose search stopped at (25.6, 0.231), 9e-5 below the law at a
    # rate of 0: but the maximum is above that, by 3e-5
    rng = np.random.default_rng([211, 8, 8568])
    n = int(rng.choice([60, 200, 600]))
    index = 10 ** rng.uniform(-0.5, 1.3)
    x = 60 * rng.random(4 * n) ** (1 / index)
    thinned = rng.random(4 * n)
    fall = rng.exponential(1.0) * rng.choice([0.03, 0.1, 0.3, 1.0]) / 60 * 0.4
    x = x[thinned < np.exp(-fall * x)]
    tl, tr = np.quantile(x, [rng.uniform(0.02, 0.4), rng.uniform(0.6, 0.97)])
    x = x[(x > tl) & (x < tr)][:n]
    model, said = fitted(sp.Gamma, x=x, tl=tl, tr=tr)
    assert model.maximum == "not proven" and said == []
    limit = exponential_limit(model.surv_data, True)[0]
    assert model.neg_ll() < limit
    # From where the old search stopped, the way on is to the maximum: by
    # mpmath at (16.8797, 0.0789168). (Its top is flat. Where the search of
    # the whole fit stops is the processor's, up to 2.5e-5 below it.)
    old = np.array([25.6, 0.231])

    def neg_ll(at):
        return sp.Gamma._neg_ll_func(model.surv_data, *at, 0.0, 0.0, 1.0)

    assert past_the_family(sp.Gamma, model.surv_data, neg_ll(old)) == ()
    peak = another_peak(sp.Gamma, model.surv_data, neg_ll(old), old)
    assert neg_ll(peak) == pytest.approx(551.612151354, abs=1e-6)
    # A maximum: the times' mean is the model's in the window (the slope in
    # the rate), and so is that of their logs (in the shape)
    u = np.linspace(tl, tr, 200001)
    density = u ** (model.params[0] - 1) * np.exp(-model.params[1] * u)
    for f in (np.asarray, np.log):
        inside = np.average(f(u), weights=density)
        assert np.mean(f(x)) == pytest.approx(inside, rel=1e-6)


def test_the_slope_of_a_gamma_at_its_law_with_censored_rows():
    data = sp.SurpyvalData(
        [[1.0, 1.0], [3.0, 3.0], [2.0, 2.0], [2.0, 4.5], [4.0, 4.0]],
        c=[0, 0, -1, 2, 0],
        n=[2, 1, 1, 3, 1],
        tr=[5.0, 6.0, 5.0, 5.0, 6.0],
    )
    alpha, slope = _gamma_law(data, 1e9)

    def neg_ll(a, b):
        return sp.Gamma._neg_ll_func(data, a, b, 0.0, 0.0, 1.0)

    b = 1e-5
    # (alpha is where the law is highest: no slope in it)
    rise = [neg_ll(alpha + d, b) - neg_ll(alpha, b) for d in (-0.01, 0.01)]
    assert min(rise) > 0
    expected = (neg_ll(alpha, 2 * b) - neg_ll(alpha, b)) / b
    assert slope == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "data, params, how",
    [
        (RIDGE, [1.56790, 1284.496], "beta is held"),
        (LEFT, [1.03077, 15.70896], "beta falls to 0"),
        (RIGHT, [0.95090, 1.224529], "beta grows too"),
    ],
)
def test_a_birnbaum_saunders_below_a_limit_says_so(data, params, how):
    model, said = fitted(sp.BirnbaumSaunders, **data)
    # (the estimates are what they were)
    np.testing.assert_allclose(model.params, params, rtol=1e-5)
    assert model.maximum == "local maximum"
    assert len(said) == 1 and said[0].startswith("A local maximum")
    assert how in said[0]
    limit, what = birnbaum_saunders_limit(model.surv_data)
    assert what == how

    # Members of the family next to the limit are more likely than the fit
    alpha = 1e4
    power = {"beta is held": 0, "beta falls to 0": -2, "beta grows too": 2}
    middle = np.log(np.mean(data["x"])) + power[how] * np.log(alpha)

    def neg_ll(log_beta):
        return model.dist._neg_ll_func(
            model.surv_data, alpha, np.exp(log_beta), 0.0, 0.0, 1.0
        )

    grid = np.linspace(middle - 8, middle + 8, 81)
    start = grid[np.argmin([neg_ll(q) for q in grid])]
    best = minimize_scalar(
        neg_ll, bounds=(start - 0.2, start + 0.2), method="bounded"
    )
    np.testing.assert_allclose(limit, best.fun, atol=1e-5)
    assert best.fun < model.neg_ll() - 0.01


def test_a_birnbaum_saunders_goes_to_the_maximum_above_the_limit():
    # A search from the ordinary start stops at alpha 1.67, beta 48.3, 0.43
    # below a limit, and the maximum is another 0.04 above that
    x = sp.BirnbaumSaunders.qf(
        np.random.default_rng(57).uniform(size=60), 2.2, 20.0
    )
    x = np.round(x[(x > 8) & (x < 90)], 2)
    model, said = fitted(sp.BirnbaumSaunders, x=x, tl=8, tr=90)
    assert model.maximum == "not proven" and said == []
    np.testing.assert_allclose(model.params, [5.166, 4.560], rtol=1e-3)
    limit = birnbaum_saunders_limit(model.surv_data)[0]
    assert model.neg_ll() < limit - 0.04
    lower = model.dist._neg_ll_func(
        model.surv_data, 1.6661, 48.276, 0.0, 0.0, 1.0
    )
    assert another_peak(model.dist, model.surv_data, lower, (1.6661, 48.276))[
        0
    ] == pytest.approx(5.2, abs=1.5)
    # and at the maximum itself, or for another family, there is none
    at = model.neg_ll(), model.params
    assert another_peak(model.dist, model.surv_data, *at) is None
    assert another_peak(sp.LogNormal, model.surv_data, *at) is None


def test_a_birnbaum_saunders_above_its_limits_goes_to_the_higher_peak():
    # No limit is above the first peak (alpha 3.42, beta 54.2), and the
    # search from the ordinary start stopped there and said nothing
    x = [65.488, 191.125, 1.871, 42.093, 5.654, 191.125, 191.125, 44.556]
    c = [0, 1, 0, 0, 0, 1, 1, 0]
    model, said = fitted(sp.BirnbaumSaunders, x=x, c=c, tl=1.021)
    assert model.maximum == "not proven" and said == []
    np.testing.assert_allclose(model.params, [7.12, 5.80], rtol=2e-3)

    def neg_ll(alpha, beta):
        return model.dist._neg_ll_func(
            model.surv_data, alpha, beta, 0.0, 0.0, 1.0
        )

    first = neg_ll(3.42, 54.2)
    assert model.neg_ll() < first - 0.07
    assert first < birnbaum_saunders_limit(model.surv_data)[0]
    # The least over a grid of both is this fit's
    least = min(
        neg_ll(a, b)
        for a in np.geomspace(0.5, 50, 60)
        for b in np.geomspace(0.05, 5e3, 60)
    )
    assert model.neg_ll() <= least < model.neg_ll() + 0.01


def test_a_higher_peak_at_five_times_the_alpha_is_found():
    x = [9.407, 1.217, 4.506, 4.663, 1.974, 4.853, 3.658, 4.437, 1.071]
    x += [37.423, 2.753, 2.515, 34.633, 0.367, 8.665, 6.019, 12.369, 26.713]
    x += [1.172, 4.883, 2.493, 9.984, 5.788, 11.822, 1.338, 33.001, 7.959]
    x += [4.528, 1.426, 0.252, 1.495, 4.95, 40.354, 2.403]
    model, said = fitted(sp.BirnbaumSaunders, x=x, tr=53.11460997)
    assert model.maximum == "not proven" and said == []
    # (the first peak is at alpha 1.562, beta 4.734)
    first = model.dist._neg_ll_func(
        model.surv_data, 1.562, 4.734, 0.0, 0.0, 1.0
    )
    assert model.params[0] == pytest.approx(5.2 * 1.562, rel=0.02)
    assert first - model.neg_ll() == pytest.approx(0.0125, abs=1e-4)


def test_the_birnbaum_saunders_limits_on_censored_rows():
    data = sp.SurpyvalData(
        x=[[3, 3], [4, 4], [5, 7], [6, 6], [2.5, 2.5], [8, 8], [2, 2]],
        c=[0, 0, 2, 1, -1, 0, 0],
        n=[2, 1, 1, 3, 1, 1, 2],
        tl=[1, 1, 1, 1.5, 1.5, 2, 1],
    )
    limit, how = birnbaum_saunders_limit(data)
    assert how == "beta falls to 0"
    alpha = 1e4
    members = [
        sp.BirnbaumSaunders._neg_ll_func(
            data, alpha, 4 * np.exp(q) / alpha**2, 0.0, 0.0, 1.0
        )
        for q in np.linspace(-6, 6, 1201)
    ]
    np.testing.assert_allclose(limit, min(members), atol=1e-4)


@pytest.mark.parametrize(
    "name",
    ["Normal", "Gumbel", "GumbelLEV", "Logistic", "BirnbaumSaunders", "Gamma"],
)
def test_an_ordinary_truncated_fit_says_nothing(name):
    dist = getattr(sp, name)
    p = (np.arange(200) + 0.5) / 200
    params = {"BirnbaumSaunders": (0.5, 10.0), "Gamma": (2.0, 0.1)}
    x = dist.qf(p, *params.get(name, (50.0, 5.0)))
    low, high = float(x[20]), float(x[190])
    model, said = fitted(dist, x=x[21:], tl=low)
    assert model.maximum in PASSED_CHECKS and said == []
    if name == "Gamma":  # (whose limit needs an end on the right)
        for ends in ({"tr": high}, {"tl": low, "tr": high}):
            seen = x[21:190] if "tl" in ends else x[:190]
            model, said = fitted(dist, x=seen, **ends)
            assert model.maximum == "not proven" and said == []


def test_there_is_no_limit_without_the_truncation_it_needs():
    x = [1.0, 2.0, 3.0, 4.0]
    whole = sp.SurpyvalData(x)
    assert birnbaum_saunders_limit(whole)[0] == np.inf
    assert past_the_family(sp.Gumbel, whole, 1e9) == ()
    assert past_the_family(sp.Gamma, whole, 1e9) == ()
    # One unit seen from the start is enough to rule the limit out
    some = sp.SurpyvalData(x, tl=[0.5, 0.5, 0.5, -np.inf])
    assert exponential_limit(some, False)[0] == np.inf
    # A Gamma's rate cannot fall to 0 with the truncation on the left alone
    left = sp.SurpyvalData(x, tl=0.5)
    assert np.isfinite(exponential_limit(left, True)[0])
    assert past_the_family(sp.Gamma, left, 1e9) == ()
    # and does not where a Gamma beside the law is more likely than it
    assert past_the_family(sp.Gamma, sp.SurpyvalData(x, tr=5.0), 1e9) == ()
    late = sp.SurpyvalData([1.0, 4.0, 4.5, 4.9], tr=5.0)
    assert past_the_family(sp.Gamma, late, 1e9) == (1,)
    # Seen in its window's far half on average: the density rises
    rises = sp.SurpyvalData(x, tr=5.0)
    limit, side = exponential_limit(rises, False)
    np.testing.assert_allclose(limit, 4 * (1 + np.log(2.5)), rtol=1e-9)
    assert side == -1
