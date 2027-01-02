"""When the equations of the method of moments have a solution
(``fitters.moments_proof``), against scipy's moments and the fits."""

import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.univariate.parametric.fitters import moments_proof
from surpyval.univariate.parametric.fitters.moments_proof import (
    solution_exists,
)

LAWS = {
    "_weibull": lambda u: stats.weibull_min(1 / u),
    "_lognormal": lambda u: stats.lognorm(u),
    "_loglogistic": lambda u: stats.fisk(1 / u),
}


@pytest.mark.parametrize("name", LAWS)
def test_the_moments_of_a_shape(name):
    moments = getattr(moments_proof, name)
    for u in (0.03, 0.099, 0.101, 0.2, 0.3):
        m, v, g = LAWS[name](u).stats("mvs")
        assert moments(u) == pytest.approx((v / m**2, g), rel=1e-8)


@pytest.mark.parametrize("name", LAWS)
def test_the_skewness_rises_with_the_power(name):
    moments = getattr(moments_proof, name)
    top = 0.333 if name == "_loglogistic" else 5.0
    values = [moments(u) for u in np.geomspace(1e-6, top, 3000)]
    assert np.all(np.diff([v for v, _ in values]) > 0)
    assert np.all(np.diff([g for _, g in values]) > 0)
    # From the limit's, a Gumbel's for the Weibull
    limit = (
        float(stats.gumbel_l.stats(moments="s")) if name == "_weibull" else 0.0
    )
    assert values[0][1] == pytest.approx(limit, abs=1e-4)


@pytest.mark.parametrize(
    "name",
    ["Weibull", "LogNormal", "LogLogistic", "Gamma", "Normal", "Gumbel"],
)
def test_two_moments_are_always_matched(name):
    rng = np.random.default_rng(3)
    for spread in (0.05, 0.5, 2.0):
        x = rng.lognormal(1.0, spread, 12)
        assert solution_exists(getattr(sp, name), x)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = getattr(sp, name).fit(x, how="MOM")
        if name == "LogNormal":
            # (it matches the moments of the log)
            assert model.params[0] == pytest.approx(np.log(x).mean())
            continue
        assert model.mean() == pytest.approx(x.mean(), rel=1e-3)


def test_a_birnbaum_saunders_has_a_largest_spread():
    rng = np.random.default_rng(1)
    met = set()
    for spread in (0.5, 1.0, 2.0, 3.0, 3.0, 3.0):
        x = rng.lognormal(0.0, spread, 60)
        exists, why = solution_exists(sp.BirnbaumSaunders, x)
        assert exists is bool(np.var(x) < 5 * np.mean(x) ** 2)
        assert exists or "less than 5 times" in why
        met.add(exists)
    assert met == {True, False}
    # The largest is approached as alpha grows
    shape = stats.fatiguelife(1e4)
    assert shape.var() / shape.mean() ** 2 == pytest.approx(5.0, rel=1e-6)


@pytest.mark.parametrize(
    "name",
    ["Weibull", "LogNormal", "LogLogistic", "Gamma", "Exponential"],
)
def test_with_an_offset_the_fit_agrees(name):
    dist, met = getattr(sp, name), set()
    samples = [
        [4.0, 4.5, 5.0, 5.2, 6.0, 9.0],
        [2.0, 7.0, 8.0, 8.5, 9.0],
        [10.0, 10.1, 10.4, 11.0, 12.5, 16.0],
    ]
    for x in samples:
        exists, why = solution_exists(dist, x, offset=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = dist.fit(x, how="MOM", offset=True)
        said = any("did not match" in str(w.message) for w in caught)
        assert exists is not said, (x, why)
        if exists:
            assert model.gamma < min(x)
            assert model.mean() == pytest.approx(np.mean(x), rel=1e-3)
        met.add(exists)
    assert False in met


def test_the_one_solution_can_start_after_the_first_failure():
    x = [1.0, 1.9, 2.0, 2.1, 2.2, 4.4]
    exists, why = solution_exists(sp.Exponential, x, offset=True)
    assert exists is False
    assert f"{np.mean(x) - np.std(x):.4g}" in why


def test_what_it_is_not_known_for():
    x = [1.0, 2.0, 4.0]
    assert solution_exists(sp.ExpoWeibull, x)[0] is None
    assert solution_exists(sp.Normal, x, offset=True)[0] is None
    assert solution_exists(sp.Weibull, [2.0, 2.0])[0] is False


@pytest.mark.parametrize("unit", [-1000, -700, -500, 500, 700, 1000])
@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize(
    "name",
    [
        "Weibull",
        "LogNormal",
        "LogLogistic",
        "Gamma",
        "BirnbaumSaunders",
        "Uniform",
        "Exponential",
        "Rayleigh",
    ],
)
def test_the_answer_is_the_same_in_any_unit(name, offset, unit):
    """The squares and cubes of the ages were 0 in some units, and past the
    largest number in others."""
    for x in ([3.0, 5.0, 8.0, 13.0], [3.0, 14.0, 15.0, 16.0, 16.5]):
        x = np.array(x)
        known, why = solution_exists(getattr(sp, name), x, offset)
        far = solution_exists(getattr(sp, name), np.ldexp(x, unit), offset)
        assert far[0] is known
        if "starts at" not in why:
            assert far[1] == why
        else:
            # (the first failure, in the unit of the ages)
            assert f"{np.ldexp(3.0, unit):.4g}" in far[1]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("scale", [1e-200, 1e-300])
@pytest.mark.parametrize("name", ["Weibull", "LogLogistic", "Uniform"])
def test_nothing_is_said_of_a_fit_whose_moments_are_lost(name, scale):
    """Its distance from them is 0 there, whatever the fit is."""
    x = np.array([3.0, 5.0, 8.0, 13.0])
    model = getattr(sp, name).fit(x * scale, how="MOM")
    found = model.maximum_check()
    assert model.maximum_exists is True
    assert found.status == "exists"
    assert "Fit the ages in a unit" in found.why
    near = getattr(sp, name).fit(x * 1e-150, how="MOM").maximum_check()
    assert near.status == "proven"
    # (ages that are all the same have moments all the same)
    alike = sp.Rayleigh.fit([scale] * 3, how="MOM").maximum_check()
    assert alike.status == "exists"
