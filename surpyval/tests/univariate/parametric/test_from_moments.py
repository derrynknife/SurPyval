"""``from_moments``: the distribution with a given mean and standard deviation
(``_from_moments``; Theorem 7 of
``docs/proofs/direct_moments_and_spacings.rst``)."""

import json

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.distributions.weibull import Weibull_

GIVEN = "given mean and standard deviation"
LIVES = ("Weibull", "LogNormal", "Gamma", "InverseGaussian")
LINES = ("Normal", "Logistic", "Gumbel", "GumbelLEV", "Uniform")
ALL_RATIOS = [1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0, 30.0, 1e3]


def holds(model, mean, sd):
    assert model.method == GIVEN and model.data is None
    np.testing.assert_allclose(model.mean(), mean, rtol=1e-12)
    np.testing.assert_allclose(model.var(), sd**2, rtol=1e-12)


@pytest.mark.parametrize("law", (*LIVES, *LINES))
@pytest.mark.parametrize("ratio", ALL_RATIOS)
def test_the_two_numbers_come_back(law, ratio):
    # (the variance of a Uniform is worked out from its ends, which hold what
    # they are apart to 1e-16 of the mean)
    if law == "Uniform" and ratio < 1e-3:
        pytest.skip("its ends say no more of the spread")
    dist = getattr(sp, law)
    holds(dist.from_moments(mean=70.0, sd=70.0 * ratio), 70.0, 70.0 * ratio)


@pytest.mark.parametrize("ratio", [1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0])
def test_the_two_numbers_of_a_loglogistic(ratio):
    """The further its ages scatter, the nearer its shape is to 2, where its
    variance ends: at 1000 times the mean it is 2 + 8e-7, and a double holds
    that 8e-7 to nine digits."""
    holds(sp.LogLogistic.from_moments(mean=70, sd=70 * ratio), 70, 70 * ratio)
    model = sp.LogLogistic.from_moments(mean=70, sd=70e3)
    np.testing.assert_allclose(model.var(), 4.9e9, rtol=1e-8)


@pytest.mark.parametrize("ratio", [1e-6, 1e-3, 0.5, 0.999, 1.001, 2.0, 2.2])
def test_the_two_numbers_of_a_birnbaum_saunders(ratio):
    model = sp.BirnbaumSaunders.from_moments(mean=70, sd=70 * ratio)
    holds(model, 70, 70 * ratio)


@pytest.mark.parametrize(
    "law, mean, sd",
    [
        ("Beta", 0.3, 0.1),
        ("Beta", 0.5, 0.49),
        ("NegativeBinomial", 5.0, 4.0),
        ("NegativeBinomial", 5.0, 2.01),
        ("BetaGeometric", 5.0, 8.0),
        ("BetaGeometric", 1.5, 1.0),
    ],
)
def test_the_two_numbers_of_shares_and_counts(law, mean, sd):
    holds(getattr(sp, law).from_moments(mean=mean, sd=sd), mean, sd)


@pytest.mark.parametrize(
    "law, sd",
    [
        ("Exponential", 7.0),
        ("Rayleigh", 7.0 * (4 / np.pi - 1) ** 0.5),
        ("Poisson", 7.0**0.5),
        ("Geometric", 42.0**0.5),
    ],
)
def test_one_parameter_is_fixed_by_the_mean(law, sd):
    dist = getattr(sp, law)
    holds(dist.from_moments(mean=7), 7.0, sd)
    holds(dist.from_moments(mean=7, sd=sd), 7.0, sd)
    with pytest.raises(ValueError, match="which its mean fixes; .* Leave sd"):
        dist.from_moments(mean=7, sd=sd * 1.01)


def test_the_example_and_that_two_numbers_do_not_say_which_family():
    model = sp.Weibull.from_moments(mean=100, sd=40)
    np.testing.assert_allclose(model.params, [112.45635, 2.69562], atol=5e-6)
    known = {
        "Weibull": 48.8,
        "LogNormal": 56.7,
        "Gamma": 53.4,
        "LogLogistic": 59.9,
    }
    for law, b10 in known.items():
        one = getattr(sp, law).from_moments(mean=100, sd=40)
        assert round(float(one.qf(0.1)), 1) == b10


def test_a_known_offset_is_taken_off_the_mean():
    model = sp.Weibull.from_moments(mean=100, sd=40, gamma=20)
    plain = sp.Weibull.from_moments(mean=80, sd=40)
    assert model.gamma == 20
    np.testing.assert_array_equal(model.params, plain.params)
    holds(model, 100, 40)
    with pytest.raises(ValueError, match="less gamma=100 must be above 0"):
        sp.Weibull.from_moments(mean=100, sd=40, gamma=100)
    with pytest.raises(ValueError, match="cannot be offset"):
        sp.Normal.from_moments(mean=100, sd=40, gamma=1)


def test_it_is_the_model_of_from_params():
    """No data, no likelihood, no bounds, in the same words."""
    model = sp.Weibull.from_moments(mean=100, sd=40, unit="h")
    given = sp.Weibull.from_params(model.params, unit="h")
    assert GIVEN in str(model)
    assert str(model).replace(GIVEN, "given parameters") == str(given)
    assert model.maximum == given.maximum == "not applicable"
    for call in (
        lambda m: m.neg_ll(),
        lambda m: m.aic(),
        lambda m: m.cb(50.0),
        lambda m: m.cb(50.0, method="lr"),
        lambda m: m.cb(50.0, method="bootstrap"),
        lambda m: m.cb(50.0, method="pivotal"),
        lambda m: m.param_cb("alpha"),
    ):
        said = []
        for each in (model, given):
            with pytest.raises(Exception) as error:
                call(each)
            said.append((error.type, str(error.value)))
        assert said[0][0] is said[1][0]
        assert said[0][1].replace(GIVEN, "given parameters") == said[1][1]


def test_it_is_saved_and_read():
    model = sp.Weibull.from_moments(mean=100, sd=40, gamma=20)
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert str(again) == str(model) and again.method == GIVEN
    np.testing.assert_array_equal(again.params, model.params)
    new = model.rescale_time(10.0)
    assert new.method == GIVEN
    np.testing.assert_allclose([new.mean(), new.var()], [10.0, 16.0])


@pytest.mark.parametrize(
    "law, why",
    [
        ("GeneralizedGamma", "it has 3 parameters, more than"),
        ("ExpoWeibull", "it has 3 parameters, more than"),
        ("Beta4", "it has 4 parameters, more than"),
        ("Gompertz", "no formula"),
        ("DiscreteWeibull", "no formula"),
        ("Bernoulli", "its mean is its one parameter itself"),
        ("FixedEventProbability", "its mean is its one parameter itself"),
        ("ExactEventTime", "its mean is its one parameter itself"),
        ("Hypoexponential", "any number of parameters"),
    ],
)
def test_other_families_say_why_not(law, why):
    with pytest.raises(ValueError, match=f"{why}.*from_params, or fit"):
        getattr(sp, law).from_moments(mean=0.5, sd=0.1)


def test_a_family_of_the_users_own_is_refused():
    class Weibull(Weibull_):
        """With a law that could be any."""

    with pytest.raises(ValueError, match="a distribution of your own"):
        Weibull("Weibull").from_moments(mean=100, sd=40)


@pytest.mark.parametrize(
    "law, given, said",
    [
        ("Weibull", {"mean": 3}, "give sd too"),
        ("Weibull", {"mean": -3, "sd": 1}, "mean of Weibull must be above 0"),
        ("Weibull", {"mean": 3, "sd": 0}, "sd must be above 0"),
        ("Normal", {"mean": 3, "sd": -1}, "sd must be above 0"),
        ("Weibull", {"mean": 3, "sd": [1, 2]}, "sd must be one finite number"),
        ("Weibull", {"mean": np.ones(2), "sd": 1}, "mean must be one finite"),
        ("Weibull", {"mean": "3", "sd": 1}, "mean must be one finite"),
        ("Weibull", {"mean": True, "sd": 1}, "mean must be one finite"),
        ("Weibull", {"mean": 3, "sd": np.nan}, "sd must be one finite number"),
        (
            "Weibull",
            {"mean": 3, "sd": 1, "gamma": np.inf},
            "gamma must be one",
        ),
        ("Weibull", {"mean": 3, "sd": 1, "gamma": "2"}, "gamma must be one"),
        ("Weibull", {"mean": 10**400, "sd": 1}, "mean must be one finite"),
        ("Beta", {"mean": 0, "sd": 0.1}, "must be above 0"),
        ("Beta", {"mean": 1, "sd": 0.1}, "between 0 and 1"),
        ("BetaGeometric", {"mean": 5, "sd": 20**0.5}, "that of the Geom"),
        ("Beta", {"mean": 2, "sd": 1}, "between 0 and 1"),
        ("Beta", {"mean": 0.5, "sd": 0.5}, "is below sqrt"),
        ("BirnbaumSaunders", {"mean": 1, "sd": 2.24}, "2.236 times its mean"),
        ("NegativeBinomial", {"mean": 5, "sd": 2}, "is above sqrt"),
        ("NegativeBinomial", {"mean": 1, "sd": 2}, "a mean above 1"),
        ("BetaGeometric", {"mean": 5, "sd": 4}, "that of the Geometric"),
        ("Geometric", {"mean": 1}, "must be above 1"),
    ],
)
def test_two_numbers_that_no_member_has_are_refused(law, given, said):
    with pytest.raises(ValueError, match=said):
        getattr(sp, law).from_moments(**given)


@pytest.mark.parametrize(
    "law, mean, sd, size",
    [
        ("LogLogistic", 1, 1e9, "large"),
        ("LogLogistic", 1, 1e200, "large"),
        ("Weibull", 1, 1e100, "large"),
        ("Weibull", 1e-200, 1e200, "large"),
        ("LogNormal", 1, 1e200, "large"),
        ("Gamma", 1, 1e200, "large"),
        ("BetaGeometric", 5, 1e9, "large"),
        ("Uniform", 100, 1e-14, "small"),
        ("Uniform", 1e12, 1, "small"),
        ("Uniform", 100, 1e-20, "small"),
        ("Beta", 0.5, 1e-200, "small"),
    ],
)
def test_two_numbers_that_no_double_holds_are_refused(law, mean, sd, size):
    """And no model is given that has others."""
    with pytest.raises(ValueError, match=f"too {size} beside the mean"):
        getattr(sp, law).from_moments(mean=mean, sd=sd)


@pytest.mark.parametrize("law", (*LIVES, *LINES, "LogLogistic"))
@pytest.mark.parametrize("unit", [1e-300, 1e-160, 1e160, 1e300])
def test_the_parameters_in_any_unit(law, unit):
    """``var()`` is past the doubles there, and the parameters are not."""
    dist = getattr(sp, law)
    known = dist.from_moments(mean=100, sd=40).params
    found = dist.from_moments(mean=100 * unit, sd=40 * unit).params
    turns = {"Gamma": [1, 1 / unit]}
    if law == "LogNormal":
        np.testing.assert_allclose(
            found - [np.log(unit), 0], known, atol=1e-12
        )
        return
    if law in ("Weibull", "LogLogistic"):
        turns[law] = [unit, 1]
    np.testing.assert_allclose(
        found, known * turns.get(law, [unit, unit]), rtol=1e-12
    )


@pytest.mark.parametrize("law", LINES)
@pytest.mark.parametrize("mean", [0.0, -70.0])
def test_a_law_of_the_whole_line_takes_any_mean(law, mean):
    model = getattr(sp, law).from_moments(mean=mean, sd=5)
    np.testing.assert_allclose(model.mean(), mean, atol=1e-13)
    np.testing.assert_allclose(model.var(), 25.0, rtol=1e-12)


def test_an_sd_that_is_the_one_implied_but_for_its_last_digits():
    model = sp.Rayleigh.from_moments(mean=100, sd=52.2723200877)
    assert model.params == sp.Rayleigh.from_moments(mean=100).params


def test_an_array_of_no_dimension_is_a_number():
    model = sp.Normal.from_moments(mean=np.array(3.0), sd=np.float32(2))
    np.testing.assert_array_equal(model.params, [3.0, 2.0])


def test_the_two_are_given_by_name():
    with pytest.raises(TypeError):
        sp.Weibull.from_moments(100, 40)
