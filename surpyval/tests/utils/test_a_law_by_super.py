"""What a law of the user's own gets when it asks for what it is built on:
``super().f`` is the family's own ``f``, and of a class on another class of
the user's the one of that class's law, whatever else the new one changes."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import HPP, CrowAMSAA, Duane
from surpyval.utils.aliases import is_own

FAMILIES = {
    "Weibull": (10.0, 2.0),
    "Exponential": (0.1,),
    "Gamma": (2.0, 0.2),
    "LogNormal": (2.0, 0.5),
    "LogLogistic": (10.0, 3.0),
    "ExpoWeibull": (10.0, 2.0, 1.3),
    "Normal": (10.0, 2.0),
    "Gumbel": (10.0, 2.0),
    "GumbelLEV": (10.0, 2.0),
    "Logistic": (10.0, 2.0),
    "Rayleigh": (8.0,),
    "Gompertz": (0.1, 0.05),
    "BirnbaumSaunders": (0.6, 10.0),
    "InverseGaussian": (10.0, 30.0),
    "GeneralizedGamma": (2.0, 0.5, 0.7),
    "GeneralizedF": (2.0, 0.5, 0.4, 0.6),
    "Beta": (2.0, 3.0),
    "Beta4": (2.0, 3.0, 0.0, 5.0),
    "Uniform": (0.0, 20.0),
    "Poisson": (4.0,),
    "Geometric": (0.2,),
    "Binomial": (9.0, 0.3),
    "NegativeBinomial": (3.0, 0.4),
    "DiscreteWeibull": (0.8, 1.2),
    "BetaGeometric": (3.0, 2.0),
}
SHARES = np.array([0.05, 0.3, 0.6, 0.9])
FUNCTIONS = ("sf", "ff", "df", "hf", "Hf", "log_sf", "log_ff", "log_df")
#: The functions of a law, and what is asked of one, with the arguments.
ASKED = {
    **dict.fromkeys(FUNCTIONS, None),
    "qf": (SHARES,),
    "isf": (SHARES,),
    "mean": (),
    "moment": (2,),
    "entropy": (),
    "cs": (np.array([0.2]), np.array([0.1])),
    "mrl": (np.array([0.2, 0.5]),),
}
PROCESSES = {
    "HPP": (HPP, (0.5,)),
    "CrowAMSAA": (CrowAMSAA, (10.0, 1.4)),
    "Duane": (Duane, (1.4, 0.05)),
}


def _ages(name):
    ages = getattr(sp, name).qf(SHARES, *FAMILIES[name])
    return np.unique(np.asarray(ages, dtype=float))


def _halved(base):
    class Halved(base):
        def Hf(self, x, *params):
            return super().Hf(x, *params) / 2

        def asked(self, name, *args):
            return getattr(super(), name)(*args)

    return Halved


def _and_rooted(base):
    # (another function than the one that ``base`` has)
    class Rooted(base):
        def sf(self, x, *params):
            return super().sf(x, *params) ** 0.5

        def asked_again(self, name, *args):
            return getattr(super(), name)(*args)

    return Rooted


@pytest.mark.parametrize("name", FAMILIES)
def test_what_super_gives_is_the_familys(name):
    ours, params = getattr(sp, name), FAMILIES[name]
    law = _halved(type(ours))("Halved")
    asked = 0
    for function, args in ASKED.items():
        args = (_ages(name),) if args is None else args
        try:
            wanted = getattr(ours, function)(*args, *params)
        except (AttributeError, NotImplementedError):
            continue
        found = law.asked(function, *args, *params)
        np.testing.assert_array_equal(found, wanted, err_msg=function)
        asked += 1
    assert asked >= len(FUNCTIONS) + 4


@pytest.mark.parametrize("name", FAMILIES)
def test_what_super_draws_is_the_familys(name):
    ours, params = getattr(sp, name), FAMILIES[name]
    law = _halved(type(ours))("Halved")
    np.random.seed(1)
    wanted = ours.random(5, *params)
    np.random.seed(1)
    np.testing.assert_array_equal(law.asked("random", 5, *params), wanted)


@pytest.mark.parametrize("name", FAMILIES)
def test_a_class_on_a_changed_class_changes_another_function(name):
    ours, params = getattr(sp, name), FAMILIES[name]
    halved = _halved(type(ours))
    first = halved("Halved")
    second = _and_rooted(halved)("Rooted")
    ages = _ages(name)
    whole = ours.Hf(ages, *params)
    for function in ("Hf", "sf", "log_sf", "ff", "df", "hf"):
        np.testing.assert_allclose(
            second.asked_again(function, ages, *params),
            getattr(first, function)(ages, *params),
            rtol=1e-10,
            err_msg=function,
        )
    np.testing.assert_allclose(first.Hf(ages, *params), whole / 2, rtol=1e-12)
    np.testing.assert_allclose(second.Hf(ages, *params), whole / 4, rtol=1e-6)
    np.testing.assert_allclose(
        second.sf(ages, *params), np.exp(-whole / 4), rtol=1e-6
    )


def test_a_mean_through_two_classes():
    # (whose first moment is the family's at another scale)
    wanted = [sp.Weibull.mean(10.0 * k**0.5, 2.0) for k in (1, 2, 4)]
    law = _and_rooted(_halved(type(sp.Weibull)))("Rooted")
    found = [
        law.asked("mean", 10.0, 2.0),
        law.asked_again("mean", 10.0, 2.0),
        law.mean(10.0, 2.0),
    ]
    np.testing.assert_allclose(found, wanted, rtol=1e-9)
    wanted = [sp.Weibull.qf(0.3, 10.0 * k**0.5, 2.0) for k in (1, 2, 4)]
    found = [
        law.asked("qf", 0.3, 10.0, 2.0),
        law.asked_again("qf", 0.3, 10.0, 2.0),
        law.qf(0.3, 10.0, 2.0),
    ]
    np.testing.assert_allclose(found, wanted, rtol=1e-9)


@pytest.mark.parametrize("name", PROCESSES)
def test_what_super_gives_is_the_processs(name):
    ours, params = PROCESSES[name]
    ages = np.array([1.0, 5.0, 20.0])

    class Halved(type(ours)):
        def cif(self, x, *p):
            return super().cif(x, *p) / 2

        def asked(self, function, *args):
            return getattr(super(), function)(*args)

    class Again(Halved):
        def iif(self, x, *p):
            return super().iif(x, *p) / 2

        def cif(self, x, *p):
            return super().cif(x, *p) / 2

    law = Halved()
    for function in ("cif", "iif", "log_iif", "inv_cif"):
        np.testing.assert_array_equal(
            law.asked(function, ages, *params),
            getattr(ours, function)(ages, *params),
        )
    again = Again()
    np.testing.assert_allclose(
        again.cif(ages, *params), ours.cif(ages, *params) / 4, rtol=1e-12
    )
    np.testing.assert_allclose(
        again.iif(ages, *params), ours.iif(ages, *params) / 4, rtol=1e-9
    )


def test_a_function_without_self():
    x = [3.0, 5.0, 7.0, 8.0, 9.0, 12.0, 15.0, 18.0]

    class Static(type(sp.Weibull)):
        @staticmethod
        def Hf(x, alpha, beta):
            return (x / alpha) ** beta / 2

    model = Static("Static").fit(x)
    alpha, beta = sp.Weibull.fit(x).params
    wanted = [alpha / 2 ** (1 / beta), beta]
    np.testing.assert_allclose(model.params, wanted, rtol=1e-5)


def test_a_uniform_with_its_hazard_halved():
    law = _halved(type(sp.Uniform))("Halved")
    x = np.array([0.5, 7.0, 13.0, 19.0])
    whole = sp.Uniform.Hf(x, 0.0, 20.0) / 2
    rate = 1 / (20.0 - x) / 2
    np.testing.assert_allclose(law.hf(x, 0.0, 20.0), rate, rtol=1e-12)
    np.testing.assert_allclose(
        law.df(x, 0.0, 20.0), rate * np.exp(-whole), rtol=1e-12
    )


@pytest.mark.parametrize(
    "name", ["fit", "_fit_from_surpyval_data", "random", "from_params"]
)
def test_another_way_to_make_a_model_is_not_another_law(name):
    def other(self, *args, **kwargs):
        raise AssertionError("not asked")

    theirs = type("Theirs", (type(sp.Weibull),), {name: other})("Theirs")
    assert is_own(theirs)
