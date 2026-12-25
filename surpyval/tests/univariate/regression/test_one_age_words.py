"""Regressions of data whose failures one age explains: every one refuses
them in the same words, which name what runs off and what to do, and what
they say to do works. (The baseline's own refusal counts its failures, and
speaks of a fit without covariates.)"""

import inspect
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import surpyval as sp
from surpyval import life_models
from surpyval.univariate.regression import _no_maximum
from surpyval.univariate.regression._no_maximum import _GATHER, baseline_start
from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError
from surpyval.utils.surpyval_data import SurpyvalData

# Two failures at 6, the oldest age reached, with three units running then
X = [3.0, 6, 6, 2, 6, 6, 2.5, 6]
C = [1, 0, 1, 1, 0, 1, 1, 1]
Z = np.array([0.0, 1, 0, 0, 0, 1, 1, 1])[:, None]
TVC = {
    "i": [0, 0, 1, 1, 2, 2, 3, 3],
    "xl": [0, 3, 0, 3, 0, 2, 0, 2],
    "xr": [3, 6, 3, 6, 2, 6, 2, 6],
    "c": [1, 0, 1, 0, 1, 1, 1, 1],
    "Z": [[0], [1], [1], [0], [0], [0], [1], [1]],
}
FAMILIES = [
    "WeibullPH",
    "WeibullPO",
    "WeibullAFT",
    "WeibullAH",
    "WeibullDistributional",
    "WeibullMixtureCure",
    "WeibullPromotionTimeCure",
    "WeibullZeroInflated",
    "WeibullFrailty",
]


def _refusal(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError) as info:
            fit(*args, **kwargs)
    message = str(info.value)
    assert message.startswith("No finite maximum: every failure")
    assert "Weibull baseline's beta grows without bound" in message
    assert "distinct" not in message
    return message


def _given(name):
    """The data as each family takes them: a group for a frailty, and units
    dead on arrival for the zero-inflated."""
    if name == "WeibullFrailty":
        return {"x": X, "c": C, "Z": Z, "groups": [0, 0, 1, 1, 2, 2, 3, 3]}
    if name == "WeibullZeroInflated":
        more = np.vstack([Z, [[0.0]], [[1.0]]])
        return {"x": [*X, 0.0, 0.0], "c": [*C, 0, 0], "Z": more}
    return {"x": X, "c": C, "Z": Z}


@pytest.mark.parametrize("penalised", [False, True])
@pytest.mark.parametrize("name", FAMILIES)
def test_every_family_says_it_in_the_same_words(name, penalised):
    fit, data = getattr(sp, name).fit, _given(name)
    if penalised:
        if "penalizer" not in inspect.signature(fit).parameters:
            pytest.skip("takes no penalty")
        data["penalizer"] = 0.1
    message = _refusal(fit, **data)
    first = "every failure after 0" if "Zero" in name else "every failure"
    assert f"{first} is at the age 6" in message
    cured = "Cure" in name
    assert ("no unit is known to have been running after" in message) != cured
    if name == "WeibullFrailty":
        # (it holds no parameter)
        assert "use a baseline with no shape of its own" in message
        data["Z"] = np.asarray(data["Z"])
        assert sp.ExponentialFrailty.fit(**data).maximum in PASSED_CHECKS
        return
    assert "give beta a value (fixed={'beta': ...})" in message
    assert ("leave the penalty out" in message) == penalised
    assert ("no covariates" in message) == ("Distributional" in name)


@pytest.mark.parametrize("name", ["WeibullAFT", "WeibullPH", "WeibullAH"])
def test_time_varying_fits_say_so_too(name):
    fit = getattr(sp, name).fit_tvc
    message = _refusal(fit, **TVC)
    assert "every failure is at the age 6, and no unit is known" in message
    if name == "WeibullAFT":
        message = _refusal(fit, **TVC, penalizer=0.1)
        assert "leave the penalty out" in message
        model = fit(**TVC, fixed={"beta": 2.0})
        assert model.maximum in PASSED_CHECKS


def test_an_accelerated_life_whose_life_has_to_stay_above_0():
    fitter = sp.AcceleratedLife(sp.Weibull, life_models.Linear)
    message = _refusal(fitter.fit, X, Z=Z[:, 0] + 1, c=C)
    assert "every failure is at the age 6" in message


# -- the law's own parameter, and what to do ----------------------------------

#: Each law's parameters, the first of them its place, at a law of ordinary
#: spread (the one that runs off is given another value below).
_LAWS = {
    "Weibull": {"alpha": (1e-3, 1e3)},
    "LogNormal": {"mu": (-9, 9)},
    "LogLogistic": {"alpha": (1e-3, 1e3)},
    "Normal": {"mu": (-99, 99)},
    "Logistic": {"mu": (-99, 99)},
    "Gumbel": {"mu": (-99, 99)},
    "GumbelLEV": {"mu": (-99, 99)},
    "Gamma": {"beta": (1e-3, 1e5)},
    "Gompertz": {"rate": (1e-300, 1e2)},
    "BirnbaumSaunders": {"beta": (1e-3, 1e3)},
    "InverseGaussian": {"mu": (1e-3, 1e3)},
    "ExpoWeibull": {"alpha": (1e-3, 1e3), "mu": 1.5},
    "GeneralizedGamma": {"mu": (-9, 9), "Q": 0.5},
    "GeneralizedF": {"mu": (-9, 9), "Q": 0.5, "P": 0.5},
}


#: The laws that are distributions. The spline is a regression of its own, and
#: has its own test (below).
_DISTRIBUTIONS = [name for name in _GATHER if name != "RoystonParmar"]


@pytest.mark.parametrize("name", _DISTRIBUTIONS)
def test_the_parameter_named_is_the_one_that_runs_off(name):
    # The law with its median at 6 and the parameter further and further on:
    # half the units are then still running at 6, and the density there has
    # no limit
    dist = getattr(sp, name)
    param, runs, hold = _GATHER[name]
    others = dict(_LAWS[name])
    place, (low, high) = next(iter(others.items()))
    values = [8.0, 24.0, 72.0]
    if runs == "falls to 0":
        values = [1 / v for v in values]
    in_logs = low > 0
    found = []
    for value in values:

        def law(at):
            given = {**others, place: np.exp(at) if in_logs else at}
            given[param] = value
            return [given[key] for key in dist.parameter_names]

        ends = np.log([low, high]) if in_logs else (low, high)
        with np.errstate(all="ignore"):
            at = brentq(lambda v: dist.sf(6.0, *law(v)) - 0.5, *ends)
            density = float(dist.df(np.array([6.0]), *law(at))[0])
            early = dist.sf(np.array([2.0, 2.5, 3.0]), *law(at))
        found.append(2 * np.log(density) + np.sum(np.log(early)))
    assert found[0] < found[1] < found[2]
    assert set(hold) <= set(dist.parameter_names)
    assert param in hold


@pytest.mark.parametrize("name", _DISTRIBUTIONS)
def test_what_the_message_says_to_do_works(name):
    dist = getattr(sp, name)
    param, _, hold = _GATHER[name]
    values = {"lam": 50.0, "Q": 0.5, "P": 0.5, "sigma": 0.5, "mu": 1.5}
    held = {key: values.get(key, 2.0) for key in hold}
    for family in (sp.AFT, sp.PO):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(NoFiniteMaximumError) as info:
                family(dist).fit(X, Z=Z, c=C)
            model = family(dist).fit(X, Z=Z, c=C, fixed=held)
        listed = ", ".join(f"'{key}': ..." for key in hold)
        assert f"(fixed={{{listed}}})" in str(info.value)
        assert f"baseline's {param} " in str(info.value)
        assert model.maximum in PASSED_CHECKS


@pytest.mark.parametrize("scale", ["hazard", "odds"])
def test_the_spline_says_it_too_and_what_it_says_to_do_works(scale):
    # Its knots need failures at two ages, so these are ranges that share
    # the ages from 6 to 6.5
    x = [[3, 3], [5, 7], [4, 9], [2, 2], [5.5, 6.5], [6, 6], [2.5, 2.5]]
    c = [1, 2, 2, 1, 2, 1, 1]
    fitter = sp.RoystonParmarRegression(1, scale)
    with pytest.raises(NoFiniteMaximumError) as info:
        fitter.fit(x, Z=Z[:7], c=c)
    message = str(info.value)
    assert "at one age, between 6 and 6.5" in message
    assert "baseline's gamma_1 grows without bound" in message
    assert "(fixed={'gamma_1': ...})" in message
    model = fitter.fit(x, Z=Z[:7], c=c, fixed={"gamma_1": 2.0})
    assert model.maximum in PASSED_CHECKS


def test_a_distributional_shape_with_covariates_of_its_own():
    # Its value given, the shape of the second group can still run off: it
    # is to have no covariates either
    message = _refusal(sp.WeibullDistributional.fit, X, Z=Z, c=C)
    assert "and no covariates (covariates=)" in message
    model = sp.WeibullDistributional.fit(
        X, Z=Z, c=C, fixed={"beta": 2.0}, covariates={"alpha": [0]}
    )
    assert model.maximum in PASSED_CHECKS
    same = sp.WeibullAFT.fit(X, Z=Z, c=C, fixed={"beta": 2.0})
    assert model.neg_ll() == pytest.approx(same.neg_ll(), rel=1e-9)


def test_an_additive_hazards_shape_that_is_given_can_be_fitted():
    # It was refused for its start, which fits the baseline with every
    # parameter free
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(X, Z=Z, c=C, fixed={"beta": 2.0})
    assert np.all(np.isfinite(model.params))


# -- which age ----------------------------------------------------------------


def _said(x, c, **kwargs):
    data = SurpyvalData(np.array(x, dtype=float), c)
    with pytest.raises(NoFiniteMaximumError) as info:
        baseline_start(sp.Weibull, data, True, **kwargs)
    return str(info.value)


def test_which_age_it_is():
    # one failure at 5, and ranges that hold it
    assert "every failure can have been at the age 5, and no" in _said(
        [[5, 5], [4, 6], [2, 2]], [0, 2, 1]
    )
    # ranges that share the ages from 4 to 6
    assert "at one age, between 4 and 6, and no unit" in _said(
        [[4, 7], [3, 6], [2, 2]], [2, 2, 1]
    )
    # where some never fail, one that ran on is one of those
    message = _said([[5, 5], [5, 5], [9, 9]], [0, 0, 1], cured=True)
    assert "every failure is at the age 5, so the likelihood" in message
    message = _said([5, 5, 4], [-1, -1, 1], cured=True)
    assert "at one age, 5 or before, so the likelihood" in message
    # nothing failed
    assert "no unit failed" in _said([5, 6], [1, 1])


@pytest.mark.parametrize(
    "fit",
    [
        lambda *a, **k: sp.WeibullDistributional.fit(*a, penalizer=0.1, **k),
        lambda *a, **k: sp.WeibullFrailty.fit(
            *a, groups=[0, 0, 1, 1, 1], penalizer=0.1, **k
        ),
    ],
)
def test_one_failure_with_units_that_ran_on_is_fitted_with_a_penalty(fit):
    # The baseline by itself refuses one failure age, and these started from
    # it: units that ran past it leave a maximum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit(
            [5, 3, 7, 4, 8],
            Z=[[0.5], [0.0], [0.0], [1.0], [1.0]],
            c=[0, 1, 1, 1, 1],
        )
    assert np.all(np.isfinite(model.params))


@pytest.mark.parametrize(
    "name", ["WeibullMixtureCure", "WeibullPromotionTimeCure"]
)
def test_a_unit_that_ran_on_does_not_save_a_cure_model(name, monkeypatch):
    # It may be one that never fails, so the law gathers at the failures'
    # age all the same, though a Weibull by itself has a maximum here
    fit = getattr(sp, name).fit
    x, z = [5.0, 5, 4, 9, 9, 8], [[0.0], [1], [0], [1], [0], [1]]
    c = [0, 0, 1, 1, 1, 1]
    assert sp.Weibull.fit(x, c=c).maximum in PASSED_CHECKS
    message = _refusal(fit, x, Z=z, c=c)
    assert "every failure is at the age 5, so the likelihood" in message
    # Units only inspected, one of them after that age: the chances of
    # failure of the others are to be told from the covariate, so that is
    # not proven, and the fit is made
    refused = _no_maximum._refuse_one_age
    seen = []

    def judged(*args):
        seen.append(refused(*args))
        return seen[-1]

    monkeypatch.setattr(_no_maximum, "_refuse_one_age", judged)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit(x, Z=z, c=[-1, -1, 1, 1, 1, 1])
    assert seen and not any(seen)
