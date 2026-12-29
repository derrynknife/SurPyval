"""A subclass that changes a family's law is fitted as the law it is (#2360).

What a family worked out for its own law (an estimate in closed form, exact
bounds, which data have no best fit) was handed down to it: an Exponential
on a known background hazard was fitted as a plain Exponential, "verified".
Each reference here is a separate maximisation of the law written out in
numpy and scipy, or its own closed form."""

import copy
import functools
import importlib
import inspect
import pickle
import pkgutil
import warnings
from typing import Any

import autograd.numpy as np
import numpy as onp
import pytest
from scipy import optimize, stats

import surpyval as sp
from surpyval.multivariate import Clayton
from surpyval.recurrent import (
    HPP,
    CauseSpecificNHPP,
    ChangePoint,
    CrowAMSAA,
    GoelOkumoto,
)
from surpyval.recurrent.parametric import counting_process
from surpyval.univariate.parametric import parametric_fitter
from surpyval.univariate.parametric.optimised_fit import _within
from surpyval.utils import own_law
from surpyval.utils.aliases import canonical_name, family_name, is_own
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.own_law import is_a_law, law_unchanged

BACKGROUND = 0.05
X = [2.0, 4.0, 5.0, 7.0, 9.0, 13.0]

# (for the type checker, which takes no computed class as a base)
Weibull: Any = type(sp.Weibull)
ConstantRate: Any = type(HPP)
PowerLaw: Any = type(CrowAMSAA)


def on_a_background(name):
    """The family's law with a known constant hazard on top of its own."""
    family = getattr(sp, name)

    class WithBackground(type(family)):
        def Hf(self, x, *params):
            return family.Hf(x, *params) + BACKGROUND * np.asarray(x)

        def hf(self, x, *params):
            return family.hf(x, *params) + BACKGROUND

        def sf(self, x, *params):
            return np.exp(-self.Hf(x, *params))

        def ff(self, x, *params):
            return -np.expm1(-self.Hf(x, *params))

        def df(self, x, *params):
            return self.hf(x, *params) * self.sf(x, *params)

        def log_sf(self, x, *params):
            return -self.Hf(x, *params)

        def log_ff(self, x, *params):
            return np.log(self.ff(x, *params))

        def log_df(self, x, *params):
            return np.log(self.hf(x, *params)) - self.Hf(x, *params)

    return WithBackground("WithBackground")


SCIPY = {
    "Exponential": lambda rate: stats.expon(scale=1 / rate),
    "Normal": lambda mu, sigma: stats.norm(mu, sigma),
    "LogNormal": lambda mu, s: stats.lognorm(s, scale=onp.exp(mu)),
    "InverseGaussian": lambda mu, lam: stats.invgauss(mu / lam, scale=lam),
}


def best(name, start):
    """The greatest log-likelihood of ``X`` under the law on a background."""

    def neg_ll(params):
        if params[-1] <= 0:
            return onp.inf
        law = SCIPY[name](*params)
        hazard = onp.exp(law.logpdf(X) - law.logsf(X)) + BACKGROUND
        survival = law.logsf(X) - BACKGROUND * onp.asarray(X)
        return -float(onp.sum(onp.log(hazard) + survival))

    found = optimize.minimize(
        neg_ll,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 5000},
    )
    return found.x, -found.fun


@pytest.mark.parametrize("name", list(SCIPY))
def test_a_changed_law_is_searched(name):
    law = on_a_background(name)
    model = law.fit(X)
    params, height = best(name, getattr(sp, name).fit(X).params)
    onp.testing.assert_allclose(model.params, params, rtol=1e-4)
    assert -model.neg_ll() == pytest.approx(height, abs=1e-8)
    assert model.optimizer != "closed-form"
    # Nothing is proven of a law of the user's own
    assert model.maximum == "not proven"


def test_the_exponential_on_a_background_has_its_own_formula():
    model = on_a_background("Exponential").fit(X)
    assert model.params[0] == pytest.approx(
        len(X) / sum(X) - BACKGROUND, rel=1e-6
    )


def test_a_changed_beta_still_has_its_start():
    # The Beta starts from its moments' closed form
    x = onp.array([0.12, 0.2, 0.33, 0.41, 0.55, 0.7])
    law = on_a_background("Beta")
    model = law.fit(x)

    def neg_ll(p):
        beta = stats.beta(*p)
        hazard = beta.pdf(x) / beta.sf(x) + BACKGROUND
        return -onp.sum(onp.log(hazard) + beta.logsf(x) - BACKGROUND * x)

    found = optimize.minimize(neg_ll, [2.0, 3.0], method="Nelder-Mead")
    assert model.neg_ll() <= found.fun + 1e-8


def test_a_changed_uniform_is_searched():
    model = on_a_background("Uniform").fit(X)
    assert model.optimizer not in ("closed-form", "analytic")
    assert model.maximum != "verified"


@pytest.mark.parametrize(
    "name", ["Exponential", "Normal", "LogNormal", "InverseGaussian"]
)
def test_a_subclass_with_the_same_law_keeps_the_formula(name):
    family = getattr(sp, name)

    class Renamed(type(family)):
        def describe(self):
            return "the same law"

    model = Renamed("Renamed").fit(X)
    assert model.optimizer == "closed-form"
    assert model.params.tolist() == family.fit(X).params.tolist()


def test_a_subclass_that_brings_its_own_formula_keeps_it():
    base = type(on_a_background("Exponential"))

    class Solved(base):
        def _closed_form_mle(self, data):
            return onp.array([len(data.x) / data.x.sum() - BACKGROUND])

    model = Solved("Solved").fit(X)
    assert model.optimizer == "closed-form"
    assert model.params[0] == len(X) / sum(X) - BACKGROUND

    class ChangedAgain(Solved):
        def hf(self, x, failure_rate):
            return super().hf(x, failure_rate)

    assert ChangedAgain("ChangedAgain").fit(X).optimizer != "closed-form"

    class Renamed(base):
        """Its law is not the Exponential's either."""

    assert Renamed("Renamed").fit(X).optimizer != "closed-form"


def test_a_law_changed_by_a_mixin():
    changed = type(on_a_background("Exponential"))
    law = {k: v for k, v in vars(changed).items() if k in dir(sp.Weibull)}
    law = {k: v for k, v in law.items() if inspect.isfunction(v)}
    mixin = type("Background", (), law)
    mixed = type("Mixed", (mixin, type(sp.Exponential)), {})("Mixed")
    assert mixed.fit(X).params[0] == pytest.approx(0.1, rel=1e-6)


def test_the_name_of_a_changed_normal_is_its_own():
    # By the family's name a Normal prior on mu had the Normal's posterior
    # in closed form
    law = on_a_background("Normal")
    assert law.canonical_name == "WithBackground"
    assert sp.Gauss.canonical_name == "Normal"


def test_conditional_survival_of_a_changed_law():
    family = sp.Exponential

    class Ageing(type(family)):
        def Hf(self, x, failure_rate):
            return failure_rate * np.asarray(x) ** 2

        def hf(self, x, failure_rate):
            return 2 * failure_rate * np.asarray(x)

        def sf(self, x, failure_rate):
            return np.exp(-self.Hf(x, failure_rate))

    law = Ageing("Ageing")
    assert law.cs(1.0, 2.0, 0.1) == pytest.approx(onp.exp(-0.1 * (9 - 4)))
    assert family.cs(1.0, 2.0, 0.1) == pytest.approx(onp.exp(-0.1))


@pytest.mark.filterwarnings("ignore:.*fewer than 10 events")
def test_a_changed_law_as_a_cause():
    law = on_a_background("Exponential")
    cause = ["a", "a", "b", "a", "b", "b"]
    model = sp.ParametricCompetingRisks.fit(X, cause, dist=law)
    for event in ("a", "b"):
        rate = 3 / sum(X) - BACKGROUND
        assert model.models[event].params[0] == pytest.approx(rate, rel=1e-5)


def test_a_changed_law_as_a_margin():
    law = on_a_background("Exponential")
    y = [3.0, 5.0, 4.0, 9.0, 8.0, 12.0]
    model = Clayton.fit(
        onp.column_stack([X, y]), margins=[law, sp.Exponential]
    )
    assert model.margins[0].params[0] == pytest.approx(0.1, rel=1e-5)
    assert model.margins[1].params[0] == pytest.approx(6 / sum(y))


def test_the_plot_of_the_parent_is_said_to_be_so():
    law = on_a_background("Exponential")
    with pytest.warns(UserWarning, match="takes over its probability plot"):
        law.fit(X, how="MPP")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A start read off the parent's plot is no fit by it
        on_a_background("Normal").fit(X)
        on_a_background("Weibull").fit(X)
        sp.Exponential.fit(X, how="MPP")
        sp.Exponential.fit(X, how="MOM")


class FasterWeibull(Weibull):
    """A Weibull whose hazard is twice that of its parameters: a Weibull
    all the same, with another scale."""

    def Hf(self, x, alpha, beta):
        return 2 * sp.Weibull.Hf(x, alpha, beta)

    def hf(self, x, alpha, beta):
        return 2 * sp.Weibull.hf(x, alpha, beta)

    def sf(self, x, alpha, beta):
        return np.exp(-self.Hf(x, alpha, beta))

    def ff(self, x, alpha, beta):
        return -np.expm1(-self.Hf(x, alpha, beta))

    def df(self, x, alpha, beta):
        return self.hf(x, alpha, beta) * self.sf(x, alpha, beta)

    def log_sf(self, x, alpha, beta):
        return -self.Hf(x, alpha, beta)

    def log_ff(self, x, alpha, beta):
        return np.log(self.ff(x, alpha, beta))

    def log_df(self, x, alpha, beta):
        return np.log(self.hf(x, alpha, beta)) - self.Hf(x, alpha, beta)


def test_what_a_model_answers_is_of_the_changed_law():
    own = FasterWeibull("FasterWeibull").from_params([10.0, 3.0])
    same = sp.Weibull.from_params([10.0 / 2 ** (1 / 3), 3.0])
    p, t = [0.01, 0.5, 0.9], [2.0, 6.0, 15.0]
    for answer in (
        lambda m: m.qf(p),
        lambda m: m.isf(p),
        lambda m: m.mean(),
        lambda m: m.moment(3),
        lambda m: m.var(),
        lambda m: m.entropy(),
        lambda m: m.mrl(t),
        lambda m: m.cs(1.0, t),
        lambda m: m.random(5, random_state=1),
    ):
        onp.testing.assert_allclose(answer(own), answer(same), rtol=1e-7)


@pytest.mark.parametrize("how", ["MLE", "MOM", "MSE"])
def test_the_ways_to_fit_a_changed_law(how):
    own = FasterWeibull("FasterWeibull").fit(X, how=how)
    alpha, beta = sp.Weibull.fit(X, how=how).params
    onp.testing.assert_allclose(
        own.params, [alpha * 2 ** (1 / beta), beta], rtol=1e-4
    )


def test_the_moments_of_a_law_whose_support_is_its_parameters():
    # The integral of (1 - x / 10) exp(-x / 20) from 0 to 10
    model = on_a_background("Uniform").from_params([0.0, 10.0])
    assert model.mean() == pytest.approx(20 - 40 * (1 - onp.exp(-0.5)))
    onp.testing.assert_allclose(model.sf(model.qf([0.1, 0.9])), [0.9, 0.1])


def test_the_moments_fit_of_the_issue():
    model = on_a_background("Exponential").fit(X, how="MOM")
    assert model.params[0] == pytest.approx(0.1, rel=1e-5)


def test_a_changed_law_given_the_name_of_a_family():
    # By that name it had the Exponential's posterior and exact bounds
    kind = type(on_a_background("Exponential"))
    with pytest.warns(UserWarning, match="has another law"):
        law = kind("Exponential")
    assert law.name == law.canonical_name == "Exponential (changed)"
    prior = {"failure_rate": sp.Gamma.from_params([2.0, 10.0])}
    auto = law.fit_bayes(X, priors=prior)
    grid = law.fit_bayes(X, priors=prior, method="grid")
    onp.testing.assert_allclose(
        auto.param_cri("failure_rate"),
        grid.param_cri("failure_rate"),
        rtol=1e-3,
    )
    with pytest.raises(ValueError, match="exact"):
        law.fit(X).param_cb("failure_rate", method="exact")
    # A subclass with the same law may have the name

    class Same(type(sp.Exponential)):
        pass

    assert Same("Exponential").name == "Exponential"


def _put_on_the_object(changed, law):
    for name in parametric_fitter._LAW:
        if name in vars(type(changed)):
            setattr(law, name, getattr(changed, name))
    return law


def _put_on_the_class_later(changed, law):
    for name in parametric_fitter._LAW:
        if name in vars(type(changed)):
            setattr(type(law), name, vars(type(changed))[name])
    return law


@pytest.mark.parametrize("put", [_put_on_the_object, _put_on_the_class_later])
@pytest.mark.parametrize("name", ["Exponential", "Normal", "LogNormal"])
def test_functions_put_on_after_the_class_is_made(name, put):
    changed = on_a_background(name)

    class Later(type(getattr(sp, name))):
        pass

    model = put(changed, Later("Later")).fit(X)
    onp.testing.assert_allclose(model.params, changed.fit(X).params, rtol=1e-5)
    assert model.maximum == "not proven"


def test_functions_put_on_a_copy_of_the_package_s_own_object():
    law = _put_on_the_object(on_a_background("Weibull"), copy.copy(sp.Weibull))
    model = law.fit(X)
    assert model.maximum == "not proven"
    assert sp.Weibull.fit(X).maximum == "verified"


def test_every_formula_is_dropped():
    # (one line for each name, so that none is taken off the lists unseen)
    names = set(parametric_fitter._FORMULAS) | set(
        parametric_fitter._FROM_THE_LAW
    )
    assert names >= {
        "canonical_name",
        "_closed_form_mle",
        "_closed_form_optimizer",
        "_var",
        "_mom",
        "_mom_offset",
        "_lr_closed_form",
        "_mp_log_df",
        "_mp_log_sf",
        "_mp_log_ff",
        "_offset_limit_family",
        "_offset_limit_sides",
        "_offset_unbounded",
        "_warn_if_at_limit",
        "_warn_if_below_a_limit",
        "_start_that_matters",
        "_flat_offsets",
        "cs",
        "_mrl_inside",
        "isf",
        "random",
        "qf",
        "moment",
        "mean",
        "entropy",
    }
    for family in ("Exponential", "LogNormal", "Gamma", "Uniform", "Weibull"):
        parent = type(getattr(sp, family))
        changed = type(on_a_background(family))
        for name in names & set(vars(parent)):
            assert getattr(changed, name) is not getattr(parent, name), name
    processes = set(counting_process._FORMULAS)
    assert processes >= {
        "_exact_bounds_of",
        "_closed_form_mle",
        "_likelihood_edge",
        "_limits_to_beat",
        "_log_intensity_line",
        "_curve_edges",
        "_limit_power",
        "_reciprocal_limit",
        "inv_cif",
    }
    for name in processes & set(vars(PowerLaw)):
        assert getattr(PowerLawOnABackground, name) != getattr(PowerLaw, name)


# -- the counting processes --------------------------------------------------

T = [3.0, 9.0, 20.0, 35.0, 56.0, 60.0]
C = [0, 0, 0, 0, 0, 1]
GROWTH = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
GROWTH_C = [0] * 10 + [1]


class RateOnABackground(ConstantRate):
    def cif(self, x, rate):
        return (rate + BACKGROUND) * np.array(x)

    def iif(self, x, rate):
        return (rate + BACKGROUND) * np.ones_like(np.array(x))

    def log_iif(self, x, rate):
        return np.log(rate + BACKGROUND) * np.ones_like(np.array(x))


class PowerLawOnABackground(PowerLaw):
    def cif(self, x, *params):
        return super().cif(x, *params) + 0.002 * x

    def iif(self, x, *params):
        return super().iif(x, *params) + 0.002

    def log_iif(self, x, *params):
        return np.log(self.iif(x, *params))


class SameRate(ConstantRate):
    """The same law."""


def test_a_changed_rate():
    model = RateOnABackground().fit(T, c=C)
    assert model.params[0] == pytest.approx(5 / 60 - BACKGROUND, rel=1e-6)
    assert model.maximum == "not proven"
    rate = 5 / 60
    assert -model.neg_ll() == pytest.approx(5 * onp.log(rate) - 60 * rate)
    with pytest.raises(ValueError, match="exact"):
        model.iif_cb(30.0, method="exact")


def test_the_mean_time_to_the_next_failure_of_a_changed_law():
    model = RateOnABackground().fit(T, c=C)
    assert model.next_failure_mean(60.0)[0] == pytest.approx(60 / 5, rel=1e-5)
    assert HPP.fit(T, c=C).next_failure_mean(60.0)[0] == pytest.approx(12)


def test_a_saved_model_of_a_changed_law_does_not_come_back_as_the_parent():
    # As a univariate law of the user's own: saved under its own name, which
    # no model of the package has
    model = RateOnABackground().fit(T, c=C)
    saved = model.to_dict()
    assert saved["dist"] == "RateOnABackground"
    with pytest.raises(ValueError, match="'RateOnABackground'"):
        sp.from_dict(saved)
    clock = ChangePoint(RateOnABackground(), tau=25.0).fit(T, c=C)
    with pytest.raises(ValueError, match="'RateOnABackground'"):
        sp.from_dict(clock.to_dict())
    # One with the same law can come back as the parent
    same = SameRate().fit(T, c=C)
    assert sp.from_dict(same.to_dict()).params == same.params


def test_the_time_by_which_so_many_events_are_expected():
    law = PowerLawOnABackground()
    n = onp.array([0.0, 1e-9, 0.5, 3.0, 1e6, onp.inf])
    t = law.inv_cif(n, 100.0, 1.5)
    assert t[0] == 0 and t[-1] == onp.inf
    onp.testing.assert_allclose(law.cif(t[1:-1], 100.0, 1.5), n[1:-1])
    assert law.inv_cif(3.0, 100.0, 1.5) == t[3]

    class Fewer(type(GoelOkumoto)):
        def cif(self, x, a, b):
            return 0.5 * super().cif(x, a, b)

    t = Fewer().inv_cif([4.0, 5.0, 6.0], 10.0, 0.1)
    assert t[0] == pytest.approx(onp.log(5) / 0.1)
    assert t[2] == onp.inf


def test_functions_put_on_a_process():
    law = SameRate()
    changed = RateOnABackground()
    for name in ("cif", "iif", "log_iif"):
        setattr(law, name, getattr(changed, name))
    model = law.fit(T, c=C)
    assert model.params[0] == pytest.approx(5 / 60 - BACKGROUND, rel=1e-6)
    assert model.maximum == "not proven"


def test_a_changed_rate_that_runs_to_zero_is_not_verified():
    # Fewer events than the background gives: the likelihood rises as the
    # rate falls to 0
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        model = RateOnABackground().fit([30.0, 60.0], c=[0, 1])
    assert model.maximum == "unverified"


def test_a_changed_power_law():
    model = PowerLawOnABackground().fit(GROWTH, c=GROWTH_C)
    t = onp.array(GROWTH[:-1], dtype=float)

    def neg_ll(log_params):
        alpha, beta = onp.exp(log_params)
        rate = beta / alpha * (t / alpha) ** (beta - 1) + 0.002
        return -(onp.log(rate).sum() - (2000 / alpha) ** beta - 0.002 * 2000)

    found = optimize.minimize(
        neg_ll,
        onp.log(CrowAMSAA.fit(GROWTH, c=GROWTH_C).params),
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 5000},
    )
    onp.testing.assert_allclose(model.params, onp.exp(found.x), rtol=1e-3)
    assert model.neg_ll() == pytest.approx(found.fun, abs=1e-6)
    assert model.maximum != "verified"
    with pytest.raises(ValueError, match="exact"):
        model.mtbf_cb(2000.0, method="exact")


def test_the_same_rate_keeps_everything():
    ours, own = HPP.fit(T, c=C), SameRate().fit(T, c=C)
    assert own.params.tolist() == ours.params.tolist()
    assert own.maximum == ours.maximum == "verified"
    onp.testing.assert_array_equal(
        own.iif_cb(30.0, method="exact"), ours.iif_cb(30.0, method="exact")
    )


def _posterior(fitter, method="auto"):
    prior = {"lambda": sp.Gamma.from_params([2, 20])}
    model = fitter.fit_bayes(T, c=C, priors=prior, method=method)
    return onp.asarray(model.param_cri("lambda"), dtype=float)


def test_the_posterior_of_a_changed_rate():
    # Its likelihood was read as one of the rate, and is one of its log
    exact = stats.gamma(7, scale=1 / 80).ppf([0.025, 0.975])
    onp.testing.assert_allclose(_posterior(HPP), exact, rtol=1e-6)
    onp.testing.assert_allclose(_posterior(SameRate()), exact, rtol=1e-6)
    onp.testing.assert_allclose(
        _posterior(SameRate(), "grid"), exact, rtol=1e-3
    )
    r = onp.linspace(0, 1, 2_000_001)
    p = r * onp.exp(-20 * r) * (r + BACKGROUND) ** 5 * onp.exp(-60 * r)
    cumulative = onp.cumsum(p) / p.sum()
    own = onp.interp([0.025, 0.975], cumulative, r)
    onp.testing.assert_allclose(
        _posterior(RateOnABackground()), own, rtol=2e-3
    )


def test_a_changed_rate_with_a_change_point():
    model = ChangePoint(RateOnABackground(), tau=25.0).fit(T, c=C)
    first, last = 3 / 25, 2 / 35
    lam = first - BACKGROUND
    assert model.params[0] == pytest.approx(lam, rel=1e-3)
    assert model.params[1] == pytest.approx(last / first, rel=1e-3)


def test_a_changed_rate_as_a_cause():
    t = [3.0, 5.0, 9.0, 12.0, 20.0, 24.0, 35.0, 41.0, 56.0, 60.0]
    e = ["a", "b", "a", "b", "a", "b", "b", "a", "a", None]
    model = CauseSpecificNHPP.fit(
        t, c=[0] * 9 + [1], e=e, dist=RateOnABackground()
    )
    assert model.models["a"].params[0] == pytest.approx(5 / 60 - BACKGROUND)
    with pytest.raises(ValueError, match="exact"):
        model.iif_cb(30.0, "a", method="exact")


def test_a_changed_growth_model_is_not_refused_by_the_familys_rule():
    # Goel and Okumoto's curve on a rising background: its failures come
    # late, which their model has no best fit for, and this one has
    class OnARise(type(GoelOkumoto)):
        def cif(self, x, *params):
            return super().cif(x, *params) + 0.005 * x**2

        def iif(self, x, *params):
            return super().iif(x, *params) + 0.01 * x

        def log_iif(self, x, *params):
            return np.log(self.iif(x, *params))

    t = [0.5, 1.0, 1.5, 2.5, 26.0, 33.0, 38.0, 42.0, 45.0, 47.0, 49.0, 50.0]
    c = [0] * 11 + [1]
    with pytest.raises(ValueError, match="no reliability growth"):
        GoelOkumoto.fit(t, c=c)
    model = OnARise().fit(t, c=c)
    a, b = model.params
    assert 2 < a < 8 and 0.1 < b < 2


# -- none of the package's own classes is caught ----------------------------


def _classes():
    for module in pkgutil.walk_packages(sp.__path__, "surpyval."):
        if ".tests" in module.name:
            continue
        try:
            found = importlib.import_module(module.name)
        except ImportError:  # an optional dependency
            continue
        for value in vars(found).values():
            kind = value if inspect.isclass(value) else type(value)
            if kind.__module__.startswith("surpyval."):
                yield kind


def test_no_family_of_the_package_takes_over_anothers_closed_form():
    # The rule asks where a class is from. Asked of the package's own
    # classes all the same, it would find none that changes the law below a
    # closed form that it takes over.
    law = set(parametric_fitter._LAW) | {"iif", "cif", "log_iif"}
    closed = ("_closed_form_mle", "_lr_closed_form", "_mom", "_mom_offset")
    general = {"NHPPFitter", "LikelihoodRatioMixin"}
    seen = 0
    for kind in set(_classes()):
        for name in closed:
            for k, each in enumerate(kind.__mro__):
                if name in vars(each):
                    break
            else:
                continue
            seen += 1
            if each.__name__ not in general:
                above = kind.__mro__[:k]
                assert not any(law & set(vars(a)) for a in above), kind
    assert seen > 20


def test_whose_a_class_is():
    assert own_law._ours(type(sp.Weibull))
    assert not own_law._ours(RateOnABackground)


# -- whether a law is the package's (``utils.aliases.is_own``) ----------------


OURS = [
    (sp, name)
    for name, law in list(vars(sp).items())
    if is_a_law(law) and name not in ("Gauss", "Galton")
] + [
    (sp.recurrent, name)
    for name, law in list(vars(sp.recurrent).items())
    if is_a_law(law)
]


def _named(cls, name="Life"):
    """An object of a class of the user's (a process takes no name)."""
    try:
        return cls(name)
    except TypeError:
        return cls()


def _same_law(law):
    class Same(type(law)):
        """The same law."""

        def describe(self):
            return "the same law"

    return Same


@pytest.mark.parametrize("where, name", OURS)
def test_a_class_that_changes_nothing_is_ours(where, name):
    ours = getattr(where, name)
    same = _named(_same_law(ours))
    for law in (ours, same):
        assert is_own(law)
        assert is_own(copy.copy(law)) and is_own(copy.deepcopy(law))
        assert law_unchanged(law)
    # (a copy writes on the class)
    assert is_own(_named(type(same)))
    assert is_own(pickle.loads(pickle.dumps(ours)))


@pytest.mark.parametrize("where, name", OURS)
def test_a_class_or_object_with_a_change_is_not(where, name):
    ours = getattr(where, name)

    def other(self, *args, **kwargs):
        raise AssertionError("not asked")

    function = "Hf" if where is sp else "cif"
    # its law, a method of its fit, a name that is not known, a hook
    changes = {function: other, "_mine": other, "_closed_form_mle": other}
    changes["__getattribute__"] = lambda self, n: object.__getattribute__(
        self, n
    )
    for changed in changes.items():
        cls = type("Changed", (_same_law(ours),), dict([changed]))
        assert not is_own(_named(cls))

    def another(law):
        # (a deep copy of one of ours is that one)
        made = object.__new__(type(law))
        vars(made).update(vars(law))
        return made

    for law in (_named(_same_law(ours)), ours):
        on_it = another(law)
        assert is_own(on_it)
        setattr(on_it, function, other)
        assert not is_own(on_it)
        for what in ("bounds", "support"):
            kept = getattr(law, what)
            if len(kept):
                narrower = another(law)
                setattr(narrower, what, ((0.1, 0.2),) * len(kept))
                assert not is_own(narrower)
        assert is_own(law)


DATA = {
    "failures": {"x": [4, 7, 9, 12, 15]},
    "one failure": {"x": [1, 2, 3, 4], "c": [0, 1, 1, 1]},
    "one time": {"x": [2, 3, 4], "tr": [2, 3, 4]},
    "abutting": {"x": [[1, 5], [5, 8], [2, 5]], "c": [2, 2, 2]},
    "offset": {"x": [4, 7, 9, 12, 15], "offset": True},
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("data", DATA)
@pytest.mark.parametrize("called", ["the family", "Life"])
@pytest.mark.parametrize(
    "name",
    [
        *("Weibull", "Exponential", "Normal", "LogNormal", "Gamma", "Gumbel"),
        *("Logistic", "LogLogistic", "Rayleigh", "Gompertz", "Uniform"),
        "InverseGaussian",
    ],
)
def test_the_same_law_under_any_name_has_the_same_answers(name, called, data):
    called = name if called == "the family" else called

    def answer(law):
        try:
            model = law.fit(**DATA[data])
        except ValueError as refusal:
            return type(refusal), str(refusal).replace(called, name)
        check = model.maximum_check()
        return (
            *(model.maximum, model.maximum_exists, model.maximum_gap),
            *(check.status, model.params.tolist()),
        )

    ours = getattr(sp, name)
    same = _same_law(ours)(called)
    assert same.canonical_name == ours.canonical_name
    assert same.name == called
    assert answer(same) == answer(ours)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["HPP", "CrowAMSAA", "GoelOkumoto"])
def test_the_same_process_has_the_same_answers(name):
    ours = getattr(sp.recurrent, name)
    known = []
    for process in (ours, _same_law(ours)()):
        model = process.fit([1, 2, 3, 4, 6, 9, 14, 30])
        bounds = model.param_cb(model.dist.parameter_names[0]).tolist()
        known.append((model.maximum, model.maximum_exists, bounds))
    assert known[0] == known[1]
    assert known[0][1] is True


def _narrow(name, bounds):
    family = type(getattr(sp, name))

    class Narrow(family):
        def __init__(self, called):
            super().__init__(called)
            self.bounds = bounds

    return Narrow("Narrow")


@pytest.mark.parametrize("most", [0.05, 0.2])
def test_a_range_of_ones_own_is_kept_to(most):
    # The closed form gave 5 / 47 = 0.106 whatever the range, "verified"
    law = _narrow("Exponential", ((0, most),))
    model = law.fit(DATA["failures"]["x"])
    assert model.params[0] == pytest.approx(min(most, 5 / 47), rel=1e-4)
    assert model.maximum != "verified" and model.maximum_exists is None
    assert not is_own(law)


def test_a_start_of_the_family_is_moved_into_the_range():
    law = _narrow("Weibull", ((0, None), (5, 6)))
    model = law.fit(DATA["failures"]["x"])
    assert 5 <= model.params[1] < 5.01
    # (the scale that is best for that shape)
    x = onp.array(DATA["failures"]["x"])
    beta = model.params[1]
    assert model.params[0] == pytest.approx(
        onp.mean(x**beta) ** (1 / beta), rel=1e-4
    )
    ranges = ((0, 2), (0, 4), (0, None), (None, 5))
    assert _within([1, 9, -1, 7], ranges).tolist() == [1, 2, 1, 4]


class _Called:
    def __init__(self, law):
        self.law = law

    def __call__(self, *args):
        return self.law(*args)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "put", [functools.partial, _Called, onp.vectorize, lambda f: f]
)
def test_whatever_is_put_on_a_copy_of_ours_is_a_change(put):
    law = copy.copy(sp.Exponential)
    assert is_own(law) and law is not sp.Exponential
    changed = on_a_background("Exponential")
    for name in parametric_fitter._LAW:
        function = put(getattr(changed, name, changed.hf))
        only = copy.copy(sp.Exponential)
        for on_it in (law, only):
            setattr(on_it, name, function)
            assert not is_own(on_it)
    # (and what is no function)
    other = copy.copy(sp.Exponential)
    other.discrete = True
    assert not is_own(other)


@pytest.mark.filterwarnings("ignore")
def test_a_range_of_ones_own_under_another_name_is_kept_to():
    law = copy.copy(sp.Exponential)
    law.parameter_names, law.param_map = ["lam"], {"lam": 0}
    law.bounds = ((0, 0.05),)
    assert not is_own(law)
    model = law.fit(DATA["failures"]["x"])
    assert model.params[0] == pytest.approx(0.05, rel=1e-4)
    assert model.maximum != "verified" and model.maximum_exists is None


def test_a_family_made_with_more_parameters_is_ours():
    three = type(sp.Hypoexponential)("Hypoexponential", 3)
    assert is_own(three)
    three.bounds = ((0, 1),) * 3
    assert not is_own(three)
    assert is_own(sp.recurrent.SplineNHPP(knots=4))


def test_a_process_made_of_a_changed_one_is_not_ours():
    assert is_own(ChangePoint(CrowAMSAA))
    changed = type("Changed", (PowerLaw,), {"cif": lambda self, x, *p: x})()
    assert not is_own(ChangePoint(changed))
    assert is_own(ChangePoint(_same_law(CrowAMSAA)()))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("called", ["Weibull", "Mine"])
def test_a_changed_law_with_covariates_is_searched_as_it_is(called):
    # Under the name of ours it was fitted, under another refused
    law = type(on_a_background("Weibull"))(called)
    assert not is_own(law)
    rng = onp.random.default_rng([2360, 1])
    z = rng.normal(size=80)
    x = 8 * rng.weibull(1.8, 80) * onp.exp(-0.4 * z)
    c = (rng.random(80) < 0.2).astype(int)
    model = sp.Distributional(law).fit(x, z[:, None], c=c)

    def neg_ll(q):
        a, b = onp.exp(q[0] + q[1] * z), onp.exp(q[2] + q[3] * z)
        h = b / a * (x / a) ** (b - 1) + BACKGROUND
        H = (x / a) ** b + BACKGROUND * x
        return -onp.sum((c == 0) * onp.log(h) - H)

    options = dict(maxiter=20000, maxfev=20000, xatol=1e-8, fatol=1e-10)
    best = optimize.minimize(
        neg_ll, [2, 0, 0.5, 0], method="Nelder-Mead", options=options
    )
    assert model.neg_ll() == pytest.approx(best.fun, abs=1e-6)
    # (SurPyval's sign: a positive one on the scale is a shorter life)
    assert model.params[2] == pytest.approx(-best.x[1], abs=1e-4)
    assert model.maximum == "not proven" and model.maximum_exists is None


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "build", [sp.MixtureCure, sp.PromotionTimeCure, sp.ZeroInflated]
)
def test_a_model_made_of_our_law_takes_no_changed_one(build):
    ours, same = build(sp.Weibull), build(_same_law(sp.Weibull)("Life"))
    assert repr(same) == repr(ours)
    # One changed after it was made still has the name: the plain Weibull
    # was fitted in its place
    later = copy.copy(sp.Weibull)
    later.Hf = lambda x, *p: sp.Weibull.Hf(x, *p) * 1.5
    for law in (later, on_a_background("Weibull")):
        with pytest.raises(ValueError, match="not available with a"):
            build(law)
    with pytest.raises(ValueError, match=r"a Weibull \(changed\)"):
        build(later)
    assert repr(build(sp.Galton)).startswith("Galton")


def _as_a_method(function):
    return lambda self, x, *p: function(x, *p)


def _changed_later(hazards):
    """SurPyval's Weibull with other functions put on it, and its name; and a
    class of the user's with the same ones."""
    Hf, hf = hazards
    law: dict = {
        "Hf": Hf,
        "hf": hf,
        "sf": lambda x, *p: np.exp(-Hf(x, *p)),
        "ff": lambda x, *p: -np.expm1(-Hf(x, *p)),
        "df": lambda x, *p: hf(x, *p) * np.exp(-Hf(x, *p)),
        "log_sf": lambda x, *p: -Hf(x, *p),
        "log_ff": lambda x, *p: np.log(-np.expm1(-Hf(x, *p))),
        "log_df": lambda x, *p: np.log(hf(x, *p)) - Hf(x, *p),
        "log_hf": lambda x, *p: np.log(hf(x, *p)),
    }
    later = copy.copy(sp.Weibull)
    for name, function in law.items():
        setattr(later, name, function)
    own = {k: _as_a_method(f) for k, f in law.items()}
    return later, type("Mine", (Weibull,), own)("Mine")


def test_the_names_of_a_law_changed_after_it_was_made():
    changed = _changed_later((sp.Weibull.Hf, sp.Weibull.hf))[0]
    for name in ("Weibull", "Normal", "Galton"):
        later = copy.copy(getattr(sp, name))
        ours = canonical_name(later)
        later.Hf = lambda x, *p: x
        assert canonical_name(later) == f"{name} (changed)"
        assert family_name(later) == ours
    assert canonical_name(sp.Discretize(changed)) == (
        "Discretize(Weibull (changed))"
    )
    # (its functions are used, not the family's)
    assert sp.PromotionTime(changed).k == 3
    # one with another range has the functions that are known by the name
    narrow = copy.copy(sp.Weibull)
    narrow.bounds = ((0, 5), (0, None))
    assert canonical_name(narrow) == "Weibull" and not is_own(narrow)


@pytest.mark.filterwarnings("ignore")
def test_no_proof_refuses_a_changed_law_with_covariates():
    # The hazard rises with the scale, too: the covariate that separates the
    # failures has a best coefficient all the same
    laws = _changed_later(
        (
            lambda x, a, b: (x / a) ** b + x * (a / 60) ** 2 / 60,
            lambda x, a, b: b / a * (x / a) ** (b - 1) + (a / 60) ** 2 / 60,
        )
    )
    rng = onp.random.default_rng([9600, 1])
    z = onp.r_[onp.zeros(12), onp.ones(8)]
    x = onp.r_[8 * rng.weibull(2, 12), onp.full(8, 20.0)]
    data = dict(x=x, Z=z[:, None], c=z.astype(int))
    with pytest.raises(NoFiniteMaximumError):
        sp.Distributional(sp.Weibull).fit(**data, covariates={"alpha": [0]})

    def neg_ll(q):
        a, b = onp.exp(q[0] + q[1] * z), onp.exp(q[2])
        h = b / a * (x / a) ** (b - 1) + (a / 60) ** 2 / 60
        H = (x / a) ** b + x * (a / 60) ** 2 / 60
        return -onp.sum((z == 0) * onp.log(h) - H)

    options = dict(maxiter=9000, maxfev=9000, xatol=1e-9, fatol=1e-12)
    best = min(
        optimize.minimize(
            neg_ll, [2, slope, 0.5], method="Nelder-Mead", options=options
        ).fun
        for slope in (0, 1, 2, 3)
    )
    for law in laws:
        model = sp.Distributional(law).fit(**data, covariates={"alpha": [0]})
        assert model.neg_ll() == pytest.approx(best, abs=1e-3)
        assert model.maximum == "not proven"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_limit_is_said_of_a_changed_law_with_covariates(seed):
    # Its shape does nothing beyond 8, so it has no spike, and its
    # likelihood an upper limit
    def shape(b):
        return 8 * np.tanh(b / 8)

    laws = _changed_later(
        (
            lambda x, a, b: (x / a) ** shape(b),
            lambda x, a, b: shape(b) / a * (x / a) ** (shape(b) - 1),
        )
    )
    rng = onp.random.default_rng([9601, seed])
    Z = onp.r_[rng.normal(size=11) * 0.2, 3.0][:, None]
    x = 10 * rng.weibull(2, 12)
    ours = sp.Distributional(sp.Weibull).fit(x, Z)
    assert ours.maximum in ("local maximum", "no finite maximum")
    said = [sp.Distributional(law).fit(x, Z) for law in laws]
    assert said[0].params == pytest.approx(said[1].params)
    assert {model.maximum for model in said} <= {"not proven", "unverified"}
    assert said[0].maximum == said[1].maximum
