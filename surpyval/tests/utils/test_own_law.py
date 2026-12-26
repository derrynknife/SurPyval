"""A subclass that changes a family's law is fitted as the law it is (#2360).

What a family worked out for its own law (an estimate in closed form, exact
bounds, which data have no best fit) was handed down to it: an Exponential
on a known background hazard was fitted as a plain Exponential, "verified".
Each reference here is a separate maximisation of the law written out in
numpy and scipy, or its own closed form."""

import importlib
import inspect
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
from surpyval.univariate.parametric import parametric_fitter
from surpyval.utils import own_law

BACKGROUND = 0.05
X = [2.0, 4.0, 5.0, 7.0, 9.0, 13.0]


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


def test_a_plot_or_moments_of_the_parent_are_said_to_be_so():
    law = on_a_background("Exponential")
    with pytest.warns(UserWarning, match="takes over its probability plot"):
        law.fit(X, how="MPP")
    with pytest.warns(UserWarning, match="takes over its moments"):
        law.fit(X, how="MOM")

    class WithMoments(type(law)):
        def moment(self, n, failure_rate):
            return sp.Exponential.moment(n, failure_rate + BACKGROUND)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WithMoments("WithMoments").fit(X, how="MOM")
        assert model.params[0] == pytest.approx(0.1, rel=1e-4)
        # A start read off the parent's plot is no fit by it
        on_a_background("Normal").fit(X)
        on_a_background("Weibull").fit(X)
        sp.Exponential.fit(X, how="MPP")
        sp.Exponential.fit(X, how="MOM")


# -- the counting processes --------------------------------------------------

T = [3.0, 9.0, 20.0, 35.0, 56.0, 60.0]
C = [0, 0, 0, 0, 0, 1]
GROWTH = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
GROWTH_C = [0] * 10 + [1]
ConstantRate: Any = type(HPP)
PowerLaw: Any = type(CrowAMSAA)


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
