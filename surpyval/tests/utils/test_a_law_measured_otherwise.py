"""A law of the user's own is answered from its own functions (#2360).

Each law here is one of the package's with its parameters measured otherwise:
a scale half the size, a mean one lower, the other of two chances. Its right
answers are known from the family's: the same curve, the same likelihood and
the same bounds, at other parameters. Whatever is taken from the family that
is only true of the family's own parameters gives itself away.

And every method that a family adds for its own law has to be decided on
(:func:`test_every_method_of_a_family_is_decided_on`), so that none is taken
over unseen by a law that changes it.
"""

import copy
import re
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import parametric_fitter
from surpyval.univariate.parametric.discrete_fitter import (
    DiscreteParametricFitter,
)
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin
from surpyval.utils.aliases import is_own, own_name

FUNCTIONS = ("hf", "Hf", "sf", "ff", "df", "log_sf", "log_ff", "log_df")

CONTINUOUS = [
    *("Weibull", "Exponential", "Normal", "LogNormal", "Gamma", "Gumbel"),
    *("GumbelLEV", "Logistic", "LogLogistic", "Rayleigh", "Gompertz"),
    *("InverseGaussian", "BirnbaumSaunders"),
]
COUNTS = ["Poisson", "Geometric", "NegativeBinomial", "DiscreteWeibull"]

X = np.array([3.1, 4.4, 5.2, 6.0, 7.7, 8.1, 9.6, 11.0, 12.5, 14.2, 17.0, 21.0])
C = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1])
K = np.array([1, 1, 2, 2, 3, 3, 4, 5, 5, 7, 9, 12.0])

pytestmark = pytest.mark.filterwarnings("ignore")


def _measures(family):
    """For each parameter, the family's value from the twin's."""
    out = []
    for low, high in family.bounds:
        if low == 0 and high is None:
            out.append(lambda v: 2 * v)
        elif low == 0 and high == 1:
            out.append(lambda v: 1 - v)
        else:
            out.append(lambda v: v + 1)
    return out


def _as_the_family_s(family, params):
    return np.array([f(v) for f, v in zip(_measures(family), params)])


def twin(name, made="class"):
    """``name``'s family measured otherwise, as a class of the user's or by
    functions put on a copy."""
    family = getattr(sp, name)
    measures = _measures(family)

    def of(function):
        theirs = getattr(family, function)
        return lambda x, *p: theirs(x, *[f(v) for f, v in zip(measures, p)])

    if made == "object":
        law = copy.copy(family)
        for function in FUNCTIONS:
            setattr(law, function, of(function))
        return law
    methods = {
        function: (lambda f: lambda self, x, *p: f(x, *p))(of(function))
        for function in FUNCTIONS
    }
    kind = type("Twin", (type(family),), {**methods, "__module__": "mine"})
    return kind(f"Twin{name}")


def _same(ours, theirs, rtol=1e-3):
    np.testing.assert_allclose(theirs, ours, rtol=rtol, atol=1e-6)


@pytest.mark.parametrize("made", ["class", "object"])
@pytest.mark.parametrize("name", CONTINUOUS + COUNTS)
def test_the_fit_and_what_it_answers(name, made):
    family = getattr(sp, name)
    x = K if name in COUNTS else X
    ours, theirs = family.fit(x, c=C), twin(name, made).fit(x, c=C)
    _same(ours.neg_ll(), theirs.neg_ll(), 1e-7)
    _same(ours.params, _as_the_family_s(family, theirs.params))
    at = [2.0, 5.0, 9.0]
    for function in ("sf", "Hf", "hf", "df"):
        _same(getattr(ours, function)(at), getattr(theirs, function)(at))
    _same(ours.qf([0.1, 0.5, 0.9]), theirs.qf([0.1, 0.5, 0.9]))
    _same(ours.mean(), theirs.mean())
    _same(ours.moment(2), theirs.moment(2))
    _same(ours.cb(at), theirs.cb(at), 1e-2)
    _same(ours.mean_cb(), theirs.mean_cb(), 1e-2)
    # nothing that is proven of the family is said of it
    assert not is_own(theirs.dist) and not own_name(theirs.dist)
    assert theirs.maximum == "not proven"


@pytest.mark.parametrize("made", ["class", "object"])
@pytest.mark.parametrize(
    "name", ["Weibull", "Exponential", "Normal", "Gamma", "Logistic"]
)
def test_the_likelihood_ratio_bounds(name, made):
    family = getattr(sp, name)
    ours, theirs = family.fit(X, c=C), twin(name, made).fit(X, c=C)
    lr = {"method": "lr"}
    _same(ours.cb([5.0, 9.0], **lr), theirs.cb([5.0, 9.0], **lr), 1e-2)
    _same(ours.quantile_cb(0.3, **lr), theirs.quantile_cb(0.3, **lr), 1e-2)
    for i, parameter in enumerate(family.parameter_names):
        ends = theirs.param_cb(parameter, **lr)
        ends = np.sort(_measures(family)[i](np.asarray(ends)))
        _same(np.sort(ours.param_cb(parameter, **lr)), ends, 1e-2)


@pytest.mark.parametrize("made", ["class", "object"])
@pytest.mark.parametrize("name", ["Exponential", "Normal", "LogNormal"])
def test_no_answer_by_the_family_s_own_formula(name, made):
    family, law = getattr(sp, name), twin(name, made)
    model = law.fit(X)
    assert model.optimizer != "closed-form"
    parameter = family.parameter_names[0]
    for method in ("exact", "pivotal"):
        with pytest.raises(ValueError, match="method"):
            model.param_cb(parameter, method=method)
    with pytest.raises(ValueError, match="distribution of your own"):
        twin("Exponential", made).fit(X).param_cb("lambda", method="exact")


@pytest.mark.parametrize("made", ["class", "object"])
def test_the_posterior_is_of_its_own_law(made):
    """The conjugate posteriors: a Gamma for the rate of an Exponential, half
    of which the twin's is, and a Normal for the mean of a Normal, one
    lower."""
    prior = {"failure_rate": sp.Gamma.from_params([2.0, 10.0])}
    ours = sp.Exponential.fit_bayes(X, c=C, priors=prior)
    prior = {"failure_rate": sp.Gamma.from_params([2.0, 20.0])}
    theirs = twin("Exponential", made).fit_bayes(X, c=C, priors=prior)
    _same(ours.sf([5.0, 9.0]), theirs.sf([5.0, 9.0]))
    held = {"fixed": {"sigma": 5.0}}
    prior = {"mu": sp.Normal.from_params([10.0, 5.0])}
    ours = sp.Normal.fit_bayes(X, priors=prior, **held)
    prior = {"mu": sp.Normal.from_params([9.0, 5.0])}
    law = twin("Normal", made)
    # (its sigma is measured as half)
    theirs = law.fit_bayes(X, priors=prior, fixed={"sigma": 2.5})
    _same(ours.sf([5.0, 9.0]), theirs.sf([5.0, 9.0]))


@pytest.mark.parametrize("made", ["class", "object"])
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_a_regression_on_it(kind, made):
    Z = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0.0])[:, None]
    fitter = getattr(sp, kind)
    ours = fitter(sp.Weibull).fit(X, Z=Z, c=C)
    theirs = fitter(twin("Weibull", made)).fit(X, Z=Z, c=C)
    _same(ours.params[-1], theirs.params[-1])
    at = ([5.0, 9.0], [[1.0], [0.0]])
    _same(ours.sf(*at), theirs.sf(*at))
    _same(ours.cb(*at), theirs.cb(*at), 1e-2)


def test_an_additive_hazard_of_a_copy_has_no_bound_that_was_not_checked():
    """It was taken for a Weibull by the name of its class: 0.012 to 0.862
    for the Weibull's 0.142 to 0.499."""
    Z = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0.0])[:, None]
    for made in ("class", "object"):
        model = sp.AH(twin("Weibull", made)).fit(X, Z=Z)
        with pytest.raises(ValueError, match="not been checked"):
            model.cb([5.0], [[0.0]], method="lr")


def test_the_quantiles_and_moments_of_counts():
    """Those of the family were given for them, with no word."""
    chances = [1e-9, 0.01, 0.3, 0.5, 0.77, 0.999, 1 - 1e-12]
    for name, params in {
        "Poisson": (8.5,),
        "Geometric": (0.13,),
        "NegativeBinomial": (3.0, 0.4),
        "BetaGeometric": (3.5, 8.0),
        "DiscreteWeibull": (0.9, 1.3),
    }.items():
        family, law = getattr(sp, name), twin(name)
        its = [
            (v / 2 if high is None else 1 - v)
            for v, (_, high) in zip(params, family.bounds)
        ]
        ours, theirs = family.qf(chances, *params), law.qf(chances, *its)
        assert np.array_equal(ours[1:], theirs[1:]), name
        for m in (1, 2, 3):
            # (the third of a BetaGeometric is by how its tail goes on)
            tol = 1e-4 if name == "BetaGeometric" else 1e-6
            _same(family.moment(m, *params), law.moment(m, *its), tol)
    law, a = twin("BetaGeometric"), 0.5
    assert law.mean(a / 2, 4.0) == np.inf
    _same(sp.BetaGeometric.mean(1.2, 8.0), law.mean(0.6, 4.0), 1e-3)


@pytest.mark.parametrize("made", ["class", "object"])
def test_a_uniform_of_ones_own_has_no_wald_bound(made):
    """Its parameters are the ends of its support, as the Uniform's."""
    law = copy.copy(sp.Uniform)
    if made == "object":
        law.Hf = lambda x, a, b: 1.0 * sp.Uniform.Hf(x, a, b)
        law.hf = lambda x, a, b: 1.0 * sp.Uniform.hf(x, a, b)
    else:

        class Mine(type(sp.Uniform)):
            def Hf(self, x, a, b):
                return 1.0 * super().Hf(x, a, b)

            def hf(self, x, a, b):
                return 1.0 * super().hf(x, a, b)

        law = Mine("Mine")
    model = law.fit(X)
    # (the density as it is made of Hf is not known at the last age itself)
    _same([X.min(), X.max()], model.params, 3e-3)
    with pytest.raises(ValueError, match="no Wald bound"):
        model.cb([9.0])


def test_what_is_known_of_the_family_is_still_told():
    """That the family's likelihood is higher in a limit is no proof for the
    law, and it says so."""
    ages = "2.4 3.1 3.3 4.9 5.8 7.0 8.2 9.9 11.6 12.0 14.9 15.2 18.8 19.8"
    x, c = np.array(ages.split(), dtype=float), np.zeros(14, int)
    c[[2, 5, 9, 11]] = 1, -1, -1, 1
    with pytest.warns(UserWarning, match="A local maximum"):
        sp.GeneralizedGamma.fit(x, c=c)
    with pytest.warns(UserWarning, match="With SurPyval's GeneralizedGamma"):
        twin("GeneralizedGamma").fit(x, c=c)


#: Parameters at which a family's functions are looked at
AT = {
    "Beta": (2.0, 3.0),
    "Beta4": (2.0, 3.0, 0.0, 1.0),
    "Uniform": (0.0, 1.0),
    "Binomial": (5, 0.4),
    "Geometric": (0.4,),
    "NegativeBinomial": (3.0, 0.4),
    "DiscreteWeibull": (0.6, 1.0),
}
#: Not made with a name alone, without a hazard, or of one number
APART = {
    *("Hypoexponential", "FixedEventProbability", "ExactEventTime"),
    "Bernoulli",
}


@pytest.mark.parametrize("written", ["Hf", "log_sf", "sf", "ff", "hf+Hf"])
def test_the_family_s_functions_can_be_built_on(written):
    """``super().Hf(x, *params)`` went round for ever in 20 of 26 families:
    the family works it out from ``log_sf``, which was made of it."""
    seen = 0
    for family in _families():
        law = next(v for v in vars(sp).values() if type(v) is family)
        if law.name in APART:
            continue
        if law.name == "Uniform" and "hf" not in written:
            # (it is not written for autograd, and says that it wants an hf)
            continue
        params = AT.get(law.name, (2.0, 0.6, 0.7, 0.5)[: law.k])
        x = np.array([0.4 if law.name in ("Beta", "Beta4", "Uniform") else 1])

        def of(function):
            def method(self, x, *p):
                return 1.0 * getattr(super(kind, self), function)(x, *p)

            return method

        methods = {name: of(name) for name in written.split("+")}
        kind = type("Mine", (family,), {**methods, "__module__": "mine"})
        mine = copy.copy(law)
        mine.__class__ = kind
        for function in ("Hf", "sf", "ff", "hf", "df", "log_df"):
            ours = getattr(law, function)(x, *params)
            np.testing.assert_allclose(
                getattr(mine, function)(x, *params), ours, rtol=1e-8
            )
        seen += 1
    assert seen > 20


class Renamed(type(sp.Normal)):  # type: ignore[misc]
    """Nothing of the law is changed."""

    __module__ = "mine"


def test_a_law_never_has_the_name_of_another_of_ours():
    # made of a copy
    law = copy.copy(sp.Exponential)
    law.__class__ = type(twin("Exponential"))
    assert law.name == "Exponential (changed)" and not is_own(law)
    law.__class__ = type(sp.Exponential)
    assert law.name == "Exponential" and is_own(law)
    # the same law under the name of another
    with pytest.warns(UserWarning, match="this one is a Normal"):
        law = Renamed("Gompertz")
    assert law.name == "Gompertz (a Normal)"
    assert own_name(law) == "Normal"
    assert Renamed("Normal").name == "Normal"


def test_a_custom_distribution_is_not_the_one_it_is_named_after():
    """Half the hazard of an Exponential, of that name: its conjugate
    posterior and its exact interval were the Exponential's."""
    law = sp.CustomDistribution(
        "Exponential",
        lambda x, rate: 0.5 * rate * x,
        ["failure_rate"],
        ((0, None),),
        (0, np.inf),
    )
    assert not own_name(law)
    with pytest.raises(ValueError, match="exact"):
        law.fit(X).param_cb("failure_rate", method="exact")
    prior = {"failure_rate": sp.Gamma.from_params([2.0, 10.0])}
    half = {"failure_rate": sp.Gamma.from_params([2.0, 20.0])}
    ours = sp.Exponential.fit_bayes(X, priors=half)
    theirs = law.fit_bayes(X, priors=prior)
    _same(ours.sf([5.0]), theirs.sf([5.0]))
    _same(ours.qf([0.3]), theirs.qf([0.3]))


#: What a family has for its own law that a law built on it keeps, and why
KEPT = {
    # a start, which is judged by the law's own likelihood
    "_parameter_initialiser",
    "_shifted_initialiser",
    "_initial_guess",
    "_alternative_base_starts",
    "_starts_by_data",
    "_starts_without_a_share",
    "_lfp_whole_start",
    "_searched_again",
    # how carefully it is searched for, and in which order it is counted
    "_can_be_level",
    "_counted_after",
    "_looks_for_both",
    # the scale that a Wald bound is taken on, which is right on any
    "_cb_link",
    # what its parameters and its support are
    "_param_docs",
    "_check_params",
    "_set_support",
    "_plot_x_bounds",
    "_on_counts",
    "_for_params",
    "_for_stages",
    "_draws_indicators",
    "_bound_label",
    # the way it is called
    "fit",
    "fit_from_df",
    "fit_from_surpyval_data",
    "_fit_from_surpyval_data",
    "from_params",
    "_check_method",
    # its probability plot, of which a fit by it says that it is the family's
    "mpp",
    "mpp_x_transform",
    "mpp_y_transform",
    "mpp_inv_y_transform",
    "unpack_rr",
    "_refuse_mpp_without_plot",
    # (``own_law`` writes this one)
    "_written_alone",
}


def _families():
    fitter = parametric_fitter.ParametricFitter
    return {type(law) for law in vars(sp).values() if isinstance(law, fitter)}


def _asked_by_others():
    """The names that code outside the families' own modules asks for."""
    package = Path(sp.__file__).parent
    asked = set()
    for path in package.rglob("*.py"):
        parts = path.relative_to(package).parts
        if "tests" in parts or "distributions" in parts:
            continue
        text = path.read_text(encoding="utf-8")
        asked |= set(re.findall(r"\b(?:dist|family|latency|law)\.(\w+)", text))
        asked |= set(
            re.findall(r"(?:get|has)attr\([^\"']*[\"'](\w+)[\"']", text)
        )
    return asked


def test_every_method_of_a_family_is_decided_on():
    """A method that a family defines and that others ask it for, or that
    takes the place of one of every law, is of its own law
    (``parametric_fitter._ASKED_FOR``, ``_FORMULAS`` and the rest), or is
    one of ``KEPT``. A new one that is in neither is taken over by a law of
    the user's own that it may be wrong of."""
    general = (
        parametric_fitter.ParametricFitter,
        OptimisedFitMixin,
        DiscreteParametricFitter,
    )
    decided = KEPT.union(
        parametric_fitter._LAW,
        parametric_fitter._FORMULAS,
        parametric_fitter._ASKED_FOR,
        parametric_fitter._FROM_THE_LAW,
        parametric_fitter._FROM_THE_LAW_OF_COUNTS,
    )
    asked, undecided = _asked_by_others(), set()
    for family in _families():
        for kind in family.__mro__:
            if any(kind in g.__mro__ for g in general):
                continue
            for name in vars(kind):
                if name.startswith("__") or name in decided:
                    continue
                if name in asked or any(hasattr(g, name) for g in general):
                    undecided.add(f"{kind.__name__}.{name}")
    assert not undecided, sorted(undecided)


@pytest.mark.parametrize("made", ["class", "object"])
def test_a_model_that_takes_some_families_takes_a_law_built_on_one(made):
    """An equivalent time scale, an ageing since a service and a life-stress
    model take a few families by name: a law of the user's own that is built
    on one has their parameters, and its own answer."""
    from surpyval.life_models import Power

    law = twin("Weibull", made)
    x = [10.0, 4, 7, 9, 12]
    stress = [20.0, 20, 30, 30, 40]
    services = [[4.0], [2, 4, 6, 8.0], [3.5], []]

    def fits(dist):
        return [
            sp.Equivalence(dist).fit(x, [3, 1, 2.5, 8, 1]),
            sp.ServiceAgeing(dist).fit([8.0, 10, 7, 12], services),
            sp.AcceleratedLife(dist, Power).fit(x, Z=stress),
        ]

    for ours, theirs in zip(fits(sp.Weibull), fits(law)):
        assert theirs.neg_ll() == pytest.approx(ours.neg_ll(), abs=1e-4)
        assert theirs.maximum != "verified"
    with pytest.raises(ValueError, match="support moves"):
        twin("Uniform", made).fit_bayes(x)
