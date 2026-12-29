"""What is said of a frailty fit from a theorem is said only where the
likelihood is the theorem's: for each hypothesis a fit that breaks it, and the
claim is not made."""

import copy as copy_module
import pickle

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own
from surpyval.univariate.regression.frailty import _on_request
from surpyval.univariate.regression.frailty._variance_proof import (
    proven_name,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.theorems import is_read

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

RNG = np.random.default_rng(1)
G = np.repeat(np.arange(6), 4)
Z = RNG.normal(size=(24, 1))
X = np.round(10 * RNG.weibull(1.5, 24), 2) + 0.01
C = (X > 12).astype(int)
ROWS = {"x": X, "Z": Z, "c": C, "groups": G}
INSPECTED = {
    "x": np.column_stack([np.floor(X) + 1, np.floor(X) + 2]),
    "Z": Z,
    "groups": G,
}
#: Failures together at the end of every group: a Weibull has no best answer
TIED = {"x": [5, 5, 8, 8, 9], "c": [0, 0, 0, 0, 1], "groups": [0, 0, 1, 1, 2]}

#: A law that bears the name, and is not it
OTHER = sp.CustomDistribution(
    "Weibull",
    lambda x, a, b: anp.log1p((x / a) ** b),
    ["a", "b"],
    ((0, None), (0, None)),
    (0, np.inf),
)


def _causes(**more):
    e = [None if c else "ab"[k % 2] for k, c in enumerate(C)]
    return sp.CompetingRisksFrailty.fit(X, None, e, groups=G, **more)


def test_the_claims_are_made_of_the_theorems_own():
    page = _on_request.PAGE

    def read(named):
        return named if is_read(named) else ""

    model = sp.WeibullFrailty.fit(**ROWS)
    check = model.maximum_check()
    assert model.maximum == "verified"
    assert check.theorem == read(f"{page}: Theorems 9 and 10")
    assert check.exists_theorem == f"{page}: Theorem 3"
    check = sp.CoxFrailty.fit(**ROWS).maximum_check()
    assert check.theorem == read(f"{page}: Theorems 9, 11 and 12")
    assert check.exists_theorem == f"{page}: Theorem 11"
    for family, number in (("inverse_gaussian", 5), ("lognormal", 13)):
        ties = "efron" if family == "lognormal" else "breslow"
        model = sp.CoxFrailty.fit(**ROWS, family=family, tie_method=ties)
        assert model.maximum_exists is True
        assert model.maximum_check().theorem == f"{page}: Theorem {number}"
    model = sp.WeibullFrailty.fit(**INSPECTED)
    assert model.maximum_exists is True and model.maximum != "verified"
    check = model.maximum_check()
    assert check.exists_theorem == f"{page}: Theorem 17"
    assert check.theorem == read(f"{page}: Theorems 9a, 10, 15, 17 and 19a")
    with pytest.raises(NoFiniteMaximumError, match="last age"):
        sp.WeibullFrailty.fit(**TIED)


#: A fit for each hypothesis that it breaks
NOT_THE_THEOREMS = {
    "a penalty": lambda: sp.WeibullFrailty.fit(**ROWS, penalizer=0.5),
    "the variance given": lambda: sp.CoxFrailty.fit(**ROWS, theta=0.3),
    "the variances given": lambda: sp.CoxMixedEffects.fit(
        **ROWS, variance=[0.3]
    ),
    "strata": lambda: sp.CoxMixedEffects.fit(**ROWS, strata=np.arange(24) % 2),
    "late entry, Cox": lambda: sp.CoxMixedEffects.fit(**ROWS, tl=0.5 * X),
    "late entry by groups": lambda: sp.ExponentialFrailty.fit(
        **ROWS, tl=0.5 * X, entry_selects="groups"
    ),
    "late entry by units": lambda: sp.WeibullFrailty.fit(
        **ROWS, tl=0.5 * X, entry_selects="units"
    ),
    "units inspected, a penalty": lambda: sp.WeibullFrailty.fit(
        **INSPECTED, penalizer=0.5
    ),
    "units inspected, late entry": lambda: sp.WeibullFrailty.fit(
        **INSPECTED, tl=0.5, entry_selects="units"
    ),
    "units inspected, another baseline": lambda: sp.GammaFrailty.fit(
        **INSPECTED
    ),
    "another baseline": lambda: sp.LogNormalFrailty.fit(**ROWS),
    "another law of the same name": lambda: _frailty_of(OTHER).fit(**ROWS),
    "a cause of another law": lambda: _causes(
        distribution={"a": sp.Weibull, "b": sp.LogNormal}
    ),
    "late entry, two causes": lambda: _causes(
        tl=0.5 * X, entry_selects="groups"
    ),
}


def _frailty_of(dist, family="gamma"):
    from surpyval.univariate.regression.frailty.frailty_fitter import (
        FrailtyFitter,
    )

    return FrailtyFitter.create(dist, family)


@pytest.mark.parametrize("what", NOT_THE_THEOREMS)
def test_no_claim_is_made_of_another_likelihood(what):
    model = NOT_THE_THEOREMS[what]()
    assert model.maximum != "verified"
    assert model.maximum_exists is None
    check = model.maximum_check()
    assert check.status == "not known" and check.why
    assert not check.theorem


@pytest.mark.parametrize(
    "fit",
    [
        lambda: _frailty_of(OTHER).fit(**TIED),
        lambda: sp.WeibullFrailty.fit(
            **TIED, tl=[1, 2, 1, 2, 1], entry_selects="groups"
        ),
        lambda: sp.ExponentialFrailty.fit(**TIED),
    ],
    ids=["another law", "late entry", "no shape"],
)
def test_only_what_is_shown_to_have_none_is_refused(fit):
    assert fit().maximum_exists is not False


@pytest.mark.parametrize(
    "fitter", [sp.WeibullFrailty, sp.CoxFrailty, sp.CoxMixedEffects]
)
def test_weights_that_are_not_counts_are_not_taken(fitter):
    """The theorems count units whole, and so do the fits."""
    with pytest.raises(ValueError, match="integer"):
        fitter.fit(**ROWS, n=np.full(24, 0.5))


def test_a_pickled_model_says_the_same():
    """Its baseline is a copy, and mixed effects are without their engine."""
    fits = (
        sp.WeibullFrailty.fit(**ROWS),
        sp.ExponentialFrailty.fit(**ROWS),
        _causes(),
        sp.CoxFrailty.fit(**ROWS),
        sp.CoxMixedEffects.fit(**ROWS),
    )
    for model in fits:
        copy = pickle.loads(pickle.dumps(model))
        assert model.maximum_exists is True
        assert copy.maximum_exists is True
        assert copy.maximum_check() == model.maximum_check()
    # a law of the user's own is not known by its name, or by its class
    assert proven_name(copy_of := pickle.loads(pickle.dumps(sp.Weibull)))
    assert copy_of is not sp.Weibull
    assert not proven_name(OTHER)
    assert not proven_name(a_law_of_ones_own(sp.Weibull, "Weibull"))
    # nor is a copy with another hazard put on it
    changed = copy_module.copy(sp.Weibull)
    assert proven_name(changed) == "Weibull"
    changed.hf = lambda x, *params: sp.Weibull.hf(x, *params) + (x > 6)
    assert not proven_name(changed)
