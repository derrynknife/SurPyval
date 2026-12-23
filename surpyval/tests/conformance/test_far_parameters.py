"""Far from the fit, a likelihood gives a value or ``inf``: it never
raises (#1993).

A likelihood-ratio search, a profile walk and a refit all evaluate a
model's likelihood at parameters far from its estimate. One that raises
there takes the bound down with it: a misclassification logit past 354
overflowed in ``params`` and in the likelihood, so ``param_cb`` raised in
place of giving a bound, refusing or warning (#1940).

Each registered model's negative log-likelihood is evaluated in the space
its fit searches, from the search vector to the natural parameters to the
value, as ``test_maximum.SEARCHES`` rebuilds it: with each coordinate
moved alone, and all of them along three fixed directions, by 1e2, 1e3
and 1e6 either way. Each value must be a number, ``inf`` or ``nan``. A
likelihood of ``-inf`` (a log-likelihood of ``inf``) is a failure as well:
a search would take it for the best point there is.

A model with no search vector is listed in :data:`NOT_REACHED` with why,
by class or by case, and one that raises in :data:`RAISES`, a strict
expected failure.
"""

import math
import warnings

import numpy as np
import pytest

from surpyval.tests.conformance.registry import CASES, fitted
from surpyval.tests.conformance.test_maximum import SEARCHES, Search

#: How far each step goes, in the search space (often a logarithm).
FAR = (1e2, 1e3, 1e6)

_NO_LIKELIHOOD = "not fitted by a likelihood: there is no search vector"
_POSTERIOR = (
    "a posterior on a grid, or its Laplace approximation, about its mode: "
    "no fit searches it (the likelihood is its maximum-likelihood "
    "model's, whose case is here)"
)
_TREE = "a tree is grown by splitting, not by a search over parameters"

#: Model classes, and cases, whose likelihood this does not reach, and why.
NOT_REACHED = {
    **dict.fromkeys(
        (
            "AalenAdditiveModel",
            "AdditiveHazardsModel",
            "BivariateNonParametric",
            "BuckleyJamesModel",
            "CauseSpecificMCF",
            "CompetingRisks",
            "CoxAalenModel",
            "InstantlyOccurs",
            "MultiState",
            "NeverOccurs",
            "NonParametric",
            "NonParametricCounting",
            "QuantileRegressionModel",
            "RankAFTModel",
            "RelativeSurvival",
        ),
        _NO_LIKELIHOOD,
    ),
    **dict.fromkeys(
        ("RandomSurvivalForest", "SurvivalTree"),
        _TREE,
    ),
    **dict.fromkeys(
        sorted(
            {
                name
                for case in CASES
                if (name := case.model_class.rpartition(".")[2]).startswith(
                    "Bayesian"
                )
            }
        ),
        _POSTERIOR,
    ),
    "DegradationModel": (
        "each unit's path is fitted by least squares, and the life "
        "distribution to the crossing times (a univariate fit)"
    ),
    **dict.fromkeys(
        ("PanelCountMCF", "PanelCountRegression"),
        "a likelihood, or pseudo-likelihood, over a step mean function, "
        "climbed by self-consistency: test_maximum.SEARCHES has none",
    ),
    "InducedFailureDistribution": "computed from a DegradationModel",
    "LandmarkCox": "Cox fits of landmark data (a CoxPH case is here)",
    "JelinskiMorandaModel": (
        "a whole number of faults, found exactly: no search vector"
    ),
    "CoxPH[right-truncated]": "fitted with no coefficient to move",
    "FixedEventProbability": (
        "a proportion in closed form, with no density for a likelihood"
    ),
    "ParametricCompetingRisks[interval]": (
        "its causes are fitted together on the intervals, and SEARCHES "
        "has the causes' separate fits"
    ),
}

#: Case -> what it raises: a strict xfail each.
RAISES = {
    "Hypoexponential": (
        "ValueError where a stage's rate rounds to 0 (the search's log "
        "rate below -745): the density checks its rates and raises"
    ),
    **dict.fromkeys(
        ("VineCopula[D=3]", "VineCopula[D=3,censored]"),
        "ZeroDivisionError where a Clayton edge's theta rounds to 0: "
        "neg_ll takes 1 / theta at 0, which its bounds allow",
    ),
}

#: Searches that take a ``ValueError`` for a point outside the model, as
#: their fits do (``multistate/_joint.py``, ``fit_joint``): a transition's
#: ``with_params`` refuses a rate that has rounded to 0 or infinity.
REFUSES_OUTSIDE = frozenset(
    {
        "ParametricMultiState",
        "ParametricMultiStateRegression",
        "ParametricPanelMultiState",
        "ParametricPanelMultiStateRegression",
    }
)

#: Cox partial likelihoods, whose search is held to its score and
#: information, not to its value: those are evaluated here, from the same
#: risk-set sums.
SCORES = frozenset(
    {
        "CauseSpecificAndersenGill",
        "CompetingRisksProportionalHazards",
        "MultiStateProportionalHazards",
        "RecurrentCoxModel",
        "SemiParametricRegressionModel",
    }
)

#: The cases whose points take seconds: a likelihood that profiles a
#: baseline out, or integrates over random effects, at each.
SLOW = frozenset(
    {
        "CoxPH[interval]",
        "CoxPH[interval, causes]",
        "WeibullJointPH[weight]",
        "WeibullJointPH[markers+causes]",
    }
)


def _class(case):
    return case.model_class.rpartition(".")[2]


def _params():
    out = []
    for case in CASES:
        if case.name in NOT_REACHED or _class(case) in NOT_REACHED:
            continue
        marks = []
        if case.is_slow("maximum") or case.name in SLOW:
            marks.append(pytest.mark.slow)
        if case.name in RAISES:
            marks.append(
                pytest.mark.xfail(strict=True, reason=RAISES[case.name])
            )
        out.append(pytest.param(case, id=case.name, marks=marks))
    return out


def _steps(size):
    """Each coordinate alone, either way, then three directions of all of
    them (drawn once, from a fixed seed), each at every distance."""
    directions = [s * e for e in np.eye(size) for s in (1.0, -1.0)]
    drawn = np.random.default_rng(1993).normal(size=(3, size))
    directions += [v / np.abs(v).max() for v in drawn]
    return [far * v for v in directions for far in FAR]


def _functions(search, name):
    """What is evaluated at each point: the likelihood, or a Cox partial
    likelihood's score and information."""
    if name in SCORES and search.jac is not None:
        return {"score": search.jac, "information": search.hess}
    return {"likelihood": search.fun}


def far_problems(searches, name=""):
    """What is wrong with the ``searches`` of a model of class ``name``
    far from their points: one sentence a point."""
    problems = []
    for search in searches:
        x = np.asarray(search.x, dtype=float)
        for step in _steps(x.size):
            for what, function in _functions(search, name).items():
                at = f"{what} at {np.round(x + step, 3).tolist()}"
                try:
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        value = np.asarray(function(x + step), dtype=float)
                except Exception as error:
                    if name in REFUSES_OUTSIDE and type(error) is ValueError:
                        continue
                    problems.append(f"{at}: {type(error).__name__}: {error}")
                else:
                    if what == "likelihood" and np.any(value == -np.inf):
                        problems.append(f"{at}: -inf")
    return problems


@pytest.mark.parametrize("case", _params())
def test_a_likelihood_never_raises_far_from_the_fit(case):
    model = fitted(case)
    name = type(model).__name__
    searches = SEARCHES[name](model, case.data())
    assert searches, f"{case.name}: SEARCHES gives no search: list it"
    problems = far_problems(searches, name)
    assert (
        not problems
    ), f"{case.name}: {len(problems)} of its far points: " + "; ".join(
        problems[:5]
    )


def test_every_model_is_reached_or_listed():
    classes = {_class(case) for case in CASES}
    names = {case.name for case in CASES}
    neither = classes - set(SEARCHES) - set(NOT_REACHED)
    assert not neither, (
        f"{sorted(neither)}: give them their likelihood in "
        "test_maximum.SEARCHES, or list them in NOT_REACHED with why"
    )
    for listed in (NOT_REACHED, RAISES, SLOW):
        gone = set(listed) - names - classes
        assert not gone, f"no longer registered: {sorted(gone)}"


def test_the_check_fails_a_likelihood_that_raises_or_is_minus_inf():
    def overflows(x):
        return math.exp(x[0]) + x[1] ** 2

    def runs_away(x):
        return -np.exp(x[0]) + x[1] ** 2

    def sound(x):
        return np.exp(x[0]) + x[1] ** 2

    at = np.zeros(2)
    raised = far_problems([Search(overflows, at, 1.0)])
    assert raised and all("OverflowError" in p for p in raised)
    away = far_problems([Search(runs_away, at, 1.0)])
    assert away and all(p.endswith("-inf") for p in away)
    assert far_problems([Search(sound, at, 1.0)]) == []
