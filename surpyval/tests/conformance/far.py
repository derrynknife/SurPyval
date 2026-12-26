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
moved alone, and all of them along three fixed directions, by 500,
1e3 and 1e6 either way. Each value must be a number, ``inf`` or ``nan``. A
likelihood of ``-inf`` (a log-likelihood of ``inf``) is a failure as well:
a search would take it for the best point there is.

``test_maximum.test_a_fit_says_what_it_reached`` makes the check, on the
fit it has made; ``test_far_parameters.py`` checks the lists here, and the
cases that test leaves out. A model with no search vector is listed in
:data:`NOT_REACHED` with why, by class or by case, and one that raises in
:data:`RAISES`, where it must go on raising until it is taken out.
"""

import warnings

import numpy as np

from surpyval.tests.conformance.registry import CASES

#: How far each step goes, in the search space (often a logarithm). An
#: exponential's square overflows from 354 and itself from 709 (#1940's
#: fault raised only between the two, which 500 lands in), and it rounds to
#: 0 below -745.
FAR = (500.0, 1e3, 1e6)

_NO_LIKELIHOOD = "not fitted by a likelihood: there is no search vector"
_POSTERIOR = (
    "a posterior: the likelihood in it is the maximum-likelihood model's, "
    "whose case is here. (The fit searches the posterior for its mode, "
    "which this does not check)"
)
_MASSES = (
    "a closed form or, for {}, a non-parametric maximum-likelihood "
    "estimate over masses on intervals, climbed by self-consistency or "
    "its like: test_maximum.SEARCHES has no function of them"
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
            "CoxAalenModel",
            "InstantlyOccurs",
            "MultiState",
            "NeverOccurs",
            "NonParametricCounting",
            "QuantileRegressionModel",
            "RankAFTModel",
            "RelativeSurvival",
            "TerminalMCF",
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
    "CompetingRisks": _MASSES.format("interval-censored times"),
    "NonParametric": _MASSES.format("Turnbull"),
    "BivariateTurnbullModel": (
        "a non-parametric maximum-likelihood estimate over masses on "
        "rectangles, a concave function with no far parameter: "
        "test_maximum checks its Karush-Kuhn-Tucker conditions"
    ),
    "DegradationModel": (
        "each unit's path is fitted by least squares, and the life "
        "distribution to the crossing times (a univariate fit)"
    ),
    **dict.fromkeys(
        (
            "PanelCountMCF",
            "PanelCountRegression",
            "CauseSpecificPanelCountMCF",
            "CauseSpecificPanelCountRegression",
        ),
        "a likelihood, or pseudo-likelihood, over a step mean function, "
        "climbed by self-consistency: test_maximum.SEARCHES has none",
    ),
    "InducedFailureDistribution": "computed from a DegradationModel",
    "CaseCohortModel": (
        "a pseudo-likelihood's estimating equation: no likelihood to call"
    ),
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
    "ParametricCompetingRisksRegression[interval]": (
        "its causes are fitted together on the intervals, and SEARCHES "
        "has the causes' separate fits"
    ),
}

#: Case -> what it raises.
RAISES: "dict[str, str]" = {}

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
        "NestedCaseControlModel",
        "RecurrentCoxModel",
        "SemiParametricRegressionModel",
    }
)


def class_of(case):
    return case.model_class.rpartition(".")[2]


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


def reached(case):
    """Whether ``case`` has a likelihood this evaluates."""
    return not {case.name, class_of(case)} & NOT_REACHED.keys()


def check_far(case, model, searches):
    """The property for ``model``, a fit of ``case`` whose likelihood
    ``searches`` rebuild (``test_maximum.SEARCHES``)."""
    assert searches, f"{case.name}: SEARCHES gives no search: list it"
    problems = far_problems(searches, type(model).__name__)
    if case.name in RAISES:
        assert problems, f"{case.name} no longer raises: take it out of RAISES"
        return
    assert (
        not problems
    ), f"{case.name}: {len(problems)} of its far points: " + "; ".join(
        problems[:5]
    )
