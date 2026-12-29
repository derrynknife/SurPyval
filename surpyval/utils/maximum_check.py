"""Whether what a fit optimises has a best value at all, and the slower
proof that the fit is at it.

``model.maximum`` says what a fit reached, and ``model.maximum_gap`` how
far it can be from the best, where that is worked out at every fit. This module
adds the two answers that go with them:

- ``model.maximum_exists``: ``True`` where it is shown that some parameter
  values are the best, whether or not the fit is at them; ``False`` where it
  is shown that none are; ``None`` where neither is known.
- ``model.maximum_check()``: a proof that is too slow for every fit, and
  what it found in plain words (:class:`MaximumCheck`).

**To add a proof**, write a function of the fitted model and add a line to
:data:`PROOFS`. Nothing else is needed: the two methods, saving, loading
and the conformance suite read the table.

A function for ``exists`` is quick, as it runs when ``maximum_exists`` is
read or the model is saved. It returns ``True``, ``(False, reason)``, or
``None`` where it does not know: for every model and data that its argument
does not cover, a ``fixed`` parameter and an option (an offset, zeros, a
limited share) included. ``True`` may be ``(True, reason)``, and ``None``
``(None, reason)``. It is asked of the data that the model keeps, never of
a search, and it changes nothing on the model.

A function for ``check`` may take its time. It returns a
:class:`MaximumCheck`, made by one of :meth:`MaximumCheck.proven`,
:meth:`~MaximumCheck.peak`, :meth:`~MaximumCheck.exists`,
:meth:`~MaximumCheck.beaten`, :meth:`~MaximumCheck.none` and
:meth:`~MaximumCheck.not_known`; of estimating equations, which have no best
value, :meth:`~MaximumCheck.root` or :meth:`~MaximumCheck.not_a_root` in place
of the first. It is asked where there is shown to be no best value too, as the
fit can still be shown to be at a peak. Its work is
limited by a count, never by a clock, so that it says the same on any
computer.

An answer names the written theorem that it rests on, if there is one:
``dataclasses.replace(answer, theorem="proofs/gamma: Theorem 3")``. It is of
all that the answer says, its ``maximum_exists`` included: give ``exists=None``
where the theorem does not say that there is a best value. A function for
``exists`` names its own as a third value, ``(True, reason, theorem)``. The
words of an answer say *proven* only where a theorem is named and somebody
has read its proof (``utils.theorems.READ``), and *argued* where none is named.

A proof is of one likelihood. A user can fit another under the same name: with
a penalty, a value held fixed, or a link or a distribution of their own. A line
of the table is asked of such a fit only where its ``allows`` names the option
(:data:`OPTIONS`). What else the proof takes for granted (windows, weights, an
offset) its function has to ask for itself.

Both are asked only of a model fitted by one of the entry's ``measures``: a
proof about the likelihood says nothing of a fit by spacings.

A fit by another measure than a likelihood keeps ``maximum`` at ``"not
applicable"``, but for one by spacings that is proven when it is made
(``"verified"``). The measure is that of the method, whatever ``maximum``
says. One of any measure that is proven when it is made can set
``model._proof``, a :class:`MaximumCheck`, which both answers read and which is
saved with the model.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, replace
from importlib import import_module
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

from surpyval.utils.aliases import is_own
from surpyval.utils.errors import NotAvailable
from surpyval.utils.no_maximum import STOPPED_SHORT
from surpyval.utils.theorems import is_by_lean, is_quoting

#: What a fit can optimise, or solve, with the words for it.
MEASURES = {
    "likelihood": "log-likelihood",
    "partial likelihood": "log partial likelihood",
    "MPS": "log product of spacings",
    "MSE": "sum of squared errors",
    "MPP": "least-squares line of the probability plot",
    "MOM": "distance between the moments",
    "estimating equations": "solution of the estimating equations",
}


class ProofEntry(NamedTuple):
    """One line of :data:`PROOFS`. A function is named by its path,
    ``"package.module:function"``, and imported when it is first asked."""

    #: The class of the fitted model, by name; its subclasses count too.
    model: str
    #: The quick answer to "is there a best value?", or ``None``.
    exists: "str | None" = None
    #: The slower proof that the fit is at it, or ``None``.
    check: "str | None" = None
    #: The measures (:data:`MEASURES`) that the argument is about.
    measures: tuple[str, ...] = ("likelihood",)
    #: Which written theorem says that a fit proven as it is made (``maximum``
    #: ``"verified"``) is the best: a function of the model that returns
    #: ``"page: Theorem 5"``, or ``""``; or ``None``. (That there is a best
    #: one at all is for the third value of ``exists``.)
    theorem: "str | None" = None
    #: The options (:data:`OPTIONS`) that the functions know of: they answer
    #: for a fit with one, if only that nothing is known.
    allows: tuple[str, ...] = ()


#: What makes a fit's likelihood another than the model's own, in words
OPTIONS = {
    "penalty": "a penalty",
    "fixed": "a parameter held at a value",
    "link": "a covariate link of the user's own",
    "distribution": "a distribution of the user's own",
    "bounds": "bounds of the user's own on its coefficients",
}

_HERE = "surpyval.utils.maximum_check"
_ANY = tuple(MEASURES)

# The proofs, by the class of the model, in a group for each kind of model:
# add a line to the end of its group. Several lines may name one class: they
# are asked in this order, and the first that knows answers.

# -- one sample (likelihood)
_ONE_SAMPLE: tuple[ProofEntry, ...] = (
    ProofEntry(
        "Parametric",
        exists="surpyval.univariate.parametric._existence:one_sample_exists",
        check="surpyval.univariate.parametric._family_checks:one_sample_check",
        theorem="surpyval.univariate.parametric._existence:theorem_of_fit",
        allows=("fixed",),
    ),
    ProofEntry(
        "Parametric",
        check="surpyval.univariate.parametric._existence:curve_check",
    ),
    ProofEntry(
        "Parametric",
        check="surpyval.univariate.parametric._negative_binomial_windows:"
        "check",
    ),
    ProofEntry(
        "Parametric",
        exists="surpyval.univariate.parametric.fitters.windowed_check"
        ":exists_in_windows",
        check="surpyval.univariate.parametric.fitters.windowed_check"
        ":check_in_windows",
    ),
    ProofEntry(
        "MixtureModel",
        exists="surpyval.univariate.parametric._existence:mixture_exists",
        theorem="surpyval.univariate.parametric._existence:"
        "theorem_of_mixture",
    ),
    ProofEntry(
        "Parametric",
        check="surpyval.univariate.parametric.fitters.offset_verdict:"
        "check_offset",
        allows=("fixed",),
    ),
    ProofEntry(
        "MixtureModel",
        check="surpyval.univariate.parametric._mixture_peak:check_mixture",
    ),
    ProofEntry(
        "Parametric",
        exists="surpyval.univariate.parametric._maximum_on_request:"
        "beta4_exists",
        check="surpyval.univariate.parametric._maximum_on_request:"
        "one_sample_check",
    ),
)

# -- regression, parametric and semi-parametric
_REGRESSION: tuple[ProofEntry, ...] = (
    # (a family's own proof before the general covers)
    ProofEntry(
        "ParametricRegressionModel",
        exists="surpyval.univariate.regression.additive_hazards._exists"
        ":exists",
        check="surpyval.univariate.regression.additive_hazards._peak"
        ":maximum_check",
        theorem="surpyval.univariate.regression.additive_hazards._exists"
        ":theorem_of_fit",
        allows=("fixed",),
    ),
    ProofEntry(
        "ParametricRegressionModel",
        exists="surpyval.univariate.regression.accelerated_life._linear_life"
        ":maximum_exists",
        allows=("fixed",),
    ),
    ProofEntry(
        "DistributionalRegressionModel",
        exists="surpyval.univariate.regression.distributional._spread_lines"
        ":maximum_exists",
        check="surpyval.univariate.regression.distributional._spread_lines"
        ":maximum_check",
        theorem="surpyval.univariate.regression.distributional._spread_lines"
        ":theorem_of_fit",
        allows=("fixed",),
    ),
    ProofEntry(
        "ExcessHazard",
        exists="surpyval.univariate.relative._excess_proof:maximum_exists",
        check="surpyval.univariate.relative._excess_proof:maximum_check",
    ),
    ProofEntry(
        "ParametricRegressionModel",
        exists="surpyval.univariate.regression._covered:baseline_exists",
        check="surpyval.univariate.regression._covered:check_maximum",
        theorem="surpyval.univariate.regression._covered:theorem_of_fit",
        allows=("fixed",),
    ),
    ProofEntry(
        "EquivalenceModel",
        exists="surpyval.univariate._equivalence_proof:model_exists",
        check="surpyval.univariate._equivalence_proof:model_check",
        theorem="surpyval.univariate._equivalence_proof:theorem_of_fit",
        allows=("distribution",),
    ),
    ProofEntry(
        "ServiceAgeingModel",
        exists="surpyval.univariate._service_proof:model_exists",
        check="surpyval.univariate._service_proof:model_check",
        theorem="surpyval.univariate._service_proof:theorem_of_fit",
        allows=("fixed", "distribution"),
    ),
    ProofEntry(
        "IntervalCoxPHModel",
        exists="surpyval.univariate.regression._baseline_exists:"
        "interval_cox_exists",
        check="surpyval.univariate.regression.proportional_hazards."
        "_profile_cover:maximum_check",
        theorem="surpyval.univariate.regression._baseline_exists:"
        "theorem_of_fit",
    ),
    ProofEntry(
        "CoxNPMLEModel",
        exists="surpyval.univariate.regression._baseline_exists:cox_exists",
        check="surpyval.univariate.regression.proportional_hazards."
        "_profile_cover:maximum_check",
        theorem="surpyval.univariate.regression._baseline_exists:"
        "theorem_of_fit",
    ),
    ProofEntry(
        "ProportionalOddsModel",
        exists="surpyval.univariate.regression._baseline_exists:odds_exists",
        theorem="surpyval.univariate.regression._baseline_exists:"
        "theorem_of_fit",
    ),
    ProofEntry(
        "ParametricRegressionModel",
        exists="surpyval.univariate.regression._covering:exists",
        check="surpyval.univariate.regression._covering:check",
    ),
)

# -- frailty, of lives and of recurrent events
_RECORD = "surpyval.recurrent._frailty_record"
_SHARED = "surpyval.univariate.regression.frailty._on_request"
_FRAILTY: tuple[ProofEntry, ...] = (
    ProofEntry(
        "SharedFrailtyModel",
        exists=f"{_RECORD}:shared_exists",
        check=f"{_RECORD}:check_shared_fit",
        theorem=f"{_RECORD}:fit_theorem",
    ),
    ProofEntry(
        "CauseSpecificFrailty",
        exists=f"{_RECORD}:causes_exist",
        check=f"{_RECORD}:check_causes_fit",
        theorem=f"{_RECORD}:fit_theorem",
    ),
    ProofEntry(
        "RecurrentCoxFrailtyModel",
        exists=f"{_RECORD}:cox_exists",
        check=f"{_RECORD}:check_cox_fit",
        theorem=f"{_RECORD}:fit_theorem",
    ),
    ProofEntry("JointFrailtyModel", exists=f"{_RECORD}:joint_exists"),
    ProofEntry(
        "FrailtyModel",
        f"{_SHARED}:exists",
        f"{_SHARED}:check",
        theorem=f"{_SHARED}:theorem_of_fit",
    ),
    ProofEntry(
        "CoxFrailtyModel",
        f"{_SHARED}:exists",
        f"{_SHARED}:check",
        theorem=f"{_SHARED}:theorem_of_fit",
    ),
    ProofEntry(
        "CoxMixedEffectsModel",
        f"{_SHARED}:exists",
        f"{_SHARED}:check",
        ("partial likelihood",),
    ),
)

# -- non-parametric
_CURVES = "surpyval.univariate.nonparametric._existence"
_NON_PARAMETRIC: tuple[ProofEntry, ...] = (
    ProofEntry(
        "NonParametric",
        exists=f"{_CURVES}:curve_exists",
        check=f"{_CURVES}:curve_check",
        theorem=f"{_CURVES}:curve_theorem",
    ),
    ProofEntry(
        "CompetingRisks",
        exists=f"{_CURVES}:incidence_exists",
        theorem=f"{_CURVES}:incidence_theorem",
    ),
    ProofEntry(
        "MultiState",
        exists=f"{_CURVES}:states_exist",
        theorem=f"{_CURVES}:states_theorem",
    ),
    ProofEntry(
        "BivariateTurnbullModel",
        exists=f"{_CURVES}:pair_exists",
        theorem=f"{_CURVES}:pair_theorem",
    ),
    ProofEntry(
        "PanelCountMCF",
        exists=f"{_CURVES}:panel_mean_exists",
        theorem=f"{_CURVES}:panel_mean_theorem",
    ),
    ProofEntry(
        "PanelCountRegression",
        exists=f"{_CURVES}:panel_regression_exists",
        theorem=f"{_CURVES}:panel_regression_theorem",
    ),
    ProofEntry(
        "CauseSpecificPanelCountMCF",
        exists=f"{_HERE}:parts_exist",
        check=f"{_HERE}:check_parts",
        theorem=f"{_CURVES}:panel_mean_theorem",
    ),
    ProofEntry(
        "CauseSpecificPanelCountRegression",
        exists=f"{_HERE}:parts_exist",
        check=f"{_HERE}:check_parts",
        theorem=f"{_CURVES}:panel_regression_theorem",
    ),
)

# -- recurrent events
_RECURRENT: tuple[ProofEntry, ...] = (
    ProofEntry(
        "ParametricRecurrenceModel",
        exists="surpyval.recurrent._maximum_checks:intensity_exists",
        check="surpyval.recurrent._maximum_checks:intensity_check",
        theorem="surpyval.recurrent._maximum_checks:theorem_of_fit",
    ),
    ProofEntry(
        "ParametricRecurrenceModel",
        exists="surpyval.recurrent._maximum_checks:closest_exists",
        check="surpyval.recurrent._maximum_checks:closest_check",
        measures=("MSE",),
    ),
    ProofEntry(
        "LittlewoodVerrallModel",
        exists="surpyval.recurrent._maximum_checks:gaps_exist",
        check="surpyval.recurrent._maximum_checks:gaps_check",
        theorem="surpyval.recurrent._maximum_checks:theorem_of_gaps",
    ),
    ProofEntry(
        "DiscreteGrowthModel",
        exists="surpyval.recurrent._maximum_checks:stages_exist",
        check="surpyval.recurrent._maximum_checks:stages_check",
        theorem="surpyval.recurrent._maximum_checks:theorem_of_stages",
    ),
    ProofEntry(
        "RenewalModel",
        exists="surpyval.recurrent.renewal._maximum:exists",
        check="surpyval.recurrent.renewal._maximum:check",
        theorem="surpyval.recurrent.renewal._maximum:theorem_of_fit",
    ),
)

# -- competing risks and multi-state
_ANSWERS = "surpyval.multistate._answers"
_MULTI_STATE: tuple[ProofEntry, ...] = tuple(
    ProofEntry(
        name,
        exists=f"{_ANSWERS}:{exists}",
        check=f"{_ANSWERS}:{check}",
        theorem=f"{_ANSWERS}:theorem_of_fit",
    )
    for name, exists, check in (
        ("ParametricCompetingRisks", "causes_exist", "check_causes"),
        ("ParametricCompetingRisksRegression", "causes_exist", "check_causes"),
        ("PanelMultiState", "panel_exists", "check_states"),
        ("PanelMultiStateRegression", "panel_exists", "check_states"),
        ("ParametricMultiState", "spells_exist", "check_states"),
        ("ParametricMultiStateRegression", "spells_exist", "check_states"),
    )
)
_MULTI_STATE += (
    ProofEntry(
        "CompetingRisksFrailty",
        f"{_SHARED}:exists",
        f"{_SHARED}:check",
        theorem=f"{_SHARED}:theorem_of_fit",
    ),
)

# -- copulas and other multivariate models
_COPULAS: tuple[ProofEntry, ...] = tuple(
    ProofEntry(
        name,
        exists="surpyval.multivariate.parametric.copula._existence:exists",
        check=(
            "surpyval.multivariate.parametric.copula._on_request:maximum_check"
        ),
        theorem="surpyval.multivariate.parametric.copula._on_request:theorems",
    )
    for name in ("CopulaModel", "CopulaRegressionModel")
)

# -- degradation and joint models
_DEGRADATION_AND_JOINT: tuple[ProofEntry, ...] = (
    ProofEntry(
        "WienerProcessModel",
        exists="surpyval.degradation._maximum_answers:process_exists",
        check="surpyval.degradation._maximum_answers:process_check",
        theorem="surpyval.degradation._maximum_answers:process_theorem",
    ),
    ProofEntry(
        "GammaProcessModel",
        exists="surpyval.degradation._maximum_answers:process_exists",
        check="surpyval.degradation._maximum_answers:process_check",
        theorem="surpyval.degradation._maximum_answers:process_theorem",
    ),
    ProofEntry(
        "DestructiveDegradationModel",
        exists="surpyval.degradation._maximum_answers:destructive_exists",
        theorem="surpyval.degradation._maximum_answers:destructive_theorem",
    ),
    ProofEntry(
        "DegradationModel",
        exists="surpyval.degradation._maximum_answers:population_exists",
        # (the likelihood is that of the paths, and not of the life's law)
        allows=("distribution",),
    ),
    ProofEntry(
        "JointModel",
        exists="surpyval.univariate.joint._exists:exists",
    ),
)

# -- other measures: MPS, MSE, MPP, MOM, estimating equations
_ONE = "surpyval.univariate.parametric._other_measures"
_EQUATIONS = "surpyval.univariate.regression._measure_proof"
_OTHER_MEASURES: tuple[ProofEntry, ...] = (
    *(
        ProofEntry(
            "Parametric",
            f"{_ONE}:{name}_exist",
            f"{_ONE}:check_{name}",
            (how,),
            # (a parameter held is asked for by each)
            allows=("fixed",),
        )
        for how, name in (
            ("MPS", "spacings"),
            ("MSE", "squares"),
            ("MOM", "moments"),
        )
    ),
    *(
        ProofEntry(
            model,
            f"{_EQUATIONS}:{name}",
            f"{_EQUATIONS}:check_{name.rsplit('_', 1)[0]}",
            ("estimating equations",),
            # (of a penalised fit it says that nothing is known)
            allows=("penalty",) if model == "AdditiveHazardsModel" else (),
        )
        for model, name in (
            ("AdditiveHazardsModel", "additive_hazards_exists"),
            ("AalenAdditiveModel", "aalen_exists"),
            ("CoxAalenModel", "cox_aalen_exists"),
            ("RankAFTModel", "rank_aft_exists"),
            ("QuantileRegressionModel", "quantiles_exist"),
            ("BuckleyJamesModel", "buckley_james_exists"),
        )
    ),
)

# -- regressions by moments and by product of spacings
_BY_MOMENTS = "surpyval.univariate.regression._moment_proof"
_MOMENT_REGRESSIONS: tuple[ProofEntry, ...] = (
    ProofEntry(
        "ParametricRegressionModel",
        f"{_BY_MOMENTS}:moment_fit_exists",
        f"{_BY_MOMENTS}:check_moment_fit",
        ("MOM", "MPS"),
    ),
)

# -- models fitted a part at a time, each part with parameters of its own
_IN_PARTS: tuple[ProofEntry, ...] = tuple(
    # (each part is asked by itself)
    ProofEntry(
        name,
        f"{_HERE}:parts_exist",
        f"{_HERE}:check_parts",
        _ANY,
        allows=tuple(OPTIONS),
    )
    for name in (
        "CauseSpecificAndersenGill",
        "CauseSpecificNHPP",
        "CauseSpecificProportionalIntensity",
        "CompetingRisksProportionalHazards",
        "LandmarkCox",
        "MultiStateProportionalHazards",
        "ParametricCompetingRisks",
        "ParametricCompetingRisksRegression",
        "ParametricMultiState",
        "ParametricMultiStateRegression",
        "RecurrentCoxModel",
    )
)

#: Every proof, in the order asked.
PROOFS: tuple[ProofEntry, ...] = (
    *_ONE_SAMPLE,
    *_REGRESSION,
    *_FRAILTY,
    *_NON_PARAMETRIC,
    *_RECURRENT,
    *_MULTI_STATE,
    *_COPULAS,
    *_DEGRADATION_AND_JOINT,
    *_OTHER_MEASURES,
    *_MOMENT_REGRESSIONS,
    *_IN_PARTS,
)

#: What :attr:`MaximumCheck.status` can be, in words. Those of a claim are
#: followed by its grounds (:func:`_grounds`).
STATUSES = {
    "proven": "the fit is the best",
    "peak": "the fit is at a peak",
    "root": "the fit is at a root of the equations",
    "not a root": "the fit is not at a root of the equations",
    "exists": "there is a best answer",
    "beaten": "other parameter values are better than the fit's",
    "none": "there is no best answer",
    "not known": "not known",
}

#: In place of a theorem that cannot be looked up
_NO_DATA = "not known, as the model was saved without its data"
_NOT_SAID = "not known, as the saved model does not say how it was fitted"
#: (both were known when it was fitted)
_NOT_LOOKED_UP = (_NO_DATA, _NOT_SAID)


#: What some proofs rest on besides
QUOTED = "a quoted theorem not yet compared with its source"


def known_by(theorem: str, by_lean: bool) -> str:
    """How a claim is known that rests on ``theorem``: ``"proven"`` only
    where Lean has checked the whole of it (``by_lean``)."""
    if by_lean:
        return "proven"
    return "worked out" if theorem else "argued"


def _grounds(theorem: str, by_lean: bool, place: str = "") -> str:
    """The same in words, with the theorem where it is named here
    (``place``)."""
    if theorem == _NO_DATA:
        return "as was found when it was fitted"
    if theorem == _NOT_SAID:
        # (nor is it known whether there was one to name)
        return "though the saved model does not say how that is known"
    if theorem:
        checked = "checked" if by_lean else "not checked"
        said = [place] if place else []
        said = ", ".join([*said, f"{checked} by Lean"])
        words = f"{known_by(theorem, by_lean)} ({said})"
        return words + (f", given {QUOTED}" if is_quoting(theorem) else "")
    return "argued: the reasoning is not written out yet"


#: In place of the better parameters of an answer that was read back
_NOT_KEPT = "not kept with the saved model"

#: The answers that say of the fit itself what it is.
SETTLED = ("proven", "peak", "root")
#: Those that only estimating equations have, and those that they do not.
_ROOTS = ("root", "not a root")
_NO_ROOTS = ("proven", "peak", "beaten")


@dataclass(frozen=True, repr=False)
class MaximumCheck:
    """What ``model.maximum_check()`` found.

    Attributes
    ----------
    status : str
        - ``"proven"``: no parameter values are better than the fit's by
          more than ``gap``. (The name is older than the rule that only what
          Lean has checked is called proven: ``known_by`` says how it is
          known.) Where ``region`` says which values were
          compared (a regression by spacings), it is of those.
        - ``"peak"``: a peak, better than everything about it, is shown to
          be within ``distance`` of the fit. It is not said to be the best,
          but for what ``region`` says; ``maximum_exists`` says whether
          there is a best at all.
        - ``"root"``, ``"not a root"``: of estimating equations, which have
          no best value: the fit solves them, to within ``distance``, or
          does not.
        - ``"exists"``: it is shown that some parameter values are the
          best, but not that the fit's are.
        - ``"beaten"``: ``params`` are better than the fit's, by ``by``.
          Without ``params``, better ones are shown to exist, by ``by`` or
          more, and cannot be named in the model's own parameters.
        - ``"none"``: it is shown that no parameter values are the best:
          others are always better.
        - ``"not known"``: none of these, and ``why`` says what is in the
          way. It is no sign that anything is wrong with the fit.
    maximum_exists : bool or None
        Whether some parameter values are the best (``True``) or none are
        (``False``), where that is shown; else ``None``. Of estimating
        equations, whether they have a root.
    gap : float or None
        With ``"proven"``, the most that any parameter values can be better
        by, in the units of ``measure``.
    by : float or None
        With ``"beaten"``, how much better ``params`` are; without
        ``params``, how much better others are at least.
    params : object
        With ``"beaten"``, the better parameters, in the order of the
        model's own; by part, a dictionary, for a model fitted in parts.
        ``None`` where they are not named (of a part too). A saved model
        does not keep them: read back, the words that say so are here.
    distance : float or None
        With ``"peak"`` and ``"root"``, the most that any estimate can be
        from it, in standard errors, where that is known.
    region : str
        With ``"peak"``, where the peak is shown to be the highest, in words
        that follow "the highest": ``"with the shape between 0.5 and 5"``.
        Empty where that is not known of any region. With ``"proven"``, the
        values that the fit was compared with, where they are not all:
        ``"every baseline with these coefficients"``. Then
        ``maximum_exists`` is ``None``, unless there is known to be a best
        of all.
    theorem : str
        The written theorem that the answer rests on, with its page in the
        documentation; empty where there is only an argument, not written
        out yet.
    exists_theorem : str or None
        The same for ``maximum_exists``, where that is known from elsewhere
        than the answer; ``None`` where ``theorem`` is of both.
    why : str
        The argument in a sentence, or what is in its way.
    measure : str
        What the fit optimises: ``"likelihood"``, ``"partial likelihood"``,
        ``"MPS"``, ``"MSE"``, ``"MPP"``, ``"MOM"`` or ``"estimating
        equations"``.

    Examples
    --------
    >>> import surpyval as surv
    >>> check = surv.Weibull.fit([4, 7, 9, 12, 15]).maximum_check()
    >>> check.status, check.maximum_exists, check.gap <= 1e-6
    ('proven', True, True)
    """

    status: str
    maximum_exists: "bool | None"
    gap: "float | None" = None
    by: "float | None" = None
    params: Any = None
    why: str = ""
    measure: str = "likelihood"
    distance: "float | None" = None
    region: str = ""
    theorem: str = ""
    exists_theorem: "str | None" = None
    #: Whether Lean has checked the answer, and whether there is a best, for
    #: the model that was asked (not saved: ``theorems.is_by_lean`` tells)
    _by_lean: "tuple[bool, bool]" = field(
        default=(False, False), compare=False
    )

    @property
    def known_by(self) -> str:
        """How the answer is known: ``"proven"`` where `Lean
        <https://lean-lang.org>`__, a program that accepts a proof only if
        nothing is missing, has checked the whole of the mathematics;
        ``"worked out"`` where that is written out in the documentation
        (``theorem``), and Lean has not checked it; ``"argued"`` where it is
        not written out; and ``""`` where nothing is known, or the answer is
        parameters that can be tried.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [4, 7, 9, 12, 15]
        >>> surv.Weibull.fit(x).maximum_check().known_by
        'proven'
        >>> surv.Gumbel.fit(x).maximum_check().known_by
        'worked out'
        """
        tried = self.status == "beaten" and self.params is not None
        if self.status == "not known" or tried:
            return ""
        if self.theorem in _NOT_LOOKED_UP:
            return ""
        return known_by(self.theorem, self._by_lean[0])

    @classmethod
    def proven(
        cls, gap: float, why: str = "", exists: "bool | None" = True
    ) -> "MaximumCheck":
        """No parameter values are better than the fit's by more than
        ``gap``. That alone does not show that some are the best (the
        likelihood may rise by less than ``gap`` without end): give
        ``exists=None`` where the argument does not.

        Examples
        --------
        >>> from surpyval.utils.maximum_check import MaximumCheck
        >>> MaximumCheck.proven(1e-9).maximum_exists
        True
        """
        if not (math.isfinite(gap) and gap >= 0):
            raise ValueError(
                f"gap must be a finite number of at least 0; got {gap!r}. "
                "Without one nothing is shown: use exists or not_known."
            )
        return cls("proven", exists, gap=float(gap), why=why)

    @classmethod
    def peak(
        cls,
        distance: float,
        why: str = "",
        region: str = "",
        exists: "bool | None" = None,
    ) -> "MaximumCheck":
        """A peak is within ``distance`` standard errors of the fit, the
        highest in the ``region`` named, if any.

        Examples
        --------
        >>> from surpyval.utils.maximum_check import MaximumCheck
        >>> check = MaximumCheck.peak(1e-4, region="with beta above 1")
        >>> check.status, check.maximum_exists
        ('peak', None)
        """
        return cls(
            "peak",
            exists,
            distance=_checked_distance(distance),
            region=region,
            why=why,
        )

    @classmethod
    def root(
        cls, why: str = "", distance: "float | None" = None
    ) -> "MaximumCheck":
        """The fit solves its estimating equations."""
        if distance is not None:
            distance = _checked_distance(distance)
        return cls("root", True, distance=distance, why=why)

    @classmethod
    def not_a_root(
        cls, why: str, exists: "bool | None" = None
    ) -> "MaximumCheck":
        """The fit does not solve its estimating equations; ``exists`` is
        whether anything does."""
        return cls("not a root", exists, why=why)

    @classmethod
    def exists(cls, why: str) -> "MaximumCheck":
        """Some parameter values are the best; the fit's may not be."""
        return cls("exists", True, why=why)

    @classmethod
    def beaten(
        cls,
        params: Any,
        by: float,
        why: str = "",
        exists: "bool | None" = None,
    ) -> "MaximumCheck":
        """``params`` are better than the fit's by ``by``. Where better ones
        are shown to exist but cannot be named, ``params`` is ``None``, ``by``
        is the least that they are better by, and ``why`` says how that is
        known."""
        if not by > 0:
            raise ValueError(
                f"by must be above 0, how much better params are; got {by!r}."
            )
        if params is None and not why:
            raise ValueError(
                "why must say how it is known that better parameters exist, "
                "where params does not name them."
            )
        return cls("beaten", exists, by=float(by), params=params, why=why)

    @classmethod
    def none(cls, why: str) -> "MaximumCheck":
        """No parameter values are the best."""
        return cls("none", False, why=why)

    @classmethod
    def not_known(cls, why: str) -> "MaximumCheck":
        """Nothing is shown, because of ``why``."""
        return cls("not known", None, why=why)

    def __repr__(self) -> str:
        header = "Maximum Check"
        answer = STATUSES.get(self.status, self.status)
        if self.status == "proven" and self.region:
            answer = f"{answer} of {self.region}"
        elif self.status == "proven" and self.maximum_exists is None:
            # (short of the best by no more than that, if there is one)
            answer = "no other values are better by more than the gap"
        unnamed = self.status == "beaten" and self.params is None
        if unnamed:
            answer = "better parameter values than the fit's exist"
        if self.gap is not None:
            answer += f", within {self.gap:.3g}"
        if self.by is not None:
            answer += f", by {self.by:.6g}" + (" or more" if unnamed else "")
        if self.distance is not None:
            answer += f", within {self.distance:.3g} standard errors"
        if unnamed or self.status not in ("beaten", "not known"):
            # (better parameters that are named can be tried)
            answer += f", {_grounds(self.theorem, self._by_lean[0])}"
        if unnamed:
            answer += "; they are not named"
        if self.status == "exists" and _STOPPED_SHORT in self.why:
            answer += "; this fit stopped short of it"
        elif self.status == "exists":
            answer += "; whether the fit is it is not known"
        known = {True: "yes", False: "no", None: "not known"}
        there_is = known[self.maximum_exists]
        if self.maximum_exists is not None:
            of_both = self.exists_theorem is None
            by = self.theorem if of_both else str(self.exists_theorem)
            place = "" if by in (*_NOT_LOOKED_UP, self.theorem) else by
            there_is += f", {_grounds(by, self._by_lean[1], place)}"
        equations = self.measure == "estimating equations"
        a_best = "A root exists    " if equations else "A best one exists"
        lines = [
            header,
            "=" * len(header),
            f"Measure          : {MEASURES.get(self.measure, self.measure)}",
            f"Answer           : {answer}",
            f"{a_best}: {there_is}",
        ]
        if self.region and self.status != "proven":
            lines.insert(4, f"The highest      : {self.region}")
        if self.theorem:
            lines.append(f"Theorem          : {self.theorem}")
        if self.params is not None:
            lines.append(f"Better parameters: {self.params}")
        if self.why:
            lines.append(f"Why              : {self.why}")
        return "\n".join(lines)


def _checked_distance(distance: float) -> float:
    if not (math.isfinite(distance) and distance >= 0):
        raise ValueError(
            f"distance must be a finite number of at least 0; got "
            f"{distance!r}. Without one nothing is shown: use not_known."
        )
    return float(distance)


class Existence(NamedTuple):
    """Whether there is a best value, the reason, and the written theorem
    that says so, if there is one. Read them by name (``answer.exists``): a
    tuple of two does not hold them."""

    exists: "bool | None"
    why: str = ""
    theorem: str = ""


def measure_of(model: Any) -> "str | None":
    """What the fit of ``model`` optimised, one of :data:`MEASURES`;
    ``None`` where its parameters came from nothing of the kind (given
    parameters, a posterior, a formula for a curve).

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import measure_of
    >>> x = [4, 7, 9, 12, 15]
    >>> measure_of(surv.Weibull.fit(x)), measure_of(surv.CoxPH)
    ('likelihood', None)
    >>> measure_of(surv.Weibull.fit(x, how="MPS"))
    'MPS'
    >>> print(measure_of(surv.Weibull.from_params([10, 2])))
    None
    """
    state = getattr(model, "maximum", None)
    if state is None:
        return None
    own = getattr(model, "_optimises", None)
    if state != "not applicable":
        # (a fit by spacings has such a state too, where it is proven)
        return _named_measure(model) or own or "likelihood"
    parts = _fitted_apart(model)
    if parts:
        # (of a model whose parts were fitted by another measure, its own)
        found = {measure_of(part) for part in parts.values()}
        return found.pop() if len(found) == 1 else None
    named = _named_measure(model)
    return named or (own if own == "estimating equations" else None)


def _named_measure(model: Any) -> "str | None":
    """The measure that ``model`` says it was fitted by, if it says so."""
    for name in ("method", "how"):
        how = getattr(model, name, None)
        if isinstance(how, str) and how in MEASURES:
            return how
    return None


def _function(path: str) -> Callable[[Any], Any]:
    module, _, name = path.partition(":")
    return getattr(import_module(module), name)


def options_of(model: Any) -> "set[str]":
    """Which of :data:`OPTIONS` ``model`` was fitted with.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import options_of
    >>> x = [4, 7, 9, 12, 15]
    >>> options_of(surv.Weibull.fit(x)), options_of(
    ...     surv.Weibull.fit(x, fixed={"beta": 2})
    ... )
    (set(), {'fixed'})
    """
    from surpyval.univariate.regression._covariate_link import CovariateLink
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
    from surpyval.univariate.regression.accelerated_life.lifemodel import (
        LifeModel,
    )

    found = set()
    # (a penalty of 0 is none; AalenAdditive keeps the number alone)
    penalty = getattr(model, "penalty", None)
    size = getattr(penalty or model, "penalizer", None)
    if size is not None and np.any(np.asarray(size, dtype=float) != 0):
        found.add("penalty")
    held = getattr(model, "_user_fixed_idx", None)
    # (an accelerated life model holds its life parameter itself)
    own = {getattr(model, "life_parameter", None)}
    if set(getattr(model, "fixed", None) or ()) - own or (
        held is not None and held()
    ):
        found.add("fixed")
    link = getattr(model, "reg_model", None)
    if isinstance(link, CovariateLink) and link.phi not in (
        None,
        LogLinearPhi.phi,
    ):
        found.add("link")
    if isinstance(link, LifeModel) and not _in_the_package(link):
        found.add("link")
    if _is_bounded(model):
        found.add("bounds")
    if not only_own_laws(model):
        found.add("distribution")
    return found


def _in_the_package(value: Any) -> bool:
    module = f"{type(value).__module__}."
    return module.startswith("surpyval.") and not module.startswith(
        "surpyval.tests."
    )


def _is_bounded(model: Any) -> bool:
    """Whether the coefficients of a regression were kept within bounds
    (``phi_bounds``, of a fitter of the user's own making)."""
    bounds = getattr(getattr(model, "model", None), "phi_bounds", None)
    if callable(bounds):
        names = getattr(model.reg_model, "phi_param_map", {})
        try:
            bounds = bounds(np.zeros((1, len(names))))
        except Exception:
            return True  # (bounds that cannot be told are no claim's)
    return any(end is not None for pair in bounds or () for end in pair)


#: Kinds of value that are no law and hold none on an attribute of theirs
#: (what a list or a dict holds is looked at by itself).
_NO_LAWS = frozenset(
    (type(None), bool, int, float, complex, str, bytes, tuple, list, dict)
    + (set, frozenset, np.ndarray, np.bool_, np.int64, np.float64)
)


def _laws(model: Any) -> Iterator[Any]:
    """The distributions, and the processes of events, that ``model`` keeps,
    under whatever name, itself or on a fit or a fitter of SurPyval's within
    it; and anything else there of a class of the user's own that is derived
    from one of SurPyval's (a regression, a life model, a link). ``None``
    for a fit that such a class made (:func:`by_a_users_fitter`)."""
    seen, within = {id(model)}, [(model, 0)]
    if _derived(type(model)):
        yield model
    while within:
        holder, depth = within.pop()
        if getattr(holder, "__dict__", {}).get("_users_fitter", False):
            yield None
        kept = [*getattr(holder, "__dict__", {}).values()]
        kept += [getattr(holder, name, None) for name in ("dist", "baseline")]
        for value in list(kept):
            if isinstance(value, dict):
                value = list(value.values())
            if isinstance(value, (list, tuple)) and len(value) <= 100:
                kept += value
        for value in kept:
            kind = type(value)
            if kind in _NO_LAWS:
                continue
            if id(value) in seen or isinstance(value, type):
                continue
            seen.add(id(value))
            if _derived(kind) or any(
                all(hasattr(value, name) for name in names)
                for names in (("canonical_name", "log_df"), ("cif", "iif"))
            ):
                yield value
            if (
                depth < 3
                and kind.__module__.startswith("surpyval.")
                and hasattr(value, "__dict__")
            ):
                within.append((value, depth + 1))


def _derived(kind: type) -> bool:
    """Whether ``kind`` is a class of the user's own that is derived from one
    of SurPyval's, of which it can change any formula."""
    if f"{kind.__module__}.".startswith("surpyval."):
        return False
    return any(
        f"{cls.__module__}.".startswith("surpyval.") for cls in kind.__mro__
    )


_USERS_CLASS = (
    "it is of a class of the user's own, and SurPyval's proofs are about its "
    "own formulas"
)


def _of_a_users_class(model: Any) -> bool:
    """Whether ``model``, or the fitter that made it, is of a class of the
    user's own."""
    marked = getattr(model, "__dict__", {}).get("_users_fitter", False)
    return bool(marked) or _derived(type(model))


def by_a_users_fitter(model: Any) -> Any:
    """``model``, which a fitter of the user's own class made, with that kept
    on it, and with the word of a proof that is about SurPyval's taken back.
    (Not every model keeps its fitter; and some keep a fit that answers for
    them.)"""
    own = getattr(model, "__dict__", None)
    if own is None or getattr(model, "maximum", None) is None:
        return model
    model._users_fitter = True
    for part in list(own.values()):
        kept = getattr(part, "__dict__", {})
        if "maximum" in kept and "_users_fitter" not in kept:
            by_a_users_fitter(part)
    if "maximum" in own:
        # (asked anew: ``SerialisableMixin.__setattr__``)
        model.maximum = model.maximum
        for proof in ("maximum_gap", "_proof"):
            if own.get(proof) is not None:
                setattr(model, proof, None)
    return model


def only_own_laws(model: Any) -> bool:
    """Whether every law that ``model`` keeps is SurPyval's own, and so is
    the regression that it was fitted by. The proofs
    are about those: a fit of another that calls itself ``"verified"`` went
    by its name. (``SerialisableMixin.__setattr__`` takes the word back where
    the law is known by then.)

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import only_own_laws
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    >>> x = [4, 7, 9, 12, 15]
    >>> only_own_laws(surv.Weibull.fit(x)), only_own_laws(
    ...     Mine("Weibull").fit(x)
    ... )
    (True, False)
    """
    return all(is_own(law) for law in _laws(model))


def _entries(model: Any, measure: str) -> Iterator[ProofEntry]:
    names = {cls.__name__ for cls in type(model).__mro__}
    own = [e for e in PROOFS if e.model in names and measure in e.measures]
    if own:
        options = options_of(model)
        yield from (e for e in own if options <= set(e.allows))


def _not_asked(model: Any, measure: str) -> str:
    """Why the proofs there are for ``model`` were not asked, if so."""
    names = {cls.__name__ for cls in type(model).__mro__}
    own = [e for e in PROOFS if e.model in names and measure in e.measures]
    if not own or next(_entries(model, measure), None) is not None:
        return ""
    # (what no line of the table allows, or else all of it)
    options = options_of(model)
    refused = options.difference(*(e.allows for e in own)) or options
    which = " and ".join(OPTIONS[o] for o in OPTIONS if o in refused)
    return f"SurPyval's proofs for this model are not about one with {which}"


def _fitted_apart(model: Any) -> "dict | None":
    """The parts of a model of :data:`_IN_PARTS`; else ``None``."""
    names = {cls.__name__ for cls in type(model).__mro__}
    if any(entry.model in names for entry in _IN_PARTS):
        return _parts(model)
    return None


def _of_two_measures(model: Any) -> bool:
    """Whether the parts of ``model`` were fitted by different measures, so
    that there is no one measure of which it could be the best."""
    parts = _fitted_apart(model) or {}
    return len({measure_of(part) for part in parts.values()}) > 1


def changed(model: Any) -> bool:
    """Whether the parameters of ``model``, or of a part of it, are no longer
    those that were proven (``SerialisableMixin.__setattr__``).

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import changed
    >>> model = surv.Weibull.fit([4, 7, 9, 12, 15])
    >>> changed(model)
    False
    >>> model.params = [1.0, 9.0]
    >>> changed(model)
    True
    """
    own = getattr(model, "__dict__", {})
    if any(
        not same_parameters(proven, own.get(name))
        for name, proven in (own.get("_proven_params") or {}).items()
    ):
        return True
    return any(changed(part) for part in (_fitted_apart(model) or {}).values())


def same_parameters(one: Any, other: Any) -> bool:
    """Whether the parameters ``other`` are those of the copy ``one``. (One
    that is ``nan`` now is a coefficient that the data cannot tell, and is
    written so once the fit is judged: the fit is the same.)"""
    if isinstance(one, dict) or isinstance(other, dict):
        return bool(
            isinstance(one, dict)
            and isinstance(other, dict)
            and one.keys() == other.keys()
            and all(same_parameters(one[key], other[key]) for key in one)
        )
    try:
        one, other = np.asarray(one, float), np.asarray(other, float)
    except (TypeError, ValueError):
        return True  # (not numbers: nothing to compare)
    if one.shape != other.shape:
        return False
    return bool(np.all((one == other) | np.isnan(other)))


def _without_data(model: Any) -> bool:
    """Whether ``model`` was restored without the data it was fitted to."""
    data = getattr(model, "data", None)
    # (a curve keeps its options in ``data``, and only the rows are gone)
    gone = data is None or (isinstance(data, dict) and "x" not in data)
    return bool(getattr(model, "_read_back", False)) and gone


#: The models whose ``"local maximum"`` was found in doubles, where a line of
#: :data:`PROOFS` has to confirm that there is no highest point
_NOT_CONFIRMED = {"ParametricRegressionModel", "DistributionalRegressionModel"}


def _no_highest_point(model: Any) -> bool:
    """Whether the ``"local maximum"`` of ``model`` is one because its
    likelihood has no highest point, and not because a better fit is known
    beside it: said only where that was read from the data by comparisons
    that no rounding touches (an offset, a mixture, a change point), never
    because of the label."""
    names = {cls.__name__ for cls in type(model).__mro__}
    return bool(getattr(model, "_no_highest_point", False)) and not (
        names & _NOT_CONFIRMED or not only_own_laws(model)
    )


def existence(model: Any) -> Existence:
    """``model.maximum_exists``, with the reason.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import existence
    >>> existence(surv.Weibull.fit([4, 7, 9, 12, 15])).exists
    True
    """
    measure = measure_of(model)
    if measure is None:
        return Existence(None, "its parameters do not come from a fit")
    if _of_a_users_class(model):
        return Existence(None, _USERS_CLASS)
    if _of_two_measures(model):
        return Existence(None, _TWO_MEASURES)
    proof = getattr(model, "_proof", None)
    if proof is not None and proof.maximum_exists is not None:
        named = proof.exists_theorem
        named = proof.theorem if named is None else named
        return Existence(proof.maximum_exists, proof.why, named)
    state = model.maximum
    if state == "verified" and not only_own_laws(model):
        state = "not proven"
    if state == "verified":
        return Existence(True, "the fit was found to be the maximum")
    if state == "unknown":
        return Existence(None, "what its fit reached is not known")
    if state == "local maximum" and _no_highest_point(model):
        return Existence(
            False,
            "the likelihood has no highest point: it rises without limit "
            "as the law closes on an observation",
        )
    saved = getattr(model, "_saved_existence", None)
    if saved is not None:
        return Existence(*saved)
    # (that a fit ended as "no finite maximum" says where its search stopped,
    # and does not deny that there is one)
    return asked(model, measure)


#: Of a fit that ended as "no finite maximum" where there is a best value
_STOPPED_SHORT = (
    "this fit stopped short of it, at the limit of its parameters: try "
    "another start (init)"
)
_UNBEATEN = (
    "this fit ended at a limit of the family, and no other start that it "
    "tried ended higher: the best may be hardly better than the limit, or "
    "was not found"
)
_TWO_MEASURES = "its parts were fitted by different measures"
_CHANGED = (
    "the parameters were changed after the fit, and what was found is not "
    "about them"
)


def asked(model: Any, measure: "str | None" = None) -> Existence:
    """What the quick proofs of :data:`PROOFS` say of ``model``, whatever
    its fit says."""
    found = Existence(None, "SurPyval has no proof of it for these data")
    measure = measure_of(model) if measure is None else measure
    if measure is None or _without_data(model):
        return found
    if why := _not_asked(model, measure):
        return Existence(None, why)
    for entry in _entries(model, measure):
        if entry.exists is None:
            continue
        answer = _function(entry.exists)(model)
        answer = Existence(
            *(answer if isinstance(answer, tuple) else (answer,))
        )
        if answer.exists is not None:
            return answer
        found = answer if answer.why else found
    return found


def existence_in_words(model: Any) -> str:
    """Whether there is a best value, and how that is known, from the quick
    checks: ``"yes, proven"`` only where Lean has checked it
    (:func:`known_by`).

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import existence_in_words
    >>> existence_in_words(surv.Weibull.fit([4, 7, 9, 12, 15]))
    'yes, proven'
    """
    known, measure = existence(model), measure_of(model)
    if known.exists is None or measure is None:
        return "not known"
    theorem = _with_theorem(model, measure, known).theorem
    if not theorem and _of_an_older_version(model):
        theorem = _NOT_SAID
    said = "yes" if known.exists else "no"
    if theorem in _NOT_LOOKED_UP:
        return f"{said}, {_grounds(theorem, False)}"
    by_lean = is_by_lean("exists", theorem, law_of(model))
    return f"{said}, {known_by(theorem, by_lean)}"


#: The laws of a regression as :mod:`surpyval.utils.theorems` names them
_KINDS = {
    "Accelerated Failure Time": "AFT",
    "Proportional Hazard": "PH",
    "Proportional Odds": "PO",
    "Additive Hazard": "AH",
}


def law_of(model: Any) -> str:
    """The name of the law of ``model``: ``"Weibull"`` of a distribution, or
    ``"AFT(LogLogistic)"`` of a regression; ``""`` for any other model.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import law_of
    >>> law_of(surv.Weibull.fit([4, 7, 9, 12, 15]))
    'Weibull'
    """
    plain = type(model).__name__ == "Parametric"
    regression = type(model).__name__ == "ParametricRegressionModel"
    if not (plain or regression):
        # (a degradation model has a law too, and it is not the model's)
        return ""
    of = model.dist if plain else model.distribution
    name = getattr(of, "canonical_name", "")
    if plain:
        return str(name)
    kind = _KINDS.get(str(getattr(model, "kind", "")), "a regression")
    return f"{kind}({name})"


def maximum_check(model: Any) -> MaximumCheck:
    """``model.maximum_check()``: the slower proof.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import maximum_check
    >>> maximum_check(surv.Weibull.fit([4, 7, 9, 12, 15])).status
    'proven'
    """
    measure = measure_of(model)
    if measure is None and _of_two_measures(model):
        return MaximumCheck.not_known(_TWO_MEASURES)
    if measure is None:
        raise NotAvailable(
            f"{type(model).__name__} has no maximum to check: these "
            "parameters do not come from a fit that looks for a best "
            "value. Call maximum_check on a fitted model, such as "
            "Weibull.fit(x)."
        )
    known = _with_theorem(model, measure, existence(model))
    gap = getattr(model, "maximum_gap", None)
    proof = getattr(model, "_proof", None)
    if _of_two_measures(model):
        answer = MaximumCheck.not_known(_TWO_MEASURES)
    elif _of_a_users_class(model):
        answer = MaximumCheck.not_known(_USERS_CLASS)
    elif changed(model):
        answer = MaximumCheck.not_known(_CHANGED)
    elif (
        measure != "likelihood"
        and proof is not None
        and proof.status in SETTLED
    ):
        # (a fit by spacings can be "verified" as well, and this says why)
        answer = proof
    elif (
        model.maximum == "verified"
        and gap is not None
        and only_own_laws(model)
    ):
        why = "worked out when the model was fitted"
        other = getattr(getattr(model, "dist", None), "_as_good", None)
        other = None if other is None else other(model)
        if other is not None:
            why += f", and the parameters {np.asarray(other)} are as good"
        answer = MaximumCheck.proven(gap, why, exists=None)
        answer = replace(answer, theorem=_theorem(model, measure))
    elif proof is not None and proof.status in SETTLED:
        answer = proof
    else:
        answer = _slow(model, measure)
    equations = measure == "estimating equations"
    if answer.status in (_NO_ROOTS if equations else _ROOTS):
        raise RuntimeError(
            f"{answer.status!r} is no answer about {MEASURES[measure]}. "
            "Please report it, with the data."
        )
    answer = _agreed(answer, known)
    others = getattr(model, "_of_other_curves", None)
    if answer.status == "proven" and others is not None:
        answer = replace(answer, why=_both(answer.why, others()))
    short = getattr(model, "_stopped_short", "")
    if answer.status == "exists" and short == "unbeaten":
        answer = replace(answer, why=_both(_UNBEATEN, answer.why))
    elif answer.status == "exists" and (
        short or model.maximum == "no finite maximum"
    ):
        answer = replace(answer, why=_both(_STOPPED_SHORT, answer.why))
    answer = replace(_older(answer, model), measure=measure)
    law, by = law_of(model), answer.exists_theorem
    checked = (
        answer.status == "proven"
        and not answer.region
        and is_by_lean("fit", answer.theorem, law),
        is_by_lean("exists", answer.theorem if by is None else by, law),
    )
    return replace(answer, _by_lean=checked)


def _with_theorem(model: Any, measure: str, known: Existence) -> Existence:
    """``known`` with the theorem behind it, where the fit or a saved model
    told it and a quick proof names one."""
    if known.exists is None or known.theorem:
        return known
    parts = _fitted_apart(model)
    if parts:
        told = {
            name: _with_theorem(part, str(measure_of(part)), existence(part))
            for name, part in parts.items()
        }
        # (one part without a best value is enough for there to be none)
        by = {
            name: part.theorem
            for name, part in told.items()
            if part.exists is known.exists
        }
        return known._replace(theorem=_of_every_part(by) if by else "")
    if _without_data(model):
        return known._replace(theorem=_NO_DATA)
    found = asked(model, measure)
    if found.exists is None:
        return known
    if found.exists is not known.exists:
        raise _contradiction(known.exists, "another proof")
    return known._replace(theorem=found.theorem)


def _theorem(model: Any, measure: str) -> str:
    """The theorem behind the proof of a ``"verified"`` fit, or ``""``."""
    parts = _fitted_apart(model)
    if parts:
        return _of_every_part(
            {
                name: _theorem(part, str(measure_of(part)))
                for name, part in parts.items()
            }
        )
    if _without_data(model):
        return _NO_DATA
    for entry in _entries(model, measure):
        if entry.theorem is not None:
            named = _function(entry.theorem)(model)
            if named:
                return str(named)
    return _NOT_SAID if _of_an_older_version(model) else ""


def _of_an_older_version(model: Any) -> bool:
    """Whether ``model`` was read from a dictionary that does not say how the
    fit was found: there can be a theorem that is not known of it here."""
    says = getattr(model, "_saved_how_found", {})
    return bool(getattr(model, "_read_back", False)) and says is None


def _older(answer: MaximumCheck, model: Any) -> MaximumCheck:
    """``answer``, and where a model of an older version has no theorem for
    it, that none is known here, and not that none is written."""
    if answer.status == "not known" or not _of_an_older_version(model):
        return answer
    theorem, by = answer.theorem or _NOT_SAID, answer.exists_theorem
    return replace(
        answer,
        theorem=theorem,
        exists_theorem=by if by is None else by or _NOT_SAID,
    )


def _slow(model: Any, measure: str) -> MaximumCheck:
    """The first answer of the model's slow proofs that knows something."""
    checks = [e.check for e in _entries(model, measure) if e.check]
    if not checks and (why := _not_asked(model, measure)):
        return MaximumCheck.not_known(why)
    if not checks:
        return MaximumCheck.not_known(
            "SurPyval has no slower proof for this model and measure; "
            "model.maximum says what the fit's own checks found"
        )
    if _without_data(model):
        return MaximumCheck.not_known(
            "the model was saved without the data that the proof needs: fit "
            "it again and check that"
        )
    answer = MaximumCheck.not_known("")
    for path in checks:
        found = _function(path)(model)
        if found.status != "not known":
            return found
        # (the proof of the model's own family is asked first: its reason
        # says more than that of a general one)
        # (the first that has something to say of what is in the way)
        answer = answer if answer.why else found
    return answer


def _contradiction(exists: bool, other: str) -> RuntimeError:
    there_is = "one" if exists else "none"
    return RuntimeError(
        f"maximum_exists says that there is {there_is}, and {other} says "
        "otherwise: one of them is wrong. Please report it, with the data."
    )


def _agreed(answer: MaximumCheck, known: Existence) -> MaximumCheck:
    """``answer`` with what ``maximum_exists`` knows already."""
    if known.exists is None:
        if answer.status == "proven" and answer.region:
            # (what it says is of those alone)
            return answer
        if answer.status == "proven":
            before = f"the data alone did not tell beforehand: {known.why}"
            return replace(answer, why=_both(answer.why, before))
        if answer.status != "not known":
            return answer
        return replace(answer, why=_both(known.why, answer.why))
    if answer.maximum_exists is (not known.exists):
        raise _contradiction(known.exists, "maximum_check")
    if answer.status != "not known":
        # (a peak that is not the highest there is: say both)
        why = answer.why if known.exists else _both(answer.why, known.why)
        if answer.maximum_exists is None:
            # (what the answer rests on does not say it)
            answer = replace(answer, exists_theorem=known.theorem)
        return replace(answer, maximum_exists=known.exists, why=why)
    if known.exists:
        answer = MaximumCheck.exists(_both(known.why, answer.why))
    else:
        answer = MaximumCheck.none(known.why)
    return replace(answer, theorem=known.theorem)


def _both(*reasons: str) -> str:
    return "; ".join(dict.fromkeys(w for w in reasons if w))


# -- models fitted a part at a time -----------------------------------------


def _parts(model: Any) -> "dict | None":
    """The separate fits that ``model`` is made of, by name; ``None``
    where they are not kept, or were not fitted apart."""
    if getattr(model, "_joint", None) is not None:
        return None
    cox = getattr(model, "cox", None)
    if cox is not None:
        return {"cox": cox}
    models = getattr(model, "models", None)
    if not isinstance(models, dict) or not models:
        return None
    # (a part that was given, not fitted, has nothing to prove)
    fitted = {
        name: part
        for name, part in models.items()
        if measure_of(part) is not None
    }
    return fitted or None


def parts_exist(model: Any) -> Existence:
    """Whether a model fitted in parts that share no parameter has a best
    value: where each part has, and not where one has none.

    Examples
    --------
    >>> from surpyval import Exponential
    >>> from surpyval.univariate.competing_risks import (
    ...     ParametricCompetingRisks,
    ... )
    >>> from surpyval.utils.maximum_check import parts_exist
    >>> model = ParametricCompetingRisks.fit(
    ...     [1, 2, 3, 4], ["a", "b", "a", "b"], dist=Exponential
    ... )
    >>> parts_exist(model).exists
    True
    """
    parts = _parts(model)
    if parts is None:
        return Existence(None)
    answers = {name: existence(part) for name, part in parts.items()}
    for name, answer in answers.items():
        if answer.exists is False:
            return Existence(False, f"of {name!r}: {answer.why}")
    if all(answer.exists for answer in answers.values()):
        return Existence(True, "each part that is fitted apart has one")
    unknown = [repr(k) for k, a in answers.items() if a.exists is None]
    return Existence(None, f"not known of {', '.join(unknown)}")


def _of_every_part(theorems: "dict[Any, str]") -> str:
    """The theorems behind the parts, or ``""`` where one has none."""
    named = set(theorems.values())
    if "" in named or len(named) == 1:
        return "" if "" in named else named.pop()
    for lost in _NOT_LOOKED_UP:
        if lost in named:
            return lost
    return "; ".join(f"of {name!r}, {by}" for name, by in theorems.items())


def check_parts(model: Any) -> MaximumCheck:
    """The slower proof of a model fitted in parts that share no
    parameter: that of each part, and the sum of what they can be short
    by."""
    parts = _parts(model)
    if parts is None:
        return MaximumCheck.not_known(
            "its parts were fitted together, or are not kept on the model"
        )
    checks = {name: maximum_check(part) for name, part in parts.items()}
    answer = _checked_parts(checks)
    if answer.status == "not known":
        return answer
    # those of the parts that the answer is about
    of = {k: c for k, c in checks.items() if c.status == answer.status}
    if answer.status in SETTLED:
        of = checks
    there_is = {
        name: c.theorem if c.exists_theorem is None else c.exists_theorem
        for name, c in checks.items()
        if answer.maximum_exists or c.maximum_exists is False
    }
    return replace(
        answer,
        theorem=_of_every_part({name: c.theorem for name, c in of.items()}),
        exists_theorem=_of_every_part(there_is) if there_is else "",
    )


def _checked_parts(checks: "dict[Any, MaximumCheck]") -> MaximumCheck:
    """What the answers of the parts come to."""

    def named(status: str) -> str:
        return "; ".join(
            f"{name!r}: {check.why or STATUSES[status]}"
            for name, check in checks.items()
            if check.status == status
        )

    found = {check.status for check in checks.values()}
    exist = [check.maximum_exists for check in checks.values()]
    every: bool | None = True if all(exist) else None
    if False in exist:
        every = False
    if "none" in found:
        return MaximumCheck.none(named("none"))
    if "not a root" in found:
        return MaximumCheck.not_a_root(named("not a root"), exists=every)
    if found == {"root"}:
        return MaximumCheck.root("each part is at a root of its equations")
    if "beaten" in found:
        better = {k: c for k, c in checks.items() if c.status == "beaten"}
        params = {name: check.params for name, check in better.items()}
        named_ones = any(value is not None for value in params.values())
        return MaximumCheck.beaten(
            params if named_ones else None,
            sum(float(check.by or 0.0) for check in better.values()),
            named("beaten"),
            exists=every,
        )
    if found == {"proven"}:
        proof = MaximumCheck.proven(
            sum(float(check.gap or 0.0) for check in checks.values()),
            "each part is the best, and what they can be short by adds up",
            exists=every,
        )
        some = dict.fromkeys(c.region for c in checks.values() if c.region)
        return replace(proof, region="; ".join(some))
    if found == {"peak"} or found == {"peak", "proven"}:
        peaks = {k: c for k, c in checks.items() if c.status == "peak"}
        return MaximumCheck.peak(
            max(float(check.distance or 0.0) for check in peaks.values()),
            _both(named("peak"), named("proven")),
            region="; ".join(
                f"of {name!r}, {check.region}"
                for name, check in peaks.items()
                if check.region
            ),
            exists=every,
        )
    if every:
        return MaximumCheck.exists(named("exists"))
    return MaximumCheck.not_known(named("not known") or named("exists"))


# -- saving and loading ------------------------------------------------------


def existence_entry(model: Any) -> dict:
    """What a model's ``to_dict`` writes: ``{"maximum_exists": bool}``,
    with ``"maximum_exists_why"``, where that is known and ``maximum`` does
    not say it already (``"verified"``); a proof made with the fit
    (``model._proof``) in its place, as ``"maximum_check"``; else nothing.
    An older reader ignores them.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import existence_entry
    >>> existence_entry(surv.Weibull.fit([4, 7, 9, 12, 15]))
    {}
    """
    state, moved = getattr(model, "maximum", "verified"), changed(model)
    own = (
        getattr(model, "_proof", None) is None
        or measure_of(model) == "likelihood"
    )
    if state == "verified" and not moved and own:
        return {}
    out: dict = {}
    proof = None if moved else getattr(model, "_proof", None)
    if proof is not None:
        out["maximum_check"] = {
            field.name: value
            for field in fields(proof)
            if (value := getattr(proof, field.name)) is not None
            and (value != "" or field.name == "exists_theorem")
            and field.name not in ("params", "measure", "_by_lean")
        }
        if proof.params is not None:
            out["maximum_check"]["params"] = _NOT_KEPT
    if short := getattr(model, "_stopped_short", ""):
        out["stopped_short"] = short
    try:
        known = existence(model)
    except Exception:
        # A good model is saved whatever a proof does. (The conformance
        # suite asks for maximum_exists itself, where it would raise.)
        return out
    of_proof = None if proof is None else proof.maximum_exists
    said = model.maximum == "local maximum" and _no_highest_point(model)
    if known.exists is not None and known.exists is not of_proof and not said:
        # (else the dictionary says so already)
        out["maximum_exists"] = known.exists
        out["maximum_exists_why"] = known.why
    return out


def _read_check(entry: Any) -> MaximumCheck:
    """The ``"maximum_check"`` of a dictionary, refused where it is not one
    that :func:`existence_entry` writes: a claim of a proof without what
    makes it one."""

    def refuse(what: str) -> ValueError:
        return ValueError(
            f"The serialised 'maximum_check' {what}. Leave the entry out to "
            "read the model without it."
        )

    if not isinstance(entry, dict):
        raise refuse(f"must be a dictionary; got {type(entry).__name__}")
    status, exists = entry.get("status"), entry.get("maximum_exists")
    if not isinstance(status, str) or status not in STATUSES:
        raise refuse(f"has the status {status!r}, none of {list(STATUSES)}")
    if not (exists is None or isinstance(exists, bool)):
        raise refuse(
            f"must say true or false of maximum_exists; got {exists!r}"
        )
    for name, least in (("gap", 0.0), ("distance", 0.0), ("by", 0.0)):
        value = entry.get(name)
        good = isinstance(value, Real) and not isinstance(value, bool)
        if value is not None and not (
            good and math.isfinite(value) and value >= least
        ):
            raise refuse(f"has a {name} that is no number from 0: {value!r}")
    needed = {"proven": "gap", "peak": "distance", "beaten": "by"}.get(status)
    if needed is not None and entry.get(needed) is None:
        raise refuse(f"says {status!r} without its {needed}")
    settled = {"exists": True, "root": True, "none": False}
    if status in settled and exists is not settled[status]:
        raise refuse(f"says {status!r} and maximum_exists {exists!r}")
    if entry.get("params") not in (None, _NOT_KEPT):
        raise refuse(f"can say of params only that they are {_NOT_KEPT!r}")
    names = ("why", "region", "theorem")
    texts = {name: entry.get(name, "") for name in names}
    there_is = entry.get("exists_theorem")
    if not all(
        isinstance(text, str) for text in (*texts.values(), there_is or "")
    ):
        raise refuse("must have its why, region and theorems as text")
    return MaximumCheck(
        status,
        exists,
        gap=entry.get("gap"),
        by=entry.get("by"),
        distance=entry.get("distance"),
        params=entry.get("params"),
        exists_theorem=there_is,
        **texts,
    )


def restore_existence(model: Any, model_dict: dict) -> None:
    """Set on a restored ``model`` what :func:`existence_entry` wrote, and
    that it was restored (its data are most often not with it)."""
    exists = model_dict.get("maximum_exists")
    if exists is not None and not isinstance(exists, bool):
        raise ValueError(
            "The serialised 'maximum_exists' must be true or false; got "
            f"{exists!r}."
        )
    proof = model_dict.get("maximum_check")
    check = None if proof is None else _read_check(proof)
    short = model_dict.get("stopped_short", "")
    if short and short not in STOPPED_SHORT:
        raise ValueError(
            f"The serialised 'stopped_short' must be one of "
            f"{list(STOPPED_SHORT)}; got {short!r}."
        )
    try:
        model._read_back = True
        if short:
            model._stopped_short = short
        if check is not None:
            model._proof = check
        if exists is not None:
            why = str(model_dict.get("maximum_exists_why", ""))
            model._saved_existence = (exists, why)
    except AttributeError:
        # (a class that takes no attributes)
        pass
