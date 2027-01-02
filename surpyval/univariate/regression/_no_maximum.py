"""Whether a parametric regression's data have no maximum, told before the
search and with a proof.

A regression of the proportional hazards, proportional odds or accelerated
failure time family reads each unit's age through one number, linear in the
coefficients. So the data have no maximum where some direction of the
parameters lowers no unit's likelihood and raises one: the proof, and how
such a direction is found and checked, are in
:mod:`surpyval.utils.no_maximum_proof`. Here is what each family's number
is, what is said of data that are refused, and where a search starts that
the data do not refuse.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Collection
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._truncated_maximum import (
    own_end_proves_none,
)
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.parametric.fitters.runaway import search_derivatives
from surpyval.utils.aliases import canonical_name, is_own, ours_behind
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only,
    estimates_only_active,
    fit_anyway,
    fitted_anyway,
    late_entry_advice,
    maximum_warnings_quiet,
    reason_of,
    warn_as_of_ours,
)
from surpyval.utils.no_maximum_proof import (
    Model,
    Proof,
    Rows,
    one_age,
    prove,
    rows_of,
)
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.windowed_maximum_proof import windowed_proof

from ._held_logistic import outrun
from ._log_age import name_of_ours
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

#: The families whose ``z`` is linear in the numbers fitted, the law's
#: spread included, with the link of the units looked at once: ``y`` is the
#: log age where the baseline is a lifetime, the age where it is on the
#: whole line.
_LINEAR = {
    (PROPORTIONAL_HAZARD, "Weibull"): "cloglog",
    (PROPORTIONAL_HAZARD, "Gumbel"): "cloglog",
    (ACCELERATED_FAILURE_TIME, "Weibull"): "cloglog",
    (ACCELERATED_FAILURE_TIME, "LogNormal"): "probit",
    (ACCELERATED_FAILURE_TIME, "LogLogistic"): "logit",
    (PROPORTIONAL_ODDS, "Logistic"): "logit",
    (PROPORTIONAL_ODDS, "LogLogistic"): "logit",
}
_ON_THE_AGE = ("Gumbel", "Logistic", "Normal")
#: The spline baselines: ``z`` is linear in the log age and the numbers
#: fitted as in a Weibull's or LogLogistic's regression, and in more beside,
#: the inner knots' coefficients. So the directions of those are its own
#: too, along which the spline rises ever more steeply, by the same amount
#: everywhere (a rising spline goes on rising); but where there is none it
#: may have others, and no maximum is said to exist.
_SPLINE = "RoystonParmar"

#: The baselines that can gather around any one age, with a share of the
#: units on each side of it that does not go to 0 as they do: the parameter
#: that runs off as they gather and where to, and those to hold so that they
#: cannot (with one held, a law of three can gather by the others).
_UP, _DOWN = "grows without bound", "falls to 0"
_GATHER = {
    "Weibull": ("beta", _UP, ("beta",)),
    "LogNormal": ("sigma", _DOWN, ("sigma",)),
    "LogLogistic": ("beta", _UP, ("beta",)),
    "Normal": ("sigma", _DOWN, ("sigma",)),
    "Logistic": ("sigma", _DOWN, ("sigma",)),
    "Gumbel": ("sigma", _DOWN, ("sigma",)),
    "GumbelLEV": ("sigma", _DOWN, ("sigma",)),
    "Gamma": ("alpha", _UP, ("alpha",)),
    "Gompertz": ("shape", _UP, ("shape",)),
    "BirnbaumSaunders": ("alpha", _DOWN, ("alpha",)),
    "InverseGaussian": ("lam", _UP, ("lam",)),
    "ExpoWeibull": ("beta", _UP, ("beta", "mu")),
    "GeneralizedGamma": ("sigma", _DOWN, ("sigma", "Q")),
    "GeneralizedF": ("sigma", _DOWN, ("sigma", "Q", "P")),
    "RoystonParmar": ("gamma_1", _UP, ("gamma_1",)),
}

#: The baselines on whole counts that are the ranges, one count wide, of a
#: continuous regression, and that regression's baseline.
_ON_COUNTS = {
    (PROPORTIONAL_HAZARD, "DiscreteWeibull"): "Weibull",
    (PROPORTIONAL_HAZARD, "Geometric"): "Exponential",
}

#: The baselines whose log age has a log-concave density: an accelerated
#: failure time model's ``z``. (A proportional hazards or odds model's is a
#: Gumbel or a logistic, whatever the baseline.)
_LOG_CONCAVE = (
    "Weibull",
    "Exponential",
    "Rayleigh",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "GeneralizedGamma",
)


#: The baselines with one parameter, the log of a rate that a linear
#: predictor adds to (a Rayleigh's: that of the squared age).
_ONE_RATE = ("Exponential", "Rayleigh")


def refusal_wanted() -> bool:
    """Whether data with no maximum are to be refused: not inside
    :func:`~surpyval.utils.no_maximum.fit_anyway`, nor where the caller
    reads what a fit reached from its model
    (:func:`~surpyval.utils.no_maximum.quiet_maximum_warnings`,
    :func:`~surpyval.utils.no_maximum.estimates_only`), as a bootstrap does,
    which counts such a resample and keeps it at its limit."""
    return not (
        fitted_anyway() or maximum_warnings_quiet() or estimates_only_active()
    )


class Answer(NamedTuple):
    """What :func:`refuse_no_maximum` says of data it does not refuse."""

    #: Whether there is a maximum. (``False`` says nothing.)
    exists: bool = False
    #: Whether there is one and the units were each looked at once
    #: (``one_look_start``).
    looked_at_once: bool = False
    #: A negative log-likelihood that the fit has to be below: that of a law
    #: that none of the family is, where the data do not settle whether one
    #: of the family is better.
    to_beat: float | None = None


def _behind(fitter: Any) -> Any:
    """SurPyval's regression behind ``fitter``, one of the user's own class
    or of a distribution of their own; ``None`` where there is none."""
    ours = ours_behind(fitter.dist)
    if ours is None or ours.k != fitter.dist.k:
        return None
    behind = copy.copy(fitter)
    behind.__class__ = next(
        cls
        for cls in type(fitter).__mro__
        if cls.__module__.startswith("surpyval.")
    )
    behind.dist = ours
    return behind


def _or_told(refuse: Callable[..., Answer]) -> Callable[..., Answer]:
    """``refuse``, for a fitter that is not SurPyval's all through: refused
    only by what holds of any baseline in a regression of ours, and told,
    in a warning, where ours behind it would be refused."""

    @functools.wraps(refuse)
    def wrapper(fitter: Any, *args: Any, **kwargs: Any) -> Answer:
        if is_own(fitter):
            return refuse(fitter, *args, **kwargs)
        ours, answer = _behind(fitter), Answer()
        if type(fitter).__module__.startswith("surpyval."):
            answer = refuse(fitter, *args, **kwargs)
        if ours is not None:
            try:
                refuse(ours, *args, **kwargs)
            except NoFiniteMaximumError as refusal:
                known = (
                    "in this regression the likelihood has no maximum on "
                    f"this data: {reason_of(str(refusal))}"
                )
                theirs = fitter._repr_name()
                law = canonical_name(ours.dist)
                warn_as_of_ours(law, known, theirs, "model")
        return answer

    return wrapper


# -- the refusal --------------------------------------------------------------


def read_rows(
    data: Any,
    Z: npt.NDArray,
    support: Any,
    counts: bool = False,
    **exact: Any,
) -> Rows:
    """The :class:`~surpyval.utils.no_maximum_proof.Rows` of ``data`` with
    the covariates ``Z`` (and what ``rows_of`` takes of their ``exact``
    values). Of whole ``counts``, a failure is between the one before and
    its own."""
    size = len(data.c)
    low, high = np.full(size, -np.inf), np.full(size, np.inf)
    low[data.mask_o] = high[data.mask_o] = data.x_o
    if counts:
        low[data.mask_o] -= 1.0
    low[data.mask_r] = data.x_r
    high[data.mask_l] = data.x_l
    low[data.mask_i], high[data.mask_i] = data.x_il, data.x_ir
    t = np.asarray(data.t, dtype=float)
    start = float(support[0])
    return rows_of(
        low,
        high,
        Z,
        data._likelihood_counts(),
        opens=t[:, 0],
        closes=t[:, 1],
        start=-np.inf if np.isnan(start) else start,
        **exact,
    )


def truncated_answer(rows: Rows, model: Model) -> Proof | None:
    """What the tests made for units seen through windows prove of the data
    (:func:`~surpyval.utils.windowed_maximum_proof.windowed_proof`), or
    ``None`` where they say no more than
    :func:`~surpyval.utils.no_maximum_proof.prove`."""
    return windowed_proof(model, rows) if rows.windows else None


#: A Gompertz's proportional hazards, on failures and running units watched
#: from the start. The log hazard is ``w = a + s x + gamma'Z``, with a shape
#: ``s`` of either sign, and the log-likelihood the failures' ``w`` less the
#: integral of ``exp(w)`` over each unit's time: concave. Along a direction
#: ``(da, ds, dgamma)`` it never falls only if ``dw`` is 0 at each failure
#: and at most 0 over all of each unit's time. With ``ds >= 0`` that is so
#: where it is at most 0 at the end of the time, which is what
#: ``no_maximum_proof`` looks for with the age itself for ``y``. With ``ds <
#: 0`` a failure's ``dw`` would be above 0 before it. And such a direction
#: raises it, as the integral falls. Without one there is a maximum.
#: (Held coefficients only add a number to each ``w``.)
_GOMPERTZ_WATCHED = Model(True, True, False, True, concave=True)


def _model_of(
    kind: str, name: str, fitter: Any, fixed: dict, rows: Rows
) -> Model:
    """What a fit of the family ``kind`` with the baseline ``name`` is free
    to move."""
    from ._fit_skeleton import origin_entry

    entry = origin_entry(kind, fitter.dist)
    names = list(fitter.param_map)
    constant = entry is not None and not any(
        names[i] in fixed for i in entry[0]
    )
    free = constant and not any(name in fixed for name in names)
    if free and (kind, name) == (PROPORTIONAL_HAZARD, "Gompertz"):
        watched = not rows.windows and not np.any(rows.has_high & ~rows.exact)
        if watched:
            return _GOMPERTZ_WATCHED
    given = any(value != 0 for key, value in fixed.items())
    link = _LINEAR.get((kind, name))
    spread = free and (link is not None or name == _SPLINE)
    log = not np.isneginf(rows.start)
    if kind == ACCELERATED_FAILURE_TIME:
        # A coefficient held at a value is worth ``b`` times it in ``z``
        spread = spread and not given
        if link is None and free and not given and name in _GATHER:
            # Gathered where every unit's own age is the same
            spread = bool(rows.exact.any())
        log = True
    return Model(
        constant,
        spread,
        log,
        kind != ACCELERATED_FAILURE_TIME or name in _LOG_CONCAVE,
        concave=free
        and not given
        and (
            link is not None
            or (name in _ONE_RATE and kind != PROPORTIONAL_ODDS)
        ),
        link=link,
    )


def _refuse_own_end(dist: Any, data: Any, fixed: dict) -> None:
    """Refuse data in which a failure at the very end of its own window
    proves that the likelihood of the baseline ``dist`` alone has no upper
    limit (``own_end_proves_none``). With every coefficient at 0 each unit
    has the baseline's own law, so the regression has those likelihoods too.
    (Not so with a coefficient held at another value.)"""
    if any(value != 0 for value in fixed.values()):
        return
    refusal = own_end_proves_none(dist, data)
    if refusal is not None:
        raise NoFiniteMaximumError(
            refusal + " (No covariate changes that: with every coefficient "
            "at 0, each unit has that law.)"
        )


@_or_told
def refuse_no_maximum(
    fitter: Any,
    kind: str | None,
    data: Any,
    Z: npt.NDArray,
    fixed: dict,
    pmap: dict,
    per_column: bool,
    origin: npt.NDArray | None,
    penalised: Collection[int] = (),
    words: Words | None = None,
) -> Answer:
    """Refuse (:class:`NoFiniteMaximumError`) data proven to have no maximum
    under the regression ``fitter`` of the family ``kind``, saying what runs
    off and what to do.

    ``Z`` are the covariates as given, ``pmap`` the coefficients' names and
    columns, and ``fixed`` the parameters held (an aliased coefficient
    among them), whose columns are left out. ``origin`` is where the
    covariates are measured from, where the baseline cannot take a constant
    in and is kept at their means (``center=True``).

    ``penalised`` are the columns that a penalty holds back, of a fit with
    one (``words`` are then :data:`UNPENALISED`). A direction that moves the
    other coefficients and the baseline alone costs nothing, and where no
    unit's likelihood falls along it, whatever the coefficients it starts
    from, there is no maximum. Nothing else is asked of such a fit.

    Returns what else was found (:class:`Answer`)."""
    if (
        kind
        not in (
            PROPORTIONAL_HAZARD,
            PROPORTIONAL_ODDS,
            ACCELERATED_FAILURE_TIME,
        )
        or not per_column
    ):
        return Answer()
    words = COVARIATES if words is None else words
    if not any(key in fixed for key in fitter.param_map):
        _refuse_own_end(fitter.dist, data, fixed)
    name = name_of_ours(fitter.dist)
    counts = bool(getattr(fitter.dist, "discrete", False))
    shown = canonical_name(fitter.dist) or ""
    if counts:
        # A failure on count k is one between k - 1 and k of a life with the
        # same survival at the counts
        name = _ON_COUNTS.get((kind, name), "")
    names = sorted(pmap, key=pmap.__getitem__)
    free = [
        j
        for j in range(Z.shape[1])
        if names[j] not in fixed and j not in penalised
    ]
    Zf = Z[:, free]
    if origin is not None:
        Zf = Zf - origin[free]
    rows = read_rows(data, Zf, fitter.dist.support, counts=counts)
    if not rows.exact.size:
        return Answer()
    model = _model_of(kind, name, fitter, fixed, rows)
    if (
        name in _GATHER
        and not any(key in fixed for key in fitter.param_map)
        and one_age(rows)
    ):
        raise NoFiniteMaximumError(_at_one_age(name, rows, words, shown=shown))
    if (
        kind == ACCELERATED_FAILURE_TIME
        and np.isneginf(rows.start)
        and np.any(np.where(rows.has_low, rows.low, rows.high) <= 0)
    ):
        # A longer life takes an age below 0 further down: no one direction
        # of ``z`` is right for every unit
        return Answer()
    called = [names[j] for j in free]
    if penalised:
        model = model._replace(spread=False, concave=False)
        _refuse(prove(rows, model), called, shown, rows, words)
        return Answer()
    proof = truncated_answer(rows, model) or prove(rows, model)
    _refuse(proof, called, shown, rows, words)
    if rows.windows and "beta" in fixed and (kind, name) in _LOG_LOGISTIC:
        shape = float(fixed["beta"])
        from_origin = Z if origin is None else Z - origin
        moved = outrun(data, from_origin, free, shape, model.constant)
        if moved is not None:
            runs = [called[j] for j in np.flatnonzero(moved)]
            raise NoFiniteMaximumError(_outrun_message(runs, shape))
    once = not (rows.windows or np.any(rows.has_low & rows.has_high))
    once = once and not counts
    return Answer(
        proof.exists,
        proof.exists and once and model.link is not None,
        proof.to_beat,
    )


#: The families whose units' odds of having failed are the baseline's, at
#: another age or times a number, where that is a log-logistic law.
_LOG_LOGISTIC = {
    (PROPORTIONAL_ODDS, "LogLogistic"),
    (ACCELERATED_FAILURE_TIME, "LogLogistic"),
}


def _outrun_message(runs: list[str], shape: float) -> str:
    """What is said where more units failed than a log-logistic law of the
    ``shape`` held can let fail, the coefficients ``runs`` running off with
    its scale (``_held_logistic``)."""
    how = "every life shrinks"
    if runs:
        listed = ", ".join(repr(run) for run in runs)
        several = len(runs) > 1
        how = (
            f"the coefficient{'s' if several else ''} of {listed} "
            f"grow{'' if several else 's'}"
        )
    return (
        "No finite maximum: of units still running when they entered (tl), "
        f"at the age l, a LogLogistic law with beta held at {shape:g} lets no "
        f"more than 1 - (l / x)**{shape:g} fail by the age x. More of these "
        f"did, so the likelihood keeps increasing as {how} without end. "
        "Leave beta free, or hold it at a larger value."
    )


#: The laws an accelerated life model's ``z`` is linear in every number
#: fitted for, with the link of the units looked at once: of a life model
#: whose log life is a sum of its terms, and of one whose life is.
_LIFE_LINKS = {
    True: {"Weibull": "cloglog", "LogNormal": "probit"},
    False: {"Normal": "probit", "Logistic": "logit", "Gumbel": "cloglog"},
}


#: Where the life models whose form is known are: one derived from them
#: elsewhere may have a life of its own.
LIFE_MODELS_HERE = "surpyval.univariate.regression.accelerated_life."


@_or_told
def refuse_no_maximum_life(fitter: Any, data: Any, fixed: dict) -> Answer:
    """:func:`refuse_no_maximum` for an accelerated life model ``fitter``,
    of a distribution and a life model whose log life, or life, is a sum of
    terms (``LifeModel._linear_form``): those are the covariates.

    Of a life model with another form nothing is proven, nor of a life that
    is itself a sum and has to stay above 0: a direction can end there."""
    life = fitter.life_model
    form = life._linear_form()
    name = name_of_ours(fitter.dist)
    link = None if form is None else _LIFE_LINKS[form.of_log].get(name)
    if (
        form is None
        or not type(life).__module__.startswith(LIFE_MODELS_HERE)
        or (link is None and not form.of_log)
    ):
        return Answer()
    stress = np.asarray(data.Z, dtype=float)
    held = {key for key in fixed if key != fitter.life_parameter}
    free = [j for j, (key, _) in enumerate(form.terms) if key not in held]
    constant = form.constant not in held
    exact = np.empty((len(stress), len(free)), dtype=object)
    Z, logs = np.empty(exact.shape), []
    for k, j in enumerate(free):
        how, column = form.terms[j][1], stress[:, j]
        # (of two stresses, any two numbers do for a constant and a slope)
        logs.append(how == "log" and (np.unique(column).size > 2))
        numbers = [Fraction(repr(s)) for s in column.tolist()]
        if how == "inverse":
            numbers = [1 / s for s in numbers]
        exact[:, k] = numbers
        Z[:, k] = np.log(column) if logs[-1] else exact[:, k].astype(float)
    times = None
    if form.power:
        times = np.empty(len(stress), dtype=object)
        times[:] = [
            Fraction(repr(s)) ** -form.power for s in stress[:, 0].tolist()
        ]
    rows = read_rows(
        data, Z, fitter.dist.support, exact_Z=exact, logs=logs, times=times
    )
    if not rows.exact.size:
        return Answer()
    given = any(fixed[key] != 0 for key in held)
    searched = constant and not held & set(fitter.param_map) and not given
    spread = searched and link is not None
    if searched and link is None and name in _GATHER:
        # The law gathers where the life model takes every unit's own age
        ages = np.where(rows.has_low, rows.low, rows.high)
        spread = bool(rows.exact.any() and np.all(ages > 0))
    model = Model(
        constant,
        spread,
        form.of_log,
        concave=searched and (link is not None or name == "Exponential"),
        link=link,
    )
    proof = truncated_answer(rows, model) or prove(rows, model)
    shown = canonical_name(fitter.dist) or ""
    _refuse(proof, [form.terms[j][0] for j in free], shown, rows, LIFE)
    return Answer(proof.exists, to_beat=proof.to_beat)


class Words(NamedTuple):
    """How a kind of model is spoken of when its data are refused."""

    #: What runs off, one and several.
    one: str = "coefficient of"
    several: str = "coefficients of"
    #: Why, and what to do.
    because: str = (
        "a covariate separates the failures from the units still running, "
        "as a group in which nothing failed does"
    )
    instead: str = (
        "Merge the group with another, leave the covariate out, or fit "
        "with a penalty (penalizer=0.1, say), which keeps the coefficients "
        "finite."
    )
    #: What tells the units apart, and what to do with too much of it.
    them: str = "the covariates"
    fewer: str = "leave covariates out, "
    #: What to do about parameters of the law that run off: give them values
    #: (``{held}`` in words, ``{fixed}`` as the fit takes them).
    give: str = "give {held} ({fixed})"
    #: To give the law's spread a value.
    hold: str = "fix the law's shape or scale (fixed={...})"
    #: What to do where laws of different spreads fit equally well: one
    #: parameter less than the law has is enough, the last taking the shares.
    level: str = (
        "fix every parameter of the law but its location or scale "
        "(fixed={...})"
    )


COVARIATES = Words()
#: A fit with a penalty, which holds no parameter.
PENALISED = Words(give="leave the penalty out and give {held} ({fixed})")
#: What to do in a fit whose penalty leaves such a coefficient alone.
PENALISE_IT = (
    "Give it a penalizer above 0, which keeps the coefficient finite, or "
    "leave the covariate out."
)
UNPENALISED = Words(
    instead=PENALISE_IT,
    give="leave the penalty out and give {held} ({fixed})",
    hold="leave the penalty out and fix the law's shape or scale "
    "(fixed={...})",
)
#: A distributional fit, whose covariates can move those parameters too.
_NO_COVARIATES = "give {held} ({fixed}) and no covariates (covariates=)"
DISTRIBUTION = Words(
    give=_NO_COVARIATES,
    level="fix every parameter of the law but its location or scale "
    "(fixed={...}) and give them no covariates (covariates=)",
)
#: One in which a share of the units never fails, or fails at once: the
#: share and the law of the others can stand in for each other. (Of lives
#: that fail too rarely a share that never fails cannot be above 0, and of
#: those that fail too often one that fails at once.)
SHARED_OUT = Words(
    level="fix every parameter of the law of the lives (fixed={...}), at "
    "values that allow the share of each group that failed, and give them no "
    "covariates (covariates=)"
)
PENALISED_DISTRIBUTION = Words(
    give="leave the penalty out and " + _NO_COVARIATES
)
#: A frailty fit, which holds none either.
FRAILTY = Words(
    give="use a baseline with no shape of its own, such as the Exponential",
    hold="use a baseline with no shape of its own, such as the Exponential",
)
#: A regression whose fit takes no penalty.
NO_PENALTY = Words(
    instead="Merge the group with another, or leave the covariate out."
)
LIFE = Words(
    "life-model parameter",
    "life-model parameters",
    "the stress separates the failures from the units still running, as "
    "where the units of one stress alone failed",
    "Test until units fail at another stress, or give the parameter a "
    "value (fixed={...}).",
    "the stresses",
    "",
)


#: Why a coefficient runs off where no unit is running.
_ONLY_FOUND_FAILED = (
    "every unit of a group was found failed and none is known to have been "
    "running at any age, so the shorter its lives the better the fit"
)
RATE = Words(
    because=(
        "every unit of a group was found failed and none is known to have "
        "been running at any age, so any higher hazard fits it better"
    ),
    instead=(
        "Give an age at which some of its units were still running (c=1), "
        "or between which they failed (c=2), merge the group with another, "
        "or leave the covariate out."
    ),
)


def _refuse(
    proof: Proof,
    names: list[str],
    name: str,
    rows: Rows,
    words: Words = COVARIATES,
) -> None:
    """Refuse data that ``proof`` says have no maximum, the coefficients of
    the columns being ``names`` and the baseline ``name``."""
    if not proof.why:
        return
    runs = []
    if proof.moved is not None and proof.why == "covariates":
        # (a column with no name is not a covariate's)
        runs = [names[j] for j in np.flatnonzero(proof.moved) if names[j]]
    raise NoFiniteMaximumError(
        _message(
            runs, name, rows, proof.why, words, _running_ones_move(proof, rows)
        )
    )


def _running_ones_move(proof: Proof, rows: Rows) -> bool:
    """Whether the direction of ``proof`` gives units still running longer
    lives. Where it moves none of them, no covariate separates them from the
    failures."""
    if rows.runs is None or proof.along is None or not rows.runs.any():
        return rows.running
    along = np.asarray(proof.along, dtype=float)
    shift = np.abs(along[0] + rows.Z @ along[2:])
    return bool(np.any(shift[rows.runs] > 1e-9 * np.max(shift)))


def refuse_separated(
    rows: Rows,
    constant: bool,
    names: list[str],
    words: Words = COVARIATES,
    windows: bool = False,
    law: str = "",
) -> None:
    """Refuse data in which the covariates of one of a model's parameters
    separate the units (:class:`NoFiniteMaximumError`), for a model whose
    units all live longer, or all shorter, as that parameter's linear
    predictor rises: the columns of ``rows.Z``, with ``constant`` where the
    parameter itself is free, and the coefficients called ``names``.

    This is the direction of :func:`refuse_no_maximum` with everything else
    held where it is, so it needs nothing of the law but that order. It is
    not known to hold for units seen through windows, and nothing is said of
    them, unless ``windows``: the predictor then moves every age of a unit by
    the same amount, on a scale on which the law has a log-concave density
    (a proportional hazards model's).

    ``law`` names a law whose spread is free too, of the log of the age (a
    Weibull): the direction may then move it with the coefficients. Without
    windows only."""
    if windows or not rows.windows:
        free = bool(law) and not rows.windows
        proof = prove(rows, Model(constant, spread=free))
        _refuse(proof, names, law, rows, words)


def covariates_separate(
    data: Any, free: Collection[int], support: Any
) -> bool:
    """Whether some mix of the ``free`` columns of the covariates is the same
    at every failure and on one side of that at every other unit, and not the
    same at all of them: a coefficient that runs off is then told why.
    (``False`` is that none was shown.)"""
    Z = np.asarray(data.Z, dtype=float)
    # (a multiplier of the user's own can have more coefficients)
    Z = Z[:, [j for j in free if j < Z.shape[1]]]
    rows = read_rows(data, Z, support)
    return prove(rows, Model(constant=True, spread=False)).why == "covariates"


def refuse_unlimited_rate(
    data: Any,
    Z: npt.NDArray,
    origin: npt.NDArray,
    constant: bool,
    names: list[str],
) -> bool:
    """Refuse data for which some constant hazards ``rate + beta'Z`` rise
    without limit (:class:`NoFiniteMaximumError`): an additive hazards
    model with a constant baseline, whose rate is the hazard at the
    covariates ``origin`` and is free to move with ``constant``. ``Z`` are
    the columns free to move, called ``names``.

    A row's likelihood rises with its hazard for ever where it says only
    that the unit had failed by an age, and falls to 0 where it gives an
    age at which the unit was still running, an exact failure's among them.
    So the direction looked for leaves the hazard of the second kind where
    it is and lowers no other: none of the first kind, nor that of a row
    that says nothing (found failed by the end of its window), nor the rate.
    Each hazard along it is no lower than it was, so it stays inside the
    model, and each row's likelihood is no lower: there is no maximum if one
    of the first kind moves. This is as true in windows, as an Exponential's
    share of its window below a point rises with its rate.

    Returns whether the hazards are proven not to run off: every direction
    that stays in the model for ever then moves none of them, or takes the
    likelihood of some row to 0."""
    rows = read_rows(data, Z, (0.0, np.inf))
    found = rows.has_high & ~rows.has_low
    # The hazard of every row and the rate, as units found failed: none may
    # fall. (A row in a window says no more than its kind does.)
    size, held = len(rows.n), np.vstack([origin, np.unique(Z, axis=0)])
    still = np.r_[rows.has_low, np.zeros(len(held), dtype=bool)]
    every = rows_of(
        np.where(still, 1.0, 0.0),
        np.ones(size + len(held)),
        np.vstack([rows.Z, held]),
    )
    proof = prove(every, Model(constant, spread=False, concave=True))
    if proof.along is None:
        # (a failure at the very age its unit entered is fitted ever better
        # by a rising hazard)
        return proof.exists and not np.any(
            rows.exact & (rows.low <= rows.opens)
        )
    by = every.Z[:size] @ proof.along[2:] + proof.along[0]
    if np.any(by[found] > 1e-9 * np.max(np.abs(by))):
        _refuse(proof, names, "", rows, RATE)
    return False


class Shares(NamedTuple):
    """Data that say no more than which share failed at each look, a group
    at one age (:func:`shares_alone`)."""

    #: The negative log-likelihood of the shares seen, which no law is below.
    neg_ll: float
    #: How many looks there are.
    looks: int
    rows: Rows
    #: Whether some group was looked at at more than one age.
    again: bool = False
    #: The covariates, the entry and the age of each look, a row for each,
    #: and the share that had failed.
    at: npt.NDArray = np.zeros((0, 2))
    share: npt.NDArray = np.zeros(0)

    def level_at(self, fun: Callable, x: npt.NDArray) -> bool:
        """Whether some fit gives each look its share, with parameters to
        spare: then there is a whole curve of such fits. ``fun`` is the
        negative log-likelihood that was searched and ``x`` where the
        search stopped."""
        return np.size(x) > self.looks and self._reached(fun, x)

    def best_at(self, fun: Callable, x: npt.NDArray) -> bool:
        """Whether some fit does with as many parameters as there are looks:
        it is then a maximum, as no law gives the data more than their
        shares, and no other is next to it."""
        return np.size(x) == self.looks and self._reached(fun, x)

    def _reached(self, fun: Callable, x: npt.NDArray) -> bool:
        """Whether some fit near ``x`` gives each look its share, with the
        parameters moving the shares all ways.

        That a fit is close to the shares is not enough: a regression that
        cannot give the looks their shares can come within 1e-7 of them,
        and has one best fit there. So steps are taken towards the shares
        (Newton's, in as many directions as there are looks; near the
        shares the likelihood bends in no other), and they have to arrive,
        to the rounding of the likelihood. Where they do, with the full rank,
        one for each look, the parameters that keep the shares are a smooth
        curve or surface, or a point, by the implicit function theorem.

        A model that ends a hair short of the shares, by less than that
        rounding, passes for one that has them. It has one best fit, which
        the likelihood does not tell from laws of other spreads: a
        distributional Weibull 6e-13 short has a curvature of 4e-7."""
        at = np.asarray(x, dtype=float)
        near = ARRIVED * (1.0 + abs(self.neg_ll))
        with np.errstate(all="ignore"):
            value = float(fun(at))
            for _ in range(30):
                found = search_derivatives(fun, at)
                if found is None or not np.all(np.isfinite(found[0])):
                    return False
                H, g = found
                size = np.sqrt(np.abs(np.diag(H)))
                size = np.where(size > 0, size, 1.0)
                bend, ways = np.linalg.eigh(H / np.outer(size, size))
                bend, ways = bend[-self.looks :], ways[:, -self.looks :]
                full = bool(bend[0] > 1e-8 * bend[-1])
                if value - self.neg_ll <= near:
                    return full
                if not full:
                    return False
                step = -(ways @ ((ways.T @ (g / size)) / bend)) / size
                for _ in range(20):
                    ahead = float(fun(at + step))
                    if ahead < value:
                        break
                    step = 0.5 * step
                else:
                    return False
                at, value = at + step, ahead
        return False


#: How near the likelihood of the shares, as a part of it, is at them. (Over
#: 179 data sets drawn at random, the steps of those that got to the shares
#: ended within 4e-15. How near a model that cannot have them can come has no
#: limit: :meth:`Shares.level_at`.)
ARRIVED = 1e-13


def shares_alone(data: Any, support: Any) -> Shares | None:
    """What the likelihood of ``data`` comes to where all that is known of
    each unit is whether it failed in the stretch that it was watched over,
    from the start or from a late entry. The units with the same covariates
    and stretch are a look: its likelihood goes by the chance of failing there
    alone, and is highest at the share that did. ``None`` for any other data,
    and for shares that no law gives: all or none of a look, or of a group
    looked at at several ages no more by the later one (that is a limit at
    most: the law steepens without end). Nor is anything said of a group
    looked at at several ages from several entries."""
    if np.any(data.mask_o):
        return None
    return _shares_of(
        read_rows(data, np.asarray(data.Z, dtype=float), support)
    )


def _shares_of(rows: Rows) -> Shares | None:
    """:func:`shares_alone` of ``rows``."""
    failed = rows.has_high
    if (
        not failed.size
        or np.any(rows.exact | (failed & rows.has_low))
        or np.any(rows.closes < np.inf)
    ):
        return None
    ends = np.where(failed, rows.high, rows.low)
    seen = np.column_stack([rows.Z, rows.opens, ends])
    looks, look = np.unique(seen, axis=0, return_inverse=True)
    look = np.ravel(look)
    every = np.bincount(look, rows.n)
    some = np.bincount(look, rows.n * failed)
    if np.any(some == 0) or np.any(some == every):
        return None
    share = some / every
    # (sorted by the group, the entry and then the age)
    same = np.all(looks[1:, :-2] == looks[:-1, :-2], axis=1)
    if np.any(same & (looks[1:, -2] != looks[:-1, -2])):
        return None
    if np.any(same & (np.diff(share) <= 1e-9)):
        return None
    value = some @ np.log(share) + (every - some) @ np.log1p(-share)
    again = len(np.unique(rows.Z, axis=0)) < len(looks)
    return Shares(-float(value), len(looks), rows, again, looks, share)


def refuse_level(
    data: Any,
    dist: Any,
    fun: Callable,
    x: npt.NDArray,
    words: Words = COVARIATES,
) -> bool:
    """Refuse a fit that reaches the highest likelihood there is as others
    do too (:meth:`Shares.level_at`), whatever its regression and baseline
    ``dist``: the ``prove`` of the laws whose ``z`` is linear says so before
    the search, and of the others the search of ``fun`` has to have come
    near one that does, at ``x``. Where a refusal is not wanted, returns
    that it is so."""
    shares = shares_alone(data, dist.support)
    if shares is None or not shares.level_at(fun, x):
        return False
    if refusal_wanted():
        name = canonical_name(dist) or str(dist.name)
        raise NoFiniteMaximumError(
            _few_looks(shares.looks, np.size(x))
            if shares.again
            else _message([], name, shares.rows, "level", words)
        )
    return True


def _few_looks(looks: int, free: int) -> str:
    """What is said of a level likelihood of units looked at at several ages,
    but too few for the parameters."""
    return (
        f"No single best fit: the units were looked at {looks} times in all "
        "(each group at each age counts once), and a model of "
        f"{free} free parameters gives each look the share that failed by "
        "then in many ways, all as likely. Look at units at more ages, or "
        "give a parameter a value (fixed={...})."
    )


def shares_reached(
    data: Any, dist: Any, fun: Callable, x: npt.NDArray
) -> float | None:
    """How far the fit ``x`` is from the highest likelihood there is, where
    it is proven to be a maximum by reaching that (:meth:`Shares.best_at`),
    else ``None``."""
    shares = shares_alone(data, dist.support)
    if shares is None or not shares.best_at(fun, x):
        return None
    short = max(0.0, float(fun(x)) - shares.neg_ll) + 1e-9
    return short if short <= PROVEN_WITHIN else None


def refuse_separated_share(
    more: npt.NDArray,
    Z: npt.NDArray,
    names: list[str],
    words: Words = COVARIATES,
) -> None:
    """:func:`refuse_separated` for a share of the units (those that can
    ever fail, those that fail at 0), whatever the rest of the model: the
    likelihood of ``more`` of the rows rises with it, and that of the others
    falls or does not move. Nothing is said where all are of one kind: the
    share itself then runs to its end, which the fit says in its own
    words."""
    if not more.any() or more.all():
        return
    # as units looked at once at one age, ``more`` of them found failed
    low, high = np.where(more, 0.0, 1.0), np.where(more, 1.0, np.inf)
    refuse_separated(rows_of(low, high, Z), True, names, words)


def _at_one_age(
    name: str,
    rows: Rows,
    words: Words = COVARIATES,
    failures: str = "every failure",
    cured: bool = False,
    shown: str = "",
) -> str:
    """What is said of data that one age explains: which, what of the law
    runs off as it gathers there, and what to do. ``shown`` is the
    baseline's own name, where ``name`` is the continuous law that has
    its survival at the counts."""
    shown = shown or name
    if not np.any(rows.has_high) or not (cured or np.any(rows.has_low)):
        return _message([], shown, rows, "one age", words)
    param, runs, hold = _GATHER[name]
    listed = " and ".join(", ".join(hold).rsplit(", ", 1))
    held = f"{listed} {'a value' if len(hold) == 1 else 'values'}"
    fixed = ", ".join(f"'{key}': ..." for key in hold)
    age = "age"
    if shown != name:
        # (count k is the interval from k - 1 to k)
        age = "count"
        first = np.max(rows.low[rows.has_low]) + 1
        last = np.min(rows.high[rows.has_high])
        if first == last:
            sure = bool(np.all(rows.low[rows.has_high] + 1 == last))
            where = f"{'is' if sure else 'can have been'} on count {last:g}"
        else:
            where = f"can have been on one count, from {first:g} to {last:g}"
    elif rows.exact.any():
        sure = np.array_equal(rows.has_high, rows.exact)
        where = f"{'is' if sure else 'can have been'} at the age "
        where += f"{rows.low[rows.exact][0]:g}"
    else:
        where = "can have been at one age, "
        high = f"{np.min(rows.high[rows.has_high]):g}"
        if np.any(rows.has_low):
            low = f"{np.max(rows.low[rows.has_low]):g}"
            where += f"between {low} and {high}"
        else:
            where += f"{high} or before"
    if not cured:
        # (else it is one of those that never fail)
        where += ", and no unit is known to have been running after it"
    return (
        f"No finite maximum: {_open_ended(rows)}"
        f"{failures} {where}, so the likelihood keeps "
        f"increasing as the {shown} baseline's {param} {runs}: the law "
        f"tightens around that {age}. Take failures at other {age}s, or "
        + words.give.format(held=held, fixed=f"fixed={{{fixed}}}")
        + "."
    )


def _open_ended(rows: Rows) -> str:
    """How the ranges of ``rows`` are to be read where some share an end with
    the window their unit was seen through: a law that gathers beyond it gives
    the unit all its chance too."""
    if not rows.shares:
        return ""
    return (
        "counting a range as open at an end that it shares with its window "
        "(tl, tr), "
    )


def _message(
    runs: list[str],
    name: str,
    rows: Rows,
    why: str,
    words: Words = COVARIATES,
    running: bool = True,
) -> str:
    """What is said of data with no maximum: why there is none and what to
    do. ``running``: whether what runs off gives units still running longer
    lives (:func:`_running_ones_move`)."""
    start = "No finite maximum: "
    if not np.any(rows.has_high):
        none = "no unit failed"
        if rows.shares:
            none = _open_ended(rows) + "no unit is known to have failed"
        return (
            f"{start}{none}, so the likelihood keeps increasing as "
            "every life grows without bound. A fit needs a failure. For a "
            "lower bound on the life of a Weibull or Exponential whose shape "
            "is known, use surpyval.weibayes(x, c, n, beta=...)."
        )
    if not np.any(rows.has_low):
        return (
            f"{start}{_open_ended(rows)}"
            "every unit was found failed and none is known to have been "
            "running at any age, so the likelihood keeps increasing as "
            "every life shrinks. Give an age at which some units were still "
            "running (c=1), or between which they failed (c=2)."
        )
    if why == "covariates" and runs:
        one = len(runs) == 1
        listed = ", ".join(repr(run) for run in runs)
        because, instead = f" ({words.because})", words.instead
        if not running and words is not RATE:
            # (none that is running is separated from the failures)
            because = "" if rows.windows else f" ({_ONLY_FOUND_FAILED})"
            if words is LIFE:
                instead = (
                    "Give an age at which some of its units were still "
                    "running (c=1), or between which they failed (c=2), or "
                    "give the parameter a value (fixed={...})."
                )
        return (
            f"{start}the likelihood keeps increasing as the "
            f"{words.one if one else words.several} {listed} "
            f"grow{'s' if one else ''} without bound, so there is no best "
            f"estimate{because}. {instead}"
        )
    if why == "flat":
        return (
            f"{start}each unit was looked at once, and those found failed "
            f"were no older than those still running once {words.them} are "
            f"allowed for, so the likelihood keeps increasing as the {name} "
            "law spreads out until the age does not matter. Fit the share "
            f"that failed with BinomialRegression, or {words.hold}."
        )
    if why == "late":
        rate = "a constant rate"
        if name not in _ON_THE_AGE:
            rate = "a rate that falls as one over the age"
        advice = late_entry_advice("watched from the start", words.hold)
        return (
            f"{start}every unit entered late, and the failures came no later "
            f"than at {rate} once {words.them} are allowed for, so the "
            f"likelihood keeps increasing as the {name} law spreads out "
            f"without end. {advice}."
        )
    if why == "entered":
        return (
            f"{start}every unit found failed was watched from the start and "
            "every unit still running entered late, so nothing tells how "
            f"many last, and the likelihood keeps increasing as the {name} "
            "law spreads out and most units fail before any entered. Give "
            "units watched from the start that were still running at some "
            "age (c=1), or failures among those that entered late, or "
            f"{words.hold}."
        )
    if why == "window":
        law = "an exponential of the age"
        if name not in _ON_THE_AGE:
            law = "a power of the age"
        return (
            f"{start}inside the windows that the units were seen through (tl "
            f"and tr) the failures are spread at least as widely as under "
            f"{law}, once {words.them} are allowed for, so the "
            f"likelihood keeps increasing as the {name} law spreads out and "
            "moves away without end. Give units seen through wider windows, "
            f"or {words.hold}."
        )
    if why == "end":
        return (
            f"{start}the failures lie where their windows (tl and tr) come "
            f"nearest to one age, once {words.them} are allowed for, some at "
            "the very end of a window, so the likelihood keeps increasing as "
            f"the {name} law moves past them. Give failures inside their "
            f"windows, or {words.hold}."
        )
    if why == "touch":
        return (
            f"{start}the ranges in which the units failed only touch at one "
            f"age, so the likelihood keeps increasing as the {name} law "
            "tightens about it without end. Give failures known more closely, "
            f"at different ages, or {words.hold}."
        )
    if why == "level":
        # there is a highest likelihood, and laws of every spread reach it
        same = (
            f"the age and {words.them} cannot be told apart (as where the "
            "units of each group were all looked at at one age)"
        )
        fewer = words.fewer
        if rows.windows:
            same = (
                "the units of each group were all watched over one and the "
                "same stretch, and all that is known is which of them failed "
                "in it"
            )
            fewer = ""
        return (
            f"No single best fit: {same}, so {name} laws of different spreads "
            "fit equally well. Look at units of a group at more than one age, "
            f"{fewer}or {words.level}."
        )
    if np.any(rows.exact):
        what = f"{words.them} and one law reproduce every failure age exactly"
    elif not rows.running:
        # (none is running: the law can close on an age in every range)
        what = (
            f"{_open_ended(rows)}"
            f"one age, moving with {words.them} as the model lets it, lies "
            "in the range in which each unit failed"
        )
    else:
        what = (
            f"{_open_ended(rows)}"
            f"the ages and {words.them} together separate the units found "
            "failed from those still running"
        )
    return (
        f"{start}{what}, so the likelihood keeps increasing as the {name} "
        "law tightens without end. Give more failures at different ages, "
        f"{words.fewer}or {words.hold}."
    )


# -- the start ----------------------------------------------------------------


def one_look_start(
    kind: str, name: str, data: Any, Z: npt.NDArray, free: list[int]
) -> npt.NDArray | None:
    """The parameters of the highest likelihood of units each looked at
    once, where :func:`refuse_no_maximum` has found that there is one: a
    binomial regression on the constant, the age and the ``free`` columns
    of ``Z`` is the same likelihood in other terms. ``None`` where it does
    not come out. (The regression's own search starts there, and judges
    it.)"""
    from surpyval.univariate.binomial_regression import fit_glm

    link = _LINEAR[kind, name]
    failed = np.asarray(data.mask_l, dtype=bool)
    x = np.zeros(failed.size)
    x[data.mask_l], x[data.mask_r] = data.x_l, data.x_r
    n = np.asarray(data._likelihood_counts(), dtype=float)
    with np.errstate(divide="ignore"):
        y = x if name in _ON_THE_AGE else np.log(x)
    keep = (n > 0) & np.isfinite(y)
    A = np.column_stack([y, Z[:, free]])[keep]
    middle, spread = A.mean(axis=0), A.std(axis=0)
    if not np.all(spread > 0):
        return None
    X = np.column_stack([np.ones(len(A)), (A - middle) / spread])
    hits = np.where(failed, n, 0.0)[keep]
    b, _, converged = fit_glm(hits, n[keep], X, link)
    slopes = b[1:] / spread
    if not converged or not slopes[0] > 0:
        return None
    a, b = b[0] - float(slopes @ middle), slopes[0]
    # z = a + b y + g'Z, in the family's own parameters
    with np.errstate(over="ignore"):
        if name in ("Weibull", "LogLogistic"):
            baseline = [np.exp(-a / b), b]
        else:
            baseline = [-a / b, 1.0 / b]
    side = {ACCELERATED_FAILURE_TIME: 1.0 / b, PROPORTIONAL_ODDS: -1.0}
    coefs = np.zeros(Z.shape[1])
    coefs[free] = slopes[1:] * side.get(kind, 1.0)
    out = np.array([*baseline, *coefs])
    return out if np.all(np.isfinite(out)) and out[0] != 0 else None


def _in_their_windows(rows: Rows) -> Rows:
    """``rows`` with each unit's window as an end of its range, for a model
    in which some units never fail. A unit found failed that entered at an
    age did not fail before it, and one still running whose window closes
    failed before that. (Where every unit fails in the end the first says
    nothing: of a law that is nearly over at the entry, whoever is left
    fails at once.)"""
    late = rows.has_high & ~rows.has_low & (rows.opens > rows.start)
    ends = rows.has_low & ~rows.has_high & np.isfinite(rows.closes)
    return rows._replace(
        low=np.where(late, rows.opens, rows.low),
        has_low=rows.has_low | late,
        high=np.where(ends, rows.closes, rows.high),
        has_high=rows.has_high | ends,
    )


def refuse_one_age(
    dist: Any, data: Any, words: Words, failures: str, cured: bool
) -> bool:
    """Refuse data that one age explains (:func:`_at_one_age`), if the
    baseline ``dist`` is one known to gather there; and whether one does."""
    rows = read_rows(data, np.zeros((len(data.c), 0)), dist.support)
    if cured:
        rows = _in_their_windows(rows)
    found = one_age(rows)
    if cured and rows.has_high.any():
        # A unit that ran on past the failures' age may be one that never
        # fails. With a failure at a known age the likelihood has no upper
        # limit then either; without one that is not known.
        rows = rows.kept(rows.has_high)
        found |= bool(rows.exact.any()) and one_age(rows)
    law = ours_behind(dist)
    name = "" if law is None else canonical_name(law) or ""
    if found and name in _GATHER:
        said = _at_one_age(name, rows, words, failures, cured)
        if is_own(dist):
            raise NoFiniteMaximumError(said) from None
        known = (
            f"the likelihood has no maximum on this data: {reason_of(said)}"
        )
        warn_as_of_ours(name, known, dist.name)
    return found


def _one_look(dist: Any, data: Any) -> bool:
    """Whether every unit was watched over one and the same stretch, and all
    that is known is which of them failed in it, as some did and some did
    not. Laws of many spreads then fit the baseline ``dist`` equally well:
    it is refused for that, and a regression can start from any of them."""
    rows = read_rows(data, np.zeros((len(data.c), 0)), dist.support)
    shares = _shares_of(rows)
    return shares is not None and shares.looks == 1


@by_a_search()
def baseline_start(
    dist: Any,
    data: Any,
    refuse: bool,
    held: dict | None = None,
    words: Words = COVARIATES,
    failures: str = "every failure",
    cured: bool = False,
    gathers: bool = True,
) -> Any:
    """The fit of the baseline ``dist`` to ``data`` without the covariates,
    to start a regression's search from. Where the baseline alone has no
    maximum though the regression can have one, a guess: the fit with the
    parameters ``held`` that the regression holds, or that to every row's
    age taken as that of a failure, and to a fifth earlier and later, so
    that they differ. Data that one age explains are refused: no regression
    has a maximum on them if its law can gather at that age as the baseline
    can (``gathers``, and none of its parameters is held).
    And so are any that the baseline refuses where a refusal of the
    regression's is not wanted (``refuse``, :func:`refusal_wanted`), but
    for those that many baselines fit equally well (:func:`_one_look`).

    ``words`` say what to do in this kind of fit, and ``failures`` which are
    at one age. Where some units never fail (``cured``) those still running
    say nothing against it, whatever their ages, where a failure's age is
    known."""
    if getattr(dist, "_looks_for_both", False) and np.any(
        np.isfinite(np.asarray(data.t, dtype=float)[:, 1])
    ):
        dist = copy.copy(dist)
        dist._looks_for_both = False
    fit = dist._fit_from_surpyval_data
    own = getattr(dist, "param_map", {})
    held = {key: v for key, v in (held or {}).items() if key in own}
    gathers = gathers and not held
    if cured and refuse and gathers:
        # (the baseline alone can have a maximum where a unit ran on)
        refuse_one_age(dist, data, words, failures, cured)
    try:
        found = fit(data)
    except NoFiniteMaximumError:
        if gathers and refuse_one_age(dist, data, words, failures, cured):
            raise
        if not (refuse or _one_look(dist, data)):
            raise
        found = None
    if found is not None and (
        getattr(found, "maximum", None) != "no finite maximum" or not refuse
    ):
        return found
    if held:
        try:
            return fit(data, fixed=held)
        except ValueError:
            pass
    guess = fit_to_the_ages(dist, data, held)
    guess._guessed = True
    return guess


#: The baselines whose regression can also be searched from where the
#: baseline's own search stopped (:func:`own_search`). Their fits alone are
#: proven to be at the top, or to have none and are guessed at; and the
#: regression can run off from either to a lower place than from there.
SEARCHED_TWICE = ("NegativeBinomial", "BetaGeometric")


def own_search(dist: Any, data: Any) -> "npt.NDArray | None":
    """Where the search of ``dist`` on ``data`` stops, without what is done
    to it once it is known where the likelihood is highest, or that it is so
    nowhere; ``None`` where there is no such place."""
    with (
        fit_anyway(),
        estimates_only(),
        ignoring_warnings(),
        np.errstate(all="ignore"),
    ):
        try:
            found = dist._fit_from_surpyval_data(data).params
        except ValueError:
            return None
    params = np.asarray(found, dtype=float)
    return params if np.all(np.isfinite(params)) else None


@by_a_search()
def fit_to_the_ages(dist: Any, data: Any, held: dict | None = None) -> Any:
    """The fit of ``dist`` to every row's age taken as that of a failure, and
    to a fifth earlier and later, so that they differ: of the size of the
    ages, whatever the data say. (``held`` are parameters of it.)"""
    fit = dist._fit_from_surpyval_data
    from surpyval.utils.surpyval_data import SurpyvalData

    x = np.asarray(data.x, dtype=float)
    if x.ndim == 2:
        low, high = x[:, 0], x[:, 1]
        low = np.where(np.isfinite(low), low, high)
        high = np.where(np.isfinite(high), high, low)
        x = 0.5 * (low + high)
    size = float(np.max(np.abs(x))) or 1.0
    if getattr(dist, "discrete", False):
        # (whole counts, one of them either side at least)
        first = float(dist.support[0]) + 1.0
        x = np.maximum(np.round(x), first)
        step = np.maximum(np.round(0.2 * x), 1.0)
        ages = np.concatenate([x, x, np.maximum(x - step, first), x + step])
    else:
        x = np.where(x != 0, x, 1e-3 * size) if np.all(x >= 0) else x
        step = 0.2 * np.where(x != 0, np.abs(x), size)
        ages = np.concatenate([x, x, x - step, x + step])
    spread = SurpyvalData(ages, None, None, None, group_and_sort=True)
    return fit(spread, fixed=held) if held else fit(spread)


#: For the models of other packages that read their data by the same proofs
one_age_message, run_off_message, refuse_proven = (
    _at_one_age,
    _message,
    _refuse,
)
