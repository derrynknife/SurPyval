"""The warning a fit gives when its likelihood has no finite maximum (#392).

Some data leave a model's likelihood without a finite maximum: it keeps
increasing as a parameter runs off to infinity or to the edge of its
space, and the optimiser stops wherever it gives up. The fit then warns,
with one message of one form, and still returns the model it reached.
Each model detects the
condition in its own way (the criterion is documented where it is
applied); this module only says so, once per fit, at the caller's line.
Data *proven* to have none are refused (:class:`NoFiniteMaximumError`); the
warning is for a fit that only finds the signs of it, or that is made all
the same (:func:`fit_anyway`).

A fit whose search stops at a point it cannot verify as a maximum (the
optimiser gave up, or the gradient is not zero there) says so with
:func:`warn_unverified`, again one message of one form for every model.

Every maximum-likelihood fit also records what it reached as its
model's ``maximum`` (one of :data:`MAXIMUM_STATES`), in agreement with
these warnings. A caller that fits on the user's behalf and reads what
the fit reached from the model instead (``Parametric.maximum``;
``fit_best`` does) runs the fits inside :func:`quiet_maximum_warnings`,
which holds back both warnings so that the caller can say it once, in
its own words.
"""

import contextlib
import contextvars
import functools
import math
import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar, cast

from surpyval.utils.warnings import caller_stacklevel

F = TypeVar("F", bound=Callable[..., Any])

#: The values of a fitted model's ``maximum``: whether the log-likelihood
#: it reports is at a maximum (principles 12 and 13), and how that is
#: known.
#:
#: - ``"verified"``: proven. No parameter values have a log-likelihood more
#:   than 1e-6 above the fit's (``maximum_gap`` is the most they can be
#:   above it: ``utils.maximum_proof``), or the answer is an exact closed
#:   form. With weights ``w`` that is so with the weights at a mean of 1,
#:   and ``maximum_gap`` is of the log-likelihood that the model reports,
#:   with the weights as given (``utils.weights.as_weighted``).
#: - ``"not proven"``: the answer passes every check made at the fit (a
#:   zero gradient, and a log-likelihood that curves down in every
#:   direction), as any peak does. SurPyval has no proof, for this model
#:   and these data, that no other parameter values fit better. Nothing is
#:   wrong with the fit, and it warns of nothing. It is what a fit that
#:   passes the checks says unless it has a proof (:func:`reached`).
#: - ``"local maximum"``: such an answer where the likelihood is known to
#:   be higher elsewhere: the sensible, interior estimate, but not the
#:   highest point of the likelihood, which has none. It is unbounded for an
#:   additive hazards model whose baseline can concentrate at the last
#:   failure, for an offset that can close on the first failure, for a
#:   mixture with a component that can shrink onto one failure, and for a
#:   change of rate at an unknown time that can be a burst at one failure
#:   (some ``ChangePoint`` models), and for a spread that can fall to 0 at
#:   one end of a covariate (some ``Distributional`` fits), which the
#:   printout says; a limit of the
#:   family fits better than an ExpoWeibull that has stopped below its power
#:   law, which the fit warns of (:func:`warn_local_maximum`).
#: - ``"unverified"``: the search did not end at a point that passes the
#:   checks, and the fit warned so (:func:`warn_unverified`).
#: - ``"no finite maximum"``: the search came to none, as a parameter runs
#:   off to a limit of its range, and the fit warned so
#:   (:func:`warn_no_maximum`). Where the model's ``maximum_exists`` is
#:   ``False`` the likelihood has none on these data. Where it is ``None``
#:   that is not known: the fit is at a limit, and whether other parameters
#:   are better is not known. (Where it is ``True`` there is one, elsewhere.)
#: - ``"not applicable"``: the parameters do not come from maximising a
#:   likelihood.
#:
#: The maximum of an additive hazards model can be on the boundary of its
#: support, where the hazard at an observation is 0 and the likelihood would
#: rise further past it. The states mean the same there, with the conditions
#: of a maximum along that boundary in place of a zero gradient, and the
#: model's ``held_at`` is the time of the observation
#: (:func:`ordinary_maximum`).
#:
#: A parameter can also be best at an end of its range that it can take: a
#: probability at 0 or 1, a rate at 0. That is a maximum, not a parameter
#: running off: the likelihood is finite there, falls as the parameter
#: comes off its end, and has a zero gradient in all the others. The
#: model's ``_at_edge`` is then ``{name: end}``, and the fit and the printed
#: model say so (:func:`warn_at_an_end`).
#: - ``"unknown"``: restored from a dictionary saved without it.
MAXIMUM_STATES = (
    "verified",
    "not proven",
    "local maximum",
    "unverified",
    "no finite maximum",
    "not applicable",
    "unknown",
)

#: The states of a fit whose answer is a maximum: a stationary point with a
#: positive-definite information, where its standard errors, and a test
#: against a model nested in it, have their usual footing, unless it is on
#: the boundary of its support (:func:`ordinary_maximum`).
AT_A_MAXIMUM = ("verified", "not proven", "local maximum")

#: Those of them with no higher likelihood known elsewhere: what a fit
#: that passed the checks and warned of nothing has reached, proven or not.
#: Code that asks whether a fit reached its maximum asks for these, not
#: for ``"verified"``.
PASSED_CHECKS = ("verified", "not proven")

#: What a printout says of a fit that is ``"unverified"``: the warning raised
#: at the fit is easy to miss, or filtered.
UNVERIFIED_NOTE = (
    "unverified -- not shown to be a maximum of the likelihood; "
    "check the fit (see the warning raised by fit)"
)

#: What a printout says of a fit that has ``"no finite maximum"``, by the
#: model's ``maximum_exists``.
RAN_OFF_NOTES = {
    False: (
        "none finite -- a parameter runs off to a limit of its range; "
        "the values are where the search stopped"
    ),
    None: (
        "none found -- a parameter runs off to a limit of its range; "
        "whether other parameters are better is not known; "
        "the values are where the search stopped"
    ),
    True: (
        "none found -- a parameter runs off to a limit of its range, but "
        "there is a best answer elsewhere; "
        "the values are where the search stopped"
    ),
}


def maximum_line(model: Any) -> str:
    """The line of the printout of ``model`` for a fit that is
    ``"unverified"`` or has ``"no finite maximum"``, after a line break;
    nothing for any other."""
    state = getattr(model, "maximum", None)
    if state == "unverified":
        note = UNVERIFIED_NOTE
    elif state == "no finite maximum":
        note = RAN_OFF_NOTES[getattr(model, "maximum_exists", None)]
    else:
        return ""
    return f"\nMaximum             : {note}"


#: What is said of an answer that the checks at it take for a maximum,
#: where the likelihood is concave and the proof of one fails.
UNPROVEN = (
    "for this model and these data a maximum can be proven where there is "
    "one, and here it could not be"
)


def reached(passed: bool, proven: bool = False) -> str:
    """What a maximum-likelihood fit reached, for its ``maximum``:
    ``"unverified"`` where its answer did not pass the checks at it, and
    otherwise ``"not proven"``, unless the caller has a proof that no other
    parameter values fit better (``utils.maximum_proof``, or an exact
    closed form that is the maximum and not only a stationary point).

    Examples
    --------
    >>> from surpyval.utils.no_maximum import reached
    >>> reached(False), reached(True), reached(True, proven=True)
    ('unverified', 'not proven', 'verified')
    """
    if proven:
        return "verified"
    return "not proven" if passed else "unverified"


def likelihood_maximum(model: object) -> str:
    """The ``maximum`` of a fitted ``model`` as a word about its likelihood:
    ``"not applicable"`` for a fit by spacings, whose own can say that it has
    the highest product of spacings. For code that asks what the likelihood
    reached, such as that of a model fitted in parts.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.no_maximum import likelihood_maximum
    >>> model = surv.Weibull.fit([4, 7, 9, 12, 15], how="MPS")
    >>> model.maximum, likelihood_maximum(model)
    ('verified', 'not applicable')
    """
    if getattr(model, "method", None) == "MPS":
        return "not applicable"
    return str(getattr(model, "maximum", "unknown"))


def state_of_checks(model: object) -> str:
    """The ``maximum`` of a fitted ``model``, for code that asks what it is
    worth: ``"not proven"`` in place of the ``"local maximum"`` of a fit
    whose likelihood has no upper limit whatever the data (an offset, a
    mixture, some change points; ``model._no_highest_point``). Its answer
    is the usual estimate, it passed every check, and it warned of nothing,
    so it is used as any fit that did is. Any other ``"local maximum"`` is
    one that a better fit is known beside, and stays.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.no_maximum import state_of_checks
    >>> x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0, 15.64]
    >>> model = surv.Weibull.fit(x, offset=True)
    >>> model.maximum, state_of_checks(model)
    ('local maximum', 'not proven')
    """
    state = likelihood_maximum(model)
    if state == "local maximum" and getattr(model, "_no_highest_point", False):
        return "not proven"
    return state


def ordinary_maximum(model: object) -> bool:
    """Whether the answer of a fitted ``model`` is a maximum at which its
    standard errors, a test against a model nested in it and a bootstrap
    have their usual footing: one inside the model's support, at a zero
    gradient. An additive hazards fit held on the boundary of its support by
    an observation (``model.held_at``, of a model fitted in parts those of
    its parts) can be the highest point there is, and proven to be, and is
    not one; nor is a fit with a parameter at an end of its range.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.no_maximum import ordinary_maximum
    >>> ordinary_maximum(surv.Weibull.fit([4, 7, 9, 12, 15]))
    True

    Nobody failed in the second group, whose hazard is estimated at 0:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     model = surv.ExponentialAH.fit(
    ...         [2.0, 5.0, 8.0, 4.0, 9.0],
    ...         Z=[[0], [0], [0], [1], [1]],
    ...         c=[0, 0, 0, 1, 1],
    ...     )
    >>> model.maximum, model.held_at, ordinary_maximum(model)
    ('verified', 4.0, False)
    """
    return (
        likelihood_maximum(model) in AT_A_MAXIMUM
        and getattr(model, "held_at", None) is None
    )


def combined_held(parts: Iterable[tuple[object, object]]) -> "dict | None":
    """The ``held_at`` of a model fitted in ``parts``, each with its name:
    by name, those of the parts that are held on the boundary of their
    support, or ``None`` where none is.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> from surpyval.utils.no_maximum import combined_held
    >>> inside = SimpleNamespace(held_at=None)
    >>> combined_held([(1, inside), (2, SimpleNamespace(held_at=3.0))])
    {2: 3.0}
    >>> print(combined_held([(1, inside)]))
    None
    """
    found = {k: getattr(part, "held_at", None) for k, part in parts}
    return {k: at for k, at in found.items() if at is not None} or None


def combined_maximum(states: Iterable[str]) -> str:
    """The ``maximum`` of a model fitted in parts (a cause at a time, a
    margin at a time): the worst of its parts' states -- ``"no finite
    maximum"``, then ``"unverified"``, then ``"local maximum"``, then
    ``"unknown"``, then ``"not proven"`` -- and
    ``"verified"`` only where every part with a likelihood is; ``"not
    applicable"`` where none has one.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import combined_maximum
    >>> combined_maximum(["verified", "unverified"])
    'unverified'
    >>> combined_maximum(["verified", "local maximum"])
    'local maximum'
    >>> combined_maximum(["verified", "not proven"])
    'not proven'
    >>> combined_maximum(["verified", "not applicable"])
    'verified'
    """
    found = set(states)
    for state in (
        "no finite maximum",
        "unverified",
        "local maximum",
        "unknown",
        "not proven",
        "verified",
    ):
        if state in found:
            return state
    return "not applicable"


def combined_gap(parts: Iterable[object]) -> "float | None":
    """The ``maximum_gap`` of a model fitted in parts, whose
    log-likelihood is the sum of theirs: the sum of the parts' own, as it
    can be below its maximum by no more; ``None`` unless every part with a
    likelihood has one, as its :func:`combined_maximum` is then not
    ``"verified"`` either.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> from surpyval.utils.no_maximum import combined_gap
    >>> proven = SimpleNamespace(maximum="verified", maximum_gap=0.25)
    >>> known = SimpleNamespace(maximum="not applicable")
    >>> combined_gap([proven, proven, known])
    0.5
    >>> print(combined_gap([proven, SimpleNamespace(maximum="not proven")]))
    None
    """
    gaps = [
        getattr(part, "maximum_gap", None)
        for part in parts
        if likelihood_maximum(part) != "not applicable"
    ]
    known = [float(gap) for gap in gaps if gap is not None]
    return sum(known) if known and len(known) == len(gaps) else None


def maximum_entry(maximum: str, gap: "float | None" = None) -> dict:
    """``{"maximum": maximum}``, the entry a model's ``to_dict`` writes;
    nothing for ``"unknown"``, so that a model restored from a dictionary
    saved before the entry existed saves as it was read. ``gap``, the most
    the log-likelihood can be below its maximum, is written beside it
    where it is proven (``"maximum_gap"``); an older reader ignores it.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import maximum_entry
    >>> maximum_entry("verified")
    {'maximum': 'verified'}
    >>> maximum_entry("verified", 1e-8)
    {'maximum': 'verified', 'maximum_gap': 1e-08}
    >>> maximum_entry("unknown")
    {}
    """
    if maximum == "unknown":
        return {}
    return {"maximum": maximum, **gap_entry(gap)}


def gap_entry(gap: "float | None") -> dict:
    """``{"maximum_gap": gap}``, or nothing for ``None``.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import gap_entry
    >>> gap_entry(0.0), gap_entry(None)
    ({'maximum_gap': 0.0}, {})
    """
    return {} if gap is None else {"maximum_gap": float(gap)}


def restored_gap(model_dict: dict) -> "float | None":
    """The ``maximum_gap`` a model's ``to_dict`` dictionary records, or
    ``None`` where it has none.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import restored_gap
    >>> restored_gap({"maximum": "verified", "maximum_gap": 1e-8})
    1e-08
    >>> print(restored_gap({"maximum": "verified"}))
    None
    """
    gap = model_dict.get("maximum_gap")
    return None if gap is None else float(gap)


def held_entry(held_at: "float | None") -> dict:
    """``{"held_at": held_at}``, or nothing for ``None``.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import held_entry
    >>> held_entry(9.0), held_entry(None)
    ({'held_at': 9.0}, {})
    """
    return {} if held_at is None else {"held_at": float(held_at)}


def restored_held(model_dict: dict) -> "float | None":
    """The ``held_at`` a model's ``to_dict`` dictionary records, or ``None``
    where it has none.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import restored_held
    >>> restored_held({"maximum": "verified", "held_at": 9.0})
    9.0
    """
    held_at = model_dict.get("held_at")
    return None if held_at is None else float(held_at)


def edge_entry(at_edge: "dict | None") -> dict:
    """``{"_at_edge": at_edge}``, the ends of parameters by their names, or
    nothing for ``None``.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import edge_entry
    >>> edge_entry({"p": 1}), edge_entry(None)
    ({'_at_edge': {'p': 1.0}}, {})
    """
    if not at_edge:
        return {}
    return {"_at_edge": {str(k): float(v) for k, v in at_edge.items()}}


def restored_edge(model_dict: dict) -> "dict | None":
    """The ``_at_edge`` a model's ``to_dict`` dictionary records, or ``None``
    where it has none.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import restored_edge
    >>> restored_edge({"maximum": "verified", "_at_edge": {"p": 1.0}})
    {'p': 1.0}
    """
    return edge_entry(model_dict.get("_at_edge")).get("_at_edge")


def edge_line(at_edge: dict) -> str:
    """The printed model's line on parameters at an end of their range.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import edge_line
    >>> print(edge_line({"theta": 0.0}))
    At an end of its range, and taken as known by the Wald inference: theta = 0
    """
    return (
        f"At an end of {'its' if len(at_edge) == 1 else 'their'} range, and "
        "taken as known by the Wald inference: "
        + ", ".join(f"{name} = {end:g}" for name, end in at_edge.items())
    )


def warn_at_an_end(ends: dict, why: str, lr: bool = True) -> None:
    """The one warning of a fit whose maximum has parameters at an end of
    their range (``ends``: ``{name: end}``): ``why`` is what in the data puts
    them there, a clause, and ``lr`` whether the model has likelihood-ratio
    bounds to name.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import warn_at_an_end
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_at_an_end({"p": 1.0}, "every unit failed")
    >>> str(caught[0].message)[:62]
    "The estimate of 'p' is 1, the end of its range: every unit fai"
    """
    if maximum_warnings_quiet():
        return
    one = len(ends) == 1
    names = " and ".join(repr(name) for name in ends)
    at = sorted({f"{end:g}" for end in ends.values()})
    warnings.warn(
        f"The estimate{'' if one else 's'} of {names} "
        + (
            f"is {at[0]}, the end of its range"
            if one
            else f"are {' and '.join(at)}, ends of their ranges"
        )
        + f": {why}. "
        + ("It has" if one else "They have")
        + " no standard error and no Wald bound (nan), and those of the "
        f"other parameters take {'it' if one else 'them'} as known"
        + (
            "; use method='lr', whose interval starts at the end."
            if lr
            else "."
        ),
        stacklevel=caller_stacklevel(),
    )


def restored_maximum(model_dict: dict, default: str = "unknown") -> str:
    """The ``maximum`` a model's ``to_dict`` dictionary records, or
    ``default`` for one written before it was stored; a value that is not
    one of :data:`MAXIMUM_STATES` is refused.

    ``"verified"`` without the ``"maximum_gap"`` that proves it is read as
    ``"not proven"``: SurPyval 0.35 and older wrote it for every fit that
    passed the checks at its answer, which is all it says.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import restored_maximum
    >>> restored_maximum({"maximum": "verified", "maximum_gap": 1e-8})
    'verified'
    >>> restored_maximum({"maximum": "verified"})
    'not proven'
    >>> restored_maximum({})
    'unknown'
    """
    maximum = model_dict.get("maximum", default)
    if maximum not in MAXIMUM_STATES:
        raise ValueError(
            f"The dictionary's 'maximum' is {maximum!r}; it must be one of "
            f"{list(MAXIMUM_STATES)}."
        )
    if maximum == "verified" and model_dict.get("maximum_gap") is None:
        return reached(True)
    return maximum


# Set while a caller that reads ``maximum`` off its models is fitting
_QUIET: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_quiet_maximum_warnings", default=False
)


@contextlib.contextmanager
def quiet_maximum_warnings() -> Iterator[None]:
    """Hold back the fits' warnings that their answer is not a verified
    maximum of the likelihood.

    Inside the block, :func:`warn_no_maximum` and :func:`warn_unverified`
    give nothing; every other warning is given. A univariate parametric
    model still records what it reached (``Parametric.maximum``), and the
    caller must say so itself.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import (
    ...     quiet_maximum_warnings,
    ...     warn_no_maximum,
    ... )
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     with quiet_maximum_warnings():
    ...         warn_no_maximum("theta runs away", "it means nothing", "stop")
    >>> caught
    []
    """
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


def maximum_warnings_quiet() -> bool:
    """Whether :func:`quiet_maximum_warnings` is holding the warnings back.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import (
    ...     maximum_warnings_quiet,
    ...     quiet_maximum_warnings,
    ... )
    >>> with quiet_maximum_warnings():
    ...     maximum_warnings_quiet()
    True
    >>> maximum_warnings_quiet()
    False
    """
    return _QUIET.get()


# Set while refits whose estimates alone are used (a bootstrap's) run
_ESTIMATES_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_estimates_only", default=False
)


@contextlib.contextmanager
def estimates_only() -> Iterator[None]:
    """Mark the fits inside the block as refits whose estimates alone are
    used (a bootstrap's resamples), so that a family may skip a costly
    check of whether its likelihood is highest in a limit of its
    parameters, a check that changes only the warning and the model's
    ``maximum``, never the estimates (the GeneralizedF's comparison with
    its limit as P runs to infinity, which costs more than the fit).

    Examples
    --------
    >>> from surpyval.utils.no_maximum import (
    ...     estimates_only,
    ...     estimates_only_active,
    ... )
    >>> with estimates_only():
    ...     estimates_only_active()
    True
    >>> estimates_only_active()
    False
    """
    token = _ESTIMATES_ONLY.set(True)
    try:
        yield
    finally:
        _ESTIMATES_ONLY.reset(token)


def estimates_only_active() -> bool:
    """Whether the fits are inside :func:`estimates_only`."""
    return _ESTIMATES_ONLY.get()


#: Whether a regression fits data proven to have no maximum all the same.
_FIT_ANYWAY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_fit_data_with_no_maximum", default=False
)


@contextlib.contextmanager
def fit_anyway() -> Iterator[None]:
    """Fit data proven to have no maximum all the same inside the block,
    with the search's own warning, instead of refusing them: for a caller
    that makes many fits of which some have none, and keeps those at their
    limit or counts them (a bootstrap, ``coverage_check``, the groups of a
    cross-validation).

    Examples
    --------
    >>> from surpyval.utils.no_maximum import fit_anyway, fitted_anyway
    >>> with fit_anyway():
    ...     fitted_anyway()
    True
    >>> fitted_anyway()
    False
    """
    token = _FIT_ANYWAY.set(True)
    try:
        yield
    finally:
        _FIT_ANYWAY.reset(token)


def fitted_anyway() -> bool:
    """Whether the caller is inside :func:`fit_anyway`."""
    return _FIT_ANYWAY.get()


#: The advice of the last :func:`warn_no_maximum`, given or held back
_SAID: contextvars.ContextVar["str | None"] = contextvars.ContextVar(
    "surpyval_no_maximum_said", default=None
)


def forget_no_maximum() -> None:
    """Forget what :func:`warn_no_maximum` last advised, before the checks
    of a fit that will ask :func:`no_maximum_said`."""
    _SAID.set(None)


def no_maximum_said() -> "str | None":
    """What to do instead of the fit, as the last :func:`warn_no_maximum`
    since :func:`forget_no_maximum` advised, whether its warning was given
    or held back; ``None`` where there was none. A fit keeps it for the
    warnings of its own bounds (``utils.wald_maximum``), which then name the
    simpler family that the fit named.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import (
    ...     forget_no_maximum,
    ...     no_maximum_said,
    ...     quiet_maximum_warnings,
    ...     warn_no_maximum,
    ... )
    >>> forget_no_maximum()
    >>> with quiet_maximum_warnings():
    ...     warn_no_maximum("r runs off", "r means nothing", "fit a Poisson")
    >>> no_maximum_said()
    'fit a Poisson'
    >>> forget_no_maximum()
    """
    return _SAID.get()


#: What a fit asks before it says that there is no finite maximum
_ASK_FIRST: "contextvars.ContextVar[Callable[[], bool] | None]" = (
    contextvars.ContextVar("surpyval_ask_first", default=None)
)


def ask_first(exists: Callable[[], bool]) -> None:
    """Have :func:`warn_no_maximum` say nothing, for the rest of the fit it
    is called in (:func:`asking_first`), where ``exists()`` is true: where
    the likelihood is shown to have a highest value after all."""
    _ASK_FIRST.set(exists)


def asking_first(fit: F) -> F:
    """A decorator of a fit that may call :func:`ask_first`: nothing asked
    in it, or before it, is asked of another."""

    @functools.wraps(fit)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _ASK_FIRST.set(None)
        try:
            return fit(*args, **kwargs)
        finally:
            _ASK_FIRST.reset(token)

    return cast(F, wrapper)


#: What is known of a fit that stopped short of a best answer that is shown
#: to exist, by whether another start ended higher
STOPPED_SHORT = {
    "unbeaten": "There is a best answer, but this fit ended at a limit of "
    "the family, and no other start that was tried ended higher: the best "
    "may be hardly better than the limit, or was not found",
    "short": "There is a best answer, and this fit stopped short of it",
}


#: Whether it is shown that the data have no maximum, asked where a warning
#: says so; ``None`` where the one that warns has seen to it.
_SHOWN: contextvars.ContextVar["Callable[[], bool] | None"] = (
    contextvars.ContextVar("surpyval_no_maximum_shown", default=None)
)
#: What a warning says besides, where it is not
NOT_KNOWN = (
    " The fit is no better than that limit, and whether these data have a "
    "maximum is not known."
)


def said_of_none(text: str) -> "tuple[str, str] | None":
    """What a warning by :func:`warn_no_maximum` begins with and goes on to
    say, for a model that gives it as its own; ``None`` for another text.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import said_of_none
    >>> said_of_none("No finite maximum found: theta runs away.")
    ('No finite maximum found: ', 'theta runs away.')
    >>> said_of_none("Something else.")
    """
    for start in ("No finite maximum: ", "No finite maximum found: "):
        if text.startswith(start):
            return start, text[len(start) :]
    return None


@contextlib.contextmanager
def none_only_if(shown: "Callable[[], bool]") -> Iterator[None]:
    """Inside the block :func:`warn_no_maximum` says that there is no maximum
    only where ``shown()``; else that none was found, that the fit is no better
    than its limit, and that whether there is one is not known.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import none_only_if, warn_no_maximum
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     with none_only_if(lambda: False):
    ...         warn_no_maximum("theta runs away", "It means nothing", "stop")
    >>> str(caught[0].message)[:42]
    'No finite maximum found: theta runs away. '
    """
    token = _SHOWN.set(shown)
    try:
        yield
    finally:
        _SHOWN.reset(token)


def warn_no_maximum(what: str, consequence: str, advice: str) -> None:
    """Warn that a fit's likelihood has no finite maximum.

    The message reads ``"No finite maximum: <what>. <consequence>;
    <advice>."``, and the warning (a ``UserWarning``) is attributed to the
    first frame outside SurPyval, whichever entry point the fit was
    reached through. Nothing is given inside
    :func:`quiet_maximum_warnings`.

    Parameters
    ----------
    what : str
        Which parameter runs away, to where, and why (what in the data
        leaves the likelihood without a maximum).
    consequence : str
        Which reported quantities mean nothing as a result, e.g. ``"The
        reported sigma, its standard error and its bounds are
        meaningless"``.
    advice : str
        What to do instead.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import warn_no_maximum
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_no_maximum("theta runs away", "theta means nothing", "stop")
    >>> print(caught[0].message)
    No finite maximum: theta runs away. theta means nothing; stop.
    """
    _SAID.set(advice)
    exists = _ASK_FIRST.get()
    if _QUIET.get() or (exists is not None and exists()):
        return
    shown = _SHOWN.get()
    found, but = (
        ("", "") if shown is None or shown() else (" found", NOT_KNOWN)
    )
    warnings.warn(
        f"No finite maximum{found}: {what}.{but} {consequence}; {advice}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def reason_of(said: str) -> str:
    """The reason alone in what is said of data, or of a fit, without a
    maximum: not what it leads with, nor its advice.

    Examples
    --------
    >>> from surpyval.utils.no_maximum import reason_of
    >>> reason_of("It has no maximum on this data: all failed at 1. Stop.")
    'all failed at 1'
    """
    said = said.partition("on this data: ")[2] or said
    said = (said_of_none(said) or ("", said))[1]
    return re.split(r"\.\s+(?=[A-Z])", said)[0].rstrip(".")


def warn_as_of_ours(
    ours: str, known: str, name: str, what: str = "distribution"
) -> None:
    """Warn of a fit by a class of the user's own, ``name``, of what is
    ``known`` of SurPyval's behind it, ``ours``, on the data. A proof is
    about ours alone, so nothing is claimed of theirs, and the fit is made.
    Nothing is given inside :func:`quiet_maximum_warnings`."""
    if _QUIET.get():
        return
    warnings.warn(
        f"With SurPyval's {ours} {known}. Whether {name}, a {what} of your "
        "own, has a maximum is not known; the reported parameters may mean "
        "nothing.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


#: Where the texts of :func:`warn_local_maximum` are noted, for a caller that
#: holds the fits' warnings back; ``None`` where nobody asked.
_LOCAL_NOTED: contextvars.ContextVar["list[str] | None"] = (
    contextvars.ContextVar("surpyval_local_maximum_noted", default=None)
)


@contextlib.contextmanager
def noting_local_maxima() -> Iterator[list[str]]:
    """Inside the block, the texts of :func:`warn_local_maximum`, in the list
    it gives: which of the fits at a ``"local maximum"`` say that a better fit
    is known, whatever is done with their warnings. Fits that are told to
    keep still (:func:`quiet_maximum_warnings`: the refits of distributions
    and of their regressions) say nothing here either. (For an additive hazards
    fit, one with an offset or a mixture it is the usual estimate, and they
    say nothing.)

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import (
    ...     noting_local_maxima,
    ...     warn_local_maximum,
    ... )
    >>> with noting_local_maxima() as noted, warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     warn_local_maximum("the limit fits better", "Mind it", "look")
    >>> noted
    ['A local maximum: the limit fits better. Mind it; look.']
    """
    noted: list[str] = []
    token = _LOCAL_NOTED.set(noted)
    try:
        yield noted
    finally:
        _LOCAL_NOTED.reset(token)


def warn_local_maximum(what: str, consequence: str, advice: str) -> None:
    """Warn that a fit's answer is a maximum, but that a limit of the
    family, which none of its members reaches, has a higher likelihood.

    The message reads ``"A local maximum: <what>. <consequence>;
    <advice>."``, as :func:`warn_no_maximum`'s does, with the same
    category, attribution and :func:`quiet_maximum_warnings`.

    Parameters
    ----------
    what : str
        The limit that fits better, and by how much.
    consequence : str
        What the reported quantities are of.
    advice : str
        What to do instead.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import warn_local_maximum
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_local_maximum("the limit fits better", "Mind it", "look")
    >>> print(caught[0].message)
    A local maximum: the limit fits better. Mind it; look.
    """
    if _QUIET.get():
        return
    text = f"A local maximum: {what}. {consequence}; {advice}."
    noted = _LOCAL_NOTED.get()
    if noted is not None:
        noted.append(text)
    warnings.warn(
        text,
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_unverified(
    what: str,
    reason: "str | None" = None,
    advice: str = "check the fit, or try another `init`",
    known: "str | None" = None,
) -> None:
    """Warn that a fit's search did not reach a verified maximum.

    A verified maximum is a point where the gradient of the
    log-likelihood is zero and it curves down in every direction
    (principle 13). The message reads ``"<what> did not reach a verified
    maximum of the likelihood (...); the parameters returned are the best
    point it found. The likelihood may have no maximum -- a parameter
    running off to a limit of its range -- or the search may have stalled
    (<reason>): <advice>."``, as a ``UserWarning`` attributed to the
    first frame outside SurPyval. Nothing is given inside
    :func:`quiet_maximum_warnings`.

    Parameters
    ----------
    what : str
        The search, as the subject of the sentence, e.g. ``"The additive
        hazards fit"``.
    reason : str, optional
        What the optimiser reported, if anything useful.
    advice : str, optional
        What to do instead. Default ``"check the fit, or try another
        `init`"``.
    known : str, optional
        What the data prove of the maximum, where they do: said in place of
        what may have gone wrong.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import warn_unverified
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_unverified("The fit")
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    The fit did not reach a verified maximum of the likelihood (a point
    where the gradient is zero and the log-likelihood curves down in every
    direction); the parameters returned are the best point it found. The
    likelihood may have no maximum -- a parameter running off to a limit
    of its range -- or the search may have stalled: check the fit, or try
    another `init`.
    """
    if _QUIET.get():
        return
    stalled = f"stalled ({reason})" if reason else "stalled"
    because = known or (
        "The likelihood may have no maximum -- a parameter running off to a "
        f"limit of its range -- or the search may have {stalled}"
    )
    warnings.warn(
        "{} did not reach a verified maximum of the likelihood (a point "
        "where the gradient is zero and the log-likelihood curves down in "
        "every direction); the parameters returned are the best point it "
        "found. {}: {}.".format(what, because, advice),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_nearly_level(what: str, known: str, advice: str) -> None:
    """Warn that ``what``, a search, passes the checks of a maximum at a
    point far from the one that the data are ``known`` to have, as the
    likelihood is nearly level from there to it, and ``advice``. Nothing is
    said inside :func:`quiet_maximum_warnings`."""
    if _QUIET.get():
        return
    warnings.warn(
        f"{what} ended where the likelihood is nearly level: from there to "
        "its maximum it hardly rises, but the parameters can change by far. "
        f"{known}: {advice}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


class NoFiniteMaximumError(ValueError):
    """A fit refused its data because the likelihood has no finite
    maximum on them: no failures, one failure time that explains every
    row, a chance of failure that does not rise with age where every row
    is left or right censored, or too few distinct failure times for the
    free parameters. A ``ValueError``, so that code catching that still
    catches it; a bootstrap tells such a resample from a refit that
    failed for another reason by it.

    "Proof Record" in the documentation says, for each model, what the data
    need for there to be a maximum.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.no_maximum import NoFiniteMaximumError
    >>> try:
    ...     sp.Weibull.fit([1, 2, 3], c=[1, 1, 1])
    ... except NoFiniteMaximumError:
    ...     print("no finite maximum")
    no finite maximum
    """

    #: Which coefficients of a Cox-type fit run off, and why
    #: (``cox_separation.Runoff``); ``None`` for any other refusal.
    runoff: Any = None


#: Whether the fit under way is of one part of a model (:func:`refused_in`)
_IN_A_PART: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_fit_of_a_part", default=False
)


@contextlib.contextmanager
def refused_in(part: str) -> Iterator[None]:
    """Say which ``part`` of a model fitted in parts ("cause 'b'") has no
    maximum, in the refusal of that part's fit, whose advice is then for the
    model (:func:`late_entry_advice`).

    Examples
    --------
    >>> from surpyval.utils.no_maximum import (
    ...     NoFiniteMaximumError,
    ...     refused_in,
    ... )
    >>> try:
    ...     with refused_in("cause 'b'"):
    ...         raise NoFiniteMaximumError("no unit failed")
    ... except NoFiniteMaximumError as error:
    ...     print(error)
    In the fit of cause 'b': no unit failed
    """
    token = _IN_A_PART.set(True)
    try:
        yield
    except NoFiniteMaximumError as error:
        again = NoFiniteMaximumError(f"In the fit of {part}: {error}")
        again.runoff = error.runoff
        raise again from None
    finally:
        _IN_A_PART.reset(token)


def late_entry_advice(watched: str, fix: str) -> str:
    """What to do where units that all entered late leave no maximum:
    ``watched`` from the start, ``fix`` a parameter, or fit another
    distribution. Only the last in a part of a model (:func:`refused_in`): a
    unit enters a second state late whatever is done, and a multi-state or
    competing risks fit takes no fixed parameters."""
    if _IN_A_PART.get():
        return "Fit another distribution, such as an Exponential"
    return (
        f"Give units {watched}, {fix}, or fit another distribution, such as "
        "an Exponential"
    )


def no_maximum_refusal(
    name: str, why: str, advice: str, wrong: str = "has no maximum"
) -> str:
    """The one form of the message of a :class:`NoFiniteMaximumError`
    raised before the search: what is wrong, why, and what to do."""
    return f"The {name} likelihood {wrong} on this data: {why}. {advice}."


def _fix(spread: str) -> str:
    """How to hold ``spread``, a parameter or two ("beta and mu")."""
    held = ", ".join(f"'{name}': ..." for name in spread.split(" and "))
    return f"fix {spread} with `fixed={{{held}}}`"


def one_time_refusal(
    name: str, when: str, spread: str, of: str = "every observation"
) -> str:
    """The refusal of data that one failure time ``when`` explains
    ("100", "any time after 150"). ``spread`` is the parameter to fix, or
    two ("beta and mu"), and ``of`` says which rows the time explains."""
    return no_maximum_refusal(
        name,
        f"a single failure time ({when}) is consistent with {of}, "
        "so a distribution ever more concentrated there "
        "explains the data ever better, and the fit would run off to a "
        "degenerate spike",
        "Provide observations that disagree about when the failures "
        f"happened, or {_fix(spread)}",
    )


def touching_refusal(
    name: str, at: float, share: float, spread: str, discrete: bool
) -> str:
    """The refusal of data whose rows' ranges only touch, at ``at``, with
    a ``share`` of the units that end or start there ending there."""
    if discrete:
        why = (
            f"a failure at {at:g} or at {at + 1:g} is consistent with "
            f"every observation, so a distribution with ever more of its "
            f"mass on those two values, {share:.3g} of it at {at:g}, "
            "explains the data ever better"
        )
    else:
        why = (
            f"every observation's interval ends at {at:g}, starts there or "
            f"contains it (intervals that only touch), so a distribution "
            f"ever more concentrated at {at:g}, with {share:.3g} of its "
            "mass just below it and the rest just above, explains the data "
            "ever better"
        )
    return no_maximum_refusal(
        name,
        why + f", and no {name} reaches that limit",
        "Provide observations that disagree about when the failures "
        f"happened, or {_fix(spread)}",
    )


def one_age_refusal(
    name: str,
    at: float,
    share: float,
    spread: str,
    window: tuple[float, float] = (-math.inf, math.inf),
) -> str:
    """The refusal of units all inspected at the one age ``at``, a
    ``share`` of them found failed, and all seen through the one truncation
    ``window``."""
    entered, last = window
    seen = ""
    if last < math.inf:
        since = "by" if entered == -math.inf else f"between {entered:g} and"
        seen = f", for a unit that fails {since} {last:g},"
    elif entered > -math.inf:
        seen = f", for a unit still running at {entered:g},"
    return no_maximum_refusal(
        name,
        f"every unit was only seen to have failed by {at:g} or to have "
        f"lasted past it, so every {name} with a chance of failure of "
        f"{share:.3g} by {at:g}{seen} fits equally well",
        f"Provide observations at a second age, or {_fix(spread)}",
        # (the highest value is reached, by a whole curve of parameters)
        "has no single best answer",
    )


def few_ages_refusal(name: str, ages: int, wanted: str = "a third") -> str:
    """The refusal of a limited failure population whose units were only
    inspected, at one age or two; ``wanted`` is the further age to ask
    for."""
    seen = "one age" if ages == 1 else "two ages"
    return no_maximum_refusal(
        name,
        f"the units were only seen at {seen}, with no exact failure time, "
        f"and with lfp=True a whole curve of parameters gives the same "
        f"chance of failure there",
        f"Provide exact failure times or observations at {wanted} age, or "
        "fit without `lfp=True`",
        "has no single best answer",
    )


def flat_law_refusal(name: str, shown: str, law: str, spread: str) -> str:
    """The refusal of left and right censored rows in which the chance of
    failure does not rise with age. ``shown`` is what the data show of it
    ("the units found failed have a mean log age of 2.9, not above the 3
    of those found working") and ``law`` the flat law that the fit would
    run to ("the same chance of failure, 0.6, at every age")."""
    return no_maximum_refusal(
        name,
        "every observation only says that a unit had failed by an age "
        "(left censored) or was still working at it (right censored), and "
        f"the chance of failure does not rise with age: {shown}. The "
        "likelihood keeps rising as the distribution flattens towards "
        f"{law}, which no {name} has",
        "Check that c = -1 marks the units found failed and c = 1 those "
        "still working; otherwise provide exact failure times or "
        "intervals, or fix "
        f"{spread} with `fixed={{'{spread}': ...}}`",
    )


def edge_law_refusal(name: str, law: str, why: str, advice: str) -> str:
    """The refusal of data on which the likelihood keeps rising towards a
    simpler ``law`` at the edge of the family ("an InverseGaussian with an
    infinite mean"), ``why`` it does (empty where there is no more to say)
    and what to do."""
    return no_maximum_refusal(
        name,
        f"it keeps rising as the distribution tends to {law}, which no "
        f"{name} reaches" + (f" ({why})" if why else ""),
        advice,
    )


def zeros_alone_refusal(name: str) -> str:
    """The refusal of a zero-inflated fit whose zeros are the only units
    that were seen from the start."""
    return no_maximum_refusal(
        name,
        "it keeps rising as f0, the share that fails at 0, tends to 1. Every "
        "unit that did not fail at 0 entered late (tl), and is counted "
        "given that it had passed 0 when it was first seen, so nothing in "
        "the data speaks against a share of 1",
        "Provide units seen from the start (without a tl) that did not fail "
        "at 0, or give the share with `fixed={'f0': ...}`",
    )


#: The share of a bootstrap's refits that may stop at an unverified
#: maximum, at a peak that is not the highest point or on the boundary of the
#: model's support, or fail for a reason other than the data, before the
#: bounds warn: a few in a thousand are expected of small samples. A refit
#: with no finite maximum is always reported
#: (:func:`warn_bootstrap_refits`).
FAILED_SHARE = 0.02

#: The share of a bootstrap's refits that failed and were left out above
#: which the warning says that what is left is a selection.
SELECTED_SHARE = 0.1


class BootstrapRefitWarning(UserWarning):
    """Some of a bootstrap's refits reached no verified maximum of the
    likelihood. The counts are on the warning, so that a caller can read
    them without parsing the message.

    Attributes
    ----------
    n_boot : int
        The refits asked for.
    no_maximum : int
        Refits whose likelihood had no finite maximum, kept at the
        estimate they reached.
    no_estimate : int
        Resamples whose likelihood has no maximum at all (no failures,
        or one failure time that explains every row, say), so the fit
        refused them; left out.
    unverified : int
        Refits at an unverified maximum, kept.
    failed : int
        Refits that failed for another reason, left out.
    held : int
        Refits at a maximum on the boundary of the model's support
        (:func:`ordinary_maximum`), kept.
    local : int
        Refits at an ordinary peak that is not the highest point of the
        likelihood, of the models whose refits say so
        (:func:`noting_local_maxima`: not distributions and their
        regressions), kept.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import (
    ...     BootstrapRefitWarning,
    ...     warn_bootstrap_refits,
    ... )
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_bootstrap_refits(200, no_maximum=0, no_estimate=3)
    >>> w = caught[0].message
    >>> isinstance(w, BootstrapRefitWarning), w.no_estimate, w.n_boot
    (True, 3, 200)
    """

    def __init__(
        self,
        message: str,
        n_boot: int = 0,
        no_maximum: int = 0,
        no_estimate: int = 0,
        unverified: int = 0,
        failed: int = 0,
        held: int = 0,
        local: int = 0,
    ) -> None:
        super().__init__(message)
        self.n_boot = n_boot
        self.no_maximum = no_maximum
        self.no_estimate = no_estimate
        self.unverified = unverified
        self.failed = failed
        self.held = held
        self.local = local


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


#: How many distinct causes one warning names (the rest it counts).
NAMED_CAUSES = 3


def refit_cause(err: BaseException) -> str:
    """What a refit that raised is left out for, as one warning names it:
    the exception's type and the first line of its message (at most 120
    characters), so that refits failing the same way count as one
    cause."""
    message = (str(err).strip().splitlines() or [""])[0]
    if len(message) > 120:
        message = message[:117] + "..."
    name = type(err).__name__
    return f"{name}: {message}" if message else name


def describe_causes(causes: dict) -> str:
    """The causes of the refits left out (``causes``: each
    :func:`refit_cause` with its count), most frequent first, for one
    warning: "2 raised LinAlgError: singular matrix; 1 raised ValueError:
    ...", the first :data:`NAMED_CAUSES` named and the rest counted (all
    named where only one more would be).

    >>> from surpyval.utils.no_maximum import describe_causes
    >>> describe_causes({"LinAlgError: singular matrix": 2, "ValueError": 1})
    '2 raised LinAlgError: singular matrix; 1 raised ValueError'
    """
    ranked = sorted(causes.items(), key=lambda kv: (-kv[1], kv[0]))
    named = len(ranked) if len(ranked) <= NAMED_CAUSES + 1 else NAMED_CAUSES
    parts = [f"{k} raised {cause}" for cause, k in ranked[:named]]
    rest = ranked[named:]
    if rest:
        count = sum(k for _, k in rest)
        parts.append(
            f"{count} raised {len(rest)} other error"
            + ("" if len(rest) == 1 else "s")
        )
    return "; ".join(parts)


def warn_bootstrap_refits(
    n_boot: int,
    no_maximum: int = 0,
    no_estimate: int = 0,
    unverified: int = 0,
    failed: int = 0,
    advice: str = "treat the bounds as rough, or use bounds that need no "
    "refits",
    what: str = "bounds",
    causes: dict | None = None,
    at_limit: bool | int = False,
    held: int = 0,
    local: int = 0,
) -> None:
    """One :class:`BootstrapRefitWarning` for the refits of a bootstrap
    that reached no verified maximum of the likelihood: always where any
    had no finite maximum (``no_maximum`` kept at the estimate it
    reached, or, with ``at_limit``, where the caller moves such a refit
    onto its limit, at the limit it ran to, or, where it moves only some,
    ``at_limit`` the count of those; ``no_estimate`` left out),
    and where more than :data:`FAILED_SHARE` of the ``n_boot`` stopped
    at an unverified maximum, are at one on the boundary of the model's
    support or at a peak that is not the highest point, or failed for another
    reason (``unverified``, ``held`` and ``local``, kept; ``failed``, left
    out, each for one of ``causes``: the exception and its message, with its
    count, as :func:`describe_causes` says them). ``what`` names
    what the refits make (the bounds, the refits' spread, the p-values)
    and ``advice`` what to do. Where more than :data:`SELECTED_SHARE`
    failed, the warning says that the rest are a selection.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.no_maximum import warn_bootstrap_refits
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_bootstrap_refits(200, unverified=2)
    >>> caught
    []
    """
    bad = no_maximum + no_estimate + unverified + failed + held + local
    if not (no_maximum or no_estimate) and bad <= FAILED_SHARE * n_boot:
        return
    if failed > SELECTED_SHARE * n_boot:
        advice = (
            f"the {what} come only from the resamples it could be fitted to, "
            "a selection that can make them too narrow or too wide by an "
            f"amount that has not been measured; {advice}"
        )
    parts = []
    if no_maximum:
        moved = no_maximum if at_limit is True else int(at_limit)
        limit = f"kept at the limit {_plural(moved, 'it', 'they')} ran to"
        short = no_maximum - moved
        reached = (
            f"kept at the estimate {_plural(short, 'it', 'they')} reached"
        )
        parts.append(
            f"{no_maximum} with no finite maximum, "
            + (
                f"{moved} {limit} and {short} {reached}"
                if moved and short
                else limit if moved else reached
            )
            + " (a parameter running off to its limit), so that "
            + _plural(no_maximum, "it counts", "they count")
            + f" toward the end of the {what} it ran to"
        )
    if no_estimate:
        parts.append(
            f"{no_estimate} on "
            + _plural(no_estimate, "a resample", "resamples")
            + " whose likelihood has no maximum at all (no failures, or "
            "one failure time that explains every row, say), left out, "
            f"which narrows the {what}"
        )
    if unverified:
        parts.append(f"{unverified} at an unverified maximum, kept")
    if local:
        parts.append(
            f"{local} at an ordinary peak that is not the highest point of "
            "the likelihood, kept"
        )
    if held:
        parts.append(
            f"{held} at a maximum on the boundary of the model's support "
            f"(model.held_at), kept, where the {what} can be too narrow"
        )
    if failed:
        why = describe_causes(causes) if causes else ""
        parts.append(
            f"{failed} failed for another reason and left out"
            + (f" ({why})" if why else "")
        )
    warnings.warn(
        BootstrapRefitWarning(
            f"{bad} of the {n_boot} bootstrap refits did not reach "
            f"{'an ordinary' if held else 'a verified'} maximum of the "
            f"likelihood: {'; '.join(parts)}. "
            f"The data barely determine the model: {advice}.",
            n_boot=n_boot,
            no_maximum=no_maximum,
            no_estimate=no_estimate,
            unverified=unverified,
            failed=failed,
            held=held,
            local=local,
        ),
        stacklevel=caller_stacklevel(),
    )
