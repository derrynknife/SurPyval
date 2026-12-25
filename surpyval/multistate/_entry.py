"""The entry points of the multi-state fits: a :class:`SurpyvalData` as
the data, and the other names of their arguments.

``fit(data)`` takes the data's own arrays (``x``, ``e``, ``s`` as
``state``, ``tl``, ``i``, ``n`` and, for the regressions, ``Z`` named by
``covariate_names``) through :func:`accepts_surpyval_data`, as the other
families do; :func:`multistate_data` checks first what only a multi-state
fit can say: data without ``s`` starts every row from the one initial
state (competing risks), and what these models cannot take is refused
with the reason and the fix.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from surpyval.utils.surpyval_data import (
    SurpyvalData,
    refuses_surpyval_data_with,
    units_with_several_rows,
)
from surpyval.utils.warnings import named

F = TypeVar("F", bound=Callable[..., Any])

#: The initial state of data without ``s`` when no ``transitions`` are
#: given: the name ``TransitionMatrix.competing_risks`` gives it.
DEFAULT_INITIAL_STATE = "event-free"


def other_name(alias: str, name: str) -> Callable[[F], F]:
    """Let a method take its argument ``name`` as ``alias`` too: one
    argument under two names, neither deprecated (``s`` for ``state``,
    ``s_col`` for ``state_col``). Giving both is a ``TypeError``. The
    signature shows ``alias`` as a keyword."""

    def decorate(method: F) -> F:
        signature = inspect.signature(method)

        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if alias in kwargs:
                value = kwargs.pop(alias)
                if value is not None:
                    bound = signature.bind_partial(*args, **kwargs)
                    if bound.arguments.get(name) is not None:
                        raise TypeError(
                            f"Both {name}= and {alias}= were given: they "
                            "are the same argument (the state of each "
                            "row), so give one."
                        )
                    kwargs[name] = value
            return method(*args, **kwargs)

        params = list(signature.parameters.values())
        extra = inspect.Parameter(
            alias, inspect.Parameter.KEYWORD_ONLY, default=None
        )
        last = [p for p in params if p.kind is p.VAR_KEYWORD]
        rest = [p for p in params if p.kind is not p.VAR_KEYWORD]
        setattr(
            wrapper,
            "__signature__",
            signature.replace(parameters=rest + [extra] + last),
        )
        return wrapper  # type: ignore[return-value]

    return decorate


#: The fits that take what the other multi-state fits, and their own
#: ``fit_bayes``, do not.
_BY_FIT = (
    "By maximum likelihood, ParametricMultiState.fit and "
    "ParametricMultiStateRegression.fit"
)


def _rows(mask: np.ndarray) -> str:
    """The first few row numbers of ``mask``, as text."""
    rows = np.flatnonzero(mask)
    shown = ", ".join(str(int(r)) for r in rows[:5])
    return shown + (", ..." if rows.size > 5 else "")


def initial_state(transitions: Any) -> Any:
    """The state every row of data without ``s`` starts from: the one
    state of ``transitions`` with no transition into it, or
    :data:`DEFAULT_INITIAL_STATE` where no transitions are given."""
    if transitions is None:
        return DEFAULT_INITIAL_STATE
    from surpyval.multistate.transitions import TransitionMatrix

    tm = (
        transitions
        if isinstance(transitions, TransitionMatrix)
        else TransitionMatrix(transitions)
    )
    entered = {b for _, b in tm.transitions}
    starts = [s for s in tm.states if s not in entered]
    if len(starts) != 1:
        raise ValueError(
            "The SurpyvalData has no states (s), so every row would start "
            "from the one initial state, but the transitions have "
            + (
                f"{len(starts)} states with no transition into them "
                f"({starts!r})"
                if starts
                else "no state without a transition into it"
            )
            + ": give each row's state in the data, "
            "SurpyvalData(x, ..., s=s, e=e, i=i)."
        )
    return starts[0]


def _checked(
    data: SurpyvalData,
    regression: bool,
    transitions: Any,
    intervals: bool = False,
    varying: bool = False,
    truncated: bool = False,
) -> Any:
    """``data`` as the multi-state fits take it, or a refusal saying why
    not and what to do: a shallow copy with ``s`` filled where it has
    none, and its covariates as a named table. With ``intervals`` (the
    fits that take a move known only to lie between two times), rows
    with ``c = 2`` become the two-column ``x``, ``[xl, xr]``."""
    n_rows = len(data.c)
    if data.e is None:
        raise ValueError(
            "The SurpyvalData has no e: a multi-state model needs the "
            "state each row moved into (e, blank where the unit was still "
            "in its state). Build it with SurpyvalData(x, ..., s=s, e=e); "
            "for survival data with no states, KaplanMeier or a "
            "distribution's fit takes it as it is."
        )
    left = data.c == -1
    if left.any() and not intervals:
        raise ValueError(
            f"Rows {_rows(left)} are left censored (c = -1, a move into e "
            "at some time before x), which this model does not take. "
            f"{_BY_FIT} take them (as a move between the "
            "start of the spell and x); here, leave those rows out "
            "(data[(data.c == 0) | (data.c == 1)])."
        )
    interval = (data.c == 2) | left
    if interval.any() and not intervals:
        raise ValueError(
            f"Rows {_rows(interval)} are interval censored (c = 2): a "
            "change of state seen only between two times is not supported "
            f"by this model. {_BY_FIT} take such moves; here, "
            "give each move at the time it was seen, or leave those rows out "
            "(data[(data.c == 0) | (data.c == 1)])."
        )
    odd = ~np.isin(data.c, (-1, 0, 1, 2))
    if odd.any():
        raise ValueError(
            f"Rows {_rows(odd)} have censoring flags other than -1, 0, 1 "
            "and 2, which a multi-state model cannot read."
        )
    out = data
    if interval.any():
        # Each interval-censored row's move lies in (xl, xr], read as the
        # two-column x of the arrays; every other row's time is its lower
        # end (xl = xr), and the move is carried by e as for c = 0. A
        # left-censored row's move (c = -1) was at some time before x:
        # xl = -inf, read as the start of its spell.
        x2 = np.asarray(data.x, dtype=float)
        lower = x2[:, 0] if x2.ndim == 2 else x2
        upper = x2[:, 1] if x2.ndim == 2 else x2
        lower = np.where(left, -np.inf, lower)
        out = copy.copy(data)
        out.x = np.column_stack([lower, np.where(interval, upper, lower)])
        out.c = np.where(interval, 0, data.c)
    elif np.ndim(data.x) == 2:
        # Ranges read row by row (x, xl and xr together) keep every row's
        # time as [lower, upper]: with only exact and right-censored rows
        # left, each row's time is its lower end.
        out = copy.copy(data)
        out.x = np.asarray(data.x)[:, 0]
    if bool(np.isfinite(data.tr).any()) and not truncated:
        raise ValueError(
            "The SurpyvalData has right truncation (tr), which this model "
            "does not take (it takes each row's entry, tl). "
            f"{_BY_FIT} take it, with the state that had to "
            "be reached by then (reached=). Leave it out of the data here."
        )
    if data.time_varying_covariates is not None and not varying:
        raise ValueError(
            "The SurpyvalData has time-varying covariates, which this "
            "multi-state model does not take: "
            "ParametricMultiStateRegression.fit takes them, by maximum "
            "likelihood (each unit's path keyed by its i); here, split "
            "each stay at the changes into rows with the covariates fixed, "
            "or use data.without('time_varying_covariates')."
        )
    if data.Z is not None and not regression:
        raise ValueError(
            "This model takes no covariates, which the SurpyvalData "
            "holds: use data.without('covariates'), or "
            "MultiStateProportionalHazards or "
            "ParametricMultiStateRegression, which take them."
        )
    if data.s is None:
        _refuse_several_rows(data)
        masked = (data.c == 0) & np.array([v is None for v in data.e])
        if masked.any():
            raise ValueError(
                f"Rows {_rows(masked)} failed (c = 0) with no state "
                "entered in e: a multi-state model needs the state each "
                "move went into. Give it in e, or use CompetingRisks, "
                "which takes masked causes."
            )
        out = copy.copy(out) if out is data else out
        s = np.empty(n_rows, dtype=object)
        s[:] = [initial_state(transitions)] * n_rows
        out.s = s
    if regression and data.Z is not None and data.covariate_names:
        import pandas as pd

        if out is data:
            out = copy.copy(data)
        out.Z = pd.DataFrame(
            np.asarray(data.Z), columns=list(data.covariate_names)
        )
    return out


def _refuse_several_rows(data: SurpyvalData) -> None:
    """Refuse data without ``s`` whose units have several rows: they are
    not stays from the one initial state, so fitting them as such would
    be another model."""
    units = units_with_several_rows(data)
    if not units:
        return
    which = (
        f"Unit{'s' if len(units) > 1 else ''} {named(units)} "
        f"{'have' if len(units) > 1 else 'has'} several rows"
    )
    repeated = data.a is not None and bool(
        ((np.asarray(data.c) != 1) & (np.asarray(data.a) == 0)).any()
    )
    kind = (
        "repeated events (a = 0 where the unit carried on), which the "
        "recurrent models in surpyval.recurrent take"
        if repeated
        else "stretches of the unit's life with the covariates fixed in "
        "each, which a regression's fit_tvc takes (CoxPH.fit_tvc, for "
        "example)"
    )
    raise ValueError(
        f"{which} and the SurpyvalData has no states (s): without s every "
        "row is a unit starting from the one initial state, and these "
        f"rows read as {kind}. For a multi-state model, give each row's "
        "state in the data, SurpyvalData(x, ..., s=s, e=e, i=i)."
    )


def multistate_data(
    method: F | None = None, *, intervals: bool = False
) -> Any:
    """Check a SurpyvalData given to a multi-state ``fit`` (see the
    module docstring), before :func:`accepts_surpyval_data` fills the
    fit's arguments from it. Apply it above that decorator. With
    ``intervals=True`` (``@multistate_data(intervals=True)``, for the fits
    whose ``x`` may be two columns), interval-censored rows (``c = 2``)
    are passed on as the moves of ``x = [xl, xr]``; otherwise they are
    refused, as left-censored rows always are."""
    if method is None:
        return functools.partial(multistate_data, intervals=intervals)
    signature = inspect.signature(method)
    regression = "Z" in signature.parameters
    varying = "time_varying_covariates" in signature.parameters
    truncated = "tr" in signature.parameters

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind_partial(*args, **kwargs)
        data = bound.arguments.get("x")
        if not isinstance(data, SurpyvalData):
            return method(*args, **kwargs)
        if bound.arguments.get("state") is not None:
            raise TypeError(
                "x is a SurpyvalData, which holds the data: leave out "
                "state= (or s=; give the states in the data, "
                "SurpyvalData(x, ..., s=s, e=e, i=i))."
            )
        bound.arguments["x"] = _checked(
            data,
            regression,
            bound.arguments.get("transitions"),
            intervals,
            varying,
            truncated,
        )
        return method(*bound.args, **bound.kwargs)

    return wrapper


#: The refusal of a SurpyvalData by the panel multi-state models.
PANEL_REFUSAL = (
    "The panel multi-state models take arrays of visits (x, s, i), not a "
    "SurpyvalData: their s is the state seen at each visit, while a "
    "SurpyvalData's s is the state a unit was in during the row. Pass the "
    "arrays, or use fit_from_df; for stays in states with the times of "
    "the moves, MultiState.fit(data) takes a SurpyvalData."
)


def refuses_surpyval_data(method: F) -> F:
    """Refuse a SurpyvalData given to a panel model's ``fit``, which takes
    arrays of visits: there ``s`` is the state seen at each visit, not the
    state a unit was in during a row, as in a SurpyvalData."""
    return refuses_surpyval_data_with(PANEL_REFUSAL)(method)


#: The arguments of the hidden Markov (misclassification) panel model.
MISCLASSIFICATION_ARGUMENTS = (
    "misclassification",
    "initial_probabilities",
    "misclassification_covariates",
    "initial_covariates",
)


def refuses_misclassification(method: F) -> F:
    """Refuse ``misclassification`` or ``initial_probabilities`` given
    to a parametric panel model's ``fit`` with a ``ValueError`` that
    names the model that takes them (principle 2), not Python's
    ``TypeError`` for an unknown keyword."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        given = [
            name
            for name in MISCLASSIFICATION_ARGUMENTS
            if kwargs.get(name) is not None
        ]
        if given:
            raise ValueError(
                f"{given[0]!r} is not taken by the parametric panel "
                "models: misclassified states (a hidden Markov model) "
                "are built for constant intensities only. Use "
                "PanelMultiState.fit(..., misclassification=...) or "
                "PanelMultiStateRegression.fit, whose pci= lets the "
                "intensities change at given times; or leave "
                f"{given[0]!r} out to take every visit's state as the "
                "true state."
            )
        for name in MISCLASSIFICATION_ARGUMENTS:
            kwargs.pop(name, None)
        return method(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
