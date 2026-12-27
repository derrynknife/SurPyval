"""The transitions' hazards as the solvers of the transition probabilities
take them, and what to say where one is not defined."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


class TransitionHazards:
    """``values(t, rate)``, the ``(len(t), n_transitions)`` cumulative
    hazards of a model's transitions at the times ``t`` (their hazards
    with ``rate``), with what to say where one is not defined
    (:meth:`undefined`).

    ``models`` and ``names`` are the transitions'. ``fitting``: a fit
    asks, not a prediction. ``reset``: the times are times in a state, so
    that no later start of a prediction avoids the first of them.
    ``signed``: an additive hazard is given as it is where it is below 0,
    and what comes of it is judged by the caller. With ``jumps``
    (:class:`~surpyval.multistate._jumps.Jumps`), the hazards given are
    those between its instants, and the solver steps over each with its
    matrix."""

    def __init__(
        self,
        values: Callable[[npt.NDArray, bool], npt.NDArray],
        models: Sequence[Any],
        names: Sequence[str],
        fitting: bool = False,
        reset: bool = False,
        signed: bool = False,
        jumps: Any = None,
    ) -> None:
        self.values = values
        self.models = models
        self.names = names
        self.fitting = fitting
        self.reset = reset
        self.signed = signed
        self.jumps = jumps

    def __call__(self, t: npt.NDArray, rate: bool) -> npt.NDArray:
        if self.jumps is None:
            return self.values(t, rate)
        return self.jumps.continuous(self.values(t, rate), t, rate)

    def undefined(self, t: float, j: int) -> str:
        """That transition ``j`` has no hazard at ``t``, why, and what
        serves instead. An additive hazard is ``nan`` where it or its
        integral is negative for the covariates then (#828, #1981)."""
        model, name = self.models[j], self.names[j]
        at = f"a time in the state of {t:g}" if self.reset else f"t = {t:g}"
        sought = "likelihood" if self.fitting else "transition probabilities"
        if getattr(model, "kind", None) != "Additive Hazard":
            what = (
                f"The cumulative hazard of the transition {name} is not "
                f"defined (NaN) at {at}, so the {sought} cannot be found: "
            )
            if self.fitting or self.reset:
                return (
                    what + "use distributions defined for every time from 0."
                )
            return what + (
                "predict from a start 's' inside the support of every "
                "transition's distribution."
            )
        from surpyval.univariate.regression._prediction import ph_model_named

        bz = "beta'(Z - center)" if model._has_center() else "beta'Z"
        where = (
            "for a covariate row of the data, at parameters tried"
            if self.fitting
            else "for these covariates"
        )
        what = (
            f"The additive hazard h_0(t) + {bz} of the transition {name}, or "
            f"its integral, is negative at {at} {where}: the transition is "
            f"not a distribution there, so the {sought} cannot be found. "
        )
        ph = (
            "that transition with a proportional hazards model"
            f"{ph_model_named(model.distribution)}, which has no such limit."
        )
        if self.fitting:
            return what + "Fit " + ph
        rows = "Query covariates for which it is not negative, "
        if self.reset:
            return what + rows + "or fit " + ph
        return (
            what
            + rows
            + (
                "predict from a start 's' past the times where it is, or fit "
                + ph
            )
        )


def is_signed(cumhaz: Any) -> bool:
    """Whether a hazard of ``cumhaz`` can be below 0
    (:class:`TransitionHazards`)."""
    return bool(getattr(cumhaz, "signed", False))


def refuse_undefined(
    H: npt.NDArray,
    cumhaz: Callable[[npt.NDArray, bool], npt.NDArray],
    t: npt.NDArray,
) -> None:
    """Refuse ``H``, ``cumhaz``'s values at ``t``, where one is ``nan``."""
    undefined = np.argwhere(np.isnan(H))
    if not undefined.size:
        return
    row, j = undefined[0]
    if isinstance(cumhaz, TransitionHazards):
        raise ValueError(cumhaz.undefined(float(t[row]), int(j)))
    raise ValueError(
        "A transition's cumulative hazard is not defined (NaN) at "
        f"{t[row]:g}, so the transition probabilities cannot be found."
    )
