"""The refusal of data on which a semi-parametric recurrent-event regression
has no finite coefficients.

Along a direction ``d`` in which every event has the largest ``d'Z`` of the
units at risk at its time, and somewhere strictly the largest, the partial
likelihood of the coefficients rises for ever (the separation of a Cox fit:
``proportional_hazards.cox_separation``). Two models here keep that:

- **with a frailty** (``RecurrentCoxFrailty``). From any coefficients, jumps
  of the baseline and frailty distribution, move the coefficients along ``d``
  and divide each jump by ``exp(d'Z)`` of the events at its time. Every
  event's intensity stays as it is, and the cumulative intensity of every
  cluster falls, or does not move. A cluster's likelihood, the mean of ``u**D
  exp(-u A)`` over its frailty ``u``, rises as ``A`` falls, whatever the
  distribution. So no parameters are the best;
- **with weights** (``GhoshLin``). The estimating equation is the slope of a
  partial likelihood whose units at risk have positive weights. That is
  concave and keeps rising along ``d``, so its slope is nowhere 0.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.univariate.regression._aliasing import describe_columns
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.univariate.regression.proportional_hazards.cox_separation import (  # noqa: E501
    describe_runoff,
    proven_runoff,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings


def refusing_runoffs(name: str, fit: Callable[[], Any], rows: Callable) -> Any:
    """``fit()``, or a refusal in the ``name`` of the model where it found
    no finite maximum and the start-stop rows ``rows()``, ``(entry, end, c,
    Z)``, prove that its coefficients have none. Elsewhere the fit's own
    warnings are given, as in a bootstrap, which counts such a refit."""
    with collecting_warnings() as caught:
        found = fit()
    if (
        found.maximum == "no finite maximum"
        and refusal_wanted()
        and not run_offs_are_kept()
    ):
        _refuse(name, *rows())
    for one in caught:
        warnings.warn(
            str(one.message), one.category, stacklevel=caller_stacklevel()
        )
    return found


def _refuse(
    name: str,
    entry: npt.NDArray,
    end: npt.NDArray,
    c: npt.NDArray,
    Z: npt.NDArray,
) -> None:
    """Refuse the rows where a run-off is proven."""
    columns = np.flatnonzero(np.ptp(Z, axis=0) > 0)
    found = proven_runoff(end, Z[:, columns], c, np.ones(end.size), entry)
    if found is None:
        return
    direction, alone = found
    off = columns[np.flatnonzero(direction)]
    several = off.size > 1
    raise NoFiniteMaximumError(
        f"{name} has no finite coefficient for covariate column(s) "
        f"{describe_columns(off)} of Z: "
        f"{describe_runoff(direction, alone, columns, 'the units at risk')}"
        ", so the fit keeps improving as the "
        f"coefficient{'s run' if several else ' runs'} off without end. This "
        "happens when a group of units has no event: merge the group with "
        "another, or leave the covariate out."
    )
