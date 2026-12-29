"""An ordinary peak of a frailty likelihood that has no highest point.

Where all the failures of every group are together at its last age, a Weibull's
likelihood rises without limit as the shape and the spread of the frailty grow
together (Theorem 4 of docs/proofs/frailty.rst). It can still have a peak at a
usual variance, which is the estimate that a user wants: such a fit is a
``"local maximum"`` (``utils.no_maximum.MAXIMUM_STATES``), and says that the
likelihood has no maximum. A search from one start can climb past it, so it is
looked for over the variance: at each of a few values the other parameters have
one best point (Theorem 7), and a peak is where that is higher than at the
values on both sides."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    quiet_maximum_warnings,
    warn_local_maximum,
)
from surpyval.utils.warnings import ignoring_warnings

from .._fit_skeleton import optimise_ph

#: The variances looked at, the first as good as none: a peak is ordinary
#: between the first and the last. (Of the positive stable the numbers are of
#: ``1 - alpha``, below 1.)
_VARIANCES = np.r_[1e-6, np.geomspace(1e-3, 1e3, 31)]
_BELOW_1 = np.r_[1e-6, 1e-3, 0.01, np.linspace(0.04, 0.96, 24), 0.98]


def variances(family: str) -> npt.NDArray:
    """The variances to look at for the law ``family``."""
    return _BELOW_1 if family == "positive_stable" else _VARIANCES


def _peaks(
    fun: Callable, start: npt.NDArray, at: npt.NDArray, floor: npt.NDArray
) -> "list[npt.NDArray]":
    """The points of the search's scale from which to climb, the best first:
    those at which ``fun`` (a negative log-likelihood, the variance the last
    of its arguments) is lowest over the others, and lower than at the values
    of ``at`` beside it. ``start`` is without the variance."""
    near, points, values = start, [], []
    for s in at:

        def held(v: npt.NDArray, s: float = float(s)) -> Any:
            return fun(anp.append(v, s))

        res = optimise_ph(held, near, quiet=True, floor=floor)
        good = bool(np.isfinite(res.fun) and np.all(np.isfinite(res.x)))
        near = np.asarray(res.x, dtype=float) if good else near
        points.append(np.append(near, s))
        values.append(float(res.fun) if good else np.inf)
    v = np.r_[np.inf, values]
    # (not the last: past it the likelihood may only rise)
    low = [
        k
        for k in range(len(points) - 1)
        if np.isfinite(values[k])
        and v[k + 1] <= v[k]
        and values[k] <= values[k + 1]
    ]
    return [points[k] for k in sorted(low, key=lambda k: values[k])]


def ordinary_peak(
    fun: Callable,
    climb: Callable[[npt.NDArray], Any],
    reached: Callable[[Any], "tuple[str, float, float]"],
    start: npt.NDArray,
    at: npt.NDArray,
    floor: npt.NDArray,
    largest: float,
) -> Any:
    """What ``climb`` finds from the highest ordinary peak of the negative
    log-likelihood ``fun``, or ``None`` where there is none.

    ``reached`` says of what a climb found its ``maximum``, its negative
    log-likelihood and its variance. It is at a peak where it passed the
    checks of one, at a variance of at most ``largest``."""
    best = None
    with quiet_maximum_warnings(), ignoring_warnings():
        with np.errstate(all="ignore"):
            points = _peaks(fun, start, at, floor)
        for point in points:
            try:
                found = climb(point)
            except ValueError:
                # (it ran off to where the likelihood is not finite)
                continue
            state, neg_ll, theta = reached(found)
            if state not in PASSED_CHECKS or not theta <= largest:
                continue
            if best is None or neg_ll < reached(best)[1] - 1e-9:
                best = found
    return best


def warn_ordinary(what: str, instead: str) -> None:
    """Say that a fit is at an ordinary peak of a likelihood that ``what``
    says has no highest point, and what to do ``instead``."""
    warn_local_maximum(
        f"the likelihood has no highest point: {what}",
        "The reported parameters are the best of those near them, a peak at "
        "a usual variance",
        instead,
    )


def local_line(model: Any) -> str:
    """What the printout says of a fit at a local maximum, as the repair
    models' does. (With late entry it is one below the likelihood of hazards
    without end, ``_late_groups``: whether there is a highest point is then
    not known.)"""
    if model.maximum_exists is not False:
        return (
            "\nMaximum: local. The likelihood is higher as the hazards grow "
            "without end,\n      and these are the estimates at an ordinary "
            "peak of it. See\n      model.maximum_check()."
        )
    return (
        "\nMaximum: local. The likelihood has no highest point on this data, "
        "and\n      these are the estimates at an ordinary peak of it. See"
        "\n      model.maximum_check()."
    )


#: What to do about a variance of 0 there, in place of a likelihood ratio
NO_INTERVAL = "a fit at a local maximum has no other interval for it"


def refuse_likelihood_ratio(model: Any) -> None:
    """Refuse the likelihood-ratio bounds of a fit at a local maximum.

    (Nor is a bootstrap named as the way out: failures that are together at
    the end of their groups are so in every resample of the groups, whose
    refits run off.)"""
    # (60 refits of the usual example of one: an upper bound of 3,161 for the
    # shape, where Wald's is 19, and 40 of the refits not at a maximum)
    if model.maximum == "local maximum":
        which = "with no highest point"
        if model.maximum_exists is not False:
            which = "that is higher as the hazards grow without end"
        raise ValueError(
            "There is no likelihood-ratio bound here: the fit is a local "
            f"maximum of a likelihood {which}, and a likelihood ratio is "
            "taken from the highest. Use method='wald' (the bounds about "
            "this peak)."
        )
