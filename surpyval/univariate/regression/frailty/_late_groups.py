"""Frailty fits in which every group entered late (``entry_selects="groups"``)
and whose likelihood rises as the hazards grow without end.

A group is in the data as all its units had survived to their entries, so its
likelihood is divided by the chance of that. Where every group has such a
unit, the likelihood tends to a finite number as the hazards grow, instead of
falling to 0: the groups are then those of the smallest frailties, however
small (Theorem 22 of docs/proofs/frailty.rst). It can be highest there, and
then no parameters are the best (#2362). A search that ends there has *run
off*: the groups' cumulative hazards at their entries, for a frailty of 1, are
all beyond any that a group could have lived through.

:func:`settled` looks at the end of a search and, for the baselines with a
level (Weibull, Exponential), at what lies far out: an ordinary peak is kept,
as a ``"local maximum"`` where the far end is higher; and with none the fit is
one of ``"no finite maximum"``, and warns. That there is no best answer is not
said to be proven: the theorem speaks of the far end alone."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    quiet_maximum_warnings,
    warn_local_maximum,
    warn_no_maximum,
)
from surpyval.utils.warnings import ignoring_warnings

#: The cumulative hazard at its entries, at a frailty of 1, from which a group
#: could not have been there but for a frailty next to 0
RAN_OFF = 1e4
#: How many times the hazards are raised for a look at the far end
FAR = 1e8
#: How much higher the far end has to be, beyond rounding
_HIGHER = 1e-6

_WHY = (
    "every group entered late (tl), so as the hazards grow without end, and "
    "the groups that lived to their entries are those of ever smaller "
    "frailties, the likelihood does not fall but tends to a limit"
)
_ADVICE = (
    "give a group followed from the start (tl = 0), or, where the units were "
    "sampled one by one among those alive, use entry_selects='units'"
)


class Climbed(NamedTuple):
    """The end of a search: what it ``found``, as the fit has it, its
    ``maximum``, negative log-likelihood and the least of the groups'
    cumulative hazards at their entries (:func:`least_at_entry`)."""

    found: Any
    maximum: str
    neg_ll: float
    at_entry: float

    @property
    def ran_off(self) -> bool:
        """Whether those are all beyond what a group lives through."""
        return self.at_entry >= RAN_OFF


def least_at_entry(at_entry: npt.NDArray) -> float:
    """The least of the groups' cumulative hazards at their entries, for a
    frailty of 1 (0 for a group followed from the start)."""
    least = float(np.min(at_entry)) if at_entry.size else 0.0
    return np.inf if np.isnan(least) else least


def with_raised_hazard(name: str, params: npt.NDArray) -> npt.NDArray:
    """The parameters of a Weibull or an Exponential whose hazard is ``FAR``
    times as large at every age."""
    out = np.array(params, dtype=float)
    out[0] *= FAR if name == "Exponential" else FAR ** (-1.0 / out[1])
    return out


def settled(
    first: Climbed,
    far: "Callable[[], Climbed] | None",
    near: "Callable[[], list[Climbed]]",
) -> "tuple[Any, str]":
    """What to report of a search that ended at ``first``, and its
    ``maximum``, with the warning that goes with it. ``far`` climbs from
    hazards that are ``FAR`` times as large, for a baseline with a level, and
    ``near`` from a few usual places."""

    def ordinary(one: Climbed) -> bool:
        return one.maximum in PASSED_CHECKS and not one.ran_off

    best = first
    with quiet_maximum_warnings(), ignoring_warnings():
        if first.ran_off:
            peaks = [one for one in near() if ordinary(one)]
            beyond = first
            if not peaks:
                best = first
            else:
                best = min(peaks, key=lambda one: one.neg_ll)
        elif far is None or not ordinary(first):
            return first.found, first.maximum
        else:
            try:
                beyond = far()
            except ValueError:
                return first.found, first.maximum
    if best.ran_off:
        warn_no_maximum(
            f"{_WHY}, and the search went on towards it, to cumulative "
            f"hazards at the entries of {best.at_entry:.3g} or more for a "
            "frailty of 1. Whether some parameters are better than that "
            "limit is not known",
            "The reported parameters are where the search stopped, and their "
            "standard errors and bounds are meaningless",
            _ADVICE,
        )
        return best.found, "no finite maximum"
    if beyond.ran_off and beyond.neg_ll < best.neg_ll - _HIGHER:
        warn_local_maximum(
            f"{_WHY}, which is higher than this fit by "
            f"{best.neg_ll - beyond.neg_ll:.3g} in log-likelihood or more",
            "The reported parameters are the best of those near them",
            _ADVICE,
        )
        return best.found, "local maximum"
    return best.found, best.maximum
