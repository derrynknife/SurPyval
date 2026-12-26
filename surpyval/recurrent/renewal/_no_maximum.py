"""Whether an imperfect-repair model with covariates has a maximum, told
before the search and with a proof.

Every item's intensity is multiplied by ``exp(beta'Z)``. A set of parameters
is ruled out as the best where others are proven to be better, so each
argument below shows that *no* parameters are the best.

**Covariates that separate the items.** Take a direction ``(a, d)`` with ``a
+ d'Z`` equal to 0 at every failure and nowhere above 0, ``a`` being the
baseline's own scale (0 where it has none). Along it a failure's intensity
stays as it is, and the intensity of an item without a failure falls. Such an
item was watched from new, before any repair, so whatever the life and the
repair its likelihood rises, or stays where the baseline gives it no chance
of failure at all (every value of the coefficients is then as good). A group
of items without a failure is the usual case.

**A life that tightens.** At perfect repair the Kijima, ARA and G1 models are
the proportional hazards regression of the times between failures, and that
is one of their members. Where the covariates explain every time between
failures exactly and no item ran longer without one, a life that is ever more
concentrated there has a likelihood without an upper limit
(:mod:`surpyval.utils.no_maximum_proof`), and so has the repair model.

**A failure again at the same instant.** The repair can be seen in nothing
else: no item was watched on after a failure, and some failed twice at once.
Then two more things are proven. At no repair (``rho = 0``, or ``q = 1``) the
Kijima, ARA and ARI models are a proportional intensity process in the items'
ages, whose events have the rate of the life's hazard. Where the covariates
explain the age of every failure exactly, and nothing was watched past it, a
life ever more concentrated there makes those rates grow without limit. And a
Kijima ``q`` enters the likelihood through the hazard at the age ``q x`` alone,
at the second failure: for a life whose hazard has no upper limit neither has
the likelihood as ``q`` grows.

**A trend that runs off (G1).** The ``j``-th gap of an item is stretched by
``(1 + q)**j``. With a Weibull, Exponential or Rayleigh baseline of shape
``k`` that multiplies its hazard by ``exp(-k log(1 + q) j)`` (the factor ``(1
+ q)**-j`` of the density included). So the model *is* the proportional
hazards regression of the gaps with ``j`` as one more covariate, of
coefficient ``-k log(1 + q)``, and all that is proven of that regression is
proven of it: which data have no maximum, and that a fit is the maximum
(:mod:`~surpyval.recurrent.renewal._g1_proof`). With another life
only this is used: if
no item failed twice, and some ran on after a failure, their likelihood rises
as ``q`` grows, and nothing else moves.

**No repair in the data.** Where no item was watched after a failure, nor
failed again at the same instant, the likelihood does not depend on the repair
at all (:func:`~surpyval.recurrent.renewal.fit_mixin.shows_repair`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal.fit_mixin import shows_repair
from surpyval.recurrent.renewal.renewal_model import event_positions
from surpyval.utils.aliases import canonical_name
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import (
    Model,
    one_age,
    raising_direction,
    rows_of,
)

#: The shape of the baselines with which G1 is a proportional hazards
#: regression with the gap's place as a covariate; ``None`` for a free one.
POWER_LIVES = {"Weibull": None, "Exponential": 1.0, "Rayleigh": 2.0}

#: The lives whose proportional hazards regression is linear in all its
#: parameters, and whether in the log of the time.
_TIGHTENS = {"Weibull": True, "Gumbel": False}

#: Lives whose hazard grows without limit with the age (a Weibull's with a
#: shape above 1).
_WEARS_OUT = ("Weibull", "Rayleigh", "Gumbel", "Normal")

#: The other lives that can concentrate on any one time, with part of them
#: on each side of it.
_GATHERS = (
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "GumbelLEV",
    "Gamma",
    "Gompertz",
    "BirnbaumSaunders",
    "InverseGaussian",
    "ExpoWeibull",
    "GeneralizedGamma",
    "GeneralizedF",
)


def life_of(dist: Any) -> str:
    """The canonical name of a life of the package, which the theorems go by;
    ``""`` for any other, whatever it is called (a ``CustomDistribution`` can
    be named "Weibull")."""
    from surpyval.univariate import parametric

    name = str(canonical_name(dist))
    own = getattr(parametric, name, None)
    return name if own is not None and type(dist) is type(own) else ""


class RunOff(NamedTuple):
    """Why data have no maximum."""

    #: What makes the likelihood rise, and what to do instead.
    why: str
    advice: str
    #: The coefficients (or the repair parameter) that run off.
    moved: list[str]


#: Times between failures that differ by less than this share of the ages they
#: are differences of, a few units in the last place, are the same: 3 * 12.3 is
#: 36.900000000000006, and a third gap of 12.3 comes out longer than the first.
ROUNDING = 2.0**-50


def ages_of(gap: npt.NDArray, position: npt.ArrayLike) -> npt.NDArray:
    """The age that each row ends at, of the gaps of items in order."""
    first = np.asarray(position) == 0
    start = np.maximum.accumulate(np.where(first, np.arange(gap.size), 0))
    total = np.cumsum(gap)
    return total - total[start] + gap[start]


def level_gaps(gap: npt.ArrayLike, position: npt.ArrayLike) -> npt.NDArray:
    """``gap`` with those that are equal but for the rounding of the ages made
    equal, for a proof that turns on it; ``position`` is each row's place in
    its item, 0 for the first."""
    gap = np.asarray(gap, dtype=float)
    if not gap.size:
        return gap
    ages = ages_of(gap, position)
    order = np.argsort(gap, kind="stable")
    known, close = gap[order], (ROUNDING * ages)[order]
    new = np.r_[True, np.diff(known) > np.maximum(close[1:], close[:-1])]
    out = np.empty_like(gap)
    out[order] = known[np.flatnonzero(new)[np.cumsum(new) - 1]]
    # (a gap of 0 is two failures at one instant, and no other is one)
    return np.where(gap == 0, 0.0, np.where(out == 0, gap, out))


def _gaps(data: Any) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Each row's time since the last failure, which rows are failures, and
    how many failures its item had before."""
    gap = np.asarray(data.get_interarrival_times(), dtype=float)
    failed = np.asarray(data.c) == 0
    position = event_positions(data.i)
    return level_gaps(gap, position), failed, position


def refuse_no_repair(data: Any, name: str, label: str) -> None:
    """Refuse data in which no item failed, or none was watched after a
    failure."""
    if not np.any(np.asarray(data.c) == 0):
        raise NoFiniteMaximumError(
            f"The {name} likelihood has no maximum on this data: no item "
            "failed (every row is a c=1 row), so it keeps rising as the "
            "intensity falls to 0. A fit needs failures."
        )
    if shows_repair(data):
        return
    raise NoFiniteMaximumError(
        f"The {name} likelihood has no single best answer on this data: no "
        "item was watched after a failure, so nothing shows what a repair "
        f"does, and every {label} fits equally well. Give each item's rows "
        "on from its first failure (and a c=1 row for the end of its "
        "observation), or fit the times to first failure with a regression "
        "such as WeibullPH."
    )


def _moving(
    until: npt.NDArray,
    gap: npt.NDArray,
    columns: npt.NDArray,
    constant: bool,
    spread: bool = False,
    log: bool = True,
) -> npt.NDArray | None:
    """The ``columns`` that move along a direction that never lowers the
    likelihood of gaps ``gap`` (ended by a failure where ``until`` is
    finite) and raises it; ``None`` where none is proven."""
    return raising_direction(
        Model(constant, spread, log), rows_of(gap, until, columns), spread
    )


def run_off(
    data: Any,
    dist: Any,
    kept: npt.NDArray,
    names: list[str],
    scaled: bool,
    family: str,
    label: str,
) -> RunOff | None:
    """Why the repair model ``family`` with the baseline ``dist`` has no
    maximum on ``data``; ``None`` where that is not proven. ``kept`` are the
    columns of the covariates whose coefficients, ``names``, are estimated;
    ``scaled`` says whether the baseline takes in a constant, and ``label``
    is the repair parameter."""
    Z = np.asarray(data.Z, dtype=float)[:, kept]
    gap, failed, position = _gaps(data)
    # (a row that ends as it began was not watched)
    seen = failed | (gap > 0)
    gap, failed, Z, j = gap[seen], failed[seen], Z[seen], position[seen]
    until = np.where(failed, gap, np.inf)
    age = np.ones(gap.size)
    still = np.where(failed, 1.0, np.inf)
    life = life_of(dist)

    if Z.shape[1]:
        # (at one age, whatever it is: no direction here depends on it)
        moved = _moving(still, age, Z, scaled)
        if moved is not None:
            return _covariates([n for n, m in zip(names, moved) if m])
    if family != "GeneralizedOneRenewal" and not np.any((j > 0) & (gap > 0)):
        at_once = _at_once(data, dist, kept, names, scaled, family, life)
        if at_once is not None:
            return at_once
    if family == "ARI":
        return None
    if family == "GeneralizedOneRenewal":
        trend = _trend(gap, failed, until, Z, j, names, scaled, life, label)
        if trend is not None:
            return trend
    if life in _TIGHTENS:
        moved = _moving(until, gap, Z, scaled, True, _TIGHTENS[life])
    elif life in _GATHERS and one_age(rows_of(gap, until, Z)):
        moved = np.zeros(Z.shape[1], dtype=bool)
    else:
        moved = None
    if moved is None:
        return None
    return _tightens([n for n, m in zip(names, moved) if m])


def _at_once(
    data: Any,
    dist: Any,
    kept: npt.NDArray,
    names: list[str],
    scaled: bool,
    family: str,
    life: str,
) -> RunOff | None:
    """What :func:`run_off` finds where a repair is seen only through a
    second failure at the same instant."""
    advice = (
        "Give each item's rows on from its first failure (and a c=1 row for "
        "the end of its observation), or make the failures of one instant "
        "one row and fit the times to first failure with a regression such "
        "as WeibullPH"
    )
    only = (
        "a repair is seen only through a second failure of an item at the "
        "same instant"
    )
    age = np.asarray(data.x, dtype=float)
    until = np.where(np.asarray(data.c) == 0, age, np.inf)
    Z = np.asarray(data.Z, dtype=float)[:, kept]
    line = getattr(dist, "_log_intensity_line", None)
    if family == "ARI":
        log = True if line == "log time" else None
    else:
        log = _TIGHTENS.get(life)
    moved = None
    if log is not None:
        moved = _moving(until, age, Z, scaled, True, log)
    elif life in _GATHERS and one_age(rows_of(age, until, Z)):
        moved = np.zeros(Z.shape[1], dtype=bool)
    if moved is not None:
        gone = [n for n, m in zip(names, moved) if m]
        also = f" but for {', '.join(map(repr, gone))}" if gone else ""
        return RunOff(
            "it has no upper limit as the baseline concentrates on the end "
            f"of the watch (every failure is at the same age{also}, no item "
            f"was watched past it, and {only})",
            advice,
            gone,
        )
    if family == "GeneralizedRenewal" and life in _WEARS_OUT:
        return RunOff(
            f"it has no upper limit as q runs off ({only}, and that is the "
            "likelier the older the repair leaves the item)",
            advice,
            ["q"],
        )
    return None


def _trend(
    gap: npt.NDArray,
    failed: npt.NDArray,
    until: npt.NDArray,
    Z: npt.NDArray,
    j: npt.NDArray,
    names: list[str],
    scaled: bool,
    life: str,
    label: str,
) -> RunOff | None:
    """What :func:`run_off` finds with the G1 trend free."""
    place = j.astype(float)[:, None]
    age, still = np.ones(gap.size), np.where(failed, 1.0, np.inf)
    if life not in POWER_LIVES:
        # The trend alone
        alone = _moving(still, age, place, False)
        return None if alone is None else _trend_said([], label)
    columns = np.column_stack([Z, place])
    moved = _moving(still, age, columns, scaled)
    if moved is not None:
        return _trend_said([n for n, m in zip(names, moved) if m], label)
    if life not in _TIGHTENS:
        return None
    moved = _moving(until, gap, columns, scaled, True)
    if moved is None:
        return None
    return _tightens([n for n, m in zip([*names, label], moved) if m])


def _listed(names: list[str]) -> str:
    listed = ", ".join(repr(name) for name in names)
    return f"the coefficient{'' if len(names) == 1 else 's'} of {listed}"


def _covariates(moved: list[str]) -> RunOff:
    return RunOff(
        f"it keeps rising as {_listed(moved)} "
        f"run{'s' if len(moved) == 1 else ''} off (a covariate separates the "
        "items that failed from those that did not, as a group of items "
        "with no failure does)",
        "Merge the group with another, or leave the covariate out",
        moved,
    )


def _trend_said(moved: list[str], label: str) -> RunOff:
    also = f", and {_listed(moved)} with it" if moved else ""
    return RunOff(
        f"it keeps rising as {label} runs off{also} (the times that ended "
        "in a failure are told apart from those that did not by how many "
        "failures came before, as where no item failed twice)",
        "Watch the items for longer, or fit a model without a trend, such as "
        "ProportionalIntensityRenewal",
        [*moved, label],
    )


def _tightens(moved: list[str]) -> RunOff:
    by = " but for " + ", ".join(repr(name) for name in moved) if moved else ""
    return RunOff(
        "it has no upper limit as the baseline life concentrates on one "
        f"time (every time between failures is the same{by}, and no item ran "
        "longer without a failure)",
        "Give more failures, or a baseline whose shape is known (Exponential "
        "or Rayleigh)",
        moved,
    )
