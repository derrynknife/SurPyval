"""Data on which the likelihood of :mod:`service_ageing
<surpyval.univariate.service_ageing>` is proven to have no maximum.

Three facts, each a proof and not a sign:

1. **One effective age.** Where some rate puts every exact failure at one
   effective age, with every other row consistent with a failure there, a
   life of two parameters can be concentrated ever more tightly at that age
   and the density of each failure grows without limit. With one failure,
   or failures alike in age and services, a rate that puts the others on
   the right side of it is enough; with two kinds of failure, the
   difference of their effective ages changes sign between two rates, so
   it is 0 at one between them. (The Exponential can't concentrate.)
2. **The exponential rate, every failure at the longest gap.** With ``m``
   the longest time since a service of any row, ``exp(b m) / b`` bounds
   what any gap adds, and the life's scale can grow with it. A failure at
   ``m`` then contributes ``log r - log scale = log b`` and a constant,
   and an item still running no less than a constant. With every failure
   there the sum rises like ``log b`` as ``b`` grows. The same holds for a
   power rate with ``theta`` held below ``m`` as ``p`` grows.
3. **The power rate, a failure at the longest gap.** With ``theta`` and
   ``p`` both free let ``(m / theta)^p = sqrt(p)`` and ``p`` grow. No gap
   adds more than ``m sqrt(p) / (p + 1)`` to an effective age, which goes
   to 0, and the density of a failure at ``m`` rises by
   ``log(1 + sqrt(p))``: no limit, whatever the other rows. The likelihood
   can still have a peak inside, which is then the estimate, as for a
   distribution with an offset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate._service_data import ServiceData
from surpyval.utils.aliases import canonical_name
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    no_maximum_refusal,
)

if TYPE_CHECKING:
    from surpyval.univariate.service_ageing import ServiceAgeingFitter

#: How clear of a tie two effective ages must be for a proof to use their
#: order, relative to their size.
_CLEAR = 1e-9


def refuse_no_maximum(
    fitter: ServiceAgeingFitter,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
) -> str | None:
    """Raise :class:`NoFiniteMaximumError` where the likelihood is proven
    to have no maximum, and none to report. Where it is proven to have no
    upper limit but may have a peak (fact 3), the refusal to give if the
    search finds none; else ``None``."""
    name = fitter.name
    if d.i_obs.size == 0:
        return None
    since = d.since[d.i_obs]
    at_longest = since >= d.longest
    exact = d.i_left.size == 0 and d.i_int.size == 0
    m = d.longest
    grows = (shape == "exponential" and "b" not in fixed) or (
        shape == "power"
        and "p" not in fixed
        and "theta" in fixed
        and fixed["theta"] < m
    )
    refusal = None
    if canonical_name(fitter.dist) != "Exponential":
        refusal = _one_effective_age(name, d, shape, fixed)
    if refusal is None and grows and exact and at_longest.all():
        what = "b" if shape == "exponential" else "p"
        refusal = no_maximum_refusal(
            name,
            f"every failure came {m:.6g} after a service, the longest time "
            f"since one in the data, so {what} can grow without end: a rate "
            "that shoots up just there explains the data ever better",
            "If failures are only found at a service, they happened between "
            "two of them: give each as an interval (c = 2), x its [lower, "
            f"upper]. Otherwise hold {what} with fixed={{'{what}': ...}}, or "
            "give the fit failures at other times since a service",
            wrong="has no upper limit",
        )
    if refusal is not None:
        if fitted_anyway():
            return None
        raise NoFiniteMaximumError(refusal)
    if shape == "power" and not fixed and at_longest.any():
        return no_maximum_refusal(
            name,
            f"a failure came {m:.6g} after a service, the longest time since "
            "one in the data, so a rate that shoots up just there explains "
            "that failure ever better as p grows, and the search found no "
            "peak short of that",
            "Hold p with fixed={'p': 1} (a rate that rises in a straight "
            "line), or use rate='exponential'",
            wrong="has no upper limit",
        )
    return None


def _cores(
    d: ServiceData, shape: str, fixed: dict[str, float]
) -> list[list[tuple]]:
    """Paths of rates, each in small steps, on which fact 1 is looked
    for."""
    if shape == "exponential":
        if "b" in fixed:
            return [[(fixed["b"],)]]
        most = 20.0 / d.longest
        return [[(b,) for b in np.linspace(-most, most, 161)]]
    kappas = [0.0, *np.geomspace(1e-4, 1e4, 80)]
    powers = [fixed["p"]] if "p" in fixed else np.geomspace(0.25, 8.0, 11)
    if "theta" in fixed:
        ratio = np.log(d.ref / fixed["theta"])
        return [[(float(np.exp(p * ratio)), float(p)) for p in powers]]
    return [[(float(k), float(p)) for k in kappas] for p in powers]


def _one_effective_age(
    name: str, d: ServiceData, shape: str, fixed: dict[str, float]
) -> str | None:
    """Fact 1: the refusal, or ``None``."""
    kinds: dict[tuple, int] = {}
    for i in d.i_obs:
        kinds.setdefault((d.x[i], *d.services[i]), int(i))
        if len(kinds) > 2:
            return None
    alike = list(kinds.values())

    def ages(core: tuple) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(d.ages(shape, core), dtype=float)

    def holds(core: tuple) -> bool:
        """Whether every other row allows a failure at the age that the
        failures have at this rate."""
        v = ages(core)
        at = v[alike[0]]
        if not np.isfinite(v).all():
            return False
        slack = _CLEAR * at
        same = [_kind(d, i) in kinds for i in range(d.x.size)]
        right = all(v[i] < at - slack or same[i] for i in d.i_right)
        left = all(v[i] > at + slack for i in d.i_left)
        inside = all(
            v[i] > at + slack and v[p] < at - slack
            for i, p in zip(d.i_int, d.p_int)
        )
        entered = all(
            v[p] < at - slack
            for i, p in zip(d.i_tl, d.p_tl)
            if d.c[i] != 1 or same[i]
        )
        return right and left and inside and entered

    where = None
    for path in _cores(d, shape, fixed):
        if len(alike) == 1:
            where = next((q for q in path if holds(q)), None)
        else:
            where = _tie(ages, alike, path)
            if where is not None and not holds(where):
                where = None
        if where is not None:
            break
    if where is None:
        return None
    failures = int(np.sum(d.n[d.i_obs]))
    many = "the only failure" if failures == 1 else "every failure"
    return no_maximum_refusal(
        name,
        f"some rate of ageing puts {many} at one effective age, with every "
        "other item on the right side of it, so a life ever more "
        "concentrated there explains the data ever better",
        "Give the fit more failures, at different ages and different times "
        f"since a service (it has {failures})",
        wrong="has no upper limit",
    )


def _kind(d: ServiceData, i: int) -> tuple:
    return (d.x[i], *d.services[i])


def _tie(ages: Any, alike: list[int], path: list[tuple]) -> tuple | None:
    """A rate on the path between two that order the two failures'
    effective ages differently, found by bisection."""

    def ahead(core: tuple) -> float:
        v = ages(core)
        with np.errstate(all="ignore"):
            return float(np.log(v[alike[0]]) - np.log(v[alike[1]]))

    values = [ahead(q) for q in path]
    for a, b, fa, fb in zip(path, path[1:], values, values[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if min(fa, fb) < -_CLEAR and max(fa, fb) > _CLEAR:
            for _ in range(200):
                mid = tuple((p + q) / 2.0 for p, q in zip(a, b))
                if mid in (a, b):
                    break
                fm = ahead(mid)
                if (fm > 0) == (fa > 0):
                    a = mid
                else:
                    b = mid
            return a
    return None
