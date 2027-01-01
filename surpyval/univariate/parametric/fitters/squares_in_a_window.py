r"""The points of a least-squares fit to units seen through windows.

A least-squares fit (``how="MSE"``) goes through the non-parametric estimate of
the chance of failure. Units that came under observation late (``tl``), or that
would not be in the data had they failed after some age (``tr``), say nothing
of the ages outside their windows, and the estimate is then of a chance *given*
a window: with ``a`` the earliest age at which any unit came under observation
and ``b`` the latest end, it estimates

.. math::

    F_w(x) = \frac{F(x) - F(a)}{F(b) - F(a)} ,

(without the denominator where some unit has no end), and that is what the fit
holds against it. Holding ``F`` itself against it takes a late start for a long
life: a Weibull of shape 2 and scale 10 whose units all came under observation
at 8 was put at a scale of 11.6 and a shape of 4.4.

*Ages that nobody was seen at.* If the last unit under observation left at 5
and the next came at 8, nothing is known of the ages between, and no estimate
runs over them. The units then fall into groups, one after the other. Each has
a curve and a window of its own, and the sum of squares is over the points of
them all. A unit without an end is seen until it was last heard of; one with an
end over its whole window, whatever happened to it.

*Points.* An age at which something happened to a unit is one: a failure, the
age at which it was last seen running, an end of a range. The ends of the
windows are not. Without a window they are the ages that a least-squares fit
always took: with failures at known ages and units still running alone one
point for each age, the chance of failure by it, and with ranges, or units
found failed, those of Turnbull's curve, which has the chance just before an
age too. So a window that cuts next to nothing off changes a fit next to
nothing.

*A curve that the data do not settle* (Turnbull's estimate does not exist, or
is one of many) is no curve to fit to, and the fit is refused.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.nonparametric._turnbull_npmle import (
    DOES_NOT_EXIST,
    NOT_UNIQUE,
)
from surpyval.univariate.nonparametric.fleming_harrington import (
    fleming_harrington,
)
from surpyval.univariate.nonparametric.turnbull import turnbull
from surpyval.utils import xcnt_to_xrd
from surpyval.utils.silent_rows import rows_that_tell
from surpyval.utils.warnings import ignoring_warnings

from .chance_in_a_window import chance_by_place
from .spacings_in_a_window import measured

_Array = npt.NDArray[onp.float64]

#: The most steps of Turnbull's estimate. (It takes tens, but for some data
#: with windows that hardly overlap.)
_STEPS = 10_000


class Seen(NamedTuple):
    """The points of a least-squares fit, a row each."""

    x: _Array
    #: The estimated chance of failure by each age, given the window
    p: _Array
    #: The window of each, infinite where it cuts nothing off
    start: _Array
    end: _Array

    @property
    def windowed(self) -> bool:
        """Whether some window cuts something off."""
        return bool(
            onp.any(onp.isfinite(self.start))
            or onp.any(onp.isfinite(self.end))
        )

    def some(self, rows: npt.NDArray) -> "Seen":
        """Those of ``rows`` alone."""
        return Seen(*(v[rows] for v in self))


def seen_points(dist: Any, data: Any, offset: bool = False) -> Seen:
    """The points that a least-squares fit of ``dist`` to ``data`` (a mapping
    with ``x``, ``c``, ``n`` and ``t``) is made to.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (  # noqa: E501
    ...     seen_points,
    ... )
    >>> data = sp.SurpyvalData([4, 6, 9], tl=[1, 5, 2])
    >>> split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    >>> points = seen_points(sp.Weibull, split)
    >>> points.x, points.p.round(3), points.start
    (array([4., 6., 9.]), array([0.393, 0.632, 0.865]), array([1., 1., 1.]))
    """
    x, c, n, t = (data[k] for k in "xcnt")
    if onp.any(onp.isfinite(onp.asarray(t, dtype=float))):
        seen = measured(dist, data, offset)
        x, c, n, t = rows_that_tell(
            dist, (seen.x, seen.c, seen.n, seen.t), offset
        )
    t = onp.asarray(t, dtype=float)
    x = _one_age(onp.asarray(x, dtype=float), t)
    if not onp.any(onp.isfinite(t)):
        ages, chance = curve(x, c, n, t)
        none = onp.full(ages.size, onp.inf)
        return Seen(ages, chance, -none, none)
    found = []
    for group in _groups(x, c, t):
        ages, chance = curve(
            x[group], c[group], n[group], t[group], windowed=True
        )
        start = onp.full(ages.size, onp.min(t[group, 0]))
        end = onp.full(ages.size, onp.max(t[group, 1]))
        found.append(Seen(ages, chance, start, end))
    return Seen(*(onp.concatenate(parts) for parts in zip(*found)))


def _one_age(x: _Array, t: _Array) -> _Array:
    """The ages ``x`` with those that are the same but for their last digits
    (0.3 and 0.1 + 0.2) the same, where each stays inside its window and no
    range becomes a point. Only where there are windows: without, the ages are
    those that the other measures take."""
    each = onp.unique(x[onp.isfinite(x)])
    digits = 4.0 * onp.finfo(float).eps * onp.abs(each[1:])
    new = onp.append(True, onp.diff(each) > digits)[: each.size]
    if onp.all(new) or not onp.any(onp.isfinite(t)):
        return x
    first = each[new][onp.cumsum(new) - 1]
    at = onp.minimum(onp.searchsorted(each, x), each.size - 1)
    start, end = (v if x.ndim == 1 else v[:, None] for v in t.T)
    inside = onp.isfinite(x) & (first[at] > start) & (first[at] < end)
    out = onp.where(inside, first[at], x)
    if x.ndim == 2:
        point = (out[:, 0] == out[:, 1]) & (x[:, 0] != x[:, 1])
        out = onp.where(point[:, None], x, out)
    return out


def _groups(
    x: npt.NDArray, c: npt.NDArray, t: _Array
) -> "list[npt.NDArray[onp.intp]]":
    """The rows in groups between which no unit was under observation, from the
    earliest."""
    last = x if x.ndim == 1 else onp.where(c == 1, x[:, 0], x[:, -1])
    ended = onp.isfinite(t[:, 1])
    until = onp.where(ended, t[:, 1], last)
    order = onp.argsort(t[:, 0], kind="stable")
    groups: list = []
    reached, closed = -onp.inf, True
    for i in order:
        start = t[i, 0]
        # (one that came as another was last seen goes on from there; the end
        # of a window is the end of what it says)
        on = start < reached or (start == reached and not closed)
        if groups and on:
            groups[-1].append(i)
        else:
            groups.append([i])
            reached, closed = -onp.inf, True
        if until[i] > reached:
            reached, closed = until[i], bool(ended[i])
        elif until[i] == reached:
            closed = closed and bool(ended[i])
    return [onp.sort(onp.array(group)) for group in groups]


def curve(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
    windowed: bool = False,
) -> "tuple[_Array, _Array]":
    """The ages, and the estimated chance of failure by each."""
    ranges = (-1 in c) or (2 in c)
    if not (ranges or windowed and onp.any(onp.isfinite(t[:, 1]))):
        ages, r, d = xcnt_to_xrd(x, c, n, t)
        chance = 1 - fleming_harrington(r, d)
        some = onp.isfinite(ages)
        return ages[some], chance[some]
    estimator = "Fleming-Harrington"
    if not windowed:
        out = turnbull(x, c, n, t, estimator=estimator)
        some = onp.isfinite(out["x"])
        return out["x"][some], 1 - out["R"][some]
    if not ranges:
        estimator = "Kaplan-Meier"
    with ignoring_warnings():
        out = turnbull(x, c, n, t, estimator=estimator, max_iter=_STEPS)
    if not out["converged"] or out["npmle"] in (DOES_NOT_EXIST, NOT_UNIQUE):
        raise ValueError(
            "These data do not settle the curve that a least-squares fit "
            "(how='MSE') is made to: the windows (tl, tr) of the units do not "
            "say how the chance of failure in one part of the ages compares "
            f"with another (Turnbull's estimate {_FAULT[out['npmle']]}). Use "
            "how='MLE' or how='MPS', which need no such curve"
        )
    # (the ends of the windows are ages of the curve as well)
    some = onp.isfinite(out["x"]) & onp.isin(out["x"], onp.ravel(x))
    ages, left = out["x"][some], onp.clip(out["R"][some], 0.0, 1.0)
    if ranges:
        return ages, 1 - left
    # Turnbull's curve has each age twice: just before it and at it. The share
    # of those left that fail at an age makes the failures there a part of a
    # number at risk, which has the units too that no one saw. The curve of
    # Fleming and Harrington goes by these two
    last = onp.append(ages[1:] > ages[:-1], True)
    ages, left = ages[last], left[last]
    d = onp.zeros(ages.size)
    onp.add.at(d, onp.searchsorted(ages, x[c == 0]), n[c == 0])
    before = onp.append(1.0, left[:-1])
    fail = (d > 0) & (before > left)
    share = onp.where(fail, before - left, 1.0) / onp.where(fail, before, 1.0)
    d = onp.where(fail, d, 0.0)
    return ages, 1 - fleming_harrington(onp.where(fail, d / share, 1.0), d)


class _Fault(dict):
    """Why Turnbull's estimate is no curve to fit to."""

    def __missing__(self, key: str) -> str:
        return f"did not settle in {_STEPS} steps"


_FAULT = _Fault(
    {
        DOES_NOT_EXIST: "does not exist",
        NOT_UNIQUE: "is one of many that are as likely",
    }
)


def chance(dist: Any, seen: Seen, params: Any, gamma: Any = 0.0) -> Any:
    """The chance of failure of ``dist`` at ``params``, with an offset
    ``gamma``, by each of the ages given its window.

    It is worked out from the cumulative hazard, so that a window far out in
    the tail keeps its digits; for a law of a place and a spread, such as a
    Weibull or a Normal, in a way that keeps them everywhere
    (``chance_in_a_window``).

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (  # noqa: E501
    ...     Seen,
    ...     chance,
    ... )
    >>> one = [[4.0], [0.5], [2.0], [6.0]]
    >>> seen = Seen(*(sp.np.array(v) for v in one))
    >>> F = sp.Weibull.ff([2, 4, 6], 5, 2)
    >>> chance(sp.Weibull, seen, (5, 2)).round(6) == (
    ...     (F[1] - F[0]) / (F[2] - F[0])
    ... ).round(6)
    array([ True])
    """
    exact = chance_by_place(dist, seen.x, seen.start, seen.end, params, gamma)
    if exact is not None:
        return exact
    low = dist.support[0]

    def hazard(ages: _Array, some: npt.NDArray) -> Any:
        # (0 where no window starts, and at and below the offset)
        at = onp.where(some, ages, seen.x) - gamma
        if not (onp.isnan(low) or onp.isinf(low)):
            inside = np.asarray(_value(at) > low)
            at = np.where(inside, at, onp.max(_value(at)))
            some = some & inside
        return np.where(some, dist.Hf(at, *params), 0.0)

    entry = hazard(seen.start, onp.isfinite(seen.start))
    # (a law so far before a window that none of it is left there fails at
    # once in it; and one so far after it that none of it is there yet, not
    # before its end)
    left = onp.isfinite(onp.asarray(_value(entry), dtype=float))
    entry = np.where(left, entry, 0.0)
    ended = onp.isfinite(seen.end)
    top = -np.expm1(entry - hazard(seen.x, onp.ones(seen.x.size, dtype=bool)))
    if onp.any(ended):
        whole = -np.expm1(entry - hazard(seen.end, ended))
        some = ended & (onp.asarray(_value(whole), dtype=float) > 0)
        top = top / np.where(some, whole, 1.0)
    return np.where(left, top, 1.0)


def chance_of_many(
    dist: Any, seen: Seen, params: _Array, offset: int = 0
) -> _Array:
    """:func:`chance` for each row of ``params``, the offset first where there
    is one."""
    gamma = params[:, :1] if offset else 0.0
    own = tuple(params[:, offset:].T[:, :, None])
    return onp.asarray(chance(dist, seen, own, gamma), dtype=float)


def windowed_fun(
    params: npt.NDArray,
    dist: Any,
    seen: Seen,
    inv_trans: Any,
    const: Any,
    offset: bool,
) -> Any:
    """The sum of squares that a fit to points in windows makes small."""
    params = inv_trans(const(params))
    if offset:
        own = chance(dist, seen, params[1:], params[0])
    else:
        own = chance(dist, seen, params)
    return np.sum((own - seen.p) ** 2)


def _value(at: Any) -> Any:
    from autograd.tracer import getval

    return getval(at)
