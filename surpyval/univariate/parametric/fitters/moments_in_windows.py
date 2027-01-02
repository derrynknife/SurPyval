r"""The fit by moments (``how="MOM"``) to units seen through windows.

A unit that came under observation at an age ``a`` (``tl``), or that would not
be in the data had it failed after an age ``b`` (``tr``), has an age whose mean
is that of the law *given* the window, :math:`E[X | a < X \le b]`. So the fit
by moments asks for a member with

.. math::

    \sum_i x_i^k = \sum_i E[X^k | a_i < X \le b_i] , \qquad k = 1, 2, \dots

with as many equations as there are free parameters. Without windows these are
the equations of a sample's moments.

*The Weibull* is worked out here and not searched for (Theorems 37 to 39 of
``docs/proofs/other_measures.rst``). At each shape one scale gives the mean.
With that scale the mean square falls as the shape rises, if the windows can be
put in an order in which their starts and their ends both rise. So there is one
answer at most, and halving finds it. As the shape falls the law given the
window tends to a power of the age, whose mean square is a plain number, and
there is an answer exactly if that of the ages is below it. Where a window lies
inside another there can be more answers than one.

With ``H = c x^beta`` and the ages in units of their mean, the integrals are
over the hazard ``s`` since the start of the window, whose density is
``exp(-s)``, or at shapes of 1 and more over the chance ``u`` of failure since
then, ``s = -log(1 - u (1 - exp(-D)))``, with ``D`` the hazard to the end. The
nodes crowd at both ends (a tanh-sinh rule), so no digits are lost in a narrow
window, a far one, or one without an end. At small shapes the ``k``-th moment
is made up around a hazard of ``k / beta``, and the weights are kept as logs,
as the age there can be past the largest number.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import optimize

from .concave import family_of

_Array = npt.NDArray[np.float64]

# -- the nodes ----------------------------------------------------------------


def _rule(step: float = 0.07, last: float = 4.2) -> "tuple[_Array, ...]":
    """The nodes ``u`` on (0, 1), ``1 - u``, and the weights."""
    s = np.arange(-round(last / step), round(last / step) + 1) * step
    far = np.pi * np.sinh(s)
    up, down = 1.0 / (1.0 + np.exp(-far)), 1.0 / (1.0 + np.exp(far))
    weight = np.cosh(s) * up * down
    return up, down, weight / weight.sum()


_U, _Q, _W = _rule()
#: For shapes below 0.1, and below 1
_FINER = _rule(0.02), _rule(0.04)


class Windows(NamedTuple):
    """The different windows, with the share of the units in each, in units of
    the mean of the ages."""

    start: _Array
    end: _Array
    share: _Array
    #: The mean of the squared distances of the ages to their mean
    spread: float
    #: The mean of the ages
    unit: float
    #: Whether they have an order in which starts and ends both rise
    ordered: bool
    #: Whether every age is the last one or the end of its window
    gathered: bool


def windows_of(x: Any, n: Any, t: Any) -> "Windows | None":
    """The windows of the ages ``x``, which ``n`` units each had; ``None``
    where none of them cuts any age above 0 off."""
    x, n, t = (np.asarray(v, dtype=float) for v in (x, n, t))
    start, end = np.maximum(t[:, 0], 0.0), t[:, 1]
    if not (np.any(start > 0) or np.any(end < np.inf)):
        return None
    # (a sum of many rounded shares is not 1, and a mean at the limit is told
    # from one short of it by the last digits)
    units = math.fsum(n)
    # (by a power of 2 to about 1, as their sum can be past the largest number)
    power = math.frexp(np.max(x))[1]
    unit = math.ldexp(math.fsum(n * np.ldexp(x, -power)) / units, power)
    pairs, which = np.unique(
        np.column_stack([start, end]), axis=0, return_inverse=True
    )
    held = np.bincount(which.ravel(), weights=n)
    return Windows(
        pairs[:, 0] / unit,
        pairs[:, 1] / unit,
        held / math.fsum(held),
        math.fsum(n * ((x - unit) / unit) ** 2) / units,
        unit,
        bool(np.all(pairs[1:, 1] >= pairs[:-1, 1])),
        bool(np.all((x == x.max()) | (x == end))),
    )


# -- the laws given the windows -----------------------------------------------


def _logs(seen: Windows) -> "tuple[_Array, _Array, _Array]":
    with np.errstate(divide="ignore"):
        low, high = np.log(seen.start), np.log(seen.end)
    return low[:, None], high[:, None], (high - low)[:, None]


class _Inside(NamedTuple):
    """Of the Weibull ``H = exp(eta) x^beta`` inside the windows: a row for
    each and a column for each node."""

    #: The log of the age, and the hazard to the start and since then
    logs: _Array
    before: _Array
    since: _Array
    weight: _Array
    log_weight: _Array

    def off(self, power: int) -> _Array:
        """The distance of the age to 1, or its square, with the weights."""
        with np.errstate(all="ignore"):
            near = np.expm1(self.logs) ** power * self.weight
            # (the age alone can be past the largest number)
            far = np.exp(power * self.logs + self.log_weight)
        return np.where(self.logs < 40.0, near, far)

    def mean(self, values: _Array) -> _Array:
        return (values * self.weight).sum(axis=1)


def _since(whole: _Array, beta: float) -> "tuple[_Array, _Array]":
    """The hazards at the nodes, in windows with the hazards ``whole``, and
    the logs of the weights."""
    if beta >= 1:
        lost = -np.expm1(-whole)
        since = np.where(
            _U * lost < 0.5,
            -np.log1p(-_U * lost),
            -np.log(_Q + _U * np.exp(-whole)),
        )
        return since, np.broadcast_to(np.log(_W), since.shape)
    up, _, weight = _FINER[int(beta >= 0.1)]
    # (the mean square is made up around ``2 / beta``, with a spread of the
    # root of that)
    most = 2.0 / beta
    last = np.minimum(whole, most + 12.0 * np.sqrt(most) + 60.0)
    since = last * up
    log_weight = np.log(weight) - since
    return since, log_weight - np.log(
        np.exp(log_weight).sum(axis=1, keepdims=True)
    )


def _inside(seen: Windows, beta: float, eta: float) -> _Inside:
    """The Weibull ``H = exp(eta) x^beta`` inside the windows."""
    low, high, width = _logs(seen)
    with np.errstate(all="ignore"):
        at_start = np.exp(eta + beta * low)
        grown = np.expm1(beta * width)
        whole = np.where(
            np.isinf(high) | np.isinf(at_start),
            np.inf,
            np.where(
                beta * width < 1.0,
                at_start * grown,
                np.exp(eta + beta * high) - at_start,
            ),
        )
        # (``whole`` can be 0: the law is then a power of the age)
        since, log_weight = _since(whole, beta)
        up = _U if beta >= 1 else _FINER[int(beta >= 0.1)][0]
        part = np.where(whole > 1e-290, since / whole, up)
        by_end = np.where(
            beta * width < 1.0,
            low + np.log1p(part * grown) / beta,
            high + np.log(part + (1.0 - part) * np.exp(-beta * width)) / beta,
        )
        by_hazard = np.where(
            since < at_start,
            low + np.log1p(since / at_start) / beta,
            (np.log(at_start + since) - eta) / beta,
        )
        logs = np.where(whole < 1.0, by_end, by_hazard)
    return _Inside(logs, at_start, since, np.exp(log_weight), log_weight)


class _Held(NamedTuple):
    """The member of one shape that has the mean of the ages."""

    eta: float
    #: The mean squared distance to the mean of the ages, and the slope of its
    #: log by the log of the shape
    spread: float
    slope: float


def _power_mean(seen: Windows, k: float) -> float:
    """The mean under the law whose density goes as ``x^(k - 1)``."""
    return float(seen.share @ (1.0 + _power(seen, k)[0]))


def _power_nodes(seen: Windows, k: float) -> "tuple[_Array, _Array]":
    """The logs of the ages at nodes of the law whose density goes as
    ``x^(k - 1)``, a row for each window, and the weights of the nodes."""
    low, high, width = _logs(seen)
    with np.errstate(all="ignore"):
        # (the density goes as ``exp(k y)`` of the log ``y``, and is highest
        # at one of the ends)
        up, down, weight = _FINER[0]
        near, other = (down, up) if k > 0 else (up, down)
        fall = abs(k) * width
        depth = np.where(
            fall < 0.5,
            -np.log1p(near * np.expm1(-fall)) / abs(k) if k else near * width,
            -np.log(other + near * np.exp(-fall)) / (abs(k) or 1.0),
        )
        logs = high - depth if k > 0 else low + depth
    return logs, weight


def _power(seen: Windows, k: float) -> "tuple[_Array, _Array]":
    """For each window the mean distance to 1, and the mean squared one, of
    the law whose density goes as ``x^(k - 1)``, in units of the mean of the
    ages. From 0 on all of its mass is at 0 if ``k`` is 0 or less."""
    low, _, _ = _logs(seen)
    logs, weight = _power_nodes(seen, k)
    with np.errstate(all="ignore"):
        off = np.where(np.isneginf(low) & (k <= 0), -1.0, np.expm1(logs))
        mean, square = off @ weight, off**2 @ weight
        # Windows without an end, by hand: the mean is ``a k / (k + 1)``, and
        # the spread about it that of a power law (so nothing cancels where
        # the start is close to the mean of the ages)
        a, b = seen.start, seen.end
        endless = np.isinf(b) & (a > 0)
        one = (a - 1.0) - a / (k + 1.0) if k < -1 else np.full(a.size, np.inf)
        two = np.full(a.size, np.inf)
        if k < -2:
            two = (a / (k + 1.0)) ** 2 * (k / (k + 2.0)) + one**2
        mean = np.where(endless, one, mean)
        square = np.where(endless, two, square)
        if k > 0:
            # ... and those from 0 on, as with a ``k`` next to 0 the mass is
            # closer to 0 than the nodes go
            whole = (a == 0) & np.isfinite(b)
            if k < 1:
                one, two = b * (k / (k + 1.0)), b * (b * (k / (k + 2.0)))
                one, two = one - 1.0, two - 2.0 * one + 1.0
            else:
                # (as above: the end can be close to the ages)
                one = (b - 1.0) - b / (k + 1.0)
                two = (b / (k + 1.0)) ** 2 * (k / (k + 2.0)) + one**2
            mean = np.where(whole, one, mean)
            square = np.where(whole, two, square)
    return mean, square


def _at_shape(seen: Windows, beta: float, eta: float) -> "_Held | None":
    """The scale with which the mean is that of the ages, and what follows;
    ``None`` if no scale has it: the mean is lower with each."""
    if np.all(np.isfinite(seen.end)) and _power_mean(seen, beta) <= 1.0:
        return None
    low, high, step = float("-inf"), float("inf"), 1.0
    for _ in range(300):
        at = _inside(seen, beta, eta)
        with np.errstate(all="ignore"):
            off = at.off(1)
            own = off.sum(axis=1)
            gap = seen.share @ own
            slow = (off - own[:, None] * at.weight) * at.since
            fall = seen.share @ slow.sum(axis=1)
            # (on the log of the mean, which is close to a line where the mean
            # is far too large)
            move = float((1.0 + gap) * np.log1p(gap) / fall)
        if gap > 0 or np.isnan(gap):
            low = eta
        else:
            high = eta
        if not (fall > 0 and np.isfinite(move)):
            move = np.nan
        if abs(gap) <= 1e-15 or abs(move) <= 1e-15 * (1.0 + abs(eta)):
            break
        to = eta + move
        if not low < to < high or not abs(move) <= 4.0 * step:
            if np.isfinite(low) and np.isfinite(high):
                to = 0.5 * (low + high)
            else:
                step *= 2.0
                to = low + step if np.isposinf(high) else high - step
        if to in (low, high, eta):
            break
        eta = to
    logs, before, since = at.logs, at.before, at.since
    with np.errstate(all="ignore"):
        two = at.off(2)
        spread = seen.share @ two.sum(axis=1)
        # the slope of the log density by the shape is ``y (1 - H)`` at the
        # log ``y`` of the age, but for a number that is the same for all ages
        # in a window; where ``H`` is large at its start, without that
        first = np.log(seen.start)[:, None]
        past = np.where(before > 1.0, logs - first, logs)
        lost = np.where(
            before > 1.0,
            past * (1.0 - since) - before * past - first * since,
            logs * (1.0 - before - since),
        )
        bent = np.where(np.isinf(before), (1.0 / beta + first) * -since, lost)
        bent = bent - at.mean(bent)[:, None]
        slow = since - at.mean(since)[:, None]
        mean_by = seen.share @ (off * bent).sum(axis=1)
        slope = seen.share @ (two * bent).sum(axis=1)
        slope -= seen.share @ (two * slow).sum(axis=1) * mean_by / fall
        slope *= beta / spread
    return _Held(eta, float(spread), float(slope))


# -- when there is an answer --------------------------------------------------


def _near(seen: Windows) -> float:
    """How near a limit the spread can be and still be told from it, as a
    share of it. Where the ages are close together next to their mean (times
    since 1970, say) their spread has as many digits less."""
    return float(1e-9 + 4e-15 / np.sqrt(seen.spread))


class Widest(NamedTuple):
    """The law that the Weibulls with the mean of the ages tend to as their
    shape falls: a power ``x^(k - 1)`` of the age, or ``None`` if their spread
    has no bound. ``inf`` where the ages are so close to the ends of their
    windows that the power was not found."""

    power: "float | None"
    spread: float


def widest(seen: Windows) -> Widest:
    """The spread that the Weibulls with the mean of the ages tend to as the
    shape falls (Theorem 38)."""
    if seen.share @ seen.start >= 1.0:
        # (every law in the windows has a mean above that of the starts)
        return Widest(-np.inf, 0.0)
    endless = np.isinf(seen.end)
    from_zero = seen.start == 0
    top = np.inf
    if np.any(endless & ~from_zero):
        top = -1.0
    elif np.any(endless):
        top = -np.exp(-1.0)
        if _power_mean(seen, top) <= 1.0:
            return Widest(None, np.inf)

    def off(k: float) -> float:
        return _power_mean(seen, k) - 1.0

    low = min(top, 0.0) - 1.0
    step = 1.0
    while off(low) > 0:
        step *= 2.0
        low -= step
    if np.isinf(top):
        high, step = 1.0, 1.0
        while off(high) < 0:
            step *= 2.0
            high += step
            if step > 1e12:
                return Widest(np.inf, 0.0)
    else:
        high, step = top, 1.0
        if top == -1.0:
            # (the mean grows without bound towards it)
            while off(top - step) < 0:
                step *= 0.5
            high = top - step
    # (next to 0 too ``k`` is wanted to its last digits)
    k = float(
        optimize.brentq(off, low, high, xtol=1e-300, rtol=1e-14, maxiter=3000)
    )
    if np.any(endless & from_zero) and k > -2.0 * np.exp(-1.0):
        return Widest(k, np.inf)
    return Widest(k, float(seen.share @ _power(seen, k)[1]))


class Settled(NamedTuple):
    """What is known of the members that have the moments of the ages."""

    #: Whether there is one
    exists: "bool | None"
    why: str
    #: Whether there is one at most
    one: bool


_TOO_WIDE = (
    "the ages are spread wider inside their windows than those of any Weibull "
    "with their mean, whose spread is widest as its shape falls"
)
_GATHERED = (
    "every unit failed at one age, or at the end of its window before that, "
    "and every Weibull is spread wider"
)


_AT_THE_ENDS = (
    "every unit failed at the end of its window but for the last digits of "
    "the ages"
)


def weibull_settled(seen: Windows) -> Settled:
    """Whether some Weibull has the mean and the mean square of the ages, each
    given its window (Theorems 37 and 38).

    Examples
    --------
    Two units that came under observation at 5 and failed at 6 and 40: the
    mean is above 10, twice the age at entry, and there is always an answer.
    With nine failures at 5.1 and one at 30 it is below, and their spread is
    above that of any Weibull.

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     weibull_settled, windows_of,
    ... )
    >>> late = np.array([[5.0, np.inf]] * 2)
    >>> weibull_settled(windows_of([6, 40], [1, 1], late)).exists
    True
    >>> weibull_settled(windows_of([5.1, 30], [9, 1], late)).exists
    False
    """
    if seen.gathered:
        return Settled(False, _GATHERED, seen.ordered)
    power, most = widest(seen)
    if power is not None and np.isinf(power):
        return Settled(None, _AT_THE_ENDS, seen.ordered)
    near = _near(seen)
    if seen.spread < most * (1.0 - near):
        why = "some Weibull has the mean and the spread of the ages"
        return Settled(True, why, seen.ordered)
    if seen.spread > most * (1.0 + near) and seen.ordered:
        return Settled(False, _TOO_WIDE, True)
    if seen.spread <= most * (1.0 + near):
        return Settled(None, "the spread is at the limit", seen.ordered)
    why = (
        "the ages are spread wider than the limit that the Weibulls with "
        "their mean tend to as the shape falls, and as one window lies inside "
        "another there can be a Weibull that is wider still"
    )
    return Settled(None, why, False)


def one_is_wider(seen: Windows, beta: float) -> bool:
    """Whether some Weibull near the shape ``beta`` has the mean of the ages
    and a spread above theirs: then some Weibull has both, as those of a large
    shape have a smaller one (Theorem 38, part 1).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     one_is_wider, windows_of,
    ... )
    >>> late = np.array([[5.0, np.inf]] * 2)
    >>> seen = windows_of([6, 40], [1, 1], late)
    >>> one_is_wider(seen, 0.1), one_is_wider(seen, 5.0)
    (True, False)
    """
    if seen.gathered:
        return False
    near = _near(seen)
    for by in (0.99, 1.01):
        held = _at_shape(seen, by * beta, 0.0)
        if held is not None and held.spread > seen.spread * (1.0 + near):
            return True
    return False


# -- the answer ---------------------------------------------------------------


class Solved(NamedTuple):
    alpha: float
    beta: float
    #: How far the mean and the spread are from those of the ages, in standard
    #: deviations and as a share, squared and added up
    off: float


def _solved(seen: Windows, held: _Held, beta: float) -> Solved:
    at = _inside(seen, beta, held.eta)
    off = float(seen.share @ at.off(1).sum(axis=1))
    # (less than that is rounding, also where the ages are all but the same)
    off = off if abs(off) > 1e-12 else 0.0
    sd = np.sqrt(seen.spread) if seen.spread > 0 else 1.0
    short = (off / sd) ** 2
    if seen.spread > 0:
        short += (held.spread / seen.spread - 1.0) ** 2
    with np.errstate(over="ignore"):
        alpha = float(seen.unit * np.exp(-held.eta / beta))
    return Solved(alpha, beta, float(short))


def within_reach(one: Solved) -> bool:
    """Whether the scale is a number that the computer can hold to its last
    digit. (Next to the widest law of Theorem 38 it goes to 0.)

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     Solved, within_reach,
    ... )
    >>> [within_reach(Solved(a, 0.007, 0.0)) for a in (0.0, 1e-310, 1e-300)]
    [False, False, True]
    """
    return bool(np.finfo(float).tiny <= one.alpha < np.inf)


def scale_is_settled(seen: Windows, beta: float) -> bool:
    """Whether the ages tell, with digits to spare, if some Weibull of the
    shape ``beta`` has their mean: where every window has an end that is so
    if the power law of this shape has a larger one (Theorem 39), and the two
    means can be equal but for their last digits.

    Examples
    --------
    Three units whose ages add up to what the middles of their windows do:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     scale_is_settled, windows_of,
    ... )
    >>> t = np.array([[0.7, 6.2], [2.2, 4.3], [2.3, 9.0]])
    >>> scale_is_settled(windows_of([5.35, 2.85, 4.15], [1] * 3, t), 1.0)
    False
    >>> scale_is_settled(windows_of([5.25, 2.85, 4.15], [1] * 3, t), 1.0)
    True
    """
    if not np.all(np.isfinite(seen.end)):
        return True
    return abs(_power_mean(seen, beta) - 1.0) > 1e-14


def weibull_of_shape(seen: Windows, beta: float) -> "Solved | None":
    """The Weibull of the shape ``beta`` with the mean of the ages, each given
    its window; ``None`` if there is none. (What it says of the spread is left
    out.)"""
    held = _at_shape(seen, beta, 0.0)
    if held is None:
        return None
    return _solved(seen, held._replace(spread=seen.spread), beta)


#: The shapes looked at: beyond them the numbers give out
_SHAPES = 1e-3, 1e9


def weibull_in_windows(seen: Windows, shape: float = 1.0) -> "Solved | None":
    """A Weibull with the mean and the mean square of the ages, each given its
    window, from a look that starts at ``shape``; ``None`` where there is none
    or it is out of reach.

    The mean square with the mean held is above that of the ages at small
    shapes and below it at large ones. The steps are Newton's, and a range that
    holds an answer is halved where they leave it.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     weibull_in_windows, windows_of,
    ... )
    >>> late = np.array([[2.0, np.inf]] * 4)
    >>> found = weibull_in_windows(windows_of([3, 5, 8, 13], [1] * 4, late))
    >>> round(found.alpha, 4), round(found.beta, 4)
    (7.4555, 1.71)
    """
    low, high = -np.inf, np.inf
    ends = tuple(np.log(_SHAPES))
    at, eta, step = float(np.clip(np.log(shape), *ends)), 0.0, 0.5
    goal = np.log(seen.spread)
    found = None
    for _ in range(200):
        held = _at_shape(seen, np.exp(at), eta)
        over = np.inf
        if held is not None and np.isfinite(held.spread):
            eta = held.eta
            over = np.log(held.spread) - goal
            found = held, float(np.exp(at))
        if over > 0:
            low = at
        else:
            high = at
        move = np.nan
        if np.isfinite(over) and held is not None and held.slope < 0:
            move = -over / held.slope
        if abs(over) <= 1e-15 or abs(move) <= 1e-15:
            break
        to = at + move
        if not low < to < high or not abs(move) <= 4.0 * step:
            if np.isfinite(low) and np.isfinite(high):
                to = 0.5 * (low + high)
            else:
                step *= 2.0
                to = low + step if np.isposinf(high) else high - step
        to = float(np.clip(to, *ends))
        if to in (low, high, at):
            break
        if held is not None:
            # (a law with the same scale has this ``eta``)
            eta = eta * float(np.exp(to - at))
        at = to
    if found is None:
        return None
    held, beta = found
    return _solved(seen, held, beta)


#: Above this shape no mean square was seen to rise with the shape
_FALLS = 0.5


def all_in_windows(seen: Windows, shape: float = 1.0) -> "list[Solved]":
    """Every Weibull found with the mean and the mean square of the ages, each
    given its window, from the lowest shape to the highest.

    With windows that have an order there is one at most (Theorem 37). If one
    lies inside another the mean square can rise with the shape for a while
    before it falls, which was seen only at shapes below 0.5. So the shapes
    below ``_FALLS`` are looked through: at shapes in steps, and at the turning
    points between them, which the slopes show. That none is missed is not
    proven.

    Examples
    --------
    One unit watched from age 0 to 90, and ten from 0.012 to 8.3 (the ages are
    made up): two Weibulls have their moments.

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     Windows, all_in_windows,
    ... )
    >>> seen = Windows(
    ...     np.array([0.0, 0.0122]), np.array([89.15, 8.303]),
    ...     np.array([1.0, 10.0]) / 11, 5.0, 1.0, False, False,
    ... )
    >>> [round(found.beta, 3) for found in all_in_windows(seen)]
    [0.051, 0.316]
    """
    one = weibull_in_windows(seen, shape)
    if seen.ordered:
        return [one] if one is not None and one.off < 1e-9 else []
    looked: "list[tuple[float, _Held]]" = []

    def at(where: float) -> "_Held | None":
        held = _at_shape(seen, float(np.exp(where)), 0.0)
        fine = held is not None and np.isfinite(held.spread + held.slope)
        return held if fine else None

    def slope(where: float) -> float:
        held = at(where)
        return held.slope if held is not None else np.nan

    for where in np.linspace(np.log(0.01), np.log(_FALLS), 25):
        held = at(float(where))
        if held is None:
            continue
        if looked and looked[-1][1].slope * held.slope < 0:
            turn = optimize.brentq(slope, looked[-1][0], where, xtol=1e-9)
            between = at(float(turn))
            if between is not None:
                looked.append((float(turn), between))
        looked.append((float(where), held))
    found = [] if one is None or not one.off < 1e-9 else [one]
    for (low, first), (high, last) in zip(looked, looked[1:]):
        if (first.spread - seen.spread) * (last.spread - seen.spread) < 0:

            def over(where: float) -> float:
                held = at(where)
                return np.nan if held is None else held.spread - seen.spread

            root = float(optimize.brentq(over, low, high, xtol=1e-15))
            held = at(root)
            if held is not None:
                found.append(_solved(seen, held, float(np.exp(root))))
    found.sort(key=lambda each: each.beta)
    return [
        each
        for i, each in enumerate(found)
        if i == 0 or each.beta > found[i - 1].beta * (1 + 1e-9)
    ]


def log_likelihood(x: Any, n: Any, t: Any, alpha: float, beta: float) -> float:
    """That of a Weibull for the ages ``x`` given their windows, less a number
    that is the same for all Weibulls.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     log_likelihood,
    ... )
    >>> late = np.array([[2.0, np.inf]])
    >>> round(log_likelihood([5.0], [1], late, 4.0, 2.0), 4)
    -1.7825
    """
    x, n, t = (np.asarray(v, dtype=float) for v in (x, n, t))
    with np.errstate(all="ignore"):
        logs = np.log(x / alpha)
        start, end = np.maximum(t.T, 0.0) / alpha
        before = start**beta
        rows = np.log(beta / alpha) + (beta - 1.0) * logs
        rows = rows - (np.exp(beta * logs) - before)
        rows = rows - np.log(-np.expm1(before - end**beta))
        value = float(n @ rows)
    return value if np.isfinite(value) else -np.inf


def match_shape(seen: Windows) -> float:
    """The shape to start from: that of the Weibull with the same mean and
    spread without a window."""
    from .direct_moments_and_spacings import weibull_moments

    if not seen.spread > 0:
        return 1.0
    return float(weibull_moments(1.0, seen.spread)[0][1])


def family_in_windows(dist: Any) -> "float | None":
    """The shape of a one-parameter family that this holds for, 0 for the
    Weibull, and ``None`` for another.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.moments_in_windows import (
    ...     family_in_windows,
    ... )
    >>> [family_in_windows(d) for d in (sp.Rayleigh, sp.Weibull, sp.Gamma)]
    [2.0, 0.0, None]
    """
    shapes = {"Exponential_": 1.0, "Rayleigh_": 2.0, "Weibull_": 0.0}
    return shapes.get(family_of(dist))
