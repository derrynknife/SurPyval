r"""Proof that a ``ChangePoint`` fit of ``GoelOkumoto`` or ``CoxLewis`` is the
most likely there is, at every time of the change that is allowed and for
every other parameter.

One system is watched from ``s`` to ``T``, with ``n_1`` failures up to the
change at ``tau`` and ``n_2`` after it, ``n`` in all. The rate falls by ``b``
in every unit of time before the change and by ``c = b ratio`` after it. The
events expected are ``a exp(-b s) (1 - exp(-v))``, with ``v = b (tau - s) + c
(T - tau)``. With ``a`` at its best the log-likelihood is, but for ``n log(n) -
n``,

.. math::
    n_1 \log b + n_2 \log c - b A_1 - c A_2 - n \log(1 - e^{-v}),

``A_1 = \sum (\min(x_i, \tau) - s)`` and ``A_2 = \sum (x_i - \tau)`` over the
late failures.

**The best time of a stretch is at an end.** Between two failures ``n_1`` and
``n_2`` stay as they are, ``A_1``, ``A_2`` and ``v`` are linear in ``tau``, and
``-log(1 - exp(-v))`` is convex in ``v``. So for each ``b`` and ``c`` the whole
is convex in ``tau``, and no higher than at one of the two ends. That leaves
two times for each stretch, a finite number.

**One number is left.** Write ``b (tau - s) = v p`` and ``c (T - tau) = v (1 -
p)``, with ``a_1 = A_1 / (tau - s)`` and ``a_2 = A_2 / (T - tau)``. But for a
constant of the stretch's end the log-likelihood is

.. math::
    n_1 \log p + n_2 \log(1 - p) - v (p a_1 + (1 - p) a_2) + n\, w(v),
    \qquad w(v) = -\log \frac{1 - e^{-v}}{v}.

Over ``p`` it is highest where ``n_1 / p - n_2 / (1 - p) = v (a_1 - a_2)``, a
quadratic. That highest value, ``h(v)``, is convex in ``v``: it is the highest
of functions that are linear in ``v``. And ``w`` is concave, as ``(1 -
exp(-v)) / v`` is the integral of ``exp(-v y)`` over ``y`` from 0 to 1, which
is log-convex.

**A cell.** On an interval of ``v``, ``h`` is below its chord and ``w`` below
its tangent at the middle. Their sum is a line, whose higher end is a ceiling.
From ``V = n / min(a_1, a_2)`` on the log-likelihood only falls: the slope of
``h`` is at most ``-min(a_1, a_2)`` and that of ``w`` at most ``1 / v``. At ``v
= 0`` it is that of a constant rate that changes, which no ``GoelOkumoto`` has
(its ``a`` would be infinite), and a ``CoxLewis`` with ``beta = 0`` has.

**A rate that rises**, a ``CoxLewis`` with ``beta > 0``, has the same form with
``n - a_1`` and ``n - a_2`` in place of ``a_1`` and ``a_2``: the events
expected are then ``exp(alpha + beta s) (exp(v) - 1) / beta``, and ``log(exp(v)
- 1) = v + log(1 - exp(-v))``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._shape_cover import _ROUNDING, gap_of

#: The most cells looked at, over all the times.
_CELLS = 400_000


class Times(NamedTuple):
    """The candidate times, and what the likelihood needs at each."""

    tau: NDArray
    #: The failures before and after, and their means (the docstring's ``a_1``
    #: and ``a_2``).
    n1: NDArray
    n2: NDArray
    a1: NDArray
    a2: NDArray
    #: What does not depend on the parameters.
    fixed: NDArray
    #: Whether the rate rises.
    rises: NDArray


def times_of(
    x: NDArray, start: float, end: float, ends: NDArray, rises: bool
) -> Times:
    """The :class:`Times` of the failures ``x`` of a system watched from
    ``start`` to ``end``: at each row of ``ends`` a change just after the
    first failure of a stretch and one just before the next. With ``rises``,
    those of a rate that rises too."""
    x = np.sort(np.asarray(x, dtype=float))
    sums = np.append(0.0, np.cumsum(x - start))
    # Just before a failure it is still a late one
    n1 = np.column_stack(
        [
            np.searchsorted(x, ends[:, 0], "right"),
            np.searchsorted(x, ends[:, 1], "left"),
        ]
    ).ravel()
    tau, n = ends.ravel(), x.size
    n2 = n - n1
    before, after = tau - start, end - tau
    A1 = sums[n1] + n2 * before
    A2 = sums[-1] - sums[n1] - n2 * before
    a1, a2 = A1 / before, A2 / after
    fixed = n * (np.log(n) - 1.0) - n1 * np.log(before) - n2 * np.log(after)
    out = Times(tau, n1, n2, a1, a2, fixed, np.zeros(tau.size, dtype=bool))
    if not rises:
        return out
    up = out._replace(a1=n - a1, a2=n - a2, rises=~out.rises)
    return Times(*(np.concatenate(pair) for pair in zip(out, up)))


def _convex(at: Times, v: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """``h`` and what is fixed at the times ``at``, the best ``p``, and the
    sum of the sizes of the terms."""
    n = at.n1 + at.n2
    d = v * (at.a1 - at.a2)
    root = np.hypot(n - d, 2.0 * np.sqrt(np.maximum(d * at.n2, 0.0)))
    root = np.where(
        d >= 0, root, np.hypot(n + d, 2.0 * np.sqrt(np.abs(d * at.n1)))
    )
    # (the smaller of the two is a sum of numbers of one sign below the line,
    # and the other what it leaves of 1)
    falls = d >= 0
    less = np.where(falls, at.n1, at.n2) * 2.0 / (n + np.abs(d) + root)
    log_less, log_rest = np.log(less), np.log1p(-less)
    p = np.where(falls, less, 1.0 - less)
    q = np.where(falls, 1.0 - less, less)
    terms = (
        at.n1 * np.where(falls, log_less, log_rest),
        at.n2 * np.where(falls, log_rest, log_less),
        -v * p * at.a1,
        -v * q * at.a2,
        at.fixed,
    )
    return (
        np.sum(terms, axis=0),
        p,
        np.sum(np.abs(np.array(terms)), axis=0),
    )


def _concave(n: NDArray, v: NDArray) -> tuple[NDArray, NDArray]:
    """``n w(v)`` and its slope."""
    near = v < 0.2
    u = np.where(near, 1.0, v)
    share = np.where(v > 0, -np.expm1(-v) / np.where(v > 0, v, 1.0), 1.0)
    s = np.where(near, v, 0.0)
    series = 0.5 - s / 12.0 + s**3 / 720.0 - s**5 / 30240.0
    series = series + s**7 / 1209600.0 - s**9 / 47900160.0
    slope = np.where(near, series, 1.0 / u - 1.0 / np.expm1(u))
    return -n * np.log(share), n * slope


def value_at(at: Times, v: NDArray) -> NDArray:
    """The log-likelihood at each time, its ``v`` given and the rest at its
    best."""
    return _convex(at, v)[0] + _concave(at.n1 + at.n2, v)[0]


def cover(
    at: Times,
    value: float,
    margin: float,
    limit: bool,
    start: NDArray | None = None,
) -> tuple[float | None, tuple[int, float] | None]:
    """A ceiling of the log-likelihood at every time and ``v``, at most
    ``value + margin``, and with ``limit`` below ``value`` at ``v = 0``; or a
    time and a ``v`` where it is above ``value + margin``; or neither.
    ``start`` is the least ``v`` to look from at each time (0)."""
    top, seen = -np.inf, 0
    n = at.n1 + at.n2
    last = n / np.minimum(at.a1, at.a2) * (1.0 + 1e-9)
    if not np.all(np.isfinite(last) & (last > 0)):
        return None, None
    # Quarters, halves, ... of the way to ``last``
    share = np.append(0.0, 2.0 ** np.arange(-6.0, 1.0))
    which = np.repeat(np.arange(at.tau.size), share.size - 1)
    begin = np.zeros((last.size, 1)) if start is None else start[:, None]
    end = np.maximum(last[:, None], begin * 2.0)
    a = (begin + (end - begin) * share[:-1]).ravel()
    b = (begin + (end - begin) * share[1:]).ravel()
    while a.size:
        seen += a.size
        if seen > _CELLS:
            return None, None
        here = Times(*(part[which] for part in at))
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        ha, _, size_a = _convex(here, a)
        hb, _, size_b = _convex(here, b)
        w, slope = _concave(here.n1 + here.n2, mid)
        middle = _convex(here, mid)[0] + w
        best = int(np.argmax(middle))
        if middle[best] > value + margin:
            return None, (int(which[best]), float(mid[best]))
        ceiling = np.maximum(ha - slope * half, hb + slope * half) + w
        size = size_a + size_b + np.abs(w) + np.abs(slope) * half
        ceiling = ceiling + _ROUNDING * size
        allowed = np.full(a.size, value + margin)
        if limit:
            allowed[a == 0] = value - _ROUNDING * (1.0 + abs(value))
        done = ceiling <= allowed
        top = max(top, float(np.max(ceiling[done], initial=-np.inf)))
        which, a, b, mid = (v[~done] for v in (which, a, b, mid))
        if np.any((mid <= a) | (mid >= b)):
            return None, None
        which = np.append(which, which)
        a, b = np.append(a, mid), np.append(mid, b)
    return top, None


def no_best_change(
    base: Any, data: Any, ends: NDArray | None = None, tau: float | None = None
) -> bool:
    """Whether it is proven that no change in ``base`` is as likely as a
    constant rate that changes, its limit at ``v = 0``, at the best of the
    times (as :func:`prove_change` takes them).

    From 0 to some ``v`` the slope of ``h`` is at most that at its far end, as
    it is convex, and that of ``n w`` at most ``n / 2``. Where their sum is
    below 0 the likelihood falls there; elsewhere the cover does."""
    from ._rising_change_proof import no_best_rising_change

    if no_best_rising_change(base, data, ends, tau):
        return True
    problem = _problem(base, data, ends, tau)
    if problem is None or not problem[1]:
        return False
    at = problem[0]
    n = at.n1 + at.n2
    with np.errstate(all="ignore"):
        value = float(np.max(value_at(at, np.zeros(at.tau.size))))
        start = np.zeros(at.tau.size)
        for k in range(30, -1, -1):
            v = np.full(at.tau.size, 2.0 ** (4 - k))
            _, p, _ = _convex(at, v)
            slope = 0.5 * n - (p * at.a1 + (1.0 - p) * at.a2)
            start = np.where(slope < -1e-11 * n, v, start)
        slack = 2.0 * _ROUNDING * (1.0 + abs(value))
        found = cover(at, value, -slack, False, start)
    return found[0] is not None


def _problem(base: Any, data: Any, ends: NDArray | None, tau: Any) -> Any:
    """The :class:`Times`, and whether ``v = 0`` is a limit; ``None`` for a
    model or data that are not judged."""
    from ._change_point_region import _kind

    kind = _kind(base)
    ours = type(base).__module__.startswith("surpyval.recurrent.parametric.")
    if not ours or kind not in ("GoelOkumoto", "CoxLewis"):
        return None
    from ._shape_cover import watch_of

    watch = watch_of(data.split_for_nhpp_likelihood())
    if watch is None or watch.counts.size or watch.start.size != 1:
        return None
    if watch.times[0] != 1:
        return None
    x = watch.x * watch.last
    start = float(watch.start[0] * watch.last)
    end = float(watch.end[0] * watch.last)
    if ends is None:
        ends = np.array([[tau, tau]], dtype=float)
    if not (np.all(ends > start) and np.all(ends < end)):
        return None
    at = times_of(x, start, end, ends, kind == "CoxLewis")
    if ends.shape[0] == 1 and tau is not None:
        # (one time, which counts before)
        at = Times(*(part[::2] for part in at))
    if np.any(at.n1 < 1) or np.any(at.n2 < 1):
        return None
    return at, kind == "GoelOkumoto", start, end, kind


def _at_the_fit(
    at: Times, start: float, end: float, kind: str, tau: float, params: Any
) -> float:
    """The log-likelihood by :func:`value_at` at a change's ``tau`` and the
    ``v`` of its parameters, the others at their best; ``nan`` where ``tau``
    is none of the times."""
    _, b, ratio = (float(v) for v in params)
    rises = kind == "CoxLewis" and b > 0
    v = abs(b) * ((tau - start) + ratio * (end - tau))
    k = np.flatnonzero((at.tau == tau) & (at.rises == rises))
    if not k.size:
        return float("nan")
    here = Times(*(part[k] for part in at))
    return float(np.max(value_at(here, np.full(k.size, v))))


def prove_change(
    base: Any,
    data: Any,
    log_likelihood: float,
    ends: NDArray | None = None,
    tau: float | None = None,
    fit: tuple[float, Any] | None = None,
) -> tuple[float | None, tuple[float, NDArray] | None] | None:
    """The most that the log-likelihood of any change in the model ``base`` on
    ``data`` can be above ``log_likelihood``, at the times ``ends`` (each row
    the two ends of a stretch between failures) or at ``tau`` alone; or a time
    and the parameters (with ``ratio``) of one that is more likely by over
    1e-6. ``(None, None)`` where neither was shown, and ``None`` for a model
    or data that are not judged here. ``fit`` is the time and the parameters
    that have ``log_likelihood``: where the likelihood as it is worked out
    here is less there, the two are not of the same data, and nothing is
    proven.

    Examples
    --------
    >>> from surpyval.recurrent import ChangePoint, CoxLewis
    >>> from surpyval.recurrent.parametric._change_point_proof import (
    ...     prove_change,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [2, 5, 9, 12, 13, 15, 16, 18], [0] * 7 + [1]
    >>> data = handle_xicn(x, c=c, as_recurrent_data=True)
    >>> model = ChangePoint(CoxLewis, tau=9.0).fit(x, c=c)
    >>> gap, better = prove_change(CoxLewis, data, -model.neg_ll(), tau=9.0)
    >>> 0 <= gap < 1e-6, better is None
    (True, True)
    """
    from ._rising_change_proof import prove_rising_change

    problem = _problem(base, data, ends, tau)
    if problem is None:
        # (two models have a proof of their own)
        return prove_rising_change(base, data, log_likelihood, ends, tau, fit)
    at, limit, start, end, kind = problem
    if not np.isfinite(log_likelihood):
        return None, None
    with np.errstate(all="ignore"):
        top, better = cover(at, log_likelihood, PROVEN_WITHIN, limit)
        if top is not None:
            size = float(at.n1[0] + at.n2[0]) + abs(log_likelihood)
            if fit is not None:
                here = _at_the_fit(at, start, end, kind, *fit)
                if not here > log_likelihood - PROVEN_WITHIN:
                    return None, None
            return gap_of(top, log_likelihood, size), None
        if better is None:
            return None, None
        k, v = better
        one = Times(*(part[k : k + 1] for part in at))
        p = float(_convex(one, np.array([v]))[1][0])
    when, n = float(at.tau[k]), float(one.n1[0] + one.n2[0])
    b = v * p / (when - start)
    ratio = v * (1.0 - p) / (end - when) / b
    if at.rises[k]:
        scale = np.log(n * b / np.expm1(v)) - b * start
        return None, (when, np.array([scale, b, ratio]))
    a = -n / np.expm1(-v) * np.exp(b * start)
    if kind == "CoxLewis":
        return None, (when, np.array([np.log(a * b), -b, ratio]))
    return None, (when, np.array([a, b, ratio]))
