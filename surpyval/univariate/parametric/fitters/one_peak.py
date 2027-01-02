"""Proof that a Normal or LogNormal fit is the maximum of its likelihood,
for failures and running units of which some were first watched at a late
age.

With such data the log-likelihood is not known to be concave in any
coordinates, so :mod:`~surpyval.univariate.parametric.fitters.concave` does
not hold for it. But it has at most one point where its slope is zero, and
if it has one, that is its maximum. So it is enough to show that there is
one beside the fit. That a search stopped does not show it: a slope can be
small without being zero anywhere near.

The log-likelihood
------------------
``y`` is the age or its log, ``b`` one over sigma and ``c`` minus mu over
sigma, so that ``z = b y + c``. With ``S`` the normal's survival function, a
failure adds ``log b - z^2 / 2``, a running unit ``log S(z)``, and a unit
first watched at a late age takes away ``log S`` there.

One zero of the slope at most
-----------------------------
For a given ``b`` the log-likelihood is strictly concave in ``c``: the
normal's hazard ``h`` rises, is convex (Sampford 1953) and has a concave
log. So there is one best ``c`` for each ``b``. Let ``p(b)`` be the value
there: its slope is zero where the whole slope is. If its second derivative
is below 0 at each such ``b``, there is one at most, ``p`` rises before it
and falls after it, and it is the maximum.

At such a point take ``z`` as the unit of age, ``v``. With ``g = h - v``,
``t = 1 + (v - a) g`` and ``q = 1 - (v - a)^2 g'``, for a number ``a``, the
second derivative of ``p`` is the sum over the failures of ``-q``, less the
integral over all the time watched of ``h (t^2 - q)``. That the slope is
zero says that the sum over the failures of ``w`` is the integral of ``h w``
for each mix ``w`` of ``g`` and ``1 + v g``. So it is enough to have such a
mix with ``-q <= w <= t^2 - q``, equal at one ``v`` only.

Let ``M = 1 / g``, ``N = M' = M^2 - v M - 1``, ``e = M^2 (1 - N) / (1 + N)``,
``K = M (1 + N)`` and ``x = v + M``, which rises from minus to plus infinity
with ``v``; a dot is a derivative in ``x``. Then ``M N. = N - e``, ``K. = 2 N
- e`` and ``M e. = 2 e (e - N^2) / (1 - N^2)``. Take ``v0`` with ``x0 = a``
(a 0 marks a value there) and the mix that touches ``-q`` at it. With ``tau
= x - x0``, ``w + q = g D`` and ``t^2 - q - w = g (tau^2 / M - D)``, where

    D = K - K0 - (2 N0 - e0) tau - 2 tau (N - N0) + tau^2 N / M,

and it is left to show that ``0 < D < tau^2 / M`` for any other ``v``.

Along the curve ``N / 2 < e < N < 1``, ``e > N^2``, and ``0 < K.. < 2 N.``:
each holds for a large ``v``, and where one of them were an equality the
difference would be falling with ``v``, so it never is.

- *Above.* ``tau^2 / M - D`` is ``tau^2`` times ``(1 - N) / M`` plus the
  integral over ``u`` from 0 to 1 of ``2 N. - (1 - u) K..`` at ``x0 + u
  tau``, both above 0.
- *Below, for v above v0.* ``K`` is convex in ``x``, so ``D >= tau (tau N /
  M - 2 (N - N0))``. That bracket times ``P = M / N`` is ``W(v) - W(v0)`` for
  ``W = v - M + 2 N0 P``, and ``W' = 1 - N + 2 N0 P'`` is above 0: where ``P'
  < 0``, it is more than ``(1 + N) (2 e - N) / N``.
- *Below, for v below v0.* With ``s = x0 - x`` let ``T = P D = s^2 + 2 s M -
  P B``, ``B = K0 - K + e0 s > 0``. It is above 0 just below ``v0``, and were
  it 0 further down, it would be so for a first time, with ``T' >= 0``. But
  ``T' = C - P' B`` with ``C = -2 (s + M) - 2 M N + P (1 + N) (2 N - e +
  e0)``, and where ``T = 0``, ``s >= P (e0 - e)`` and so ``C <= -s (1 - N) <
  0``. That settles ``P' >= 0``. Otherwise ``f = -P'`` is below 1, ``C + B =
  (e0 - e) (P + v) - 2 (1 - e0) (v0 - v)``, and ``-T' >= 2 f (1 - e0) (v0 -
  v) > 0``, as ``P^2 (1 - N)^2 >= f (1 + N)`` is ``2 e >= N`` again.

A zero beside the fit
---------------------
Measure from the fit, ``x`` in standard errors, so that the slope is ``s(x)
= s(0) - x`` plus what the second derivative changes by on the way: at most
``K |x|^2 / 2``, from a bound on the third derivative. Take a circle with a
radius ``r`` of ten times ``|s(0)|``. Where ``K r / 2`` is at most 0.4, the
slope points inwards all round it, by ``r / 2`` or more, and a continuous
slope that does has a zero inside (Brouwer). There the log-likelihood is at
most ``|s(0)|^2 / (2 (1 - K r))`` above the fit's.

The rounding of the slope and of the second derivative, each a sum over the
rows, is bounded from the sizes of their terms and allowed for in full.
Where the ages span less than a thousandth of sigma, all that the data say
of the shape is a difference of nearly equal terms, and nothing is proven."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx

from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    kinds_of_data,
)
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    inverse_root,
    not_below_rounding,
)

#: More than the third derivative of the normal's log survival function
#: ever is, in size: 0.2957, at -1.002.
_BEND = 0.3

#: The rounding allowed for in a sum, as a share of the sizes of its terms.
_ROUNDING = 64.0 * float(np.finfo(float).eps)

#: The least span of the ages, in sigmas, that a proof is tried at.
LEAST_SPAN = 1e-3

#: The most Newton steps from a fit that is not proven where it is.
_STEPS = 5


class _Rows(NamedTuple):
    """The ages (or their logs) less ``centre``, over ``width``, and the
    counts of the failures, the running units and the late starts."""

    failed: npt.NDArray
    n_failed: npt.NDArray
    running: npt.NDArray
    n_running: npt.NDArray
    start: npt.NDArray
    n_start: npt.NDArray
    centre: float
    width: float


def _rows(dist: Any, data: Any) -> "_Rows | None":
    """The rows of ``data`` where the one-peak rule is known to hold for
    ``dist``: at least one failure, none at the age that it was first
    watched at."""
    family = family_of(dist)
    if family not in ("Normal_", "LogNormal_"):
        return None
    kinds = kinds_of_data(data, dist.support)
    if not {"exact"} <= kinds <= {"exact", "right", "entry"}:
        return None
    x, c, tl = (np.asarray(v, dtype=float) for v in (data.x, data.c, data.tl))
    if x.ndim != 1 or np.any((c == 0) & (x <= tl)):
        return None
    # The rows as the likelihood sums them, their counts times their weights
    failed, running, start = data.x_o, data.x_r, data.tl_unique
    if family == "LogNormal_":
        with np.errstate(divide="ignore"):
            failed, running, start = map(np.log, (failed, running, start))
    return _scaled(
        (failed, np.asarray(data.n_o, dtype=float)),
        (running, np.asarray(data.n_r, dtype=float)),
        (start, np.asarray(data.n_t_unique, dtype=float)),
    )


def _scaled(
    failures: tuple[npt.NDArray, npt.NDArray],
    still_running: tuple[npt.NDArray, npt.NDArray],
    late_starts: tuple[npt.NDArray, npt.NDArray],
) -> "_Rows | None":
    """The rows from the ages, or their logs, and the counts of each kind."""
    (failed, n_failed), (running, n_running) = failures, still_running
    start, n_start = late_starts
    late = np.isfinite(start)
    every = np.r_[failed, running, start[late]]
    if not np.all(np.isfinite(every)):
        return None
    low, high = float(every.min()), float(every.max())
    centre, width = low + 0.5 * (high - low), high - low
    if not (width > 0 and np.isfinite(width)):
        return None

    def scaled(v: npt.NDArray) -> npt.NDArray:
        return (v - centre) / width

    return _Rows(
        scaled(failed),
        n_failed,
        scaled(running),
        n_running,
        scaled(start[late]),
        n_start[late],
        centre,
        width,
    )


def _hazard(z: npt.NDArray) -> npt.NDArray:
    """The standard normal's hazard, to its last digits at any ``z``."""
    return np.sqrt(2.0 / np.pi) / erfcx(z / np.sqrt(2.0))


def _short_by(
    rows: _Rows, t: npt.NDArray
) -> "tuple[float | None, npt.NDArray | None]":
    """How far the log-likelihood at ``t``, ``(b, c)`` for the ages as
    ``rows`` has them, can be below its maximum, ``None`` where that is not
    proven; and the Newton step from there."""
    b = float(t[0])
    if not (np.all(np.isfinite(t)) and b >= LEAST_SPAN):
        return None, None
    ages = np.r_[rows.failed, rows.running, rows.start]
    n = np.r_[rows.n_failed, rows.n_running, rows.n_start]
    of_failed = np.arange(ages.size) < rows.failed.size
    sign = np.where(np.arange(ages.size) < ages.size - rows.start.size, 1, -1)
    v = np.column_stack([ages, np.ones(ages.size)])
    z = v @ t
    # What each row takes away: z^2 / 2, or -log S(z), and its derivatives
    h = _hazard(z)
    first = np.where(of_failed, z, h)
    second = np.where(of_failed, 1.0, h * (h - z))
    failures = float(rows.n_failed.sum())
    slope = np.array([failures / b, 0.0]) - (sign * n * first) @ v
    minus = v.T @ ((sign * n * second)[:, None] * v)
    minus[0, 0] += failures / b**2
    S = inverse_root(minus)
    if S is None:
        return None, None
    s = S.T @ slope
    # The lengths of the rows, and of b, in standard errors
    size = np.linalg.norm(v @ S, axis=1)
    of_b = float(np.linalg.norm(S[0])) / b
    # The rounding of z is that of its two terms, the ages' own included
    off = np.abs(ages * b) + abs(float(t[1]))
    off = off + b * (abs(rows.centre) / rows.width + 1.0)
    lost = _ROUNDING * float(
        n @ ((1.0 + off + np.abs(first)) * size) + failures * of_b
    )
    blurred = _ROUNDING * float(
        n @ ((1.0 + off + z * z) * size**2) + failures * of_b**2
    )
    # (and S is a root of its inverse to rounding only)
    blurred += float(np.linalg.norm(S.T @ minus @ S - np.eye(2)))
    short = float(np.linalg.norm(s)) + lost
    radius = 10.0 * short
    if not radius * of_b < 0.1:
        return None, S @ s
    # (b changes by a tenth at most, and 0.9 ** -3 < 1.4)
    bend = 2.8 * failures * of_b**3 + _BEND * float(
        n[~of_failed] @ size[~of_failed] ** 3
    )
    # On the circle the slope inwards is the radius less these: at least
    # half of it, and so five times all of the rounding and the slope at
    # the fit
    if not short + blurred * radius + 0.5 * bend * radius**2 <= 0.5 * radius:
        return None, S @ s
    # Inside, the log-likelihood curves down by this much or more
    least = 1.0 - blurred - bend * radius
    return not_below_rounding(0.5 * short**2 / least, float(n.sum())), S @ s


#: Beyond this many sigmas below the mean nobody has failed yet: the chance is
#: below the least that a double holds, and so are its slopes
_BEFORE_ANY = -100.0


def short_of_the_peak(
    y: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    start: npt.NDArray,
    params: npt.ArrayLike,
) -> "float | None":
    """How far below its one peak the log-likelihood of a Normal can be at
    ``params``, for failures and units still running at ``y`` with the codes
    ``c`` and the counts ``n``, first watched at ``start``: the gap of
    :func:`prove_one_peak`, with no step from there.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.one_peak import (
    ...     short_of_the_peak,
    ... )
    >>> y, c = np.array([5.0, 7, 8, 9, 9]), np.array([0, 0, 1, 0, 1])
    >>> start, n = np.array([1.0, 2, 2, 6, 4]), np.ones(5)
    >>> short_of_the_peak(y, c, n, start, [8.08274435, 2.35751088]) < 1e-9
    True
    >>> short_of_the_peak(y, c, n, start, [9.0, 3.0]) is None
    True
    """
    failed = c == 0
    if not failed.any() or np.any(y[failed] <= start[failed]):
        return None
    mu, sigma = (float(p) for p in np.asarray(params, dtype=float))
    with np.errstate(all="ignore"):
        # (nor do they add anything elsewhere in the circle: in one that a gap
        # this small comes from, b changes by far less than a tenth)
        tells = (start - mu) / sigma > _BEFORE_ANY
        rows = _scaled(
            (y[failed], n[failed]),
            (y[~failed], n[~failed]),
            (start[tells], n[tells]),
        )
        if rows is None:
            return None
        t = np.array([rows.width, rows.centre - mu]) / sigma
        gap = _short_by(rows, t)[0]
    return gap if gap is not None and gap <= PROVEN_WITHIN else None


def has_one_peak(dist: Any, data: Any) -> bool:
    """Whether the likelihood of ``dist`` on ``data`` is known to have one
    peak at most, for :func:`prove_one_peak`.

    Examples
    --------
    >>> from surpyval import Normal, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.one_peak import (
    ...     has_one_peak,
    ... )
    >>> has_one_peak(Normal, SurpyvalData([4, 7, 9], c=[0, 0, 1], tl=3))
    True
    >>> has_one_peak(Normal, SurpyvalData([4, 7, 9], c=[0, 0, -1], tl=3))
    False
    """
    return _rows(dist, data) is not None


def prove_one_peak(
    dist: Any, data: Any, params: npt.ArrayLike
) -> "tuple[npt.NDArray, float] | None":
    """The parameters ``(mu, sigma)`` proven to maximise the likelihood of
    ``dist``, a Normal or a LogNormal, on ``data`` (a ``SurpyvalData``),
    and the most that the log-likelihood there can be below its maximum:
    ``params``, or those that a few Newton steps lead to. ``None`` where
    there is no proof: for other data (see the module), and where the
    likelihood has no maximum.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Normal, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.one_peak import (
    ...     prove_one_peak,
    ... )
    >>> data = SurpyvalData(
    ...     [5, 7, 8, 9, 9], c=[0, 0, 1, 0, 1], tl=[1, 2, 2, 6, 4]
    ... )
    >>> params, gap = prove_one_peak(Normal, data, [8.0, 2.0])
    >>> params.round(3).tolist(), bool(gap < 1e-6)
    ([8.083, 2.358], True)
    """
    rows = _rows(dist, data)
    if rows is None:
        return None
    mu, sigma = (float(p) for p in np.asarray(params, dtype=float))
    given = np.array([mu, sigma])
    with np.errstate(all="ignore"):
        for step in range(_STEPS + 1):
            t = np.array([rows.width, rows.centre - mu]) / sigma
            gap, newton = _short_by(rows, t)
            if gap is not None and gap <= PROVEN_WITHIN:
                return (given if step == 0 else np.array([mu, sigma])), gap
            if newton is None:
                return None
            t = t + newton
            if not (np.all(np.isfinite(t)) and t[0] > 0):
                return None
            sigma = float(rows.width / t[0])
            mu = float(rows.centre - t[1] * sigma)
    return None
