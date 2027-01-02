"""The maximum-likelihood fit of a Normal and a LogNormal to failures at known
ages that are each seen through a window: units that entered late, or that are
in the data only because they failed by some age. Worked out by Newton's steps.

In ``h = mu / sigma^2`` and ``k = 1 / sigma^2`` minus the log-likelihood is
convex, whatever the windows are, so there is one best answer at most. Its
slopes are the means of ``y`` and ``-y^2 / 2`` in the windows and its second
slopes their covariances. How far off the best is where the steps end is
Theorem 1 of ``docs/proofs/normal_direct_any.rst``, which proves as well that
there is one, and that the steps get there is Theorem 2.
``fitters.direct_shape`` asks for the answer.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from surpyval.univariate.parametric.fitters.direct_normal import Best
from surpyval.utils.newton_down import (
    Half,
    descend,
    gap_by,
    half_of,
    lengths,
)

Array = npt.NDArray
_LOG_ROOT_2PI = 0.5 * np.log(2.0 * np.pi)
#: Lemma 1 of the page: the most that a third moment is, over the 3/2 power of
#: the variance
_THIRD = 1620.0
#: Places and weights on [0, 1], and beyond what fall of its log there is
#: nothing left of a density
_PLACES, _WEIGHTS = np.polynomial.legendre.leggauss(40)
_PLACES, _WEIGHTS = 0.5 * (_PLACES + 1.0), 0.5 * _WEIGHTS
_NOTHING = 50.0
#: A window round the middle of the law from this width on, in its spread, is
#: worked out by formulas
_WIDE = 4.0
#: How many ranges are summed at a time
_BLOCK = 512
#: How far down the lower end of ``k`` is looked for once the first tenth is
#: none, how often a tenth further on the way there, and the steps in ``h``
#: alone at each
_FAR_DOWN, _TENTHS, _STEPS = 1e-12, 13, 60


class _Units(NamedTuple):
    """The windows, on a scale of the ages with a middle near 0 and a spread
    near 1: where each starts and ends (either can be infinite) and how long
    it is; the weight of its units; how far their mean is from its start and
    from its end; the mean; and their mean square about it."""

    start: Array
    end: Array
    long: Array
    n: Array
    from_start: Array
    from_end: Array
    mean: Array
    square: Array


class _Cut(NamedTuple):
    """A standard normal cut to ranges: the place ``at`` that the rest is
    counted from, 0 or the end that is nearer to the middle of the law, 0, 1 or
    2 for ``side``: 1 for the first end and 2 for the second; the log of the
    chance over the density at ``at``; and of the distance ``t`` from there its
    mean, its variance, its covariance with ``t^2``, the variance of ``t^2``
    and the mean of ``t^2``."""

    at: Array
    side: Array
    log_size: Array
    mean: Array
    v: Array
    w: Array
    q: Array
    mean_2: Array


class _Look(NamedTuple):
    """At one place: minus the log-likelihood without what does not hang on
    the unknowns; its slope in ``k`` and ``h``; and its second slopes."""

    value: float
    slope: Array
    H: Array


def _cut(first: Array, second: Array, long: Array) -> _Cut:
    """For the ranges from ``first`` to ``second``, of which ``long`` is the
    length to all its digits."""
    turned = first + second < 0
    near = np.where(turned, -second, first)
    far = np.where(turned, -first, second)
    middle = (near < 0) & (long >= _WIDE)
    found = np.empty((6, len(near)))
    if middle.any():
        found[:, middle] = _by_parts(near[middle], far[middle])
    rest = np.flatnonzero(~middle)
    for first_of in range(0, len(rest), _BLOCK):
        some = rest[first_of : first_of + _BLOCK]
        found[:, some] = _summed(near[some], long[some])
    log_size, mean, mean_2, v, w, q = found
    sign = np.where(turned, -1.0, 1.0)
    return _Cut(
        np.where(middle, 0.0, sign * near),
        np.where(middle, 0, np.where(turned, 2, 1)),
        log_size,
        sign * mean,
        v,
        sign * w,
        q,
        mean_2,
    )


def _summed(near: Array, long: Array) -> tuple:
    """The moments of :class:`_Cut` from the ``near`` end, summed as far as
    there is any of the law."""
    reach = 2.0 * _NOTHING / (near + np.sqrt(near * near + 2.0 * _NOTHING))
    width = np.minimum(long, reach)
    # (each place of all the ranges in a row of its own)
    t = _PLACES[:, None] * width
    share = np.exp(-t * (near + 0.5 * t)) * _WEIGHTS[:, None]
    size = np.sum(share, axis=0)
    share /= size
    t_2 = t * t
    mean = np.einsum("ij,ij->j", share, t)
    mean_2 = np.einsum("ij,ij->j", share, t_2)
    t -= mean
    t_2 -= mean_2
    by_t, by_t_2 = share * t, share * t_2
    return (
        np.log(width * size),
        mean,
        mean_2,
        np.einsum("ij,ij->j", by_t, t),
        np.einsum("ij,ij->j", by_t, t_2),
        np.einsum("ij,ij->j", by_t_2, t_2),
    )


def _by_parts(a: Array, b: Array) -> tuple:
    """The same about the middle of the law, which is between ``a`` and ``b``
    and they are far apart: by parts."""
    chance = ndtr(b) - ndtr(a)
    p_a = np.exp(-0.5 * a * a - _LOG_ROOT_2PI) / chance
    p_b = np.exp(-0.5 * b * b - _LOG_ROOT_2PI) / chance
    # (an end that is infinite adds nothing)
    a, b = np.where(p_a > 0, a, 0.0), np.where(p_b > 0, b, 0.0)
    m1 = p_a - p_b
    m2 = 1.0 + a * p_a - b * p_b
    m3 = 2.0 * m1 + a * a * p_a - b * b * p_b
    m4 = 3.0 * m2 + a**3 * p_a - b**3 * p_b
    return (
        np.log(chance) + _LOG_ROOT_2PI,
        m1,
        m2,
        m2 - m1 * m1,
        m3 - m1 * m2,
        m4 - m2 * m2,
    )


def _look(units: _Units, at: Array) -> _Look:
    """The data looked at from ``at``, ``k`` and ``h``."""
    k, h = at
    mu, sigma = h / k, 1.0 / np.sqrt(k)
    cut = _cut(
        (units.start - mu) / sigma,
        (units.end - mu) / sigma,
        units.long / sigma,
    )
    # The place that a window is counted from, and how far its units' mean is
    # from it
    middle = cut.side == 0
    place = np.where(
        middle, mu, np.where(cut.side == 1, units.start, units.end)
    )
    off = np.where(
        middle,
        units.mean - mu,
        np.where(cut.side == 1, units.from_start, -units.from_end),
    )
    n, z = units.n, off / sigma
    value = float(
        n
        @ (
            cut.log_size
            + 0.5 * z * (z + 2.0 * cut.at)
            + 0.5 * k * units.square
        )
        + np.sum(n) * np.log(sigma)
    )
    # Of y and -y^2 / 2, y = place + sigma t
    s2 = sigma * sigma
    rise = sigma * cut.mean - off
    rise_2 = s2 * cut.mean_2 - off * off - units.square
    in_h = float(n @ rise)
    in_k = -float(n @ (place * rise + 0.5 * rise_2))
    v, w, q = s2 * cut.v, s2 * sigma * cut.w, s2 * s2 * cut.q
    hh = float(n @ v)
    hk = -float(n @ (place * v + 0.5 * w))
    kk = float(n @ (place * place * v + place * w + 0.25 * q))
    return _Look(value, np.array([in_k, in_h]), np.array([[kk, hk], [hk, hh]]))


def _best_h(units: _Units, k: float, h: float) -> "tuple[_Look, float] | None":
    """The best ``h`` with ``k`` held, by the same steps, and what is seen
    there."""
    look = _look(units, np.array([k, h]))
    for _ in range(_STEPS):
        slope, bend = float(look.slope[1]), float(look.H[1, 1])
        if not (np.isfinite(look.value) and bend > 0):
            return None
        step = slope * slope / bend
        if step <= 1e-16:
            return look, h
        share = 1.0
        for _ in range(_STEPS):
            there = h - share * slope / bend
            after = _look(units, np.array([k, there]))
            rounding = 1e-13 * max(1.0, abs(look.value))
            if after.value <= look.value - 0.1 * share * step + rounding:
                break
            share *= 0.5
        else:
            return None
        look, h = after, there
    return look, h


def _lower_end(units: _Units, at: Array, value: float) -> "Array | None":
    """Where the climb goes on from the first step that would bring ``k`` to
    0 (Theorem 2): a place with a ``k`` below the best, or ``at`` where that
    is as good, its ``value`` given; ``None`` where none is found."""
    k, h = float(at[0]), float(at[1])
    for tenth in range(_TENTHS):
        # (the mean stays where it is to begin with)
        k, h = 0.1 * k, 0.1 * h
        found = _best_h(units, k, h)
        if found is None:
            return None
        look, h = found
        if look.slope[0] < 0:
            return at if value <= look.value else np.array([k, h])
        if tenth == 0:
            # (the slope rises with k: where it is not below 0 far down there
            # is no lower end before that, as where there is no best answer)
            down = _best_h(units, _FAR_DOWN * k, h)
            if down is None or down[0].slope[0] >= 0:
                return None
    return None


def _short_by(
    units: _Units, look: _Look, at: Array, slope: Array, half: Half
) -> "float | None":
    """How far above the least the value there can be (Theorem 1), ``None``
    where the look does not say."""
    fastest = _THIRD / float(np.sqrt(np.min(units.n)))
    step = float(lengths(half, slope[None, :])[0])
    if not step * fastest <= 0.5:
        return None
    gap, reach = gap_by(step, fastest)
    in_k = float(lengths(half, np.array([[1.0, 0.0]]))[0])
    return gap if reach * in_k < at[0] else None


def best_in_windows(
    y: Array,
    n: Array,
    from_start: Array,
    to_end: Array,
) -> "Best | None":
    """The best mean and spread for failures at ``y`` with the counts or
    weights ``n``, each in the data only because it was between ``y -
    from_start`` and ``y + to_end``, which can be infinite. ``None`` where
    there is no best answer, or it was not shown to be the best.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_windows import (
    ...     best_in_windows,
    ... )
    >>> y, none = np.array([1.0, 2.0, 3.0, 5.0]), np.full(4, np.inf)
    >>> found = best_in_windows(y, np.ones(4), none, 8.0 - y)
    >>> found.params.round(4).tolist(), found.looks < 12
    ([2.7511, 1.481], True)
    """
    if not (np.all(np.isfinite(y)) and np.all(n > 0)):
        return None
    if not (np.all(from_start >= 0) and np.all(to_end >= 0)):
        return None
    if not np.all(from_start + to_end > 0):
        return None
    with np.errstate(all="ignore"):
        return _best(y, n, from_start, to_end)


def _best(
    y: Array, n: Array, from_start: Array, to_end: Array
) -> "Best | None":
    total = float(np.sum(n))
    middle = float(n @ y) / total
    y = y - middle
    spread = float(np.sqrt(n @ (y * y) / total))
    if not (np.isfinite(spread) and spread > 0):
        return None
    y, from_start, to_end = y / spread, from_start / spread, to_end / spread
    units = _windows(y, n, from_start, to_end)
    found = descend(
        lambda at: _look(units, at),
        lambda look, at: look.slope,
        lambda look, at: look.H,
        lambda *seen: _short_by(units, *seen),
        np.array([1.0, 0.0]),
        total,
        lambda at, value: _lower_end(units, at, value),
    )
    if found is None:
        return None
    k, h = found.at
    half = half_of(found.H)
    assert half is not None
    L, scale = half
    out = solve_triangular(L, np.diag(1.0 / scale), lower=True).T
    # How the mean and the spread move with k and h, which are at the best:
    # their own bends times the slope are nothing
    moves = np.array([[-h / k**2, 1.0 / k], [-0.5 * k**-1.5, 0.0]])
    out = spread * moves @ out
    level = -found.value - total * np.log(spread)
    return Best(
        np.array([middle + spread * h / k, spread / np.sqrt(k)]),
        out @ out.T,
        float(level),
        found.gap,
        found.looks,
    )


def _windows(y: Array, n: Array, from_start: Array, to_end: Array) -> _Units:
    """The units with one and the same window together."""
    start, end = y - from_start, y + to_end
    # (one after another in this order where they are the same)
    order = np.lexsort((end, start))
    a, b = start[order], end[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    first = order[new]
    of = np.empty(len(order), dtype=int)
    of[order] = np.cumsum(new) - 1
    many = len(first)
    weight = np.bincount(of, n, many)

    def mean(v: Array) -> Array:
        return np.bincount(of, n * v, many) / weight

    centre = mean(y)
    return _Units(
        start[first],
        end[first],
        (from_start + to_end)[first],
        weight,
        mean(from_start),
        mean(to_end),
        centre,
        mean((y - centre[of]) ** 2),
    )
