"""The gamma distributions that the 4-parameter Beta tends to (#2043).

As the upper end ``b`` of its support runs off with its shape ``beta``, a
``Beta4`` tends to a gamma distribution that starts at ``a``; as the lower
end runs off with ``alpha``, to one reflected, that ends at ``b``; and as
both do to a Normal, which is next to either with a large shape. On data
that such a law describes the likelihood has no highest point: it rises, by
less and less, all the way out, and a search stops anywhere on the way.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import betainc, betaincc, gammainc, gammaincc

from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

#: The largest shape of the gamma: a Normal, to the digits that matter.
_MOST_SHAPE = 1e6

#: What rounding may move the log-likelihood of a sample by, for a law to be
#: compared by it (``Differences``).
_RIGHT_TO = 1e-6
#: How many times the last digit of the larger probability, and of the time
#: from the start of the support, a difference of two is wrong by. (At most 8
#: on 2,400 laws, up to 1e13 times as wide as the window, at 40 digits.)
_LOST = 10.0
#: The same of the shapes, for the ``Beta4`` and the gamma.
_BETA_LOST, _GAMMA_LOST = 32.0, 4.0
#: The parts that a row's times are cut into for an integral over them, and
#: the nodes in each (``Differences.right``).
_PARTS, _NODES = 16, 16


class Differences(NamedTuple):
    """The rows of data whose likelihood takes a difference of two values of
    ``F``: those seen in a window with both ends, and the intervals.

    Where a law is far wider than the row's window, the two values share
    nearly all their digits, and what is left can be rounding. A ``Beta4``
    with its support from -9e14 to 2e16 had a log-likelihood 27 too high on
    94 lives seen between 0.23 and 0.66, and was taken for the best fit."""

    low: npt.NDArray
    high: npt.NDArray
    n: npt.NDArray
    #: Which of them are windows
    seen: npt.NDArray

    @classmethod
    def of(cls, data: SurpyvalData) -> "Differences":
        """Those of ``data``."""
        low = np.concatenate([data.tl_unique, data.x_il])
        high = np.concatenate([data.tr_unique, data.x_ir])
        n = np.concatenate([data.n_t_unique, data.n_i])
        seen = np.arange(n.size) < data.n_t_unique.size
        both = np.isfinite(low) & np.isfinite(high)
        return cls(low[both], high[both], n[both], seen[both])

    def right(self, dist: Any, params: npt.ArrayLike) -> bool:
        """Whether the log-likelihood that ``dist``, the ``Beta4``, gives
        ``params`` is right to ``_RIGHT_TO``: looked at, where rounding could
        decide it (``lost_by``), against the integral of the density over
        each row's times. That takes no difference, and is as good as exact
        where the law is much wider than they are."""
        if not self.lost_by(params):
            return True
        alpha, beta, a, b = np.asarray(params, dtype=float)
        low, high = np.maximum(self.low, a), np.minimum(self.high, b)
        half = 0.5 * (high - low)
        middle = low + half
        at, weight = np.polynomial.legendre.leggauss(_NODES)
        centres = (2.0 * np.arange(_PARTS) + 1.0) / _PARTS - 1.0
        nodes = np.add.outer(centres, at / _PARTS).ravel()
        weights = np.tile(weight / _PARTS, _PARTS)
        with np.errstate(all="ignore"):
            off = half[:, None] * nodes
            # (the density over that at the middle, whose digits are lost in
            # the distance from an end far off)
            ratio = (alpha - 1.0) * np.log1p(off / (middle - a)[:, None])
            ratio += (beta - 1.0) * np.log1p(-off / (b - middle)[:, None])
            mass = np.log(half * (np.exp(ratio) @ weights))
            mass += np.asarray(dist.log_df(middle, alpha, beta, a, b))
            wrong = 0.0
            for rows in (self.seen, ~self.seen):
                given = dist.ll_interval_or_truncated(
                    self.low[rows],
                    self.high[rows],
                    self.n[rows],
                    *(alpha, beta, a, b, 0.0, 0.0, 1.0),
                )
                wrong += abs(float(given) - np.sum((self.n * mass)[rows]))
        return bool(wrong <= _RIGHT_TO)

    def lost_by(self, params: npt.ArrayLike) -> bool:
        """Whether rounding decides the log-likelihood of the ``Beta4``
        with ``params``: moves it by more than ``_RIGHT_TO``."""
        alpha, beta, a, b = np.asarray(params, dtype=float)

        def tails(x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            z = np.clip((x - a) / (b - a), 0.0, 1.0)
            return betainc(alpha, beta, z), betaincc(alpha, beta, z)

        return self._lost(tails, a, _BETA_LOST * (alpha + beta))

    def lost_by_gamma(self, start: float, shape: float, scale: float) -> bool:
        """The same of the gamma distribution from ``start``."""

        def tails(x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            z = np.maximum((x - start) / scale, 0.0)
            return gammainc(shape, z), gammaincc(shape, z)

        return self._lost(tails, start, _GAMMA_LOST * shape)

    def _lost(self, tails: Callable, start: float, shapes: float) -> bool:
        if not self.n.size:
            return False
        with np.errstate(all="ignore"):
            below, above = tails(self.low)
            up_to, past = tails(self.high)
            # (the difference is taken on the side with the smaller values)
            upper = above < up_to
            size = np.where(upper, above, up_to)
            apart = np.where(upper, above - past, up_to - below)
            far = (self.high - start) / (self.high - self.low)
            each = _LOST * (size / apart + far) + shapes
            wrong = np.finfo(float).eps * float(np.sum(self.n * each))
        return not 0.0 <= wrong <= _RIGHT_TO


def rounding(params: npt.ArrayLike, units: float) -> float:
    """How far rounding can move the log-likelihood of ``units`` units under
    the ``Beta4`` with ``params``: each density takes a power, and a beta
    function, of the shapes. At a shape of 2.3e7 it moved that of 40 units
    by 9e-8, more than the member differs from the family's limit."""
    alpha, beta = np.asarray(params, dtype=float)[:2]
    return float(np.finfo(float).eps * _BETA_LOST * (alpha + beta) * units)


class FarLimit(NamedTuple):
    """A limit of the family fitted to data."""

    neg_ll: float
    #: 1 where ``b`` runs off, -1 where ``a`` does
    side: int
    #: The end that stays, the gamma's shape and its scale
    end: float
    shape: float
    scale: float

    def next_to(self, n: float, nearer: float = 1.0) -> npt.NDArray:
        """The member that stands next to the limit for ``n`` units.

        Its log-likelihood is within a few thousandths of the limit's: what
        is left goes as ``n`` over the shape that runs off. It stands no
        further out than that, as the likelihood-ratio searches start from
        it: from a shape of 1e6 a bound on a function took three times as
        long. The gamma's own shape is far below that one too: from a member
        whose two were alike, next to a Normal, a bound was short.
        ``nearer``: that shape is so many times less, for one whose
        likelihood would be rounding there."""
        far = max(1e4, 100.0 * n, min(100.0 * self.shape, 1e5))
        return self.member(far / nearer)

    def member(self, far: float) -> npt.NDArray:
        """The ``Beta4``'s ``(alpha, beta, a, b)`` next to the limit whose
        shape at the end that runs off is ``far``, with the same end that
        stays, mean and variance."""
        # near (far + near + 1) = shape far
        half = 0.5 * (far + 1.0)
        near = self.shape * far
        near = near / (half + np.sqrt(half * half + near))
        width = self.scale * self.shape * (1.0 + far / near)
        if self.side > 0:
            return np.array([near, far, self.end, self.end + width])
        return np.array([far, near, self.end - width, self.end])


def _reflected(data: SurpyvalData) -> SurpyvalData:
    """The data with each time ``x`` as ``-x``."""
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    x = -x if x.ndim == 1 else -x[:, ::-1]
    t = -np.asarray(data.t, dtype=float)[:, ::-1]
    # A unit can fail at the very end of its window, not at its start, which
    # is moved back to the next number
    low = x if x.ndim == 1 else x[:, 0]
    t[:, 0] = np.where(low == t[:, 0], np.nextafter(low, -np.inf), t[:, 0])
    c = np.where(np.abs(c) == 1, -c, c)
    return SurpyvalData(x=x, c=c, n=data.n, t=t, w=data.w)


def _gamma_from(data: SurpyvalData) -> tuple[float, float, float, float]:
    """``(neg_ll, start, shape, scale)`` of the gamma distribution from an
    unknown start fitted to ``data``; an infinite ``neg_ll`` where it would
    start on the first failure. With the time of that known, a shape below
    1 makes its likelihood infinite there, and only those above are
    looked at."""
    from surpyval.univariate.parametric import Gamma

    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    low, high = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    times = np.concatenate([low, high])
    times = times[np.isfinite(times)]
    middle, spread = float(np.mean(times)), float(np.std(times))
    # By when an item is known to have failed
    failed = c != 1
    none = np.inf, np.nan, np.nan, np.nan
    if not spread > 0 or not np.any(failed):
        return none
    differences = Differences.of(data)
    first = float(np.min(high[failed]))
    least = 1.0 if np.any((c == 0) & (high == first)) else 0.0

    def gamma(v: npt.NDArray) -> tuple[float, float, float]:
        # (the gap before the first failure, the shape, and the mean: with
        # the scale in place of the mean they are all but one at a large
        # shape)
        start = first - spread * np.exp(v[0])
        shape = np.exp(v[1])
        return start, shape, (middle + spread * v[2] - start) / shape

    def neg_ll(v: npt.NDArray) -> float:
        start, shape, scale = gamma(v)
        inside = scale > 0 and least < shape < _MOST_SHAPE
        if not inside or v[0] < -14.0:
            return np.inf
        if differences.lost_by_gamma(start, shape, scale):
            return np.inf
        value = float(
            Gamma._neg_ll_func(data, shape, 1.0 / scale, start, 0.0, 1.0)
        )
        return value if np.isfinite(value) else np.inf

    def begin(shape: float) -> npt.NDArray:
        gap = (first - middle) / spread + np.sqrt(shape)
        return np.array([np.log(max(gap, 0.05)), np.log(shape), 0.0])

    begins = sorted((begin(k) for k in (1.5, 4.0, 15.0, 100.0)), key=neg_ll)
    best, at = np.inf, begins[0]
    for v in begins[:2]:
        for _ in range(3):
            found = minimize(
                neg_ll,
                v,
                method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 600},
            )
            gained, v = best - float(found.fun), found.x
            if gained > 0:
                best, at = float(found.fun), v
            if not gained > 1e-7:
                break
    start, shape, scale = gamma(at)
    if not np.isfinite(best) or first - start <= 1e-5 * spread:
        return none
    return best, start, shape, scale


def far_limits(data: SurpyvalData) -> list[FarLimit]:
    """The limits of the family fitted to ``data``, the most likely
    first."""
    limits = []
    with np.errstate(all="ignore"), ignoring_warnings():
        for side, seen in ((1, data), (-1, _reflected(data))):
            neg_ll, start, shape, scale = _gamma_from(seen)
            if np.isfinite(neg_ll):
                limits.append(
                    FarLimit(neg_ll, side, side * start, shape, scale)
                )
    return sorted(limits)


def best_member(
    neg_ll: Callable[[npt.NDArray], float], limit: FarLimit
) -> npt.NDArray | None:
    """The most likely of the members of the family on the way to
    ``limit``, by ``neg_ll`` of their parameters, or ``None`` where none is
    more likely than it: it is then the highest the likelihood comes to
    there. They have the limit's mean and variance: to first order in the
    inverse of the shape that runs off, that is as likely as the best."""
    margin = 1e-8 * max(1.0, abs(limit.neg_ll))
    members = [limit.member(far) for far in np.geomspace(1e1, 1e5, 13)]
    values = np.array([neg_ll(member) for member in members])
    values = np.where(np.isfinite(values), values, np.inf)
    k = int(np.argmin(values))
    return members[k] if values[k] < limit.neg_ll - margin else None
