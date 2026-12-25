"""The gamma distributions that the 4-parameter Beta tends to (#2043).

As the upper end ``b`` of its support runs off with its shape ``beta``, a
``Beta4`` tends to a gamma distribution that starts at ``a``; as the lower
end runs off with ``alpha``, to one reflected, that ends at ``b``; and as
both do to a Normal, which is next to either with a large shape. On data
that such a law describes the likelihood has no highest point: it rises, by
less and less, all the way out, and a search stops anywhere on the way.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

#: The largest shape of the gamma: a Normal, to the digits that matter.
_MOST_SHAPE = 1e6


class FarLimit(NamedTuple):
    """A limit of the family fitted to data."""

    neg_ll: float
    #: 1 where ``b`` runs off, -1 where ``a`` does
    side: int
    #: The end that stays, the gamma's shape and its scale
    end: float
    shape: float
    scale: float

    def next_to(self, n: float) -> npt.NDArray:
        """The member that stands next to the limit for ``n`` units.

        Its log-likelihood is within a few thousandths of the limit's: what
        is left goes as ``n`` over the shape that runs off. It stands no
        further out than that, as the likelihood-ratio searches start from
        it: from a shape of 1e6 a bound on a function took three times as
        long. The gamma's own shape is far below that one too: from a member
        whose two were alike, next to a Normal, a bound was short."""
        far = max(1e4, 100.0 * n, min(100.0 * self.shape, 1e5))
        return self.member(far)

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
