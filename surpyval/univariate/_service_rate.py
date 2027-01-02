r"""The rate of ageing since a service, and the effective age it gives:
the arithmetic of :mod:`surpyval.univariate.service_ageing`.

An item ages at the rate ``r(s)``, ``s`` the time since its last service
(or since it was new), ``r(0) = 1``. Between two services ``g`` apart it
ages ``R(g) = int_0^g r(s) ds``, and its effective age is the sum over the
gaps so far. Two shapes:

- ``"exponential"``: ``r = exp(b s)``, ``R = (exp(b g) - 1) / b``;
- ``"power"``: ``r = 1 + (s / theta)^p``,
  ``R = g + g (g / theta)^p / (p + 1)``.

The shapes are worked with in *core* parameters, at a reference time
``ref`` in the units of the data: ``(b,)``, and ``(kappa, p)`` with
``kappa = (ref / theta)^p``, what the rate has gained by ``ref``. No
effect is ``b = 0`` and ``kappa = 0`` (``theta`` infinite), an ordinary
point of both.

The functions of the core parameters are written for ``autograd``, so
that the fit's gradient and Hessian are exact.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.extend import defvjp, primitive

import surpyval.utils.boxed_numpy as anp

#: The shapes of the rate, and the names of their parameters.
SHAPES: dict[str, tuple[str, ...]] = {
    "exponential": ("b",),
    "power": ("theta", "p"),
}

#: The support of each parameter.
SUPPORT: dict[str, tuple[float | None, float | None]] = {
    "b": (None, None),
    "theta": (0, None),
    "p": (0, None),
}

#: Where a fit looks for ``p``. A rate with a larger one is a step: 1 up to
#: ``theta`` after a service, and beyond all measure past it; one with a
#: smaller hardly depends on the time.
P_RANGE = (0.05, 10.0)


# -- sums over the gaps of each point, differentiable to any order ----------
@primitive
def per_point(values: npt.NDArray, point: npt.NDArray, size: int) -> Any:
    """The sum of ``values`` over the gaps of each of ``size`` points,
    ``point`` the point each gap belongs to."""
    return np.bincount(point, weights=values, minlength=size)


@primitive
def _spread(values: npt.NDArray, point: npt.NDArray, size: int) -> Any:
    """Each point's value given to each of its gaps."""
    return values[point]


defvjp(
    per_point,
    lambda ans, values, point, size: lambda g: _spread(g, point, size),
    argnums=(0,),
)
defvjp(
    _spread,
    lambda ans, values, point, size: lambda g: per_point(g, point, size),
    argnums=(0,),
)


# -- the rate and its integral ----------------------------------------------
def _grown(z: Any) -> Any:
    """``(exp(z) - 1) / z``, 1 at ``z = 0``, with exact derivatives there:
    its power series where ``|z| < 0.3`` (15 terms: the next is below
    1e-21)."""
    small = anp.abs(z) < 0.3
    near = anp.where(small, z, 0.0)
    total: Any = 1.0
    for k in range(15, 1, -1):
        total = 1.0 + near / k * total
    far = anp.where(small, 1.0, z)
    return anp.where(small, total, anp.expm1(far) / far)


def _raised(s: Any, core: Any, ref: float) -> Any:
    """``kappa (s / ref)^p``, 0 at ``s = 0``."""
    kappa, p = core
    pos = s > 0
    ratio = anp.where(pos, s, ref) / ref
    return kappa * anp.where(pos, anp.exp(p * anp.log(ratio)), 0.0)


def aged(shape: str, g: Any, core: Any, ref: float) -> Any:
    """``R(g)``: what a gap ``g`` between services adds to the effective
    age."""
    if shape == "exponential":
        return g * _grown(core[0] * g)
    return g * (1.0 + _raised(g, core, ref) / (core[1] + 1.0))


def log_rate(shape: str, s: Any, core: Any, ref: float) -> Any:
    """``log r(s)``."""
    if shape == "exponential":
        return core[0] * s
    return anp.log1p(_raised(s, core, ref))


def gap_of(shape: str, y: npt.ArrayLike, core: Any, ref: float) -> npt.NDArray:
    """The gap that adds ``y`` to the effective age, ``R(gap) = y``;
    ``inf`` where no gap does (``b < 0`` and ``y >= 1 / |b|``)."""
    y = np.asarray(y, dtype=float)
    with np.errstate(all="ignore"):
        if shape == "exponential":
            b = float(core[0])
            if b == 0:
                return y.copy()
            z = b * y
            # log1p(z) / z -> 1 - z / 2 as z -> 0
            slow = np.abs(z) < 1e-8
            out = np.where(slow, y * (1.0 - z / 2.0), np.log1p(z) / b)
            return np.where(z <= -1.0, np.inf, out)
        kappa, p = float(core[0]), float(core[1])
        if kappa == 0:
            return y.copy()
        # R is increasing and convex, and both of these are above the
        # root: Newton's steps from the smaller fall to it.
        top = np.exp(
            (np.log(y / ref) + np.log1p(p) - np.log(kappa)) / (p + 1.0)
        )
        u = np.minimum(y / ref, top)
        w = y / ref
        for _ in range(100):
            up = kappa * np.where(u > 0, u, 1.0) ** p * (u > 0)
            step = (u * (1.0 + up / (p + 1.0)) - w) / (1.0 + up)
            step = np.where(np.isfinite(step), step, 0.0)
            u = u - step
            if np.all(np.abs(step) <= 4e-16 * np.abs(u)):
                break
        return np.where(np.isinf(y), np.inf, np.maximum(u, 0.0) * ref)


# -- between the core and the reported parameters ----------------------------
def to_core(shape: str, natural: Any, ref: float) -> tuple:
    """The core parameters of the reported ones (``autograd`` takes a
    finite ``theta``); a ``theta`` of ``inf`` is no effect, whatever
    ``p``."""
    if shape == "exponential":
        return (natural[0],)
    theta, p = natural
    if not isinstance(theta, float) or np.isfinite(theta):
        return (anp.exp(p * (anp.log(ref) - anp.log(theta))), p)
    return (0.0, 1.0 if np.isnan(p) else p)


def to_natural(shape: str, core: Any, ref: float) -> npt.NDArray:
    """The reported parameters of the core ones."""
    if shape == "exponential":
        return np.array([float(core[0])])
    kappa, p = float(core[0]), float(core[1])
    if kappa == 0:
        return np.array([np.inf, p])
    with np.errstate(over="ignore"):
        return np.array([ref * np.exp(-np.log(kappa) / p), p])


# -- a planned schedule ------------------------------------------------------
class Schedule:
    """The services an item will have: every ``interval`` (one, or one
    per age asked for; ``inf`` for none), or at ``times``."""

    def __init__(
        self,
        interval: npt.ArrayLike | None = None,
        times: npt.ArrayLike | None = None,
    ) -> None:
        self.interval = (
            None if interval is None else np.asarray(interval, dtype=float)
        )
        self.times = None if times is None else np.asarray(times, dtype=float)
        if self.times is not None:
            self._edges = np.concatenate([[0.0], self.times])
            self._gaps = np.diff(self._edges)

    # -- ages --
    def since(self, t: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The services behind an item of age ``t`` and the time since the
        last, read just before a service that falls at ``t`` itself."""
        if self.times is not None:
            done = np.searchsorted(self.times, t, side="left")
            return done.astype(float), t - self._edges[done]
        tau = np.broadcast_to(np.asarray(self.interval), t.shape)
        with np.errstate(all="ignore"):
            count = t / tau
            near = np.round(count)
            at = (near >= 1) & (np.abs(count - near) <= 1e-12 * near)
            done = np.where(at, near - 1.0, np.maximum(np.floor(count), 0.0))
            since = np.where(at, tau, t - done * np.where(done > 0, tau, 0.0))
        return done, np.maximum(since, 0.0)

    def effective(
        self, shape: str, t: npt.NDArray, core: Any, ref: float
    ) -> Any:
        """The effective age at ages ``t`` (an ``autograd`` function of
        ``core``)."""
        done, since = self.since(t)
        last = aged(shape, since, core, ref)
        if self.times is not None:
            if self.times.size == 0:
                return last
            each = aged(shape, self._gaps, core, ref)
            behind = np.arange(self.times.size)[None, :] < done[:, None]
            return anp.dot(behind.astype(float), each) + last
        some = done > 0
        if not some.any():
            return last
        every = np.broadcast_to(np.asarray(self.interval), t.shape)
        tau = np.where(some, every, 1.0)
        full = aged(shape, tau, core, ref)
        return anp.where(some, done * full, 0.0) + last

    def age_at(
        self, shape: str, v: npt.NDArray, core: Any, ref: float
    ) -> npt.NDArray:
        """The age at which the effective age is ``v`` (the inverse of
        :meth:`effective`)."""
        v = np.asarray(v, dtype=float)
        with np.errstate(all="ignore"):
            if self.times is not None:
                each = np.asarray(aged(shape, self._gaps, core, ref))
                reached = np.concatenate([[0.0], np.cumsum(each)])
                done = np.searchsorted(reached[1:], v, side="left")
                rest = v - reached[done]
                out = self._edges[done] + gap_of(shape, rest, core, ref)
            else:
                tau = np.broadcast_to(np.asarray(self.interval), v.shape)
                finite = np.isfinite(tau)
                step = np.where(finite, tau, 1.0)
                full = np.where(
                    finite,
                    np.asarray(aged(shape, step, core, ref), dtype=float),
                    np.inf,
                )
                done = np.floor(v / full)
                done = np.where(np.isfinite(done), np.maximum(done, 0), 0.0)
                rest = np.maximum(
                    v - np.where(done > 0, done * full, 0.0), 0.0
                )
                gap = gap_of(shape, rest, core, ref)
                gap = np.where(finite, np.minimum(gap, step), gap)
                out = np.where(done > 0, done * step, 0.0) + gap
        return np.where(
            np.isnan(v), np.nan, np.where(v == np.inf, np.inf, out)
        )

    def longest(self, t: npt.NDArray) -> float:
        """The longest time since a service an item sees up to the ages
        ``t``."""
        done, since = self.since(t)
        longest = float(np.max(since, initial=0.0))
        if self.times is not None:
            most = int(np.max(done, initial=0))
            return max(longest, float(np.max(self._gaps[:most], initial=0.0)))
        tau = np.broadcast_to(np.asarray(self.interval), t.shape)
        return max(longest, float(np.max(tau[done > 0], initial=0.0)))
