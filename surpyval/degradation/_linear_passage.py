"""
The exact law of the failure time of a straight-line degradation path whose
two parameters are normal.

``Linear``, ``Logarithmic`` and ``LloydLipow`` paths are ``D(t) = a + b
g(t)`` with ``g`` increasing, so with ``(a, b)`` bivariate normal the path is
past the threshold at each of two times with a bivariate normal probability,
and a path that is on one side at the start and on the other at ``t`` has
crossed between them, once. That is the law of the ratio of two normal
variables (Hinkley 1969; Lu & Meeker 1993 for the linear path), here through
Owen's T function, with nothing sampled.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, owens_t

#: The logarithms of the least and the greatest time there is a number for:
#: a ``Logarithmic`` path can cross before the one or after the other, which
#: is to have crossed at the start or never to.
_FIRST, _LAST = -744.4, 709.7


class LinearPassage:
    """
    The failure time under :func:`~surpyval.degradation.path_models.
    first_passage`'s rule for a path that crosses once: the crossing if it
    is after time 0; 0 for a path that never crosses and is on the failed
    side; never for one that never crosses and is on the good side.

    Parameters
    ----------
    path : str
        The path model's name.
    mean, cov : array_like
        Of the path parameters ``(a, b)``.
    threshold : float
        The degradation at failure.
    side : float
        ``+1`` where failure is above the threshold, ``-1`` below.
    """

    def __init__(
        self, path: str, mean: Any, cov: Any, threshold: float, side: float
    ) -> None:
        self.path = path
        self.side = float(side)
        self._given = {
            "path": path,
            "mean": np.asarray(mean, dtype=float).tolist(),
            "cov": np.asarray(cov, dtype=float).tolist(),
            "threshold": float(threshold),
            "side": float(side),
        }
        cov = np.asarray(cov, dtype=float)
        mean = np.asarray(mean, dtype=float) - np.array([threshold, 0.0])
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        # A parameter all units share is one with a spread too small to
        # matter, which keeps the plane two-dimensional.
        self.sd = np.maximum(sd, 1e-9 * np.abs(mean))
        self.mean = mean / self.sd
        r = cov[0, 1] / (self.sd[0] * self.sd[1])
        r = float(np.clip(r, -1.0, 1.0))
        left = max(np.sqrt((1.0 - r) * (1.0 + r)), 1e-9)
        # (a - threshold, b) / sd = mean + root @ (two standard normals)
        self.root = np.array([[1.0, 0.0], [r, left]])
        self.apex = np.array(
            [-self.mean[0], -(self.mean[1] - r * self.mean[0]) / left]
        )
        self._start = self._line(*self._at_start())
        end = self._line(*self._at_end())
        apart = self._both(self._start, end)
        same = {-1.0: apart, 1.0: 1.0 - self._start[2] - end[2] + apart}
        #: The chance of having failed by time 0, and of never failing.
        self.started = float(np.clip(same[self.side], 0.0, 1.0)[0])
        self.never = float(np.clip(same[-self.side], 0.0, 1.0)[0])

    def to_dict(self) -> dict[str, Any]:
        """What the law is built from, as plain numbers."""
        return dict(self._given)

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> LinearPassage:
        """The law :meth:`to_dict` wrote."""
        return cls(**saved)

    # -- the path at a time, as weights on (a - threshold, b) ---------------
    def _at_start(self) -> tuple[Any, Any]:
        if self.path == "Logarithmic":
            return 1.0, _FIRST
        return (1.0, 0.0) if self.path == "Linear" else (0.0, -1.0)

    def _at_end(self) -> tuple[Any, Any]:
        if self.path == "Logarithmic":
            return 1.0, _LAST
        return (1.0, 0.0) if self.path == "LloydLipow" else (0.0, 1.0)

    def _at(self, t: npt.NDArray) -> tuple[Any, Any]:
        if self.path == "Linear":
            return np.ones(t.shape), t
        if self.path == "Logarithmic":
            return np.ones(t.shape), np.log(t)
        # (times t, which changes no sign and keeps it finite)
        return t, -np.ones(t.shape)

    def _line(self, on_a: Any, on_b: Any) -> tuple[Any, Any, Any]:
        """For the degradation less the threshold with these weights: its
        unit direction in the plane of the two standard normals, minus its
        mean over its standard deviation, and the chance it is below 0."""
        weight = np.stack(
            np.broadcast_arrays(
                np.atleast_1d(on_a) * self.sd[0],
                np.atleast_1d(on_b) * self.sd[1],
            )
        )
        normal = self.root.T @ weight
        size = np.hypot(*normal)
        below = -(self.mean @ weight) / size
        return normal / size, below, ndtr(below)

    def _both(self, one: tuple, two: tuple) -> npt.NDArray:
        """The chance that both are below 0: Owen (1956), in the form
        ``(P1 + P2) / 2 - T(h, a1) - T(k, a2)``, less a half where ``h``
        and ``k`` have opposite signs. ``a1`` is how far the point where
        both are 0 lies along the first's line, over ``h``."""
        (n, h, p), (m, k, q) = one, two
        turn = n[0] * m[1] - n[1] * m[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along_1 = (n[0] * self.apex[1] - n[1] * self.apex[0]) * np.sign(
                turn
            )
            along_2 = (m[0] * self.apex[1] - m[1] * self.apex[0]) * -np.sign(
                turn
            )
            found = (
                0.5 * (p + q)
                - owens_t(h, _over(along_1, h))
                - owens_t(k, _over(along_2, k))
            )
        opposite = (h * k < 0) | ((h * k == 0) & (h + k < 0))
        found = np.where(opposite, found - 0.5, found)
        # one line: below 0 together, or never
        with_it = n[0] * m[0] + n[1] * m[1] > 0
        on_one = np.where(with_it, np.minimum(p, q), 0.0)
        return np.where(turn == 0, on_one, found)

    # -- the failure time ---------------------------------------------------
    def ff(self, t: npt.ArrayLike) -> npt.NDArray:
        """The chance of failure by each ``t`` of a 1-D array."""
        t = np.asarray(t, dtype=float)
        out = np.where(np.isnan(t), np.nan, 0.0)
        out[t == 0] = self.started
        out[np.isposinf(t)] = 1.0 - self.never
        inside = (t > 0) & np.isfinite(t)
        if inside.any():
            now = self._line(*self._at(t[inside]))
            both = self._both(self._start, now)
            crossed = self._start[2] + now[2] - 2.0 * both
            out[inside] = np.clip(crossed + self.started, 0.0, 1.0)
        return out

    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """The time by which a share ``p`` (a 1-D array) has failed: 0 in
        the share that starts failed, ``inf`` in that which never fails."""
        p = np.asarray(p, dtype=float)
        out = np.where(np.isnan(p), np.nan, np.inf)
        out[p <= self.started] = 0.0
        inside = (p > self.started) & (p < 1.0 - self.never)
        if inside.any():
            at = p[inside]
            lo, hi = np.full(at.size, _FIRST), np.full(at.size, _LAST)
            for _ in range(64):
                middle = 0.5 * (lo + hi)
                short = self.ff(np.exp(middle)) < at
                lo = np.where(short, middle, lo)
                hi = np.where(short, hi, middle)
            out[inside] = np.exp(hi)
        return out


def _over(along: npt.NDArray, h: npt.NDArray) -> npt.NDArray:
    """``along / h`` with ``h = 0`` taken from above, as Owen's formula
    takes it."""
    ratio = along / np.where(h == 0, 1.0, h)
    return np.where(h == 0, np.where(along == 0, 0.0, along * np.inf), ratio)


def linear_passage(
    path_model: Any, mean: Any, cov: Any, threshold: float, side: float
) -> LinearPassage | None:
    """The law, or ``None`` for a path or a population it does not cover
    (a parameter that is 0 for every unit)."""
    from .path_models import LinearPath_, LloydLipowPath_, LogarithmicPath_

    names = {
        LinearPath_: "Linear",
        LogarithmicPath_: "Logarithmic",
        LloydLipowPath_: "LloydLipow",
    }
    name = names.get(type(path_model))
    if name is None:
        return None
    mean, cov = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float)
    shift = mean - np.array([threshold, 0.0])
    finite = np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))
    spread = np.diag(cov) > 0
    if not finite or not spread.any() or not np.all(spread | (shift != 0)):
        return None
    return LinearPassage(name, mean, cov, threshold, side)
