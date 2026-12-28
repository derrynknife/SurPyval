"""What the units of a fit with weights do not tell of (#2500).

The robust covariance comes from the units' scores. One unit alone in its
group has a score of 0 at the estimates, whatever its age: its group's
coefficient fits it exactly. So nothing shows how much that coefficient
varies, and the sandwich has far too small a variance for it.

Such a direction ``v`` of the parameters is one in which every score is 0. A
quantity with the gradient ``d`` has all of its variance in the sandwich
where ``d'v = 0`` for each of them. Of the others nothing is known. ``d'v``
does not depend on the parameters it is written in.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

#: The share of its standard error that a quantity must have in a direction
#: of which nothing is told, to have none. A share ``s`` that is missing makes
#: a standard error too small by ``s**2 / 2`` of itself: 0.5% here. So an
#: average over many units, one of them alone in its group, keeps its bounds.
TOUCHES = 0.1


class Untold(NamedTuple):
    """The directions of which no unit tells: the columns of ``ways``, each
    one standard error long by the ``bread``, the inverse information."""

    ways: npt.NDArray
    bread: npt.NDArray

    def touched(self, gradient: npt.ArrayLike) -> npt.NDArray:
        """Whether a quantity with this ``gradient`` (over the last axis)
        rests on one of them, a truth for each."""
        d = np.asarray(gradient, dtype=float)
        size = np.sqrt(np.einsum("...i,ij,...j->...", d, self.bread, d))
        return np.any(np.abs(d @ self.ways) > TOUCHES * size[..., None], -1)

    def through(self, J: npt.NDArray) -> Untold:
        """The same for other parameters, of which ``J`` is the derivative in
        these."""
        return Untold(J @ self.ways, J @ self.bread @ J.T)


class _KnownInPart(np.ndarray):
    """A covariance that carries its :class:`Untold` to where a gradient is
    known. (What is computed from it carries none.)"""

    untold: Untold | None = None

    def __array_finalize__(self, obj: Any) -> None:
        self.untold = None


def with_untold(cov: npt.NDArray, untold: Untold | None) -> npt.NDArray:
    """``cov`` with what it does not tell of; as it is where that is None."""
    if untold is None:
        return cov
    out = np.array(cov, dtype=float).view(_KnownInPart)
    out.untold = untold
    return out


def untold_of(cov: Any) -> Untold | None:
    """What :func:`with_untold` gave ``cov``."""
    return getattr(cov, "untold", None)


def known_part(cov: npt.NDArray) -> npt.NDArray:
    """``cov`` to show: ``nan`` in the rows and columns of the parameters
    that rest on what is not told."""
    untold = untold_of(cov)
    if untold is None:
        return cov
    out = np.array(cov, dtype=float, subok=False)
    at = untold.touched(np.eye(len(out)))
    out[at, :] = np.nan
    out[:, at] = np.nan
    return out


def carried(cov: npt.NDArray, J: npt.NDArray) -> npt.NDArray:
    """``cov`` in other parameters, of which ``J`` is the derivative in its
    own, with what it does not tell of."""
    untold = untold_of(cov)
    out = J @ np.asarray(cov) @ J.T
    return with_untold(out, None if untold is None else untold.through(J))
