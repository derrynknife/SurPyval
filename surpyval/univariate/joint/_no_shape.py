"""The accelerated joint model's likelihood as the Weibull's shape goes to 0.

Write the marker's effects, the covariates' coefficients and ``log alpha`` of
a model of shape ``s`` as ``zeta / s``, ``gamma / s`` and ``a / s``. The
cumulative hazard of an item whose log ageing rate is then ``r(u) / s`` at age
``u`` (``r`` its covariates' part and its marker's) is

    H(t) = exp(s log int_0^t exp(r(u) / s) du - a),

and as ``s`` goes to 0 it goes to ``exp(max_(u <= t) r(u) - a)``: the item
fails when ``r`` first reaches a level of its own, and how long it has run
counts for nothing. No Weibull's joint model is that one. The likelihood has a
limit there, and on a few items, or of items whose markers tell their failures
apart, the limit can be higher than any model's.

A search in ``log alpha``, ``log beta``, ``gamma`` and ``zeta`` does not find
that out. The way there is a curve on which three of them grow as ``1 / s``,
and it stalls on it. In :class:`Straight`'s coordinates it is a straight line.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

from ._likelihood import Layout

#: The smallest shape that the likelihood is worked out at, and the largest
#: that is a small one.
_LEAST = 0.005
_SMALL = 0.05
#: How large ``log alpha`` may be there (``alpha`` is a double: 709).
_LARGEST_LOG = 600.0


@dataclass(frozen=True)
class Straight:
    """The search's vector of ``layout`` with its ``log alpha``, ``gamma``
    and ``zeta`` times ``s / (1 + s)``, ``s`` the shape: as they are for a
    large shape, and finite as it goes to 0. With ``shape``, that is held
    there, and the vector has no entry for it."""

    layout: Layout
    shape: float | None = None

    @staticmethod
    def of(layout: Layout) -> bool:
        """Whether ``layout`` is of a model that has such a limit: the
        accelerated one, of one cause of failure. (With several causes each
        shape may run to 0 while the others stay, which these coordinates
        do not cover: such a fit is not looked at for the limit, and
        :func:`warn_small_shapes` names the cause.)"""
        return layout.survival == "AFT" and layout.n_causes == 1

    @property
    def _at(self) -> int:
        """The place of ``log beta``; ``log alpha`` is before it, and the
        coefficients and effects are all that is after it."""
        layout = self.layout
        return (
            layout.P + layout.n_shifts + layout.n_spread + layout.n_markers + 1
        )

    def to_u(self, v: Any) -> Any:
        """The search's vector at ``v`` of these."""
        at = self._at
        if self.shape is None:
            log_shape = v[at]
            after = v[at + 1 :]
        else:
            log_shape = np.log(self.shape)
            after = v[at:]
        grown = 1.0 + anp.exp(-log_shape)
        return anp.concatenate(
            [
                v[: at - 1],
                anp.array([v[at - 1] * grown, log_shape]),
                after * grown,
            ]
        )

    def from_u(self, u: npt.NDArray) -> npt.NDArray:
        """These of the search's vector ``u`` (at its own shape: with
        ``shape``, the way of ``u`` to that one is along the line)."""
        u = np.asarray(u, dtype=float)
        at = self._at
        share = 1.0 / (1.0 + np.exp(-u[at]))
        own = [] if self.shape is not None else [u[at]]
        return np.concatenate(
            [u[: at - 1], [u[at - 1] * share], own, u[at + 1 :] * share]
        )

    def small_shapes(self, u: npt.NDArray) -> list:
        """Three small shapes, each half of the last, to work out the limit
        by on the way to it from the search's vector ``u``: the least is
        :data:`_LEAST`, or the least that ``alpha`` is a double at. Empty
        where that is not small."""
        a = abs(float(self.from_u(u)[self._at - 1]))
        least = max(_LEAST, a / _LARGEST_LOG)
        return [4.0 * least, 2.0 * least, least] if least <= _SMALL else []


def limit_of(values: list) -> float | None:
    """The limit of the log-likelihood as the shape goes to 0 from its
    highest at each of three (:meth:`Straight.small_shapes`): it is in
    proportion to the shape by then, so that is on the line through the last
    two. ``None`` where it does not rise all the way there."""
    if not np.all(np.isfinite(values)) or not np.all(np.diff(values) > 0):
        return None
    return float(2.0 * values[-1] - values[-2])


def warn_small_shapes(
    layout: Layout, u: npt.NDArray, maximum: str, causes: list | None
) -> None:
    """Warn of the ``causes`` of an accelerated model whose shape is next to
    0 where a search that did not reach a maximum ended, ``u``: the limit is
    worked out for a model of one cause only (:meth:`Straight.of`)."""
    if maximum != "unverified" or causes is None or layout.survival != "AFT":
        return
    shapes = np.asarray(layout.unpack(np.asarray(u))["beta"], dtype=float)
    small = [
        f"{cause!r} ({shape:.3g})"
        for cause, shape in zip(causes, shapes.reshape(-1))
        if shape < _SMALL
    ]
    if not small:
        return
    warnings.warn(
        "The search ended with the Weibull shape beta next to 0 for failure "
        f"mode(s) {', '.join(small)}. The likelihood may have no finite "
        "maximum: it can go on rising as that shape goes to 0, where the "
        "mode fails an item when its marker reaches a level of its own, "
        "whatever its age. That mode's alpha, beta and effects then mean "
        "nothing by themselves. To see whether it is so, fit the mode by "
        "itself, with the other modes' failures as items still running "
        "(c=1): that fit works out the limit. Or fit WeibullJointPH, in "
        "which the marker multiplies the hazard.",
        stacklevel=caller_stacklevel(),
    )
