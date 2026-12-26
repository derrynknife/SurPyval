"""The instants at which transitions have a mass of their own (the counts
of a distribution on counts, a mass at 0, an exact time), for the forward
equations of :mod:`surpyval.multistate._forward`.

At such an instant :math:`c` a unit makes at most one move: the matrix of
the step is :math:`M_c = I + dA_c`, with :math:`dA_c[a, b]` the discrete
hazard at :math:`c` of the transition from ``a`` to ``b`` and minus their
sum on the diagonal, as in ``DiscreteTimeMultiState`` and in the
competing-risks models (#1781). Where the hazards out of a state add to
more than 1, every unit in it leaves, in proportion to them. Between the
instants the continuous hazards are solved as they are."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks._ties import Cause, describe
from surpyval.utils.warnings import ignoring_warnings

#: The most counts a prediction steps over.
MOST_COUNTS = 2**20
#: The time just before 0: the start of a unit that was there before any
#: move could be made.
BEFORE_ZERO = float(np.nextafter(0.0, -1.0))


def _all_atoms(model: Any) -> bool:
    """Whether the model has nothing but masses."""
    import surpyval

    if model is surpyval.InstantlyOccurs:
        return True
    dist = getattr(model, "dist", None)
    return bool(getattr(dist, "_on_counts", False)) or dist in (
        surpyval.FixedEventProbability,
        surpyval.ExactEventTime,
    )


class Jumps:
    """The masses of the transitions ``models`` (from ``frm`` to ``to``,
    of ``k`` states) that have any."""

    def __init__(
        self,
        models: Sequence[Any],
        causes: dict[int, Cause],
        frm: npt.NDArray,
        to: npt.NDArray,
        k: int,
    ) -> None:
        self.models = models
        self.causes = causes
        self.frm = frm
        self.to = to
        self.k = k
        #: The transitions that have nothing but masses, whose hazards are
        #: not asked for (an exact time has none to give).
        self.pure = frozenset(h for h in causes if _all_atoms(models[h]))

    @classmethod
    def of(
        cls,
        models: Sequence[Any],
        frm: npt.NDArray,
        to: npt.NDArray,
        k: int,
    ) -> Jumps | None:
        """The :class:`Jumps` of the models, ``None`` where no one of them
        has a mass."""
        causes = {h: describe(m) for h, m in enumerate(models)}
        causes = {h: c for h, c in causes.items() if c.atomic}
        return cls(models, causes, frm, to, k) if causes else None

    def times(self, s: float, end: float) -> npt.NDArray:
        """The instants in ``(s, end]``. A start just below 0
        (:data:`BEFORE_ZERO`) takes the mass at 0 in."""
        found = [np.empty(0)]
        for cause in self.causes.values():
            found.append(cause.points)
            if cause.first is None:
                continue
            low = cause.first + max(np.floor(s - cause.first), 0.0)
            high = min(cause.last, end)
            if high - low >= MOST_COUNTS:
                raise ValueError(
                    "A transition on counts takes one step a count, and "
                    f"there are more than {MOST_COUNTS} counts between "
                    f"s = {s:g} and t = {end:g}. Ask at earlier times or "
                    "from a later start 's', or fit with the times in a "
                    "coarser unit."
                )
            if high >= low:
                found.append(low + np.arange(np.floor(high - low) + 1.0))
        at = np.unique(np.concatenate(found))
        return at[(at > s) & (at <= end)]

    def _hazard(self, h: int, c: npt.NDArray) -> npt.NDArray:
        """Transition ``h``'s discrete hazard at the instants ``c``."""
        cause = self.causes[h]
        out = np.zeros(c.size)
        point = np.isin(c, cause.points)
        count = cause.counts(c) & ~point
        if count.any():
            with np.errstate(all="ignore"), ignoring_warnings():
                found = np.ravel(self.models[h].hf(c[count])).astype(float)
            # (where a hazard cannot be computed, far in a tail, it is
            # held at the last one that could)
            known = np.where(np.isfinite(found), np.arange(found.size), 0)
            held = found[np.maximum.accumulate(known)]
            out[count] = np.where(np.isfinite(held), held, 1.0)
        if point.any():
            out[point] = cause.masses(c[point])[0]
        return np.clip(out, 0.0, 1.0)

    def at_zero(self) -> bool:
        """Whether a transition has a mass at 0."""
        return bool(self.times(BEFORE_ZERO, 0.0).size)

    def matrices(self, c: npt.NDArray) -> npt.NDArray:
        """``(len(c), K, K)``: :math:`I + dA_c` at the instants ``c``."""
        dA = np.zeros((c.size, self.k, self.k))
        for h in self.causes:
            dA[:, self.frm[h], self.to[h]] = self._hazard(h, c)
        total = dA.sum(axis=2)
        dA /= np.maximum(total, 1.0)[:, :, None]
        diagonal = np.arange(self.k)
        dA[:, diagonal, diagonal] = 1.0 - np.minimum(total, 1.0)
        return dA

    def continuous(
        self, H: npt.NDArray, t: npt.NDArray, rate: bool
    ) -> npt.NDArray:
        """The cumulative hazards ``H`` (the hazards, with ``rate``) at the
        times ``t`` without the masses, in place: nothing for a transition
        in ``pure``, and a mass at 0 taken out of another's."""
        for h, cause in self.causes.items():
            if h in self.pure:
                H[:, h] = 0.0
            elif not rate and cause.points.size:
                at_zero = cause.masses(np.zeros(1))[0][0]
                after = t >= 0
                with np.errstate(divide="ignore"):
                    jump = -np.log1p(-at_zero)
                H[after, h] = np.maximum(H[after, h] - jump, 0.0)
        return H
