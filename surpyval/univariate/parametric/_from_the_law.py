"""The quantiles, moments and entropy of a law of the user's own, found from
its own functions, where a family's formulas for them are not its (#2360)."""

from collections.abc import Callable
from copy import copy
from typing import Any

import numpy as np

from surpyval.utils.numeric import solve_increasing
from surpyval.utils.own_law import _alone

from .distributions.custom_distribution import CustomDistribution


def _placed(law: Any, params: Any) -> Any:
    """``law``, with the ends of its support at ``params`` where they are
    parameters (a Uniform's)."""
    if not np.any(np.isnan(np.asarray(law.support, dtype=float))):
        return law
    placed = copy(law)
    placed.support = law._support_edges(*params)
    return placed


def _each(one: Callable[..., Any]) -> Callable[..., Any]:
    """``one``, which takes parameters that are numbers, for arrays of them
    too: once for each."""

    def of_arrays(self: Any, first: Any, *params: Any) -> Any:
        if all(np.ndim(p) == 0 for p in (first, *params)):
            return one(self, first, *params)
        return np.vectorize(lambda *p: one(self, *p), otypes=[float])(
            first, *params
        )

    return of_arrays


class FromTheLaw:
    """The methods of a ``CustomDistribution`` that find the quantiles and
    the moments from ``Hf``, ``sf`` and ``ff`` alone, for arrays of
    parameters too, and the entropy."""

    Hf: Any
    from_params: Any
    support: Any

    # (without the look at whose law it is, as this one's is meant)
    _of_numbers = _alone(vars(CustomDistribution)["qf"])
    _moment_of_numbers = _alone(vars(CustomDistribution)["moment"])
    _scalar_fn = vars(CustomDistribution)["_scalar_fn"]
    _broadcast_Hf = vars(CustomDistribution)["_broadcast_Hf"]
    _invert_Hf_together = vars(CustomDistribution)["_invert_Hf_together"]
    _doubled = vars(CustomDistribution)["_doubled"]
    _invert_Hf = vars(CustomDistribution)["_invert_Hf"]

    def qf(self, u: Any, *params: Any) -> Any:
        r"""The quantiles: the ``x`` with :math:`H(x) = -\ln(1 - u)`."""
        if all(np.ndim(p) == 0 for p in params):
            return _placed(self, params)._of_numbers(u, *params)
        if np.any(np.isnan(np.asarray(self.support, dtype=float))):
            return np.vectorize(self.qf, otypes=[float])(u, *params)
        u, *given = np.broadcast_arrays(u, *params)
        flat = [np.ravel(np.asarray(p, dtype=float)) for p in given]
        chance = np.ravel(np.asarray(u, dtype=float))
        lo, hi = (float(v) for v in self.support)
        with np.errstate(all="ignore"):
            target = -np.log1p(-chance)
        inside = (chance > 0) & (chance < 1)
        inside &= np.all([np.isfinite(p) for p in flat], axis=0)
        out = np.where(chance == 0, lo, np.where(chance == 1, hi, np.nan))
        todo = np.flatnonzero(inside)
        out[todo] = solve_increasing(
            lambda x, sel: (
                self.Hf(x, *(p[todo[sel]] for p in flat)) - target[todo[sel]]
            ),
            todo.size,
            lo,
            hi,
        )
        return out.reshape(u.shape)

    @_each
    def moment(self, m: int, *params: Any) -> Any:
        """The ``m``-th raw moment, integrated from the survival function."""
        return _placed(self, params)._moment_of_numbers(m, *params)

    def mean(self, *params: Any) -> Any:
        """The mean, the first raw moment."""
        return self.moment(1, *params)

    @_each
    def entropy(self, *params: Any) -> Any:
        r"""The differential entropy, :math:`-\int f \log f\,dt`, by
        quadrature."""
        from ._hazard_ratio import _entropy_by_quadrature

        return _entropy_by_quadrature(self.from_params(list(params)))


#: Up to where a sum over the counts is taken one by one, as a power of 2
_BLOCKS = 17

#: How near ``1 - u`` or ``u`` the chance at a count has to be to be it
_AT_IT = 1e-12


class FromTheLawOfCounts:
    """The same of a law of counts, from ``sf``, ``ff`` and their logs."""

    sf: Any
    log_sf: Any
    log_ff: Any
    support: Any

    def qf(self, u: Any, *params: Any) -> Any:
        r"""The smallest count ``k`` with :math:`F(k) \geq u`, by a search
        that doubles its range and then halves it."""
        chance, *given = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (u, *params))
        )
        first, last = (float(v) for v in self.support)
        with np.errstate(all="ignore"):
            # (compared by the log of the smaller of the two chances)
            low = chance <= 0.5
            target = np.where(low, np.log(chance), np.log1p(-chance))
        slack = _AT_IT * np.maximum(1.0, np.abs(target))

        def reached(k: Any) -> Any:
            with np.errstate(all="ignore"):
                return np.where(
                    low,
                    self.log_ff(k, *given) >= target - slack,
                    self.log_sf(k, *given) <= target + slack,
                )

        inside = (chance > 0) & (chance < 1)
        inside &= np.all([np.isfinite(p) for p in given], axis=0)
        under = np.full(chance.shape, first)
        over = np.full(chance.shape, first + 1.0)
        width = 1.0
        while np.any(more := inside & (over < last) & ~reached(over)):
            under = np.where(more, over, under)
            width *= 2.0
            over = np.where(more, np.minimum(first + width, last), over)
        while np.any(wide := inside & np.isfinite(over) & (over - under > 1)):
            middle = np.floor(under + 0.5 * (over - under))
            if not np.any(wide & (middle > under) & (middle < over)):
                break  # (counts that a double does not tell apart)
            there = reached(middle)
            over = np.where(wide & there, middle, over)
            under = np.where(wide & ~there, middle, under)
        at_first = inside & reached(under)
        over = np.where(at_first, under, over)
        out = np.where(chance == 0, self._least(given), np.nan)
        out = np.where(chance == 1, last, out)
        return np.where(inside, over, out)[()]

    def _least(self, params: Any) -> Any:
        """The least count there can be: the one after the start of the
        support, where nothing fails at that."""
        first = float(self.support[0])
        with np.errstate(all="ignore"):
            none = (
                np.asarray(
                    self.sf(np.full(np.shape(params[0]), first), *params)
                )
                >= 1
            )
        return np.where(none, first + 1.0, first)

    @_each
    def moment(self, m: int, *params: Any) -> Any:
        r"""The ``m``-th raw moment,
        :math:`s^m + \sum_{k \geq s} ((k + 1)^m - k^m) R(k)` from the start
        ``s`` of the support: count by count as far as :math:`2^{17}`, and
        beyond that by how the sum from each power of 2 to the next goes on
        (infinite where it does not fall)."""
        if m == 0:
            return 1.0
        first, last = (float(v) for v in self.support)
        total, before = first**m, np.inf
        for block in range(_BLOCKS):
            low = first + (0.0 if block == 0 else 2.0**block)
            k = np.arange(low, min(first + 2.0 ** (block + 1), last))
            if not k.size:
                return total
            with np.errstate(all="ignore"):
                left = np.asarray(self.sf(k, *params), dtype=float)
            part = float(np.sum(((k + 1.0) ** m - k**m) * left))
            total += part
            falls = part / before if before > 0 else 0.0
            if block > 3 and part <= 1e-16 * abs(total):
                return total
            before = part
        return total + part * falls / (1.0 - falls) if falls < 1 else np.inf

    def mean(self, *params: Any) -> Any:
        """The mean, the first raw moment."""
        return self.moment(1, *params)
