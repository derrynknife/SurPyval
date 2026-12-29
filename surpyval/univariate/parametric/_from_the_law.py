"""The quantiles, moments and entropy of a law of the user's own, found from
its own functions, where a family's formulas for them are not its (#2360)."""

from collections.abc import Callable
from copy import copy
from typing import Any

import numpy as np

from surpyval.utils.numeric import solve_increasing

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

    _of_numbers = vars(CustomDistribution)["qf"]
    _moment_of_numbers = vars(CustomDistribution)["moment"]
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
