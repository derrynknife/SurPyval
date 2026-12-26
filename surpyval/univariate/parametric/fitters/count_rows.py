"""A ``Discretize`` of a family, read as interval data of that family.

``Discretize(F)`` is the law of ``K = ceil(T)`` with ``T`` from ``F``, on the
same parameters. A count of ``k`` is a ``T`` in ``(k - 1, k]``, and

    P(K = k) = F(k) - F(k - 1),    R_K(k) = R(k)

at every whole ``k``. A unit still running at ``k``, one found failed by
``k``, a failure between two counts and a window all ask of ``K`` what they
ask of ``T``, as their ends are whole numbers (the fit refuses others). So the
two log-likelihoods are one function of the parameters, on every kind of row,
and whatever is proven of ``F`` on interval data holds for ``Discretize(F)``
as it stands:

- *there is a maximum, or none* (``_maximum_exists``, and
  ``_truncated_maximum`` with windows), with each count read as its range;
- *the coordinates* in which the log-likelihood is concave (``concave``), for
  the families that have them for intervals. A count is never an exact
  failure: a family whose proof is for exact failures alone (a Gamma, an
  InverseGaussian, a Gompertz) leaves its ``Discretize`` with none;
- *a ceiling of the family's own* (``_ceiling_above_fit``), on
  :func:`as_ranges`;
- *a limited share* (``share_proof``), on :func:`as_ranges`.

*Zeros* (``zi=True``) are the counts of 0. A count of 1 is then a unit that
was not a zero, but the range ``(0, 1]`` of ``F`` with zeros is read as one
that may have been. So the zeros are split off first, while the counts are
still counts, and what is left is read as ranges.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def continuous_law(dist: Any) -> Any:
    """The family that ``dist`` is a ``Discretize`` of, or ``None`` where
    it is not one.

    Examples
    --------
    >>> from surpyval import Discretize, Weibull
    >>> from surpyval.univariate.parametric.fitters.count_rows import (
    ...     continuous_law,
    ... )
    >>> continuous_law(Discretize(Weibull)) is Weibull
    True
    >>> continuous_law(Weibull) is None
    True
    """
    from surpyval.univariate.parametric.distributions.discretize import (
        DiscretizedFitter,
    )

    # (that very class: another could give its functions another meaning)
    return dist.dist if type(dist) is DiscretizedFitter else None


def as_ranges(data: Any, keep: "npt.NDArray | None" = None) -> Any:
    """``data`` (a ``SurpyvalData`` of counts from 1) with each count of
    ``k`` as the interval ``(k - 1, k]``, or for ``k = 1`` as a unit found
    failed by 1: the continuous law's data. The rows that ``keep`` marks (the
    zeros of a fit with them) stay as they are.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.count_rows import (
    ...     as_ranges,
    ... )
    >>> data = as_ranges(SurpyvalData([1, 4, 6], c=[0, 0, 1]))
    >>> data.x_l, data.x_il, data.x_ir, data.x_r
    (array([1.]), array([3.]), array([4.]), array([6.]))
    """
    from surpyval.utils.surpyval_data import SurpyvalData

    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    count = c == 0 if keep is None else (c == 0) & ~keep
    first = count & (high <= 1.0)
    between = count & ~first
    w = data.likelihood_weights
    return SurpyvalData(
        np.column_stack([np.where(between, high - 1.0, low), high]),
        np.where(first, -1, np.where(between, 2, c)),
        data.n,
        data.t,
        w=w,
        group_and_sort=False,
    )
