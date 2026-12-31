r"""The best Weibull with an offset among those with a shape of 1 or more.

With a shape below 1 the density of a Weibull grows without end at its origin,
so with an offset the likelihood has no highest point (:mod:`.no_ceiling`).
With a shape of 1 or more it always has one, on failures at known ages and
units with any censoring, or with late entry, if no unit is known to have
failed before the first failure at a known age and a failure or a running unit
is later than it. It is the highest of

- the peaks of the likelihood with a shape above 1 (:mod:`.offset_profile`
  finds them all);
- the best *Exponential* with an offset, the Weibull with a shape of 1; and
- the best *Gumbel*, the law that a Weibull tends to as its offset runs off.

(``docs/proofs/offsets_mixtures.rst``, Theorem 11a.) Where a unit is known to
have failed by an age before the first failure at a known one, as on
inspection data, there is a highest point over every shape or it is the best
Gumbel's (Theorem 10b). So a peak that is higher
than the last two is the best of all of these Weibulls, and where there is no
peak, or a lower one, one of the last two is.

A peak can have a shape below 1 itself, where units were found failed. Where it
is above the last two no Weibull with a shape of 1 or more fits better than it,
and it is not one of these.

The best Exponential
--------------------
Without units found failed its offset is at the first failure and its rate is
the ``R`` failures over the total time ``S`` from there (:mod:`.offset_proof`):
its log-likelihood is ``R (log(R / S) - 1)``. With such units it is fitted, and
the fit says how far from the best it can be.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from surpyval.utils.enclosures import iv_log, trusted
from surpyval.utils.no_maximum import NoFiniteMaximumError

from .concave import family_of
from .offset_profile import _Data, _read, far_out

#: What the best of these laws is compared with
SHAPES = "all offset Weibulls with a shape (beta) of 1 or more"


class Edge(NamedTuple):
    """The better of the two laws at the edges of the Weibulls with an offset
    and a shape of 1 or more."""

    #: ``"Exponential"`` or ``"Gumbel"``
    name: str
    #: The least and the most that its highest log-likelihood is
    least: float
    most: float
    #: Whether no Weibull of any shape is better than both it and every peak:
    #: where the first known failure is not at a known age
    of_all: bool = False


def best_edge(dist: Any, data: Any, hr: float = 1.0) -> "Edge | None":
    """The better of the best Exponential with an offset and the best Gumbel
    on ``data``: no Weibull (``dist``) with an offset and a shape of 1 or more
    is better than both it and every peak. ``None`` for another family, and
    where that is not known of the data. (Where the first failure is known by
    an age alone it is the best Gumbel, and that is so of every shape.)

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.offset_shapes import (
    ...     best_edge,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35])
    >>> edge = best_edge(Weibull, data)
    >>> edge.name, round(edge.most, 3)
    ('Exponential', -36.202)
    """
    if family_of(dist) != "Weibull_" or not trusted():
        return None
    known = _read(dist, data, hr)
    if known is None:
        return None
    gumbel = Edge("Gumbel", *far_out(known), known.rows.bounded)
    if gumbel.of_all:
        # (an Exponential is one of the Weibulls whose peaks are known)
        return gumbel if gumbel.most < np.inf else None
    found = [gumbel, _exponential(known, data)]
    if not all(edge.most < np.inf for edge in found):
        return None
    return max(found, key=lambda edge: edge.most)


def _exponential(known: _Data, data: Any) -> Edge:
    rows = known.rows
    if np.any(rows.kind == -1) or rows.pairs is not None:
        return _fitted_exponential(data)
    R = rows.failures
    total = (rows.d.clip(low=0.0) * rows.n).sum()
    top = R * (iv_log(R / total) - 1.0) + known.rest()
    return Edge("Exponential", float(top.lo), float(top.hi))


def _fitted_exponential(data: Any) -> Edge:
    # (imported here: it imports the fitters)
    from surpyval import Exponential
    from surpyval.univariate.parametric._weighted import searched_neg_ll
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import ignoring_warnings
    from surpyval.utils.weights import mean_weight

    try:
        with quiet_maximum_warnings(), ignoring_warnings():
            model = Exponential._fit_from_surpyval_data(data, offset=True)
    except NoFiniteMaximumError:
        # (its own fit refuses some data that have a best one, by the count of
        # the ages at which units are known to have failed)
        return Edge("Exponential", -np.inf, np.inf)
    if model.maximum != "verified" or model.maximum_gap is None:
        return Edge("Exponential", -np.inf, np.inf)
    # (a model states both with the weights as given, and here they are scaled
    # to a mean of 1)
    top = -searched_neg_ll(model)
    gap = float(model.maximum_gap) / mean_weight(data.n, data.w)
    # (and the rounding of a sum of so many terms)
    gap += 1e-12 * max(1.0, abs(top), data.n.sum())
    return Edge("Exponential", top - gap, top + gap)
