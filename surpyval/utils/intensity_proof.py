"""Proof that a fitted intensity is the maximum of its likelihood
(:mod:`surpyval.utils.maximum_proof`), for the processes whose
log-likelihood is concave.

The log intensity of a Crow-AMSAA or Duane process, per unit of the log of
the age, is ``a + b v`` with ``v`` that log, and of a Cox-Lewis process,
per unit of the age, with ``v`` the age. An event at a known time adds
``a + b v``, and the time an item was watched takes away the integral of
its exponential, which is convex. So the log-likelihood is concave in
``(a, b)``, and in the coefficients of a proportional intensity, which add
to ``a``. A count over an interval adds the log of such an integral, which
is not, so data with one are not proven here; nor are items that are in the
data only because they failed."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import autograd.numpy as anp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    cox_lewis_coordinates,
    crow_amsaa_coordinates,
    duane_coordinates,
    flat_of,
    prove_in,
    with_coefficients,
)

_WHERE = "surpyval.recurrent.parametric."
#: By the module and the name of the class: a process of the user's own can
#: have any intensity.
_PROCESSES = {
    (_WHERE + "crow_amsaa", "CrowAMSAA"): crow_amsaa_coordinates,
    (_WHERE + "duane", "Duane"): duane_coordinates,
    (_WHERE + "cox_lewis", "CoxLewis"): cox_lewis_coordinates,
}
#: The pieces of a split of the data (``split_for_nhpp_likelihood``) that
#: the log-likelihood is not concave with.
_NOT_CONCAVE = ("x_left", "x_i_l", "sel_to", "gap_to")


def _coordinates(dist: Any, split: dict, k_coef: int) -> "Coordinates | None":
    """The coordinates in which the log-likelihood of the process ``dist``,
    with ``k_coef`` proportional coefficients, is concave on the data
    ``split``; ``None`` where none are known."""
    base = _PROCESSES.get((type(dist).__module__, type(dist).__name__))
    if base is None or any(np.size(split[key]) for key in _NOT_CONCAVE):
        return None
    return with_coefficients(base, 2, k_coef, scaled=False)


def _covariates_of(Z: NDArray, split: dict) -> "dict[str, NDArray]":
    """The covariates ``Z`` of the rows of each piece of ``split``."""
    masks = {"o": "mask_o", "right": "mask_right", "left": "mask_left"}
    masks["i"] = "mask_i"
    pieces = {
        key: Z[split[mask]] if split[mask].any() else np.zeros((1, Z.shape[1]))
        for key, mask in masks.items()
    }
    pieces["sel"] = Z[split["sel_idx"]]
    pieces["gap"] = Z[split["gap_idx"]]
    return pieces


def prove_intensity(
    dist: Any,
    data: Any,
    params: ArrayLike,
    Z: "ArrayLike | None" = None,
    held: Sequence[int] = (),
) -> "tuple[NDArray, float | None] | None":
    """The parameters proven to maximise the likelihood of the process
    ``dist`` on ``data`` (an ``EventHistoryData``), from ``params``, where a
    search stopped, and the most that the log-likelihood can be below its
    maximum there: ``(params, gap)``.

    ``gap`` is ``None``, and the parameters as given, where the likelihood
    is concave and no maximum could be proven: there is none, but for
    likelihoods so flat that rounding hides it. The result is ``None`` where
    the likelihood is not known to be concave, and nothing can be said.

    For a proportional intensity ``Z`` are the covariates of the rows, and
    ``params`` ends with their coefficients. ``held`` are the positions of
    the parameters that are not estimated (an aliased coefficient, at 0).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import CrowAMSAA
    >>> from surpyval.utils.intensity_proof import prove_intensity
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [3, 9, 14, 21, 25], [0, 0, 0, 0, 1]
    >>> data = handle_xicn(x, None, c, None)
    >>> params, gap = prove_intensity(CrowAMSAA, data, [5.0, 1.0])
    >>> model = CrowAMSAA.fit(x, c=c)
    >>> near = np.allclose(params, model.params, rtol=1e-3)
    >>> bool(near), bool(gap < 1e-6)
    (True, True)
    """
    from surpyval.recurrent.parametric.nhpp_fitter import nhpp_log_likelihood

    params = np.asarray(params, dtype=float)
    split = data.split_for_nhpp_likelihood()
    known = _coordinates(dist, split, params.size - 2)
    if known is None:
        return None
    pieces = None
    if Z is not None:
        pieces = _covariates_of(np.asarray(Z, dtype=float), split)
    powers = known.positive != ()

    def cif(t: Any, *of: Any) -> Any:
        if not powers:
            return dist.cif(t, *of)
        # Age 0 for the power laws: no events by then, whatever the
        # parameters. As a power its slope is 0 times infinity.
        started = t > 0
        since = dist.cif(np.where(started, t, 1.0), *of)
        return anp.where(started, since, 0.0)

    def neg_ll(p: Any) -> Any:
        eta = None
        if pieces is not None:
            eta = {key: anp.dot(rows, p[2:]) for key, rows in pieces.items()}
        return -nhpp_log_likelihood(
            lambda t: cif(t, p[0], p[1]),
            lambda t: dist.log_iif(t, p[0], p[1]),
            split,
            eta,
        )

    equations = [known.held[i](params[i]) for i in held if i in known.held]
    if len(equations) < len(held):
        return None
    proven = prove_in(
        neg_ll,
        (known.to, known.back, known.positive),
        flat_of(params.size, equations),
        params,
    )
    if proven is None or not proven[0].holds:
        return params, None
    values = np.array(proven[1], dtype=float)
    values[list(held)] = params[list(held)]
    return values, proven[0].short_by
