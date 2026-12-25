"""``Parametric.log_likelihood_at``: the log-likelihood of a model's data
at any parameter values."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def log_likelihood_at(
    model: Any,
    params: npt.ArrayLike,
    gamma: npt.ArrayLike | None,
    relative: bool,
) -> float | npt.NDArray:
    """See :meth:`Parametric.log_likelihood_at`."""
    # (refuses a model with no data, as ``neg_ll`` does)
    fitted = float(model.log_likelihood)
    model._ensure_surv_data()
    rows = np.asarray(params, dtype=float)
    if rows.ndim not in (1, 2):
        raise ValueError(
            "'params' must be one set of parameters, or an array with one "
            f"set a row; got an array of {rows.ndim} dimensions."
        )
    sets = np.atleast_2d(rows)
    offsets: list = [None] * len(sets)
    if gamma is not None:
        given = np.asarray(gamma, dtype=float)
        if given.ndim > 1 or given.size not in (1, len(sets)):
            raise ValueError(
                "'gamma' must be one offset, or one for each of the "
                f"{len(sets)} sets of parameters; got {given.size}."
            )
        offsets = list(np.broadcast_to(given.ravel(), len(sets)))
    out = np.empty(len(sets))
    for k, (row, offset) in enumerate(zip(sets, offsets)):
        try:
            # (its order, and its checks of every value's range)
            at = model.with_params(row, gamma=offset)
        except ValueError as error:
            if rows.ndim == 1:
                raise
            raise ValueError(f"Row {k} of 'params': {error}") from error
        with np.errstate(all="ignore"):
            out[k] = -float(
                model.dist._neg_ll_func(
                    model.surv_data,
                    *at.params,
                    at.gamma,
                    at.f0,
                    at.lfp_p,
                    hr=model.hr,
                )
            )
    if relative:
        out -= fitted
    return float(out[0]) if rows.ndim == 1 else out
