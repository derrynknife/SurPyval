"""The data of a distribution's fit, carried to a limit of its family that
is another family of the package's on a transformed time, for the
likelihood-ratio searches (``dist._lr_limit_nlls``).

A limit known this way is fitted to the same data, changed in time by a
monotone map: the shifted Poisson a NegativeBinomial tends to as ``r``
grows is a Poisson on ``x - 1``; the Frechet law an ExpoWeibull tends to
as ``mu`` grows is a largest extreme value law of ``log x``. The limit's
negative log-likelihood on the times is its fit's on the mapped times
plus the log of the map's derivative at each exact time (the density's
change of variable); a censored or truncated time has a probability,
which the map keeps.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def plain_likelihood(dist: Any, neg_ll: Any, params: Any, data: Any) -> bool:
    """Whether the searches' likelihood ``neg_ll`` at ``params`` is the
    distribution's own of ``data``, with no offset, zero inflation,
    limited failure population or hazard ratio: only then is a limit
    fitted to ``data`` the limit of that likelihood."""
    if data is None or not hasattr(data, "x"):
        return False
    try:
        with np.errstate(all="ignore"):
            own = float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0))
            theirs = float(neg_ll(np.asarray(params, dtype=float)))
    except (TypeError, ValueError, ArithmeticError):
        return False
    return bool(
        np.isfinite(own) and abs(own - theirs) <= 1e-9 * max(1.0, abs(own))
    )


def mapped(data: Any, g: Any, increasing: bool) -> Any:
    """``data`` (``SurpyvalData``) with its times mapped by ``g``, a
    monotone function: a decreasing one turns right censoring into left
    and swaps the ends of a window or a truncation interval."""
    from surpyval.utils.surpyval_data import SurpyvalData

    x = np.asarray(data.x, dtype=float)
    c = np.asarray(data.c)
    n = np.asarray(data.n)
    t = np.asarray(data.t, dtype=float)
    with np.errstate(all="ignore"):
        x, t = g(x), g(t)
    if not increasing:
        c = np.where(c == 1, -1, np.where(c == -1, 1, c))
        if x.ndim == 2:
            x = x[:, ::-1]
        t = t[:, ::-1]
    return SurpyvalData(x, c, n, t)


def exact_log_jacobian(data: Any, log_dg: Any) -> float:
    """The sum over the exact times of the log of the map's derivative,
    ``log_dg`` (``log |g'(x)|``), each weighted by its count: what a
    density on the mapped times gains on the times themselves."""
    x = np.asarray(data.x, dtype=float)
    if x.ndim == 2:
        x = x[:, 0]
    exact = np.asarray(data.c) == 0
    with np.errstate(all="ignore"):
        return float(np.sum(np.asarray(data.n)[exact] * log_dg(x[exact])))
