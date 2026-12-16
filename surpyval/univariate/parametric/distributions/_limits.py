"""Helpers for the limits of a family the likelihood-ratio searches
declare (``dist._lr_limit_nlls``, ``dist._lr_limit_fits``).

``plain_likelihood`` says whether the searches' likelihood is the
distribution's own of the data, the only case where a limit fitted to the
data is the limit of that likelihood. ``mapped`` carries the data through
a monotone map of the time, keeping each censored or truncated time's
probability: the ExpoWeibull's limit as ``mu`` grows, the Frechet law
(``_Frechet``), is a largest extreme value law of ``log x``, and its fit
starts from that law's fit to the mapped data.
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
