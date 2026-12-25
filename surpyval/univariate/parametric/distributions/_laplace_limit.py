r"""The law that a GeneralizedF tends to as P runs to infinity, fitted.

The log of the time is then asymmetric Laplace about ``mu``: its density
rises as :math:`e^{a (y - \mu)}` up to it and falls as :math:`e^{-b (y -
\mu)}` after it, so the chance of a failure by ``mu`` is ``b / (a + b)``.
Its log-likelihood has a corner, and often a peak, at every failure, and a
search from one place finds the nearest: on 10 of 40 samples of 10 to 30
lives, up to 0.75 below the highest. The likelihood is in closed form, so
that every failure can be looked at.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval.univariate.parametric.fitters._truncated_maximum import (
    Rows,
    rows_of,
)

#: The most places that ``mu`` is looked for at, and how many of the best are
#: searched from.
_PLACES, _SEARCHED = 60, 6

#: The multiples of a first guess at the two rates that are tried at each.
_ABOUT = (0.1, 0.3, 0.6, 1.0, 1.7, 3.0, 10.0)

#: The largest rate, over the inverse of the spread of the logs of the times:
#: beyond it a law is cut off at ``mu`` to every digit.
_MOST = 1e9


def _log1mexp(d: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-d))`` for ``d`` at or above 0."""
    return np.where(d < 0.7, np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


def _chance(
    low: npt.NDArray, high: npt.NDArray, a: npt.NDArray, b: npt.NDArray
) -> npt.NDArray:
    """The log of the chance of a failure between two distances from ``mu``
    on the log of the time, ``low`` below ``high``."""
    share = np.log(b / (a + b)), np.log(a / (a + b))
    # The part below mu, and the part above it
    under = np.minimum(high, 0.0)
    below = share[0] + a * under + _log1mexp(a * (under - low))
    over = np.maximum(low, 0.0)
    above = share[1] - b * over + _log1mexp(b * (high - over))
    return np.logaddexp(
        np.where(low < 0, below, -np.inf), np.where(high > 0, above, -np.inf)
    )


def laplace_log_likelihood(
    rows: Rows, mu: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike
) -> npt.NDArray:
    """The log-likelihood of ``rows`` (on the logs of the times) under the
    laws ``mu``, ``a``, ``b``, each a number or an array of them."""
    mu, a, b = (np.atleast_1d(v)[:, None] for v in (mu, a, b))
    start, end, tl, tr = (v[None, :] - mu for v in rows[:4])
    with np.errstate(all="ignore"):
        exactly = np.log(a * b / (a + b)) + np.where(
            start < 0, a * start, -b * start
        )
        between = _chance(start, end, a, b)
        terms = np.where(rows.exact, exactly, between)
        seen = np.isfinite(rows.tl) | np.isfinite(rows.tr)
        if seen.any():
            terms = terms - np.where(seen, _chance(tl, tr, a, b), 0.0)
        total = np.sum(rows.n * terms, axis=1)
    return np.where(np.isfinite(total), total, -np.inf)


def _rows(data: Any) -> Rows:
    """The rows of ``data`` that say something, on the logs of the times."""
    rows = rows_of(data, (0.0, np.inf))
    with np.errstate(divide="ignore", invalid="ignore"):
        start, end, tl, tr = (
            np.where(np.isinf(v), v, np.log(v)) for v in rows[:4]
        )
    return rows._replace(start=start, end=end, tl=tl, tr=tr)


def best_laplace(
    data: Any, symmetric: bool = False
) -> tuple[float, float, float] | None:
    """The ``(mu, a, b)`` of the most likely of these laws on ``data`` that
    was found, ``a`` equal to ``b`` with ``symmetric``; ``None`` where none
    was."""
    rows = _rows(data)
    at = np.where(np.isfinite(rows.end), rows.end, rows.start)
    both = np.isfinite(rows.start) & np.isfinite(rows.end)
    at = np.where(both, (rows.start + rows.end) / 2.0, at)
    if not len(at) or not np.isfinite(at).all():
        return None
    places = np.unique(np.concatenate([at[rows.exact], at]))
    spread = float(np.std(at))
    if not spread > 0:
        return None
    if len(places) > _PLACES:
        places = np.quantile(places, np.linspace(0, 1, _PLACES))
    # At each, the best rates as if every row were a failure where it is
    n = rows.n
    before = np.array([np.sum(n * np.maximum(m - at, 0.0)) for m in places])
    after = np.array([np.sum(n * np.maximum(at - m, 0.0)) for m in places])
    least = np.sum(n) * spread / 1e3
    before, after = np.maximum(before, least), np.maximum(after, least)
    if symmetric:
        a = b = np.sum(n) / (before + after)
    else:
        middle = np.sqrt(before * after)
        a = np.sum(n) / (before + middle)
        b = np.sum(n) / (after + middle)
    log_most = np.log(_MOST / spread)

    def law(mu: float, logs: npt.NDArray) -> tuple:
        rates = np.exp(np.minimum(logs, log_most))
        return mu, rates[0], rates[-1]

    def fallen(mu: float, logs: npt.NDArray) -> float:
        value = float(laplace_log_likelihood(rows, *law(mu, logs))[0])
        return -value if np.isfinite(value) else np.inf

    # The best of a grid of rates about them, at each
    steps = np.log(_ABOUT)
    if symmetric:
        steps = np.column_stack([steps, steps])
    else:
        steps = np.array([(i, j) for i in steps for j in steps])
    logs = np.log(np.column_stack([a, b]))[:, None, :] + steps[None]
    seen = laplace_log_likelihood(
        rows,
        np.repeat(places, len(steps)),
        *np.exp(np.minimum(logs, log_most)).reshape(-1, 2).T,
    ).reshape(len(places), -1)
    best = np.argmax(seen, axis=1)
    top = seen[np.arange(len(places)), best]
    first = logs[np.arange(len(places)), best][:, : 1 if symmetric else 2]
    found = []
    options = {"xatol": 1e-6, "fatol": 1e-9, "maxiter": 400}
    for k in np.argsort(-top)[:_SEARCHED]:
        if not np.isfinite(top[k]):
            continue
        # The rates with mu held there, on its corner, and then all of them
        m = float(places[k])
        held = minimize(
            lambda logs, m=m: fallen(m, logs),
            first[k],
            method="Nelder-Mead",
            options=options,
        )
        free = minimize(
            lambda u: fallen(m + spread * u[0], u[1:]),
            np.concatenate([[0.0], held.x]),
            method="Nelder-Mead",
            options=options,
        )
        found.append((float(held.fun), *law(m, held.x)))
        found.append(
            (float(free.fun), *law(m + spread * free.x[0], free.x[1:]))
        )
    found = [v for v in found if np.isfinite(v[0])]
    if not found:
        return None
    _, mu, low, high = min(found)
    return float(mu), float(low), float(high)
