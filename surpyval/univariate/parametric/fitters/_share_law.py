r"""The law that a location-scale family with a limited share runs to on units
that all entered late.

Every unit is only seen from an age on, the first at :math:`y_0` (on the
family's scale: the log of the age for a LogNormal, a Weibull, a
LogLogistic). As the family's place runs off below, what is left of it beyond
:math:`y_0` tends to a density of :math:`h e^{-h (y - y_0)}`, a power law of
the age, and the units that ever fail and outlive :math:`y_0` to none. With
the share of the units that never fail falling to 0 in step, those immune stay
as many as any :math:`r` times those left to fail, and the chance of a unit
alive at :math:`y_0` to be alive at :math:`y` tends to

.. math:: \frac{r + e^{-h (y - y_0)}}{r + 1}.

So the likelihood comes as near as one likes to that of this law, whatever
:math:`h` and :math:`r`, and a fit that is no more likely than one of them is
not its maximum. (With :math:`r = 0` it is the power law that the family runs
to without a share, ``_truncated_maximum``.)
"""

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from ._truncated_maximum import (
    _FAMILIES,
    _ROUNDING,
    Limit,
    Rows,
    _law_behind,
    truncated_rows,
)

#: Where the best ``h`` and ``r`` are searched from: times the failures over
#: the time watched, and as they are.
_FROM_H = (1.0, 4.0)
_FROM_R = (1e-3, 0.3, 3.0)


def power_law_with_share(dist: Any, data: Any) -> Limit | None:
    """The best such law on ``data`` for ``dist`` (its ``at`` is the ``h``),
    or ``None``: for a distribution of no location-scale family, a unit that
    did not enter late or has a ``tr``, and data without a failure."""
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind else None
    if rows is None or not len(rows.n):
        return None
    failed = np.isfinite(rows.end)
    if not np.isfinite(rows.tl).all() or np.isfinite(rows.tr).any():
        return None
    if not failed.any():
        return None
    logs = _FAMILIES[behind][1]
    start, end, tl = _from_the_first(rows, logs)
    exact, n = rows.exact, rows.n
    # (the density is of the age, not of its log)
    density = -float(np.sum(n[exact] * np.log(rows.start[exact]))) * logs

    def log_likelihood(u: npt.NDArray) -> float:
        """At ``u``, the logs of ``h`` and ``r``."""
        h, log_r = np.exp(u[0]), u[1]
        alive = np.logaddexp(log_r, -h * start[~failed])
        if (some := failed & ~exact).any():
            between = -h * start[some] + np.log(
                -np.expm1(-h * (end[some] - start[some]))
            )
        else:
            between = np.zeros(0)
        return (
            density
            + float(np.sum(n[exact] * (u[0] - h * start[exact])))
            + float(np.sum(n[~failed] * alive))
            + float(np.sum(n[some] * between))
            - float(np.sum(n * np.logaddexp(log_r, -h * tl)))
        )

    def fallen(u: npt.NDArray) -> float:
        value = log_likelihood(u)
        return -value if np.isfinite(value) else 1e300

    with np.errstate(all="ignore"):
        watched = np.where(failed & ~exact, (start + end) / 2.0, start) - tl
        rate = float(np.sum(n[failed]) / np.sum(n * watched))
        if not 0 < rate < np.inf:
            return None
        found = [
            minimize(
                fallen,
                [np.log(k * rate), np.log(r)],
                method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 1000},
            )
            for k in _FROM_H
            for r in _FROM_R
        ]
    best = min(found, key=lambda res: res.fun)
    return Limit(
        -float(best.fun),
        "power",
        1,
        float(np.exp(best.x[0])),
        _ROUNDING * float(np.sum(n)),
    )


def _from_the_first(rows: Rows, logs: bool) -> tuple[npt.NDArray, ...]:
    """The starts, ends and entries of ``rows`` from the first entry on, on
    the family's scale (on the logs of the ages with ``logs``)."""
    first = float(np.min(rows.tl))
    with np.errstate(divide="ignore", invalid="ignore"):
        if logs:
            return tuple(
                np.log1p((v - first) / first)
                for v in (rows.start, rows.end, rows.tl)
            )
        return rows.start - first, rows.end - first, rows.tl - first
