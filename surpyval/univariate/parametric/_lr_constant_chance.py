"""The likelihood-ratio bounds on a quantile that are infinite, of data that
only say whether each unit had failed when it was looked at.

A go/no-go test (:func:`~surpyval.test_planning.sensitivity_fit`) or a current
status study has no failure age, only units found failed by ``x`` and units
found running at ``x``. The chance of the first in a family on ``(x - mu) /
sigma`` (of ``log x`` for some) is ``F(a + b x)`` with ``b = 1 / sigma`` and
``a = -mu / sigma``, and the likelihood is log-concave in ``(a, b)``. So the
region of a likelihood ratio is convex there, and bounded where neither result
is seen alone. The quantile, ``(z_p - a) / b``, is then infinite at no point
of it but ``b = 0``: the model in which every unit fails with the same chance,
whatever its ``x``. Where the region holds that model with a chance below
``p``, the quantile has no upper bound, and with one above ``p`` no lower
bound. That is asked here of the pooled counts, exactly. (A search follows the
quantile out until it gives up, at 1e34 or at the end of its scale.)"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval._likelihood_ratio.search import critical_value
from surpyval.utils.aliases import is_own

#: The families whose quantile is a function of ``mu + sigma z_p``.
_FAMILIES = frozenset(
    {"Normal", "Logistic", "Gumbel", "GumbelLEV"}
    | {"LogNormal", "LogLogistic", "Weibull"}
)


def _pooled(model: Any) -> tuple[float, float] | None:
    """How many units were found failed and how many running, of data that
    have no other; ``None`` for any other data."""
    data = model.surv_data
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    n, t = np.asarray(data.n, dtype=float), np.asarray(data.t, dtype=float)
    start, end = (float(v) for v in model.dist.support)
    if x.ndim != 1 or not np.all((c == 1) | (c == -1)):
        return None
    if np.any(t[:, 0] > start) or np.any(t[:, 1] < end):
        return None
    # (a unit running at the first age there is says nothing)
    told = x > start
    failed = float(np.sum(n[told & (c == -1)]))
    running = float(np.sum(n[told & (c == 1)]))
    return (failed, running) if failed > 0 and running > 0 else None


def _constant_chances(
    failed: float, running: float, least: float
) -> tuple[float, float] | None:
    """The least and the greatest chance of failing, the same for every
    unit, whose log-likelihood is above ``least``; ``None`` for none."""

    def above(p: float) -> float:
        return failed * np.log(p) + running * np.log1p(-p) - least

    best = failed / (failed + running)
    if not above(best) > 0:
        return None
    low, high = np.exp(-700.0), np.nextafter(1.0, 0.0)
    return (
        float(brentq(above, low, best)) if above(low) < 0 else 0.0,
        float(brentq(above, best, high)) if above(high) < 0 else 1.0,
    )


def infinite_ends(
    model: Any, probs: Any, alpha_ci: float, bound: str
) -> npt.NDArray | None:
    """The likelihood-ratio bounds on the quantiles of ``model`` at ``probs``
    that are infinite (or at the start of the support), and ``nan`` for those
    that are not: a row of two for each where ``bound`` is two-sided. ``None``
    where that is not known of the family or the data."""
    if (
        model.dist.name not in _FAMILIES
        or not is_own(model.dist)
        or any(
            model._is_fixed_param(name) for name in model.dist.parameter_names
        )
    ):
        return None
    pooled = _pooled(model)
    if pooled is None:
        return None
    least = -float(model.neg_ll()) - critical_value(alpha_ci, bound) / 2.0
    # (with no such model in the region, no end is)
    low, high = _constant_chances(*pooled, least) or (1.0, 0.0)
    p = np.ravel(np.asarray(probs, dtype=float))
    start = float(model.dist.support[0])
    lower = np.where(p < high, start, np.nan)
    upper = np.where(p > low, np.inf, np.nan)
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper
