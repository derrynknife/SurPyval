"""A quantile solver for a positive continuous distribution without a
closed-form inverse that keeps its digits in both tails."""

from __future__ import annotations

from typing import Any

import numpy as onp
from autograd.tracer import getval

from surpyval.univariate._search_budget import ON_STEP


def broadcast_values(*values: Any) -> list:
    """``values`` (probabilities and parameters, each a scalar, an array
    or an autograd box) as float arrays of one broadcast shape, for a
    quantile solved numerically: a Bayesian posterior asks for the
    quantile at every one of its parameter points at once, which the
    solvers' scalar ``float(param)`` refused."""
    arrays = [onp.asarray(getval(v), dtype=float) for v in values]
    return [onp.array(a) for a in onp.broadcast_arrays(*arrays)]


#: The most values whose steps ``solve_log_tails`` looks for a repeat in:
#: many together hardly ever come round at once.
_MOST_FOLLOWED = 64


def solve_log_tails(
    dist: Any, p: Any, s: Any, params: tuple, start: Any
) -> Any:
    """The time at which ``F = p`` (and ``S = s = 1 - p``, given
    separately so that neither rounds).

    Newton's method in ``y = ln x`` on the log of the smaller tail (``ln
    F`` where ``p <= s``, else ``ln S``), from ``start``, with the slope
    ``x f / F`` (or ``-x f / S``) from the distribution's ``log_df``;
    where it has not reached the target to 1e-12, bisection on ``ln x``
    over 1400 units around the start (which needs only that the tail is
    monotone) and a few more Newton steps.
    """
    p = onp.asarray(p, dtype=float)
    s = onp.asarray(s, dtype=float)
    lower = p <= s
    with onp.errstate(all="ignore"):
        target = onp.log(onp.where(lower, p, s))
        start = onp.asarray(start, dtype=float)
        y = onp.log(onp.where(onp.isfinite(start) & (start > 0), start, 1.0))

        on_step = ON_STEP.get()

        def tail(y: Any) -> Any:
            if on_step is not None:
                on_step()
            x = onp.exp(y)
            if onp.all(lower):
                return onp.asarray(dist.log_ff(x, *params))
            if not onp.any(lower):
                return onp.asarray(dist.log_sf(x, *params))
            return onp.where(
                lower, dist.log_ff(x, *params), dist.log_sf(x, *params)
            )

        def newton(y: Any, steps: int) -> Any:
            # Each value stops once its own step is within rounding, so
            # that its answer does not depend on the other values asked
            # for with it (a value still converging, or a missing one,
            # kept the others stepping by an ulp either way).
            done = onp.zeros(onp.shape(y), dtype=bool)
            # Where the steps have been, for a few values at most
            seen: dict[bytes, int] = {}
            path: list = []
            for k in range(steps):
                if onp.size(y) <= _MOST_FOLLOWED:
                    state = onp.asarray(y).tobytes() + done.tobytes()
                    if state in seen:
                        # Rounding can send the steps round a few numbers
                        # an ulp or two apart, each step just too large to
                        # stop at: every later one goes round them again,
                        # and the last ends at this one.
                        first = seen[state]
                        return path[first + (steps - first) % (k - first)]
                    seen[state] = k
                    path.append(y)
                current = tail(y)
                slope = onp.exp(y + dist.log_df(onp.exp(y), *params) - current)
                slope = onp.where(lower, slope, -slope)
                step = (current - target) / slope
                step = onp.clip(
                    onp.where(onp.isfinite(step) & ~done, step, 0.0), -2.0, 2.0
                )
                y = y - step
                done = done | (
                    onp.abs(step) <= 4e-16 * onp.maximum(1.0, onp.abs(y))
                )
                if onp.all(done):
                    break
            return y

        y = newton(y, 60)
        missed = ~(
            onp.abs(tail(y) - target)
            <= 1e-12 * onp.maximum(1.0, onp.abs(target))
        )
        if onp.any(missed):
            centre = onp.where(onp.isfinite(y), y, 0.0)
            lo, hi = centre - 700.0, centre + 700.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                value = tail(mid)
                # ln F rises with x, ln S falls
                above = onp.where(lower, value > target, value < target)
                hi = onp.where(above, mid, hi)
                lo = onp.where(above, lo, mid)
            y = onp.where(missed, newton(0.5 * (lo + hi), 4), y)
        out = onp.exp(y)
    out = onp.where(p <= 0, 0.0, onp.where(s <= 0, onp.inf, out))
    return onp.where(onp.isnan(p) | onp.isnan(s), onp.nan, out)
