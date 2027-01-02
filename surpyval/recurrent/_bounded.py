"""Maps between bounded model parameters and an unconstrained search space.

Optimising on the natural scale lets a search land exactly on a bound
(Nelder-Mead and L-BFGS-B clip onto closed bounds), where a positive
parameter is 0 and a likelihood or cumulative intensity divides by it.
"""

from collections.abc import Callable

import numpy as np

import surpyval.utils.boxed_numpy as anp


def unconstraining_maps(bounds: list) -> tuple[Callable, Callable]:
    """Maps between natural parameters and an unconstrained search space.

    ``(low, None)`` becomes ``low + exp(u)``, ``(None, high)`` becomes
    ``high - exp(u)``, a finite ``(low, high)`` a logistic between them,
    and ``(None, None)`` is left alone. A value on or outside a bound is
    nudged inside it; one inside is kept however near it is, as a Duane
    curve's ``b`` can be (about ``n / T**alpha``: 8e-27 for a shape of 16
    over 100 hours).
    """
    lows = [b[0] for b in bounds]
    highs = [b[1] for b in bounds]

    def to_natural(u: np.ndarray) -> np.ndarray:
        # Built as a list rather than written into an array, so it is
        # differentiable by autograd (#710); the values are the same.
        out = []
        for k, (low, high) in enumerate(zip(lows, highs)):
            if low is not None and high is not None:
                out.append(low + (high - low) / (1.0 + anp.exp(-u[k])))
            elif low is not None:
                out.append(low + anp.exp(u[k]))
            elif high is not None:
                out.append(high - anp.exp(u[k]))
            else:
                out.append(u[k] * 1.0)
        if not out:
            return np.zeros(0)
        return anp.array(out)

    def inside(distance: float, size: float) -> float:
        # (``nan`` is kept)
        return 1e-12 * size if distance <= 0 else distance

    def to_search(v: np.ndarray) -> np.ndarray:
        out = np.array(v, dtype=float)
        for k, (low, high) in enumerate(zip(lows, highs)):
            if low is not None and high is not None:
                width = high - low
                below, above = v[k] - low, high - v[k]
                below = min(inside(below, width), width)
                out[k] = np.log(below / min(inside(above, width), width))
            elif low is not None:
                out[k] = np.log(inside(v[k] - low, max(1.0, abs(low))))
            elif high is not None:
                out[k] = np.log(inside(high - v[k], max(1.0, abs(high))))
        return out

    return to_natural, to_search
