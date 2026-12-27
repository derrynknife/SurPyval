"""An independent answer for a likelihood-ratio bound on a function of a
model's parameters: the furthest the function goes over the parameters
whose deviance is within the critical value, found by a general
constrained optimiser from many starts, on the negative log-likelihood
alone. It shares nothing with the package's own search
(``surpyval._likelihood_ratio``)."""

import numpy as np
from scipy.optimize import minimize


def furthest(neg_ll, estimate, bounds, function, crit, side, starts=6):
    """The least (``side=-1``) or greatest (``side=1``) of
    ``function(theta)`` over ``{theta: 2 (neg_ll(theta) - best) <= crit}``,
    with ``best`` the value at ``estimate`` or lower. ``bounds`` gives each
    parameter's range, whose ends are not reached: a positive parameter is
    searched by its log, one in an interval by its log-odds."""
    estimate = np.asarray(estimate, dtype=float)

    def there(theta):
        out = []
        for v, (lo, hi) in zip(theta, bounds):
            if lo is not None and hi is not None:
                share = min(max((v - lo) / (hi - lo), 1e-9), 1 - 1e-9)
                out.append(np.log(share / (1 - share)))
            elif lo is not None:
                out.append(np.log(max(v - lo, 1e-9)))
            else:
                out.append(v)
        return np.array(out)

    def back(u):
        out = []
        for v, (lo, hi) in zip(u, bounds):
            if lo is not None and hi is not None:
                out.append(lo + (hi - lo) / (1 + np.exp(-v)))
            elif lo is not None:
                out.append(lo + np.exp(v))
            else:
                out.append(v)
        return np.array(out)

    centre = there(estimate)

    def deviance(u):
        with np.errstate(all="ignore"):
            value = 2 * (float(neg_ll(back(u))) - best)
        return value if np.isfinite(value) else 1e6

    best = float(neg_ll(estimate))
    scale = np.array([_width(deviance, centre, j) for j in range(centre.size)])

    # (in units of its own size, as the optimiser's tolerances are)
    unit = abs(float(function(estimate))) or 1.0

    def value(w):
        with np.errstate(all="ignore"):
            out = float(function(back(centre + scale * w))) / unit
        return -side * out if np.isfinite(out) else 1e6

    room = {
        "type": "ineq",
        "fun": lambda w: crit - deviance(centre + scale * w),
    }
    rng = np.random.default_rng(1)
    found = value(np.zeros(centre.size))
    size = np.sqrt(crit)
    firsts = [np.zeros(centre.size)] + [
        size * rng.normal(size=centre.size) / np.sqrt(centre.size)
        for _ in range(starts)
    ]
    for first in firsts:
        w = first
        for _ in range(3):
            res = minimize(
                value,
                w,
                method="SLSQP",
                constraints=[room],
                options={"ftol": 1e-13, "maxiter": 400},
            )
            w = res.x
        if room["fun"](w) > -1e-6 * crit:
            found = min(found, value(w))
    return -side * found * unit


def _width(deviance, centre, j):
    """How far coordinate ``j`` moves alone for a deviance of about 1."""
    step = 1e-3
    for _ in range(40):
        moved = centre.copy()
        moved[j] += step
        if deviance(moved) > 1:
            return step
        step *= 1.5
    return step
