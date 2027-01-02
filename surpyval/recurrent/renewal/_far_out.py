"""Whether an imperfect-repair fit that looks like a peak is only a flat place
far out, where nothing is proven of the data.

A likelihood that nears a limit as a parameter runs off is as flat there as at
a peak, to the last digit, and a search stops on it. So a fit is held against
what lies further out:

- **The repair.** Kijima's ``q``, and G1's, have no end to their range. The
  life is searched again with ``q`` held at 2 and at 10 times the fitted one.
  At a peak the likelihood is lower there; on a run-off it is as high or
  higher (:func:`repair_runs_off`). With a Gamma or a Logistic life the limit
  is a law of its own: gaps of a constant rate after every repair.
- **The life.** One whose times reach below 0 (Logistic, Gumbel, Normal,
  GumbelLEV) comes as near as one likes to a constant rate as its location
  runs off below. Such a rate has no age, so no repair makes a difference, and
  every value of the repair fits equally well (:func:`life_forgets`).

This is worked out from numbers, and proves nothing: where a theorem says that
there is no maximum the fit is refused, or kept at an ordinary peak, before
this is asked.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent.renewal._no_maximum import life_of
from surpyval.recurrent.renewal._repair_proof import Answer

Array = npt.NDArray

#: A log-likelihood that is lower by less than this is as high: what the
#: searches leave, and rounding.
AS_HIGH = 1e-7

#: From this ``q`` on (a repair that leaves an item a million times older) the
#: ages are so large that rounding tells in the likelihood: it is lower
#: further out only where that is :data:`CLEARLY` so. (On its way to a
#: constant rate a life has less than that between any two repairs.)
FAR = 1e6
CLEARLY = 1e-2

#: The lives that near a constant rate as their location runs off below.
FORGETFUL = ("Logistic", "Gumbel", "Normal", "GumbelLEV")


def _best_at(
    neg_ll: Callable, r: float, others: Array, bounds: list
) -> tuple[float, Array]:
    """The lowest ``neg_ll`` with the repair held at ``r``, searched from
    ``others``, and the other parameters there."""
    to_natural, to_search = unconstraining_maps(list(bounds[1:]))

    def fun(u: Array) -> float:
        with np.errstate(all="ignore"):
            at = np.r_[r, np.asarray(to_natural(u), dtype=float)]
            value = float(neg_ll(at))
        return value if np.isfinite(value) else 1e300

    u = np.asarray(to_search(others), dtype=float)
    if not np.all(np.isfinite(u)):
        return np.inf, others
    best = fun(u)
    for _ in range(3):
        found = minimize(
            fun,
            u,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 1000},
        )
        gained = best - float(found.fun)
        if gained > 0:
            u, best = np.asarray(found.x, dtype=float), float(found.fun)
        if not gained > AS_HIGH:
            break
    return best, np.asarray(to_natural(u), dtype=float)


def repair_runs_off(
    neg_ll: Callable, params: Array, bounds: list, search: bool = True
) -> Answer | None:
    """That the fit ``params`` is on its way out with the repair ``q``:
    two searches tell. Without them (``search`` false) a ``q`` past
    :data:`FAR` is taken for one."""
    q = float(params[0])
    if bounds[0][1] is not None or not q > 1:
        return None
    if q <= FAR and not search:
        return None
    if search:
        value, others = float(neg_ll(params)), params[1:]
        lower = AS_HIGH if q <= FAR else CLEARLY
        for r in (2.0 * q, 10.0 * q):
            further, others = _best_at(neg_ll, r, others, bounds)
            if further <= value + lower:
                continue
            # (past FAR one that cannot be worked out says nothing)
            if q <= FAR or further < 1e300:
                return None
    return Answer(
        None,
        f"q runs off: from the fitted {q:.4g} on, a larger q fits as well or "
        "better (a repair that leaves an item ever older), and no q is the "
        "best",
        "Fit ARA, whose repairs cannot make an item older, or "
        "GeneralizedOneRenewal, whose gaps grow or shrink with the repairs; "
        "or compare another life",
    )


def constant_rate(data: Any, dist: Any, params: Array) -> float:
    """The log-likelihood of a homogeneous Poisson process, at its best rate:
    the limit that a life whose times reach below 0 nears, whatever the
    repair, and never reaches. With covariates, at the coefficients of
    ``params``."""
    gap = np.asarray(data.get_interarrival_times(), dtype=float)
    failed = np.asarray(data.c) == 0
    log_factor = np.zeros(gap.size)
    life = getattr(dist, "dist", dist)
    if life is not dist:
        log_factor = dist.Z @ params[1 + len(life.parameter_names) :]
    with np.errstate(all="ignore"):
        exposure = float(np.sum(np.exp(log_factor) * gap))
        failures = float(np.sum(failed))
        level = failures * (np.log(failures / exposure) - 1.0)
        return float(level + np.sum(log_factor[failed]))


def life_forgets(
    data: Any, dist: Any, neg_ll: Callable, params: Array, bounds: list
) -> Answer | None:
    """That the life of the fit ``params`` has run off to a constant rate,
    under which every repair is as good. The search can have stopped anywhere
    on the way there, as rounding has it: no higher than the limit, which is
    at least as good then, and with next to nothing between the repairs."""
    life = getattr(dist, "dist", dist)
    if life_of(life) not in FORGETFUL or bounds[0][0] != 0:
        # (ARI's baseline is an intensity, whose constant rate is a model of
        # its own; G1's repair stretches the gaps, whatever the life)
        return None
    value = float(neg_ll(params))
    with np.errstate(all="ignore"):
        ends = [float(neg_ll(np.r_[r, params[1:]])) for r in (0.0, 0.5, 1.0)]
        apart = max(abs(end - value) for end in ends)
    if not apart <= CLEARLY:
        return None
    limit = constant_rate(data, dist, params)
    if apart > AS_HIGH and not -value <= limit + AS_HIGH:
        return None
    name = "q" if bounds[0][1] is None else "rho"
    where = ", ".join(
        f"{p} = {float(v):.4g}"
        for p, v in zip(life.parameter_names, params[1:])
    )
    return Answer(
        None,
        f"it keeps rising as the {life.name} life runs off to a constant rate "
        f"({where}), which has no age, so that no repair makes a difference "
        f"and every {name} is as good as the fitted {float(params[0]):.4g}",
        "Fit a homogeneous Poisson process (surpyval.recurrent.HPP, or "
        "ProportionalIntensityHPP with covariates)",
    )


def far_out(
    data: Any,
    dist: Any,
    neg_ll: Callable,
    params: Array,
    bounds: list,
    search: bool = True,
) -> Answer | None:
    """Why the fit ``params`` is no peak but a flat place on a run-off, or
    ``None``; with ``search`` false only what a few values of the likelihood
    show."""
    ageless = life_of(getattr(dist, "dist", dist)) == "Exponential"
    if ageless and bounds[0][0] == 0:
        # (every repair is as good, at the best rate too: the fit says so)
        return None
    return life_forgets(data, dist, neg_ll, params, bounds) or repair_runs_off(
        neg_ll, params, bounds, search
    )
