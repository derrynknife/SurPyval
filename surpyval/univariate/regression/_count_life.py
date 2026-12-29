r"""Regressions on a discrete baseline: a life counted in whole units
(landings, cycles, shocks) whose baseline is a distribution on the
integers (``DiscreteWeibull``, ``Geometric``, ``NegativeBinomial``,
``Discretize(Weibull)``, ...).

A discrete life's likelihood takes the probability of each failure,

.. math::
    P(T = k \mid Z) = S(k - 1 \mid Z) - S(k \mid Z),

where a continuous life's takes the density ``h e^{-H}``. Proportional
hazards and proportional odds are defined by their survival function, so
both carry over to a discrete baseline ``S_0`` with that probability in
closed form:

* proportional hazards, ``S(k | Z) = S_0(k)^phi``. The probability of
  failing at ``k`` given survival to it is ``1 - (1 - h_0(k))^phi``: it is
  the cumulative hazard ``-log S`` that is multiplied by ``phi``, as for a
  hazard ratio on a discrete distribution (``hr=``) and for grouped
  continuous lives (Prentice and Gloeckler 1978).
* proportional odds, ``S / F = phi S_0 / F_0``. The probability of failing
  at ``k`` given survival to it is ``h_0(k) / (F_0(k) + phi S_0(k))``.

An accelerated failure time (or life) model rescales time, which takes a
count off the whole numbers, and an additive hazard is not a probability
of failing at a count: those families refuse a discrete baseline
(``_discrete_baseline.refuse_discrete_baseline``), as does a shared
frailty, which is not built for one.

As for the discrete distributions themselves, the functions are those of
the life at whole counts; between them they follow the baseline's formula.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.serialisation import SCHEMA_COUNTS_LIKELIHOOD
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
)
from surpyval.utils.warnings import caller_stacklevel

#: A baseline hazard below this is read from the baseline's log functions.
_SMALL_HAZARD = 1e-50
#: The most counts a mean is summed over.
_MAX_COUNTS = 1 << 20


def is_discrete(dist: Any) -> bool:
    """Whether ``dist`` is a distribution on the integers."""
    return bool(getattr(dist, "discrete", False))


def check_life_on_counts(dist: Any) -> None:
    """Refuse a discrete ``dist`` that is no life on the counts up to
    infinity: a number of successes, or a single yes-or-no outcome."""
    if is_discrete(dist) and not (
        hasattr(dist, "_fit_from_surpyval_data")
        and float(dist.support[1]) == onp.inf
    ):
        raise ValueError(
            f"{dist.name} is not the distribution of a life, so it cannot "
            "be a regression's baseline. Use a discrete life "
            "(DiscreteWeibull, Geometric, NegativeBinomial, BetaGeometric, "
            "Poisson or Discretize(distribution)), or BinomialRegression "
            "for covariates on a proportion."
        )


def warn_entry_at_first_count(dist: Any, tl: npt.NDArray) -> None:
    """Warn that an entry at 0 on a discrete baseline that counts from 0
    is a unit known to have survived count 0."""
    if not is_discrete(dist) or float(dist.support[0]) >= 0:
        return
    at_0 = int(onp.sum(onp.asarray(tl) == 0))
    if at_0:
        warnings.warn(
            f"{at_0} row(s) enter at xl=0. {dist.name} counts from 0, so "
            "they were taken as known to have survived count 0, and their "
            "likelihood is given that. For a unit that could have failed at "
            "count 0 give xl=-1.",
            stacklevel=caller_stacklevel(),
        )


def check_saved_on_counts(dist: Any, kind: str, model_dict: dict) -> None:
    """Refuse a saved regression on a discrete baseline that is not marked
    as fitted by the probability of each count: SurPyval 0.34 and before
    fitted a continuous life's density, whose estimates are wrong."""
    if is_discrete(dist) and not (
        model_dict.get("counts_likelihood") is True
        and int(model_dict.get("schema", 0)) >= SCHEMA_COUNTS_LIKELIHOOD
    ):
        raise ValueError(
            f"This {kind} model has a discrete baseline ({dist.name}) and "
            "was saved by SurPyval 0.34 or before, which fitted the "
            "likelihood of a continuous life to the counts: its estimates "
            "are wrong. Fit the data again."
        )


def before(dist: Any, x: Numeric) -> tuple[Any, Any]:
    """``(at, started)``: the count before each ``x``, and whether any of
    the baseline's life can be over by it. Where none can (``x`` at or
    below the first count) ``at`` is a stand-in inside the support, whose
    value the caller replaces, so that no gradient is taken at the edge of
    the support."""
    lower = float(dist.support[0])
    previous = onp.asarray(x, dtype=float) - 1.0
    started = ~(previous <= lower)
    return onp.where(started, previous, lower + 1.0), started


def log_step(
    dist: Any, x: Numeric, dist_params: tuple, Hf: Callable
) -> Boxable:
    """``log(H_0(k) - H_0(k - 1)) = log(-log(1 - h_0(k)))`` at each count
    ``x``, the log of the baseline's step of cumulative hazard, ``-inf``
    where it has no mass.

    From the baseline's own discrete hazard, which keeps its digits where
    the two cumulative hazards agree in most of theirs; from the
    difference where the hazard is near 1 and it is ``1 - h_0`` that has
    lost them; and from its log functions where the hazard itself is too
    small for its square."""
    x = onp.asarray(x, dtype=float)
    at, started = before(dist, x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        h = dist.hf(x, *dist_params)
        raw = onp.asarray(_value(h), dtype=float)
        zero = raw <= 0.0
        tiny = zero | (raw < _SMALL_HAZARD)
        high = raw > 0.5
        mid = np.where(tiny | (raw >= 1.0), 0.25, h)
        out = np.log(-np.log1p(-mid))
        if onp.any(high):
            H1 = Hf(x, *dist_params)
            H0 = np.where(started, Hf(at, *dist_params), 0.0)
            apart = high & onp.isfinite(_value(H1)) & onp.isfinite(_value(H0))
            step = np.where(apart, H1 - np.where(apart, H0, 0.0), 1.0)
            out = np.where(apart, np.log(step), out)
            out = np.where((raw >= 1.0) & ~apart, np.inf, out)
        if onp.any(tiny):
            log_h = dist.log_df(x, *dist_params) - np.where(
                started, dist.log_sf(at, *dist_params), 0.0
            )
            log_h = np.where(onp.isfinite(_value(log_h)), log_h, -np.inf)
            out = np.where(tiny, log_h, out)
    return out


def log1mexp(log_u: Boxable) -> Boxable:
    """``log(1 - exp(-u))`` from ``log u``: ``log u - u / 2`` where ``u``
    is small enough for that to be exact, which it is where ``u``
    underflows too."""
    raw = onp.asarray(_value(log_u), dtype=float)
    tiny, big = raw < -18.0, raw > 0.0
    u = np.exp(np.where(tiny | big, 0.0, log_u))
    out = np.log(-np.expm1(-u))
    small = np.where(tiny, log_u, -18.0)
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.where(tiny, small - 0.5 * np.exp(small), out)
        large = np.exp(np.where(big, log_u, 0.0))
        return np.where(big, np.log1p(-np.exp(-large)), out)


def _value(x: Any) -> Any:
    """``x`` without its autograd boxes."""
    from autograd.tracer import getval, isbox

    while isbox(x):
        x = getval(x)
    return x


def first_count(
    dist: Any,
    guess: npt.NDArray,
    reached: Callable[[npt.NDArray], npt.NDArray],
) -> npt.NDArray:
    """The first count at which ``reached`` holds, from a ``guess`` at
    most a rounding away: the guess's ceiling, and the count on either
    side of it. A guess that is not finite stands."""
    start = float(dist.support[0]) + 1.0
    guess = onp.asarray(guess, dtype=float)
    finite = onp.isfinite(guess)
    k = onp.maximum(onp.ceil(onp.where(finite, guess, start)), start)
    k = onp.where(~reached(k), k + 1.0, k)
    back = (k - 1.0 >= start) & reached(onp.maximum(k - 1.0, start))
    return onp.where(finite, onp.where(back, k - 1.0, k), guess)


def count_quantiles(
    model: Any,
    params: npt.NDArray,
    rows: npt.NDArray,
    H_target: npt.NDArray,
    p: npt.NDArray | None,
) -> npt.NDArray:
    """The quantiles of a regression on a discrete baseline: for each
    target the first count ``k`` at which the cumulative hazard at the
    centred covariate row reaches ``H_target`` (its failure probability
    ``p``, where given). As for the discrete distributions the quantile at
    0 is 0, and at 1 infinite."""
    fitter = model.model
    k_dist = int(model.k_dist)
    H_target = onp.asarray(H_target, dtype=float)
    out = onp.full(H_target.shape, onp.nan)
    out[H_target == 0] = 0.0
    out[H_target == onp.inf] = onp.inf
    todo = onp.flatnonzero((H_target > 0) & (H_target < onp.inf))
    if not todo.size:
        return out
    goal, at = H_target[todo], onp.asarray(rows, dtype=float)[todo]
    with onp.errstate(all="ignore"):
        phi = onp.asarray(fitter._phi_at(at, *params[k_dist:]), dtype=float)
        guess = fitter._invert_cumulative_hazard(
            fitter._baseline_target(goal, phi), onp.asarray(params[:k_dist])
        )

        def reached(k: npt.NDArray) -> npt.NDArray:
            if p is not None:
                F = fitter.ff(k, at, *params)
                return onp.asarray(F) >= onp.asarray(p, dtype=float)[todo]
            return onp.asarray(fitter.Hf(k, at, *params)) >= goal

        out[todo] = first_count(model.distribution, guess, reached)
    return out


def count_means(
    sf: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    rows: npt.NDArray,
    taus: npt.NDArray | None = None,
) -> npt.NDArray:
    """The mean life at each covariate row, ``sum_{k >= 0} S(k)`` for a
    life on the counts from 0, or with ``taus`` the mean restricted to
    each: ``S(t)`` is ``S(floor(t))``, so ``int_0^tau S`` is the sum of
    the whole counts below ``tau`` and the part of the last one."""
    out = onp.zeros(rows.shape[0])
    for i in range(rows.shape[0]):
        row = rows[i : i + 1]
        stop = onp.inf if taus is None else float(taus[i])
        start, size, last = 0, 64, onp.inf
        while start < stop:
            if start >= _MAX_COUNTS:
                raise ValueError(
                    "The mean life has not settled by "
                    f"{_MAX_COUNTS} counts at the covariate row "
                    f"{rows[i].tolist()} (survival there is still "
                    f"{last:.3g}), so its sum is not given; it may be "
                    "infinite. Use qf (the median life is qf(0.5, Z)), or "
                    "rmst for the mean restricted to a shorter time."
                )
            k = onp.arange(start, min(start + size, onp.ceil(stop)), 1.0)
            with onp.errstate(all="ignore"):
                S = onp.asarray(sf(k, row), dtype=float).reshape(-1)
            out[i] += float(onp.sum(S * onp.minimum(stop - k, 1.0)))
            last = float(S[-1])
            if onp.isnan(last) or last <= 1e-17 * out[i]:
                break
            start += k.size
            size = min(2 * size, 1 << 16)
    return out


def first_reaching(
    values: Callable[[npt.NDArray], npt.NDArray], level: float, block: int
) -> float:
    """The first count at which ``values``, non-decreasing over the counts
    from 0, reaches ``level``; ``inf`` if not by ``2**40``. ``values`` is
    asked for at most ``block`` counts at a time: by doubling, then by
    dividing the interval that holds the count into ``block + 1`` parts."""
    ladder = onp.r_[0.0, 2.0 ** onp.arange(41)]
    for i in range(0, ladder.size, block):
        hit = onp.flatnonzero(values(ladder[i : i + block]) >= level)
        if hit.size:
            break
    else:
        return onp.inf
    j = i + int(hit[0])
    if j == 0:
        return 0.0
    lo, hi = ladder[j - 1], ladder[j]
    while hi - lo > 1:
        inside = onp.unique(onp.floor(onp.linspace(lo, hi, block + 2)[1:-1]))
        inside = inside[(inside > lo) & (inside < hi)]
        reached = onp.flatnonzero(values(inside) >= level)
        after = int(reached[0]) if reached.size else inside.size
        lo = inside[after - 1] if after else lo
        hi = inside[after] if after < inside.size else hi
    return float(hi)


def count_quantile_cb(
    model: Any,
    probs: npt.NDArray,
    rows: npt.NDArray,
    bound: str,
    **options: Any,
) -> npt.NDArray:
    """``quantile_cb`` on a discrete baseline: the first count at which an
    end of :meth:`cb`'s band on ``ff`` reaches ``p`` (its upper end for
    the lower bound), as the discrete distributions' own ``quantile_cb``.
    The quantile is a step in the parameters, with no gradient for the
    delta method; its bound is the band's, by every method."""
    # (the likelihood-ratio band is a search a count)
    block = 1 if options["method"] == "lr" else 1023
    if options["method"] in ("bootstrap", "bca") and not isinstance(
        options.get("random_state"), (int, onp.integer)
    ):
        # One set of refits for every count the search reads
        from surpyval.utils.rng import as_generator

        seed = options.get("random_state")
        draw = onp.random if seed is None else as_generator(seed)
        options["random_state"] = int(draw.choice(2**31 - 1))
    side = {"lower": "upper", "upper": "lower"}.get(bound, bound)

    def first(p: float, row: npt.NDArray, end: int) -> float:
        def ends(k: npt.NDArray) -> npt.NDArray:
            band = onp.asarray(
                model.cb(k, row, on="ff", bound=side, **options), dtype=float
            )
            band = band[:, end] if bound == "two-sided" else band
            return onp.where(onp.isfinite(band), band, 0.0)

        return first_reaching(ends, p, block)

    pairs = list(zip(probs, rows))
    if not pairs:
        return onp.empty((0, 2) if bound == "two-sided" else (0,))
    if bound != "two-sided":
        return onp.array([first(p, z, 0) for p, z in pairs])
    return onp.array([[first(p, z, 1), first(p, z, 0)] for p, z in pairs])


def check_count_schedule(starts: npt.NDArray, name: str) -> None:
    """Refuse a covariate that changes between two counts of a discrete
    life, whose probability of failing at a count has one covariate."""
    inside = onp.asarray(starts, dtype=float)
    inside = inside[onp.isfinite(inside)]
    off = inside[inside != onp.round(inside)]
    if off.size:
        raise ValueError(
            f"{name} is discrete, so a covariate changes at whole counts "
            f"only; got a change at {off[0]:g}. Round the times of the "
            "changes."
        )


def refuse_on_counts(dist: Any, what: str, instead: str) -> None:
    """Refuse ``what`` of a fitted model on a discrete baseline."""
    if is_discrete(dist):
        raise ValueError(
            f"{what} is not available on a discrete baseline "
            f"({dist.name}): {instead}"
        )
