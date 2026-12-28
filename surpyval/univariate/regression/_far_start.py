"""More starts for a regression whose search can begin far from its data.

**Covariates far from 0.**
A PH or PO baseline that the move from the covariate means to ``Z = 0`` takes
out of its family (a WeibullPO's, a LogNormalPH's: every one not in
``_fit_skeleton.ORIGIN_MAPS``) is searched at ``Z = 0``, from the fit without
covariates. With a covariate far from 0, a calendar year say, the baseline
there is far out in a tail, at a time of 1e34 where the lives are of 100, and
the search can end at a lower peak near where it started, with next to no
effect of the covariate. Of random WeibullPO fits with one of mean 200 and
standard deviation 1, 17 of 60 did, by up to 48 in log-likelihood.

Each kind has a law that the move keeps in its family (the Weibull for PH, the
log-logistic for PO, or their like on the whole line), and most baselines are
close to it over the few times in the data where they are far out in the lower
tail. So that law is fitted, and the start is the member of the family that
has its level and slope at a time in the middle of the data, with its
coefficients.

That member can be out of floating point's reach (a Weibull's scale of 1e1378
for a date in days), and the law itself then says what the family can do, but
only where the family does come close to it: not in the upper tail of a PH
baseline, where the hazard falls as a covariate far above 0 rises, nor that of
an InverseGaussian in either. So how close it is where it was last reached is
measured (:func:`_bend`). In the upper tail of a PH baseline the cumulative
hazard can begin at a time ``m``, as a LogNormal's comes to a constant times
``(log t - m)**2``, and the higher peak is where that is a little before the
first failure: the start there has the slope of such a one (``_BEGINS``), which
found the 3 higher peaks missed in 90 random fits.

A family of one parameter has a slope of its own there, so the law is fitted
with that held. One of three or four starts at the regression of the family
that it contains (``_CONTAINED``), which it can be no worse than. That of a
GeneralizedF starts there wherever the covariates are (``STARTS_INSIDE``).

**Rows seen in a window.** A baseline on the whole line fitted on its own to
truncated rows can lie far below them: a Normal of mean -318 for lives of 1 to
20 with entry times, nearly an exponential law over them. The search begins
there, and can end there too: of 1,012 random PO fits of a Normal, Gumbel,
GumbelLEV or Logistic baseline, 35 said "no finite maximum" of data that have
one, and so did 3 of some 850 of an AFT, all of them refits to resamples, which
can be given a baseline that has run off. (None of some 500 of a PH did, and
none of a baseline on the times above 0.) So where the first search ends at no
peak there is another, from the baseline fitted without the windows, and for PO
one from the law above where that ends at none either; 2 of the 35 are left.
Where the first search of a PO fit ends at a peak, it stays, and the user is
told of a higher one that the other start finds.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import root

from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.weights import as_weighted

from ._log_age import name_of_ours
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

#: How many standard deviations from 0 a covariate's mean must be. A second
#: start took random fits of nine families to a higher peak in none of 675 at
#: 3 or less, 2 of 225 at 4.5, 15 at 8 and 47 at 30, by up to 58 in
#: log-likelihood, and those of PH only from about 15 on. It doubles the time.
_FAR = {PROPORTIONAL_ODDS: 4.0, PROPORTIONAL_HAZARD: 10.0}
#: The most that the log of the baseline's odds (or cumulative hazard) goes
#: in the first step on the way from the start to ``Z = 0``.
_STEP = 5.0
#: The most steps on that way.
_ROOTS = 100
#: The level at which the slope of a family of one parameter is read: far
#: enough down the lower tail that it no longer changes.
_DEEP = -50.0
#: The most that a baseline may bend away from its law (:func:`_bend`) and be
#: like it.
_ALIKE = 0.2
#: The level at Z = 0 at which a family's likelihood is read for those beyond
#: (the exponential of the rest must be a double), and the least that does.
_DEEPEST = 600.0
_DEEP_ENOUGH = 20.0
#: By how many e-folds a Gompertz's hazard rises over the ages, where its
#: search starts next to a constant one (:func:`constant_hazard`).
_NEXT_TO_LEVEL = 0.1
#: The slope in the upper tail of a PH baseline, times how long before the time
#: in the middle of the data the first failure was.
_BEGINS = 1.3


def _gamma_of(alpha: float, beta: float) -> tuple[float, float, float]:
    """The GeneralizedGamma that is a Weibull."""
    return float(np.log(alpha)), 1.0 / beta, 1.0


def _f_of_loglogistic(alpha: float, beta: float) -> tuple:
    """The GeneralizedF that is a LogLogistic."""
    return float(np.log(alpha)), np.sqrt(2.0) / beta, 0.0, 1.0


def _f_of_gamma(mu: float, sigma: float, Q: float) -> tuple:
    """The GeneralizedF that is a GeneralizedGamma, but for rounding: they are
    its limit as ``P`` falls to 0."""
    return mu, sigma, Q, 1e-12


#: The families of more than two parameters, each with those that it contains,
#: for a regression of each kind, and their parameters as those of the family.
_CONTAINED: dict[str, dict[str, tuple[tuple[str, Callable], ...]]] = {
    "ExpoWeibull": {
        PROPORTIONAL_ODDS: (("Weibull", lambda a, b: (a, b, 1.0)),),
        PROPORTIONAL_HAZARD: (("Weibull", lambda a, b: (a, b, 1.0)),),
    },
    "GeneralizedGamma": {
        PROPORTIONAL_ODDS: (("Weibull", _gamma_of),),
        PROPORTIONAL_HAZARD: (("Weibull", _gamma_of),),
    },
    "GeneralizedF": {
        kind: (
            ("GeneralizedGamma", _f_of_gamma),
            ("LogLogistic", _f_of_loglogistic),
        )
        for kind in (
            PROPORTIONAL_ODDS,
            PROPORTIONAL_HAZARD,
            ACCELERATED_FAILURE_TIME,
        )
    },
}
#: The families whose own search starts from those they contain, wherever the
#: covariates are: from the family's fit without covariates it took 15 to 120
#: seconds, and could end far below them.
STARTS_INSIDE = ("GeneralizedF",)
#: Where the search from a limit of ``P`` at 0 starts: next to the limit the
#: likelihood is level in ``P``, and a higher peak away from it is missed.
_OFF_THE_LIMIT = 0.1
#: Where it starts from a ``Q`` of 0, at which the automatic gradient in ``Q``
#: is 0 (that of ``|Q|``): the search never left it.
_OFF_ZERO = 1e-3


def law_of(kind: str, dist: Any) -> tuple[Any, str]:
    """The regression of ``kind`` that a move of the covariates' origin keeps
    in its family, on the times of the baseline ``dist``, and its name."""
    import surpyval as sp

    logs = float(dist.support[0]) == 0.0
    if kind == PROPORTIONAL_ODDS:
        name = "LogLogistic" if logs else "Logistic"
        return sp.PO(getattr(sp, name)), f"PO({name})"
    name = "Weibull" if logs else "Gumbel"
    return sp.PH(getattr(sp, name)), f"PH({name})"


def is_far(kind: str, Z: npt.NDArray) -> bool:
    """Whether some covariate's mean is as many of its standard deviations
    from 0 as ``_FAR`` says for a regression of ``kind``."""
    spread = np.std(Z, axis=0)
    far = np.abs(np.mean(Z, axis=0)) >= _FAR.get(kind, np.inf) * spread
    return bool(np.any(far & (spread > 0)))


def can_begin_below(dist: Any, data: SurpyvalData) -> bool:
    """Whether the search of a regression with the baseline ``dist`` can
    begin far below the data: a baseline on the whole line, and rows seen in
    a window."""
    return (
        float(dist.support[0]) == -np.inf
        and not getattr(dist, "discrete", False)
        and bool(np.any(np.isfinite(np.asarray(data.t, dtype=float))))
    )


@by_a_search()
def without_windows(dist: Any, data: SurpyvalData) -> npt.NDArray | None:
    """The parameters of ``dist`` fitted to ``data`` as if no row had been
    seen in a window; ``None`` where that has no maximum."""
    with ignoring_warnings(), np.errstate(all="ignore"):
        try:
            found = dist.fit(data.x, c=data.c, n=data.n, w=data.w)
        except ValueError:
            return None
    if found.maximum == "no finite maximum":
        return None
    return np.asarray(found.params, dtype=float)


def _level_and_slope(
    kind: str, dist: Any, params: npt.NDArray, t: float, logs: bool
) -> npt.NDArray:
    """The log of the baseline's cumulative hazard (PH) or odds of failure
    (PO) at ``t``, and the log of its slope there in ``t``, or with
    ``logs`` in its log."""
    at = np.array([t])

    def of(f: Any) -> float:
        return float(np.asarray(f(at, *params))[0])

    log_F, log_S = of(dist.log_ff), of(dist.log_sf)
    # (a difference of two logs in the thousands of millions has no digits
    # left: far out in the upper tail the hazard is taken as it is)
    log_h = np.log(of(dist.hf)) if log_S < -1.0 else of(dist.log_df) - log_S
    if kind == PROPORTIONAL_ODDS:
        level = log_F - log_S
        slope = log_h - log_F
    else:
        # (the cumulative hazard is the probability, where that is tiny)
        level = np.log(-log_S) if log_F > -30.0 else log_F
        slope = log_h - level
    return np.array([level, slope + (np.log(t) if logs else 0.0)])


class FarStart(NamedTuple):
    """The second start of a fit whose covariates are far from 0."""

    #: The baseline's parameters and the coefficients, or ``None`` where no
    #: member of the family that floating point can hold is as wanted (a
    #: Weibull's scale of 1e-700).
    params: npt.NDArray | None
    #: The one as far out towards it as floating point holds the family's
    #: likelihood, with the share of the coefficients that gives, if any.
    tip: npt.NDArray | None
    #: The negative log-likelihood of the law that it is meant to be close to,
    #: whether that is at a peak, and the numbers of its coefficients that run
    #: off where it is not.
    neg_ll: float
    peak: bool
    runs: tuple[int, ...]
    #: Whether the family is so like the law there that a coefficient has a
    #: finite estimate in the one if it has in the other.
    like: bool
    #: The negative log-likelihood of the family as far out as floating point
    #: holds it, the rest of the way made up by a constant (:func:`_deep`), and
    #: about how much that can differ from the family's so far out.
    deep: float
    off: float


def far_start(
    kind: str, dist: Any, data: SurpyvalData, params: npt.NDArray
) -> FarStart | None:
    """The start for ``dist``'s regression of ``kind`` on ``data`` from the
    law that it is close to; ``params`` is the baseline that the first search
    started from. ``None`` for a discrete family, and for one of more than two
    parameters that is not in ``_CONTAINED``."""
    low, high = (float(v) for v in dist.support)
    if len(params) > 2:
        return _contained(kind, dist, data)
    if (
        getattr(dist, "discrete", False)
        or low not in (0.0, -np.inf)
        or high != np.inf
    ):
        return None
    logs = low == 0.0
    close, _ = law_of(kind, dist)
    up = 1.0 if kind == PROPORTIONAL_ODDS else -1.0
    low_end, high_end, codes = rows_as_read(data.x, data.c, data.t)
    middle = 0.5 * (low_end + high_end)
    ended = codes != 1
    t = float(np.median(middle[ended] if np.any(ended) else middle))
    held = None
    if len(params) == 1:
        down = np.array([_DEEP, 0.0])
        with np.errstate(all="ignore"):
            below, _ = _member(kind, dist, params, down, t, logs)
            if below is None:
                return None
            slope = _level_and_slope(kind, dist, below, t, logs)[1]
        held = {close.dist.parameter_names[1]: float(np.exp(slope))}
    # (not in ``quiet_maximum_warnings``: a baseline with no maximum is then
    # the start, at its limit, and the search can end there)
    with ignoring_warnings(), np.errstate(all="ignore"):
        law = _fitted(
            functools.partial(close.fit, center=True, fixed=held), data
        )
        if law is None:
            return None
        beta = np.asarray(law.params[2:], dtype=float)
        wanted = _level_and_slope(kind, close.dist, law.params[:2], t, logs)
        means = float(wanted[0])
        # From the covariate means to Z = 0
        wanted[0] += up * float(beta @ law.center)
        if kind == PROPORTIONAL_HAZARD and wanted[0] > 0.0:
            first = float(np.min(middle[ended] if np.any(ended) else middle))
            before = np.log(t / first) if logs and first > 0 else t - first
            if before > 0.0:
                wanted[1] = np.log(_BEGINS / before)
        found, last = _member(kind, dist, params, wanted, t, logs)
        seen = np.concatenate([low_end, high_end])
        bend = _bend(kind, dist, last, t, logs, seen[np.isfinite(seen)])
        deep, off, tip = _deep(
            kind,
            dist,
            data,
            params,
            wanted,
            (means, beta, law.center),
            t,
            logs,
        )
    return FarStart(
        None if found is None else np.array([*found, *beta]),
        tip,
        # (as the search has it, of the weights scaled to a mean of 1)
        float(law.neg_ll()) / as_weighted(1.0, data.n, data.w),
        law.maximum in PASSED_CHECKS,
        _runs(law, 2),
        bend < _ALIKE,
        deep,
        off,
    )


def _contained(kind: str, dist: Any, data: SurpyvalData) -> FarStart | None:
    """The start of a family of more than two parameters: the likeliest fit of
    the regressions whose baselines are the families that it contains."""
    # (those that its search started from: far from 0 they take a minute. It
    # starts from none that is refused, and they are what is wanted here)
    found = getattr(data, "_contained_fits", [])
    if found == []:
        found = contained_fits(kind, dist, data, anyway=True)
    return found[0] if found else None


def contained_fits(
    kind: str, dist: Any, data: SurpyvalData, anyway: bool = False
) -> list[FarStart] | None:
    """The fits of the regressions of ``kind`` whose baselines are the
    families that ``dist`` contains (``_CONTAINED``), as those of ``dist``, the
    likeliest first; ``None`` where it is not known to contain one or none can
    be fitted. Those that refuse the data as having no maximum are left out,
    or made all the same with ``anyway`` (:func:`_fitted`)."""
    import surpyval as sp

    known = _CONTAINED.get(name_of_ours(dist), {}).get(kind)
    if known is None:
        return None
    family = {
        PROPORTIONAL_ODDS: sp.PO,
        PROPORTIONAL_HAZARD: sp.PH,
        ACCELERATED_FAILURE_TIME: sp.AFT,
    }[kind]
    out, fitted = [], False
    for name, own in known:
        inner = getattr(sp, name)
        with ignoring_warnings(), np.errstate(all="ignore"):
            try:
                found = _fitted(family(inner).fit, data, anyway)
            except NoFiniteMaximumError:
                fitted = True
                continue
            if found is None:
                continue
            fitted, k = True, len(inner.parameter_names)
            coefs = np.nan_to_num(found.params[k:], nan=0.0)
            params = np.array([*own(*found.params[:k]), *coefs])
        out.append(
            FarStart(
                params if np.all(np.isfinite(params)) else None,
                None,
                float(found.neg_ll()) / as_weighted(1.0, data.n, data.w),
                found.maximum in PASSED_CHECKS,
                _runs(found, k),
                True,
                np.inf,
                np.inf,
            )
        )
    if not fitted:
        return None
    return sorted(out, key=lambda one: one.neg_ll)


def inside_starts(
    kind: str, dist: Any, data: SurpyvalData
) -> list[tuple[npt.NDArray, npt.NDArray]]:
    """The starts of the search of a family of ``STARTS_INSIDE``: each of the
    fits of :func:`contained_fits`, the likeliest first, as a point to search
    from (a little away from a limit of the family) and as it is. ``data``
    keeps the fits."""
    out = []
    found = contained_fits(kind, dist, data)
    vars(data)["_contained_fits"] = found
    for one in found or []:
        if one.params is not None:
            near = one.params.copy()
            near[3] = max(near[3], _OFF_THE_LIMIT)
            if near[2] == 0.0:
                near[2] = _OFF_ZERO
            out.append((near, one.params))
    return out


def _fitted(fit: Callable, data: SurpyvalData, anyway: bool = True) -> Any:
    """``fit`` of ``data``; where it refuses them as having no maximum, with
    ``anyway``, the fit made all the same, which ends where next to nothing is
    left to gain; ``None`` where there is no fit."""
    given = {"c": data.c, "n": data.n, "t": data.t, "w": data.w}
    try:
        return fit(data.x, data.Z, **given)
    except NoFiniteMaximumError:
        if not anyway:
            raise
        try:
            with fit_anyway():
                return fit(data.x, data.Z, **given)
        except ValueError:
            return None
    except ValueError:
        return None


@by_a_search()
def constant_hazard(
    kind: str, dist: Any, data: SurpyvalData, held: dict[str, float]
) -> npt.NDArray | None:
    """The parameters of a Gompertz ``dist`` that is next to the exponential
    law it contains, and coefficients, from the regression of ``kind`` with
    that law as its baseline and the coefficients of ``held`` at their values;
    ``None`` for another family, or where that has no fit.

    A Gompertz's search can take its rate to 0 under a hazard that falls. In a
    window that comes no higher than the exponential law does, inside the
    family, and the peak can be on the other side of that."""
    import surpyval as sp

    if name_of_ours(dist) != "Gompertz" or set(held) & set(dist.param_map):
        return None
    family = {
        PROPORTIONAL_ODDS: sp.PO,
        PROPORTIONAL_HAZARD: sp.PH,
        ACCELERATED_FAILURE_TIME: sp.AFT,
    }[kind]
    fit = functools.partial(family(sp.Exponential).fit, fixed=held or None)
    with ignoring_warnings(), np.errstate(all="ignore"):
        found = _fitted(fit, data)
        if found is None:
            return None
        rate, *coefs = np.nan_to_num(found.params, nan=0.0)
        ages = np.nanmax(np.where(np.isfinite(data.x), data.x, np.nan))
        if kind == ACCELERATED_FAILURE_TIME:
            ages = ages * np.exp(np.max(np.asarray(data.Z) @ coefs))
        start = np.array([_NEXT_TO_LEVEL / ages, rate, *coefs])
    return start if np.all(np.isfinite(start)) and rate > 0 else None


def _runs(model: Any, k_dist: int) -> tuple[int, ...]:
    """The numbers of the coefficients that run off in ``model``'s fit."""
    gone = getattr(model, "_runaway", None) or {}
    return tuple(sorted(i - k_dist for i in gone if i >= k_dist))


def _deep(
    kind: str,
    dist: Any,
    data: SurpyvalData,
    params: npt.NDArray,
    wanted: npt.NDArray,
    law: "tuple[float, npt.NDArray, npt.NDArray]",
    t: float,
    logs: bool,
) -> tuple[float, float, npt.NDArray | None]:
    """``(neg_ll, off, tip)``: the negative log-likelihood of the member of the
    family that has the slope wanted and is as deep in the tail as a double
    holds, the level that it lacks put in the linear predictor; and how much it
    differs from the same half as deep. The shape of a baseline over the data
    changes as one over its depth, or faster, so that is about the most that it
    can differ from the members beyond. ``law`` is its level at the covariate
    means, its coefficients and those means. Both are infinite where no member
    has the slope, or none is deep: the family is not close to its law.
    ``tip`` is that member with as much of the coefficients as it has room
    for (:class:`FarStart`)."""
    import surpyval as sp

    means, beta, center = law
    here = _level_and_slope(kind, dist, params, t, logs)
    goal = np.array([here[0], wanted[1]])
    start, _ = _member(kind, dist, params, goal, t, logs)
    if start is None:
        return np.inf, np.inf, None
    rows = copy.copy(data)
    Z = np.asarray(data.Z, dtype=float) - center
    rows.add_covariates(np.column_stack([Z, np.ones(len(Z))]))
    fitter = (sp.PO if kind == PROPORTIONAL_ODDS else sp.PH)(dist)
    up = 1.0 if kind == PROPORTIONAL_ODDS else -1.0
    goal[0] = np.clip(wanted[0], -_DEEPEST, _DEEPEST)
    _, last = _member(kind, dist, start, goal, t, logs)
    goal[0] = 0.5 * _level_and_slope(kind, dist, last, t, logs)[0]
    half, _ = _member(kind, dist, start, goal, t, logs)
    way = float(wanted[0]) - means
    share = (2.0 * float(goal[0]) - means) / way if way else 1.0
    tip = np.array([*last, *(share * beta)])
    if half is None or abs(goal[0]) < 0.5 * _DEEP_ENOUGH:
        return np.inf, np.inf, tip
    whole, less = (
        float(fitter.neg_ll(rows, *p, *beta, up * (level - means)))
        for p, level in ((last, 2.0 * goal[0]), (half, goal[0]))
    )
    if not (np.isfinite(whole) and np.isfinite(less)):
        return np.inf, np.inf, tip
    return whole, abs(whole - less), tip


def _bend(
    kind: str,
    dist: Any,
    params: npt.NDArray,
    t: float,
    logs: bool,
    x: npt.NDArray,
) -> float:
    """How far the log of the baseline's odds (PO) or cumulative hazard (PH)
    is, at the ends of ``x``, from the straight line through it at ``t``: in
    the time, or with ``logs`` in its log, as the law of its kind has it."""
    if logs:
        x = x[x > 0.0]
    level, slope = _level_and_slope(kind, dist, params, t, logs)
    slope = np.exp(slope)
    most = 0.0
    for end in (np.min(x), np.max(x)):
        there = _level_and_slope(kind, dist, params, float(end), logs)[0]
        along = np.log(end / t) if logs else end - t
        most = max(most, abs(float(there - level - slope * along)))
    return most if np.isfinite(most) else np.inf


def _member(
    kind: str,
    dist: Any,
    params: npt.NDArray,
    wanted: npt.NDArray,
    t: float,
    logs: bool,
) -> tuple[npt.NDArray | None, npt.NDArray]:
    """The member of ``dist`` with the level and slope ``wanted`` at ``t``
    (the level alone, for a family of one parameter), reached from ``params``
    in steps, ``None`` where there is none that a double can hold; and the
    last that was reached on the way."""
    positive = np.array([b[0] is not None and b[0] >= 0 for b in dist.bounds])

    def back(u: npt.NDArray) -> npt.NDArray:
        return np.where(positive, np.exp(np.where(positive, u, 0.0)), u)

    params = np.asarray(params, dtype=float)
    u = np.where(positive, np.log(np.where(positive, params, 1.0)), params)
    here = _level_and_slope(kind, dist, params, t, logs)
    if not np.all(np.isfinite([*here, *wanted])):
        return None, params
    way = wanted - here
    share, before = 0.0, None
    step = min(1.0, _STEP / max(abs(float(way[0])), _STEP))
    least = step / 64.0
    for _ in range(_ROOTS):
        # (steps that grow: a covariate of millions is a level of thousands)
        there = min(1.0, share + step)
        guess = u
        if before is not None:
            guess = u + (u - before[1]) * (there - share) / (share - before[0])
        goal = here + there * way
        try:
            found = root(
                lambda v: (
                    _level_and_slope(kind, dist, back(v), t, logs) - goal
                )[: u.size],
                guess,
            )
            reached = bool(np.all(np.abs(found.fun) < 1e-3))
        except (ValueError, ArithmeticError):
            reached = False
        if reached:
            before = share, u
            share, u, step = there, found.x, 2.0 * step
            if share == 1.0:
                return back(u), back(u)
        else:
            step *= 0.25
            if step < least:
                break
    return None, back(u)
