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

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import root

from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.weights import as_weighted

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
#: at a time on the way from the start to ``Z = 0``.
_STEP = 5.0
#: The level at which the slope of a family of one parameter is read: far
#: enough down the lower tail that it no longer changes.
_DEEP = -50.0
#: The most that a baseline may bend away from its law (:func:`_bend`) and be
#: like it.
_ALIKE = 0.2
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
    #: The negative log-likelihood of the law that it is meant to be close to,
    #: and whether that is at a peak.
    neg_ll: float
    peak: bool
    #: Whether the family is so like the law there that a coefficient has a
    #: finite estimate in the one if it has in the other.
    like: bool
    #: About how much the log-likelihoods of that law and of the member of the
    #: family that is meant to be close to it, or the last one towards it that
    #: floating point can hold, can differ.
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
    x = np.asarray(data.x, dtype=float)
    middle = x.mean(axis=1) if x.ndim == 2 else x
    ended = data.c != 1
    t = float(np.median(middle[ended] if np.any(ended) else middle))
    held = None
    if len(params) == 1:
        down = np.array([_DEEP, 0.0])
        with np.errstate(all="ignore"):
            deep, _ = _member(kind, dist, params, down, t, logs)
            if deep is None:
                return None
            slope = _level_and_slope(kind, dist, deep, t, logs)[1]
        held = {close.dist.parameter_names[1]: float(np.exp(slope))}
    # (not in ``quiet_maximum_warnings``: a baseline with no maximum is then
    # the start, at its limit, and the search can end there)
    with ignoring_warnings(), np.errstate(all="ignore"):
        try:
            law = close.fit(
                data.x,
                data.Z,
                c=data.c,
                n=data.n,
                t=data.t,
                w=data.w,
                center=True,
                fixed=held,
            )
        except NoFiniteMaximumError:
            return FarStart(None, np.inf, False, False, np.inf)
        except ValueError:
            return None
        beta = np.asarray(law.params[2:], dtype=float)
        wanted = _level_and_slope(kind, close.dist, law.params[:2], t, logs)
        # From the covariate means to Z = 0
        wanted[0] += up * float(beta @ law.center)
        if kind == PROPORTIONAL_HAZARD and wanted[0] > 0.0:
            first = float(np.min(middle[ended] if np.any(ended) else middle))
            before = np.log(t / first) if logs and first > 0 else t - first
            if before > 0.0:
                wanted[1] = np.log(_BEGINS / before)
        found, last = _member(kind, dist, params, wanted, t, logs)
        bend = _bend(kind, dist, last, t, logs, x[np.isfinite(x)])
    return FarStart(
        None if found is None else np.array([*found, *beta]),
        # (as the search has it, of the weights scaled to a mean of 1)
        float(law.neg_ll()) / as_weighted(1.0, data.n, data.w),
        law.maximum in PASSED_CHECKS,
        bend < _ALIKE,
        float(np.sum(data.n)) * bend,
    )


def _contained(kind: str, dist: Any, data: SurpyvalData) -> FarStart | None:
    """The start of a family of more than two parameters: the likeliest fit of
    the regressions whose baselines are the families that it contains."""
    # (those that its search started from: far from 0 they take a minute)
    found = getattr(data, "_contained_fits", None)
    if found is None:
        found = contained_fits(kind, dist, data)
    if found is None:
        return None
    return found[0] if found else FarStart(None, np.inf, False, False, np.inf)


def contained_fits(
    kind: str, dist: Any, data: SurpyvalData
) -> list[FarStart] | None:
    """The fits of the regressions of ``kind`` whose baselines are the
    families that ``dist`` contains (``_CONTAINED``), as those of ``dist``, the
    likeliest first; ``None`` where it is not known to contain one or none can
    be fitted."""
    import surpyval as sp

    known = _CONTAINED.get(getattr(dist, "name", ""), {}).get(kind)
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
                found = family(inner).fit(
                    data.x, data.Z, c=data.c, n=data.n, t=data.t, w=data.w
                )
            except NoFiniteMaximumError:
                fitted = True
                continue
            except ValueError:
                continue
            fitted, k = True, len(inner.parameter_names)
            coefs = np.nan_to_num(found.params[k:], nan=0.0)
            params = np.array([*own(*found.params[:k]), *coefs])
        out.append(
            FarStart(
                params if np.all(np.isfinite(params)) else None,
                float(found.neg_ll()) / as_weighted(1.0, data.n, data.w),
                found.maximum in PASSED_CHECKS,
                True,
                0.0,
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
    steps = int(abs(wanted[0] - here[0]) / _STEP) + 1
    for share in np.arange(1, steps + 1) / steps:
        goal = here + share * (wanted - here)
        try:
            found = root(
                lambda v: (
                    _level_and_slope(kind, dist, back(v), t, logs) - goal
                )[: u.size],
                u,
            )
        except (ValueError, ArithmeticError):
            return None, back(u)
        if not np.all(np.abs(found.fun) < 1e-3):
            return None, back(u)
        u = found.x
    return back(u), back(u)
