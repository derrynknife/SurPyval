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
log-logistic for PO, or their like on the whole line), and every baseline is
close to it over the few times in the data where they are far out in its lower
tail. So that law is fitted, and the start is the member of the family that
has its level and slope at a time in the middle of the data, with its
coefficients.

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

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import root

from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.weights import as_weighted

from .kinds import PROPORTIONAL_HAZARD, PROPORTIONAL_ODDS

#: How many standard deviations from 0 a covariate's mean must be. A second
#: start took random fits of nine families to a higher peak in none of 675 at
#: 3 or less, 2 of 225 at 4.5, 15 at 8 and 47 at 30, by up to 58 in
#: log-likelihood, and those of PH only from about 15 on. It doubles the time.
_FAR = {PROPORTIONAL_ODDS: 4.0, PROPORTIONAL_HAZARD: 10.0}
#: The most that the log of the baseline's odds (or cumulative hazard) goes
#: at a time on the way from the start to ``Z = 0``.
_STEP = 5.0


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
    log_F, log_S, log_f = (
        float(np.asarray(f(at, *params))[0])
        for f in (dist.log_ff, dist.log_sf, dist.log_df)
    )
    if kind == PROPORTIONAL_ODDS:
        level = log_F - log_S
        slope = log_f - log_F - log_S
    else:
        level = np.log(-log_S)
        slope = log_f - log_S - level
    return np.array([level, slope + (np.log(t) if logs else 0.0)])


class FarStart(NamedTuple):
    """The second start of a fit whose covariates are far from 0."""

    #: The baseline's parameters and the coefficients, or ``None`` where no
    #: member of the family that floating point can hold is as wanted (a
    #: Weibull's scale of 1e-700).
    params: npt.NDArray | None
    #: The negative log-likelihood of the law that it is close to.
    neg_ll: float


def far_start(
    kind: str, dist: Any, data: SurpyvalData, params: npt.NDArray
) -> FarStart | None:
    """The start for ``dist``'s regression of ``kind`` on ``data`` from the
    law that it is close to; ``params`` is the baseline that the first search
    started from. ``None`` for all but a continuous family of two
    parameters."""
    import surpyval as sp

    low, high = (float(v) for v in dist.support)
    if (
        getattr(dist, "discrete", False)
        or len(params) != 2
        or low not in (0.0, -np.inf)
        or high != np.inf
    ):
        return None
    logs = low == 0.0
    close: Any
    if kind == PROPORTIONAL_ODDS:
        close, up = sp.PO(sp.LogLogistic if logs else sp.Logistic), 1.0
    else:
        close, up = sp.PH(sp.Weibull if logs else sp.Gumbel), -1.0
    x = np.asarray(data.x, dtype=float)
    middle = x.mean(axis=1) if x.ndim == 2 else x
    ended = data.c != 1
    t = float(np.median(middle[ended] if np.any(ended) else middle))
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
            )
        except ValueError:
            return None
        beta = np.asarray(law.params[2:], dtype=float)
        wanted = _level_and_slope(kind, close.dist, law.params[:2], t, logs)
        # From the covariate means to Z = 0
        wanted[0] += up * float(beta @ law.center)
        try:
            found = _member(kind, dist, params, wanted, t, logs)
        except (ValueError, ArithmeticError):
            found = None
    return FarStart(
        None if found is None else np.array([*found, *beta]),
        # (as the search has it, of the weights scaled to a mean of 1)
        float(law.neg_ll()) / as_weighted(1.0, data.n, data.w),
    )


def _member(
    kind: str,
    dist: Any,
    params: npt.NDArray,
    wanted: npt.NDArray,
    t: float,
    logs: bool,
) -> npt.NDArray | None:
    """The member of ``dist`` with the level and slope ``wanted`` at ``t``,
    reached from ``params`` in steps; ``None`` where there is none."""
    positive = np.array([b[0] is not None and b[0] >= 0 for b in dist.bounds])

    def back(u: npt.NDArray) -> npt.NDArray:
        return np.where(positive, np.exp(np.where(positive, u, 0.0)), u)

    params = np.asarray(params, dtype=float)
    u = np.where(positive, np.log(np.where(positive, params, 1.0)), params)
    here = _level_and_slope(kind, dist, params, t, logs)
    if not np.all(np.isfinite([*here, *wanted])):
        return None
    steps = int(abs(wanted[0] - here[0]) / _STEP) + 1
    for share in np.arange(1, steps + 1) / steps:
        goal = here + share * (wanted - here)
        found = root(
            lambda v: _level_and_slope(kind, dist, back(v), t, logs) - goal, u
        )
        if not np.all(np.abs(found.fun) < 1e-3):
            return None
        u = found.x
    return back(u)
