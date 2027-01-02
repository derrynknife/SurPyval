"""
Fitter for shared-frailty proportional-hazards models.

The frailty enters as a random multiplier on the hazard shared within a group,
so the conditional cumulative hazard of an observation is ``u * eta * H0(t)``
with ``eta = exp(beta'Z)``. Integrating the frailty out of a group's
likelihood leaves, with ``D`` the number of events in the group and ``H`` the
sum of ``eta * H0`` over its observations,

.. math::
    \\sum_{\\text{events}} \\log(h_0 \\, \\eta)
    + \\log \\int u^D e^{-u H} \\, dG_\\theta(u).

A Gamma frailty of mean 1 and variance ``theta`` (the default family)
integrates out in closed form,

.. math::
    - \\tfrac{1}{\\theta}\\log\\theta - \\log\\Gamma(\\tfrac{1}{\\theta})
    + \\log\\Gamma(D + \\tfrac{1}{\\theta})
    - (D + \\tfrac{1}{\\theta}) \\log(H + \\tfrac{1}{\\theta}),

with posterior frailty ``(D + 1/theta) / (H + 1/theta)``. A log-normal
frailty (``family="lognormal"``: ``u = exp(w)``, ``w ~ N(0, theta)``) has no
closed form; its integral is computed by adaptive Gauss-Hermite quadrature
(``families.py``). Rows with delayed entry (``tl``), and left- and
interval-censored ones (``c = -1`` and ``2``), have the likelihood of
``_entry_interval.py``. The ordinary parametric MLE is not touched; this
module maximises its own marginal likelihood on a fresh optimiser.
"""

import copy
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from autograd.extend import defvjp, primitive
from autograd.scipy.special import gammaln as _ad_gammaln
from scipy.optimize import minimize
from scipy.special import gammaln

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.fitters import at_boundary_maximum
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
    penalty_from_df,
)
from surpyval.utils import (
    check_covariate_rows,
    finite_covariate_mask,
    xcnt_handler,
)
from surpyval.utils.covariates import (
    coefficient_floor,
    coefficient_names,
    in_age_units,
)
from surpyval.utils.dataframe import (
    as_pandas,
    check_columns,
    exact_or_range_frame,
    fit_from_columns,
)
from surpyval.utils.fitter_repr import FitterRepr, baseline_name
from surpyval.utils.linalg import curvature_scales, numerical_hessian
from surpyval.utils.no_maximum import (
    AT_A_MAXIMUM,
    PASSED_CHECKS,
    estimates_only_active,
    quiet_maximum_warnings,
    reached,
)
from surpyval.utils.no_maximum_proof import rows_of
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import refuses_other_letters, who_takes

from .._aliasing import expand, fit_columns
from .._discrete_baseline import refuse_discrete_baseline
from .._fit_skeleton import (
    _gradient,
    alias_coefficients,
    check_baseline_support,
    judge_search,
    natural_information,
    optimise_ph,
    origin_entry,
    require_finite_fit,
    say_verdict,
)
from .._no_maximum import (
    COVARIATES,
    FRAILTY,
    baseline_start,
    refusal_wanted,
    refuse_one_age,
    refuse_separated,
)
from ..kinds import PROPORTIONAL_HAZARD
from ..proportional_hazards.cox_likelihood import strata_labels
from ..regression_data import FrameDesign, regression_times
from ._entry_interval import (
    EntryIntervalRows,
    check_entry_selects,
    check_interval_family,
    log_hazard,
    log_multiplier,
    ran_off,
)
from ._late_groups import Climbed, at_an_end, settled, with_raised_hazard
from ._ordinary_peak import ordinary_peak, variances, warn_ordinary
from ._variance_proof import (
    NOT_COMPARED,
    OTHER_BASELINE,
    OTHER_KIND,
    Cause,
    Ceiling,
    prove_gamma,
    proven_name,
    refuse_tied,
    tied_words,
    watched,
    without_is_higher,
)
from .families import (
    LAPLACE_FAMILIES,
    check_family,
    laplace_log_integral,
    lognormal_log_integral,
    lognormal_posterior_mean,
    posterior_mean,
    whole_counts,
)
from .frailty_model import FrailtyModel


def _make_transforms(dist: Any, k_dist: int, family: str = "gamma") -> tuple[
    Callable[[npt.NDArray, int], npt.NDArray],
    Callable[..., npt.NDArray],
]:
    """Per-parameter (natural <-> unconstrained) maps for the optimiser.

    Baseline parameters follow the distribution's bounds (log for a positive
    parameter, logit for a ``(0, 1)`` parameter, identity otherwise); the
    coefficients are unconstrained; ``theta`` is positive, so log, except
    the positive stable frailty's, ``1 - alpha`` in (0, 1), so logit (which
    is ``log theta`` to within ``theta`` as ``theta -> 0``).
    """
    stable = family == "positive_stable"
    forms = []
    for low, high in dist.bounds[:k_dist]:
        if low == 0 and high is None:
            forms.append("log")
        elif (low, high) == (0, 1):
            forms.append("logit")
        else:
            forms.append("id")

    def to_unc(nat: npt.NDArray, n_beta: int) -> npt.NDArray:
        out = []
        for i, f in enumerate(forms):
            v = nat[i]
            if f == "log":
                out.append(np.log(v))
            elif f == "logit":
                out.append(np.log(v / (1 - v)))
            else:
                out.append(v)
        out.extend(nat[k_dist : k_dist + n_beta])  # beta: identity
        if stable:
            out.append(np.log(nat[-1] / (1 - nat[-1])))  # theta: logit
        else:
            out.append(np.log(nat[-1]))  # theta: log
        return np.array(out, dtype=float)

    def to_nat(unc: npt.NDArray, n_beta: int, ops: Any = None) -> npt.NDArray:
        # ``ops`` as for ``_neg_ll_natural``.
        xp = (ops or _NUMPY).np
        out = []
        for i, f in enumerate(forms):
            v = unc[i]
            if f == "log":
                out.append(xp.exp(v))
            elif f == "logit":
                out.append(1.0 / (1.0 + xp.exp(-v)))
            else:
                out.append(v)
        out.extend(unc[k_dist + i] for i in range(n_beta))
        if stable:
            out.append(1.0 / (1.0 + xp.exp(-unc[-1])))
        else:
            out.append(xp.exp(unc[-1]))
        return xp.array(out)

    return to_unc, to_nat


def _log_rising_ratio(
    D: npt.NDArray, theta: float, ops: Any = None
) -> npt.NDArray:
    """
    ``log Gamma(D + 1/theta) - log Gamma(1/theta) - D log(1/theta)``,
    computed without cancellation.

    Written directly, the three terms are each of size about
    ``(1/theta) log(1/theta)`` while their difference is at most of order
    ``D^2 theta``, so for a small ``theta`` round-off swamps the answer. For
    an integer ``D`` the ratio is the product ``prod_{k<D} (1 + k theta)``,
    so its log is a sum of ``log1p`` terms; a non-integer ``D`` (fractional
    weights) uses the gamma functions, or their Stirling series once
    ``theta`` is small enough for the gamma functions to cancel. ``ops`` as
    for ``FrailtyFitter._neg_ll_natural``.
    """
    ops = ops or _NUMPY
    xp = ops.np
    D = np.asarray(D, dtype=float)
    integer = np.isclose(D, np.round(D), rtol=0.0, atol=1e-9)
    # Written without assignment into an array, so that autograd can
    # differentiate it in theta: each form is evaluated where it is used
    # (the integer one at 0 on the other rows), and the rows pick theirs.
    d_int = np.where(integer, np.round(D), 0.0).astype(int)
    k = np.arange(max(int(d_int.max(initial=0)), 0), dtype=float)
    cumulative = xp.concatenate([np.zeros(1), xp.cumsum(xp.log1p(k * theta))])
    out = cumulative[d_int]
    if (~integer).any():
        d = D
        if theta < 1e-6:
            # the Stirling series in theta = 1/a (Bernoulli polynomials),
            # where the gamma functions below would cancel
            d2 = d * (d - 1.0)
            other = (
                d2 / 2.0 * theta
                - d2 * (2.0 * d - 1.0) / 12.0 * theta**2
                + d2**2 / 12.0 * theta**3
            )
        else:
            it = 1.0 / theta
            other = ops.gammaln(d + it) - ops.gammaln(it) - d * xp.log(it)
        out = xp.where(integer, out, other)
    return out


def _group_frailty_ll(
    D: npt.NDArray,
    H: npt.NDArray,
    theta: float,
    ops: Any = None,
    family: str = "gamma",
) -> npt.NDArray:
    """
    Each group's frailty term of the marginal log-likelihood,
    ``log E[u^D exp(-u H)]``. For the gamma frailty it is

    .. math::
        -\\tfrac{1}{\\theta}\\log\\theta - \\log\\Gamma(\\tfrac{1}{\\theta})
        + \\log\\Gamma(D + \\tfrac{1}{\\theta})
        - (D + \\tfrac{1}{\\theta}) \\log(H + \\tfrac{1}{\\theta}),

    rearranged so that it stays accurate as ``theta -> 0``: it equals
    ``log_rising_ratio(D, theta) - (D + 1/theta) log1p(H theta)``, which
    tends to ``-H`` -- the no-frailty (proportional-hazards) contribution.
    The log-normal frailty's has no closed form and is computed by
    quadrature (``families.lognormal_log_integral``); it tends to ``-H``
    too. ``ops`` as for ``FrailtyFitter._neg_ll_natural``.
    """
    xp = (ops or _NUMPY).np
    if family == "lognormal":
        return lognormal_log_integral(D, H, theta, ops)
    if family in LAPLACE_FAMILIES:
        # closed forms (``families.py``), which tend to -H as theta -> 0
        return laplace_log_integral(family, D, H, theta)
    if theta * max(xp.max(H), np.max(D), 1.0) ** 2 < _EPS:
        # theta is too small to change any group's term by more than
        # rounding (each correction to the no-frailty value -H is of order
        # theta H^2, theta D H or theta D^2), and the terms below divide by
        # it: the limit itself. (Its derivatives in beta must stay finite
        # there too, for the fit's check of its answer, #392.)
        return -1.0 * H
    return _log_rising_ratio(D, theta, ops) - (
        D * xp.log1p(H * theta) + xp.log1p(H * theta) / theta
    )


_EPS = float(np.finfo(float).eps)

#: ``theta`` on the search's scale where every group's term is that of no
#: frailty (``theta`` of 1e-26).
NO_FRAILTY = -60.0
#: The variance from which the peak at, or next to, no frailty is searched.
BESIDE_NONE = 1e-3
#: And one so near it that a search that cannot go up from there ends at none.
NEXT_TO_NONE = 1e-8

#: Each group's frailty term, under the name other packages import (the
#: Bayesian fit's group log-likelihoods, :mod:`surpyval.bayes.frailty`).
group_frailty_ll = _group_frailty_ll


def _natural_covariance(
    nll_nat: Callable, nat: npt.NDArray, exact: "npt.NDArray | None"
) -> "npt.NDArray | None":
    """The covariance of the natural parameters: the inverse of the ``exact``
    information, or of a numerical one where there is none; ``None`` where it
    has no finite inverse."""
    with np.errstate(all="ignore"):
        try:
            if exact is not None:
                Hmat = exact
            else:
                # The baseline's and the coefficients' steps are a
                # thousandth of their scale in the likelihood, not a
                # fraction of each parameter floored at 1: an
                # exponential baseline's rate of 2.4e-5 (times in
                # seconds) was stepped by 40% of itself, and its
                # standard error was 37% off the one in hours. The
                # frailty variance has no unit and keeps its step.
                steps = 1e-5 * np.maximum(np.abs(nat), 1.0)
                scales = curvature_scales(nll_nat, nat)
                usable = np.isfinite(scales) & (scales > 0)
                usable[-1] = False
                steps = np.where(usable, 1e-3 * scales, steps)
                Hmat = numerical_hessian(nll_nat, nat, step=steps)
            cov = np.linalg.inv(Hmat)
        except np.linalg.LinAlgError:
            return None
    return cov if np.all(np.isfinite(cov)) else None


def _held_covariance(
    nll_nat: Callable, nat: npt.NDArray
) -> "npt.NDArray | None":
    """The covariance of every parameter but ``theta``, with ``theta`` held
    at its boundary 0 (where the model is the one without frailty), and
    ``nan`` in ``theta``'s row and column: ``theta`` on its boundary has
    no Wald standard error (its estimate's distribution there is half a
    point mass at 0), so none is reported. The others' is the inverse of
    the information of the model without frailty, by the numerical
    Hessian of the fit's own fallback (steps from the likelihood's
    curvature)."""
    k = nat.size - 1
    base = np.array(nat, dtype=float)
    base[-1] = 0.0

    def reduced(v: npt.NDArray) -> float:
        return nll_nat(np.r_[v, 0.0])

    out = np.full((k + 1, k + 1), np.nan)
    with np.errstate(all="ignore"):
        try:
            steps = 1e-5 * np.maximum(np.abs(base[:k]), 1.0)
            scales = curvature_scales(reduced, base[:k])
            usable = np.isfinite(scales) & (scales > 0)
            steps = np.where(usable, 1e-3 * scales, steps)
            cov = np.linalg.inv(
                numerical_hessian(reduced, base[:k], step=steps)
            )
        except np.linalg.LinAlgError:
            return out
    if np.all(np.isfinite(cov)):
        out[:k, :k] = cov
    return out


#: A frailty variance above this is said to be very large: at 100 the
#: hazards of groups a standard deviation of the log frailty apart differ by
#: a factor of e^10 for a lognormal
LARGE_VARIANCE = 100.0


def warn_large_variance(
    theta: float, maximum: str, of: str = "frailty"
) -> None:
    """Say that a variance ``theta`` of the ``of``, estimated by a fit that
    ends at a maximum, is above any that groups usually have. (A fit that is
    not at one warns of that.)"""
    if not theta > LARGE_VARIANCE or maximum not in AT_A_MAXIMUM:
        return
    warnings.warn(
        f"The estimate of the {of} variance is very large ({theta:.4g}): "
        "the data hardly tell how much the groups differ, as where the "
        "failures of a group are all together or all at the end of its "
        "watch. The other estimates lean on it; compare them with those of "
        f"the fit without a {of}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


#: How many rows a fit may have for a second search within it: at most a
#: second or so more
MOST_ROWS_TO_LOOK_AGAIN = 5000


def looks_again(family: str, n_rows: int, n_groups: int) -> "float | None":
    """The variance from which a fit that ended at 0 is searched once more,
    as the likelihood can have a higher peak away from it (#2372); ``None``
    where that would take too long for a fit (``maximum_check()`` does it
    then)."""
    if n_groups < 2 or n_rows > MOST_ROWS_TO_LOOK_AGAIN:
        return None
    return second_start(family)


def second_start(family: str) -> float:
    """The variance of a second search, in the middle of the usual ones of a
    wide frailty (for the positive stable ``1 - alpha``)."""
    return 2.0 / 3.0 if family == "positive_stable" else 2.0


#: What the note on a variance of 0 adds where it is not proven the best:
#: what was tried at other variances, or that nothing was
LOOKED = " A second search, from a large variance, found no higher peak."
NOT_LOOKED = (
    " Only variances near 0 were searched: model.maximum_check() looks for a "
    "higher peak at a large one."
)


def what_was_tried(maximum: str, proven: bool, looked: bool) -> str:
    """What the note on a variance of 0 says of other variances."""
    if proven or maximum not in PASSED_CHECKS:
        return ""
    return LOOKED if looked else NOT_LOOKED


def why_no_frailty(n_groups: int, than: str) -> str:
    """Why a fit is one without a frailty."""
    if n_groups == 1:
        return "one group says nothing of how groups differ"
    return f"the {n_groups} groups differ no more than {than}"


def _warn_boundary(
    family: str, n_groups: int, local: bool = False, tried: str = ""
) -> None:
    """Say that ``theta`` is on its boundary 0 (no detectable frailty) and
    what that means for its inference; ``local`` for a fit at a local
    maximum, which has no likelihood ratio, and ``tried`` for what was
    tried of other variances."""
    # (with one group there is no frailty to test for)
    test = ""
    if n_groups > 1 and not local:
        test = (
            " Test theta = 0 by the likelihood ratio against the fit without "
            "frailty, whose null distribution on the boundary is a 50:50 "
            "mixture of 0 and chi-square(1) (Self and Liang 1987): halve "
            "chi-square(1)'s p-value."
        )
    warnings.warn(
        "The {} frailty's theta is estimated at its boundary 0: {}, so "
        "the fit is that model (every frailty 1). theta has no Wald "
        "standard error or interval there (nan), and those of the other "
        "parameters take it as known{}.{}{}".format(
            family.replace("_", " "),
            why_no_frailty(n_groups, "the model without frailty allows"),
            "" if local else "; use method='lr', whose interval starts at 0",
            tried if n_groups > 1 else "",
            test,
        ),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


#: The most times that a search on its way to a variance of 0 goes on
_ROUNDS_TO_NONE = 5


def _settle_on_zero_variance(fun: Callable, res: Any) -> Any:
    """Carry a frailty variance that the gradient search left on its way to
    the boundary at 0 the rest of the way there.

    ``theta`` is searched as ``log theta``, whose boundary is at minus
    infinity, and the gradient in ``log theta`` is ``theta`` times the one
    in ``theta``: on data with no detectable frailty BFGS stops at a small
    ``theta`` (1e-7 to 1e-6) once that product is below its tolerance,
    with the likelihood still rising towards ``theta = 0`` by about
    ``theta`` times its slope there (up to 1e-5 nats). Nelder-Mead, used
    before (#515), kept going to ``theta`` of 1e-9 or less. Steps of a
    factor ``e^10`` in ``theta`` carry on while the likelihood rises; once
    ``theta`` is small enough for every group term to be its no-frailty
    limit (``_group_frailty_ll``) nothing changes and the steps stop. A
    ``theta`` at an interior maximum is left where it is, since the first
    step lowers the likelihood.
    """
    u = np.array(res.x, dtype=float)
    best = float(res.fun)
    for _ in range(10):
        trial = u.copy()
        trial[-1] -= 10.0
        f = float(fun(trial))
        if not (np.isfinite(f) and f < best):
            break
        u, best = trial, f
    res.x, res.fun = u, best
    return res


def _at_zero_variance(
    fun: Callable, res: Any, n_obs: float, away_at: float = np.log(1e-6)
) -> bool:
    """Whether the fit is a maximum on the boundary ``theta = 0``, where
    the model is the one without frailty, so that ``theta`` is left out of
    the check of its gradient and Hessian (``judge_search``'s ``held``).

    ``theta`` is searched as ``log theta``, whose boundary is at minus
    infinity, where the Hessian is singular (see ``at_boundary_maximum``).
    The fit is there when the likelihood does not change, to rounding, as
    ``theta`` moves further towards 0 (a factor ``e^10``, as
    ``_settle_on_zero_variance`` steps), and a maximum there when moving
    ``theta`` off it, to ``1e-6`` (its natural unit being 1), does not
    raise the likelihood. ``away_at`` is ``theta = 1e-6`` on the search
    scale (its log, or its logit for the positive stable frailty).
    """
    u = np.array(res.x, dtype=float)
    toward, away = u.copy(), u.copy()
    toward[-1] -= 10.0
    away[-1] = away_at
    return at_boundary_maximum(fun, u, toward, away, 1e-6, n_obs)


@primitive
def _group_sum(
    values: npt.NDArray, inv: npt.NDArray, n_groups: int
) -> npt.NDArray:
    """Each group's sum of ``values`` (``inv`` the group of each), as
    ``np.bincount``, which autograd cannot differentiate on its own."""
    return np.bincount(inv, weights=values, minlength=n_groups)


# The derivative of a group's sum in each of its values is 1: a gradient
# with respect to the sums spreads back to each value from its group.
defvjp(_group_sum, lambda ans, values, inv, n_groups: lambda g: g[inv])

# The functions the likelihood is written in: numpy's for the search, which
# evaluates it thousands of times, and autograd's, for the fit's check of
# its answer (#392), which differentiates it. They compute the same values;
# autograd's wrappers only cost time where nothing is differentiated.
_NUMPY = SimpleNamespace(
    np=np,
    gammaln=gammaln,
    group_sum=lambda v, inv, n: np.bincount(inv, weights=v, minlength=n),
)
_AUTOGRAD = SimpleNamespace(np=anp, gammaln=_ad_gammaln, group_sum=_group_sum)


#: The parts of the fit that another shared-frailty model takes (the
#: competing-risks one, :mod:`surpyval.univariate.competing_risks.regression.
#: shared_frailty`), under the names it imports: the likelihood's
#: functions, and what a frailty variance on its boundary 0 needs.
NUMPY_OPS, AUTOGRAD_OPS = _NUMPY, _AUTOGRAD
settle_on_zero_variance = _settle_on_zero_variance
at_zero_variance = _at_zero_variance
held_covariance = _held_covariance
warn_boundary = _warn_boundary


class _EntryIntervalData(dict):
    """The ``_fit_data`` of rows with delayed entry or left- or
    interval-censoring: it has no ``x`` and ``c``, and asking for them (as
    code that knows only exact and right-censored rows does) says why."""

    def __missing__(self, key: str) -> Any:
        raise ValueError(
            "This frailty model was fitted to rows with delayed entry (tl) "
            "or left- or interval censoring, which this use of its data "
            f"(its {key!r}) does not take: it reads exact and "
            "right-censored rows only."
        )


@dataclass
class GroupedRows:
    """The checked rows of a shared-frailty fit (:func:`grouped_rows`)."""

    #: The times, or ``N x 2`` interval ends where a row is
    #: interval-censored
    x: npt.NDArray
    Z: "npt.NDArray | None"
    c: npt.NDArray
    #: The counts
    w: npt.NDArray
    #: The distinct groups, and each row's index into them
    labels: npt.NDArray
    inv: npt.NDArray
    #: Each row's entry, ``None`` where no row has one
    tl: "npt.NDArray | None"
    #: What survival to entry selected, ``"groups"`` or ``"units"``;
    #: ``None`` for a fit given no ``tl``
    entry_selects: "str | None" = None
    #: Each row's position in the data as given (what a caller holds
    #: beside the rows, such as their causes, is put in their order by it)
    given: Any = None

    def surpyval_data(self) -> SurpyvalData:
        """The rows without their groups, in the same order."""
        return SurpyvalData(
            self.x, self.c, self.w, self.truncation(), group_and_sort=False
        )

    def truncation(self) -> "npt.NDArray | None":
        """Each row's window, ``N x 2``; ``None`` where no row has one."""
        if self.tl is None:
            return None
        return np.column_stack([self.tl, np.full(self.tl.size, np.inf)])

    def ends(self, start: float) -> tuple[npt.NDArray, npt.NDArray]:
        """The ages between which each row's unit failed, for the refusal of
        covariates that separate the units (``refuse_separated``), whose
        ages start at ``start``: equal for a failure, infinite above for a
        unit still running, and minus infinite below for one found failed
        (by the first inspection after it entered, if it entered late).

        The refusal needs a group's likelihood to rise when a unit still
        running lives longer, or one found failed lives shorter. Given the
        group's frailty ``u`` it does, whatever ``u`` is, and so does its
        average over ``u``: the unit's factor is ``exp(-u H(x))`` or ``1 -
        exp(-u H(x))``, with ``H(x) - H(tl)`` for ``H(x)`` where
        ``entry_selects`` is ``"units"``. Where it is ``"groups"`` the
        group is divided by its chance of being kept, the average of its
        survival to entry. A longer life of a unit that entered late raises
        that too, and the likelihood can fall: such data can have a maximum
        with the units separated. So those units are given here as failures
        at one age, which may not move."""
        x = self.x if self.x.ndim == 2 else np.column_stack([self.x] * 2)
        low, high = x[:, 0], np.where(self.c == 1, np.inf, x[:, 1])
        found = self.c == -1
        if self.tl is not None:
            found = found | ((self.c == 2) & (low <= self.tl))
        low = np.where(found, -np.inf, low)
        if self.tl is not None and self.entry_selects == "groups":
            late = self.tl > start
            low, high = np.where(late, x[:, 1], low), np.where(
                late, x[:, 1], high
            )
        return low, high

    def fit_data(self, Z: npt.NDArray, support: tuple, family: str) -> dict:
        """What a fit needs of the rows (:meth:`FrailtyFitter._neg_ll_of`)
        and its model keeps of them (``_fit_data``), with the covariates
        ``Z``: the arrays ``x`` and ``c`` for exact and right-censored
        rows, and in their place the ``rows`` of ``_entry_interval`` where
        any has delayed entry or is left- or interval-censored, so that
        nothing reads the times without them."""
        data = {"w": self.w, "Z": Z, "inv": self.inv}
        censored = bool(np.isin(self.c, (-1, 2)).any())
        if censored:
            check_interval_family(family)
        if not censored and (
            self.tl is None or not np.any(self.tl > support[0])
        ):
            x = self.x if self.x.ndim == 1 else self.x[:, 0]
            return {"x": x, "c": self.c, **data}
        x, tl = self.x, self.tl
        if x.ndim == 1:
            x = np.column_stack([x, x])
        if tl is None:
            tl = np.full(self.c.size, -np.inf)
        rows = EntryIntervalRows(
            x,
            self.c,
            self.w,
            tl,
            self.inv,
            support,
            by_unit=self.entry_selects == "units",
        )
        return _EntryIntervalData(rows=rows, **data)


#: Why a Laplace approximation takes no single group.
FLAT = (
    "The lognormal Cox frailty needs at least two groups: with one, its "
    "likelihood is the same at every variance, so every variance is as good "
    "as any other. Use CoxPH, or another family, whose answer for one group "
    "is no frailty."
)


def grouped_data(
    x: Any, Z: Any, c: Any, n: Any, groups: Any, one_group: bool = False
) -> tuple[
    npt.NDArray,
    "npt.NDArray | None",
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
]:
    """The data of a shared-frailty fit that takes exact (c=0) and
    right-censored (c=1) rows only, checked (:func:`grouped_rows`): ``(x,
    Z, c, w, labels, inv)``, with ``Z`` ``None`` when not given, ``w`` the
    counts, and ``labels`` the distinct groups and ``inv`` each row's index
    into them."""
    rows = grouped_rows(
        x, Z, c, n, groups, exact_only=True, one_group=one_group
    )
    return rows.x, rows.Z, rows.c, rows.w, rows.labels, rows.inv


def grouped_rows(
    x: Any,
    Z: Any,
    c: Any,
    n: Any,
    groups: Any,
    tl: Any = None,
    entry_selects: Any = None,
    exact_only: bool = False,
    one_group: bool = False,
) -> GroupedRows:
    """The data of a shared-frailty fit, checked. Rows with a missing or
    infinite covariate, or a missing group label, are dropped with a
    warning; at least one failure and, but for ``one_group``, two groups are
    required. ``exact_only`` refuses left- and interval-censored rows.

    A likelihood with ``one_group`` has a maximum as any other, and without
    late entry it is always the one without a frailty, whatever the frailty's
    law. With the level of the hazard free, the group's ``D`` failures and
    cumulative hazard ``H`` give ``E[(u H)^D exp(-u H)]`` times what does not
    depend on the level, and ``z^D exp(-z)`` is at most ``D^D exp(-D)``: what
    the fit without a frailty has, whose ``H`` is ``D``.

    The rows are returned sorted by every column (time, censoring,
    covariates, group and count, as ``canonical_order`` sorts, and entry),
    the order the fit runs in, so that it is the same to the last digit
    whatever order they are given in, as for the other parametric
    regressions (#746).
    """
    entry_selects = check_entry_selects(entry_selects, tl)
    # Through the data handler first, in the caller's row order: the
    # documented ragged form ``[10, [11, 13], ...]`` is not a
    # rectangular array, and ``np.asarray(x, dtype=float)`` on it raised
    # a raw numpy error.
    x_h, c_h, n_h, t_h = xcnt_handler(x, c, n, tl=tl, group_and_sort=False)
    c = np.asarray(c_h, dtype=int).ravel()
    if exact_only and not np.all(np.isin(c, (0, 1))):
        raise ValueError(
            "Frailty fitting supports only observed (c=0) and "
            "right-censored (c=1) data. " + who_takes("inspected", "frailty")
        )
    x = np.asarray(x_h, dtype=float)
    if x.ndim == 2 and not np.any(c == 2):
        # Two columns with no interval row: xl == xr on every row.
        x = x[:, 0]
    n_obs = x.shape[0]
    w = np.asarray(n_h, dtype=float).ravel()
    entry = np.asarray(t_h, dtype=float)[:, 0]
    given = np.arange(n_obs)
    if groups is None:
        raise ValueError("'groups' (a cluster label per row) is required.")
    # Read element by element: a ``None`` label in an array of numbers
    # made ``np.unique`` raise a TypeError, and a NaN label was kept as
    # a group of its own (#388).
    groups, missing = strata_labels(
        np.asarray(groups, dtype=object).ravel().tolist()
    )
    if groups.shape[0] != n_obs:
        raise ValueError(
            "'groups' has {} label(s) but there are {} observations; "
            "give one group label per row.".format(groups.shape[0], n_obs)
        )

    if Z is not None:
        Zm = np.atleast_2d(np.asarray(Z, dtype=float))
        if Zm.shape[0] != n_obs and Zm.shape[1] == n_obs:
            # A single covariate given as a row.
            Zm = Zm.T
        check_covariate_rows(Zm, n_obs)
        keep = finite_covariate_mask(Zm)
        if not keep.all():
            x, c, w, entry, groups, missing, Zm, given = (
                a[keep] for a in (x, c, w, entry, groups, missing, Zm, given)
            )
            n_obs = x.shape[0]
    if missing.any():
        # A row without a group has no frailty to share: it is dropped,
        # as a row with a missing stratum label is in a stratified Cox
        # model.
        if missing.all():
            raise ValueError(
                "Every group label is missing; there is nothing to fit."
            )
        warnings.warn(
            "Dropped {} of {} rows with a missing group label.".format(
                int(missing.sum()), n_obs
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        keep = ~missing
        x, c, w, entry, groups, given = (
            a[keep] for a in (x, c, w, entry, groups, given)
        )
        if Z is not None:
            Zm = Zm[keep]
        n_obs = x.shape[0]

    if np.all(c == 1):
        raise ValueError(
            "At least one event (c=0) is required."
            if exact_only
            else "Every row is right-censored: at least one event (c=0), or "
            "one known to have happened (c=-1 or 2), is required."
        )

    labels, inv = np.unique(groups, return_inverse=True)
    n_groups = labels.shape[0]
    if n_groups < 2 and not one_group:
        raise ValueError(
            "One group says nothing of how groups differ: at least two are "
            "required here."
        )

    # (``canonical_order``'s keys, the group by its place among the
    # sorted labels, ``inv``, after the covariates, and the count, then
    # the entry, last)
    columns = np.column_stack([Zm, inv]) if Z is not None else inv[:, None]
    times = [x] if x.ndim == 1 else [x[:, 1], x[:, 0]]
    order = np.lexsort([entry, w, *columns.T[::-1].astype(float), c, *times])
    x, c, w, entry, inv = (a[order] for a in (x, c, w, entry, inv))
    return GroupedRows(
        x,
        Zm[order] if Z is not None else None,
        c,
        w,
        labels,
        inv,
        entry if np.any(np.isfinite(entry)) else None,
        entry_selects,
        given[order],
    )


def _refuse_bayes_rows(name: str, what: str, given: str) -> ValueError:
    """The refusal of a Bayesian fit to rows its likelihood lacks, which
    ``fit`` is ``given`` as an argument."""
    return ValueError(
        f"{name} does not take {what}. The maximum-likelihood fit, "
        f"fit(..., {given}=...), does, and param_cb(method='lr') bounds its "
        "parameters; this posterior is built on the likelihood of exact and "
        "right-censored rows."
    )


class _Search:
    """The search for the maximum of a fit: the likelihood of the rows
    ``data`` on the search's scale, with the coefficients of ``Z``, which are
    those of ``columns`` in the covariates given."""

    def __init__(
        self,
        fitter: "FrailtyFitter",
        data: Mapping[str, Any],
        Z: npt.NDArray,
        columns: "list[int]",
        to_unc: Callable,
        to_nat: Callable,
        rows: Any = None,
    ) -> None:
        self.fitter, self.data, self.columns = fitter, data, columns
        #: The rows as given, for what a run-off is said to come from
        self.rows = rows
        self.n_beta = n_beta = Z.shape[1]
        self.to_unc, self.to_nat = to_unc, to_nat
        #: Whether :meth:`at_another` searched
        self.looked = False
        # Each coefficient searched and judged in its own covariate's
        # units (#577)
        self.floor = coefficient_floor(
            fitter.k_dist + n_beta + 1,
            [(fitter.k_dist + i, i) for i in range(n_beta)],
            Z,
        )
        # (and a Gompertz's shape in the ages', #2373)
        ages = data["rows"].x if "rows" in data else data["x"]
        self.floor = in_age_units(
            self.floor, fitter.dist, range(self.floor.size), ages
        )

    def plain(self, u: npt.NDArray) -> float:
        nat = self.to_nat(u, self.n_beta)
        return self.fitter._neg_ll_of(nat, self.data, self.n_beta)

    def traced(self, u: npt.NDArray) -> Any:
        nat = self.to_nat(u, self.n_beta, _AUTOGRAD)
        return self.fitter._neg_ll_of(nat, self.data, self.n_beta, _AUTOGRAD)

    def start_from(
        self, u0: npt.NDArray, say: bool = True, by_slopes: bool = False
    ) -> tuple:
        """The maximum found from ``u0``, and whether the variance is held
        at 0 there. A maximum that is not verified is warned of, where to
        ``say`` it. Only ``by_slopes``, it gives up with an error where the
        gradient does not lead to one."""
        res = None
        with np.errstate(all="ignore"):
            # The gradient ladder first, on the likelihood's exact gradient,
            # as for the AFT and PO fits (#499): Nelder-Mead took 1800 to
            # 4000 evaluations and BFGS then differenced the gradient, 44.6 s
            # for a gamma baseline at 10 000 rows (#515). Its answer is kept
            # when it is a verified optimum; otherwise the derivative-free
            # search below runs as before.
            if _gradient(self.traced, u0) is not None:
                fast = optimise_ph(
                    self.traced, u0, quiet=True, floor=self.floor
                )
                if np.isfinite(fast.fun) and not getattr(
                    fast, "stopped_short", False
                ):
                    res = _settle_on_zero_variance(self.plain, fast)
                    converged = True
            if res is None and by_slopes:
                raise ValueError("the search did not settle")
            if res is None:
                res = minimize(
                    self.plain,
                    u0,
                    method="Nelder-Mead",
                    options={"maxiter": 10000, "xatol": 1e-8, "fatol": 1e-8},
                )
                polished = minimize(self.plain, res.x, method="BFGS")
                # BFGS often stops on "precision loss" at the optimum
                # Nelder-Mead already found; keep whichever is better, and
                # say so only if neither converged.
                converged = bool(res.success or polished.success)
                if np.isfinite(polished.fun) and (
                    polished.fun <= res.fun or not np.isfinite(res.fun)
                ):
                    res = polished
        require_finite_fit(float(res.fun))
        # One warning: a coefficient with no finite maximum (a level with no
        # events, #392), or else a search that did not reach a verified
        # maximum -- with theta left out of that check where it is a
        # maximum on its boundary, 0.
        res.stopped_short = not converged
        verdict, held = self.judged(res, u0)
        if say:
            say_verdict(verdict, data=self.rows)
        return verdict, held

    def away_at(self) -> float:
        """A variance of 1e-6 on the search's scale."""
        stable = self.fitter.family == "positive_stable"
        return float(np.log(1e-6 / (1 - 1e-6)) if stable else np.log(1e-6))

    def next_to_none(self, res: Any) -> bool:
        """Whether the variance at ``res`` is next to 0."""
        return bool(res.x[-1] < self.away_at())

    def judged(self, res: Any, u0: npt.NDArray) -> tuple:
        """``judge_search`` of the answer ``res`` from ``u0``, and which
        parameters are held at an end there (the variance at 0)."""
        n_weighted = float(np.sum(self.data["w"]))
        at_0 = _at_zero_variance(self.plain, res, n_weighted, self.away_at())
        held = (res.x.size - 1,) if at_0 else ()
        verdict = judge_search(
            self.traced,
            res,
            [
                (self.fitter.k_dist + i, column)
                for i, column in enumerate(self.columns)
            ],
            u0,
            n_weighted,
            held=held,
            floor=self.floor,
        )
        return verdict, held

    def on_to_none(self, verdict: Any, held: tuple, u0: npt.NDArray) -> tuple:
        """``(verdict, held)`` of a search from ``u0`` that ended unverified
        next to a variance of 0, once it has gone on, where that ends at a
        maximum. On the way there a Newton step takes at most 1 off the
        variance's log, and their number can run out a little short of where
        the likelihood is level, in groups so large (30,000 units) that the
        variance counts down to 1e-10."""
        end, its_held = verdict, held
        for _ in range(_ROUNDS_TO_NONE):
            if (
                end.maximum != "unverified"
                or its_held
                or not self.next_to_none(end.res)
            ):
                break
            last = float(end.res.fun)
            onward = _settle_on_zero_variance(self.plain, copy.copy(end.res))
            end, its_held = self.judged(onward, u0)
            if not end.res.fun < last:
                break
        if end.maximum in PASSED_CHECKS and end.res.fun <= verdict.res.fun:
            return end, its_held
        return verdict, held

    def again_from(self, nat: npt.NDArray) -> "tuple | None":
        """:meth:`start_from` the natural parameters ``nat``, for a second
        search beside one that has an answer: it says nothing of its own, and
        ``None`` where the gradient does not lead to a maximum. (The search
        without a gradient took ten times as long as the fit, on the way to
        where the likelihood has none.)"""
        u = self.to_unc(nat, self.n_beta)
        try:
            return self.start_from(u, say=False, by_slopes=True)
        except ValueError:
            return None

    def without(self, res: Any) -> "npt.NDArray | None":
        """The best parameters without a frailty, from the maximum ``res``
        with one, where that is lower; ``None`` where it is not, or where
        they run off."""
        near = np.asarray(res.x, dtype=float)[:-1]

        def held_at_0(v: npt.NDArray) -> Any:
            return self.traced(anp.append(v, NO_FRAILTY))

        with np.errstate(all="ignore"):
            if _gradient(held_at_0, near) is None:
                return None
            none = optimise_ph(
                held_at_0, near, quiet=True, floor=self.floor[:-1]
            )
        if getattr(none, "stopped_short", False) or not (
            none.fun < res.fun - 1e-6
        ):
            return None
        nat = self.to_nat(np.r_[none.x, NO_FRAILTY], self.n_beta)
        return np.r_[nat[:-1], BESIDE_NONE]

    def highest(self, u0: npt.NDArray) -> "tuple[Any, tuple, Ceiling]":
        """:meth:`start_from` ``u0``, and what is proven of it. The likelihood
        can have a peak without a frailty beside one with, and the search
        end at the lower: where the proof, or the best fit without a
        frailty, is higher, the search goes on from there."""
        verdict, held = self.start_from(u0, say=False)
        if verdict.maximum == "unverified":
            # It may have stopped far below the fit without a frailty (#2368)
            there = self.without(verdict.res)
            for theta in (BESIDE_NONE, NEXT_TO_NONE):
                if there is None:
                    break
                other = self.again_from(np.r_[there[:-1], theta])
                if other is None:
                    continue
                if other[0].res.fun < verdict.res.fun:
                    verdict, held = other
                    there = self.without(verdict.res)
            verdict, held = self.on_to_none(verdict, held, u0)
        if verdict.maximum not in PASSED_CHECKS or estimates_only_active():
            say_verdict(verdict, data=self.rows)
            return verdict, held, Ceiling(None)
        proof = self.prove(verdict, held)
        there = None
        if proof.better is not None:
            t, [(params, beta)], _ = proof.better
            there = np.r_[params, beta, max(t, BESIDE_NONE)]
        elif proof.reason in NOT_COMPARED and not held:
            there = self.without(verdict.res)
        elif held and proof.gap is None:
            higher = self.at_another(verdict.res)
            if higher is not None:
                return *higher, self.prove(*higher)
        if there is not None:
            other = self.again_from(there)
            if (
                other is not None
                and other[0].maximum in PASSED_CHECKS
                and other[0].res.fun < verdict.res.fun
            ):
                return *other, self.prove(*other)
        return verdict, held, proof

    def at_another(self, res: Any) -> "tuple | None":
        """A higher ordinary peak than ``res``, a fit without a frailty,
        searched from a large variance; ``None`` where that is not done
        (:func:`looks_again`) or finds none."""
        groups, w = self.data["inv"], self.data["w"]
        theta = looks_again(self.fitter.family, w.size, np.unique(groups).size)
        if theta is None:
            return None
        self.looked = True
        nat = self.to_nat(res.x, self.n_beta)
        return self.higher_from(np.r_[nat[:-1], theta], float(res.fun))

    def higher_from(self, nat: npt.NDArray, neg_ll: float) -> "tuple | None":
        """:meth:`start_from` the natural parameters ``nat``, where that ends
        at an ordinary peak higher than ``neg_ll``."""
        other = self.again_from(nat)
        if other is None:
            return None
        res = other[0].res
        if (
            other[0].maximum not in PASSED_CHECKS
            or not res.fun < neg_ll - 1e-6
            or at_an_end(self.plain, res.x, self.positive())
            or self.ran_off(res.x) is not None
        ):
            return None
        return other

    def ran_off(self, u: npt.NDArray) -> "npt.NDArray | None":
        """``FrailtyFitter._ran_off`` of a search that ended at ``u``."""
        nat = self.to_nat(u, self.n_beta)
        return self.fitter._ran_off(
            self.traced, u, nat, self.data, self.n_beta
        )

    def positive(self) -> "list[int]":
        """Where the baseline's positive parameters are, which are logs."""
        return [
            i
            for i, bounds in enumerate(self.fitter.dist.bounds)
            if tuple(bounds) == (0, None)
        ]

    def every_group_late(self) -> bool:
        """Whether every group has a unit that entered late, and is in the
        data as all of its units lived to their entries."""
        rows = self.data.get("rows")
        return (
            rows is not None
            and not rows.by_unit
            and rows.entered.size == rows.n_groups
        )

    def late(self, nat: npt.NDArray) -> "tuple[Any, tuple, Ceiling]":
        """:meth:`highest` from the natural parameters ``nat``, where every
        group entered late: the likelihood can then be highest as the hazards
        grow without end (``_late_groups``)."""

        def climbed(found: tuple) -> Climbed:
            verdict = found[0]
            u = verdict.res.x
            off = None
            if not verdict.no_maximum:
                off = self.ran_off(u)
            return Climbed(
                found,
                verdict.maximum,
                float(verdict.res.fun),
                off,
                partial(at_an_end, self.plain, u, positive),
            )

        def climb(at: npt.NDArray, by_slopes: bool = False) -> Climbed:
            u = self.to_unc(at, self.n_beta)
            found = self.start_from(u, by_slopes=by_slopes)
            return climbed((*found, Ceiling(None)))

        def near() -> "list[Climbed]":
            out = []
            for theta in (0.05, 0.3, 0.9):
                try:
                    out.append(climb(np.r_[nat[:-1], theta], by_slopes=True))
                except ValueError:
                    continue
            return out

        def far() -> Climbed:
            at = self.to_nat(first.found[0].res.x, self.n_beta).copy()
            k = self.fitter.k_dist
            at[:k] = with_raised_hazard(name, at[:k])
            at[-1] = min(max(at[-1], 0.3), 0.9)
            return climb(at)

        u0 = self.to_unc(nat, self.n_beta)
        name = proven_name(self.fitter.dist)
        positive = self.positive()
        if estimates_only_active():
            # (a refit: no other peak is looked for)
            first = climbed(self.highest(u0))
            maximum = "no finite maximum" if first.ran_off else first.maximum
            verdict, held, proof = first.found
            return verdict._replace(maximum=maximum), held, proof
        with quiet_maximum_warnings(), ignoring_warnings():
            first = climbed(self.highest(u0))
        found, maximum = settled(first, far if name else None, near)
        if maximum in ("unverified", "no finite maximum") and not (
            first.ran_off
        ):
            say_verdict(found[0], data=self.rows)
        verdict, held, proof = found
        return verdict._replace(maximum=maximum), held, proof

    def ordinary(self, nat: npt.NDArray, tied: "tuple[str, str]") -> tuple:
        """:meth:`start_from` the highest ordinary peak, near the natural
        parameters ``nat``, of a likelihood that ``tied`` says has no highest
        point; refused where it has none."""
        at = variances(self.fitter.family)

        def scaled(theta: float) -> npt.NDArray:
            return self.to_unc(np.r_[nat[:-1], theta], self.n_beta)

        def reached_by(found: tuple) -> "tuple[str, float, float]":
            res = found[0].res
            theta = self.to_nat(res.x, self.n_beta)[-1]
            return found[0].maximum, float(res.fun), float(theta)

        found = ordinary_peak(
            self.traced,
            self.start_from,
            reached_by,
            scaled(1.0 if at[-1] > 1 else 0.5)[:-1],
            np.array([scaled(t)[-1] for t in at]),
            np.asarray(self.floor)[:-1],
            float(at[-1]),
        )
        if found is None:
            refuse_tied(tied)
        warn_ordinary(*tied)
        verdict, held = found
        return verdict._replace(maximum="local maximum"), held

    def prove(self, verdict: Any, held: tuple) -> Ceiling:
        nat = self.to_nat(verdict.res.x, self.n_beta)
        return self.fitter._prove(nat, self.data, held)


class FrailtyFitter(FitterRepr):
    """Configured fitter for a shared-frailty PH model on one distribution."""

    #: The ``repr`` (#614)
    fitter_kind = "shared frailty fitter"

    def _repr_details(self) -> "list[str]":
        return [*baseline_name(self), self.family + " frailty"]

    def __init__(self, name: str, dist: Any, family: str = "gamma") -> None:
        family = check_family(family)
        refuse_discrete_baseline(
            dist, "shared frailty", "Frailty", intervals=False
        )
        self.name = name
        self.dist = dist
        self.family = family
        self.k_dist = len(dist.parameter_names)

    @staticmethod
    def create(distribution: Any, family: str = "gamma") -> "FrailtyFitter":
        return FrailtyFitter(
            f"{distribution.name}Frailty", distribution, family
        )

    # -- likelihood --------------------------------------------------------

    def _neg_ll_natural(
        self,
        nat: npt.NDArray,
        x: npt.NDArray,
        c: npt.NDArray,
        w: npt.NDArray,
        eta_Z: npt.NDArray,
        inv: npt.NDArray,
        n_beta: int,
        ops: Any = None,
    ) -> float:
        """Marginal negative log-likelihood in natural parameters.

        ``eta_Z`` is the covariate matrix (n_obs x n_beta); ``inv`` maps each
        observation to its group index; ``w`` are observation weights.
        ``ops`` holds the functions it is computed with: numpy's (the
        default) or, to be differentiated, autograd's (``_AUTOGRAD``).
        """
        ops = ops or _NUMPY
        xp = ops.np
        dist_params = nat[: self.k_dist]
        beta = nat[self.k_dist : self.k_dist + n_beta]
        theta = nat[-1]

        H0 = self.dist.Hf(x, *dist_params)
        line = xp.dot(eta_Z, beta) if n_beta else np.zeros_like(x)
        eta = xp.exp(line)

        # (the hazard of the failures alone: that of a unit still running at
        # 0 can be infinite, and nothing reads it)
        event = c == 0
        log_h0 = log_hazard(self.dist, x[event], dist_params, xp)
        log_eta = log_multiplier(eta, line, xp)
        ll = xp.sum(w[event] * (log_h0 + log_eta[event]))

        n_groups = inv.max() + 1
        D = np.bincount(inv, weights=w * event, minlength=n_groups)
        H = ops.group_sum(w * eta * H0, inv, n_groups)
        ll = ll + xp.sum(_group_frailty_ll(D, H, theta, ops, self.family))
        return -ll

    def _neg_ll_of(
        self,
        nat: npt.NDArray,
        data: Mapping[str, Any],
        n_beta: int,
        ops: Any = None,
    ) -> Any:
        """The marginal negative log-likelihood in natural parameters of
        the rows ``data`` (``GroupedRows.fit_data``), of every kind."""
        rows = data.get("rows")
        if rows is None:
            return self._neg_ll_natural(
                nat,
                data["x"],
                data["c"],
                data["w"],
                data["Z"],
                data["inv"],
                n_beta,
                ops,
            )
        beta = nat[self.k_dist : self.k_dist + n_beta]
        line = (ops or _NUMPY).np.dot(data["Z"], beta) if n_beta else None
        return rows.neg_ll(*self._model_of(nat, data, n_beta, ops), line)

    def _model_of(
        self,
        nat: npt.NDArray,
        data: Mapping[str, Any],
        n_beta: int,
        ops: Any = None,
    ) -> tuple:
        """The arguments of ``EntryIntervalRows``'s methods."""
        ops = ops or _NUMPY
        theta = nat[-1]
        beta = nat[self.k_dist : self.k_dist + n_beta]
        size = data["w"].size
        eta = (
            ops.np.exp(ops.np.dot(data["Z"], beta))
            if n_beta
            else np.ones(size)
        )

        def term(D: npt.NDArray, H: Any) -> Any:
            return _group_frailty_ll(D, H, theta, ops, self.family)

        params = nat[: self.k_dist]
        return self.dist, params, eta, theta, self.family, term, ops

    def _ran_off(
        self,
        neg_ll: Any,
        u: npt.NDArray,
        nat: npt.NDArray,
        data: Mapping[str, Any],
        n_beta: int,
    ) -> "npt.NDArray | None":
        """The groups' cumulative hazards at their units' entries where the
        search of ``neg_ll`` that ended at ``u`` (``nat`` in the natural
        parameters) ran off, as it can where every group entered late
        (``_entry_interval.ran_off``); ``None`` where it did not."""
        rows = data.get("rows")
        if rows is None or rows.by_unit or not rows.entry.size:
            return None
        with np.errstate(all="ignore"):
            model = self._model_of(nat, data, n_beta)
            at_entry = rows.cumulative(*model[:3], _NUMPY)[1]
        late = rows.entry
        units = np.bincount(rows.inv[late], rows.w[late], rows.n_groups)
        off = ran_off(neg_ll, u, [(self.dist, 0)], at_entry, units)
        return at_entry if off else None

    def _posterior_frailties(
        self, nat: npt.NDArray, data: Mapping[str, Any], n_beta: int
    ) -> npt.NDArray:
        """Each group's posterior (empirical-Bayes) mean frailty."""
        rows = data.get("rows")
        if rows is not None:
            return rows.posterior_mean(*self._model_of(nat, data, n_beta))
        x, c, w, inv = (data[k] for k in ("x", "c", "w", "inv"))
        beta, theta = nat[self.k_dist : self.k_dist + n_beta], float(nat[-1])
        H0 = self.dist.Hf(x, *nat[: self.k_dist])
        eta = np.exp(data["Z"] @ beta) if n_beta else np.ones_like(x)
        n_groups = int(inv.max()) + 1
        D = np.bincount(inv, weights=w * (c == 0), minlength=n_groups)
        H = np.bincount(inv, weights=w * eta * H0, minlength=n_groups)
        if self.family == "lognormal":
            return lognormal_posterior_mean(D, H, theta)
        if self.family in LAPLACE_FAMILIES:
            return posterior_mean(self.family, D, H, theta)
        # (D + 1/theta) / (H + 1/theta), written to stay finite (and
        # tend to 1) as theta -> 0
        return (1.0 + D * theta) / (1.0 + H * theta)

    # -- the proof ---------------------------------------------------------

    def _exact_rows(
        self, data: Mapping[str, Any]
    ) -> "tuple[npt.NDArray, npt.NDArray] | None":
        """The ages (or the times watched, ``_variance_proof.watched``) and
        which rows are failures, where all are failures and units still
        running; ``None`` for rows of another kind."""
        rows = data.get("rows")
        if rows is None:
            return data["x"], data["c"] == 0
        if not rows.by_unit or not np.isin(rows.c, (0, 1)).all():
            return None
        x = watched(rows.x[:, 0], rows.tl, [proven_name(self.dist)])
        return None if x is None else (x, rows.c == 0)

    def _prove_inspected(
        self, nat: npt.NDArray, data: Mapping[str, Any]
    ) -> Ceiling:
        """:meth:`_prove` for rows with units inspected, without late entry
        (``_inspected_variance_proof``)."""
        rows, name = data["rows"], proven_name(self.dist)
        if np.any(np.isfinite(rows.tl) & (rows.tl > 0)):
            return Ceiling(None, reason=OTHER_KIND)
        if not name:
            return Ceiling(None, reason=OTHER_BASELINE)
        from ._inspected_variance_proof import prove_inspected

        k, Z = self.k_dist, np.asarray(data["Z"], dtype=float)
        beta, theta = nat[k:-1], float(nat[-1])
        return prove_inspected(
            rows.x,
            rows.c,
            rows.w,
            Z,
            rows.inv,
            name == "Weibull",
            nat[:k],
            beta,
            self.family,
            theta,
            float(self._neg_ll_of(nat, data, beta.size)),
        )

    def _prove(
        self,
        nat: npt.NDArray,
        data: Mapping[str, Any],
        held: Any = (),
        in_fit: bool = True,
    ) -> Ceiling:
        """Whether the parameters ``nat`` of a fit to the rows ``data`` are
        proven to be the maximum (``_variance_proof``), with the variance at
        0 where it is ``held``. ``in_fit`` gives up on a proof that would
        take more than about a fifth of the fit's time."""
        read = self._exact_rows(data)
        if read is None and not in_fit:
            return self._prove_inspected(nat, data)
        if read is None:
            return Ceiling(None, reason=OTHER_KIND)
        x, failed = read
        k, Z = self.k_dist, data["Z"]
        if held:
            nat = np.r_[nat[:-1], 0.0]
        beta, theta = nat[k:-1], float(nat[-1])
        name = proven_name(self.dist)
        cause = Cause(name, nat[:k], beta, np.arange(beta.size))
        w, inv = data["w"], data["inv"]
        neg_ll = float(self._neg_ll_of(nat, data, beta.size))
        if self.family == "gamma":
            number = np.where(failed, 0, -1)
            proof = prove_gamma(
                x, number, w, Z, inv, [cause], theta, neg_ll, in_fit
            )
            if not in_fit or proof.gap is not None or proof.better:
                return proof
        if in_fit:
            if held:
                return Ceiling(None, reason="proven on request only")
            return without_is_higher(x, failed, w, Z, inv, cause, neg_ll)
        # (it takes about as long as the fit)
        from ._other_variance_proof import prove_other

        return prove_other(
            x, failed, w, Z, inv, cause, self.family, theta, neg_ll
        )

    def _higher_peak(
        self, model: FrailtyModel
    ) -> "tuple[float, Any, float] | None":
        """A higher peak than a fit without a frailty, searched from a large
        variance: the variance, the other parameters and by how much."""
        data = model._fit_data
        assert data is not None
        beta = model.beta[np.isfinite(model.beta)]
        to_unc, to_nat = _make_transforms(self.dist, self.k_dist, self.family)
        search = _Search(
            self, data, data["Z"], list(range(beta.size)), to_unc, to_nat
        )
        there = np.r_[model.dist_params, beta, second_start(self.family)]
        found = search.higher_from(there, float(model._neg_ll))
        if found is None:
            return None
        res, k = found[0].res, self.k_dist
        nat = to_nat(res.x, beta.size)
        by = float(model._neg_ll) - float(res.fun)
        return float(nat[-1]), [(nat[:k], nat[k:-1])], by

    # -- fit ---------------------------------------------------------------

    @penalty_argument("_fit_penalised")
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: Any,
        Z: Any = None,
        c: Any = None,
        n: Any = None,
        groups: Any = None,
        init: Any = None,
        tl: Any = None,
        entry_selects: "str | None" = None,
    ) -> FrailtyModel:
        """Fit the shared-frailty model.

        Parameters
        ----------
        x : array_like
            Observed times; an interval-censored row is a pair ``[left,
            right]``.
        Z : array_like, optional
            Covariates ``(n_obs, p)``. Omit for a frailty model with no
            covariates (a pure random-effects survival model). Rows with a
            missing or infinite covariate are dropped (with their group
            labels), with a warning.
        c : array_like, optional
            Censoring flags: ``0`` event, ``1`` right-censored, ``-1``
            left-censored (the event was before ``x``), ``2``
            interval-censored. Defaults to all events (and interval
            censoring for a row whose ``x`` is a pair). The positive stable
            frailty takes 0 and 1 only.
        n : array_like, optional
            Observation weights / counts. Defaults to 1.
        groups : array_like
            The group (cluster) label of each observation. Required. Rows
            with a missing label (``None``, ``NaN`` or pandas ``NA``) are
            dropped, with a warning.
        init : array_like, optional
            Optional initial natural parameters ``[*dist, *beta, theta]``.
        tl : array_like or float, optional
            Delayed entry (left truncation): the time each row came under
            observation, ``-inf`` (or 0) for a row followed from the start.
        entry_selects : {'groups', 'units'}, optional
            How the rows with delayed entry were sampled, which the data
            cannot show and the estimates depend on (see Notes). ``"groups"``
            (the default with ``tl``): a group is in the data because all
            its units had survived to entry. ``"units"``: the groups are
            in the data whatever became of their units, and each row is a
            unit picked among those alive at its ``tl``. Refused without
            ``tl``. The model keeps it (``model.entry_selects``) and
            prints it.

        Notes
        -----
        **What delayed entry assumes.** Units that reach ``tl`` are the
        less frail ones, and what that says of the groups depends on how
        they came to be in the data. ``entry_selects`` states it; a fit
        under the wrong one is wrong, the baseline most of all, and nothing
        in the data shows it.

        - ``"groups"``: a group is in the data, with these units, because
          every one of them had survived to its ``tl`` (pairs of twins both
          alive at enrolment). Such groups are less frail than the
          population. Each group's likelihood is divided by the probability
          that all its rows were at risk at entry. Used for data of the
          other kind, it puts the baseline hazard too high and ``theta``
          too low. A fit where every group entered late can run off to
          hazards without end. One that did, and that is no better than that
          end, warns and is labelled ``"no finite maximum"``; its Wald bounds
          are ``nan`` and its bootstrap bounds are refused. That is asked with
          an Exponential, Weibull, Rayleigh, ExpoWeibull, Gompertz, Gamma,
          LogNormal or LogLogistic baseline.
        - ``"units"``: the groups are in the data however many of their
          units had failed (every hospital of a region), and each row is
          a unit picked among those alive at its ``tl``. The groups'
          frailties are the population's. Each row is divided by its own
          survival to ``tl`` given the frailty, which counts only the time
          at risk, as a Cox model's risk sets do. Used for data of the
          other kind, it puts the baseline hazard too low.

        Two kinds of row belong to neither:

        - units of the group known to have failed before the entry time.
          Do not leave them out: give each as a left-censored row (``c =
          -1`` at that time), and no row a ``tl``. The group is then whole.
        - several rows that are successive stretches of one unit's life.
          With ``"groups"`` the unit's survival to the second stretch, which
          is already the first one's censoring, would be divided out twice.

        **Data with no best fit.** A covariate that separates the failures
        from the units still running is refused (``NoFiniteMaximumError``,
        a ``ValueError``): the likelihood keeps increasing as its
        coefficient grows. With ``"groups"`` a unit that entered late does
        not count towards that, since a larger coefficient also makes it
        less likely that its group was kept, and the likelihood can have a
        maximum.

        A Weibull baseline with a gamma, lognormal or positive stable
        frailty has none either where all failures of every group come at
        the group's last age, two or more of them together in some group,
        as the shape and the spread of the frailty can grow without end. The
        fit is then at a peak at a usual variance, if there is one: its
        ``maximum`` is ``"local maximum"``, and it warns. Data without one
        are refused.

        Returns
        -------
        FrailtyModel
            The fitted model: the baseline ``dist_params``, the coefficients
            ``beta``, the frailty variance ``theta`` and each group's
            posterior frailty.

        Examples
        --------
        Thirty groups of six units, each group with its own gamma frailty
        (mean 1, variance 0.5):

        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(30), 6)
        >>> u = rng.gamma(2.0, 0.5, 30)[groups]
        >>> Z = rng.binomial(1, 0.5, (180, 1))
        >>> H = rng.exponential(1, 180) / (u * np.exp(0.5 * Z[:, 0]))
        >>> x = 10 * H**0.5  # Weibull baseline, alpha 10 and beta 2
        >>> model = WeibullFrailty.fit(x, Z=Z, groups=groups)
        >>> model.beta.round(3), round(model.theta, 3)
        (array([0.399]), 0.432)

        The same units, inspected every 4 time units: each failure is known
        to lie between two inspections.

        >>> left = 4 * np.floor(x / 4)
        >>> pairs = np.column_stack([left, left + 4])
        >>> seen = WeibullFrailty.fit(pairs, Z=Z, groups=groups)
        >>> seen.beta.round(3), round(seen.theta, 3)
        (array([0.332]), 0.487)
        """
        rows = grouped_rows(
            x, Z, c, n, groups, tl, entry_selects, one_group=True
        )
        Zm, c, w = rows.Z, rows.c, rows.w
        labels, inv = rows.labels, rows.inv
        if self.family in LAPLACE_FAMILIES:
            # (refused here, before the search, rather than inside it)
            whole_counts(np.bincount(inv, weights=w * (c == 0)), self.family)
        # The times inside the baseline's support, as for the other
        # parametric regressions (#565)
        check_baseline_support(self, rows.surpyval_data())
        n_obs = c.shape[0]
        n_groups = labels.shape[0]
        Zc = np.zeros((n_obs, 0)) if Zm is None else Zm
        n_beta = Zc.shape[1]
        feature_names = None
        # Coefficients the data cannot determine are aliased (#476): a
        # constant column where the baseline's scale is the intercept, or
        # a linear combination of the others. The fit runs on the other
        # columns, and the model reports them as nan.
        p_all = n_beta
        # Each coefficient named by its column, or coef_j (#614)
        coefs = coefficient_names(
            n_beta, fit_columns(), [*self.dist.parameter_names, "theta"]
        )
        aliased = getattr(
            alias_coefficients(
                self,
                PROPORTIONAL_HAZARD,
                Zc,
                w,
                {},
                {name: j for j, name in enumerate(coefs)},
            ),
            "aliased",
            (),
        )
        kept = np.array(
            [j for j in range(n_beta) if coefs[j] not in aliased],
            dtype=int,
        )
        if len(aliased):
            Zc = Zc[:, kept]
            n_beta = kept.size
        data = rows.fit_data(Zc, self.dist.support, self.family)

        refuse = refusal_wanted()
        weibull = proven_name(self.dist) == "Weibull"
        if refuse and n_beta:
            start = self.dist.support[0]
            # (with late entry nothing is shown of the shape)
            late = rows.tl is not None and bool(np.any(rows.tl > start))
            by_law = weibull and not late
            if by_law:
                # (said in the words of every regression, and not as of
                # covariates that reproduce the ages: one law does alone)
                refuse_one_age(
                    self.dist,
                    SurpyvalData(rows.x, c, w, rows.truncation()),
                    FRAILTY,
                    "every failure",
                    False,
                )
            refuse_separated(
                rows_of(*rows.ends(start), Zc, w, start=start),
                origin_entry(PROPORTIONAL_HAZARD, self.dist) is not None,
                [coefs[j] for j in kept],
                FRAILTY if by_law else COVARIATES,
                law="Weibull" if by_law else "",
            )
        to_unc, to_nat = _make_transforms(self.dist, self.k_dist, self.family)

        if init is None:
            alone = SurpyvalData(
                rows.x, c, w, rows.truncation(), group_and_sort=True
            )
            base = baseline_start(
                self.dist, alone, refuse, words=FRAILTY
            ).params
            init_nat = np.concatenate(
                [np.asarray(base, float), np.zeros(n_beta), [0.5]]
            )
        else:
            init_nat = np.asarray(init, dtype=float).ravel()
            n_params = self.k_dist + p_all + 1
            if init_nat.shape[0] != n_params:
                raise ValueError(
                    "`init` has {} value(s) but the model has {} parameters: "
                    "the {} distribution parameter(s), {} coefficient(s) and "
                    "theta, in that order.".format(
                        init_nat.shape[0], n_params, self.k_dist, p_all
                    )
                )
            if len(aliased):
                init_nat = np.concatenate(
                    [
                        init_nat[: self.k_dist],
                        init_nat[self.k_dist + kept],
                        init_nat[-1:],
                    ]
                )

        # (after the baseline's own refusal, of failures all at one age)
        tied = None
        if refuse and weibull and "rows" not in data:
            tied = tied_words(
                data["x"],
                c == 0,
                w,
                inv,
                self.family,
                "else use a baseline with no shape of its own, such as "
                "ExponentialFrailty",
            )
        # (each coefficient named by its column of Z)
        columns = [int(j) for j in kept] if len(aliased) else range(n_beta)
        found = _Search(self, data, Zc, list(columns), to_unc, to_nat, rows)
        if tied is None and found.every_group_late():
            verdict, held, proof = found.late(init_nat)
        elif tied is None:
            verdict, held, proof = found.highest(to_unc(init_nat, n_beta))
        else:
            verdict, held = found.ordinary(init_nat, tied)
            proof = Ceiling(None)
        res = verdict.res
        no_maximum, derivatives = verdict.no_maximum, verdict.derivatives
        nat = to_nat(res.x, n_beta)

        dist_params = nat[: self.k_dist]
        beta = nat[self.k_dist : self.k_dist + n_beta]
        theta = float(nat[-1])

        post = self._posterior_frailties(nat, data, n_beta)

        # Covariance of the natural parameters: the inverse of the exact
        # Hessian the check computed (#392), converted from the search
        # space; a numerical one where there is none (no maximum, or a
        # Hessian that is not positive definite).
        parameter_names = list(self.dist.parameter_names)
        parameter_names += [coefs[j] for j in kept] if len(aliased) else coefs
        parameter_names += ["theta"]

        def nll_nat(v: npt.NDArray) -> float:
            return self._neg_ll_of(v, data, n_beta)

        covariance = None
        if not held:
            covariance = _natural_covariance(
                nll_nat,
                nat,
                (
                    None
                    if no_maximum
                    else natural_information(
                        derivatives,
                        lambda u: to_nat(u, n_beta, _AUTOGRAD),
                        res.x,
                    )
                ),
            )
        if held:
            # The end of theta's range itself, not where the search stopped
            # short of it: the other parameters' covariance with it known.
            # (That of theta, near 0, was a function of the step.)
            theta = 0.0
            post = np.ones(n_groups)
            covariance = _held_covariance(nll_nat, nat)
            if verdict.maximum in (*PASSED_CHECKS, "local maximum"):
                _warn_boundary(
                    self.family,
                    n_groups,
                    verdict.maximum == "local maximum",
                    what_was_tried(
                        verdict.maximum, proof.gap is not None, found.looked
                    ),
                )
        elif self.family != "positive_stable":
            warn_large_variance(theta, verdict.maximum)

        if len(aliased):
            # Back to one entry per column of Z, nan where aliased.
            beta = expand(beta, kept, p_all)
            parameter_names = list(self.dist.parameter_names)
            parameter_names += coefs
            parameter_names += ["theta"]
            if covariance is not None:
                where = np.r_[
                    np.arange(self.k_dist),
                    self.k_dist + kept,
                    self.k_dist + p_all,
                ]
                full = np.full((len(parameter_names),) * 2, np.nan)
                full[np.ix_(where, where)] = covariance
                covariance = full

        model = FrailtyModel()
        model.family = self.family
        model.dist = self.dist
        model.dist_params = np.asarray(dist_params, float)
        model.beta = np.asarray(beta, float)
        model.theta = theta
        model.k_dist = self.k_dist
        model.feature_names = feature_names
        model.group_labels = list(labels)
        model.frailties = {str(lab): float(u) for lab, u in zip(labels, post)}
        model._covariance = covariance
        model.parameter_names = parameter_names
        model.k = len(parameter_names) - len(aliased)
        model.n_obs = n_obs
        model.n_events = int((c != 1).sum())
        model.n_events_weighted = float(w[c != 1].sum())
        model.n_obs_weighted = float(w.sum())
        model.n_groups = n_groups
        model._neg_ll = float(res.fun)
        model.maximum = verdict.maximum
        if proof.gap is not None:
            model.maximum = reached(True, proven=True)
            model.maximum_gap = proof.gap
        # (the frailty's variance, or the baseline, is no covariate's: with
        # it nothing is known to be still)
        model._ran_off = frozenset(
            coefs[j] for j in verdict.runaway if not verdict.baseline
        )
        # (the columns of Z whose coefficients were estimated)
        model._fit_data = data
        model.entry_selects = rows.entry_selects
        return model

    @refuses_other_letters()
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: Any,
        Z: Any = None,
        c: Any = None,
        n: Any = None,
        groups: Any = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the shared-frailty model by Bayes' rule: priors on the
        baseline's parameters, the coefficients and the frailty's
        ``theta``, times the likelihood ``fit`` uses (each group's
        frailty integrated out, exactly as ``fit`` integrates it),
        approximated by a normal at the posterior's peak (the Laplace
        engine) whose draws are reweighted by the exact posterior.

        In words: units of one group share an unseen multiplier of
        their hazard, and ``theta`` says how much the groups differ. The
        posterior says how uncertain that is, together with the
        baseline and the covariates' effects.

        The priors SurPyval chooses for parameters given none, each
        listed on the result (``default_priors``) and in its summary:

        - a coefficient: ``Normal(0, 2.5 / sd)``, ``sd`` its covariate's
          standard deviation in the data, on the log hazard ratio (at a
          given frailty): the same whatever the covariate's unit;
        - ``theta``: Exponential with rate 1 (uniform on (0, 1) for the
          positive stable family, whose ``theta`` is Kendall's tau). It
          has no unit;
        - the baseline's parameters: flat on their unconstrained scales
          (the log of a positive parameter), where the unit of time only
          shifts them.

        ``theta`` at or near 0. The model with ``theta = 0`` is the
        proportional hazards model without frailty, and the likelihood
        tends to that model's as ``theta`` goes to 0. So a prior flat on
        ``log(theta)`` is refused (the posterior would have no finite
        mass), and where the data show little or no frailty the
        posterior of ``log(theta)`` runs off to the left with no peak a
        normal describes. The normal's draws are therefore always
        reweighted by the exact posterior, and where the engine's check
        does not allow that (a Pareto k above 0.7) the fit is refused,
        naming the fit without frailty and an informative prior on
        ``theta``. ``theta`` is searched and drawn on its log scale (its
        logit for the positive stable family), so no draw is outside the
        model.

        Parameters
        ----------
        x, Z, c, n, groups
            The data, as for :meth:`fit`, but only exact and
            right-censored times (delayed entry and left- or
            interval-censored rows are refused): a group label per row,
            covariates or none.
        priors : dict, joint prior or list, optional
            A prior for each parameter it names: the baseline's
            (``alpha``, ``beta`` for a Weibull), the coefficients
            (``coef_0`` or the column's name) and ``theta``.
        importance : bool, optional
            The Laplace engine's draws are always reweighted for this
            model (see above), whatever is passed.
        method : {'auto', 'laplace', 'grid'}, optional
            ``'auto'`` is the Laplace approximation; ``'grid'`` the
            exact posterior for up to three free parameters.

        Returns
        -------
        surpyval.bayes.frailty.BayesianFrailty
            ``params`` (posterior medians), ``param_cri``, the
            predictive ``sf``/``ff``/``df``/``hf``/``Hf``/``qf`` of a
            unit of a new group at covariates (or with a given
            ``frailty``), ``cri`` on each, ``quantile_cri``,
            ``compare``, ``summary``, ``waic`` and ``loo`` (a group left
            out at a time) and ``to_dict``. Kendall's tau between two
            units of a group has the interval
            ``model.function_cri(lambda m: m.kendall_tau)``.

        Not taken, each refused with what to use: weights, a penalty
        and ``init``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(40), 6)
        >>> u = rng.gamma(2.0, 0.5, 40)[groups]
        >>> Z = rng.binomial(1, 0.5, (240, 1)).astype(float)
        >>> H = rng.exponential(1, 240) / (u * np.exp(0.5 * Z[:, 0]))
        >>> x = 10 * H**0.5  # Weibull baseline, alpha 10 and beta 2
        >>> model = WeibullFrailty.fit_bayes(x, Z=Z, groups=groups)
        >>> model.parameter_names
        ['alpha', 'beta', 'coef_0', 'theta']
        >>> sorted(model.default_priors)
        ['coef_0', 'theta']
        >>> lo, hi = model.param_cri("theta")
        >>> bool(0 < lo < hi)
        True
        """
        from surpyval.bayes.frailty import fit as _fit

        name = f"{self.name}.fit_bayes"
        for key in options:
            if key in ("w", "w_col"):
                raise ValueError(
                    f"{name} does not take weights ({key}): the posterior "
                    "of a weighted pseudo-likelihood is not a posterior. "
                    "Use counts n for identical units."
                )
            if key in ("penalizer", "l1_ratio"):
                raise ValueError(
                    f"{name} does not take {key}: a prior on a coefficient "
                    "is the Bayesian penalty (priors={'coef_0': "
                    "surpyval.Normal.from_params([0, s])}); fit(..., "
                    "penalizer=...) gives the penalised maximum-likelihood "
                    "fit."
                )
            if key == "init":
                raise ValueError(
                    f"{name} does not take init: the search for the "
                    "posterior's peak starts from the maximum-likelihood "
                    "fit."
                )
            if key in ("tl", "tr", "t", "entry_selects"):
                raise _refuse_bayes_rows(name, f"delayed entry ({key})", "tl")
            raise ValueError(
                f"{name} does not take {key}. It takes the data (x, Z, c, "
                "n, groups), priors, method and importance."
            )
        from surpyval.bayes.regression import refuse_time_varying

        refuse_time_varying(Z)
        # (the data as fit reads it, so any form it comes in is seen)
        held = x.surpyval_data() if hasattr(x, "surpyval_data") else x
        flags, entry = getattr(held, "c", None), getattr(held, "tl", None)
        if not isinstance(held, SurpyvalData):
            flags = xcnt_handler(held, c, n, group_and_sort=False)[1]
        if np.isin(np.asarray(flags), (-1, 2)).any():
            raise _refuse_bayes_rows(
                name, "left- or interval-censored rows (c = -1 or 2)", "c"
            )
        if entry is not None and np.any(entry > self.dist.support[0]):
            raise _refuse_bayes_rows(name, "delayed entry (tl)", "tl")
        return _fit(
            self,
            x,
            Z,
            c,
            n,
            groups,
            priors=priors,
            importance=importance,
            method=method,
        )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        group_col: str,
        Z_cols: "str | list[str] | None" = None,
        c_col: "str | None" = None,
        n_col: "str | None" = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """:meth:`fit_bayes` on the columns of a DataFrame, named as
        :meth:`fit_from_df` names them (``x_col``, ``group_col``,
        ``Z_cols``, ``c_col``, ``n_col``); a coefficient is then named
        by its covariate's column.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> frame = pd.DataFrame({"site": np.repeat(np.arange(40), 6)})
        >>> u = rng.gamma(2.0, 0.5, 40)[frame["site"]]
        >>> frame["load"] = rng.binomial(1, 0.5, 240).astype(float)
        >>> H = rng.exponential(1, 240) / (u * np.exp(0.5 * frame["load"]))
        >>> frame["hours"] = 10 * H**0.5
        >>> model = WeibullFrailty.fit_bayes_from_df(
        ...     frame, x_col="hours", group_col="site", Z_cols=["load"])
        >>> model.parameter_names
        ['alpha', 'beta', 'load', 'theta']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        if "formula" in options:
            raise ValueError(
                f"{self.name}.fit_bayes_from_df does not take a formula: "
                "name the covariates' columns with Z_cols (a column built "
                "from the formula's terms can be added to the frame "
                "first)."
            )
        check_columns(
            df, x_col=x_col, c_col=c_col, n_col=n_col, group_col=group_col
        )
        design = FrameDesign(df, Z_cols, None, optional=True)

        def fit_bayes(x: Any, **data: Any) -> Any:
            return self.fit_bayes(
                x,
                priors=priors,
                importance=importance,
                method=method,
                **data,
                **options,
            )

        model = design.fit(
            fit_bayes,
            df[x_col].values,
            Z=design.Z,
            c=None if c_col is None else df[c_col].values,
            n=None if n_col is None else df[n_col].values,
            groups=df[group_col].values,
        )
        # (the maximum-likelihood fit predicts from a DataFrame by the
        # same columns, and so does every draw's model)
        model.mle.feature_names = model.feature_names
        model.mle._model_spec = model._model_spec
        return model

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        self,
        x: Any,
        Z: Any,
        c: Any = None,
        n: Any = None,
        groups: Any = None,
        penalizer: Any = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tol: float = 1e-10,
        w: Any = None,
        tl: Any = None,
        entry_selects: "str | None" = None,
    ) -> FrailtyModel:
        """Fit the shared-frailty model with a ridge, lasso or elastic-net
        penalty on the coefficients (the baseline's parameters and the
        frailty variance ``theta`` are not penalised): for many
        covariates, or correlated ones.

        The fit minimises the negative marginal log-likelihood of
        :meth:`fit` (the frailty integrated out) divided by the number of
        units ``N`` (the sum of ``n``), plus

        .. math::
            \\sum_j \\lambda_j \\left( \\frac{1 - a}{2} b_j^2
            + a |b_j| \\right),

        with :math:`\\lambda_j` the ``penalizer``, :math:`a` the
        ``l1_ratio`` and :math:`b_j` the coefficient of covariate ``j``
        divided by its standard deviation (``standardise=True``), as every
        penalised fit in SurPyval (see ``WeibullPH.fit_penalised``).

        ``theta = 0``, no shared frailty, is the edge of its space, where
        the model is the proportional hazards model of the same baseline.
        Where the objective is smallest there, ``theta`` is 0 and the fit
        is the penalised proportional hazards fit
        (``WeibullPH.fit_penalised`` for ``WeibullFrailty``), with the
        objective checked not to fall as ``theta`` leaves 0. With no
        penalty it is the fit of :meth:`fit`.

        The model predicts as the fit's does (the marginal curve by
        default, a group's with ``group=``), but has no covariance,
        standard errors, bounds or p-values: penalised estimates are
        biased towards 0 by design, and intervals from them would not have
        their stated coverage; those calls raise an error that says so
        (``summary()`` shows them as ``nan``). Its ``aic`` and ``bic``
        count the effective degrees of freedom (the baseline's
        parameters and ``theta`` one each).

        Parameters
        ----------
        x, Z, c, n, groups, tl, entry_selects
            As for :meth:`fit`; ``Z`` is required (with no covariates
            there is nothing to penalise: use :meth:`fit`).
        penalizer : float or array_like, optional
            :math:`\\lambda`: one value, or one per column of ``Z`` (0
            leaves a coefficient unpenalised). Default 0.1.
        l1_ratio : float, optional
            :math:`a`, from 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            ``True`` (the default) penalises the coefficients of the
            covariates divided by their standard deviations (count-
            weighted, divisor ``N``, as glmnet), so the penalty does not
            depend on their units; the coefficients are reported on the
            covariates' own scale either way.
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        w : None
            Weights are refused: :meth:`fit` takes none either (give
            repeated rows as counts ``n``).

        Returns
        -------
        FrailtyModel
            The fitted model, with ``penalty`` (the ``penalizer`` per
            column, ``l1_ratio``, ``standardise``, the columns' ``scale``
            and the effective degrees of freedom).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(30), 6)
        >>> u = rng.gamma(2.0, 0.5, 30)[groups]
        >>> Z = rng.normal(size=(180, 4))
        >>> H = rng.exponential(1, 180) / (u * np.exp(0.5 * Z[:, 0]))
        >>> model = WeibullFrailty.fit(
        ...     10 * H**0.5, Z, groups=groups, penalizer=0.1, l1_ratio=1
        ... )
        >>> model.beta.round(3), round(model.theta, 3)
        (array([0.397, 0.   , 0.   , 0.   ]), 0.67)
        """
        from .._penalised import refuse_weights
        from ._penalised_frailty import fit_frailty_penalised

        refuse_weights(w)
        if self.family in LAPLACE_FAMILIES:
            raise ValueError(
                "The penalised frailty fit takes family='gamma' or "
                "'lognormal'; family={!r} is fitted without a penalty "
                "(leave out 'penalizer').".format(self.family)
            )
        if Z is None:
            raise ValueError(
                "The penalty is on the coefficients of Z, and no Z was given: "
                "leave penalizer out of a fit without covariates."
            )
        return fit_frailty_penalised(
            self,
            grouped_rows(x, Z, c, n, groups, tl, entry_selects),
            penalizer,
            l1_ratio,
            standardise,
            tol,
        )

    @penalty_from_df
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: "str | None" = None,
        group_col: "str | None" = None,
        Z_cols: "str | list[str] | None" = None,
        c_col: "str | None" = None,
        n_col: "str | None" = None,
        formula: "str | None" = None,
        init: Any = None,
        tl_col: "str | float | None" = None,
        xl_col: "str | None" = None,
        xr_col: "str | None" = None,
        entry_selects: "str | None" = None,
    ) -> FrailtyModel:
        """Fit from a :class:`pandas.DataFrame` naming the columns.

        Either ``Z_cols`` or ``formula`` describes the covariates (or neither,
        for a no-covariate frailty model); ``group_col`` names the cluster
        column. Covariate names / the formula transformer are retained so the
        fitted model predicts from raw-covariate DataFrames.

        Parameters
        ----------
        df : DataFrame
            The data.
        x_col : str, optional
            The column of times; not needed where ``xl_col`` and ``xr_col``
            are given.
        group_col : str
            The column of group (cluster) labels, required; rows with a
            missing label are dropped, with a warning.
        Z_cols : str or list of str, optional
            The covariate columns.
        c_col, n_col : str, optional
            The censoring-flag and count columns.
        formula : str, optional
            A formula (formulaic syntax) for the covariates, instead of
            ``Z_cols``.
        init : array_like, optional
            As for :meth:`fit`.
        tl_col : str or float, optional
            The column of entry times (delayed entry), or one time for
            every row.
        xl_col, xr_col : str, optional
            The columns of the ends of interval-censored rows: every row's
            (equal ends for an exact time, an infinite one for one-sided
            censoring), or, with ``x_col``, those of the rows whose
            ``x_col`` is blank.
        entry_selects : {'groups', 'units'}, optional
            How the rows with delayed entry were sampled, as for
            :meth:`fit`; with ``tl_col`` only.

        Returns
        -------
        FrailtyModel
            The fitted model.
        """
        if group_col is None:
            raise ValueError(
                "group_col is required: name the column of group (cluster) "
                "labels."
            )
        if xl_col is not None or xr_col is not None or x_col is None:
            return self._fit_from_interval_columns(
                df,
                (x_col, xl_col, xr_col),
                {"group_col": group_col, "c_col": c_col},
                n_col=n_col,
                tl_col=tl_col,
                Z_cols=Z_cols,
                formula=formula,
                init=init,
                entry_selects=entry_selects,
            )
        del xl_col, xr_col
        return fit_from_columns(
            self,
            locals(),
            to={"group_col": "groups"},
            design=True,
            optional=True,
        )

    def _fit_from_interval_columns(
        self,
        df: Any,
        times: tuple,
        columns: dict,
        **others: Any,
    ) -> FrailtyModel:
        """:meth:`fit_from_df` with the interval ends in two columns: the
        times read as every regression's ``fit_from_df`` reads them."""
        x_col, xl_col, xr_col = times
        frame, *where = exact_or_range_frame(
            as_pandas(df), x_col, xl_col, xr_col, columns["c_col"]
        )
        times_of = regression_times(frame, *where)
        arguments = {
            "self": self,
            "df": frame,
            "x_col": where[0] or where[1],
            **columns,
            **others,
        }
        return fit_from_columns(
            self,
            arguments,
            read={"x_col": lambda *_: times_of},
            to={"group_col": "groups"},
            design=True,
            optional=True,
        )
