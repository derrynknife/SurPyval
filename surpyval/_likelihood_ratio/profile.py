"""The one front door of the profile-likelihood (likelihood-ratio) bounds
over a likelihood given as a function (a ``LikelihoodRegion``):
``profile_bounds``.

The bound at level ``alpha_ci`` on a quantity ``psi`` of the parameters
is the set

    {psi : 2[l(theta_hat) - sup{l(theta) : psi(theta) = psi}] <= c},

``c`` the chi-squared critical value with one degree of freedom,
``chi2_1(1 - alpha_ci)`` two-sided and ``z(1 - alpha_ci) ** 2`` for one
side (``search.critical_value``, ``search.signed_side``): Cox and Hinkley
(1974) §9.3, Meeker and Escobar (1998) §8.3 and Appendix B, Venzon and
Moolgavkar (1988), Pawitan (2001) §3.4. For a parameter, it is where the
profile deviance, walked out from the estimate, first reaches ``c``
(``LikelihoodRatioSearches._lr_param_side``): the interval is the
connected piece of that set that holds the estimate, as R's ``profile``
and ``confint`` (MASS, stats4) report it (principle 16). A profile with
several minima can have values outside this interval that the test does
not reject: a Kijima-II fit's ``alpha``, whose 90% set is [2.8, 6.9] and
[11.25, 17.92], has the interval [11.25, 17.92] (#1739). For a function
of the parameters, it is the extreme of the function over the region
``{theta : deviance(theta) <= c}`` (Meeker and Escobar §8.3.2;
``_PsiBoundSearch``).

At the edges:

* The deviance below ``c`` up to the boundary of the space (solved at
  the boundary, or levelling off below ``c`` on the way, ``_lr_walk``):
  the bound is that boundary (0, 1, ``inf``).
* No crossing within the walk's steps and the deviance not solvable at
  the boundary: the bound is open (the boundary), with a warning naming
  the deviance reached. (At ``c`` or above at the boundary, the crossing
  between the last step and it is solved.)
* A function that runs to infinity on the way to a limit of the model
  inside the region (``LimitFit``, whose function on the limit is
  infinite: a shared inverse Gaussian frailty's cumulative intensity as
  its variance grows, #1863): the bound is that infinity, open, with a
  warning naming the limit's deviance and the levels at which the region
  stops short of it.
* A numerical failure: ``nan``, with a warning saying so.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.search import (
    _FLOAT_MAX,
    LR_WITNESS,
    critical_value,
    signed_side,
    warn_unsettled,
)
from surpyval.utils.validation import BOUNDS, check_option
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )


def profile_bounds(
    region: LikelihoodRegion,
    psi: str | Callable[[npt.NDArray], float],
    alpha_ci: float,
    bound: str,
    fixed: Sequence[str] = (),
    ends: tuple[float, float] = (-_FLOAT_MAX, _FLOAT_MAX),
) -> npt.NDArray:
    """The profile-likelihood bounds on ``psi`` over ``region``'s
    likelihood at ``alpha_ci``, on the side ``bound`` (``"two-sided"``,
    ``"lower"`` or ``"upper"``): ``[lower, upper]``, or the one side.
    The interval is the connected piece of the values the test does not
    reject that holds the estimate, found by the first crossing on each
    side. A profile with several minima can have values outside this
    interval that the test does not reject (#1739).

    ``psi`` is the name of one of ``region.names`` (its profile interval)
    or a function ``psi(theta)`` of the full parameter vector, on the
    scale it is searched on (its log, for a positive quantity), whose
    range ends at ``ends`` (its extremes over the region). A parameter
    the region holds has the degenerate interval at its value where it
    was held fixed (named in ``fixed``), else ``nan`` (one the data do
    not determine), as the Wald bound has. See the module's docstring
    for the definition and its edges."""
    check_option("bound", bound, BOUNDS)
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    if isinstance(psi, str):
        return _parameter_bounds(region, psi, crit, want, fixed)
    free = region._free()
    ran_off: dict[float, float] = {}
    with np.errstate(all="ignore"):
        unsure: set[float] = set()
        found = region._cb_lr_psi_bounds(
            psi,
            free,
            crit,
            want[0],
            want[1],
            ends,
            *region._lr_region(free, crit),
            unsettled=unsure,
        )
        found = _widen(region, psi, found, crit, ends, unsure, ran_off)
    for side in sorted(ran_off):
        if want[side > 0]:
            _warn_ran_off(side, ran_off[side], crit, bound)
    if unsure:
        warn_unsettled("on the function")
    if any(w and np.isnan(v) for w, v in zip(want, found)):
        warnings.warn(
            "The likelihood-ratio bound on the function could not be "
            "found (the constrained optimiser failed from every start); "
            "nan is returned for it. method='wald' gives a bound in its "
            "place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    return np.array([v for w, v in zip(want, found) if w])


def _widen(
    region: LikelihoodRegion,
    psi: Callable[[npt.NDArray], float],
    found: tuple[float, float],
    crit: float,
    ends: tuple[float, float],
    unsure: set[float],
    ran_off: dict[float, float] | None = None,
) -> tuple[float, float]:
    """The bounds ``found`` on ``psi``, each taken out to the same bound
    on each limit of the likelihood in the region where that is further
    out (``_lr_widen``; ``LimitFit``: a growth model's limiting process,
    #1864): the extreme over the region is the more extreme of its
    members' and its limit's, which the members approach only down a
    valley. A side the members' search did not check (``unsure``) stays
    unsettled (the members may reach further), unless their answer has
    run out onto the limit's checked bound; a side the limit replaced is
    unsettled where the limit's own search did not check it.

    A function infinite on a limit inside the region (at the limit's own
    fit, so in the region's closure) has that infinity as its bound on
    that side: the members run to it along the path to the limit, and
    there is nothing beyond it to search for. The side is open, and is
    reported in ``ran_off`` (``{side: the limit's deviance}``) for its
    warning, not as unsettled."""
    if not region._lr_limit_fits():
        return found
    theirs_unsure: set[float] = set()
    infinite: dict[float, float] = {}

    def theirs(searches: Any, c: float) -> Any:
        on_limit = searches.__dict__.get("_lr_limit_function")
        if on_limit is None:
            return [np.nan, np.nan]
        g = on_limit(psi)
        at_fit = float(g(np.asarray(searches.params, dtype=float)))
        if np.isinf(at_fit):
            # (``crit - c`` is the limit's deviance, ``_lr_limit_deviance``)
            side = float(np.sign(at_fit))
            infinite[side] = min(infinite.get(side, np.inf), crit - c)
            return [np.nan, at_fit] if side > 0 else [at_fit, np.nan]
        free = searches._free()
        return searches._cb_lr_psi_bounds(
            on_limit(psi),
            free,
            c,
            True,
            True,
            ends,
            *searches._lr_region(free, c),
            unsettled=theirs_unsure,
        )

    widened = region._lr_widen(np.array([found]), crit, "two-sided", theirs)
    out = (float(widened[0, 0]), float(widened[0, 1]))
    for side, a, b in zip((-1.0, 1.0), found, out):
        if a == b or (np.isnan(a) and np.isnan(b)):
            continue
        if side in theirs_unsure:
            unsure.add(side)
        elif side in unsure and abs(b - a) <= LR_WITNESS * max(abs(b), 1e-6):
            # The members' unchecked answer ran out along the valley onto
            # the limit's checked bound (to the probes' resolution): the
            # limit is the extreme they approach, and is checked. (A
            # GoelOkumoto's 9e-11 upper bound on iif(50): the members at
            # 0.327659587, the constant rate's bound 0.3276595867.)
            unsure.discard(side)
    for side, d in infinite.items():
        if out[side > 0] == side * np.inf and found[side > 0] != out[side > 0]:
            unsure.discard(side)
            if ran_off is not None:
                ran_off[side] = d
    return out


def _warn_ran_off(
    side: float, deviance: float, crit: float, bound: str
) -> None:
    """Warn that the bound on the function's side ``side`` is open: the
    region reaches a limit of the model (``deviance`` from the fit, below
    ``crit``) along which the function runs to infinity."""
    from scipy.stats import chi2, norm

    end = "upper" if side > 0 else "lower"
    value = "inf" if side > 0 else "-inf"
    level = (
        float(chi2.sf(deviance, 1))
        if bound == "two-sided"
        else float(norm.sf(np.sqrt(max(deviance, 0.0))))
    )
    warnings.warn(
        f"The likelihood-ratio bound on the function has no {end} end: "
        "the likelihood-ratio region at this level reaches a limit of the "
        f"model, whose deviance from the fit, {deviance:.6g}, is below "
        f"the critical value {crit:.4g}, and the function runs to "
        f"{value} on the way to it. The bound is open: {value} is "
        f"returned for it. At alpha_ci above {level:.3g} ({bound}) the "
        "region stops short of the limit and the bound is finite; "
        "method='wald' or method='bootstrap' gives a finite bound in its "
        "place.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def _parameter_bounds(
    region: LikelihoodRegion,
    name: str,
    crit: float,
    want: tuple[bool, bool],
    fixed: Sequence[str],
) -> npt.NDArray:
    """``profile_bounds`` on the parameter ``name``: each side asked for
    (``want``) walked out along its profile, with its warning."""
    idx = region.names.index(name)
    if idx in region._held_idx:
        value = float(region.params[idx]) if name in fixed else np.nan
        return np.array([value] * sum(want))
    out: list[Any] = []
    for side, w in zip((-1.0, 1.0), want):
        if w:
            value = region._lr_param_side(idx, crit, side)
            region._lr_side_warnings(name, idx, crit, side, value)
            out.append(value)
    return np.array(out, dtype=float)
