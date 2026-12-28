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
* A numerical failure: ``nan``, with a warning saying so.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.check import (
    bound_as_asked,
    reports,
    warn_unsettled,
)
from surpyval._likelihood_ratio.quick import quick_first
from surpyval._likelihood_ratio.search import (
    _FLOAT_MAX,
    critical_value,
    signed_side,
)
from surpyval.utils.validation import BOUNDS, check_option
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )


@reports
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
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    crit = critical_value(alpha_ci, bound)
    if isinstance(psi, str):
        with bound_as_asked(asked, alpha_ci=asked_alpha):
            return _parameter_bounds(region, psi, crit, want, fixed)
    free = region._free()
    with np.errstate(all="ignore"):
        unsure: set[float] = set()
        found = region._lr_function_sides(
            psi, free, crit, (want[0], want[1]), ends, unsure
        )
    if unsure:
        warn_unsettled("on the function", asked_alpha, asked)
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

            def ask(side: float = side) -> float:
                value = region._lr_param_side(idx, crit, side)
                region._lr_side_warnings(name, idx, crit, side, value)
                return value

            out.append(quick_first(region, (idx, crit, side), ask))
    return np.array(out, dtype=float)
