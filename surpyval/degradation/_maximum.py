"""The check every degradation likelihood fit makes of its answer (#564).

The process and destructive fits search their likelihood with BFGS (and a
Nelder-Mead fallback) or a bounded scalar search, none of which says
whether it stopped at a maximum. :func:`verified_search` checks the answer
as every other maximum-likelihood fit does (principle 13): a zero gradient
and a positive-definite Hessian of the negative log-likelihood in the space
the fit searched, by central differences (``verify_or_polish(...,
numerical=True)``), polishing an answer that fails with BFGS and warning
(``warn_unverified``) if it still fails. The fitted model records what was
reached as its ``maximum``.

The bootstraps that refit a degradation model on resampled units count
what their refits reached with the case bootstrap's
(:func:`surpyval._bootstrap.bootstrap_draws`), and say it in one warning.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import verify_or_polish
from surpyval.utils.no_maximum import (
    estimates_only_active,
    fitted_anyway,
    maximum_warnings_quiet,
    reached,
    warn_unverified,
)


def refusal_wanted() -> bool:
    """Whether data proven to have no maximum are to be refused: not where
    the caller wants the fit all the same, or reads from the model what it
    reached, as a bootstrap does, which counts such resamples."""
    return not (
        fitted_anyway() or maximum_warnings_quiet() or estimates_only_active()
    )


def verified_search(
    fun: Callable[[npt.NDArray], Any],
    res: Any,
    n_obs: float,
    what: str,
) -> tuple[npt.NDArray, str]:
    """
    ``res.x``, the minimum of ``fun`` a fit's search found (polished where
    that was not a verified minimum), and its ``maximum`` state:
    ``"not proven"``, or ``"unverified"`` after warning that ``what`` did not
    reach a verified maximum.

    ``fun`` is the negative log-likelihood in the space the fit searched,
    over ``n_obs`` observations (the per-observation scale of the gradient
    test), and ``res`` has the point ``x`` and its value ``fun``.
    """
    with np.errstate(all="ignore"):
        res, verified = verify_or_polish(fun, res, n_obs, numerical=True)
    if not verified:
        warn_unverified(what)
    state = reached(verified)
    return np.asarray(res.x, dtype=float), state
