r"""The LogNormal and the LogLogistic accelerated lives by moments and by
spacings, worked out without a search. The proofs are in
``docs/proofs/regressions_by_moments_two_laws.rst``, and go on from those of
the Weibull (:mod:`._direct_moments`), whose coefficients by moments these
laws share.

*By spacings* the coefficients are those of least squares on the logs of the
ages, and not those by moments: for these two laws they are the more precise at
every value of the parameters, and need no mean (Theorem 5).

*By moments* a LogLogistic has a shape above 2, and a LogNormal of ``N`` units
a ``sigma`` below ``sqrt(log N)``, whatever the ages are (Theorem 2).
"""

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.direct_moments_and_spacings import (  # noqa: E501
    Spaced,
    loglogistic_moments,
    solve_spacings,
)
from surpyval.utils.warnings import caller_stacklevel

from ._direct_moments import Coefficients, tied_ratios

_Array = npt.NDArray[np.float64]

#: A ``sigma`` by moments above this share of its ceiling is warned of. With
#: covariates, 20 units and a true ``sigma`` of 1 it was so in 1% of samples
#: at most; with one of 2 in a quarter to a third (one or two covariates).
_NEAR_THE_CEILING = 0.7


def log_coefficients(
    x: npt.ArrayLike, Z: npt.ArrayLike, n: npt.ArrayLike
) -> Coefficients:
    """The coefficients by least squares on the logs of the ages ``x``, all
    above 0, at the covariates ``Z``, of which with a constant none repeats the
    others. (``theta[0]`` is the mean of the log age at covariates of 0.)

    Examples
    --------
    With one covariate that names two groups, the fitted ages are the
    geometric means of the groups:

    >>> import numpy as np
    >>> from surpyval.univariate.regression._direct_two_laws import (
    ...     log_coefficients,
    ... )
    >>> found = log_coefficients(
    ...     [1.0, 4.0, 2.0, 32.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> np.exp(found.theta).round(6)
    array([2., 4.])
    """
    logs = np.log(np.asarray(x, dtype=float))
    given = np.asarray(Z, dtype=float).reshape(logs.size, -1)
    counts = np.asarray(n, dtype=float)
    # Each covariate about its mean and in units of its spread
    middle = counts @ given / counts.sum()
    spread = np.sqrt(counts @ (given - middle) ** 2 / counts.sum())
    unit = float(counts @ logs / counts.sum())
    U = np.column_stack([np.ones(logs.size), (given - middle) / spread])
    root = np.sqrt(counts)
    Q, R = np.linalg.qr(root[:, None] * U)
    y = logs - unit
    theta = np.linalg.solve(R, Q.T @ (root * y))
    slopes = theta[1:] / spread
    out = np.r_[unit + theta[0] - float(slopes @ middle), slopes]
    size = 1.0 + np.abs(logs) + abs(out[0]) + np.abs(given) @ np.abs(slopes)
    return Coefficients(
        out, y - U @ theta, 16.0 * np.finfo(float).eps * size, 0
    )


def by_moments(
    found: Coefficients, n: npt.ArrayLike, name: str
) -> "_Array | None":
    """The parameters at covariates of 0 of the law ``name``, ``"LogNormal"``
    or ``"LogLogistic"``, by moments, with the coefficients by moments
    ``found`` (Theorem 1); ``None`` where the covariates explain every age.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression import _direct_two_laws as two
    >>> from surpyval.univariate.regression._direct_moments import (
    ...     moment_coefficients,
    ... )
    >>> found = moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> two.by_moments(found, np.ones(4), "LogNormal").round(6)
    array([0.620556, 0.381028])
    >>> two.by_moments(found, np.ones(4), "LogLogistic").round(6)
    array([1.871032, 5.001055])
    """
    if found.explained:
        return None
    counts = np.asarray(n, dtype=float)
    # (from the log, as a ratio next to 1 has lost its digits)
    V = float(counts @ np.expm1(found.log_ratio) ** 2 / counts.sum())
    if not (np.isfinite(V) and V > 0):
        return None
    if name == "LogNormal":
        square = float(np.log1p(V))
        return np.array([found.theta[0] - 0.5 * square, np.sqrt(square)])
    scale, shape = loglogistic_moments(1.0, V)[0]
    return np.array([np.exp(found.theta[0]) * scale, shape])


def by_spacings(
    found: Coefficients, n: npt.ArrayLike, dist: Any
) -> "tuple[_Array, Spaced] | None":
    """The parameters at covariates of 0 of ``dist``, a LogNormal or a
    LogLogistic, by spacings of the ages brought to one value of the covariates
    with ``found`` (Theorem 3), and the fit of the ratios that they are from;
    ``None`` where the covariates explain every age.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression import _direct_two_laws as two
    >>> x = np.array([1.0, 3.0, 6.0, 10.0])
    >>> Z = np.array([[0.0], [0.0], [1.0], [1.0]])
    >>> found = two.log_coefficients(x, Z, np.ones(4))
    >>> params, _ = two.by_spacings(found, np.ones(4), sp.LogNormal)
    >>> brought = x * np.exp(-Z[:, 0] * found.theta[1])
    >>> alone = sp.LogNormal.fit(brought, how="MPS").params
    >>> bool(np.allclose(params, alone, atol=1e-6))
    True
    """
    if found.explained:
        return None
    ratios, counts = tied_ratios(found, n)
    spaced = solve_spacings(dist, ratios, np.zeros(len(ratios)), counts)
    if spaced is None:
        return None
    first, second = spaced.params
    if dist.name == "LogNormal":
        first = first + found.theta[0]
    else:
        first = first * np.exp(found.theta[0])
    return np.array([first, second]), spaced


def warn_near_the_ceiling(sigma: float, units: float) -> None:
    """Say so where a LogNormal's ``sigma`` by moments is near the most that so
    many ``units`` can give."""
    most = float(np.sqrt(np.log(units))) if units > 1 else 0.0
    if not sigma > _NEAR_THE_CEILING * most:
        return
    warnings.warn(
        f"sigma by moments ({sigma:.3g}) is near the most that {units:g} "
        f"units can give, {most:.3g} = sqrt(log {units:g}), whatever their "
        "ages are, so the true one may be much larger. Fit by maximum "
        "likelihood (how='MLE') or by spacings (how='MPS').",
        stacklevel=caller_stacklevel(),
    )
