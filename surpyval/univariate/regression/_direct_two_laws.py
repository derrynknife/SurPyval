r"""What the LogNormal and the LogLogistic accelerated lives add to the
regressions by moments and by spacings (:mod:`._direct_moments`). The proofs
are in ``docs/proofs/regressions_by_moments_two_laws.rst``.

*The coefficients by least squares* on the logs of the ages are one linear
system. For these two laws they are more precise than those by moments in large
samples, and need no mean (Theorem 5), so the fits by spacings use them. For a
LogNormal so does the fit by moments: as in SurPyval's fit of one sample, its
moments are those of the logs, and the answer is that of maximum likelihood.

*The moments of a LogLogistic* are those of the ages, and its shape by moments
is above 2 whatever they are (Theorem 2).
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.direct_moments_and_spacings import (  # noqa: E501
    loglogistic_moments,
)

from ._direct_moments import Baseline, Coefficients


def log_coefficients(
    x: npt.ArrayLike, Z: npt.ArrayLike, n: npt.ArrayLike
) -> Coefficients:
    """The coefficients by least squares on the logs of the ages ``x``, all
    above 0, at the covariates ``Z``, of which with a constant none repeats the
    others. The middle age is the one with the mean of the log.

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
    log_middle = unit + float(theta[0])
    out = np.r_[log_middle - float(slopes @ middle), slopes]
    size = 1.0 + np.abs(logs) + abs(out[0]) + np.abs(given) @ np.abs(slopes)
    return Coefficients(
        out,
        middle,
        log_middle,
        y - U @ theta,
        16.0 * np.finfo(float).eps * size,
        1,
    )


def lognormal_by_moments(
    found: Coefficients, n: npt.ArrayLike, dist: Any = None
) -> "Baseline | None":
    """The LogNormal whose logs have the mean and the variance of those of the
    ages over their fitted middles, with ``found`` from
    :func:`log_coefficients`.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression import _direct_two_laws as two
    >>> found = two.log_coefficients(
    ...     [1.0, 4.0, 2.0, 32.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> sigma = two.lognormal_by_moments(found, np.ones(4)).params[1]
    >>> round(float((sigma / np.log(2)) ** 2), 6)  # (1 + 1 + 4 + 4) / 4
    2.5
    """
    counts = np.asarray(n, dtype=float)
    square = float(counts @ found.log_ratio**2 / counts.sum())
    if not (np.isfinite(square) and square > 0):
        return None
    return Baseline(np.array([0.0, np.sqrt(square)]))


def loglogistic_by_moments(
    found: Coefficients, n: npt.ArrayLike, dist: Any = None
) -> "Baseline | None":
    """The LogLogistic with the mean 1 and the variance of the ages over their
    fitted means (Theorem 1), of which ``found`` has the logs.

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
    >>> two.loglogistic_by_moments(found, np.ones(4)).params.round(6)
    array([0.935516, 5.001055])
    """
    counts = np.asarray(n, dtype=float)
    # (from the log, as a ratio next to 1 has lost its digits)
    ratio = float(counts @ np.expm1(found.log_ratio) ** 2 / counts.sum())
    if not (np.isfinite(ratio) and ratio > 0):
        return None
    return Baseline(loglogistic_moments(1.0, ratio)[0])
