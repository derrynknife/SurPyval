"""Proof that a fit is the maximum: a ceiling on the log-likelihood over
every parameter value there is.

A zero gradient and a log-likelihood that curves down say that a fit is
at *a* peak, or on a stretch so flat that it passes for one. For many
models more can be shown. Written in the right coordinates their
log-likelihood is concave, and a concave function lies below each of its
tangent planes, everywhere. So a few planes, taken at points close around
the fit, bound the log-likelihood at every parameter value at once:

1. *A ceiling.* With one plane more than there are parameters, one of
   them falls whichever way the parameters move. The lowest of the planes
   then has a highest point, and no parameter values have a higher
   log-likelihood than that.
2. *A maximum exists.* The log-likelihood can be as high as at the fit
   only where every plane is: inside a small simplex around the fit (a
   triangle, for two parameters). Where each of its corners is a valid
   law, the simplex is closed, bounded and inside the parameter space, so
   the log-likelihood has a maximum, and it is in there.
3. *It is the only peak*, as a strictly concave function has one.

:func:`prove` returns how far the fit can be below the maximum, and takes
Newton steps first where that is more than :data:`PROVEN_WITHIN`. Which
models are concave, on which data and in which coordinates is in
``surpyval.univariate.parametric.fitters.concave``.

The planes are placed by the slopes alone. The plane at a point ``p`` has
the height ``L(p) + G(p) (t - p)`` at ``t``, and by concavity ``L(p)`` is
itself at most ``L(fit) + G(fit) (p - fit)``. No log-likelihoods are
subtracted, which on a million rows would leave few of their digits.

The slopes are computed, and the ceiling allows for an error in each of them
of :data:`SLOPES_OFF` times the points' distance: some 1e-5 standard errors,
or 1e-6 where the points are the closest, for two parameters. That they are
computed to within that is assumed. :data:`SLOPES_AGREE` asks that
they differ from each other as the second derivative says they do, which
notices rounding that differs from point to point, and not an error that is
the same at them all.

For a partial likelihood (``CoxPH``) one point is enough
(:func:`log_sum_exp_shortfall`), whatever the number of covariates.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_pinv
from surpyval.utils.no_maximum import reached

#: A fit is proven to be the maximum where the log-likelihood is shown to
#: be nowhere more than this above the fit's. Each estimate is then within
#: 0.0014 standard errors of the maximum's, whatever the sample size (a
#: fit short by ``d`` is within about ``sqrt(2 d)``).
PROVEN_WITHIN = 1e-6

#: How far from the end of the Newton step the points are placed, in
#: standard errors. The ceiling they give is the square of it above the
#: maximum. The second is for a likelihood far from a parabola, the third
#: for slopes with more rounding in them.
SIZES = (1e-4, 1e-5, 5e-4)

#: The most that the slopes at the points may differ from those of the
#: parabola with the fit's second derivative, as a share of their own
#: size (divided by the number of parameters, which keeps the lowest plane
#: bounded). Beyond it rounding, or a far edge, shapes the slopes, and
#: they prove nothing.
SLOPES_AGREE = 0.5

#: The error in each slope that the ceiling allows for, on the same terms.
#: With less than :data:`SLOPES_AGREE` less this, a mix of the true slopes
#: cancels as well (Theorem 6 of the docs page "Proofs That a Fit Has a
#: Solution").
SLOPES_OFF = 0.25

#: The most Newton steps :func:`prove` takes from a fit that is not
#: within :data:`PROVEN_WITHIN`.
NEWTON_STEPS = 20


class Proof(NamedTuple):
    """What :func:`prove` found."""

    #: Where the proof is: the point given, or where the Newton steps led.
    at: npt.NDArray
    #: The most that the log-likelihood there can be below the maximum;
    #: ``None`` where it is not proven that there is a maximum.
    short_by: "float | None"
    #: Whether ``at`` is not the point given.
    moved: bool

    @property
    def holds(self) -> bool:
        """Whether the point is proven to be the maximum, to within
        :data:`PROVEN_WITHIN`."""
        return self.short_by is not None and self.short_by <= PROVEN_WITHIN


def not_below_rounding(gap: float, size: float) -> float:
    """``gap``, or what rounding hides in the log-likelihood if that is
    more: the last place of its ``size``, its value or the number of its
    terms, whichever is known and the larger.

    The ceiling is worked out from the slopes, and comes out as small as
    1e-25. The log-likelihood is computed to about 1e-16 of its size, so
    that no one could see such a difference, and the slopes' own rounding,
    of which a proof takes no account, can cost more. It is never raised
    above :data:`PROVEN_WITHIN`: the proof stands whatever the size.

    Examples
    --------
    >>> from surpyval.utils.maximum_proof import not_below_rounding
    >>> not_below_rounding(1e-25, -1024.0), not_below_rounding(1e-9, 3.0)
    (2.2737367544323206e-13, 1e-09)
    """
    least = float(np.finfo(float).eps) * max(1.0, abs(size))
    return max(gap, min(least, PROVEN_WITHIN))


def _corners(d: int) -> npt.NDArray:
    """``d + 1`` directions in ``d`` dimensions, evenly spread, each of
    length 1 (the corners of a regular simplex)."""
    basis = np.linalg.qr(np.c_[np.ones(d + 1), np.eye(d + 1)[:, 1:]])[0]
    corners = basis[:, 1:]
    return corners / np.linalg.norm(corners[0])


def _root(matrix: Any) -> "npt.NDArray | None":
    """``S`` with ``S S'`` the symmetric ``matrix``, or ``None`` where it
    is not positive definite."""
    matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
    if not np.all(np.isfinite(matrix)):
        return None
    # In units of each parameter's own standard error, so that one of
    # 1e-9 beside one of 1e9 keeps its digits
    diagonal = np.diag(matrix)
    if not np.all(diagonal > 0):
        return None
    unit = np.sqrt(diagonal)
    try:
        root = np.linalg.cholesky(
            0.5 * (matrix + matrix.T) / np.outer(unit, unit)
        )
    except np.linalg.LinAlgError:
        return None
    return unit[:, None] * root


def inverse_root(information: Any) -> "npt.NDArray | None":
    """``S`` with ``S S'`` the inverse of ``information``, or ``None``
    where that is not positive definite."""
    root = _root(information)
    if root is None:
        return None
    try:
        return np.linalg.inv(root).T
    except np.linalg.LinAlgError:
        return None


def ceiling(
    slope: Callable[[npt.NDArray], npt.NDArray],
    at: npt.NDArray,
    S: npt.NDArray,
    inside: Callable[[npt.NDArray], bool],
    slope_at: "npt.NDArray | None" = None,
) -> "float | None":
    """The most that a concave function can be above its value ``at`` a
    point, anywhere, where that point is close to its maximum (a Newton
    step of at most 0.001 standard errors from it); ``None`` where it is
    not proven to have one.

    Parameters
    ----------
    slope : callable
        The function's gradient.
    at : ndarray
        The point.
    S : ndarray
        A root (``S S'``) of the inverse of minus its second derivative
        there: one standard error in every direction. It only places the
        points; a poor one gives no proof, not a wrong one.
    inside : callable
        Whether a point is inside the set, convex, that the function is
        concave on.
    slope_at : ndarray, optional
        ``slope(at)``, where it is known.

    Returns
    -------
    float or None

    Examples
    --------
    A parabola whose top is 5e-9 above the point asked about:

    >>> import numpy as np
    >>> from surpyval.utils.maximum_proof import ceiling
    >>> top = np.array([1.0, 2.0])
    >>> at = top + np.array([1e-4, 0.0])
    >>> short = ceiling(
    ...     lambda t: top - t, at, np.eye(2), lambda t: True
    ... )
    >>> 5e-9 <= short < 5e-8
    True

    A plane has no highest point:

    >>> print(ceiling(lambda t: np.ones(2), at, np.eye(2), lambda t: True))
    None
    """
    d = at.size
    corners = _corners(d)
    # Everything below is in standard errors from ``at``
    g = S.T @ (slope(at) if slope_at is None else slope_at)
    if not float(g @ g) <= PROVEN_WITHIN:
        # The ceiling is the square of the Newton step above the point, at
        # least: too far to prove anything worth having
        return None
    for size in SIZES:
        # Around the end of the next Newton step
        points = g + size * corners
        if not all(inside(at + S @ p) for p in points):
            continue
        G = np.array([S.T @ slope(at + S @ p) for p in points])
        if not np.all(np.isfinite(G)):
            continue
        M = G / size
        # (a parabola's are -corners)
        off = np.linalg.norm(M + corners, axis=1).max()
        if not off < SLOPES_AGREE / d:
            continue
        # The weights with which the slopes cancel: the same mix of the
        # planes is level, and its height is the ceiling
        w = np.linalg.solve(np.vstack([M.T, np.ones(d + 1)]), np.eye(d + 1)[d])
        if not w.min() > 0:
            continue
        # Each plane's height at the point, above the function there
        heights = np.sum((g - G) * points, axis=1)
        top = float(w @ heights)
        if not top >= 0:
            continue
        # The function can be as high as at the point only where every
        # plane is: in a simplex, with a corner opposite each plane
        rise = np.diag(top / w) - heights[:, None]
        region = finite_pinv(M) @ rise / size
        if all(inside(at + S @ region[:, j]) for j in range(d + 1)):
            # No less than ``top``, and still a ceiling where each slope is
            # off by the rounding allowed for
            off_by = SLOPES_OFF / d * size
            apart = np.linalg.norm(G - g, axis=1) + 2.0 * off_by
            return float(np.max(apart * np.linalg.norm(points, axis=1)))
    return None


def prove(
    fun: Callable[[npt.NDArray], "tuple[float, npt.NDArray]"],
    information: Callable[[npt.NDArray], npt.NDArray],
    at: npt.ArrayLike,
    inside: Callable[[npt.NDArray], bool],
    covariance: "npt.ArrayLike | None" = None,
) -> Proof:
    """The maximum of a concave function, proven: the point ``at``, or the
    one Newton's method leads to from there, and the most that the
    function can be higher anywhere (:class:`Proof`).

    Parameters
    ----------
    fun : callable
        The function, with its gradient: ``(value, gradient)``.
    information : callable
        Minus its second derivative.
    at : array like
        Where the search stopped.
    inside : callable
        Whether a point is inside the convex set the function is concave
        on.
    covariance : array like, optional
        The inverse of the information at ``at``, near enough, where the
        fit has it already.

    Returns
    -------
    Proof

    Examples
    --------
    An Exponential fitted to lives of 1, 2 and 6, from a rate of 0.1; the
    best rate is 1/3, three failures in nine hours.

    >>> import numpy as np
    >>> from surpyval.utils.maximum_proof import prove
    >>> proof = prove(
    ...     lambda t: (3 * np.log(t[0]) - 9 * t[0], 3 / t - 9),
    ...     lambda t: np.array([[3 / t[0] ** 2]]),
    ...     [0.1],
    ...     lambda t: t[0] > 0,
    ... )
    >>> proof.holds, proof.moved, round(float(proof.at[0]), 6)
    (True, True, 0.333333)
    """
    at = np.array(at, dtype=float)
    start = at
    if not (np.all(np.isfinite(at)) and inside(at)):
        return Proof(at, None, False)

    def slope(t: npt.NDArray) -> npt.NDArray:
        return np.asarray(fun(t)[1], dtype=float)

    best: "float | None" = None
    with np.errstate(all="ignore"):
        value, g = fun(at)
        g = np.asarray(g, dtype=float)
        S = None if covariance is None else _root(covariance)
        if S is not None:
            best = ceiling(slope, at, S, inside, g)
            if best is not None and best <= PROVEN_WITHIN:
                return Proof(at, not_below_rounding(best, value), False)
        for step in range(NEWTON_STEPS + 1):
            S = inverse_root(information(at))
            if S is None:
                break
            found = ceiling(slope, at, S, inside, g)
            if found is not None:
                best = found
                if best <= PROVEN_WITHIN:
                    break
            if step == NEWTON_STEPS:
                break
            moved = _newton_step(fun, at, value, g, S, inside)
            if moved is None:
                break
            at, value, g = moved
            best = None
        if best is not None:
            best = not_below_rounding(best, value)
    return Proof(at, best, at is not start)


def concave_state(
    slope: Callable[[npt.NDArray], npt.NDArray],
    at: npt.ArrayLike,
    information: npt.ArrayLike,
) -> "tuple[str, float | None]":
    """What a fit that passed its checks reached (its ``maximum``) and its
    ``maximum_gap``, where its log-likelihood is concave in all its
    parameters, at any value of them: ``"verified"`` where ``at`` is proven
    to be the maximum, to within :data:`PROVEN_WITHIN`, and otherwise
    ``"not proven"`` and ``None``. The fit is left where it is.

    ``slope`` is the gradient and ``information`` minus the second
    derivative at ``at``, near enough: it only places the points.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.maximum_proof import concave_state
    >>> state, gap = concave_state(lambda t: 1.0 - t, [1.0], [[1.0]])
    >>> state, gap < 1e-6
    ('verified', True)
    >>> concave_state(lambda t: 1.0 - t, [1.1], [[1.0]])
    ('not proven', None)
    """
    at = np.atleast_1d(np.asarray(at, dtype=float))
    if not at.size:
        return reached(True, proven=True), 0.0
    S = inverse_root(information) if np.all(np.isfinite(at)) else None
    with np.errstate(all="ignore"):
        gap = None if S is None else ceiling(slope, at, S, lambda t: True)
    if gap is None or gap > PROVEN_WITHIN:
        return reached(True), None
    return reached(True, proven=True), not_below_rounding(gap, 1.0)


def _newton_step(
    fun: Callable[[npt.NDArray], "tuple[float, npt.NDArray]"],
    at: npt.NDArray,
    value: float,
    g: npt.NDArray,
    S: npt.NDArray,
    inside: Callable[[npt.NDArray], bool],
) -> "tuple[npt.NDArray, float, npt.NDArray] | None":
    """One step of Newton's method up from ``at``, halved until the function
    rises by a tenth of what its slope there promises; ``None`` where it
    does not."""
    direction = S.T @ g
    length = float(np.linalg.norm(direction))
    if not np.isfinite(length) or length == 0:
        return None
    step = S @ direction
    # What the function's own rounding hides
    level = 64.0 * np.finfo(float).eps * max(1.0, abs(value))
    rise = 0.1 * length**2
    for _ in range(30):
        point = at + step
        if np.array_equal(point, at):
            return None
        if inside(point):
            there, slope = fun(point)
            slope = np.asarray(slope, dtype=float)
            if (
                np.isfinite(there)
                and np.all(np.isfinite(slope))
                and there >= value + rise - level
            ):
                return point, float(there), slope
        step, rise = 0.5 * step, 0.5 * rise
    return None


#: The rounding allowed for in a slope or a second derivative summed over
#: terms, in units of the last place of a term each.
_ROUNDING = 64.0 * float(np.finfo(float).eps)


def log_sum_exp_shortfall(
    score: npt.ArrayLike,
    information: npt.ArrayLike,
    rows: npt.ArrayLike,
    terms: float,
) -> "float | None":
    r"""The most that a log partial likelihood can be above its value at a
    fit, anywhere; ``None`` where it is not proven to have a maximum.

    A partial likelihood is a sum of terms each linear in the
    coefficients less the log of a sum of exponentials of them, with
    weights that are not negative (Efron's for ties included). Along any
    direction the second derivative of such a log is a variance, of the
    linear predictor among the units at risk, and its third the third
    central moment, which is at most the variance times the range
    :math:`R` of what it is the moment of. So with ``t`` standard errors
    along a direction the curvature falls no faster than
    :math:`e^{-R t}`, and integrated twice, from a slope of at most
    :math:`\lambda`,

    .. math::
        \ell(\beta) - \ell(\hat\beta) \le \lambda t -
        \frac{e^{-R t} + R t - 1}{R^2}
        \le \frac{\lambda R + (1 - \lambda R) \log(1 - \lambda R)}{R^2}

    at every :math:`t`, where :math:`\lambda R < 1`. The right side falls
    to minus infinity along every direction then, so there is a maximum,
    and it is the only one. (The bound is Bach's, 2010, for the logistic
    likelihood.) One slope and one second derivative are enough, whatever
    the number of covariates.

    On its way off to infinity a likelihood such as :math:`-e^{-t}` keeps
    :math:`\lambda R` at 1 until its slope and curvature are rounding, and
    then anything can come out. So the rounding of both, that of a sum of
    ``terms`` terms, is allowed for: it is added to the slope, and where
    it is more than a hundredth of the information there is no proof.

    Parameters
    ----------
    score : array like
        The gradient at the fit.
    information : array like
        Minus the second derivative there.
    rows : ndarray
        The covariates of the units, one row each, about the centre that
        the likelihood was computed with.
    terms : float
        How many terms there are (the deaths, with their weights).

    Returns
    -------
    float or None

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.maximum_proof import log_sum_exp_shortfall
    >>> Z = np.array([[0.0], [1.0], [1.0], [0.0]])
    >>> short = log_sum_exp_shortfall([1e-4], [[1.0]], Z, 2)
    >>> 5e-9 <= short < 5.01e-9
    True
    >>> print(log_sum_exp_shortfall([1e-4], [[0.0]], Z, 2))
    None
    """
    S = inverse_root(information)
    if S is None:
        return None
    g = np.atleast_1d(np.asarray(score, dtype=float))
    length = float(np.linalg.norm(S.T @ g))
    scaled = np.asarray(rows, dtype=float) @ S
    middle = 0.5 * (scaled.max(axis=0) + scaled.min(axis=0))
    # The range along any direction is at most the diameter of a ball
    # that holds every row
    R = 2.0 * float(np.sqrt(np.max(np.sum((scaled - middle) ** 2, axis=1))))
    far = float(np.sqrt(np.max(np.sum(scaled**2, axis=1))))
    if not (np.isfinite(length) and np.isfinite(R) and np.isfinite(far)):
        return None
    if _ROUNDING * terms * far**2 > 0.01:
        return None
    length += _ROUNDING * terms * far
    y = length * R
    if not y < 1.0:
        return None
    if y < 1e-3:
        # The closed form loses its digits: its series, 1 + y/3 + y^2/6 +
        # y^3/10 + ..., with 1/5 for the 1/6 to cover the terms left out
        gap = 0.5 * length**2 * (1.0 + y / 3.0 + y**2 / 5.0)
    else:
        gap = (y + (1.0 - y) * float(np.log1p(-y))) / R**2
    return not_below_rounding(gap, terms)
