"""
Shared numeric helpers: guarded linear algebra, finite-difference
derivatives, and the normal-approximation confidence-bound transforms
built on them.

Every function here existed first as a module-local helper -- several of
them as verbatim copies of each other. ``numerical_hessian``,
``delta_method_se``, ``bound_signs`` and ``log_transformed_cb`` were
duplicated wholesale between ``recurrent.inference`` and
``univariate.regression._bounds`` (the drift-prone pattern that produced
#288), the ``inv``-then-``pinv`` fallback was written out at seven call
sites, and the eigenvalue-surgery family below appeared five times across
the degradation package. This module is the single copy; the call sites
import it.

The implementations are transplants, not rewrites: each body is kept
bit-identical to the copies it replaced, so consolidating changed no
fitted numbers anywhere.
"""

import warnings
from collections.abc import Callable
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from scipy.special import expit, log_ndtr, ndtr, ndtri, ndtri_exp

from surpyval.utils.certain import certain
from surpyval.utils.validation import BOUNDS, option_error
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

# -- guarded linear algebra ------------------------------------------------


def _only_finite(m: Any) -> None:
    if not np.all(np.isfinite(m)):
        raise np.linalg.LinAlgError(
            "The matrix has an entry that is infinite or not a number."
        )


def finite_pinv(m: Any, *args: Any, **kwargs: Any) -> npt.NDArray:
    """
    ``numpy.linalg.pinv(m, ...)``, raising ``LinAlgError`` at once where
    ``m`` has an entry that is infinite or ``nan``. LAPACK's search for the
    singular vectors of such a matrix mostly ends in that error too, but
    for 20 of 500 random ones of three or more rows it never returned, and
    it cannot be interrupted (numpy 2.5.3 with OpenBLAS). With one or two
    rows the answer depends on the version: numpy 2.5.3 gives zeros, which
    as a covariance would say that the estimate is exact, and 2.5.5 raises.
    The package calls this, ``finite_lstsq`` and ``finite_svd`` in place of
    numpy's own; singular values alone (``matrix_rank``, ``cond``,
    ``compute_uv=False``) do not hang.

    Examples
    --------
    >>> from surpyval.utils.linalg import finite_pinv
    >>> finite_pinv([[2.0, 0.0], [0.0, 4.0]])
    array([[0.5 , 0.  ],
           [0.  , 0.25]])
    """
    _only_finite(m)
    return np.linalg.pinv(m, *args, **kwargs)


def finite_lstsq(m: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
    """
    ``numpy.linalg.lstsq(m, b, ...)``, raising ``LinAlgError`` at once
    where :func:`finite_pinv` does.
    """
    _only_finite(m)
    return np.linalg.lstsq(m, b, *args, **kwargs)


def finite_svd(m: Any, *args: Any, **kwargs: Any) -> Any:
    """
    ``numpy.linalg.svd(m, ...)``, raising ``LinAlgError`` at once where
    :func:`finite_pinv` does.
    """
    _only_finite(m)
    return np.linalg.svd(m, *args, **kwargs)


def safe_inv(m: npt.NDArray) -> npt.NDArray:
    """
    Inverse of ``m``, falling back to the Moore-Penrose pseudo-inverse
    when ``m`` is singular -- or when ``inv`` "succeeds" but returns
    non-finite entries, which a near-singular matrix can do without
    raising.
    """
    try:
        out = np.linalg.inv(m)
        if not np.all(np.isfinite(out)):
            raise np.linalg.LinAlgError
        return out
    except np.linalg.LinAlgError:
        return finite_pinv(m)


#: The curvature, of the most a parameter has by itself, that is rounding
#: error in a direction where there is none (up to about 1e-14 is seen).
_NO_CURVATURE = 1e-13


def curves_up(H: npt.ArrayLike) -> bool:
    """Whether the Hessian ``H`` is positive definite by more than its
    rounding, each parameter measured in its own scale. Where a function is
    flat in some direction the least eigenvalue is rounding error, and its
    sign depends on the processor."""
    H = np.asarray(H, dtype=float)
    diag = np.diag(H)
    if not (np.all(np.isfinite(H)) and np.all(diag > 0)):
        return False
    size = np.sqrt(diag)
    scaled = H / size[:, None] / size[None, :]
    least = np.linalg.eigvalsh(0.5 * (scaled + scaled.T))[0]
    return bool(least > _NO_CURVATURE)


def fixed_order_dot(B: Any, g: Any) -> Any:
    """
    ``B @ g`` for a design matrix ``B`` (one row per query point) and a
    coefficient vector ``g``, each row's sum taken in the same order (the
    row alone, along its columns: left to right for fewer than eight)
    wherever the row sits in ``B`` and however many rows there are. A
    matrix-vector product does not guarantee that: BLAS blocks the rows,
    and a row in a remainder block is summed differently (with fused
    multiply-adds, or not), so permuting the query points could change a
    result in its last bit (on Linux x86-64). Works on autograd boxes
    too.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.linalg import fixed_order_dot
    >>> B = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> fixed_order_dot(B, np.array([1.0, 0.5]))
    array([2., 5.])
    """
    if B.shape[1] == 0:
        return np.zeros(B.shape[0])
    # A contiguous row per point, reduced alone (numpy's sum along the
    # last axis); one product and one sum, cheap under autograd too.
    return (np.ascontiguousarray(B) * g).sum(axis=1)


def standard_errors_of(covariance: npt.ArrayLike) -> npt.NDArray:
    """
    The standard errors of a covariance matrix, the square roots of its
    diagonal in its order, and ``nan`` where a variance is negative or
    ``nan`` (a parameter on a boundary, or not estimated), without the
    invalid-value warning a bare ``sqrt`` gives. What every model's
    ``standard_errors()`` returns (#613).

    Examples
    --------
    >>> from surpyval.utils.linalg import standard_errors_of
    >>> standard_errors_of([[4.0, 1.0], [1.0, -1e-9]])
    array([ 2., nan])
    """
    var = np.diag(np.atleast_2d(np.asarray(covariance, dtype=float)))
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(var >= 0, var, np.nan))


def safe_quadform(V: npt.NDArray, u: npt.NDArray) -> float:
    """
    The quadratic form ``u' V^{-1} u`` via ``solve``, falling back to the
    pseudo-inverse when ``V`` is singular. This is the test-statistic
    shape shared by the log-rank and Gray's tests, where a degenerate
    group leaves ``V`` without full rank.
    """
    try:
        return float(u @ np.linalg.solve(V, u))
    except np.linalg.LinAlgError:
        return float(u @ finite_pinv(V) @ u)


# -- finite differences ----------------------------------------------------


def numerical_hessian(
    func: Callable[[npt.NDArray], float],
    x: npt.NDArray,
    step: "npt.NDArray | None" = None,
) -> npt.NDArray:
    """
    Central finite-difference Hessian of a scalar ``func`` at ``x``. Used
    to approximate the observed Fisher information from a negative
    log-likelihood minimised with a derivative-free optimiser.

    ``step`` is the per-parameter step array; the default is the
    fourth-root-of-machine-epsilon rule for a second-derivative central
    difference, ``eps**(1/4) * max(|x|, 1e-2)`` (about ``1.2e-4``
    relative). Callers with their own convention (Royston-Parmar and the
    frailty fitter use ``1e-5 * max(|x|, 1)``) pass it explicitly.

    The default was ``eps**(1/3)``, the rule for a *first* derivative.
    A second difference divides the rounding of ``func`` (``eps * |func|``)
    by ``step**2``, so its rounding error is balanced against the
    truncation error at ``eps**(1/4)``; at ``eps**(1/3)`` (``6e-6``) the
    rounding dominates where the curvature is small against ``|func|``.
    A generalized renewal fit with a weakly identified ``q`` (a negative
    log-likelihood of 2322, a standard error of 4.5) had a ``q`` standard
    error 0.5% off and differing by 0.7% between machines whose numpy
    rounds ``exp`` and ``log`` differently (AVX-512 or AVX2 kernels), and
    its interval 2% (#513's test); the larger step gives the converged
    value, to 1e-4, on both.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if step is None:
        step = (np.finfo(float).eps ** 0.25) * np.maximum(np.abs(x), 1e-2)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n)
            ei[i] = step[i]
            ej = np.zeros(n)
            ej[j] = step[j]
            H[i, j] = H[j, i] = (
                func(x + ei + ej)
                - func(x + ei - ej)
                - func(x - ei + ej)
                + func(x - ei - ej)
            ) / (4.0 * step[i] * step[j])
    return H


def _curvature_steps(
    func: Callable[[npt.NDArray], float],
    x: npt.NDArray,
    f0: float,
    scale: float,
) -> "npt.NDArray | None":
    """For each parameter, the step ``h`` at which ``func`` rises by
    ``scale**2 / 2`` on average over ``x + h`` and ``x - h``: ``scale``
    standard deviations of a likelihood that is quadratic there. Found
    from the function alone (a search over ``h`` by factors of 4, then
    the step its second difference implies), so it does not depend on the
    units of the parameter. ``None`` where a parameter has no such step
    (``func`` does not rise on both sides: a boundary, a flat
    direction)."""
    target = scale**2
    steps = (np.finfo(float).eps ** 0.25) * np.maximum(np.abs(x), 1e-2)

    def rise(i: int, h: float) -> float:
        e = np.zeros(x.size)
        e[i] = h
        with np.errstate(all="ignore"):
            out = func(x + e) + func(x - e) - 2.0 * f0
        return float(out) if np.isfinite(out) else np.inf

    for i in range(x.size):
        h = float(steps[i])
        delta = rise(i, h)
        for _ in range(200):
            if delta > 4.0 * target:
                h /= 4.0
            elif delta < target / 4.0:
                h *= 4.0
            else:
                break
            delta = rise(i, h)
        else:
            return None
        for _ in range(2):
            if not 0.0 < delta < np.inf:
                return None
            h *= np.sqrt(target / delta)
            delta = rise(i, h)
        steps[i] = h
    return steps


def curvature_scales(
    func: Callable[[npt.NDArray], float],
    x: npt.NDArray,
) -> npt.NDArray:
    """
    Each parameter's scale in a negative log-likelihood ``func`` at its
    minimum ``x``: the change in it, the others held, at which ``func``
    rises by one half on average over the two sides (one standard error,
    were ``func`` quadratic and the parameter alone). It moves with the
    unit a parameter is written in, so finite-difference steps taken as
    a fraction of it do not depend on that unit. All ``nan`` where some
    parameter has no such change (``func`` does not rise on both sides:
    a boundary, a flat direction).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.linalg import curvature_scales
    >>> def f(v):
    ...     return 0.5 * (v[0] / 2.0) ** 2 + 0.5 * (v[1] / 1e-6) ** 2
    >>> curvature_scales(f, np.array([0.0, 0.0])).round(12)
    array([2.e+00, 1.e-06])
    """
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        f0 = func(x)
        found = _curvature_steps(func, x, f0, 1.0) if np.isfinite(f0) else None
    return np.full(x.size, np.nan) if found is None else found


def scale_free_hessian(
    func: Callable[[npt.NDArray], float],
    x: npt.NDArray,
    scale: float = 3e-3,
    fallback_step: "npt.NDArray | None" = None,
) -> npt.NDArray:
    """
    Finite-difference Hessian of a negative log-likelihood ``func`` at
    its minimum ``x`` that does not depend on the units of the
    parameters.

    :func:`numerical_hessian` steps each parameter by a fraction of its
    own size (with a floor), so the points it evaluates, and with them
    its error, change when a parameter is rescaled: a scale of ``3e-4``
    (a time in hours where the fit in months had ``0.2``) is stepped by
    0.4% of itself, not 0.01%, and the standard errors move by a few
    parts in a thousand. Here the steps come from ``func`` itself:

    1. each parameter's step is the one at which ``func`` rises by
       ``scale**2 / 2`` (``scale`` standard deviations, were the others
       held), which gives a first Hessian ``H0``;
    2. ``func`` is then differenced in the coordinates ``z`` with ``x +
       L z``, ``L L' = inv(H0)``, in which its Hessian is the identity,
       with the step ``scale`` in every direction: the same points
       whatever linear map of the parameters the model is written in,
       and no loss to cancellation between strongly correlated
       parameters (a power law's exponent and scale);
    3. at ``scale``, ``2 scale``, ``4 scale`` and ``8 scale``, combined
       to cancel the three leading terms of a central difference's error
       (Richardson extrapolation: ``(4096 H1 - 1344 H2 + 84 H4 - H8) /
       2835``).

    ``scale`` (3e-3) balances two errors. A shorter step loses digits to
    rounding: ``func`` rises by only ``scale**2 / 2`` against its own
    size, so a likelihood of a few thousand in hours or seconds kept
    about seven digits of its Hessian at 1e-3. A longer one meets the
    terms Richardson leaves, which grow with how far the likelihood is
    from quadratic (a power law's exponent and scale in seconds).

    The result is mapped back to the parameters of ``x``. Where step 1
    or 2 cannot be done -- ``func`` does not rise on both sides of
    ``x``, or ``H0`` is not positive definite: a parameter on a
    boundary, a likelihood with no maximum there -- the plain
    :func:`numerical_hessian` is returned (in the steps
    ``fallback_step``, where the caller has its own, such as one that
    keeps a parameter inside its bounds), so such a fit is reported as
    it was.

    Against the closed-form Hessian of a power-law process's likelihood,
    the standard errors agree to 2e-9 with times in units from years to
    hours and to 5e-7 in seconds, where the plain rule is 4e-3 off in
    hours and fails in seconds. It costs about four times the
    evaluations of the plain rule, plus a few per parameter.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.linalg import scale_free_hessian
    >>> def f(v):
    ...     return v[0] ** 2 + 3 * v[0] * v[1] + 5 * v[1] ** 2
    >>> scale_free_hessian(f, np.array([0.0, 0.0])).round(6)
    array([[ 2.,  3.],
           [ 3., 10.]])
    >>> # the same function of a parameter in other units: v[1] = 1e6 w
    >>> def g(w):
    ...     return f(np.array([w[0], 1e6 * w[1]]))
    >>> (scale_free_hessian(g, np.array([0.0, 0.0])) / [[1, 1e6], [1e6, 1e12]]).round(6)
    array([[ 2.,  3.],
           [ 3., 10.]])
    """  # noqa: E501
    x = np.asarray(x, dtype=float)
    n = x.size
    with np.errstate(all="ignore"):
        f0 = func(x)
    steps = _curvature_steps(func, x, f0, scale) if np.isfinite(f0) else None
    if steps is None:
        return numerical_hessian(func, x, fallback_step)
    with np.errstate(all="ignore"):
        first = numerical_hessian(func, x, steps)
    if not np.all(np.isfinite(first)):
        return numerical_hessian(func, x, fallback_step)
    try:
        root = np.linalg.cholesky(np.linalg.inv(first))
    except np.linalg.LinAlgError:
        return numerical_hessian(func, x, fallback_step)

    def whitened(z: npt.NDArray) -> float:
        return func(x + root @ z)

    origin = np.zeros(n)
    with np.errstate(all="ignore"):
        one, two, four, eight = (
            numerical_hessian(whitened, origin, np.full(n, m * scale))
            for m in (1.0, 2.0, 4.0, 8.0)
        )
    in_z = (4096.0 * one - 1344.0 * two + 84.0 * four - eight) / 2835.0
    if not np.all(np.isfinite(in_z)):
        return first
    back = np.linalg.inv(root)
    out = back.T @ in_z @ back
    return (out + out.T) / 2.0


def numerical_gradient(
    func: Callable[[npt.NDArray], float],
    x: npt.NDArray,
    step: "npt.NDArray | None" = None,
) -> npt.NDArray:
    """
    Central finite-difference gradient of a scalar ``func`` at ``x``, with
    the per-parameter ``step`` (default ``1e-6 * max(|x|, 1)``): with
    :func:`numerical_hessian`, what checks that a derivative-free search
    stopped at a maximum (``is_local_minimum``).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.linalg import numerical_gradient
    >>> f = lambda v: v[0] ** 2 + 3 * v[1]
    >>> numerical_gradient(f, np.array([1.0, 2.0])).round(6)
    array([2., 3.])
    """
    x = np.asarray(x, dtype=float)
    if step is None:
        step = 1e-6 * np.maximum(np.abs(x), 1.0)
    g = np.zeros(x.size)
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = step[i]
        g[i] = (func(x + e) - func(x - e)) / (2.0 * step[i])
    return g


#: The shares of a step of :func:`delta_method_se` that are tried where the
#: whole of it leaves the function's domain.
_SHORTER = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)


def delta_method_se(
    func: Callable[[npt.NDArray], Any],
    mle: npt.NDArray,
    cov: npt.NDArray,
    scale_free: bool = False,
) -> npt.NDArray:
    """
    Standard errors of the (possibly vector-valued) function ``func`` of
    the parameters, evaluated at the MLE, via the delta method with a
    central-difference Jacobian: ``se_i = sqrt(J_i' cov J_i)``.

    The step is ``eps**(1/3) * max(|p|, 1e-2)``. Where that step leaves
    the function's domain (a positive parameter smaller than the step:
    an accelerated life model's constant ``c`` of 6e-9 against a step of
    6e-8 gave a ``nan`` bound, #617) the difference is taken again in a
    step relative to the parameter alone, and where that is no help (an
    additive hazards coefficient of 0 beside a failure rate of 6e-9: any
    step beyond the rate gives a negative hazard) in shorter ones.

    With ``scale_free=True`` the step is ``eps**(1/3)`` of the
    parameter's own standard error (``sqrt(cov[i, i])``) instead, where
    that is positive and finite: rescaling or shifting a parameter then
    moves its step with it, so the result does not depend on the units
    the model is written in. The floor of the default rule is a fixed
    amount of a parameter, far too long a step for a slope of ``1e-8``
    per second.
    """
    h = np.finfo(float).eps ** (1.0 / 3.0)
    mle = np.asarray(mle, dtype=float)
    step = h * np.maximum(np.abs(mle), 1e-2)
    if scale_free:
        with np.errstate(invalid="ignore"):
            sd = np.sqrt(np.diag(np.asarray(cov, dtype=float)))
        usable = np.isfinite(sd) & (sd > 0)
        step = np.where(usable, h * np.where(usable, sd, 1.0), step)
    # (a parameter taken as known can be at an end of its range, with nothing
    # on the other side of it)
    known = ~np.any(np.asarray(cov) != 0, axis=0)
    at = None
    cols = []
    for i in range(mle.size):

        def column(size: float) -> npt.NDArray:
            ei = np.zeros(mle.size)
            ei[i] = size
            return (
                np.asarray(func(mle + ei), dtype=float)
                - np.asarray(func(mle - ei), dtype=float)
            ) / (2.0 * size)

        col = column(step[i])
        small = h * abs(mle[i])
        if 0 < small < step[i] and not np.all(np.isfinite(col)):
            if at is None:
                at = np.asarray(func(mle), dtype=float)
            col = np.where(np.isfinite(at), column(small), col)
        if not known[i] and not np.all(np.isfinite(col)):
            if at is None:
                at = np.asarray(func(mle), dtype=float)
            for size in step[i] * np.array(_SHORTER):
                miss = np.isfinite(at) & ~np.isfinite(col)
                # (a step of a few last places of the parameter would tell
                # the rounding, or a derivative of 0)
                if not np.any(miss) or size < 1e4 * np.spacing(abs(mle[i])):
                    break
                col = np.where(miss, column(size), col)
        cols.append(np.where(np.isfinite(col), col, 0.0) if known[i] else col)
    J = np.stack(cols, axis=-1)
    var = np.einsum("...i,ij,...j->...", J, cov, J)
    with np.errstate(invalid="ignore"):
        return np.sqrt(var)


# -- normal-approximation confidence bounds --------------------------------


def bound_signs(alpha_ci: float, bound: str) -> tuple[float, npt.NDArray]:
    """
    The one-sided tail probability and the signs of the normal quantile
    for each requested bound: ``[-1, 1]`` (lower, upper) for two-sided
    bounds, a single sign otherwise.
    """
    if bound == "two-sided":
        return alpha_ci / 2.0, np.array([-1.0, 1.0])
    elif bound == "lower":
        return alpha_ci, np.array([-1.0])
    elif bound == "upper":
        return alpha_ci, np.array([1.0])
    raise option_error("bound", bound, BOUNDS)


def log_transformed_cb(
    estimate: npt.ArrayLike,
    se: npt.ArrayLike,
    alpha_ci: float = 0.05,
    bound: str = "two-sided",
) -> npt.NDArray:
    """
    Log-transformed normal confidence bounds ``est * exp(+/- z * se / est)``
    for a positive curve (the same construction as the exponential
    Greenwood bounds on the nonparametric MCF). Where the estimate is zero
    (e.g. a CIF at ``x = 0``) both bounds are zero.
    """
    from scipy.stats import norm

    estimate = np.asarray(estimate, dtype=float)
    se = np.asarray(se, dtype=float)
    alpha, signs = bound_signs(alpha_ci, bound)
    z = norm.ppf(1.0 - alpha)
    # (an end too far to be a number is inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = np.where(estimate > 0, se / estimate, 0.0)
        cb = estimate[..., None] * np.exp(signs * z * ratio[..., None])
    return cb if bound == "two-sided" else cb[..., 0]


# -- the scale of a Wald band on a survival function (#477, #504) ----------
#
# The univariate parametric, degradation and parametric regression models
# all form their Wald bands on ``sf``/``ff``/``Hf`` here, on the scale on
# which the family is a straight line in (log) time -- its
# probability-plot scale, the distribution's ``_cb_link``: ``log(-log S)``
# ("loglog") for the Weibull, Exponential, Rayleigh and Gumbel, the normal
# quantile of ``F`` ("probit") for the Normal and LogNormal, and the logit
# of ``F`` ("logit") for the Logistic, LogLogistic and every family with no
# such scale. Each scale is taken as ``u``, increasing in the cumulative
# hazard, and computed so that it stays accurate in both tails.


#: The rule every bootstrap bound reads its level from the refits with: the
#: bound at level ``p`` of ``n`` refits is the ``(n + 1) p``-th smallest,
#: interpolated linearly between refits, and the end refit beyond the first
#: and last (Davison and Hinkley 1997, section 5.2.2). It is
#: ``np.quantile``'s ``method="weibull"``; :func:`bootstrap_position` gives
#: the same position for code that indexes the sorted refits itself. The
#: k-th smallest of n draws sits at the ``k / (n + 1)`` quantile on average,
#: so this reads each level where the draws put it. ``np.quantile``'s
#: default, the ``(n - 1) p`` rule, reads every tail level nearer the
#: middle: at 200 refits a 95% interval spanned about the 3.0% to 97.0%
#: points of the refits' distribution, about 2% too narrow.
BOOTSTRAP_QUANTILE_METHOD: Final = "weibull"


def bootstrap_position(p: npt.ArrayLike, n: int) -> npt.NDArray:
    """The zero-based (fractional) position in ``n`` sorted refits of the
    bootstrap bound at level ``p``: ``(n + 1) p - 1``, the ``(n + 1) p``-th
    smallest. A position below 0 or above ``n - 1`` means the end refit on
    that side. The rule of :data:`BOOTSTRAP_QUANTILE_METHOD`."""
    return np.asarray(p, dtype=float) * (n + 1) - 1.0


def bootstrap_quantile(
    draws: npt.ArrayLike, p: npt.ArrayLike, nan_skip: bool = False
) -> npt.NDArray:
    """The bootstrap bound at level ``p`` of each column of ``draws`` (one
    refit per row), by :data:`BOOTSTRAP_QUANTILE_METHOD`. ``nan_skip=True``
    leaves ``nan`` refits out (``np.nanquantile``); otherwise a column with
    a ``nan`` gives ``nan``.

    A refit that ran off to a limit (``inf`` or ``-inf``) counts at its
    end: a level read at it, or between it and its neighbour, is that
    limit (``np.quantile`` alone gives ``nan`` there, from ``inf - inf``).
    Finite columns are read exactly as ``np.quantile`` reads them.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.linalg import bootstrap_quantile
    >>> bootstrap_quantile([1.0, 2.0, np.inf, np.inf], [0.5, 0.9])
    array([inf, inf])
    """
    quantile = np.nanquantile if nan_skip else np.quantile
    draws = np.asarray(draws, dtype=float)
    p = np.asarray(p, dtype=float)
    big = np.finfo(float).max
    with (
        np.errstate(over="ignore", invalid="ignore"),
        # np.nanquantile warns of an all-nan column, which is nan
        ignoring_warnings(RuntimeWarning),
    ):
        out = quantile(
            np.clip(draws, -big, big),
            p,
            axis=0,
            method=BOOTSTRAP_QUANTILE_METHOD,
        )
    # Where the level touches a refit at a limit, read in step with the
    # sorted draws: an indicator that sorts as they do (1 at +inf, 0 at
    # -inf), read at the same level, is off 0 (or 1) only there.
    for sign in (1.0, -1.0):
        if not np.any(draws == sign * np.inf):
            continue
        marks = (draws == np.inf) if sign > 0 else (draws != -np.inf)
        marks = np.where(np.isnan(draws), np.nan, marks.astype(float))
        with ignoring_warnings(RuntimeWarning):
            at = quantile(marks, p, axis=0, method=BOOTSTRAP_QUANTILE_METHOD)
        touched = at > 0 if sign > 0 else at < 1
        out = np.where(touched, sign * np.inf, out)
    return out


def of_one_refit(value: npt.ArrayLike, bound: str) -> npt.NDArray:
    """The bootstrap bound where there is one refit to go by, which gave
    ``value``: ``nan``, as it has no spread, but where the value is certain
    (:func:`surpyval.utils.certain.certain`), and is its own bound."""
    value = np.asarray(value, dtype=float)
    out = np.where(certain(value), value, np.nan)
    return np.stack([out, out], axis=-1) if bound == "two-sided" else out


def percentile_bounds(
    draws: npt.ArrayLike,
    alpha_ci: float,
    bound: str = "two-sided",
    nan_skip: bool = False,
) -> npt.NDArray:
    """The percentile bootstrap bound of ``draws`` (one resample per row):
    the ``alpha_ci`` quantile for ``bound="lower"``, the ``1 - alpha_ci``
    quantile for ``"upper"``, and otherwise the ``alpha_ci / 2`` and ``1 -
    alpha_ci / 2`` quantiles, stacked on a last axis of 2, each read from
    the resamples by :func:`bootstrap_quantile` (the ``(n + 1) p``-th
    smallest). Shared by the Kaplan-Meier, degradation,
    destructive-degradation and Buckley-James bootstraps (#351).
    ``nan_skip`` is :func:`bootstrap_quantile`'s. A single resample has no
    spread to read (:func:`of_one_refit`)."""
    draws = np.asarray(draws)
    if draws.shape[0] == 1:
        return of_one_refit(draws[0], bound)
    if bound == "lower":
        return bootstrap_quantile(draws, alpha_ci, nan_skip)
    if bound == "upper":
        return bootstrap_quantile(draws, 1.0 - alpha_ci, nan_skip)
    lo = bootstrap_quantile(draws, alpha_ci / 2.0, nan_skip)
    hi = bootstrap_quantile(draws, 1.0 - alpha_ci / 2.0, nan_skip)
    return np.stack([lo, hi], axis=-1)


def cb_link(dist: Any) -> str:
    """The scale of a family's Wald band on ``sf``/``ff``/``Hf``: the
    distribution's ``_cb_link``, or ``"logit"`` for a family without one."""
    return getattr(dist, "_cb_link", "logit")


def sf_link_from_H(H: npt.ArrayLike, link: str) -> npt.NDArray:
    """The band scale ``u`` of the survival ``exp(-H)``, from the cumulative
    hazard: ``log H``, ``Phi^-1(F)`` or ``logit F``. It stays finite where
    ``exp(-H)`` underflows, so a bound formed on it has no ceiling on
    ``Hf`` (#418); ``H = 0`` and ``H = inf`` give ``-inf`` and ``inf``."""
    H = np.asarray(H, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if link == "loglog":
            return np.log(H)
        F = -np.expm1(-H)
        if link == "probit":
            # Phi^-1(F) = -Phi^-1(S), with S = exp(-H) taken in log space
            # in the right half.
            return np.where(F < 0.5, ndtri(F), -ndtri_exp(-H))
        # logit F = log(F / S) = log F + H
        return np.log(F) + H


def sf_link_from_sf(
    sf: npt.ArrayLike, ff: npt.ArrayLike, link: str
) -> npt.NDArray:
    """The band scale ``u`` (as :func:`sf_link_from_H`) from the survival
    and the failure probability, each used where it is the smaller, so
    accurate where it is small (``1 - sf`` is not)."""
    sf = np.asarray(sf, dtype=float)
    ff = np.asarray(ff, dtype=float)
    left = ff < 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        if link == "loglog":
            return np.log(np.where(left, -np.log1p(-ff), -np.log(sf)))
        if link == "probit":
            return np.where(left, ndtri(ff), -ndtri(sf))
        return np.log(ff) - np.log(sf)


def sf_from_link(u: npt.ArrayLike, link: str, on: str) -> npt.NDArray:
    """``sf``, ``ff`` or ``Hf`` (``on``) at band scale ``u``, each to full
    precision in its own small tail."""
    u = np.asarray(u, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if link == "loglog":
            H = np.exp(u)
            if on == "sf":
                return np.exp(-H)
            return -np.expm1(-H) if on == "ff" else H
        if link == "probit":
            if on == "sf":
                return ndtr(-u)
            return ndtr(u) if on == "ff" else -log_ndtr(-u)
        if on == "sf":
            return expit(-u)
        return expit(u) if on == "ff" else np.logaddexp(0.0, u)


def link_band(
    u_hat: npt.ArrayLike,
    se_u: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    link: str,
    on: str = "sf",
) -> npt.NDArray:
    """
    A Wald band on ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``): ``u_hat`` +/-
    ``z se_u`` on the band scale ``link``, mapped to ``on``. Two-sided
    bounds put ``[lower, upper]`` on the last axis. Where ``u_hat`` is
    infinite (``sf`` exactly 1 or 0) the bounds are the estimate.

    ``u_hat`` and ``se_u`` come from :func:`sf_link_from_H` (or
    :func:`sf_link_from_sf`) and the delta method on it; on these scales
    the band is the envelope of the straight lines of the Wald ellipsoid,
    so it rises with time whenever the shape's own Wald interval excludes
    0, where a band on the logit of ``sf`` could turn back on small
    samples (#477).
    """
    from scipy.stats import norm

    u_hat = np.asarray(u_hat, dtype=float)
    se_u = np.asarray(se_u, dtype=float)
    alpha, signs = bound_signs(alpha_ci, bound)
    z = norm.ppf(1.0 - alpha)
    # sf falls as u rises; ff and Hf rise with it.
    direction = -1.0 if on == "sf" else 1.0
    with np.errstate(invalid="ignore"):
        u = u_hat[..., None] + direction * signs * z * se_u[..., None]
    u = np.where(np.isinf(u_hat)[..., None], u_hat[..., None], u)
    cb = sf_from_link(u, link, on)
    return cb if bound == "two-sided" else cb[..., 0]


def sf_link_bound(
    sf_hat: npt.ArrayLike,
    se: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    link: str = "logit",
    ff_hat: "npt.ArrayLike | None" = None,
    on: str = "sf",
) -> npt.NDArray:
    """
    The Wald band on ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``) from the
    survival ``sf_hat`` and its delta-method standard error ``se``, on the
    band scale ``link`` (see :func:`link_band`). ``ff_hat``, when given,
    is the failure probability to full precision where it is small
    (otherwise ``1 - sf_hat``). Where ``sf`` or ``ff`` is below the normal
    range the bounds are the edge they are at: the transform degenerates
    to 0/0 there, and the variance is noise (#256).
    """
    from scipy.stats import norm

    sf_hat = np.asarray(sf_hat, dtype=float)
    ff_hat = 1.0 - sf_hat if ff_hat is None else np.asarray(ff_hat, float)
    u_hat = sf_link_from_sf(sf_hat, ff_hat, link)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # |du / d sf|: 1 / (S H), 1 / phi(u) and 1 / (S F)
        if link == "loglog":
            slope = 1.0 / (sf_hat * np.exp(u_hat))
        elif link == "probit":
            slope = 1.0 / norm.pdf(u_hat)
        else:
            slope = 1.0 / (sf_hat * ff_hat)
        se_u = np.asarray(se, dtype=float) * slope
    tiny = np.finfo(float).tiny
    u_hat = np.where(ff_hat < tiny, -np.inf, u_hat)
    u_hat = np.where(sf_hat < tiny, np.inf, u_hat)
    return link_band(u_hat, se_u, alpha_ci, bound, link, on)


def wald_undefined(
    p_hat: float,
    var: float,
    lower: "float | None" = None,
    upper: "float | None" = None,
) -> "str | None":
    """
    Why a Wald bound on a parameter does not exist, or ``None`` when it
    does: the variance from the inverse observed information is negative
    or not finite (the information is not positive definite, typically
    because the estimate is at or near a boundary of the parameter
    space), or the estimate lies on the edge of the support that the
    bound's transformed scale (log or logit) needs it inside of (#411).
    A zero variance (a parameter fixed at fit time) is not undefined: its
    interval is the degenerate one at the estimate.
    """
    if not np.isfinite(var) or var < 0:
        return (
            "its variance from the inverse observed information is "
            f"{var:.3g}, so the information matrix is not positive "
            "definite (the estimate is at or near a boundary of the "
            "parameter space, or the likelihood is not regular there)"
        )
    if (lower is not None and p_hat <= lower) or (
        upper is not None and p_hat >= upper
    ):
        return (
            f"the estimate {p_hat:.6g} is on the edge of its support "
            f"({lower}, {upper}), where the likelihood is not regular"
        )
    return None


#: What :func:`warn_wald_undefined` suggests by default.
_WALD_ADVICE = (
    "a profile-likelihood or bootstrap interval, where the model has one, "
    "does not need the variance"
)


def warn_wald_undefined(
    what: str, reason: str, advice: "str | None" = None
) -> None:
    """The one warning a Wald bound that does not exist gives (#411):
    the bound on ``what`` is undefined because of ``reason``. ``advice``
    replaces the default suggestion, a profile-likelihood or bootstrap
    interval, for a model that has neither (#664)."""
    warnings.warn(
        f"The Wald confidence bound on {what} is undefined: {reason}. "
        f"nan is returned; {_WALD_ADVICE if advice is None else advice}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def no_wald_at_an_end(
    name: str, bound: str = "two-sided", end: float = 0.0
) -> npt.NDArray:
    """The Wald bound on the parameter ``name`` whose estimate is the ``end``
    of its range: ``nan``, with the one warning. No scale has an interval
    there, and one of the end alone would say that it is known.

    Examples
    --------
    >>> import warnings
    >>> from surpyval.utils.linalg import no_wald_at_an_end
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     no_wald_at_an_end("theta")
    array([nan, nan])
    >>> str(caught[0].message)[-67:]
    "nan is returned; use method='lr', whose interval starts at the end."
    """
    warn_wald_undefined(
        param_name(name),
        f"its estimate, {end:g}, is the end of its range",
        advice="use method='lr', whose interval starts at the end",
    )
    return np.full(2 if bound == "two-sided" else 1, np.nan)


def param_name(name: "str | None") -> str:
    """How :func:`warn_wald_undefined` names a parameter."""
    return "the parameter" if name is None else f"the parameter {name!r}"


def wald_bound_on_support(
    p_hat: float,
    var: float,
    lower: "float | None",
    upper: "float | None",
    alpha_ci: float = 0.05,
    bound: str = "two-sided",
    name: "str | None" = None,
    advice: "str | None" = None,
) -> npt.NDArray:
    """
    Wald confidence bound(s) on a single fitted parameter, computed on a
    transformed scale chosen from its support so the result respects it:
    a generalised logit for an interval-bounded parameter (e.g. a repair
    efficiency in ``(0, 1)``), log distance from the bound for a
    one-sided-bounded parameter (e.g. a positive rate), and the natural
    scale for an unbounded one.

    This is the core both ``param_cb`` implementations -- the
    recurrent-event inference mixin's and the parametric regression
    model's -- shared verbatim; each supplies ``p_hat``/``var`` and the
    parameter's ``(lower, upper)`` from its own bookkeeping.

    Where the bound does not exist (see :func:`wald_undefined`) it is
    ``nan``, with a warning naming the parameter ``name`` and why (and
    ``advice``, what to do instead, where the default suggestion does not
    apply); it used to be ``nan`` with only numpy's raw "invalid value
    encountered in sqrt", or a ``ZeroDivisionError`` for an estimate on
    the edge of an interval support (#411).
    """
    from scipy.stats import norm

    alpha, signs = bound_signs(alpha_ci, bound)
    reason = wald_undefined(p_hat, var, lower, upper)
    if reason is not None:
        # wald_bound_on_support -> param_cb -> the caller
        warn_wald_undefined(param_name(name), reason, advice=advice)
        return np.full(signs.shape, np.nan)
    offsets = signs * norm.ppf(1.0 - alpha) * np.sqrt(var)

    # (a bound past the largest number is infinite)
    with np.errstate(over="ignore"):
        if lower is not None and upper is not None:
            # Bounds on the generalised logit keep the result in (lower,
            # upper).
            width = upper - lower
            frac = (p_hat - lower) / width
            u_hat = np.log(frac / (1.0 - frac))
            du = offsets / (width * frac * (1.0 - frac))
            return lower + width / (1.0 + np.exp(-(u_hat + du)))
        elif lower is not None:
            # Bounds on log(p - lower) keep the result above ``lower``.
            return lower + (p_hat - lower) * np.exp(offsets / (p_hat - lower))
        elif upper is not None:
            # Bounds on log(upper - p) keep the result below ``upper``.
            return upper - (upper - p_hat) * np.exp(-offsets / (upper - p_hat))
    return p_hat + offsets


# -- eigenvalue surgery on symmetric matrices ------------------------------
#
# Three operations of one family: symmetrise, eigendecompose, repair the
# spectrum, reconstruct. They differ only in the repair and in what is
# rebuilt (the matrix, its inverse, or its square root). The floor
# conventions are the call sites' own and are preserved exactly:
# ``psd_precision`` includes the float-tiny guard in its floor where
# ``psd_floor`` does not, because the sites they replaced did the same.


def psd_project(matrix: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """
    Project a symmetric matrix onto the positive semi-definite cone
    by clipping negative eigenvalues to zero.

    Returns the projected matrix and whether any eigenvalue was
    *materially* negative (beyond floating-point noise).
    """
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    tol = 1e-10 * max(np.abs(eigvals).max(), np.finfo(float).tiny)
    clipped = bool((eigvals < -tol).any())
    eigvals = np.clip(eigvals, 0.0, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T, clipped


def psd_floor(
    matrix: npt.NDArray, rel_floor: float, abs_floor: float
) -> npt.NDArray:
    """
    Symmetrise ``matrix`` and floor its eigenvalues at
    ``max(eigmax * rel_floor, abs_floor)``, so a rank-deficient moment
    estimate becomes safely positive definite (e.g. before a Cholesky
    factorisation).
    """
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    floor = max(eigvals.max() * rel_floor, abs_floor)
    eigvals = np.clip(eigvals, floor, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def psd_precision(
    matrix: npt.NDArray, rel_floor: float, abs_floor: float
) -> npt.NDArray:
    """
    Inverse of a symmetric ``matrix`` with its eigenvalues floored at
    ``max(eigmax * rel_floor, abs_floor, tiny)`` before inversion: a
    rank-deficient or tiny matrix gives a very tight (but proper)
    precision in the deficient directions rather than a singular one.
    """
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    floor = max(eigvals.max() * rel_floor, abs_floor, np.finfo(float).tiny)
    inv_eigvals = 1.0 / np.clip(eigvals, floor, None)
    return eigvecs @ np.diag(inv_eigvals) @ eigvecs.T


def psd_root(matrix: npt.NDArray) -> npt.NDArray:
    """
    A square-root factor ``R`` of a symmetric ``matrix`` with its
    eigenvalues clipped non-negative, such that ``R R' = matrix`` (after
    the clip). Robust for multivariate-normal sampling from a covariance
    that may itself have been PSD-clipped: ``mean + z @ R.T``.
    """
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    return eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0.0, None)))
