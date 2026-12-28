"""Elliptical copulas: the Gaussian and Student-t copulas.

The Gaussian copula's CDF is the bivariate-normal CDF, which has no
``autograd`` path, so every primitive here is supplied in closed form using
``scipy``. The single parameter is the correlation ``rho in (-1, 1)``; it is
optimised on a ``tanh`` reparameterisation so the optimiser stays in range.

The Student-t copula adds the degrees of freedom ``nu > 0`` (optimised on
the log scale). Its h-function, density and conditional inverse are closed
forms in the univariate t distribution; its CDF, the bivariate t CDF, is
the integral of the h-function, evaluated by tanh-sinh quadrature (see
:meth:`StudentTCopula.cdf`).
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import (
    log_ndtr,
    ndtr,
    ndtri,
    owens_t,
    poch,
    stdtr,
    stdtrit,
)

from surpyval.multivariate.parametric.copula.copula import _U_CLIP, Copula
from surpyval.multivariate.parametric.data import axes_of
from surpyval.utils.no_maximum import warn_no_maximum
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option

# The fit's start is kept this far inside (-1, 1): a start of rho = +-1
# (from a Kendall's tau of +-1) has no tanh-scale value to search from.
_RHO_START = 0.9999


#: Above this many degrees of freedom a Student-t copula is evaluated as
#: its limit: the Gaussian, or the t at this value, the same to the last
#: digits. The t's own formulas lose them, then overflow (a likelihood of
#: infinity from ``nu = 1e205``, and in a vine from 1e40).
_GAUSSIAN_NU = 1e17

#: A ``nu`` above this has run off to the Gaussian limit: a row's
#: log-density differs from its limit by a multiple of ``1 / nu``, whose
#: second difference in ``nu`` is lost to rounding, so an information
#: matrix with ``nu`` in it is noise, or cannot be inverted.
_NU_RUN_OFF = 1e9
#: A t quantile beyond this has a square that overflows (or, over a
#: small ``nu``, does), and scipy's own
#: stops at about 1e153: the density and h-function there are worked out on
#: the scale of normal scores, in logs (``StudentTCopula._far_pdf``). It
#: takes a ``nu`` of about 0.07 or less.
_FAR_T = 1e140
#: Below this ``nu`` the CDF's integral is split at more points
#: (``StudentTCopula._integral_over_s``)
_STEPPED_NU = 0.25


def _one_minus_rho2(rho: float) -> float:
    """``1 - rho**2`` as ``(1 - |rho|)(1 + |rho|)``, accurate however near
    ``|rho|`` is to 1 (``1 - |rho|`` is exact for ``|rho| >= 1/2``), where
    ``1 - rho**2`` loses the digits of ``rho**2`` that round away."""
    r = abs(rho)
    return (1.0 - r) * (1.0 + r)


#: The least ``nu`` a two-series t fit takes: the log-likelihood there is
#: thousands below that at ``nu = 1`` on any data but ties in size, and,
#: worked out in logs (``_FAR_T``), slow; the check of a fitted ``nu`` asks
#: for a millionth of it.
_LEAST_NU = 1e-4


def _normal_score(p: Any, q: Any) -> Any:
    """The normal quantile at ``p``, from ``p`` or its complement ``q``,
    whichever is the smaller."""
    return onp.where(
        p <= 0.5, ndtri(onp.minimum(p, 0.5)), -ndtri(onp.minimum(q, 0.5))
    )


def _toward(rho: float) -> float:
    """The sign of the dependence, +1 for ``rho >= 0``. As ``|rho|`` nears
    1 the two quantiles of a likely point near each other (or each
    other's negative), so the quadratic forms below are written in their
    difference ``a - s b``, which then cancels nothing."""
    return 1.0 if rho >= 0 else -1.0


# Below this, the Gaussian copula's CDF is integrated (``_normal_orthant``):
# ``_normal_cdf2`` is accurate to about 3e-16 absolute, so a value of 1e-3
# keeps ~13 digits there, and 1e-20 none.
_SMALL_CDF = 1e-3
# Gauss-Legendre rule of each piece of ``_normal_orthant``'s graded mesh
_GL_X, _GL_W = onp.polynomial.legendre.leggauss(20)
# Pieces per graded segment (the first is ``scale / 2`` long, each next one
# twice the last, the final one reaching the segment's end)
_GRADED_PIECES = 40
# How far below the integrand's mode its tail is followed: its log is
# concave with curvature at most -1, so beyond this it is below e^-72 of
# the mode
_ORTHANT_REACH = 12.0


def _normal_cdf2(a: Any, b: Any, rho: float) -> Any:
    """``P(X <= a, Y <= b)`` for standard normals with correlation ``rho``
    in ``[-1, 1]``, for arrays of finite ``a`` and ``b`` of one shape:
    Owen's (1956, "Tables for computing bivariate normal probabilities",
    Annals of Mathematical Statistics 27) reduction to his T function,

    .. math::
        \\Phi_2(a, b; \\rho) = \\tfrac12 \\Phi(a) + \\tfrac12 \\Phi(b)
        - T\\left(a, \\frac{b - \\rho a}{a \\sigma}\\right)
        - T\\left(b, \\frac{a - \\rho b}{b \\sigma}\\right)
        - \\tfrac12 [a, b \\text{ of opposite signs}],

    :math:`\\sigma = \\sqrt{1 - \\rho^2}`, which scipy evaluates for
    whole arrays (its ``multivariate_normal.cdf`` takes a point at a
    time, about thirty times slower; #1900). Within 6e-16 absolute of
    mpmath's integral, also for ``|rho|`` within 1e-12 of 1."""
    s = _toward(rho)
    gap = 1.0 - abs(rho)
    sigma = onp.sqrt(_one_minus_rho2(rho))
    # b - rho a and a - rho b, from b - s a and 1 - |rho|
    d = b - s * a
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        slope_a = (d + s * gap * a) / (a * sigma)
        slope_b = (s * gap * b - s * d) / (b * sigma)
    if sigma == 0.0:
        # |rho| = 1 at a point on its line, where the slopes are 0 / 0
        slope_a, slope_b = onp.where(d == 0, 0.0, (slope_a, slope_b))
    # (at a = 0 the slope is infinite, with the sign of b)
    slope_a = onp.where(a == 0, onp.where(b < 0, -onp.inf, onp.inf), slope_a)
    slope_b = onp.where(b == 0, onp.where(a < 0, -onp.inf, onp.inf), slope_b)
    out = 0.5 * (ndtr(a) + ndtr(b)) - owens_t(a, slope_a) - owens_t(b, slope_b)
    low, high = onp.minimum(a, b), onp.maximum(a, b)
    out = out - onp.where((low < 0) & (high >= 0), 0.5, 0.0)
    centre = 0.25 + onp.arctan2(rho, sigma) / (2.0 * onp.pi)
    out = onp.where((a == 0) & (b == 0), centre, out)
    return onp.clip(out, 0.0, 1.0)


def _normal_orthant(a: Any, b: Any, rho: float, log: bool = False) -> Any:
    """``P(X <= a, Y <= b)`` for standard normals with correlation
    ``rho``, with its relative accuracy however small it is (#619); its
    ``log``, which holds where it is too small for a float.

    It is :math:`\\int_{-\\infty}^a \\phi(x)\\, \\Phi((b - \\rho x) /
    \\sigma)\\, dx`, :math:`\\sigma = \\sqrt{1 - \\rho^2}`, whose integrand
    is positive and log-concave, with its log (``log_ndtr``) accurate
    everywhere. The integral is taken by Gauss-Legendre on a mesh graded
    geometrically away from each place the integrand changes fastest --
    its mode, the upper end ``a`` and the point where the conditional
    median of ``Y`` passes ``b`` -- from that place's own scale (the
    reciprocal of the larger of the log-integrand's slope and the square
    root of its curvature there), so that a peak a millionth as wide as
    the range is resolved as well as a broad one.
    """
    a, b = onp.broadcast_arrays(
        onp.asarray(a, dtype=float), onp.asarray(b, dtype=float)
    )
    if a.size > 1:
        # (units that enter at one time are one point, worked out once)
        points = onp.stack([a.ravel(), b.ravel()], axis=1)
        each, of = onp.unique(points, axis=0, return_inverse=True)
        if len(each) < a.size:
            found = _normal_orthant(each[:, 0], each[:, 1], rho, log)
            return found[onp.ravel(of)].reshape(a.shape)
    shape = a.shape
    a, b = a.ravel(), b.ravel()
    sigma = onp.sqrt(_one_minus_rho2(rho))
    k = -rho / sigma
    c = b / sigma
    log_root = 0.5 * onp.log(2.0 * onp.pi)

    def log_f(x: Any, cc: Any) -> Any:
        return -0.5 * x * x - log_root + log_ndtr(cc + k * x)

    def mills(z: Any) -> Any:
        # phi(z) / Phi(z), the slope of log Phi
        return onp.exp(-0.5 * z * z - log_root - log_ndtr(z))

    def slope(x: Any, cc: Any) -> Any:
        return -x + k * mills(cc + k * x)

    def scale(x: Any, cc: Any) -> Any:
        z = cc + k * x
        m = mills(z)
        curvature = 1.0 + k * k * m * (z + m)
        return 1.0 / onp.maximum(
            onp.abs(slope(x, cc)), onp.sqrt(onp.maximum(curvature, 1.0))
        )

    # The mode: the root of the (decreasing) slope below a, or a itself.
    # The slope is positive far enough below (the integrand's log falls
    # at least quadratically), found by doubling steps, then bisection.
    rising = slope(a, c) >= 0
    lo = a - 1.0
    step = onp.ones_like(a)
    for _ in range(64):
        low = slope(lo, c) < 0
        if not low.any():
            break
        step = onp.where(low, 2.0 * step, step)
        lo = onp.where(low, lo - step, lo)
    hi = a.copy()
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        up = slope(mid, c) > 0
        lo, hi = onp.where(up, mid, lo), onp.where(up, hi, mid)
    mode = onp.where(rising, a, 0.5 * (lo + hi))
    # Where the conditional median of Y passes b, if that is in range
    if k != 0.0:
        kink = onp.clip(-c / k, mode - _ORTHANT_REACH, a)
    else:
        kink = a
    points = onp.sort(onp.stack([mode, kink, a], axis=1), axis=1)
    scales = scale(points, c[:, None])
    top = log_f(mode, c)

    def graded(anchor: Any, length: Any, sc: Any, side: float) -> Any:
        """The integral over ``length`` on ``side`` of ``anchor``, on a
        mesh graded from it, relative to the mode's value."""
        j = onp.arange(-1, _GRADED_PIECES - 1)
        edges = onp.minimum(sc[:, None] * 2.0 ** j[None, :], length[:, None])
        edges[:, -1] = length
        edges = onp.concatenate([onp.zeros((len(sc), 1)), edges], axis=1)
        half = 0.5 * (edges[:, 1:] - edges[:, :-1])
        mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
        d = mid[:, :, None] + half[:, :, None] * _GL_X
        x = anchor[:, None, None] + side * d
        values = onp.exp(log_f(x, c[:, None, None]) - top[:, None, None])
        return onp.sum(half[:, :, None] * _GL_W * values, axis=(1, 2))

    # The lower tail from the lowest point, then each gap between points,
    # each half graded from its own end.
    total = graded(
        points[:, 0], onp.full(len(a), _ORTHANT_REACH), scales[:, 0], -1.0
    )
    for i in (0, 1):
        half_gap = 0.5 * (points[:, i + 1] - points[:, i])
        total += graded(points[:, i], half_gap, scales[:, i], 1.0)
        total += graded(points[:, i + 1], half_gap, scales[:, i + 1], -1.0)
    if log:
        return (top + onp.log(total)).reshape(shape)
    return (onp.exp(top) * total).reshape(shape)


def _neg_ll_inside(copula: Copula, params: Any, dims: list, w: Any) -> float:
    """The negative log-likelihood, ``inf`` at ``|rho| = 1`` (where the
    search's tanh rounds to 1): no copula of the family is there, and its
    formulas divide by ``1 - rho**2``."""
    if not abs(float(params[0])) < 1.0:
        return onp.inf
    return Copula.neg_ll(copula, params, dims, w)


def _warn_if_rho_at_bound(
    copula: Copula, margin_models: list, data: Any, theta: npt.NDArray
) -> bool:
    """Warn when the search ran ``rho`` to +-1 on data that are not
    perfectly dependent (those are told so first; see
    ``Copula._warn_if_perfectly_dependent``), as data censored in one
    dimension can do. Returns whether it warned.

    The criterion: the bound is at least as likely as the ``rho`` reached
    (the likelihood at the last double before it, ``1 - 2**-53`` from
    it, is no lower), and the ``rho`` reached is more likely than
    ``rho = 0`` (the data say something about ``rho``). The likelihood
    then keeps increasing to the bound, or rises to a plateau there (rows
    whose likelihood tends to 1, such as a censored row whose bound lies
    below the comonotone value, reach 1 in floating point before ``rho``
    does). At an interior maximum the bound is far less likely, and a
    likelihood flat in ``rho`` is as high at 0, so neither warns. Any
    other parameter (the t copula's ``nu``) is kept at its value.
    """
    rho = float(theta[0])
    s = _toward(rho)
    edge = onp.array(theta, dtype=float)
    edge[0] = s * onp.nextafter(1.0, 0.0)
    independent = onp.array(theta, dtype=float)
    independent[0] = 0.0
    dims = [
        copula._prepare_dim(margin_models[d], *data.dimension(d))
        for d in range(data.D)
    ]
    nll = copula.neg_ll(theta, dims, data.n)
    nll_edge = copula.neg_ll(edge, dims, data.n)
    nll_independent = copula.neg_ll(independent, dims, data.n)
    if not nll_edge <= nll < nll_independent:
        return False
    if copula._has_a_highest_point(dims, data.n, theta):
        # (it is closer to the bound than the doubles tell apart)
        return False
    bound, kind, relation = (
        ("1", "comonotone", "increasing")
        if s > 0
        else ("-1", "countermonotone", "decreasing")
    )
    warn_no_maximum(
        f"rho runs to {bound}: the likelihood keeps increasing towards "
        f"the {kind} copula (a Frechet bound), which the {copula.name} "
        f"family reaches only as rho tends to {bound}",
        f"The reported rho = {rho!r} and the dependence measures "
        "derived from it are meaningless",
        f"the data are consistent with one variable being an {relation} "
        f"function of the other (the {kind} model): model that "
        "relationship directly rather than with a copula",
    )
    return True


class _AnyAxes(Copula):
    """``fit`` and ``from_params`` of an elliptical family, which takes
    two or more series: two as the bivariate family, more as the family
    of ``elliptical_nd.py``."""

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        c: "npt.ArrayLike | None" = None,
        n: "npt.ArrayLike | None" = None,
        t: "npt.ArrayLike | None" = None,
        margins: Any = None,
        how: str = "IFM",
        xl: "npt.ArrayLike | None" = None,
        xr: "npt.ArrayLike | None" = None,
        init: "npt.ArrayLike | None" = None,
        rotation: int = 0,
        structure: str = "unstructured",
    ) -> Any:
        """Fit the copula and its margins to data of two or more series.

        With two series this is the bivariate fit (see
        :meth:`Copula.fit <surpyval.multivariate.Copula.fit>`, whose
        arguments these are). With three or more, the copula is that of
        a multivariate normal (or t) vector with a correlation matrix,
        and the model returned has a value per series at every point.

        Parameters
        ----------
        x, c, n, t, xl, xr
            Multivariate survival data, or a ``MultivariateSurpyvalData``
            as ``x``, with ``D >= 2`` axes. Each series of a row has its
            own censoring code and truncation window. With more than two
            series, rows may have up to 15 censored, or truncated, series
            (14 for the Student-t).
        margins : sequence of length D
            A distribution to fit, or a fitted model, per series.
        how : {"IFM", "MLE"}
            The margins first and then the copula (the default), or all
            the parameters jointly.
        init : array like, optional
            Starting values of the copula's parameters.
        rotation : int, optional
            Not for these families (they are radially symmetric).
        structure : {"unstructured", "exchangeable"}, optional
            The correlation matrix of more than two series: a
            correlation per pair of series (``rho_i_j``; the default), or
            one ``rho`` for every pair. With two series the two are the
            same model.

        Returns
        -------
        CopulaModel
            For more than two series, a ``CopulaModel`` whose points are
            ``(x_1, ..., x_D)`` rows, with ``correlation`` (the matrix),
            ``conditional_cdf(x, of, given)`` and matrices of the
            dependence measures.

        Examples
        --------
        Three components whose lives depend on each other:

        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Gaussian
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> truth = Gaussian.from_params([0.5, 0.2, 0.4], margins)
        >>> X = truth.random(300, random_state=0)
        >>> model = Gaussian.fit(X, margins=[Weibull, Weibull, Weibull])
        >>> model.parameter_names
        ['rho_0_1', 'rho_0_2', 'rho_1_2']
        >>> model.params.round(2)
        array([0.52, 0.18, 0.39])
        >>> model.param_cb("rho_0_1").round(2)
        array([0.43, 0.59])
        >>> exchangeable = Gaussian.fit(
        ...     X, margins=[Weibull] * 3, structure="exchangeable"
        ... )
        >>> exchangeable.params.round(2)
        array([0.36])
        """
        from .elliptical_nd import STRUCTURES, for_axes

        check_option("structure", structure, STRUCTURES)
        axes = axes_of(x, xl)
        family: Any = self
        if axes > 2:
            family = for_axes(self.name, axes, structure)
        fit = Copula.fit if axes <= 2 else type(family).fit
        return fit(
            family,
            x,
            c=c,
            n=n,
            t=t,
            margins=margins,
            how=how,
            xl=xl,
            xr=xr,
            init=init,
            rotation=rotation,
        )

    @takes_unit
    def from_params(
        self,
        params: Any,
        margins: Any,
        rotation: int = 0,
        structure: str = "unstructured",
    ) -> Any:
        """The model of known parameters and margins, without fitting.

        Parameters
        ----------
        params : array like
            The copula's parameters. For two margins, ``[rho]`` (and
            ``nu`` for the Student-t). For ``D > 2`` margins, the
            correlation of each pair of series in the order ``(0, 1),
            (0, 2), ..., (1, 2), ...`` (one ``rho`` if
            ``structure="exchangeable"``), then the Student-t's ``nu``;
            or a ``D`` by ``D`` correlation matrix (``(matrix, nu)`` for
            the Student-t). Correlations that do not make a
            positive-definite matrix are refused.
        margins : sequence of fitted models
            One per series, each with ``ff`` and ``df``.
        rotation : int, optional
            Not for these families.
        structure : {"unstructured", "exchangeable"}, optional
            The correlation matrix of more than two series.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import StudentT
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> model = StudentT.from_params([0.5, 0.2, 0.4, 6.0], margins)
        >>> model.correlation
        array([[1. , 0.5, 0.2],
               [0.5, 1. , 0.4],
               [0.2, 0.4, 1. ]])
        >>> model.tail_dependence()[0].round(3)
        array([[1.   , 0.17 , 0.068],
               [0.17 , 1.   , 0.127],
               [0.068, 0.127, 1.   ]])
        """
        from .elliptical_nd import STRUCTURES, for_axes

        check_option("structure", structure, STRUCTURES)
        if isinstance(margins, (list, tuple)) and len(margins) > 2:
            return for_axes(self.name, len(margins), structure).from_params(
                params, margins, rotation=rotation
            )
        return Copula.from_params(self, params, margins, rotation=rotation)


class GaussianCopula(_AnyAxes):
    """Gaussian copula, ``rho in (-1, 1)`` (no tail dependence).

    Every function is accurate for any ``|rho| < 1``: the formulas are
    written in ``1 - |rho|`` and in the difference of the two normal
    quantiles, and the CDF is scipy's bivariate normal CDF (Genz's
    algorithm), within 1e-14 of a 40-digit integration up to ``rho = 1 -
    2**-52``.
    """

    name = "Gaussian"
    bounds = ((-1, 1),)
    parameter_names = ["rho"]
    dependence_limits = {1: "rho tends to 1", -1: "rho tends to -1"}

    def neg_ll(self, params: Any, dims: list, weights: npt.NDArray) -> float:
        return _neg_ll_inside(self, params, dims, weights)

    def _warn_if_no_maximum(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> bool:
        return _warn_if_rho_at_bound(self, margin_models, data, theta)

    def cdf(self, u: Any, v: Any, rho: Any) -> Any:
        rho = float(rho)
        a = ndtri(onp.clip(onp.asarray(u, dtype=float), 1e-12, 1 - 1e-12))
        b = ndtri(onp.clip(onp.asarray(v, dtype=float), 1e-12, 1 - 1e-12))
        a, b = onp.broadcast_arrays(a, b)
        # A missing coordinate gives a missing value (#382); the point is
        # evaluated at 0 and overwritten.
        missing = onp.isnan(a) | onp.isnan(b)
        out = onp.asarray(
            _normal_cdf2(
                onp.where(missing, 0.0, a), onp.where(missing, 0.0, b), rho
            )
        )
        # That value is accurate in absolute terms only: a small one is
        # integrated instead, keeping its relative accuracy (#619).
        small = (out < _SMALL_CDF) & ~missing
        if small.any():
            out[small] = _normal_orthant(a[small], b[small], rho)
        return onp.where(missing, onp.nan, out)

    def du(self, u: Any, v: Any, rho: Any) -> Any:
        rho = float(rho)
        a = ndtri(onp.clip(onp.asarray(u, dtype=float), 1e-12, 1 - 1e-12))
        b = ndtri(onp.clip(onp.asarray(v, dtype=float), 1e-12, 1 - 1e-12))
        # b - rho a, from b - s a and 1 - |rho|
        s = _toward(rho)
        num = (b - s * a) + s * (1.0 - abs(rho)) * a
        return ndtr(num / onp.sqrt(_one_minus_rho2(rho)))

    def dv(self, u: Any, v: Any, rho: Any) -> Any:
        return self.du(v, u, rho)

    # The quadrants and h-function complements (#619), exact: the copula
    # is radially symmetric, so the upper quadrant at (u, v) is C(1 - u,
    # 1 - v), and P(U <= u, V > v) is the copula with -rho at (u, 1 - v)
    # (-Y has correlation -rho with X).
    exchangeable = True

    def _survival(self, u: Any, v: Any, rho: Any) -> Any:
        return self.cdf(1.0 - u, 1.0 - v, rho)

    def _below_above(self, u: Any, v: Any, rho: Any) -> Any:
        return self.cdf(u, 1.0 - v, -float(rho))

    def _du_upper(self, u: Any, v: Any, rho: Any) -> Any:
        return self.du(1.0 - u, 1.0 - v, rho)

    def pdf(self, u: Any, v: Any, rho: Any) -> Any:
        rho = float(rho)
        a = ndtri(onp.clip(onp.asarray(u, dtype=float), 1e-12, 1 - 1e-12))
        b = ndtri(onp.clip(onp.asarray(v, dtype=float), 1e-12, 1 - 1e-12))
        denom = _one_minus_rho2(rho)
        # (rho^2 (a^2 + b^2) - 2 rho a b) / (2 (1 - rho^2)), its numerator
        # as rho^2 (a - s b)^2 - 2 rho a b (1 - |rho|): no difference of
        # large terms as |rho| nears 1.
        s = _toward(rho)
        quad = rho**2 * (a - s * b) ** 2 / (2.0 * denom) - rho * a * b / (
            1.0 + abs(rho)
        )
        return onp.exp(-quad) / onp.sqrt(denom)

    def kendall_tau(self, rho: float) -> float:  # type: ignore[override]
        return 2.0 / onp.pi * onp.arcsin(float(rho))

    def spearman_rho(self, rho: float) -> float:  # type: ignore[override]
        return 6.0 / onp.pi * onp.arcsin(float(rho) / 2.0)

    def sample_uv(
        self,
        size: int,
        params: Any,
        random_state: "int | None" = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        rho = float(params[0])
        rng = as_generator(random_state)
        z1 = rng.standard_normal(size)
        z2 = rng.standard_normal(size)
        z2 = rho * z1 + onp.sqrt(_one_minus_rho2(rho)) * z2
        return ndtr(z1), ndtr(z2)

    def _bounds_transforms(self) -> tuple:
        # tanh keeps rho inside (-1, 1) during optimisation (but for its
        # rounding to +-1, which ``neg_ll`` rejects).
        def to_unbounded(params: npt.NDArray) -> npt.NDArray:
            return onp.arctanh(onp.asarray(params, dtype=float))

        def to_bounded(phi: npt.NDArray) -> npt.NDArray:
            return onp.tanh(onp.asarray(phi, dtype=float))

        return to_unbounded, to_bounded

    def _init_theta(self, dims: list) -> npt.NDArray:
        rho = onp.sin(onp.pi / 2.0 * self._emp_tau(dims))
        return onp.asarray([onp.clip(rho, -_RHO_START, _RHO_START)])


def _tanh_sinh(step: float = 1.0 / 16.0, reach: float = 3.25) -> tuple:
    """Tanh-sinh (double exponential) rule on ``(0, 1)``: the nodes as
    ``(z, 1 - z)`` (both exact, so the nodes crowding either end keep
    their distance to it) and the weights.

    The rule converges exponentially even for an integrand with algebraic
    singularities at the ends of the interval, which is what the
    h-function of the t copula has (see :meth:`StudentTCopula.cdf`).
    """
    t = onp.arange(-reach, reach + step / 2, step)
    s = 0.5 * onp.pi * onp.sinh(t)
    # z = (1 + tanh(s)) / 2 = expit(2 s), its complement expit(-2 s)
    z = 1.0 / (1.0 + onp.exp(-2.0 * s))
    zc = 1.0 / (1.0 + onp.exp(2.0 * s))
    w = step * onp.pi * onp.cosh(t) * z * zc
    return z, zc, w


_TS_Z, _TS_ZC, _TS_W = _tanh_sinh()


# The rule of ``_t_cdf2`` (a step of 1/32: against 1/64, within 2e-12;
# 1/24 was 6e-11 off), and how many points it takes at once
_T2_Z, _, _T2_W = _tanh_sinh(step=1.0 / 32.0)
_T2_BLOCK = 2048


def _t_cdf2(a: Any, b: Any, rho: float, nu: float) -> Any:
    """``P(X <= a, Y <= b)`` for a standard bivariate t pair with ``nu``
    degrees of freedom and correlation ``rho`` in ``[-1, 1]``, for 1-D
    arrays of ``a`` and ``b`` below 1e100 in size, to about 2e-12
    absolute.

    Its derivative in the correlation is elementary (Genz 2004, "Numerical
    computation of rectangular bivariate and trivariate normal and t
    probabilities", Statistics and Computing 14), so it is
    the value at the comonotone pair, ``min(T(a), T(b))``, less the
    integral of that derivative from ``rho`` to 1,

    .. math::
        \\frac{1}{2\\pi} \\int_0^{\\arccos\\rho} \\left(1 +
        \\frac{(a - b)^2}{\\nu \\sin^2\\phi} + \\frac{a b}{\\nu
        \\cos^2(\\phi / 2)}\\right)^{-\\nu / 2} d\\phi

    (a negative ``rho`` through ``P(X <= a) - P(X <= a, -Y < -b)``). With
    no t CDF at each node it takes about a tenth of the time of
    :meth:`StudentTCopula.cdf` (#1900), which keeps the relative accuracy
    of a small value, as this does not."""
    if rho < 0:
        b = -b
        base = onp.maximum(stdtr(nu, a) - stdtr(nu, b), 0.0)
    else:
        base = stdtr(nu, onp.minimum(a, b))
    top = float(onp.arctan2(onp.sqrt(_one_minus_rho2(rho)), abs(rho)))
    if top == 0.0:
        return base
    phi = top * _T2_Z
    apart = 1.0 / (nu * onp.sin(phi) ** 2)
    along = 1.0 / (nu * onp.cos(0.5 * phi) ** 2)
    between = onp.empty(a.shape)
    for start in range(0, a.size, _T2_BLOCK):
        x = a[start : start + _T2_BLOCK, None]
        y = b[start : start + _T2_BLOCK, None]
        q = onp.maximum((x - y) ** 2 * apart + x * y * along, 0.0)
        between[start : start + _T2_BLOCK] = (
            onp.exp(-0.5 * nu * onp.log1p(q)) @ _T2_W
        )
    between *= top / (2.0 * onp.pi)
    return onp.clip(base + between if rho < 0 else base - between, 0.0, 1.0)


def _log_t_pdf(nu: float, x: Any) -> Any:
    """``log t_nu(x)``, the univariate t density, accurate for any ``nu``
    (its constant from scipy's Pochhammer symbol, as
    :func:`_log_t_constant`'s) and any ``x`` (``log1p(x^2 / nu)``, as
    ``2 log|x / sqrt(nu)|`` where ``x^2`` would overflow)."""
    q = onp.abs(x) / onp.sqrt(nu)
    big = q > 1e150
    with onp.errstate(divide="ignore"):
        log1p_q2 = onp.where(
            big, 2.0 * onp.log(q), onp.log1p(onp.where(big, 0.0, q) ** 2)
        )
    log_c = onp.log(poch(nu / 2.0, 0.5)) - 0.5 * onp.log(nu * onp.pi)
    return log_c - (nu + 1.0) / 2.0 * log1p_q2


def _scale_cdf(m: int, x: Any) -> tuple:
    """``(T_m(x), 1 - T_m(x))`` for the t distribution with ``m = 1``
    (Cauchy) or ``2`` degrees of freedom, whose CDFs and quantiles are in
    closed form; each accurate where it is small."""
    a = onp.abs(x)
    if m == 2:
        r = onp.hypot(a, onp.sqrt(2.0))
        # 1/2 - |x| / (2 r), formed without the cancellation
        tail = 1.0 / (r * (r + a))
    else:
        tail = onp.arctan2(1.0, a) / onp.pi
    return onp.where(x < 0, tail, 1.0 - tail), onp.where(
        x < 0, 1.0 - tail, tail
    )


def _scale_quantile(m: int, p: Any, q: Any) -> Any:
    """``T_m^{-1}(p)`` for ``m = 1`` or ``2`` given ``p`` and ``q = 1 -
    p``, each used where it is the smaller."""
    if m == 2:
        return (p - q) / onp.sqrt(2.0 * p * q)
    return onp.where(
        p <= 0.5,
        -1.0 / onp.tan(onp.pi * onp.minimum(p, 0.5)),
        1.0 / onp.tan(onp.pi * onp.minimum(q, 0.5)),
    )


def _log_scale_pdf(m: int, x: Any) -> Any:
    """``log t_m(x)`` for ``m = 1`` or ``2``, overflow-free."""
    if m == 2:
        return -3.0 * onp.log(onp.hypot(x, onp.sqrt(2.0)))
    return -onp.log(onp.pi) - 2.0 * onp.log(onp.hypot(x, 1.0))


def _log_t_constant(nu: float) -> float:
    """The normalising constant of the t copula density, :math:`\\log
    \\frac{\\Gamma(\\nu/2 + 1)\\Gamma(\\nu/2)}{\\Gamma((\\nu + 1)/2)^2}
    = \\log\\frac{\\nu}{2} - 2 \\log \\frac{\\Gamma(\\nu/2 + 1/2)}
    {\\Gamma(\\nu/2)}`, which tends to 0 like :math:`1 / (2\\nu)`.

    The ratio is scipy's Pochhammer symbol; three ``gammaln`` of about
    ``nu log nu`` each cancelled to an error of 5e-7 at ``nu = 1.3e8``,
    which summed over the rows put the t copula 1.4e-4 above the
    Gaussian copula, its limit, in log-likelihood.
    """
    return float(onp.log(nu / 2.0) - 2.0 * onp.log(poch(nu / 2.0, 0.5)))


def _crossing(y: Any, rho: float) -> Any:
    """``y / rho``, where the conditional median of ``Y`` passes ``y``: no
    finite point (an end of the range) for ``rho = 0``, whose conditional
    median is 0 everywhere."""
    if rho == 0.0:
        return onp.where(y < 0, -onp.inf, onp.inf)
    return y / rho


class StudentTCopula(_AnyAxes):
    """Student-t copula: correlation ``rho in (-1, 1)`` and degrees of
    freedom ``nu > 0`` (symmetric tail dependence).

    The copula of the bivariate t distribution with correlation ``rho``
    and ``nu`` degrees of freedom, the parameterisation of R's
    ``copula::tCopula`` (``param = rho``, ``df = nu``) and of
    ``VineCopula`` family 2 (``par``, ``par2``). Unlike the Gaussian
    copula (its limit as ``nu`` grows) it has tail dependence, equal in
    both tails,

    .. math::
        \\lambda_L = \\lambda_U = 2\\, T_{\\nu + 1}\\left(-\\sqrt{
        \\frac{(\\nu + 1)(1 - \\rho)}{1 + \\rho}}\\right),

    so it is the elliptical copula for joint extremes: failures that come
    together early, or survivals that come together late. Its Kendall's
    tau is the Gaussian's, :math:`\\frac{2}{\\pi}\\arcsin\\rho`, whatever
    ``nu``. The fit starts ``rho`` from the data's Kendall's tau and
    ``nu`` from the best of 1, 2, 4, ..., 64.

    When the data show no more tail dependence than a Gaussian copula,
    the likelihood keeps increasing with ``nu`` (towards that limit) and
    has no finite maximum; the fit then warns and recommends the Gaussian
    copula. The criterion is that the Gaussian copula, with its own best
    ``rho`` and the same margins, is at least as likely (to the
    optimiser's tolerance, 1e-4) as the t copula the search reached.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import StudentT
    >>> margins = [
    ...     Weibull.from_params([10, 2]),
    ...     Weibull.from_params([20, 3]),
    ... ]
    >>> model = StudentT.from_params([0.7, 4.0], margins)
    >>> model
    Copula SurPyval Model
    =====================
    Copula    : StudentT
    Parameters: rho=0.7, nu=4
    Margins   : Weibull, Weibull
    Fitted by : given
    >>> round(model.kendall_tau(), 4)
    0.4936
    >>> [round(x, 4) for x in model.tail_dependence()]
    [0.3907, 0.3907]
    """

    name = "StudentT"
    bounds = ((-1, 1), (0, None))
    parameter_names = ["rho", "nu"]
    dependence_limits = {1: "rho tends to 1", -1: "rho tends to -1"}

    def neg_ll(self, params: Any, dims: list, weights: npt.NDArray) -> float:
        if float(params[1]) < _LEAST_NU:
            return onp.inf
        return _neg_ll_inside(self, params, dims, weights)

    def _run_off(self, params: Any) -> npt.NDArray:
        return onp.array([False, float(params[1]) > _NU_RUN_OFF])

    def _other_tops(
        self, theta: npt.NDArray, natural: Callable[..., float]
    ) -> list:
        """One likelier peak than ``theta``, from a look along ``nu`` at its
        ``rho`` and, where it ran off, at half of it (the likelihood can
        have a peak at a small ``nu`` with a weaker ``rho``, and rise again
        towards the Gaussian copula); empty where there is none. A search
        from the likeliest place is made where that is likelier than
        ``theta``, or where ``theta`` ran off and the place is on a peak of
        its own."""
        if len(self.bounds) != 2:
            return []

        def lost(phi: npt.NDArray) -> float:
            with onp.errstate(all="ignore"):
                at = onp.array([onp.tanh(phi[0]), onp.exp(phi[1])])
                found = natural(at) if abs(at[0]) < 1 else onp.inf
            return found if onp.isfinite(found) else onp.inf

        rho = float(onp.clip(theta[0], -0.99, 0.99))
        nus = onp.log([0.3, 0.8, 2.0, 5.0, 12.0, 40.0])
        ran = float(theta[1]) > _NU_RUN_OFF
        rows = onp.arctanh([rho, 0.5 * rho] if ran else [rho])
        values = onp.array(
            [[lost(onp.array([r, v])) for v in nus] for r in rows]
        )
        with onp.errstate(all="ignore"):
            here = natural(onp.asarray(theta, dtype=float))
        if not onp.isfinite(here):
            return []
        inner = values[:, 1:-1]
        peak = (inner < values[:, :-2]) & (inner < values[:, 2:])
        # (at half of a rho the likelihood can rise and fall with nu on the
        # side of the run-off itself: the rho has to be the better one too)
        peak = peak & (inner <= onp.min(inner, axis=0))
        tried = peak if ran else peak & (inner < here)
        if not tried.any():
            return []
        r, v = onp.unravel_index(
            int(onp.argmin(onp.where(tried, inner, onp.inf))), inner.shape
        )
        # (roughly first: most peaks beside a run-off are lower than it)
        found = minimize(
            lost,
            onp.array([rows[r], nus[v + 1]]),
            method="Nelder-Mead",
            options={"xatol": 0.05, "fatol": 1e-3},
        )
        if found.fun > here + 0.01:
            return []
        found = minimize(lost, found.x, method="Nelder-Mead")
        nu = float(onp.exp(found.x[1]))
        if nu > _NU_RUN_OFF or not found.fun < here - 1e-9 * max(1, abs(here)):
            return []
        return [onp.array([float(onp.tanh(found.x[0])), nu])]

    @staticmethod
    def _args(u: Any, v: Any, rho: Any, nu: Any) -> tuple:
        u, v = onp.broadcast_arrays(
            onp.asarray(u, dtype=float), onp.asarray(v, dtype=float)
        )
        return u, v, float(rho), min(float(nu), _GAUSSIAN_NU)

    @staticmethod
    def _quantile(nu: float, p: Any, q: Any) -> Any:
        """``T_nu^{-1}(p)`` given ``p`` and its complement ``q = 1 - p``,
        each used where it is the smaller (so that ``p`` near 1 keeps its
        accuracy)."""
        lower, upper = onp.minimum(p, 0.5), onp.minimum(q, 0.5)
        # (scipy's stdtrit at 0 is +inf)
        return onp.where(
            p <= 0.5,
            onp.where(lower == 0.0, -onp.inf, stdtrit(nu, lower)),
            onp.where(upper == 0.0, onp.inf, -stdtrit(nu, upper)),
        )

    @staticmethod
    def _h(y: Any, x: Any, rho: float, nu: float) -> Any:
        """The h-function in the t scale: :math:`P(Y \\le y \\mid X = x)
        = T_{\\nu+1}\\left((y - \\rho x) \\big/ \\sqrt{(\\nu + x^2)(1 -
        \\rho^2) / (\\nu + 1)}\\right)`, with ``y - rho x`` formed from
        ``y - s x`` and ``1 - |rho|`` (as the Gaussian's), and ``nu +
        x^2`` from ``hypot`` where ``x^2`` would overflow."""
        far = onp.abs(x) > 1e150
        near = onp.where(far, 0.0, x)
        scale = onp.sqrt((nu + near**2) * _one_minus_rho2(rho) / (nu + 1.0))
        if onp.any(far):
            factor = _one_minus_rho2(rho) / (nu + 1.0)
            far_scale = onp.hypot(x, onp.sqrt(nu)) * onp.sqrt(factor)
            scale = onp.where(far, far_scale, scale)
        s = _toward(rho)
        num = (y - s * x) + s * (1.0 - abs(rho)) * x
        return stdtr(nu + 1.0, num / scale)

    def _far_pdf(self, u: Any, v: Any, rho: float, nu: float) -> Any:
        """:meth:`pdf` where a t quantile's square overflows, from the
        vines' log density of the normal scores of ``u`` and ``v``."""
        from ._scores import log_pdf

        scores = _normal_score(u, 1.0 - u), _normal_score(v, 1.0 - v)
        with onp.errstate(under="ignore"):
            return onp.exp(log_pdf(self, *scores, [rho, nu]))

    def _h_where_far(
        self, h: Any, x: Any, y: Any, zx: Any, zy: Any, rho: float, nu: float
    ) -> Any:
        """The h-function ``h`` of the quantiles ``x`` and ``y``, with the
        points at which one of them is past ``_FAR_T`` (at a small ``nu``) from
        the vines' h-function of the normal scores ``zx()``, ``zy()``."""
        lost = onp.maximum(onp.abs(x), onp.abs(y)) > _FAR_T
        if not onp.any(lost):
            return h
        from ._scores import second_given_first

        zx, zy = onp.broadcast_arrays(zx(), zy())
        # (a probability of exactly 0 or 1 is the limit it was)
        lost = lost & onp.isfinite(zx) & onp.isfinite(zy)
        out = onp.array(h, dtype=float)
        out[lost] = ndtr(
            second_given_first(self, zx[lost], zy[lost], [rho, nu])
        )
        return out[()]

    def du(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        u, v, rho, nu = self._args(u, v, rho, nu)
        x = self._quantile(nu, u, 1.0 - u)
        y = self._quantile(nu, v, 1.0 - v)
        with onp.errstate(invalid="ignore"):
            h = self._h(y, x, rho, nu)
        return self._h_where_far(
            h,
            x,
            y,
            lambda: _normal_score(u, 1.0 - u),
            lambda: _normal_score(v, 1.0 - v),
            rho,
            nu,
        )

    def dv(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        return self.du(v, u, rho, nu)

    # The quadrants and h-function complements (#619), as the Gaussian's
    # (the t copula is radially symmetric, and -Y has correlation -rho
    # with X). The CDF is called with its smaller argument first, whose
    # integral (over (0, s) with s <= 1/2) is of a positive integrand and
    # keeps its relative accuracy however small the value is.
    exchangeable = True

    def _ordered_cdf(self, u: Any, v: Any, rho: float, nu: Any) -> Any:
        u, v = onp.broadcast_arrays(
            onp.asarray(u, dtype=float), onp.asarray(v, dtype=float)
        )
        return self.cdf(onp.minimum(u, v), onp.maximum(u, v), rho, nu)

    def _survival(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        return self._ordered_cdf(1.0 - u, 1.0 - v, float(rho), nu)

    def _below_above(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        return self._ordered_cdf(u, 1.0 - v, -float(rho), nu)

    def _du_upper(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        return self.du(1.0 - u, 1.0 - v, rho, nu)

    def pdf(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        """The density, the bivariate t density over the product of its
        margins' densities, in log space."""
        u, v, rho, nu = self._args(u, v, rho, nu)
        x = self._quantile(nu, u, 1.0 - u)
        y = self._quantile(nu, v, 1.0 - v)
        far = onp.maximum(onp.abs(x), onp.abs(y)) > _FAR_T
        if onp.any(far):
            out = onp.empty(x.shape)
            if not onp.all(far):
                out[~far] = self.pdf(u[~far], v[~far], rho, nu)
            out[far] = self._far_pdf(u[far], v[far], rho, nu)
            return out[()]
        one_m_r2 = _one_minus_rho2(rho)
        # x^2 + y^2 - 2 rho x y as (x - s y)^2 + 2 s (1 - |rho|) x y
        s = _toward(rho)
        quad = ((x - s * y) ** 2 + 2.0 * s * (1.0 - abs(rho)) * x * y) / (
            nu * one_m_r2
        )
        log_joint = (
            _log_t_constant(nu)
            - 0.5 * onp.log(one_m_r2)
            - (nu + 2.0) / 2.0 * onp.log1p(quad)
            + (nu + 1.0) / 2.0 * (onp.log1p(x**2 / nu) + onp.log1p(y**2 / nu))
        )
        return onp.exp(log_joint)

    def cdf(self, u: Any, v: Any, rho: Any, nu: Any) -> Any:
        """The copula, the bivariate t CDF at the margins' t quantiles.

        It is the integral of the h-function over the first margin,

        .. math::
            C(u, v) = \\int_0^u P(V \\le v \\mid U = s) \\, ds
            = v - \\int_u^1 P(V \\le v \\mid U = s) \\, ds

        (the shorter of the two is used), evaluated by tanh-sinh
        quadrature (105 nodes per piece), split where the integrand
        changes fastest -- where the conditional median of ``Y`` passes
        ``y``, at :math:`x^* = y / \\rho` -- so that a sharp step at
        strong dependence sits at the end of a piece, where the rule's
        nodes crowd. The rule also absorbs the algebraic singularities of
        the integrand at the ends (it approaches the tail-dependence
        limits as a power of ``s``).

        For ``nu >= 1`` the integral is taken over :math:`p = T_m(x)`,
        the CDF of the t distribution with :math:`m = 2` degrees of
        freedom (:math:`m = 1`, the Cauchy, below ``nu = 2``), whose
        quantile is in closed form:

        .. math::
            \\int_{-\\infty}^{x_u} P(Y \\le y \\mid X = x)\\,
            t_\\nu(x) \\, dx = \\int_0^{T_m(x_u)} P(Y \\le y \\mid
            X = x) \\frac{t_\\nu(x)}{t_m(x)} \\, dp,
            \\quad x = T_m^{-1}(p).

        The ratio of densities is smooth and tends to 0 or a constant in
        the tails, so the rule converges as fast as over ``s``, without a
        t quantile at every node: those were 70% of a censored fit
        (#550). Below ``nu = 1`` the t tail is heavier than the Cauchy's
        and the ratio is singular at the ends, so the integral is taken
        over ``s`` itself, with the quantiles.

        It agrees with the exact bivariate t CDF of Genz (2004; R's
        ``mvtnorm::pmvt(algorithm = TVPACK())``, integer ``nu`` only) to
        about 1e-11 (7e-11 at ``rho = 0.999``), and with mpmath's
        30-digit integration at non-integer ``nu`` to 1e-15. For ``u`` and
        ``v`` in ``[1e-4, 1 - 1e-4]``, against the integral over ``s``
        with a rule eight times as fine, it is at least as accurate as the
        integral over ``s`` with this rule: within 4e-12 of ``min(u, v)``
        for ``nu >= 4`` and ``|rho| <= 0.9`` (3e-11 over ``s``), and
        1e-7 at ``|rho| = 0.999`` (1e-6 over ``s``). scipy's
        ``multivariate_t.cdf`` is a randomised quasi-Monte Carlo
        integration: about 1e-4 off at its default tolerances and
        different on every call, which an optimiser cannot use;
        vinecopulib interpolates linearly between the integers either side
        of a non-integer ``nu`` (1.4e-4 off at ``nu = 2.5``).
        """
        u, v, rho, nu = self._args(u, v, rho, nu)
        shape = u.shape
        u, v = u.ravel(), v.ravel()
        y = self._quantile(nu, v, 1.0 - v)
        return self._cdf_to(u, v, y, rho, nu).reshape(shape)

    def _cdf_to(self, u: Any, v: Any, y: Any, rho: float, nu: float) -> Any:
        """:meth:`cdf` with the t quantile ``y`` of ``v`` given: far out,
        ``v`` rounds to 1 while ``y`` still matters, where the first margin
        is as far out."""
        # Above u = 1/2 the shorter integral is taken, over (u, 1):
        # C(u, v) = v - int_u^1 P(V <= v | U = s) ds.
        upper = u > 0.5
        if nu < 1.0:
            total = self._integral_over_s(u, y, upper, rho, nu, v)
        else:
            total = self._integral_over_scale(u, y, upper, rho, nu)
        total = onp.where(upper, v - total, total)
        return onp.clip(total, 0.0, onp.minimum(u, v))

    def _integral_over_s(
        self,
        u: Any,
        y: Any,
        upper: Any,
        rho: float,
        nu: float,
        v: Any = None,
    ) -> Any:
        """The integral of the h-function over ``s`` from 0 to ``u`` (over
        ``(u, 1)`` where ``upper``), with the t quantile at every node.
        ``v`` is the probability of ``y`` (by default worked out from it,
        which a ``y`` past ``_FAR_T`` does not give)."""
        v = stdtr(nu, y) if v is None else v
        a = onp.where(upper, u, 0.0)
        b = onp.where(upper, 1.0, u)
        # The split point, kept inside [a, b]: a piece of zero length
        # contributes nothing.
        split = onp.clip(stdtr(nu, _crossing(y, rho)), a, b)
        total = onp.zeros_like(u)
        ends = [a, split, b]
        if nu < _STEPPED_NU:
            # (the h-function is then nearly a step at each of these too:
            # where x changes sign, and where it passes y or -y in size)
            ends[1:2] = [onp.clip(p, a, b) for p in (split, 0.5, v, 1.0 - v)]
            ends = list(onp.sort(onp.stack(ends), axis=0))
        for lo, hi in zip(ends[:-1], ends[1:]):
            width = (hi - lo)[:, None]
            # node s and 1 - s, each accurate at its own end
            s = lo[:, None] + width * _TS_Z[None, :]
            s_c = (1.0 - hi)[:, None] + width * _TS_ZC[None, :]
            # Both kept off 0: a piece of zero width at s = 1 (a split
            # point rounded to 1) put x at infinity, and 0 * NaN in the
            # sum (#550).
            s = onp.clip(s, 1e-300, None)
            s_c = onp.clip(s_c, 1e-300, None)
            x = self._quantile(nu, s, s_c)
            with onp.errstate(invalid="ignore"):
                h = self._h(y[:, None], x, rho, nu)
            h = self._h_where_far(
                h,
                x,
                onp.broadcast_to(y[:, None], x.shape),
                functools.partial(_normal_score, s, s_c),
                lambda: _normal_score(v, 1.0 - v)[:, None],
                rho,
                nu,
            )
            total += onp.sum(width * _TS_W[None, :] * h, axis=1)
        return total

    def _integral_over_scale(
        self, u: Any, y: Any, upper: Any, rho: float, nu: float
    ) -> Any:
        """:meth:`_integral_over_s` over ``p = T_m(x)`` instead (see
        :meth:`cdf`): one t quantile per point rather than one per node."""
        m = 2 if nu >= 2.0 else 1
        x_u = self._quantile(nu, u, 1.0 - u)
        p_u, q_u = _scale_cdf(m, x_u)
        # The ends (and their complements) on the p scale
        a = onp.where(upper, p_u, 0.0)
        a_c = onp.where(upper, q_u, 1.0)
        b = onp.where(upper, 1.0, p_u)
        b_c = onp.where(upper, 0.0, q_u)
        # The split point, kept inside [a, b]
        p_s, q_s = _scale_cdf(m, _crossing(y, rho))
        below, above = p_s < a, p_s > b
        p_s = onp.where(below, a, onp.where(above, b, p_s))
        q_s = onp.where(below, a_c, onp.where(above, b_c, q_s))
        total = onp.zeros_like(u)
        for lo, hi, hi_c in ((a, p_s, q_s), (p_s, b, b_c)):
            width = (hi - lo)[:, None]
            # node p and 1 - p, each accurate at its own end
            p = onp.clip(lo[:, None] + width * _TS_Z[None, :], 1e-300, None)
            q = onp.clip(hi_c[:, None] + width * _TS_ZC[None, :], 1e-300, None)
            x = _scale_quantile(m, p, q)
            ratio = onp.exp(_log_t_pdf(nu, x) - _log_scale_pdf(m, x))
            h = self._h(y[:, None], x, rho, nu)
            total += onp.sum(width * _TS_W[None, :] * ratio * h, axis=1)
        return total

    def kendall_tau(  # type: ignore[override]
        self, rho: float, nu: float
    ) -> float:
        """Kendall's tau, :math:`\\frac{2}{\\pi}\\arcsin\\rho` (the same
        for every elliptical copula, so independent of ``nu``)."""
        return float(2.0 / onp.pi * onp.arcsin(float(rho)))

    def spearman_rho(  # type: ignore[override]
        self, rho: float, nu: float
    ) -> float:
        """Spearman's rho, :math:`12\\,E[UV] - 3`, which has no closed form
        for the t copula.

        :math:`E[UV] = \\int_0^1 u\\, E[V \\mid U = u] \\, du`, and given
        ``U = u`` (``X = x``) the second coordinate is ``Y = rho x +
        sigma(x) Z`` with ``Z`` a t variate with ``nu + 1`` degrees of
        freedom, so :math:`E[V \\mid U = u] = \\int_0^1 T_\\nu(\\rho x +
        \\sigma(x) T_{\\nu+1}^{-1}(q)) \\, dq`. Both integrals are taken by
        tanh-sinh quadrature; the result agrees with the integral of the
        copula's CDF to about 1e-10.
        """
        rho = float(rho)
        nu = float(nu)
        x = self._quantile(nu, _TS_Z, _TS_ZC)[:, None]
        sigma = onp.sqrt((nu + x**2) * _one_minus_rho2(rho) / (nu + 1.0))
        # The q-integral is split where the argument of T_nu crosses 0:
        # far in the tails (x large) the integrand steps there from 0 to 1.
        cut = stdtr(nu + 1.0, -rho * x / sigma)
        cond_mean = onp.zeros(len(_TS_Z))
        for lo, hi in ((onp.zeros_like(cut), cut), (cut, onp.ones_like(cut))):
            width = hi - lo
            q = lo + width * _TS_Z[None, :]
            q_c = (1.0 - hi) + width * _TS_ZC[None, :]
            z = self._quantile(nu + 1.0, onp.clip(q, 1e-300, None), q_c)
            cond_mean += width[:, 0] * (stdtr(nu, rho * x + sigma * z) @ _TS_W)
        return float(12.0 * onp.sum(_TS_W * _TS_Z * cond_mean) - 3.0)

    def tail_dependence(  # type: ignore[override]
        self, rho: float, nu: float
    ) -> tuple:
        rho = float(rho)
        lam = 2.0 * stdtr(
            nu + 1.0, -onp.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho))
        )
        return (float(lam), float(lam))

    def sample_uv(
        self,
        size: int,
        params: Any,
        random_state: "int | None" = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Draw ``(u, v)`` pairs by conditional inversion in closed form:
        given ``u`` (``x``) and a uniform ``w``,
        :math:`v = T_\\nu(\\rho x + \\sigma(x) T_{\\nu+1}^{-1}(w))`."""
        rho = float(params[0])
        nu = float(params[1])
        rng = as_generator(random_state)
        u = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        w = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        x = self._quantile(nu, u, 1.0 - u)
        z = self._quantile(nu + 1.0, w, 1.0 - w)
        sigma = onp.sqrt((nu + x**2) * _one_minus_rho2(rho) / (nu + 1.0))
        y = rho * x + sigma * z
        # T_nu(y), formed from the smaller tail for accuracy near 1
        v = onp.where(y <= 0, stdtr(nu, y), 1.0 - stdtr(nu, -y))
        return u, onp.clip(v, _U_CLIP, 1 - _U_CLIP)

    def _bounds_transforms(self) -> tuple:
        # tanh for rho (as the Gaussian's) and log for nu.
        def to_unbounded(params: npt.NDArray) -> npt.NDArray:
            params = onp.asarray(params, dtype=float)
            return onp.array(
                [
                    onp.arctanh(params[0]),
                    onp.log(params[1]),
                ]
            )

        def to_bounded(phi: npt.NDArray) -> npt.NDArray:
            phi = onp.asarray(phi, dtype=float)
            return onp.array([onp.tanh(phi[0]), onp.exp(phi[1])])

        return to_unbounded, to_bounded

    # The degrees of freedom the starting search compares
    _NU_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

    def _init_theta(self, dims: list) -> npt.NDArray:
        rho = float(onp.sin(onp.pi / 2.0 * self._emp_tau(dims)))
        rho = float(onp.clip(rho, -0.99, 0.99))
        weights = onp.ones(len(dims[0]["c"]))
        nll = [self.neg_ll([rho, nu], dims, weights) for nu in self._NU_GRID]
        return onp.asarray([rho, self._NU_GRID[int(onp.nanargmin(nll))]])

    def _warn_if_no_maximum(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> bool:
        """Warn when the Gaussian copula, the limit ``nu -> inf``, is at
        least as likely as the t copula the search reached (see the class
        docstring), or when ``rho`` ran to +-1 (as for the Gaussian
        copula; one warning). Returns whether it warned."""
        if _warn_if_rho_at_bound(self, margin_models, data, theta):
            return True
        dims = [
            self._prepare_dim(margin_models[d], *data.dimension(d))
            for d in range(data.D)
        ]
        nll_t = self.neg_ll(theta, dims, data.n)
        rho = Gaussian._fit_theta(margin_models, data, init=theta[:1])
        nll_gauss = Gaussian.neg_ll(rho, dims, data.n)
        if not nll_gauss <= nll_t + 1e-4:
            return False
        warn_no_maximum(
            "nu grows without bound: the data show no more tail "
            "dependence than the Gaussian copula, the limit of the t "
            f"copula as nu grows (log-likelihood {-nll_gauss:.6g} with "
            f"rho = {float(rho[0]):.4g}, against {-nll_t:.6g} for the t "
            "copula reached)",
            f"The reported nu = {theta[1]:.4g} and the tail dependence "
            "derived from it are meaningless",
            "fit the Gaussian copula instead",
        )
        return True


Gaussian = GaussianCopula()
StudentT = StudentTCopula()
