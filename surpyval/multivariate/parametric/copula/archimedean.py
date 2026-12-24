"""Archimedean copula families: Independence, Clayton, Gumbel, Frank, Joe
and Ali-Mikhail-Haq (AMH).

All six have a closed-form CDF, and each supplies closed forms for its
partial derivatives (``du``, ``dv``) and density (``pdf``); Clayton, Gumbel,
Frank and Joe evaluate everything in log space so that strong dependence
neither overflows nor cancels. Each family converts an empirical Kendall's
tau into a starting parameter for the optimiser.

The families here are of two series; the Clayton, Gumbel, Frank and Joe
take more as the exchangeable copulas of ``archimedean_nd.py``.
"""

from __future__ import annotations

import math
from typing import Any

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval.multivariate.parametric.copula.copula import _U_CLIP, Copula
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option


class IndependenceCopula(Copula):
    """The independence copula ``C(u, v) = u v`` (no parameter).

    Fitting it fits the two margins separately; the joint survival is then
    the product of theirs. It is the baseline a dependent copula is
    compared against.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Independence
    >>> rng = np.random.default_rng(0)
    >>> x1 = 10 * rng.weibull(2, 100)
    >>> x2 = 20 * rng.weibull(3, 100)
    >>> model = Independence.fit([x1, x2], margins=[Weibull, Weibull])
    >>> [m.params.round(3) for m in model.margins]
    [array([10.763,  1.91 ]), array([20.847,  3.463])]
    >>> model.kendall_tau()
    0.0
    >>> model.sf([[5, 15]]).round(4)
    array([0.5762])
    """

    name = "Independence"
    bounds = ()
    parameter_names: list[str] = []

    def cdf(self, u: Any, v: Any, *params: Any) -> Any:
        return u * v

    def du(self, u: Any, v: Any, *params: Any) -> Any:
        return np.asarray(v) * np.ones_like(np.asarray(u))

    def dv(self, u: Any, v: Any, *params: Any) -> Any:
        return np.asarray(u) * np.ones_like(np.asarray(v))

    def pdf(self, u: Any, v: Any, *params: Any) -> Any:
        return np.ones_like(np.asarray(u) * np.asarray(v))

    exchangeable = True

    def _survival(self, u: Any, v: Any, *params: Any) -> Any:
        return (1.0 - u) * (1.0 - v)

    def _below_above(self, u: Any, v: Any, *params: Any) -> Any:
        return u * (1.0 - v)

    def _du_upper(self, u: Any, v: Any, *params: Any) -> Any:
        return (1.0 - onp.asarray(v)) * onp.ones_like(onp.asarray(u))

    def kendall_tau(self, *params: float) -> float:
        return 0.0

    def spearman_rho(self, *params: float) -> float:
        return 0.0

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        margins: Any = None,
        how: str = "IFM",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        rotation: int = 0,
    ) -> Any:
        """
        Fit the margins only (the independence copula has no parameter);
        arguments as for :meth:`Copula.fit`, with ``how`` checked and
        otherwise ignored (``init``, if given, must be empty; the copula is
        not rotated).
        """
        check_option("how", how, ("IFM", "MLE"))
        # No parameter to estimate; only the margins are fitted.
        return super().fit(
            x,
            c=c,
            n=n,
            t=t,
            margins=margins,
            how="IFM",
            xl=xl,
            xr=xr,
            init=init,
            rotation=rotation,
        )

    def _fit_theta(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> npt.NDArray:
        return onp.asarray([], dtype=float)

    def _fit_joint(
        self,
        margins: Any,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple:
        return onp.asarray([], dtype=float), margin_models


def _clayton_theta(theta: Any) -> Any:
    """A Clayton's ``theta``, with 0 -- its independence copula, the limit
    of its formulas, which divide by ``theta`` -- as 1e-300: the limit to
    the last digit. (The smallest doubles too, whose reciprocal
    overflows.) Any other value is returned as it is."""
    small = abs(theta) < 1e-300
    return np.where(small, 1e-300, theta) if onp.any(small) else theta


class _AnySeries(Copula):
    """``fit`` and ``from_params`` of an Archimedean family that takes two
    or more series: two as the bivariate family, more as the exchangeable
    copula of ``archimedean_nd.py``."""

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        margins: Any = None,
        how: str = "IFM",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        rotation: int = 0,
    ) -> Any:
        """Fit the copula and its margins to data of two or more series.

        With two series this is the bivariate fit (see
        :meth:`Copula.fit <surpyval.multivariate.Copula.fit>`, whose
        arguments these are). With three to ten, the copula is the
        family's exchangeable one, :math:`C(u) = \\psi(\\sum_j
        \\psi^{-1}(u_j))`: one ``theta``, the same for every pair of
        series, and any number of the series of a row may be censored or
        truncated.

        Parameters
        ----------
        x, c, n, t, xl, xr
            Multivariate survival data, or a ``MultivariateSurpyvalData``
            as ``x``, with ``D`` axes, two to ten.
        margins : sequence of length D
            A distribution to fit, or a fitted model, per series.
        how : {"IFM", "MLE"}
            The margins first and then the copula (the default), or all
            the parameters jointly.
        init : array like, optional
            The starting value ``[theta]``.
        rotation : {0, 90, 180, 270}, optional
            The rotation of a copula of two series (Clayton, Gumbel and
            Joe; see :meth:`Copula.fit
            <surpyval.multivariate.Copula.fit>`). Refused for more.

        Returns
        -------
        CopulaModel
            For more than two series, one whose points are ``(x_1, ...,
            x_D)`` rows, with ``conditional_cdf(x, of, given)`` and
            matrices of the dependence measures.

        Examples
        --------
        Three components that share an environment, the third lost to
        follow-up at 40:

        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> c = (X > [np.inf, np.inf, 40.0]).astype(int)
        >>> X = np.minimum(X, [np.inf, np.inf, 40.0])
        >>> model = Clayton.fit(X, c=c, margins=[Weibull] * 3)
        >>> model.params.round(2)
        array([1.72])
        >>> model.kendall_tau_cb().round(2)
        array([0.43, 0.5 ])
        """
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        if isinstance(x, MultivariateSurpyvalData):
            axes = x.D
        else:
            axes = MultivariateSurpyvalData._as_2d(x).shape[1]
        family: Any = self
        fit: Any = Copula.fit
        if axes > 2:
            from .archimedean_nd import for_axes

            family = for_axes(self.name, axes)
            fit = type(family).fit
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
    def from_params(self, params: Any, margins: Any, rotation: int = 0) -> Any:
        """The model of a known parameter and margins, without fitting.

        Parameters
        ----------
        params : array like
            ``[theta]``, strictly inside the family's ``bounds`` (the
            independence copula of the Gumbel and Joe, ``theta = 1``, is
            allowed too). For more than two margins a Frank's is above 0.
        margins : sequence of fitted models
            One per series, two to ten, each with ``ff`` and ``df``.
        rotation : {0, 90, 180, 270}, optional
            The rotation of a copula of two series, as for :meth:`fit`.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Gumbel
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> model = Gumbel.from_params([2.0], margins)
        >>> model.sf([[5, 10, 15], [10, 20, 30]]).round(4)
        array([0.6183, 0.22  ])
        """
        if isinstance(margins, (list, tuple)) and len(margins) > 2:
            from .archimedean_nd import for_axes

            return for_axes(self.name, len(margins)).from_params(
                params, margins, rotation=rotation
            )
        return Copula.from_params(self, params, margins, rotation=rotation)


class ClaytonCopula(_AnySeries):
    """Clayton copula (lower-tail dependence), ``theta > 0``."""

    name = "Clayton"
    bounds = ((0, None),)
    parameter_names = ["theta"]
    independence_at = {"theta": 0.0}
    rotatable = True
    dependence_limits = {1: "theta grows without bound"}

    # Everything is computed through ``log(base)``, ``base = u ** -theta +
    # v ** -theta - 1``. For moderate exponents ``base - 1 =
    # expm1(-theta log u) + expm1(-theta log v)``: the direct form rounds
    # to exactly 1 once theta is below ~1e-16, so C became 1 and the
    # density 1 / (u v), a spurious likelihood maximum that negatively
    # dependent data ran the fit into; in log form every expression tends
    # to the independence copula. For large exponents (theta >= 31 at
    # u = 1e-10) expm1 overflowed and C collapsed to 0, so there the
    # largest exponent m is factored out: ``log(base) = m + log(e^(x - m)
    # + e^(y - m) - e^-m)``, a sum of at least 1 - e^-m.
    _LOG_BASE_SPLIT = 30.0

    @classmethod
    def _log_base(cls, u: Any, v: Any, theta: Any) -> Any:
        x = -theta * np.log(u)
        y = -theta * np.log(v)
        m = np.maximum(x, y)
        cap = cls._LOG_BASE_SPLIT
        # Each branch is evaluated everywhere; the exponents are capped in
        # the moderate one so it never overflows where it is not used.
        moderate = np.log1p(
            np.expm1(np.minimum(x, cap)) + np.expm1(np.minimum(y, cap))
        )
        large = m + np.log(np.exp(x - m) + np.exp(y - m) - np.exp(-m))
        return np.where(m > cap, large, moderate)

    def cdf(self, u: Any, v: Any, theta: Any) -> Any:
        theta = _clayton_theta(theta)
        return np.exp(-self._log_base(u, v, theta) / theta)

    def du(self, u: Any, v: Any, theta: Any) -> Any:
        theta = _clayton_theta(theta)
        return np.exp(
            (-theta - 1.0) * np.log(u)
            + (-1.0 / theta - 1.0) * self._log_base(u, v, theta)
        )

    def dv(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(v, u, theta)

    # The quadrants (#619). With w = u^theta (v^-theta - 1), C(u, v) =
    # u (1 + w)^(-1/theta) and dC/du = (1 + w)^(-1 - 1/theta), so P(U <=
    # u, V > v) = -u expm1(-log1p(w) / theta) and P(V > v | U = u) =
    # -expm1(-(1 + 1/theta) log1p(w)), with log w formed in logs: exact
    # however small they are (the 90- and 270-degree rotations' upper
    # quadrant and h-function complement). The upper quadrant is the sum
    # of two such non-negative terms (see ``_survival``).
    exchangeable = True

    @staticmethod
    def _log1p_w(u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, _clayton_theta(theta))
        # (a missing u or v gives NaN, without numpy's warning about it)
        with onp.errstate(divide="ignore", invalid="ignore"):
            log_w = theta * onp.log(u) + _logexpm1(-theta * onp.log(v))
            return onp.logaddexp(0.0, log_w), u, theta

    def _below_above(self, u: Any, v: Any, theta: Any) -> Any:
        log1p_w, u, theta = self._log1p_w(u, v, theta)
        return -u * onp.expm1(-log1p_w / theta)

    def _du_upper(self, u: Any, v: Any, theta: Any) -> Any:
        log1p_w, _, theta = self._log1p_w(u, v, theta)
        return -onp.expm1(-(1.0 + 1.0 / theta) * log1p_w)

    def _survival(self, u: Any, v: Any, theta: Any) -> Any:
        """:math:`P(U > u, V > v) = v ((1 - m_u m_v)^{-1/\\theta} - 1) +
        (1 - u) P(V > v \\mid U \\le u)`, with :math:`m_u = 1 -
        u^\\theta`: two non-negative terms, each exact (``1 - m_u m_v =
        u^theta + v^theta m_u`` in logs where it is small). The Clayton
        copula has no upper tail dependence, so near (1, 1) the upper
        quadrant is about :math:`(1 + \\theta)(1 - u)(1 - v)`, where ``1 -
        u - v + C`` cancelled to nothing."""
        log1p_w, u, theta = self._log1p_w(u, v, theta)
        v = onp.broadcast_to(onp.asarray(v, dtype=float), u.shape)
        with onp.errstate(divide="ignore", invalid="ignore"):
            log_u, log_v = onp.log(u), onp.log(v)
            m_u = -onp.expm1(theta * log_u)
            mm = m_u * -onp.expm1(theta * log_v)
            log_1m_mm = onp.where(
                mm < 0.5,
                onp.log1p(-onp.minimum(mm, 0.5)),
                onp.logaddexp(theta * log_u, theta * log_v + onp.log(m_u)),
            )
        return v * onp.expm1(-log_1m_mm / theta) - (1.0 - u) * onp.expm1(
            -log1p_w / theta
        )

    def pdf(self, u: Any, v: Any, theta: Any) -> Any:
        theta = _clayton_theta(theta)
        return np.exp(
            np.log1p(theta)
            + (-theta - 1.0) * (np.log(u) + np.log(v))
            + (-1.0 / theta - 2.0) * self._log_base(u, v, theta)
        )

    def kendall_tau(self, theta: float) -> float:  # type: ignore[override]
        return theta / (theta + 2.0)

    def tail_dependence(self, theta: float) -> tuple:  # type: ignore[override]
        return (float(2.0 ** (-1.0 / _clayton_theta(theta))), 0.0)

    def _init_theta(self, dims: list) -> npt.NDArray:
        tau = onp.clip(self._emp_tau(dims), 1e-3, 0.95)
        return onp.asarray([max(2.0 * tau / (1.0 - tau), 1e-2)])


class GumbelCopula(_AnySeries):
    """Gumbel-Hougaard copula (upper-tail dependence), ``theta >= 1``."""

    name = "Gumbel"
    bounds = ((1, None),)
    parameter_names = ["theta"]
    independence_at = {"theta": 1.0}
    rotatable = True
    closed_bounds = ("theta",)
    dependence_limits = {1: "theta grows without bound"}

    # With x = -log u, y = -log v and A = (x^theta + y^theta)^(1/theta),
    # C = exp(-A). Every primitive is formed from log x, log y and log A
    # (a log-sum-exp), never from x^theta itself: near the upper corner
    # x^theta underflowed to 0 (theta >= 20 at u = 1 - 1e-10, theta = 100
    # already at u = 0.98) and the autograd derivatives of the old
    # ``exp(-(x^theta + y^theta)^(1/theta))`` became 0 ** negative, an
    # infinite or NaN density and h-function.
    @staticmethod
    def _logs(u: Any, v: Any, theta: Any) -> tuple:
        log_x = np.log(-np.log(u))
        log_y = np.log(-np.log(v))
        # (a missing u or v gives NaN, without numpy's warning about it)
        with onp.errstate(invalid="ignore"):
            log_a = np.logaddexp(theta * log_x, theta * log_y) / theta
        return log_x, log_y, log_a

    def cdf(self, u: Any, v: Any, theta: Any) -> Any:
        return np.exp(-np.exp(self._logs(u, v, theta)[2]))

    def du(self, u: Any, v: Any, theta: Any) -> Any:
        # dC/du = C A^(1 - theta) x^(theta - 1) / u
        log_x, _, log_a = self._logs(u, v, theta)
        return np.exp(
            -np.exp(log_a)
            + (1.0 - theta) * log_a
            + (theta - 1.0) * log_x
            - np.log(u)
        )

    def dv(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(v, u, theta)

    # The quadrants (#619). With L = log(A / x) = log1p((y / x)^theta) /
    # theta, A - x = x expm1(L), so P(U <= u, V > v) = u (1 - e^-(A - x))
    # and P(V > v | U = u) = 1 - e^(-(A - x) + (1 - theta) L), and
    # P(U > u, V > v) = v expm1(x + y - A) + (1 - u)(1 - e^-(A - x)), a
    # sum of two non-negative terms, with x + y - A from
    # ``_minkowski_gap``: each exact however small it is.
    exchangeable = True

    def _excess(self, u: Any, v: Any, theta: Any) -> tuple:
        """``(A - x, L, u, theta)``, as above."""
        u, v, theta = _frank_args(u, v, theta)
        with onp.errstate(divide="ignore", invalid="ignore"):
            log_x, log_y, _ = self._logs(u, v, theta)
            L = onp.logaddexp(0.0, theta * (log_y - log_x)) / theta
            return -onp.log(u) * onp.expm1(L), L, u, theta

    def _below_above(self, u: Any, v: Any, theta: Any) -> Any:
        excess, _, u, _ = self._excess(u, v, theta)
        return -u * onp.expm1(-excess)

    def _du_upper(self, u: Any, v: Any, theta: Any) -> Any:
        excess, L, _, theta = self._excess(u, v, theta)
        return -onp.expm1(-excess + (1.0 - theta) * L)

    def _survival(self, u: Any, v: Any, theta: Any) -> Any:
        excess, _, u, theta = self._excess(u, v, theta)
        with onp.errstate(divide="ignore", invalid="ignore"):
            x, y = -onp.log(u), -onp.log(v)
            hi, lo = onp.maximum(x, y), onp.minimum(x, y)
            gap = hi * _minkowski_gap(lo / hi, theta)
        return v * onp.expm1(gap) - (1.0 - u) * onp.expm1(-excess)

    def pdf(self, u: Any, v: Any, theta: Any) -> Any:
        # c = C (x y)^(theta - 1) A^(1 - 2 theta) (A + theta - 1) / (u v)
        log_x, log_y, log_a = self._logs(u, v, theta)
        a = np.exp(log_a)
        return np.exp(
            -a
            + (theta - 1.0) * (log_x + log_y)
            + (1.0 - 2.0 * theta) * log_a
            + np.log(a + theta - 1.0)
            - np.log(u)
            - np.log(v)
        )

    def kendall_tau(self, theta: float) -> float:  # type: ignore[override]
        return 1.0 - 1.0 / theta

    def tail_dependence(self, theta: float) -> tuple:  # type: ignore[override]
        return (0.0, float(2.0 - 2.0 ** (1.0 / theta)))

    def _init_theta(self, dims: list) -> npt.NDArray:
        tau = onp.clip(self._emp_tau(dims), 1e-3, 0.95)
        return onp.asarray([max(1.0 / (1.0 - tau), 1.0 + 1e-2)])


class FrankCopula(_AnySeries):
    """Frank copula (symmetric, no tail dependence), ``theta != 0``.

    Every primitive is evaluated in log space from terms of
    :math:`C(u, v) = -\\frac{1}{\\theta} \\log\\left(1 +
    \\frac{(e^{-\\theta u} - 1)(e^{-\\theta v} - 1)}{e^{-\\theta} - 1}
    \\right)` that are sums of non-negative numbers, so they stay accurate
    for any :math:`\\theta`. The textbook form overflowed once
    :math:`e^{-\\theta}` rounded against 1 (:math:`\\theta \\gtrsim 37`,
    Kendall's tau 0.9): the CDF and density became infinite near the upper
    corner, the likelihood ``+inf`` and the sampler's second margin far
    from uniform. ``theta = 0`` is the independence copula.
    """

    name = "Frank"
    bounds = ((None, None),)
    parameter_names = ["theta"]
    dependence_limits = {
        1: "theta grows without bound",
        -1: "theta falls without bound",
    }

    def cdf(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        if onp.all(theta == 0.0):
            return u * v
        with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if onp.all(theta > 0):
                # log(1 + A) with A = g(u) g(v) / g(1) in (-1, 0],
                # g(t) = expm1(-theta t). Near the lower corner A is small
                # and log1p(A) keeps the relative accuracy of the (tiny) C;
                # elsewhere 1 + A = S / (1 - e^-theta) with S the positive
                # sum of ``_frank_log_s``, which neither cancels nor
                # overflows.
                log_a = (
                    _log1mexp(theta * u)
                    + _log1mexp(theta * v)
                    - _log1mexp(theta)
                )
                small = log_a < onp.log(0.5)
                via_a = onp.log1p(-onp.exp(onp.minimum(log_a, 0.0)))
                via_s = _frank_log_s(u, v, theta) - _log1mexp(theta)
                log1p_a = onp.where(small, via_a, via_s)
            else:
                # theta < 0: A = expm1(eta u) expm1(eta v) / expm1(eta) > 0
                # (eta = -theta), so log(1 + A) = softplus(log A).
                eta = -theta
                log_a = _logexpm1(eta * u) + _logexpm1(eta * v)
                log1p_a = onp.logaddexp(0.0, log_a - _logexpm1(eta))
        return -log1p_a / theta

    def du(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        if onp.all(theta == 0.0):
            return v * onp.ones_like(u)
        with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return onp.exp(_frank_log_du(u, v, theta))

    def dv(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(v, u, theta)

    # The quadrants and h-function complements (#619), exact: the copula
    # is radially symmetric, so the upper quadrant at (u, v) is C(1 - u,
    # 1 - v), and its 90-degree rotation is the copula with -theta, so
    # P(U <= u, V > v) = C_{-theta}(u, 1 - v).
    exchangeable = True

    def _survival(self, u: Any, v: Any, theta: Any) -> Any:
        return self.cdf(1.0 - u, 1.0 - v, theta)

    def _below_above(self, u: Any, v: Any, theta: Any) -> Any:
        return self.cdf(u, 1.0 - v, -_frank_theta(theta))

    def _du_upper(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(1.0 - u, 1.0 - v, theta)

    def pdf(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        if onp.all(theta == 0.0):
            return onp.ones_like(u)
        with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if onp.all(theta > 0):
                # c = theta (1 - e^-theta) e^{-theta (u + v)} / S^2
                log_c = (
                    onp.log(theta)
                    + _log1mexp(theta)
                    - theta * (u + v)
                    - 2.0 * _frank_log_s(u, v, theta)
                )
            else:
                # c = eta expm1(eta) e^{eta (u + v)} / T^2 with
                # T = expm1(eta) + expm1(eta u) expm1(eta v)
                eta = -theta
                log_c = (
                    onp.log(eta)
                    + _logexpm1(eta)
                    + eta * (u + v)
                    - 2.0 * _frank_log_t(u, v, eta)
                )
        return onp.exp(log_c)

    def sample_uv(
        self,
        size: Any,
        params: Any,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Draw ``(u, v)`` pairs, inverting the h-function in closed form:
        given ``u`` and a uniform ``w``,

        .. math::
            v = -\\frac{1}{\\theta} \\log
            \\frac{w e^{-\\theta} + (1 - w) e^{-\\theta u}}
                  {w + (1 - w) e^{-\\theta u}},

        with both sums formed in log space (exact for any ``theta``)."""
        theta = _frank_theta(params[0])
        rng = as_generator(random_state)
        u = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        w = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        if theta == 0.0:
            return u, w
        log_w, log_1mw = onp.log(w), onp.log1p(-w)
        num = onp.logaddexp(log_w - theta, log_1mw - theta * u)
        den = onp.logaddexp(log_w, log_1mw - theta * u)
        v = onp.clip(-(num - den) / theta, _U_CLIP, 1 - _U_CLIP)
        return u, v

    # Near theta = 0 the closed forms subtract nearly equal numbers (the
    # relative error reached 2% at theta = 1e-6), so their Taylor series
    # are used there; the next terms are below 1e-13 relative.
    _SERIES_THETA = 0.05

    def kendall_tau(self, theta: float) -> float:  # type: ignore[override]
        if abs(theta) < self._SERIES_THETA:
            return theta / 9 - theta**3 / 900 + theta**5 / 52920
        return 1.0 - 4.0 / theta * (1.0 - _debye(1, theta))

    def spearman_rho(self, theta: float) -> float:  # type: ignore[override]
        """Spearman's rho in closed form,
        :math:`1 - \\frac{12}{\\theta}(D_1(\\theta) - D_2(\\theta))` with
        :math:`D_k` the Debye functions."""
        if abs(theta) < self._SERIES_THETA:
            return theta / 6 - theta**3 / 450 + theta**5 / 23520
        return 1.0 - 12.0 / theta * (_debye(1, theta) - _debye(2, theta))

    def _init_theta(self, dims: list) -> npt.NDArray:
        tau = onp.clip(self._emp_tau(dims), -0.95, 0.95)
        if abs(tau) < 1e-3:
            return onp.asarray([1e-2])

        def gap(theta: float) -> float:
            return self.kendall_tau(theta) - tau

        # A Kendall's tau of +-0.95 needs |theta| of about 76; the bracket
        # of +-50 this used missed every tau above 0.92.
        try:
            theta = brentq(gap, -200, 200)
        except ValueError:
            theta = 2.0 if tau > 0 else -2.0
        if abs(theta) < 1e-2:
            theta = 1e-2 if tau >= 0 else -1e-2
        return onp.asarray([theta])


class JoeCopula(_AnySeries):
    """Joe copula (upper-tail dependence), ``theta >= 1``.

    .. math::
        C(u, v) = 1 - \\left(\\bar u^\\theta + \\bar v^\\theta - \\bar
        u^\\theta \\bar v^\\theta\\right)^{1/\\theta},
        \\qquad \\bar u = 1 - u,

    the parameterisation of R's ``copula::joeCopula`` and of
    ``VineCopula`` (family 6). ``theta = 1`` is the independence copula,
    and the dependence grows with ``theta`` towards the comonotone copula.
    Like the Gumbel it has upper-tail dependence only,
    :math:`\\lambda_U = 2 - 2^{1/\\theta}`, but for a given Kendall's tau
    a stronger one: at tau = 0.5 the Joe has :math:`\\lambda_U = 0.71`
    (``theta = 2.86``), the Gumbel 0.59.

    With :math:`a = 1 - \\bar u^\\theta` and :math:`b = 1 - \\bar
    v^\\theta`, the bracket is :math:`A = 1 - a b`, and every primitive is
    formed from ``log A``: as ``log1p(-a b)`` near the lower corner (where
    ``a b`` is small and ``C`` is tiny), as a log-sum-exp of :math:`\\bar
    u^\\theta` and :math:`\\bar v^\\theta a` near the upper one.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Joe
    >>> margins = [
    ...     Weibull.from_params([10, 2]),
    ...     Weibull.from_params([20, 3]),
    ... ]
    >>> model = Joe.from_params([2.0], margins)
    >>> round(model.kendall_tau(), 4)
    0.3551
    >>> [round(x, 4) for x in model.tail_dependence()]
    [0.0, 0.5858]
    """

    name = "Joe"
    bounds = ((1, None),)
    parameter_names = ["theta"]
    independence_at = {"theta": 1.0}
    rotatable = True
    closed_bounds = ("theta",)
    dependence_limits = {1: "theta grows without bound"}

    @staticmethod
    def _parts(u: Any, v: Any, theta: Any) -> tuple:
        """``(log ubar, log vbar, log b, a b, log A)`` (see the class
        docstring)."""
        log_ubar, log_vbar = onp.log1p(-u), onp.log1p(-v)
        a = -onp.expm1(theta * log_ubar)
        b = -onp.expm1(theta * log_vbar)
        ab = a * b
        # (a missing u or v gives NaN, without numpy's warning about it)
        with onp.errstate(divide="ignore", invalid="ignore"):
            near_upper = onp.logaddexp(
                theta * log_ubar, theta * log_vbar + onp.log(a)
            )
        # (the branch not taken is kept finite: ab may round to 1)
        log_A = onp.where(
            ab < 0.5, onp.log1p(-onp.minimum(ab, 0.5)), near_upper
        )
        return log_ubar, log_vbar, onp.log(b), ab, log_A

    def cdf(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        return -onp.expm1(self._parts(u, v, theta)[4] / theta)

    def du(self, u: Any, v: Any, theta: Any) -> Any:
        # dC/du = ubar^(theta - 1) b A^(1/theta - 1)
        u, v, theta = _frank_args(u, v, theta)
        log_ubar, _, log_b, _, log_A = self._parts(u, v, theta)
        return onp.exp(
            (theta - 1.0) * log_ubar + log_b + (1.0 / theta - 1.0) * log_A
        )

    def dv(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(v, u, theta)

    # The quadrants (#619). With A = ubar^theta e^L, L = log1p(a (vbar /
    # ubar)^theta), a = 1 - ubar^theta: P(U <= u, V > v) = ubar expm1(L /
    # theta) and dC/du = b e^((1/theta - 1) L), so P(V > v | U = u) =
    # -expm1(log b + (1/theta - 1) L): sums of terms of one sign, exact
    # however small they are.
    exchangeable = True

    @staticmethod
    def _excess(u: Any, v: Any, theta: Any) -> tuple:
        """``(L, log ubar, log vbar, theta)``, as above."""
        u, v, theta = _frank_args(u, v, theta)
        log_ubar, log_vbar = onp.log1p(-u), onp.log1p(-v)
        with onp.errstate(divide="ignore", invalid="ignore"):
            log_a = onp.log(-onp.expm1(theta * log_ubar))
            L = onp.logaddexp(0.0, log_a + theta * (log_vbar - log_ubar))
        return L, log_ubar, log_vbar, theta

    def _below_above(self, u: Any, v: Any, theta: Any) -> Any:
        L, log_ubar, _, theta = self._excess(u, v, theta)
        return onp.exp(log_ubar) * onp.expm1(L / theta)

    def _du_upper(self, u: Any, v: Any, theta: Any) -> Any:
        L, _, log_vbar, theta = self._excess(u, v, theta)
        log_b = _log_one_minus_exp(theta * log_vbar)
        return -onp.expm1(log_b + (1.0 / theta - 1.0) * L)

    def _survival(self, u: Any, v: Any, theta: Any) -> Any:
        """With ``h`` the larger of ``1 - u`` and ``1 - v``, ``l`` the
        smaller and ``t = l / h``: ``P(U > u, V > v) = h (G + (1 + t^theta
        a)^(1/theta) expm1(log1p(l^theta / (1 + t^theta a)) / theta))``,
        ``a = 1 - h^theta`` and ``G`` the :func:`_minkowski_gap` of ``t``:
        two non-negative terms, exact near (1, 1) at any ``theta``."""
        u, v, theta = _frank_args(u, v, theta)
        ubar, vbar = 1.0 - u, 1.0 - v
        hi, lo = onp.maximum(ubar, vbar), onp.minimum(ubar, vbar)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t = lo / hi
            ta = onp.exp(theta * onp.log(t)) * -onp.expm1(theta * onp.log(hi))
            log_lo = theta * onp.log(lo)
            rest = onp.exp(onp.log1p(ta) / theta) * onp.expm1(
                onp.log1p(onp.exp(log_lo) / (1.0 + ta)) / theta
            )
            return hi * (_minkowski_gap(t, theta) + rest)

    def pdf(self, u: Any, v: Any, theta: Any) -> Any:
        # c = (ubar vbar)^(theta - 1) A^(1/theta - 2) (theta - 1 + A)
        u, v, theta = _frank_args(u, v, theta)
        log_ubar, log_vbar, _, _, log_A = self._parts(u, v, theta)
        return onp.exp(
            (theta - 1.0) * (log_ubar + log_vbar)
            + (1.0 / theta - 2.0) * log_A
            + onp.log(theta - 1.0 + onp.exp(log_A))
        )

    def kendall_tau(self, theta: float) -> float:  # type: ignore[override]
        """Kendall's tau, :math:`1 - \\frac{2}{\\theta}\\,
        \\frac{\\psi(2 + \\delta) - \\psi(2)}{\\delta}` with
        :math:`\\delta = 2/\\theta - 1` and :math:`\\psi` the digamma
        function (the closed form of R's ``copula::tau`` for the Joe
        copula, written so that ``theta = 2`` is not 0/0)."""
        from scipy.special import polygamma, psi

        theta = float(theta)
        delta = 2.0 / theta - 1.0
        if abs(delta) < 1e-4:
            # Taylor series of the difference quotient about delta = 0
            ratio = (
                polygamma(1, 2.0)
                + polygamma(2, 2.0) * delta / 2.0
                + polygamma(3, 2.0) * delta**2 / 6.0
            )
        else:
            ratio = (psi(2.0 + delta) - psi(2.0)) / delta
        return float(1.0 - 2.0 / theta * ratio)

    def tail_dependence(self, theta: float) -> tuple:  # type: ignore[override]
        return (0.0, float(2.0 - 2.0 ** (1.0 / theta)))

    def _init_theta(self, dims: list) -> npt.NDArray:
        return onp.asarray(
            [_invert_tau(self, self._emp_tau(dims), 1.0, 1e4, 1.0 + 1e-2)]
        )


class AMHCopula(Copula):
    """Ali-Mikhail-Haq copula (weak dependence), ``-1 <= theta <= 1``.

    .. math::
        C(u, v) = \\frac{u v}{1 - \\theta (1 - u)(1 - v)},

    the parameterisation of R's ``copula::amhCopula``. ``theta = 0`` is the
    independence copula. The family only reaches weak dependence: Kendall's
    tau lies in :math:`[-0.1817, 1/3]` and Spearman's rho in
    :math:`[-0.2711, 0.4784]`, both bounds attained at ``theta = -1``
    and ``1``. A fit to data more strongly dependent than that runs to the
    bound (a valid copula) and returns it, without a warning, as a Clayton
    fit to negatively dependent data runs to independence; use the
    Clayton, Frank or Gaussian copula there. It has no tail dependence,
    except :math:`\\lambda_L = 1/2` at ``theta = 1`` (where it is the
    Clayton copula with ``theta = 1``).

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import AMH
    >>> margins = [
    ...     Weibull.from_params([10, 2]),
    ...     Weibull.from_params([20, 3]),
    ... ]
    >>> model = AMH.from_params([0.5], margins)
    >>> round(model.kendall_tau(), 4), round(model.spearman_rho(), 4)
    (0.1288, 0.1924)
    """

    name = "AMH"
    bounds = ((-1, 1),)
    parameter_names = ["theta"]
    closed_bounds = ("theta",)
    _two_series_only = (
        "its dependence is weak (Kendall's tau at most 1/3) and weaker "
        "still to work with as series are added, so its copula of more "
        "series is not built: use Clayton, Gumbel, Frank or Joe, which take "
        "up to ten"
    )

    @staticmethod
    def _d(u: Any, v: Any, theta: float) -> Any:
        """``1 - theta (1 - u)(1 - v)``, written as ``(1 - theta) +
        theta (u + v - u v)`` so that it keeps its relative accuracy where
        it is small (``theta`` near 1 and ``u``, ``v`` near 0)."""
        return (1.0 - theta) + theta * (u + v * (1.0 - u))

    def cdf(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        return u * v / self._d(u, v, theta)

    def du(self, u: Any, v: Any, theta: Any) -> Any:
        # dC/du = v (1 - theta (1 - v)) / D^2
        u, v, theta = _frank_args(u, v, theta)
        return v * ((1.0 - theta) + theta * v) / self._d(u, v, theta) ** 2

    def dv(self, u: Any, v: Any, theta: Any) -> Any:
        return self.du(v, u, theta)

    # The quadrants and h-function complement in closed form (#619), with
    # ubar = 1 - u, vbar = 1 - v and D = 1 - theta ubar vbar:
    # P(U > u, V > v) = ubar vbar (1 + theta - theta (ubar + vbar)) / D,
    # P(U <= u, V > v) = u vbar (1 - theta ubar) / D and P(V > v | U = u)
    # = vbar (1 + theta - theta (vbar + 2 ubar) + theta^2 ubar^2 vbar) /
    # D^2, each a product of terms that keep their relative accuracy.
    exchangeable = True

    def _survival(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        ubar, vbar = 1.0 - u, 1.0 - v
        return (
            ubar
            * vbar
            * ((1.0 + theta) - theta * (ubar + vbar))
            / self._d(u, v, theta)
        )

    def _below_above(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        return u * (1.0 - v) * (1.0 - theta * (1.0 - u)) / self._d(u, v, theta)

    def _du_upper(self, u: Any, v: Any, theta: Any) -> Any:
        u, v, theta = _frank_args(u, v, theta)
        ubar, vbar = 1.0 - u, 1.0 - v
        if onp.all(theta < 0):
            # every term non-negative
            num = (
                (1.0 + theta)
                - theta * (vbar + 2.0 * ubar)
                + theta**2 * ubar**2 * vbar
            )
        else:
            # the same, as (1 - theta ubar)^2 + theta v (1 - theta ubar^2)
            num = ((1.0 - theta) + theta * u) ** 2 + theta * v * (
                (1.0 - theta) + theta * u * (1.0 + ubar)
            )
        return vbar * num / self._d(u, v, theta) ** 2

    def pdf(self, u: Any, v: Any, theta: Any) -> Any:
        # c = (1 + theta((1 + u)(1 + v) - 3) + theta^2 (1 - u)(1 - v)) / D^3,
        # its numerator regrouped as (1 - theta)(1 - theta + theta s) +
        # theta (1 + theta) q, s = u + v, q = u v, which is 2 u v (not a
        # difference of numbers near 1) at theta = 1.
        u, v, theta = _frank_args(u, v, theta)
        num = (1.0 - theta) * (1.0 - theta + theta * (u + v)) + theta * (
            1.0 + theta
        ) * (u * v)
        return num / self._d(u, v, theta) ** 3

    # Below |theta| = 0.1 the closed forms divide nearly cancelling terms
    # by theta^2; their power series (exact, from the series of log and
    # dilog) are used there, to 20 terms (the next is below 1e-21).
    _SERIES_THETA = 0.1

    def kendall_tau(self, theta: float) -> float:  # type: ignore[override]
        """Kendall's tau, :math:`1 - \\frac{2}{3 \\theta^2}(\\theta + (1 -
        \\theta)^2 \\log(1 - \\theta))` (Nelsen 2006, example 5.4), from
        -0.1817 at ``theta = -1`` to 1/3 at ``theta = 1``."""
        from scipy.special import xlogy

        theta = float(theta)
        if abs(theta) < self._SERIES_THETA:
            m = onp.arange(1, 21)
            return float(
                4.0 / 3.0 * onp.sum(theta**m / (m * (m + 1.0) * (m + 2.0)))
            )
        return float(
            1.0
            - 2.0
            * (theta + xlogy((1.0 - theta) ** 2, 1.0 - theta))
            / (3.0 * theta**2)
        )

    def spearman_rho(self, theta: float) -> float:  # type: ignore[override]
        """Spearman's rho, :math:`\\frac{12 (1 + \\theta)}{\\theta^2}
        \\mathrm{Li}_2(\\theta) - \\frac{24 (1 - \\theta)}{\\theta^2}
        \\log(1 - \\theta) - \\frac{3 (\\theta + 12)}{\\theta}` (Nelsen
        2006, exercise 5.10, with the dilogarithm
        :math:`\\mathrm{Li}_2`), from -0.2711 at ``theta = -1`` to 0.4784
        at ``theta = 1``."""
        from scipy.special import spence, xlogy

        theta = float(theta)
        if abs(theta) < self._SERIES_THETA:
            m = onp.arange(1, 21)
            return float(
                12.0 * onp.sum(theta**m / ((m + 1.0) ** 2 * (m + 2.0) ** 2))
            )
        # scipy's spence(1 - x) is the dilogarithm Li2(x)
        return float(
            12.0 * (1.0 + theta) / theta**2 * spence(1.0 - theta)
            - 24.0 * xlogy(1.0 - theta, 1.0 - theta) / theta**2
            - 3.0 * (theta + 12.0) / theta
        )

    def tail_dependence(self, theta: float) -> tuple:  # type: ignore[override]
        return (0.5 if float(theta) == 1.0 else 0.0, 0.0)

    def _init_theta(self, dims: list) -> npt.NDArray:
        # The fit starts strictly inside the bounds; data beyond the
        # family's range of tau start next to the nearer bound.
        return onp.asarray(
            [_invert_tau(self, self._emp_tau(dims), -1.0, 1.0, 0.0)]
        )


def _invert_tau(
    family: Copula, tau: float, low: float, high: float, default: float
) -> float:
    """The parameter in ``(low, high)`` whose Kendall's tau is ``tau``, for
    a family whose tau increases with its one parameter.

    ``tau`` is first moved inside the family's range, just short of the
    tau at each end (``low`` and ``high`` themselves may be valid
    parameters, a limit, or the start of a range that is never reached in
    floating point), so the root is strictly inside; ``default`` is
    returned if no root is bracketed.
    """
    span = high - low
    lo = low + 1e-3 * min(span, 1.0)
    hi = high - 1e-3 * min(span, 1.0)
    tau_lo, tau_hi = family.kendall_tau(lo), family.kendall_tau(hi)
    if not tau_lo < tau < tau_hi:
        tau = float(onp.clip(tau, tau_lo, tau_hi))
        return lo if tau == tau_lo else hi
    try:
        return float(brentq(lambda p: family.kendall_tau(p) - tau, lo, hi))
    except ValueError:
        return default


def _minkowski_gap(t: Any, theta: float) -> Any:
    """:math:`G = 1 + t - (1 + t^\\theta)^{1/\\theta}` for ``0 <= t <= 1``
    and ``theta >= 1``, with its relative accuracy however small it is
    (it is 0 at ``theta = 1``): :math:`G = -(1 + t)\\,\\mathrm{expm1}(D)`
    with

    .. math::
        D = \\frac{1}{\\theta}\\left(\\log\\left(1 + \\frac{t\\,
        \\mathrm{expm1}((\\theta - 1)\\log t)}{1 + t}\\right) - (\\theta -
        1) \\log(1 + t)\\right) \\le 0,

    a sum of two non-positive terms. The Gumbel and Joe copulas' upper
    quadrants are built on it (#619).
    """
    t = onp.asarray(t, dtype=float)
    with onp.errstate(divide="ignore", invalid="ignore"):
        log_t = onp.log(t)
        shrink = t * onp.expm1((theta - 1.0) * log_t) / (1.0 + t)
        D = (onp.log1p(shrink) - (theta - 1.0) * onp.log1p(t)) / theta
        gap = -(1.0 + t) * onp.expm1(D)
    # t = 0: no gap (and 0 * log 0 above)
    return onp.where(t > 0, gap, 0.0)


class RowTheta(onp.ndarray):
    """A family's parameter with a value for each row of ``u`` and ``v``
    (a dependence that follows covariates: ``CopulaRegression``), every one
    of the same sign, as the Frank and AMH formulas are chosen by it. The
    five Archimedean families here with a parameter take one in place of
    the number; any other array is still refused."""

    @classmethod
    def of(cls, theta: npt.ArrayLike) -> RowTheta:
        return onp.array(theta, dtype=float).view(cls)


def _frank_theta(theta: Any) -> Any:
    """The Frank parameter as a float (one value, like every family's),
    or a :class:`RowTheta` as it is."""
    if isinstance(theta, RowTheta):
        return theta
    arr = onp.asarray(theta, dtype=float)
    if arr.size != 1:
        raise ValueError(f"theta must be a single value, got {arr.tolist()}")
    return float(arr.reshape(()))


def _frank_args(u: Any, v: Any, theta: Any) -> tuple:
    """``u`` and ``v`` as float arrays of their common shape, and theta."""
    u, v = onp.broadcast_arrays(
        onp.asarray(u, dtype=float), onp.asarray(v, dtype=float)
    )
    return u, v, _frank_theta(theta)


def _log1mexp(x: Any) -> Any:
    """``log(1 - exp(-x))`` for ``x > 0``, accurate for small and large x."""
    return onp.log(-onp.expm1(-x))


def _log_one_minus_exp(x: Any) -> Any:
    """``log(1 - exp(x))`` for ``x <= 0``, with its relative accuracy
    where it is tiny too (Maechler 2012): :func:`_log1mexp`'s ``log(-
    expm1(x))`` rounds to 0 once ``exp(x)`` is below rounding."""
    x = onp.asarray(x, dtype=float)
    with onp.errstate(divide="ignore"):
        return onp.where(
            x > -onp.log(2.0),
            onp.log(-onp.expm1(onp.minimum(x, 0.0))),
            onp.log1p(-onp.exp(onp.minimum(x, 0.0))),
        )


def _logexpm1(x: Any) -> Any:
    """``log(exp(x) - 1)`` for ``x > 0`` without overflow:
    ``expm1(x) = e^x (1 - e^-x)``."""
    return x + _log1mexp(x)


def _frank_log_s(u: Any, v: Any, theta: float) -> Any:
    """For ``theta > 0``, ``log S`` with ``S = e^{-theta u} + e^{-theta v}
    - e^{-theta (u + v)} - e^{-theta}``, which is ``(1 + A)(1 - e^-theta)``.

    ``S = (e^{-theta u} - e^{-theta}) + e^{-theta v} (1 - e^{-theta u})``:
    two non-negative terms, each formed in log space.
    """
    first = -theta + _logexpm1(theta * (1.0 - u))
    second = -theta * v + _log1mexp(theta * u)
    return onp.logaddexp(first, second)


def _frank_log_t(u: Any, v: Any, eta: float) -> Any:
    """For ``theta = -eta < 0``, ``log T`` with ``T = expm1(eta) +
    expm1(eta u) expm1(eta v)`` (every term positive)."""
    return onp.logaddexp(
        _logexpm1(eta), _logexpm1(eta * u) + _logexpm1(eta * v)
    )


def _frank_log_du(u: Any, v: Any, theta: float) -> Any:
    """``log dC/du`` of the Frank copula for ``theta != 0``."""
    if onp.all(theta > 0):
        # du = e^{-theta u} (1 - e^{-theta v}) / S
        return -theta * u + _log1mexp(theta * v) - _frank_log_s(u, v, theta)
    # du = e^{eta u} expm1(eta v) / T
    eta = -theta
    return eta * u + _logexpm1(eta * v) - _frank_log_t(u, v, eta)


def _debye(k: int, theta: float) -> float:
    """Debye function ``D_k(t) = (k / t^k) int_0^t s^k / (e^s - 1) ds``
    (either sign of ``t``)."""
    from scipy.integrate import quad

    def integrand(s: float) -> float:
        # s^k / expm1(s), written so neither sign of s overflows.
        if s > 0:
            return s**k * math.exp(-s) / -math.expm1(-s)
        if s < 0:
            return s**k / math.expm1(s)
        return 1.0 if k == 1 else 0.0

    val, _ = quad(integrand, 0, theta, limit=200)
    return k * val / theta**k


Independence = IndependenceCopula()
Clayton = ClaytonCopula()
Gumbel = GumbelCopula()
Frank = FrankCopula()
Joe = JoeCopula()
AMH = AMHCopula()
