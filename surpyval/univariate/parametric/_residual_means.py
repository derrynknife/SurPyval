"""The mean residual life and the restricted mean survival time of a
fitted life model that is no single distribution (a mixture, a
Royston-Parmar spline), with their bounds:

.. math::
    \\mathrm{MRL}(x) = \\frac{1}{S(x)} \\int_x^\\infty S(u)\\, du , \\qquad
    \\mu(\\tau) = \\int_0^\\tau S(u)\\, du .

The model gives the two values, ``mrl(x)`` and ``_rmst_values(taus)``, and
:mod:`surpyval._function_bounds` their bounds, by the kinds the model's
``mean_cb`` has: the mean residual life on the scale of a mean, and the
restricted mean on the logit of its share of ``tau``, so that its bounds
stay in ``(0, tau)`` (as :meth:`Parametric.mrl_cb
<surpyval.univariate.parametric.Parametric.mrl_cb>` and ``rmst_cb``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit
from scipy.special import ndtri as z

from surpyval._function_bounds import PLAIN, Scale, life_scale, past_a_mean
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.wald_maximum import wald_needs_a_maximum


def horizons(tau: Any, what: str) -> npt.NDArray:
    """The horizons ``tau`` as a flat array, refused where one is negative
    or infinite (a missing one gives ``nan``)."""
    t = np.atleast_1d(np.asarray(tau, dtype=float)).reshape(-1)
    bad = ~np.isnan(t) & ~((t >= 0) & np.isfinite(t))
    if np.any(bad):
        raise ValueError(
            "{}: tau = {} is not a finite time at or above 0. The "
            "restricted mean is the area under sf from 0 to tau; for "
            "the area to infinity use mean().".format(what, t[bad].tolist())
        )
    return t


def refuse_discrete(dist: Any, what: str) -> None:
    """Refuse the restricted mean of a discrete distribution."""
    if dist.discrete:
        raise ValueError(
            "{} is not available for a discrete distribution ({}): "
            "its restricted mean is a sum of sf over the counts below "
            "tau, model.sf(numpy.arange(tau)).sum() for integer "
            "tau. No bound on that sum is derived: use mean_cb() for "
            "bounds on the whole mean, or cb(x) for bounds on each "
            "sf.".format(what, dist.name)
        )


def _share_of(tau: npt.NDArray) -> Scale:
    """The scale of the restricted means to each ``tau``: the logit of
    their share of it."""

    def back(u: npt.NDArray) -> npt.NDArray:
        return (tau[:, None] if u.ndim > 1 else tau) * expit(u)

    return Scale(
        lambda v: np.log(v) - np.log(tau - v),
        back,
        own=lambda at: _share_of(tau[at]),
    )


class ResidualMeansMixin:
    """``mrl_cb``, ``rmst`` and ``rmst_cb`` of a model with ``mrl``,
    ``_rmst_values``, ``qf`` and ``Hf``."""

    # What the model gives: the restricted means at some horizons; its
    # bounds of a function of its parameters (``_mixture_bounds._bounds_of``);
    # its checks of a bound asked for; and the times it was fitted to.
    _rmst_values: Callable[[npt.NDArray], npt.NDArray]
    _bounds_of: Callable[..., npt.NDArray]
    _asked_bound: Callable[..., str]
    _times: Callable[[], Any]

    def _rmst_horizons(self, tau: Any, what: str) -> npt.NDArray:
        """The horizons asked for: the largest time in the data where
        ``tau`` is left out."""
        dist = getattr(self, "dist", None)
        if dist is not None:
            refuse_discrete(dist, what)
        if tau is not None:
            return horizons(tau, what)
        x = self._times()
        if x is None:
            raise ValueError(
                f"{what} with tau left out takes the largest time in the "
                "data the model was fitted to, which this model does not "
                "have (it was built from parameters, or restored from a "
                "dict). Give tau."
            )
        x = np.ravel(np.asarray(x, dtype=float))
        x = x[np.isfinite(x)]
        if not x.size:
            raise ValueError(
                f"{what}: the data hold no finite time; pass tau."
            )
        return np.array([np.max(x)])

    @wald_needs_a_maximum
    def rmst(self, tau: float | None = None, alpha_ci: float = 0.05) -> dict:
        r"""
        The restricted mean survival time to ``tau`` with its standard
        error and interval: the expected time a unit lives within the first
        ``tau`` of its life, :math:`\int_0^\tau S(t)\, dt`, as
        :meth:`Parametric.rmst
        <surpyval.univariate.parametric.Parametric.rmst>`.

        The standard error is the delta method's, over every fitted
        parameter, and the interval is that Wald bound on the logit of its
        share of ``tau`` (:meth:`rmst_cb`, which has the likelihood-ratio
        and bootstrap bounds too). ``mean(tau=tau)`` is the estimate alone.

        Parameters
        ----------
        tau : scalar, optional
            The horizon. Defaults to the largest observed time (or
            the last by which a unit is known to have failed); a model with
            no data needs it. Past the data the model extrapolates.
        alpha_ci : scalar, optional
            Significance level of the interval. Defaults to 0.05.

        Returns
        -------
        dict
            ``{"rmst", "se", "lower", "upper", "tau"}``.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> found = model.rmst(10)
        >>> print(*(round(found[k], 3) for k in ("rmst", "se", "lower")))
        7.165 0.751 5.505
        """
        check_alpha_ci(alpha_ci)
        t = self._rmst_horizons(tau, "rmst")
        if t.size != 1:
            raise ValueError(
                "rmst takes one tau; rmst_cb bounds several at once."
            )
        method = self._asked_bound("rmst", "wald", alpha_ci, "two-sided")
        value = float(self._rmst_values(t)[0])
        how = (method, alpha_ci, "two-sided", 0, None)
        names = [f"tau = {t[0]:g}"]
        try:
            # (half the width of the interval on the value itself)
            near = self._bounds_of(
                lambda m, at: m._rmst_values(t[at]), 1, PLAIN, how, names
            )[0]
        except ValueError as error:
            raise ValueError(
                "{}. The point estimate alone is model.mean(tau={:g}).".format(
                    str(error).rstrip("."), float(t[0])
                )
            ) from None
        lower, upper = self._rmst_bounds(t, how)[0]
        return {
            "rmst": value,
            "se": float((near[1] - near[0]) / 2 / z(1 - alpha_ci / 2)),
            "lower": float(lower),
            "upper": float(upper),
            "tau": float(t[0]),
        }

    def _rmst_bounds(self, t: npt.NDArray, how: tuple) -> npt.NDArray:
        out = self._bounds_of(
            lambda m, at: m._rmst_values(t[at]),
            t.size,
            _share_of(t),
            how,
            [f"tau = {v:g}" for v in t],
        )
        out[t == 0] = 0.0
        return out

    @wald_needs_a_maximum
    @keeps_query_shape
    def rmst_cb(
        self,
        tau: npt.ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the restricted mean survival time,
        :meth:`rmst`, at one horizon or several, on the logit of its share
        of ``tau``, so that they stay in ``(0, tau)``.

        Parameters
        ----------
        tau : array like or scalar, optional
            The horizons. Defaults to that of :meth:`rmst`.
        alpha_ci, bound, method, n_boot, random_state :
            As :meth:`mean_cb`.

        Returns
        -------
        numpy array
            The bound(s), shaped as ``tau``; a two-sided bound adds a last
            ``[lower, upper]`` axis. At ``tau = 0`` they are 0.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> model.rmst_cb([5, 10]).round(1)
        array([[3.7, 4.8],
               [5.5, 8.4]])
        """
        check_alpha_ci(alpha_ci)
        method = self._asked_bound("rmst_cb", method, alpha_ci, bound)
        t = self._rmst_horizons(tau, "rmst_cb")
        return self._rmst_bounds(
            t, (method, alpha_ci, bound, n_boot, random_state)
        )

    @wald_needs_a_maximum
    @keeps_query_shape
    def mrl_cb(
        self,
        x: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the mean residual life :meth:`mrl` at the ages
        ``x``, on its log. The other arguments are those of :meth:`mean_cb`,
        and an infinite one is bounded as it bounds an infinite mean.

        Returns
        -------
        numpy array
            The bound(s), shaped as ``x``; a two-sided bound adds a last
            ``[lower, upper]`` axis.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> model.mrl_cb([0, 10]).round(2)
        array([[ 7.35, 13.14],
               [ 4.73,  7.68]])
        """
        check_alpha_ci(alpha_ci)
        method = self._asked_bound("mrl_cb", method, alpha_ci, bound)
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        typical = float(self.qf(0.5))  # type: ignore[attr-defined]

        def past(m: Any, at: npt.NDArray) -> npt.NDArray:
            return np.full(at.size, past_a_mean(m.Hf))

        return self._bounds_of(
            lambda m, at: np.asarray(m.mrl(t[at]), dtype=float),
            t.size,
            life_scale(method, 0.0, typical),
            (method, alpha_ci, bound, n_boot, random_state),
            [f"age {v:g}" for v in t],
            past,
        )
