from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.tracer import getval

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.distributions._stable import log_ratio
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import penalty_argument
from surpyval.utils.aliases import own_name
from surpyval.utils.rng import as_generator
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit

from .._count_life import before, is_discrete, log1mexp, log_step
from .._covariate_link import CovariateLink
from .._fit_skeleton import (
    HazardIdentitiesMixin,
    LogLinearPhi,
    optimise_ph,
    uniform_draws,
)
from .._how_argument import how_from_df
from .._log_age import name_of_ours
from .._regression_fitter import LogLinearRegressionFitter
from ..kinds import PROPORTIONAL_HAZARD
from ..parametric_regression_model import ParametricRegressionModel
from ..regression_data import DataFrameRegressionMixin
from ..tvc_fit import TVCFitMixin

# The name the PH covariate link had before it became the shared
# ``CovariateLink``, kept so a model pickled then still loads.
Phi = CovariateLink


def _zero_init(Z: npt.NDArray) -> npt.NDArray:
    """The log-linear fitters' start: every coefficient 0 (a module-level
    function rather than a lambda, so a fitted model pickles, #573)."""
    return np.zeros(Z.shape[1])


def _times_phi(phi: Boxable, base: Boxable) -> Boxable:
    """``phi * base``, the baseline's (cumulative) hazard scaled by the
    covariate function. A risk score ``exp(beta'Z)`` that overflowed to
    ``inf`` (a coefficient running off, a covariate far beyond the data)
    against a baseline of exactly 0 (before the hazard starts, or where it
    underflowed) is 0, and one that underflowed to 0 against an infinite
    baseline is ``inf``: the baseline's 0 or ``inf`` stands, as in Cox's
    predictions, rather than ``inf * 0`` with a raw warning (#714)."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = phi * base
    lost = np.isnan(out) & ~np.isnan(phi) & ~np.isnan(base)
    if not np.any(lost):
        return out
    return np.where(lost, base, out)


#: A baseline hazard or cumulative hazard below this is scaled by
#: ``e^(beta'Z)`` on the log scale (``ProportionalHazardsFitter._scaled``):
#: its square, in the second derivatives of its log, underflows long before
#: it does, and it underflows to 0 itself while the hazard it is multiplied
#: into is finite (#728).
SMALL_BASELINE = 1e-50
#: One above this is too, for a Weibull and for a Gumbel, which is its law on
#: the log of the age (:func:`log_baseline`): it overflows
#: at a large shape where ``e^(beta'Z)`` underflows, and their product is what
#: any other hazard is. Taken for infinite, the likelihood of lifetimes nearly
#: on one Weibull law was lost on the way to its maximum.
LARGE_BASELINE = 1e50
#: The log of the smallest normal float: a scaled hazard below it is taken
#: as the product, as it was.
_LOG_TINY = float(onp.log(onp.finfo(float).tiny))


def _stand_in(x: Any, rows: Any) -> Any:
    """``x`` at ``rows``, and the first of those elsewhere: a function
    evaluated there for ``rows`` alone gets a value from the other rows
    that cannot poison its gradient (autograd differentiates both
    branches of a ``np.where``)."""
    if onp.ndim(rows) == 0:
        return x
    raw = onp.broadcast_to(onp.asarray(getval(x), dtype=float), rows.shape)
    return np.where(rows, x, raw[rows][0])


def _small_on_log_scale(
    base: Boxable, log_base: Callable, x: Numeric
) -> tuple[Any, Boxable] | None:
    """``(rows, log_values)``: the rows where the baseline (cumulative)
    hazard ``base`` at ``x`` is below ``SMALL_BASELINE`` (0 included,
    where it underflowed) and its log, ``log_base(x)``, is finite, with
    that log there (and a stand-in elsewhere, :func:`_stand_in`); ``None``
    where there are none. A baseline that is 0 itself (``x = 0``) is
    left as it is."""
    with onp.errstate(invalid="ignore"):
        rows = onp.asarray(base < SMALL_BASELINE)
    for _ in range(2):
        if not rows.any():
            return None
        logs = log_base(_stand_in(x, rows))
        finite = onp.asarray(np.isfinite(logs)) & rows
        if (finite == rows).all():
            return rows, logs
        rows = finite
    return None


def log_baseline(dist: Any, params: Any, hazard: bool) -> Callable | None:
    """The log of a Weibull's or a Gumbel's cumulative hazard (or ``hazard``
    rate) as a function of ``x``, which overflows nowhere; ``None`` for any
    other ``dist``, a user's own of that name among them."""
    name = name_of_ours(dist)
    if name not in ("Weibull", "Gumbel") or is_discrete(dist):
        return None

    def log_value(x: Numeric) -> Boxable:
        if name == "Gumbel":
            z = (x - params[0]) / params[1]
            return z - np.log(params[1]) if hazard else z
        log_H = params[1] * log_ratio(x, params[0])
        if hazard:
            return np.log(params[1]) - np.log(x) + log_H
        return log_H

    return log_value


def _without_large(
    baseline: Callable, log_large: Callable | None, x: Numeric, start: float
) -> tuple[Boxable, Any]:
    """``(base, large)``: the baseline's (cumulative) hazard ``baseline(x)``
    and the rows where it is above ``LARGE_BASELINE``, for one that has its
    log, ``log_large``, and ages above ``start``. It is 0 there, and not
    evaluated: its derivatives overflow before it does, which autograd would
    give the other rows too."""
    base = baseline(x)
    large = onp.zeros(onp.shape(base), dtype=bool)
    if log_large is None:
        return base, large
    with onp.errstate(invalid="ignore"):
        # (at the first age, or an infinite one, what it is itself stands)
        inside = (getval(x) > start) & onp.isfinite(getval(x))
        large = onp.asarray(base > LARGE_BASELINE) & inside
    if not large.any():
        return base, large
    rest = ~large
    if not rest.any():
        return onp.zeros(onp.shape(large)), large
    return np.where(rest, baseline(_stand_in(x, rest)), 0.0), large


def _on_log_scale(
    base: Boxable,
    log_small: Callable,
    large: Any,
    log_large: Callable | None,
    x: Numeric,
) -> tuple[Any, Boxable] | None:
    """:func:`_small_on_log_scale` with the rows ``large``, whose log is
    ``log_large(x)`` (:func:`_without_large`)."""
    if log_large is None or not large.any():
        return _small_on_log_scale(base, log_small, x)
    logs = log_large(_stand_in(x, large))
    small = _small_on_log_scale(np.where(large, 1.0, base), log_small, x)
    if small is None:
        return large, logs
    return small[0] | large, np.where(large, logs, small[1])


class ProportionalHazardsFitter(
    HazardIdentitiesMixin,
    TVCFitMixin,
    LogLinearRegressionFitter,
):
    """
    Parametric proportional hazards fitter: a parametric baseline hazard
    multiplied by a covariate function,

    .. math::
        h(x \\mid Z) = \\phi(Z)\\, h_0(x), \\qquad
        H(x \\mid Z) = \\phi(Z)\\, H_0(x),

    with :math:`\\phi(Z) = e^{\\beta' Z}` for the pre-built instances
    (``WeibullPH``, ``ExponentialPH``, ...) and for ``PH(dist)``. A positive
    coefficient raises the hazard (shortens life).

    Use the pre-built instances or the ``PH`` factory rather than building
    this class directly; the constructor exists for a custom ``phi(Z,
    *params)`` with its own bounds and parameter names. ``fit`` returns a
    :class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`.

    On a discrete baseline (``PH(DiscreteWeibull)``) the model is
    :math:`S(k \\mid Z) = S_0(k)^{\\phi(Z)}`, fitted by the probability
    :math:`S(k - 1 \\mid Z) - S(k \\mid Z)` of each failure: it is the
    cumulative hazard :math:`-\\log S` that is multiplied by
    :math:`\\phi(Z)`, and the probability of failing at :math:`k` given
    survival to it is :math:`1 - (1 - h_0(k))^{\\phi(Z)}`.

    Parameters
    ----------
    name : str
        The fitter's name (e.g. ``"WeibullLinearRR"``).
    dist : ParametricFitter
        The baseline distribution (e.g. ``Weibull``).
    phi : callable
        The covariate function, with the signature ``phi(Z, *params)``,
        written with ``autograd.numpy`` so the likelihood can be
        differentiated; it must be positive at the fitted parameters.
    phi_name : str
        A display name for ``phi``, shown in the fitted model's ``repr``.
    phi_bounds : tuple or callable
        The ``(lower, upper)`` bounds of each ``phi`` parameter (``None``
        for unbounded), or a function of the covariate matrix returning
        them. The bounds are how ``phi`` is kept positive.
    phi_param_map : dict or callable
        ``{name: position}`` of the ``phi`` parameters, or a function of the
        covariate matrix returning it.
    phi_init : callable, optional
        A function of the covariate matrix returning starting values for
        the ``phi`` parameters. Defaults to zeros.

    A model with a custom ``phi`` predicts, and gives bounds, like the
    pre-built ones, but cannot be serialised (``phi`` cannot be rebuilt
    from a name).

    Examples
    --------
    An excess-relative-risk model, :math:`\\phi(z) = 1 + \\beta z` with
    :math:`\\beta > 0`:

    >>> import numpy as np
    >>> import autograd.numpy as anp
    >>> from surpyval import ProportionalHazardsFitter, Weibull
    >>> def linear_rr(Z, *params):
    ...     return 1.0 + anp.dot(Z, anp.array(params))
    >>> WeibullLinearRR = ProportionalHazardsFitter(
    ...     "WeibullLinearRR", Weibull, linear_rr, "Linear [1 + beta'Z]",
    ...     phi_bounds=lambda Z: ((0, None),) * Z.shape[1],
    ...     phi_param_map=lambda Z: {
    ...         f"beta_{i}": i for i in range(Z.shape[1])
    ...     },
    ...     phi_init=lambda Z: np.full(Z.shape[1], 0.5),
    ... )
    >>> rng = np.random.default_rng(0)
    >>> dose = rng.uniform(0, 4, 400)
    >>> x = 10 * (-np.log(rng.uniform(size=400)) / (1 + 0.5 * dose)) ** 0.5
    >>> WeibullLinearRR.fit(x=x, Z=dose).params.round(3)
    array([10.15 ,  2.081,  0.604])
    """

    #: The ``repr`` (#614)
    fitter_kind = "proportional hazards fitter"
    _penalised_kind = PROPORTIONAL_HAZARD
    name_suffix = "PH"
    _baseline_functions = ("Hf", "hf", "sf", "ff", "df")
    _takes_discrete_baseline = True

    def __init__(
        self,
        name: str,
        dist: Any,
        phi: Callable,
        phi_name: str,
        phi_bounds: Callable[[npt.NDArray], tuple] | tuple,
        phi_param_map: Callable[[npt.NDArray], dict] | dict,
        phi_init: Callable[[npt.NDArray], npt.NDArray] | None = None,
    ) -> None:
        # Compare names and kinds rather than the signature's string
        # form so an annotated phi (e.g. ``LogLinearPhi.phi``) passes.
        phi_sig = list(inspect.signature(phi).parameters.values())
        if not (
            len(phi_sig) == 2
            and phi_sig[0].name == "Z"
            and phi_sig[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            and phi_sig[1].name == "params"
            and phi_sig[1].kind is inspect.Parameter.VAR_POSITIONAL
        ):
            raise ValueError(
                "PH function must have the signature '(Z, *params)'"
            )

        self.name = name
        self._take_distribution(dist)
        self.phi = phi
        self.phi_name = phi_name
        self.phi_init = phi_init
        self.phi_bounds = phi_bounds
        self.phi_param_map = phi_param_map

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Cumulative hazard :math:`\\phi(Z) H_0(x)` at ``x`` for covariates
        ``Z``; ``params`` are the distribution parameters followed by the
        covariate coefficients.

        Where :math:`H_0(x)` is very small (below 1e-50, or 0 where it
        underflowed), it is :math:`e^{\\log \\phi(Z) + \\log H_0(x)}`,
        with :math:`\\log H_0` from the baseline's ``log_ff``: finite, and
        with finite derivatives, where the product is not.
        """
        dist_params = np.array(params[0 : self.k_dist])
        return self._scaled(
            lambda at: self.Hf_dist(at, *dist_params),
            lambda at: self.dist.log_ff(at, *dist_params),
            log_baseline(self.dist, dist_params, False),
            x,
            Z,
            params,
        )

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Hazard rate :math:`\\phi(Z) h_0(x)` at ``x`` for covariates ``Z``;
        ``params`` as for :meth:`Hf`, and on the log scale where
        :math:`h_0(x)` is very small as :meth:`Hf` is, with
        :math:`\\log h_0 = \\log f_0 - \\log S_0`.

        On a discrete baseline, the probability of failing at the count
        ``x`` given survival to it, :math:`1 - (1 - h_0(x))^{\\phi(Z)}`.
        """
        if is_discrete(self.dist):
            with np.errstate(over="ignore"):
                return -np.expm1(-np.exp(self._log_step(x, Z, params)))
        dist_params = np.array(params[0 : self.k_dist])
        return self._scaled(
            lambda at: self.hf_dist(at, *dist_params),
            self._log_h0(dist_params),
            log_baseline(self.dist, dist_params, True),
            x,
            Z,
            params,
        )

    def _log_ff_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """``log F`` where ``F`` is below the smallest numbers: there it is
        ``phi H_0``, whichever of the two makes it so small
        (``_likelihood.log_window``)."""
        dist_params = np.array(params[: self.k_dist])
        return self._log_scaled(
            lambda at: self.Hf_dist(at, *dist_params),
            lambda at: self.dist.log_ff(at, *dist_params),
            log_baseline(self.dist, dist_params, False),
            x,
            Z,
            params,
        )

    def _log_df_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log density there, ``phi h_0``."""
        return self._log_hf(x, Z, params)

    # -- on a discrete baseline (#2236) ------------------------------------

    def _log_step(self, x: Numeric, Z: Numeric, params: tuple) -> Boxable:
        """``log(H(k | Z) - H(k - 1 | Z))`` on a discrete baseline:
        ``log phi`` plus the baseline's."""
        dist_params = tuple(params[: self.k_dist])
        phi_params = np.array(params[self.k_dist :])
        step = log_step(self.dist, x, dist_params, self.Hf_dist)
        return self._log_phi(Z, phi_params) + step

    def df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Density :math:`h(x \\mid Z) e^{-H(x \\mid Z)}` at ``x`` for
        covariates ``Z``; on a discrete baseline the probability of
        failing at the count ``x``, :math:`S(x - 1 \\mid Z) - S(x \\mid
        Z)`. ``params`` as for :meth:`Hf`.
        """
        if is_discrete(self.dist):
            return np.exp(self.log_df(x, Z, *params))
        return super().df(x, Z, *params)

    def _phi_at(self, Z: Numeric, *phi_params: Boxable) -> Boxable:
        """The covariate multiplier at the rows ``Z``."""
        return self.phi(Z, *phi_params)

    @staticmethod
    def _baseline_target(h: npt.NDArray, phi: npt.NDArray) -> npt.NDArray:
        """The baseline cumulative hazard at the time where the model's,
        with the multiplier ``phi``, is ``h``."""
        return h / phi

    # -- on the log scale where the baseline is very small (#728) ---------
    #
    # At a LogNormal baseline running towards the Weibull limit (sigma
    # large, #583's draws 93 and 117) the search ends where H0 = 1e-306,
    # h0 is subnormal and e^(beta'Z) = 1e304: the products are finite, but
    # the second derivatives of log h0 need h0^2, which underflows, and
    # the Hessian was inf; a Weibull baseline with a large shape has H0
    # underflow to 0 where e^(beta'Z) H0 is not small at all, and so has a
    # baseline moved to Z = 0 from covariates far from it. Where the
    # baseline is that small, log H and log h are beta'Z + log H0 and
    # beta'Z + log h0, with log H0 = log F0 (exact to F0 / 2) and
    # log h0 = log f0 - log S0, from the baseline's log functions, which
    # stay finite with their derivatives; elsewhere they are what they
    # were.
    #
    # A Weibull baseline with a large shape (and a Gumbel one with a small
    # sigma, the same on the log of the age) overflows as well where
    # e^(beta'Z) underflows. Failures nearly on one law, at 3 and at 5 as a
    # covariate says, are likeliest at a shape of 1e4, where H0 is e^5000
    # and e^(beta'Z) is e^-5000. Taken for infinite that was no likelihood,
    # and the search ended tens of units below the best, at a shape of some
    # hundreds. So its log is used where it is large too.

    def _log_h0(self, dist_params: Any) -> Callable:
        """The baseline's log hazard, ``log f0 - log S0``, as a function
        of ``x``."""

        def log_h0(at: Numeric) -> Boxable:
            return self.dist.log_df(at, *dist_params) - self.dist.log_sf(
                at, *dist_params
            )

        return log_h0

    def _log_phi(self, Z: Numeric, phi_params: Any) -> Boxable:
        """``log phi(Z)``: ``beta'Z`` itself for the log-linear link,
        which does not overflow where ``phi`` does."""
        if self.phi is LogLinearPhi.phi:
            return np.dot(Z, phi_params)
        with np.errstate(divide="ignore"):
            return np.log(self.phi(Z, *phi_params))

    def _phi_off(self, Z: Numeric, phi_params: Any, rows: Any) -> Any:
        """``phi(Z)`` for the rows not taken on the log scale: for the
        log-linear link, 1 at ``rows``, where ``e^(beta'Z)`` can be at its
        largest and its derivatives overflow."""
        if self.phi is not LogLinearPhi.phi:
            return self.phi(Z, *phi_params)
        with np.errstate(over="ignore"):
            return np.exp(np.where(rows, 0.0, self._log_phi(Z, phi_params)))

    def _scaled(
        self,
        baseline: Callable,
        log_base: Callable,
        log_large: Callable | None,
        x: Numeric,
        Z: Numeric,
        params: tuple,
    ) -> Boxable:
        """``phi(Z) base``, the baseline's (cumulative) hazard ``base =
        baseline(x)`` scaled, as ``exp(log phi + log_large(x))`` where
        ``base`` is very large, and ``exp(log phi + log_base(x))`` where it
        is very small (see above) and, without a ``log_large``, the product
        does not underflow even so: below the smallest normal float it is
        the product as it was, whose derivatives in a log H0 of -1e160 (a
        LogNormal sigma at 1e-80) are no better."""
        phi_params = np.array(params[self.k_dist :])
        base, large = _without_large(
            baseline, log_large, x, self.dist.support[0]
        )
        found = _on_log_scale(base, log_base, large, log_large, x)
        if found is not None:
            rows, logs = found
            log_value = np.where(rows, self._log_phi(Z, phi_params), 0.0)
            log_value = log_value + logs
            # (such a log has derivatives at any size)
            on = rows
            if log_large is None:
                on = rows & onp.asarray(log_value > _LOG_TINY)
            if on.any():
                off = _times_phi(
                    self._phi_off(Z, phi_params, on), np.where(on, 0.0, base)
                )
                # Past exp(709) the product is the infinite H it tends to
                # (sf 0), as on a fit run off along a coefficient (#801).
                with np.errstate(over="ignore"):
                    on_log = np.exp(np.where(on, log_value, 0.0))
                return np.where(on, on_log, off)
        return _times_phi(self.phi(Z, *phi_params), base)

    def _log_times_phi(
        self,
        phi: Boxable,
        base: Boxable,
        Z: Numeric,
        phi_params: Any,
        out: Any = False,
    ) -> Boxable:
        """``log(phi base)``. Where the product or ``phi`` is below the
        smallest normal float it has few digits left, or is 0: there the
        log is the sum of the two logs. ``phi`` and ``base`` are 1 at the
        rows ``out``, which the caller takes otherwise."""
        product = _times_phi(phi, base)
        tiny = onp.finfo(float).tiny
        lost = onp.asarray(product < tiny) | onp.asarray(phi < tiny)
        lost = lost & onp.asarray(base > 0) & onp.asarray(np.isfinite(base))
        if not lost.any():
            return np.log(product)
        log_phi = np.where(lost, self._log_phi(Z, phi_params), 0.0)
        log_base = np.log(np.where(lost, base, 1.0))
        kept = _times_phi(
            self._phi_off(Z, phi_params, lost | out),
            np.where(lost, 1.0, base),
        )
        return np.where(lost, log_phi + log_base, np.log(kept))

    def _log_scaled(
        self,
        baseline: Callable,
        log_base: Callable,
        log_large: Callable | None,
        x: Numeric,
        Z: Numeric,
        params: tuple,
    ) -> Boxable:
        """The log of :meth:`_scaled`, which has its digits however small
        the product is."""
        phi_params = np.array(params[self.k_dist :])
        base, large = _without_large(
            baseline, log_large, x, self.dist.support[0]
        )
        found = _on_log_scale(base, log_base, large, log_large, x)
        if found is None:
            phi = self.phi(Z, *phi_params)
            return self._log_times_phi(phi, base, Z, phi_params)
        rows, logs = found
        log_phi = np.where(rows, self._log_phi(Z, phi_params), 0.0)
        phi = self._phi_off(Z, phi_params, rows)
        with np.errstate(divide="ignore"):
            off = self._log_times_phi(
                phi, np.where(rows, 1.0, base), Z, phi_params, rows
            )
        return np.where(rows, log_phi + logs, off)

    def _log_hf(self, x: Numeric, Z: Numeric, params: tuple) -> Boxable:
        """``log h``, a continuous baseline's."""
        dist_params = np.array(params[0 : self.k_dist])
        return self._log_scaled(
            lambda at: self.hf_dist(at, *dist_params),
            self._log_h0(dist_params),
            log_baseline(self.dist, dist_params, True),
            x,
            Z,
            params,
        )

    def log_sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return -self.Hf(x, Z, *params)

    def log_df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log density, ``log h - H``, with ``log h`` taken as
        ``log phi + log h0`` where ``h0``, or ``phi h0``, is very small (see
        above). On a discrete baseline the log of the probability of failing
        at the count ``x``, ``-H(x - 1) + log(1 - exp(-(H(x) -
        H(x - 1))))``."""
        if is_discrete(self.dist):
            at, started = before(self.dist, x)
            H_before = np.where(started, self.Hf(at, Z, *params), 0.0)
            return log1mexp(self._log_step(x, Z, params)) - H_before
        return self._log_hf(x, Z, params) - self.Hf(x, Z, *params)

    def mpp_inv_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def mpp_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` samples for each covariate row of ``Z``.

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row. ``random_state`` seeds the draw: ``None``
        (the default) draws from numpy's global generator, so
        ``np.random.seed`` reproduces it; an int or a
        ``numpy.random.Generator`` gives a stream of its own.
        """
        dist_params = np.array(params[0 : self.k_dist])
        phi_params = np.array(params[self.k_dist :])
        Z_arr = np.atleast_2d(np.asarray(Z, dtype=float))
        # One stream for every row: a seed given as an int would otherwise
        # restart, and give every row the same uniforms.
        rng = None if random_state is None else as_generator(random_state)
        x = []
        Z_out = []
        for row in Z_arr:
            U = uniform_draws(size, rng)
            x.append(self._age_at(-np.log(U), row, dist_params, phi_params))
            Z_out.append(np.tile(row, (size, 1)))
        return np.concatenate(x), np.vstack(Z_out)

    def _age_at(
        self,
        H: npt.NDArray,
        row: npt.NDArray,
        dist_params: npt.NDArray,
        phi_params: npt.NDArray,
    ) -> npt.NDArray:
        """The age at which the cumulative hazard is ``H`` at the covariates
        ``row``. A Weibull's or a Gumbel's is taken in logs where ``H``
        over ``e^(beta'Z)`` over- or underflows."""
        with np.errstate(over="ignore", divide="ignore"):
            target = H / self.phi(row, *phi_params)
        x = self._invert_cumulative_hazard(target, dist_params)
        lost = ~np.isfinite(target) | (target == 0)
        if lost.any() and log_baseline(self.dist, dist_params, False):
            log_H = np.log(H) - self._log_phi(row, phi_params)
            if own_name(self.dist) == "Gumbel":
                far = dist_params[0] + dist_params[1] * log_H
            else:
                far = dist_params[0] * np.exp(log_H / dist_params[1])
            x = np.where(lost, far, x)
        return x

    @staticmethod
    def create(distribution: Any) -> ProportionalHazardsFitter:
        """
        Create a Proportional Hazards fitter for the given distribution using
        exp(beta'Z) as the hazard multiplier.

        Parameters
        ----------
        distribution : ParametricFitter
            A surpyval parametric distribution (e.g. ``Weibull``,
            ``Exponential``).

        Returns
        -------
        ProportionalHazardsFitter
            A configured fitter with a ``.fit(x, Z, ...)`` method.
        """
        return ProportionalHazardsFitter.create_general_log_linear_fitter(
            f"{distribution.name}PH", distribution
        )

    @classmethod
    def create_general_log_linear_fitter(
        cls, name: str, distribution: Any
    ) -> ProportionalHazardsFitter:
        return cls(
            name,
            distribution,
            LogLinearPhi.phi,
            LogLinearPhi.NAME_E,
            LogLinearPhi.phi_bounds,
            phi_param_map=LogLinearPhi.make_param_map,
            phi_init=_zero_init,
        )

    @penalty_argument("_fit_penalised", groups=True)
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
        *,
        how: str = "MLE",
    ) -> ParametricRegressionModel:
        """
        Fit the proportional hazards model to the data.

        Parameters
        ----------

        x : array_like
            The observed event times.
        Z : array_like
            The covariates to fit the model to, one row per observation.
            Rows with a missing or infinite covariate are dropped, with a
            warning.
        c : array_like, optional
            The censoring indicators (0 an observed event, such as a
            failure or a death, 1 right censored, -1 left censored, 2
            interval censored).
        n : array_like, optional
            The number of observations at each time.
        t : array_like, optional
            Truncation bounds: an (N, 2) array of the left and right
            truncation times of each observation.
        tl, tr : array_like or float, optional
            The left / right truncation times of each observation (or one
            for every observation), the columns of ``t``, which they
            replace (#662).
        init : array_like, optional
            The initial values for the parameters: the distribution
            parameters followed by the covariate coefficients.
        fixed : dict, optional
            A dictionary of parameters to fix to a specific value, by name
            (a distribution parameter such as ``"beta"``, or a coefficient:
            its covariate's column name, else ``"coef_0"``, ``"coef_1"``,
            ...).
        center : bool, optional
            ``False`` (the default) reports the baseline at ``Z = 0``.
            ``True`` reports the baseline at the covariate means (stored as
            ``model.center``) instead: the fit runs on ``Z - center``, and
            ``init`` and ``fixed`` are read there too. Use it for
            covariates far from 0 (a year, a date), where the baseline at
            ``Z = 0`` cannot be represented or fitted, which the default
            fit refuses with a ``ValueError`` saying so, or, for a baseline
            that has another form at the means (that of a LogNormalPH), says
            in a warning.

        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the weighted
            (pseudo) likelihood and ``covariance()``, behind every Wald
            bound, is the robust (sandwich) covariance, as R's
            ``survreg(..., weights = w, robust = TRUE)``; the
            likelihood-ratio bounds and the information criteria refuse,
            and the bootstrap bounds resample the units with their
            weights (see :doc:`/Weighted Data`).

        how : {'MLE', 'MOM', 'MPS'}, optional
            How the model is fitted. ``'MLE'`` (the default) is maximum
            likelihood. For a Weibull there are two more, for units
            that all failed at known ages above 0, with no window and no
            weights:

            - ``'MOM'``, moments: the coefficients make the ages, each over
              its fitted mean, 1 on average and unrelated to every
              covariate; the shape is from how much these ratios spread.
            - ``'MPS'``: the same coefficients; the baseline is that with
              the highest product of spacings of the ages brought to one
              value of the covariates.

            Both have one answer, found without a search or a start. Such a
            model has bounds by the bootstrap alone, which refits by the
            same method. See :doc:`/Regression Modelling with SurPyval`.

        Returns
        -------

        ParametricRegressionModel
            The fitted model.

        Examples
        --------

        >>> from surpyval import WeibullPH
        >>> from surpyval.datasets import load_tires_data
        >>> data = load_tires_data()
        >>> x = data['Survival'].values
        >>> c = data['Censoring'].values
        >>> Z = data[[
        ...     'Wedge gauge', 'Interbelt gauge', 'Peel force',
        ...     'Wedge gauge×peel force'
        ... ]].values
        >>> model = WeibullPH.fit(x=x, Z=Z, c=c)
        >>> model.summary()[["coef", "se(coef)", "p"]].round(4)
                                coef  se(coef)       p
        part         name
        baseline     alpha    0.2426    0.0814     NaN
                     beta    16.0578    3.9506     NaN
        coefficients coef_0  -9.1651    3.7237  0.0138
                     coef_1  -7.9986    2.8119  0.0044
                     coef_2 -27.5032    9.5366  0.0039
                     coef_3  18.3854    6.4222  0.0042
        >>> model = WeibullPH.fit(x=x, Z=Z, c=c, fixed={"beta": 15})
        >>> model.params.round(4)
        array([  0.2377,  15.    ,  -8.6283,  -7.6175, -25.9524,  17.2701])
        """
        return self._fit(x, Z, c, n, t, init, fixed, center, tl, tr, w, how)

    fit_from_df = how_from_df(DataFrameRegressionMixin.fit_from_df)

    def _fit_options(self) -> dict[str, Any]:
        return {
            "optimiser": optimise_ph,
            "reg_model": self._reg_model,
            "phi_bounds": self.phi_bounds,
            "phi_param_map": self.phi_param_map,
            "phi_init": self.phi_init,
            # Only the log-linear multiplier can be centred and reported at
            # Z = 0 (#463); a custom phi is centred only with center=True.
            "log_linear": self.phi is LogLinearPhi.phi,
        }

    def _penalised_link(self) -> CovariateLink:
        # The penalty is on the coefficients of exp(beta'Z); a custom phi's
        # parameters need not be coefficients at all.
        if self.phi is not LogLinearPhi.phi:
            raise ValueError(
                "A penalised fit needs the log-linear covariate function "
                "exp(beta'Z); this fitter has a custom phi, whose "
                "parameters are not one coefficient per covariate. Use "
                "PH(distribution) for a penalised fit."
            )
        return CovariateLink(self.phi_name, {}, self.phi)

    def _reg_model(self, pmap: dict[str, int]) -> CovariateLink:
        # Keep this fitter's possibly-custom phi (and its historical
        # serialisation name) rather than assuming log-linear.
        return CovariateLink(self.phi_name, pmap, self.phi)
