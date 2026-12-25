"""The fitted joint model from ``Copula.fit`` / ``Copula.from_params``."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt

from surpyval._bootstrap import (
    check_n_boot,
    jackknife_draws,
    kept_jackknife_fits,
    one_end_warning,
    warn_end_refits,
    warn_jackknife,
)
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.distribution import MultivariateDistribution
from surpyval.serialisation import SerialisableMixin, stamp_schema
from surpyval.univariate._refit_bounds import bca_bounds
from surpyval.univariate.information_criteria import (
    corrected_aic,
    ic_sample_size,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import (
    param_name,
    percentile_bounds,
    sf_link_bound,
    wald_bound_on_support,
    warn_wald_undefined,
)
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BCA_OFFERED,
    BOUNDS,
    PARAMETRIC_NOT_BUILT,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, warn_no_covariance
from surpyval.utils.ways_out import names_its_missing_bounds

from . import _bootstrap
from ._inference import (
    ParameterLayout,
    jacobian,
    joint_covariance,
    pseudo_likelihood_covariance,
    rank_pseudo_observations,
)

#: The largest finite float: the open ends of a likelihood-ratio search.
_FLOAT_MAX = float(onp.finfo(float).max)

#: The advice of a copula model's undefined Wald bound: the
#: profile-likelihood bound where the model has one, and the bootstrap.
_LR_OR_BOOT = (
    "use the profile-likelihood bound, `method='lr'`, or the case "
    "bootstrap, `method='bootstrap'`"
)
_BOOT_ONLY = "use the case bootstrap, `method='bootstrap'`"
# What a parameter that ran off (the t copula's ``nu``) did.
_RAN_OFF = (
    "where the t copula is the Gaussian copula and the likelihood no longer "
    "depends on it"
)

# Margin probabilities are kept strictly inside (0, 1), as in copula.py.
_U_CLIP = 1e-10
# The joint functions ``cb`` bounds ('R' and 'F' are the aliases of 'sf'
# and 'ff', as for the univariate models).
_CB_ON = ("sf", "R", "ff", "F")
# The bounds' methods: the Wald (delta-method) bound from the covariance,
# the profile-likelihood (likelihood-ratio) bound, and the percentile and
# BCa intervals of the case bootstrap.
_CB_METHODS = ("wald", "lr", "bootstrap", "bca")
_BOOT = "method='bootstrap'"
# The dependence measures with a bound.
_MEASURES = {"kendall_tau": "Kendall's tau", "spearman_rho": "Spearman's rho"}


@names_its_missing_bounds
class CopulaModel(
    ParameterBoundsMixin, SerialisableMixin, MultivariateDistribution
):
    """A fitted bivariate copula glued to two univariate margins.

    Attributes
    ----------
    copula : Copula
        The copula family.
    params : numpy.ndarray
        The fitted copula parameter(s) (empty for the independence copula).
    margins : list
        The fitted margin models (each exposes ``ff``/``df``/``qf``).
    k : int or None
        The number of parameters the fit estimated: the copula's plus those
        of every margin the fit estimated (all of them for ``how="MLE"``;
        under ``how="IFM"`` those passed as distributions, not a margin
        passed already fitted). ``None`` for ``from_params``.

    Examples
    --------
    ``Copula.fit`` and ``Copula.from_params`` return one:

    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Clayton
    >>> margins = [
    ...     Weibull.from_params([10, 2]),
    ...     Weibull.from_params([20, 3]),
    ... ]
    >>> model = Clayton.from_params([2.0], margins)
    >>> model
    Copula SurPyval Model
    =====================
    Copula    : Clayton
    Parameters: theta=2
    Margins   : Weibull, Weibull
    Fitted by : given
    >>> model.sf([[5, 15], [10, 20]]).round(4)
    array([0.624 , 0.2354])
    >>> round(float(model.kendall_tau()), 3)
    0.5
    """

    def __init__(
        self,
        copula: Any,
        params: npt.ArrayLike,
        margins: Any,
        data: Any = None,
        how: str = "given",
        k: int | None = None,
    ) -> None:
        self.copula = copula
        self.params = onp.atleast_1d(onp.asarray(params, dtype=float))
        self.margins = list(margins)
        self.data = data
        self.method = how
        self.k = k
        # The fitted negative log-likelihood and BIC's sample size, computed
        # on first use from ``data`` (or restored by ``from_dict``, which has
        # no data).
        self._neg_ll: float | None = None
        self._n_obs: float | None = None
        # What the fit reached, one of ``MAXIMUM_STATES``
        # (``surpyval.utils.no_maximum``), as its warnings say: set by the
        # fit; "not applicable" for a model built from its parameters,
        # "unknown" for one restored from a dict saved without it.
        self.maximum = "not applicable"
        # The most the log-likelihood of the fit's stages can be below
        # their maxima, added up, where each is proven (``"verified"``)
        self.maximum_gap: float | None = None
        # Which margins the fit estimated (all of them for ``how="MLE"``;
        # under IFM those passed as distributions, not already fitted):
        # the others are known, with no variance. Set by the fit.
        self._margins_estimated: tuple = (how == "MLE",) * len(self.margins)
        # The covariance of every parameter, copula's and margins' (see
        # ``covariance``): computed on first use, or restored by
        # ``from_dict``.
        self._covariance: npt.NDArray | None = None
        # How it was worked out: "information" (the joint Hessian),
        # "godambe" (the two stages' sandwich) or "rank" (the
        # pseudo-likelihood's, for empirical-CDF margins).
        self._covariance_method: str | None = None
        # The margins as the fit was given them (fitters, or models
        # already fitted), which the bootstrap refits with. Set by the fit.
        self._margin_specs: tuple | None = None
        # The last seeded bootstrap's refits (see ``_refits``).
        self._kept_refits: tuple | None = None
        # The jackknife refits of the BCa bounds (see ``_bca``).
        self._kept_jackknife: list | None = None

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: the copula family's
        ``parameter_names`` (``["theta"]``, ``["rho"]``, or ``[]`` for the
        independence copula). The margins' parameters are on the margins.
        """
        return list(self.copula.parameter_names)

    # -- internal ---------------------------------------------------------
    def _uv(
        self, x: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        x = onp.atleast_2d(onp.asarray(x, dtype=float))
        if x.shape[1] != 2:
            raise ValueError("x must have two columns (one per dimension)")
        u = onp.clip(self.margins[0].ff(x[:, 0]), _U_CLIP, 1 - _U_CLIP)
        v = onp.clip(self.margins[1].ff(x[:, 1]), _U_CLIP, 1 - _U_CLIP)
        return x, u, v

    def _copula_cdf(self, u: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
        if u.size == 0:
            # No points (scipy's multivariate normal refuses zero rows).
            return onp.empty(0)
        return onp.asarray(self.copula.cdf(u, v, *self.params))

    # -- joint survival interface ----------------------------------------
    @keeps_query_shape(point_ndim=1)
    def cdf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Joint CDF ``P(X_1 <= x_1, X_2 <= x_2)``."""
        _, u, v = self._uv(x)
        return self._copula_cdf(u, v)

    @keeps_query_shape(point_ndim=1)
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Joint survival ``P(X_1 > x_1, X_2 > x_2)``: the copula's upper
        quadrant, evaluated directly rather than as ``1 - u - v + C(u, v)``,
        which lost every digit where it is small (#619)."""
        _, u, v = self._uv(x)
        if u.size == 0:
            return onp.empty(0)
        return onp.asarray(self.copula._survival(u, v, *self.params))

    @keeps_query_shape(point_ndim=1)
    def pdf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Joint density ``c(F_1, F_2) f_1 f_2``."""
        x, u, v = self._uv(x)
        c = onp.asarray(self.copula.pdf(u, v, *self.params))
        f1 = onp.asarray(self.margins[0].df(x[:, 0]))
        f2 = onp.asarray(self.margins[1].df(x[:, 1]))
        return c * f1 * f2

    @keeps_query_shape(point_ndim=1)
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """Alias of :meth:`cdf` for consistency with surpyval naming."""
        return self.cdf(x)

    @keeps_query_shape(point_ndim=1)
    def conditional_cdf(
        self, x: npt.ArrayLike, given_dim: int = 0
    ) -> npt.NDArray:
        """``P(X_other <= x_other | X_d = x_d)`` -- the copula h-function.

        ``given_dim=0`` conditions on the first series, giving
        :math:`P(X_2 \\le x_2 \\mid X_1 = x_1)`; ``given_dim=1``
        conditions on the second. Any other value raises ``ValueError``
        (it used to be read silently as ``1``).
        """
        if given_dim not in (0, 1):
            raise ValueError(
                f"given_dim must be 0 or 1 (the series conditioned on), got "
                f"{given_dim!r}."
            )
        x, u, v = self._uv(x)
        if given_dim == 0:
            return onp.asarray(self.copula.du(u, v, *self.params))
        return onp.asarray(self.copula.dv(u, v, *self.params))

    # -- sampling ---------------------------------------------------------
    def random(
        self,
        size: int | tuple[int, ...],
        random_state: int | None = None,
    ) -> npt.NDArray:
        """Draw correlated samples: an array of shape ``(size, 2)`` for an
        integer ``size``, one row per draw, or ``(*size, 2)`` for a tuple
        (the two series on the last axis)."""
        shape: tuple[int, ...] = (
            (int(size),)
            if isinstance(size, (int, onp.integer))
            else tuple(size)
        )
        count = int(onp.prod(shape))
        # Draw flat, then shape: the margins' quantile functions and
        # ``column_stack`` treat a 2-D draw as extra columns, so a (2, 3)
        # request came back as (2, 6).
        u, v = self.copula.sample_uv(count, self.params, random_state)
        x1 = onp.asarray(self.margins[0].qf(u), dtype=float).ravel()
        x2 = onp.asarray(self.margins[1].qf(v), dtype=float).ravel()
        return onp.column_stack([x1, x2]).reshape(shape + (2,))

    # -- dependence summaries --------------------------------------------
    def kendall_tau(self) -> float:
        """Kendall's rank correlation implied by the fitted copula."""
        return self.copula.kendall_tau(*self.params)

    def spearman_rho(self) -> float:
        """Spearman's rank correlation implied by the fitted copula."""
        return self.copula.spearman_rho(*self.params)

    def tail_dependence(self) -> tuple:
        """The lower and upper tail-dependence coefficients
        ``(lambda_L, lambda_U)`` of the fitted copula."""
        return self.copula.tail_dependence(*self.params)

    # -- likelihood and information criteria ------------------------------
    def _has_likelihood(self) -> bool:
        # Fitted to data, or restored from a dict that stored the fit's
        # likelihood; not built by ``from_params``.
        return self.k is not None and (
            self.data is not None or self._neg_ll is not None
        )

    def _fitted_k(self) -> int:
        """The estimated-parameter count; raises for a model with no
        likelihood."""
        if self.k is None or not self._has_likelihood():
            raise ValueError(
                "The log-likelihood is only available for a model fitted to "
                "data with `fit`, not one built with `from_params`."
            )
        return self.k

    def neg_ll(self) -> float:
        """
        The negative log-likelihood of the fitted model: the full joint
        likelihood of the data it was fitted to, with each row's censoring
        (right, left, interval, per series), its truncation and its count
        ``n``, and the margins' densities for the observed entries. Raises
        ``ValueError`` for a ``from_params`` model.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> round(model.neg_ll(), 3)
        1729.371
        >>> model.k, round(model.aic(), 3)
        (5, 3468.741)
        """
        return self._fit_stats()[0]

    def _fit_stats(self) -> tuple[float, float]:
        """``(neg_ll, n_obs)``: the negative log-likelihood and BIC's sample
        size (see :meth:`bic`), computed from the data once (or restored by
        :meth:`from_dict`)."""
        self._fitted_k()
        if self._neg_ll is None or self._n_obs is None:
            dims = [
                self.copula._prepare_dim(
                    self.margins[d], *self.data.dimension(d)
                )
                for d in range(self.data.D)
            ]
            self._neg_ll = self.copula.neg_ll(self.params, dims, self.data.n)
            # The shared rule of every SurPyval BIC; a joint row counts
            # when any of its series failed. It was every row here.
            self._n_obs = ic_sample_size(self.data.c, self.data.n)
        return float(self._neg_ll), float(self._n_obs)

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood, ``-neg_ll()``."""
        return -self.neg_ll()

    def aic(self) -> float:
        """
        Akaike's information criterion, :math:`2k - 2\\ln L`, with ``k`` the
        number of estimated parameters (see the class docstring). Lower is
        better.
        """
        return 2.0 * self._fitted_k() + 2.0 * self.neg_ll()

    def bic(self) -> float:
        """
        The Bayesian information criterion, :math:`k \\ln N - 2\\ln L`, with
        ``N`` the number of joint observations (rows, weighted by ``n``) in
        which at least one series failed -- was observed exactly, or left-
        or interval-censored -- or, when no row has a failure, the number
        of rows. It is the sample size of every SurPyval BIC: a unit
        right-censored in every series adds nothing. Lower is better.
        """
        neg_ll, n_obs = self._fit_stats()
        return float(self._fitted_k() * onp.log(n_obs) + 2.0 * neg_ll)

    def aic_c(self) -> float:
        """
        The small-sample corrected AIC, ``aic() + (2k^2 + 2k) / (N - k -
        1)``, with the ``k`` of :meth:`aic` and the ``N`` of :meth:`bic`;
        ``nan`` where ``N <= k + 1`` (``corrected_aic``), as on every
        other model (#605).
        """
        _, n_obs = self._fit_stats()
        return corrected_aic(self.aic(), self._fitted_k(), n_obs)

    # -- uncertainty (#540) -----------------------------------------------
    def _parameter_layout(self) -> ParameterLayout:
        return ParameterLayout(self, self._margins_estimated)

    def _parameter_bounds(self) -> list:
        """``(lower, upper)`` of each copula parameter, in the order of
        ``parameter_names`` (as the regression and recurrent models give
        theirs): the space :meth:`param_cb`'s bounds stay inside."""
        return list(self.copula.bounds)

    def _joint_covariance(self) -> npt.NDArray:
        """The covariance of every parameter (see :meth:`covariance`),
        computed once; raises ``ValueError`` where the model has none."""
        if self._covariance is not None:
            return self._covariance
        if self.k is None:
            raise no_covariance_error(
                "it was built from its parameters with `from_params`, not "
                "fitted to data"
            )
        if self.data is None:
            raise no_covariance_error(
                "it was restored from a dictionary saved without one, and "
                "a restored model keeps no data to compute it from: refit "
                "the model for its standard errors and bounds"
            )
        if any(not hasattr(m, "dist") for m in self.margins):
            ranks = rank_pseudo_observations(self)
            if isinstance(ranks, str):
                raise ValueError(
                    "The model has no analytic parameter covariance: with a "
                    "non-parametric margin the fit is the semi-parametric "
                    "pseudo-likelihood estimator, whose rank-based variance "
                    "(Genest, Ghoudi and Rivest 1995) needs complete, "
                    "untied data and both margins the empirical CDF, and "
                    f"{ranks}. Use the case bootstrap, `method='bootstrap'` "
                    "(on `covariance`, `standard_errors`, `param_cb` and "
                    "`cb`)."
                )
            cov, _ = pseudo_likelihood_covariance(
                self._parameter_layout(), ranks
            )
            self._covariance_method = "rank"
        else:
            cov, _ = joint_covariance(
                self._parameter_layout(), self.data, self.method
            )
            self._covariance_method = (
                "information" if self.method == "MLE" else "godambe"
            )
        self._covariance = cov
        return cov

    def _refits(
        self,
        n_boot: Any,
        random_state: Any,
        method: str = "bootstrap",
        joint: bool = False,
    ) -> _bootstrap.Refits:
        """The case-bootstrap refits (warned of) for ``method``
        (``'bootstrap'`` or ``'bca'``, named in the refusal of a model
        with no data to resample; ``joint`` for a bound on a joint
        probability, whose Wald bound needs parametric margins). Those of
        the last integer seed are kept, so the bounds on several
        quantities from one seed refit once."""
        _bootstrap.check_resampled(
            self,
            method,
            wald=self._covariance is not None
            and not (
                joint and any(not hasattr(m, "dist") for m in self.margins)
            ),
        )
        key = (check_n_boot(n_boot), random_state)
        seeded = isinstance(random_state, (int, onp.integer)) and not (
            isinstance(random_state, bool)
        )
        if seeded and self._kept_refits is not None:
            kept_key, fits = self._kept_refits
            if kept_key == key:
                fits.warn()
                return fits
        fits = _bootstrap.refits(self, key[0], random_state)
        if seeded:
            self._kept_refits = (key, fits)
        fits.warn()
        return fits

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches'
        cache (its likelihood is a closure), rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region_kept", None)
        return state

    def _bca(
        self,
        value: Any,
        fits: _bootstrap.Refits,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The BCa interval (Efron 1987; Efron and Tibshirani 1993, ch.
        14) of ``value(model)`` over the case bootstrap's refits ``fits``,
        about the fit's own value, its acceleration from the jackknife over
        the same units (each row of count ``n`` left out once, standing
        for its ``n`` units: :func:`surpyval._bootstrap.jackknife_fits`),
        refitted once and kept; a count of its failed refits is warned on
        every call that reads them."""
        estimate = onp.asarray(value(self), dtype=float)
        draws = onp.array(
            [onp.asarray(value(m), dtype=float) for m in fits.models]
        ).reshape((len(fits.models),) + estimate.shape)
        rs = _bootstrap.resampling(self)
        kept = getattr(self, "_kept_jackknife", None)
        if kept is None:
            kept = kept_jackknife_fits(rs)
            self._kept_jackknife = kept
        warn_jackknife(kept)
        jack, weights = jackknife_draws(
            rs, lambda m: onp.ravel(value(m)), kept
        )
        # (the one-sided refits warning names the likelihood-ratio bound
        # where the model has one; else none in particular)
        alternative = "method='lr'" if self._lr_refusal() is None else None
        return bca_bounds(
            draws,
            estimate,
            jack,
            weights,
            alpha_ci,
            bound,
            alternative=alternative,
        )

    # -- the profile likelihood (#1636) -------------------------------------
    def _lr_refusal(self) -> tuple[str, str] | None:
        """``(why, use)`` where the model has no likelihood-ratio bound,
        else ``None``.

        The bound is the profile likelihood's (Cox and Hinkley 1974
        §9.3; Meeker and Escobar 1998 §8.3), over the joint likelihood
        of the copula and the margins (Joe 2014, ch. 5): it needs the
        data and a fit that maximised that likelihood. A fit with a
        non-parametric margin maximises a pseudo-likelihood of the
        ranks, whose likelihood-ratio statistic is not chi-squared
        (Genest, Ghoudi and Rivest 1995), and a two-stage (IFM) fit
        that estimated a margin does not maximise the joint likelihood
        (Joe 2005). An IFM fit whose margins were all given already
        fitted has the bound: its margins are known, and its copula
        stage is then the whole likelihood. So does the independence
        copula's: with no copula parameter the likelihood is the
        margins' product, and IFM's estimate is its maximum."""
        if self.k is None:
            return (
                "a model built from its parameters with `from_params` has "
                "no data, so no likelihood to profile",
                "a fit to data, `fit`, for it",
            )
        if self.data is None:
            return (
                "a model restored from a dictionary keeps no data, so no "
                "likelihood to profile",
                "a fit to the data for it",
            )
        if any(not hasattr(m, "dist") for m in self.margins):
            return (
                "with a non-parametric margin the fit maximises a "
                "pseudo-likelihood of the ranks, not a likelihood, and its "
                "likelihood-ratio statistic is not chi-squared (Genest, "
                "Ghoudi and Rivest 1995)",
                _BOOT,
            )
        if (
            self.method == "IFM"
            and self.params.size
            and any(self._margins_estimated)
        ):
            return (
                "the two-stage (IFM) estimate does not maximise the joint "
                "likelihood of the copula and the margins it estimated, so "
                "the likelihood-ratio statistic about it is not "
                "chi-squared (Joe 2005; Joe 2014, ch. 5)",
                "method='wald' (its Godambe covariance) or "
                "method='bootstrap', or refit with how='MLE' for the "
                "likelihood-ratio bound",
            )
        return None

    def _check_method(
        self,
        name: str,
        method: Any,
        refused: tuple[str, ...] = (),
        **refusals: Any,
    ) -> str:
        """``check_bound_method`` of a bound method with ``_CB_METHODS``,
        ``'lr'`` refused where the model has no profile likelihood
        (``_lr_refusal``) and ``refusals`` its other refusals.

        ``refused`` are the methods the check lets through that the
        bound method refuses itself afterwards (the Wald bound of ``cb``
        with a non-parametric margin). A refusal that would name the
        default then names the first method offered and not refused, so
        it never points to one that is refused in turn."""
        no_lr = self._lr_refusal()
        offered = tuple(m for m in _CB_METHODS if m != "lr" or no_lr is None)
        if refused:
            use = "method={!r}".format(
                next(m for m in offered if m not in refused)
            )
            refusals.setdefault(
                "bca", (f"method='bca' is offered by {BCA_OFFERED}", use)
            )
            refusals.setdefault(
                "exact",
                ("no closed-form (exact) interval is built for it", use),
            )
            refusals.setdefault(
                "parametric_bootstrap", (PARAMETRIC_NOT_BUILT, use)
            )
        if no_lr is None:
            return check_bound_method(self, name, method, offered, **refusals)
        return check_bound_method(
            self, name, method, offered, lr=no_lr, **refusals
        )

    def _no_wald_advice(self) -> str:
        """What to use where the Wald bound is undefined."""
        return _BOOT_ONLY if self._lr_refusal() else _LR_OR_BOOT

    def _lr_region(self) -> Any:
        """The likelihood the profile-likelihood bounds search (a
        ``LikelihoodRegion``, built once): the joint negative
        log-likelihood of the data in every entry of the parameter
        layout, the copula's and the margins' (``ParameterLayout``),
        with those the fit did not estimate held (a parameter fixed at
        fit time, a margin given already fitted, an offset) and the
        covariance as the searches' starting scale."""
        kept = self.__dict__.get("_lr_region_kept")
        if kept is not None:
            return kept
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        layout = self._parameter_layout()
        data = self.data
        weights = onp.asarray(data.n, dtype=float)

        def neg_ll(vector: npt.NDArray) -> float:
            # The family's own likelihood, as the fit's: inf outside its
            # space (a correlation matrix that is not positive definite)
            parts = layout.build(vector)
            if parts is None:
                return onp.inf
            theta, margins = parts
            dims = [
                layout.copula._prepare_dim(margins[d], *data.dimension(d))
                for d in range(data.D)
            ]
            try:
                with onp.errstate(all="ignore"):
                    value = layout.copula.neg_ll(theta, dims, weights)
            except onp.linalg.LinAlgError:
                return onp.inf
            return value if onp.isfinite(value) else onp.inf

        try:
            cov: npt.NDArray | None = self._joint_covariance()
        except ValueError:
            cov = None
        if cov is not None and layout.run_off.any():
            # Only the searches' scale: its own size for a parameter that
            # has run off and has no variance
            off = layout.run_off
            cov = onp.where(off[:, None] | off, 0.0, cov)
            cov[off, off] = layout.values[off] ** 2
        region = LikelihoodRegion(
            neg_ll,
            layout.values,
            layout.names,
            layout.bounds,
            set(onp.flatnonzero(~layout.estimated).tolist()),
            cov,
        )
        self.__dict__["_lr_region_kept"] = region
        return region

    def _lr_psi_bounds(
        self,
        psi: Any,
        at_estimate: float,
        alpha_ci: float,
        bound: str,
        ends: tuple[float, float],
    ) -> npt.NDArray:
        """The profile-likelihood bounds on the function ``psi`` of the
        full parameter vector (on its search scale, increasing in the
        quantity), ``at_estimate`` its value at the estimate: the
        estimate itself where every parameter is known."""
        region = self._lr_region()
        if not region._free():
            return onp.full(2 if bound == "two-sided" else 1, at_estimate)
        return profile_bounds(region, psi, alpha_ci, bound, ends=ends)

    @says_its_state
    def covariance(
        self,
        margins: bool = False,
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        The covariance of the fitted copula parameters, in the order of
        ``parameter_names``; with ``margins=True``, of every parameter of
        the model: the copula's, then each margin's in the order of that
        margin's own ``covariance()`` (the distribution's parameters,
        then a limited-failure ``p`` and a zero-inflation ``f0``).

        It is the inverse of the observed information, in the form the
        fit calls for:

        - ``how="MLE"``: the inverse of the Hessian of the joint negative
          log-likelihood in every parameter, the copula's and the margins'
          together.
        - ``how="IFM"``: the Godambe (sandwich) covariance of the two
          stages (Joe 2005), :math:`H^{-1} J H^{-T}`, where, with
          :math:`\\psi_i` the stacked score of row :math:`i` -- each
          margin's score in its own parameters, then the copula stage's
          score in the copula's -- :math:`H = -\\sum_i n_i \\partial
          \\psi_i / \\partial \\theta` (block triangular: a margin's score
          does not depend on the copula or the other margin) and
          :math:`J = \\sum_i n_i \\psi_i \\psi_i^T`. The copula stage's
          Hessian alone would treat the margins as known and understate
          the copula's variance (by about a fifth in standard error for
          a Clayton of Kendall's tau 0.5 with Weibull margins, 300 rows);
          the blocks of :math:`H` of the copula's score in the margins'
          parameters carry their uncertainty into it.

        The derivatives are central finite differences (the copula
        likelihood is not written for autograd). A margin's offset
        ``gamma``, a parameter fixed at fit time and every parameter of a
        margin passed to an IFM fit already fitted are known: zero row and
        column. A parameter on a bound of its space (an AMH ``theta`` of
        1) has no Wald variance: ``nan`` row and column; nor has the t
        copula's ``nu`` where it has run off to the Gaussian copula, and
        the other parameters' covariance is taken with it held, with a
        warning that names it. Where the
        information cannot be evaluated or inverted the estimated block
        is ``nan``, with a warning.

        A fit with both margins ``KaplanMeier`` on complete data with no
        tied values (no censoring, truncation or counts) is the
        maximum pseudo-likelihood estimate from the ranks, and its
        covariance is Genest, Ghoudi and Rivest's (1995): with :math:`s`
        the copula's score at the scaled ranks :math:`U_i = R_i / (n +
        1)`, :math:`B = -\\overline{\\partial s / \\partial \\theta}`
        and :math:`W_{ji}` the sum over the rows :math:`k` ranked at or
        above :math:`i` in margin :math:`j` of :math:`\\partial s /
        \\partial u_j (U_k)`, divided by :math:`n`, it is :math:`B^{-1}
        \\operatorname{cov}(s_i + W_{1i} + W_{2i}) B^{-T} / n`. The
        margins have no parameters, so it is the copula's alone.

        ``method="bootstrap"`` gives the sample covariance of the fits to
        ``n_boot`` resamples of the units instead (the case bootstrap:
        the margins and the copula are fitted again on each), for any
        fitted model.

        Raises a ``ValueError`` where the model has none: one built with
        ``from_params``, one restored from a dictionary saved without it,
        or, without ``method="bootstrap"``, a fit with a non-parametric
        margin that is not the rank-based one above (censored, truncated
        or tied data, a margin that is not ``KaplanMeier``, or one
        parametric margin).

        Parameters
        ----------
        margins : bool, optional
            Include the margins' parameters. Default ``False``.
        method : str, optional
            ``"wald"`` (the default, ``None``), the covariance of the fit
            as above, or ``"bootstrap"``.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.covariance().round(4)
        array([[0.0496]])
        >>> model.covariance(margins=True).shape
        (5, 5)
        """
        method = check_bound_method(
            self,
            "covariance",
            method,
            ("wald", "bootstrap"),
            lr="a likelihood-ratio search gives an interval, not a covariance",
            exact="no closed-form (exact) covariance exists for a copula fit",
        )
        n_cop = len(self.parameter_names)
        if method == "bootstrap":
            off = self._parameter_layout().run_off
            cov = self._refits(n_boot, random_state).covariance(off)
            if off.any():
                self._warn_ran_off(
                    off, "that of the refits, those where {it} ran off too"
                )
            return onp.array(cov if margins else cov[:n_cop, :n_cop])
        cov = self._joint_covariance()
        # (A parameter on a bound, or one that has run off, has no variance
        # by design.)
        layout = self._parameter_layout()
        if onp.isnan(
            onp.diag(cov)[~(layout.on_bound() | layout.run_off)]
        ).any():
            warn_no_covariance()
        if layout.run_off.any():
            self._warn_ran_off(layout.run_off, "taken at the value reached")
        return onp.array(cov if margins else cov[:n_cop, :n_cop])

    def _warn_ran_off(self, off: npt.NDArray, rest: str) -> None:
        """Warn that the parameters ``off`` ran off and have no variance;
        ``rest`` says what the others' covariance is."""
        names = [self._parameter_layout().names[i] for i in off.nonzero()[0]]
        many = len(names) > 1
        rest = rest.format(it="they" if many else "it")
        warnings.warn(
            f"No variance for {', '.join(map(repr, names))} (nan): "
            f"{'each' if many else 'it'} ran off to its limit, {_RAN_OFF}. "
            f"The other parameters' covariance is {rest}. Fit the Gaussian "
            "copula instead (in a vine, for that pair).",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @says_its_state
    def standard_errors(
        self,
        margins: bool = False,
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Standard errors of the fitted copula parameters (with
        ``margins=True``, of every parameter of the model): the square
        roots of the diagonal of :meth:`covariance`, in its order, with
        its ``method``, ``n_boot`` and ``random_state``
        (``method="bootstrap"`` for the case bootstrap's).

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull], how="MLE")
        >>> model.standard_errors().round(4)
        array([0.2215])
        """
        with onp.errstate(invalid="ignore"):
            return onp.sqrt(
                onp.diag(
                    self.covariance(
                        margins=margins,
                        method=method,
                        n_boot=n_boot,
                        random_state=random_state,
                    )
                )
            )

    def _wald_that_stays(self, name: str, given: dict) -> bool:
        """Which Wald bounds of a fit with no finite maximum are right all
        the same (``utils.wald_maximum``): those of a copula that ended at a
        law of its own, the Gaussian copula (a t copula's ``nu`` run off) or
        independence, whose covariance is taken with that parameter held and
        which gives no bound of it, in its own words."""
        apart = self.copula._at_independence(self.params)
        gone = self.copula._run_off(self.params)
        return bool(apart.all() or (gone.any() and not gone.all()))

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a copula parameter.

        The Wald bound from :meth:`covariance` (the joint information for
        ``how="MLE"``, the Godambe information for ``how="IFM"``, the
        rank-based covariance for ``KaplanMeier`` margins on complete
        data), formed
        on a scale on which the parameter's space is the whole line, as
        the univariate and regression models' are, so the bound stays
        inside it: the log of the distance from the bound for a parameter
        with one (a Clayton's ``theta > 0``, a Gumbel's ``theta >= 1``, a
        Student-t's ``nu``), the generalised logit for one in an interval
        (on ``(-1, 1)`` it is ``2 artanh(rho)``, Fisher's z, for a Gaussian
        or Student-t ``rho``), and the parameter itself for a Frank
        ``theta``. Where the bound does not exist -- the parameter is on a
        bound of its space, or its variance is not positive -- it is
        ``nan``, with a warning.

        ``method="lr"`` gives the profile-likelihood (likelihood-ratio)
        interval: the values of the parameter whose profile deviance, with
        every other parameter of the joint likelihood maximised out (the
        copula's and the margins'), is below the chi-squared critical
        value (Cox and Hinkley 1974 §9.3; Meeker and Escobar 1998 §8.3;
        Joe 2014, ch. 5). Where the deviance stays below it up to a bound
        of the parameter's space, that bound is the end. It needs a fit
        that maximised the joint likelihood: ``how="MLE"``, an IFM fit
        whose margins were all given already fitted, or the independence
        copula. An IFM fit that estimated a margin, a fit with a
        non-parametric margin (a pseudo-likelihood) and a model with no
        data refuse it, saying why and what to use.

        ``method="bootstrap"`` gives the percentile interval of the
        parameter over the fits to ``n_boot`` resamples of the units (the
        case bootstrap: margins and copula fitted again on each). It
        needs no covariance, so it is the bound of a fit with a
        non-parametric margin on censored, truncated or tied data, or
        with one parametric margin, where the Wald bound is refused.

        ``method="bca"`` gives Efron's bias-corrected and accelerated
        (BCa) interval of the same refits (Efron 1987; Efron and
        Tibshirani 1993, ch. 14): its bias correction from the share of
        refits below the estimate, its acceleration from the jackknife
        over the same units (the model refitted with each unit left out,
        once per row of count ``n``, standing for its ``n`` units).

        Parameters
        ----------
        name : str
            The parameter, one of ``parameter_names``.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        method : str, optional
            ``"wald"`` (the default), ``"lr"``, ``"bootstrap"`` or
            ``"bca"``.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array
            ``[lower, upper]`` for a two-sided bound, else the one bound.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.param_cb("theta").round(3)
        array([1.896, 2.774])

        The profile-likelihood interval of the joint fit:

        >>> joint = Clayton.fit(X, margins=[Weibull, Weibull], how="MLE")
        >>> joint.param_cb("theta", method="lr").round(3)
        array([1.885, 2.757])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_method("param_cb", method)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        warn_past_tested(alpha_ci, method)
        i = names.index(name)
        if method == "lr":
            return profile_bounds(self._lr_region(), name, alpha_ci, bound)
        if method == "bootstrap":
            fits = self._refits(n_boot, random_state)
            draws = fits.vectors()[:, i]
            warn_end_refits(draws, alpha_ci, bound)
            return onp.atleast_1d(percentile_bounds(draws, alpha_ci, bound))
        if method == "bca":
            fits = self._refits(n_boot, random_state, "bca")
            return onp.atleast_1d(
                self._bca(
                    lambda m: m._parameter_layout().values[i],
                    fits,
                    alpha_ci,
                    bound,
                )
            )
        var = float(self._joint_covariance()[i, i])
        if self._parameter_layout().run_off[i]:
            warn_wald_undefined(
                param_name(name),
                f"it ran off to its limit, {_RAN_OFF}",
                advice=(
                    "a fit with parametric margins and `how='MLE'` has a "
                    "likelihood-ratio bound, `method='lr'`"
                    if self._lr_refusal()
                    else "use the profile-likelihood bound, `method='lr'`"
                )
                + ", whose lower end is what the data say of it",
            )
            return onp.full(2 if bound == "two-sided" else 1, onp.nan)
        value = float(self.params[i])
        lower, upper = self.copula.bounds[i]
        if onp.isnan(var) and self._parameter_layout().on_bound()[i]:
            # Its place on the bound (or beside it, by less than counts),
            # not a variance, is why there is no bound: the warning says so.
            var = 0.0
            ends = [end for end in (lower, upper) if end is not None]
            value = float(min(ends, key=lambda end: abs(end - value)))
        advice = self._no_wald_advice()
        if self.copula._at_independence(self.params)[i]:
            advice += (
                f"; {name} = {float(self.params[i]):.6g} is the independence "
                f"end of the {self.copula.name} family's range, so the "
                "data's dependence is outside it: compare a family that "
                "covers it (Frank or Gaussian take either sign)"
            )
        return wald_bound_on_support(
            value,
            var,
            lower,
            upper,
            alpha_ci,
            bound,
            name,
            advice=advice,
        )

    @keeps_query_shape(point_ndim=1)
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the joint survival ``sf`` or the joint CDF
        ``ff`` at the points ``x``.

        The delta method with the covariance of every parameter of the
        model (:meth:`covariance` with ``margins=True``), so the margins'
        uncertainty is in the bound as well as the copula's, on the logit
        scale of the probability (as the univariate models' bounds are
        for a family with no probability-plot scale): it stays in
        ``(0, 1)``, and is formed from the probability and its complement
        each where it is the smaller, so it is accurate in both tails.
        Where the delta-method variance is not positive (the covariance is
        not positive definite, or a parameter is on a bound of its space)
        the bound is ``nan``, with a warning. A parameter at the
        independence end of its family (a Clayton's ``theta = 0``, a
        Gumbel's or Joe's 1) is held there: the bound is the independence
        copula's, with a warning that it does not count the uncertainty in
        the dependence. (With both margins known nothing else varies, and
        the bound is ``nan``.)

        ``method="lr"`` gives the profile-likelihood bound: the extremes
        of the probability over the likelihood region of every parameter,
        the copula's and the margins' (Meeker and Escobar 1998 §8.3.2),
        for the fits :meth:`param_cb` gives it for.

        ``method="bootstrap"`` gives the percentile interval of the
        probability over the fits to ``n_boot`` resamples of the units
        (the case bootstrap: margins and copula fitted again on each). A
        fit with a non-parametric margin has this bound only: a step
        margin has no parameter covariance to carry into a delta method,
        so ``method="wald"`` is refused there. ``method="bca"`` gives the
        BCa interval of the same refits, as :meth:`param_cb` describes.

        Parameters
        ----------
        x : array like
            The points ``(x_1, x_2)``: a pair, or one pair per row.
        on : {'sf', 'ff'}, optional
            The joint survival :math:`P(X_1 > x_1, X_2 > x_2)` (``'sf'``,
            the default, also ``'R'``) or the joint CDF :math:`P(X_1 \\le
            x_1, X_2 \\le x_2)` (``'ff'``, also ``'F'``). (The two are not
            complements of each other.)
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : {'two-sided', 'upper', 'lower'}, optional
            Defaults to two-sided.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The delta method (the default), the profile likelihood, or the
            case bootstrap's percentile or BCa interval.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array
            One row per point holding ``[lower, upper]`` for a two-sided
            bound, else the one bound per point.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.sf([[5, 15], [10, 20]]).round(4)
        array([0.6649, 0.2912])
        >>> model.cb([[5, 15], [10, 20]]).round(4)
        array([[0.6183, 0.7085],
               [0.2544, 0.331 ]])
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _CB_ON)
        check_option("bound", bound, BOUNDS)
        # (with a non-parametric margin the Wald bound is refused below,
        # so a refusal here names the bootstrap)
        stepped = self.k is not None and any(
            not hasattr(m, "dist") for m in self.margins
        )
        method = self._check_method(
            "cb", method, refused=("wald",) if stepped else ()
        )
        warn_past_tested(alpha_ci, method)
        x = onp.atleast_2d(onp.asarray(x, dtype=float))
        if x.shape[1] != len(self.margins):
            raise ValueError(
                "x must have two columns (one per dimension)"
                if len(self.margins) == 2
                else f"x must have {len(self.margins)} columns (one per "
                f"series), got {x.shape[1]}."
            )
        if x.shape[0] == 0:
            return onp.empty((0, 2) if bound == "two-sided" else (0,))
        joint = "sf" if on in ("sf", "R") else "ff"
        if method == "bootstrap":
            fits = self._refits(n_boot, random_state, joint=True)
            draws = onp.array(
                [
                    m._joint_at(x, joint, m.params, m.margins)[0]
                    for m in fits.models
                ]
            ).reshape(len(fits.models), x.shape[0])
            warn_end_refits(draws, alpha_ci, bound)
            return onp.asarray(percentile_bounds(draws, alpha_ci, bound))
        if method == "bca":
            fits = self._refits(n_boot, random_state, "bca", joint=True)
            return self._bca(
                lambda m: m._joint_at(x, joint, m.params, m.margins)[0],
                fits,
                alpha_ci,
                bound,
            )
        if method == "lr":
            return self._cb_lr(x, joint, alpha_ci, bound)
        if self.k is not None and any(
            not hasattr(m, "dist") for m in self.margins
        ):
            use = "Use the case bootstrap, `cb(x, method='bootstrap')`."
            if self.data is None:
                use = (
                    "Refit the model to its data, which one restored from a "
                    "dictionary does not keep, for the case bootstrap, "
                    "`cb(x, method='bootstrap')`."
                )
            raise ValueError(
                f"The Wald bound on the joint {joint} carries every "
                "margin's parameter covariance into a delta method, and a "
                f"non-parametric margin is a step function with none. {use}"
            )
        cov = self._joint_covariance()
        layout = self._parameter_layout()

        def value(vector: npt.NDArray) -> npt.NDArray:
            parts = layout.build(vector)
            if parts is None:
                return onp.full(x.shape[0], onp.nan)
            return self._joint_at(x, joint, *parts)[0]

        p_hat, complement = self._joint_at(
            x, joint, self.params, self.margins, complement=True
        )
        # Every entry that varies (the known ones have a zero variance; the
        # joint probability does not depend on one that has run off)
        varies = (onp.diag(cov) != 0) & ~layout.run_off
        # One at independence is held there, as it is for the others'
        # covariance: the bound is the independence copula's. With no other
        # that varies it would have no width, and there is no bound.
        apart = onp.zeros(layout.size, dtype=bool)
        apart[: self.params.size] = self.copula._at_independence(self.params)
        if (varies & apart).any() and (varies & ~apart).any():
            varies &= ~apart
            warnings.warn(
                f"The {self.copula.name} fit ended at independence, so the "
                f"Wald bound on {joint} takes the lives as independent and "
                "is too narrow where they are not: at a Kendall's tau of "
                "-0.3 a 95% bound covered 16% of the time (60 rows), and the "
                "bootstrap's little more, as its refits end there too. If "
                "the dependence is negative, fit a copula that has it (Frank "
                "or Gaussian).",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        entries = onp.flatnonzero(varies)
        var = onp.zeros(x.shape[0])
        if entries.size:
            with onp.errstate(all="ignore"):
                J = jacobian(
                    value, layout, entries, onp.sqrt(onp.abs(onp.diag(cov)))
                )
            sub = cov[onp.ix_(entries, entries)]
            var = onp.einsum("ij,jk,ik->i", J, sub, J)
            # Rounding can leave a zero variance a hair below zero.
            scale = onp.einsum("ij,jk,ik->i", abs(J), abs(sub), abs(J))
            var = onp.where((var < 0) & (var >= -1e-10 * scale), 0.0, var)
        bad = ~(var >= 0) & onp.isfinite(x).all(axis=1)
        if bad.any():
            warn_wald_undefined(
                f"{joint} at x = {x[bad].tolist()}",
                "its delta-method variance is negative or not finite, so "
                "the parameter covariance is not positive definite (a "
                "parameter is at or near a boundary of its space, or the "
                "likelihood is not regular there)",
                advice=self._no_wald_advice(),
            )
        with onp.errstate(invalid="ignore"):
            se = onp.sqrt(onp.where(var >= 0, var, onp.nan))
        assert complement is not None  # (asked for)
        if joint == "sf":
            return sf_link_bound(
                p_hat, se, alpha_ci, bound, "logit", complement, on="sf"
            )
        return sf_link_bound(
            complement, se, alpha_ci, bound, "logit", p_hat, on="ff"
        )

    def _cb_lr(
        self, x: npt.NDArray, joint: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The profile-likelihood bounds on the joint ``sf`` or ``ff`` at
        each point of ``x``: the extremes of the probability over the
        likelihood region of every parameter, the copula's and the
        margins' (Meeker and Escobar 1998 §8.3.2; ``profile_bounds``),
        searched on its logit (from the probability and its complement,
        as the Wald bound forms it), which the bounds do not depend on."""
        layout = self._parameter_layout()

        def logit_at(point: npt.NDArray, parts: tuple) -> float:
            params, margins = parts
            p, q = self._joint_at(point, joint, params, margins, True)
            assert q is not None  # (asked for)
            with onp.errstate(all="ignore"):
                return float(onp.log(p[0]) - onp.log(q[0]))

        rows = []
        for point in x:
            if not onp.isfinite(point).all():
                # (missing there only, without a warning, as the Wald
                # bound's)
                rows.append(
                    onp.full(2 if bound == "two-sided" else 1, onp.nan)
                )
                continue
            point = point[None, :]

            def psi(vector: npt.NDArray, at: npt.NDArray = point) -> float:
                parts = layout.build(vector)
                return onp.nan if parts is None else logit_at(at, parts)

            estimate = logit_at(point, (self.params, self.margins))
            rows.append(
                self._lr_psi_bounds(
                    psi,
                    estimate,
                    alpha_ci,
                    bound,
                    (-_FLOAT_MAX, _FLOAT_MAX),
                )
            )
        with onp.errstate(over="ignore"):
            out = 1.0 / (1.0 + onp.exp(-onp.array(rows, dtype=float)))
        return out if bound == "two-sided" else out[:, 0]

    def _joint_at(
        self,
        x: npt.NDArray,
        joint: str,
        params: Any,
        margins: list,
        complement: bool = False,
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """``(value, complement)`` of the joint ``sf`` or ``ff`` at the
        points ``x`` for the copula ``params`` and ``margins``. The
        complement (``None`` unless asked for) is from the margins, ``u +
        v - C`` for ``sf`` and ``s_1 + s_2 - S`` for ``ff``, so that it is
        accurate where it is small."""
        copula = self.copula
        with onp.errstate(all="ignore"):
            u = onp.clip(margins[0].ff(x[:, 0]), _U_CLIP, 1 - _U_CLIP)
            v = onp.clip(margins[1].ff(x[:, 1]), _U_CLIP, 1 - _U_CLIP)
            if joint == "sf":
                value = onp.asarray(copula._survival(u, v, *params), float)
                if not complement:
                    return value, None
                cdf = onp.asarray(copula.cdf(u, v, *params), dtype=float)
                return value, u + v - cdf
            value = onp.asarray(copula.cdf(u, v, *params), dtype=float)
            if not complement:
                return value, None
            s1 = onp.clip(margins[0].sf(x[:, 0]), _U_CLIP, 1 - _U_CLIP)
            s2 = onp.clip(margins[1].sf(x[:, 1]), _U_CLIP, 1 - _U_CLIP)
            survival = onp.asarray(copula._survival(u, v, *params), float)
            return value, s1 + s2 - survival

    # -- bounds on the dependence measures ---------------------------------
    @wald_needs_a_maximum
    def kendall_tau_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bound(s) on Kendall's tau of the fitted copula
        (:meth:`kendall_tau`).

        The measure is a function of the copula's parameters alone. For a
        family with one parameter it is monotone in it, so the bound is
        the parameter's (:meth:`param_cb`, with the same ``method``)
        carried through the measure: it stays in the family's range of
        the measure. For a family with more (the Student-t) the Wald
        bound is the delta method's from :meth:`covariance`, formed on
        Fisher's z, which keeps it in ``(-1, 1)``,
        ``method="lr"`` gives the profile-likelihood bound (the measure's
        extremes over the likelihood region, for the fits
        :meth:`param_cb` gives it for) and ``method="bootstrap"`` the
        percentile interval of the measure over the case bootstrap's
        refits. ``method="bca"`` gives the BCa interval of the measure
        itself over the same refits, for any family (its acceleration
        the jackknife's of the measure, as :meth:`param_cb` describes). A
        model with no dependence parameter (the independence copula) has
        the measure itself as its bound. For a Clayton, Gumbel, Frank or
        Joe copula of three or more series it is the bound on the one
        measure every pair of series shares.

        Parameters
        ----------
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        method : str, optional
            ``"wald"`` (the default), ``"lr"``, ``"bootstrap"`` or
            ``"bca"``.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array or float
            ``[lower, upper]`` for a two-sided bound, else the one bound
            as a number.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.kendall_tau_cb().round(3)
        array([0.487, 0.581])
        """
        check_alpha_ci(alpha_ci)
        return self._measure_cb(
            "kendall_tau", alpha_ci, bound, method, n_boot, random_state
        )

    @wald_needs_a_maximum
    def spearman_rho_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bound(s) on Spearman's rho of the fitted copula
        (:meth:`spearman_rho`), formed as :meth:`kendall_tau_cb` forms
        Kendall's tau's, with the same arguments.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.spearman_rho_cb().round(3)
        array([0.667, 0.768])
        """
        check_alpha_ci(alpha_ci)
        return self._measure_cb(
            "spearman_rho", alpha_ci, bound, method, n_boot, random_state
        )

    def _measure_cb(
        self,
        measure: str,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> Any:
        # [lower, upper], or the one bound as a number (as mean_cb's)
        ends = onp.atleast_1d(
            self._measure_ends(
                measure, alpha_ci, bound, method, n_boot, random_state
            )
        ).astype(float)
        return ends if bound == "two-sided" else ends[0]

    def _measure_ends(
        self,
        measure: str,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method(measure + "_cb", method)
        at = getattr(self.copula, measure)
        if hasattr(self.copula, "_shared_measure"):
            # (one measure for every pair of the series: a bound on it)
            at = self.copula._shared_measure(measure)
        value = onp.asarray(at(*self.params), dtype=float)
        if value.ndim:
            raise ValueError(
                f"{measure}_cb bounds the {measure} of a copula of two "
                f"series; this model's {measure}() is a matrix, one for "
                f"each pair of its {value.shape[0]} series. For a bound on "
                "one pair's dependence, use param_cb on that pair's "
                "parameter, or fit the pair alone as a bivariate copula "
                f"and use its {measure}_cb."
            )
        estimate = float(value)
        size = 2 if bound == "two-sided" else 1
        if self.params.size == 0:
            return onp.full(size, estimate)
        # (kendall_tau_cb and spearman_rho_cb ask through _measure_cb)
        warn_past_tested(alpha_ci, method, depth=2)
        if method == "bca":
            # The BCa interval of the measure itself (its acceleration is
            # the measure's jackknife, not the parameter's).
            fits = self._refits(n_boot, random_state, "bca")
            return onp.atleast_1d(
                self._bca(
                    lambda m: float(at(*m.params)), fits, alpha_ci, bound
                )
            )
        if self.params.size == 1:
            # Monotone in the one parameter: its bounds, carried through
            # (the lower one from the parameter's upper where the measure
            # falls as the parameter rises, as for a rotation by 90).
            name = self.parameter_names[0]
            kw = {
                "method": method,
                "n_boot": n_boot,
                "random_state": random_state,
            }
            if bound == "two-sided":
                at_ends = self.param_cb(name, alpha_ci, **kw)
            else:
                with one_end_warning():
                    at_ends = onp.array(
                        [
                            self.param_cb(name, alpha_ci, side, **kw)[0]
                            for side in ("lower", "upper")
                        ]
                    )
            if not onp.all(onp.isfinite(at_ends)):
                return onp.full(size, onp.nan)
            ends = onp.sort([float(at(float(end))) for end in at_ends])
            if bound == "two-sided":
                return ends
            return ends[:1] if bound == "lower" else ends[1:]
        if method == "bootstrap":
            fits = self._refits(n_boot, random_state)
            draws = onp.array([float(at(*m.params)) for m in fits.models])
            warn_end_refits(draws, alpha_ci, bound)
            return onp.atleast_1d(percentile_bounds(draws, alpha_ci, bound))
        n_cop = self.params.size
        if method == "lr":
            # Its extremes over the likelihood region, searched on
            # Fisher's z (the bounds do not depend on the scale).
            def psi(vector: npt.NDArray) -> float:
                with onp.errstate(all="ignore"):
                    return float(onp.arctanh(float(at(*vector[:n_cop]))))

            with onp.errstate(all="ignore"):
                z_hat = float(onp.arctanh(estimate))
            return onp.tanh(
                self._lr_psi_bounds(
                    psi, z_hat, alpha_ci, bound, (-_FLOAT_MAX, _FLOAT_MAX)
                )
            )
        cov = self._joint_covariance()
        layout = self._parameter_layout()
        entries = onp.flatnonzero(
            ((onp.diag(cov) != 0) & ~layout.run_off)[:n_cop]
        )
        with onp.errstate(all="ignore"):
            gradient = jacobian(
                lambda vector: onp.array([float(at(*vector[:n_cop]))]),
                layout,
                entries,
                onp.sqrt(onp.abs(onp.diag(cov))),
            )[0]
        var = float(gradient @ cov[onp.ix_(entries, entries)] @ gradient)
        return wald_bound_on_support(
            estimate,
            var,
            -1.0,
            1.0,
            alpha_ci,
            bound,
            _MEASURES[measure],
            advice=self._no_wald_advice(),
        )

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        """
        Serialise to a plain dictionary: the copula family, its
        parameter(s), the fit method and each margin's own ``to_dict``.
        The data is not stored, but for a fitted model the negative
        log-likelihood, parameter count and BIC's sample size are, so the
        restored model still reports ``neg_ll``/``aic``/``bic``. Restore
        with :meth:`from_dict` or ``surpyval.from_dict``. The parameter
        covariance is stored where the fit has one, under
        ``"covariance"``, with how it was worked out under
        ``"covariance_method"``: ``"information"`` (the joint Hessian of
        ``how="MLE"``), ``"godambe"`` (the two stages' sandwich of
        ``how="IFM"``) or ``"rank"`` (the pseudo-likelihood's, for
        ``KaplanMeier`` margins on complete data). A bootstrap's refits
        are not stored: they need the data.
        """
        margins = []
        for m in self.margins:
            margins.append(m.to_dict() if hasattr(m, "to_dict") else None)
        out: dict = {
            "parameterization": "copula",
            "copula": self.copula.name,
            "params": self.params.tolist(),
            "how": self.method,
            "margins": margins,
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self.copula.rotation:
            out["rotation"] = int(self.copula.rotation)
        if self._has_likelihood():
            # "_neg_ll", the key every model's dict stores it under (#605)
            out["_neg_ll"], out["ic_n"] = self._fit_stats()
            out["k"] = self._fitted_k()
        covariance = self._saved_covariance()
        if covariance is not None:
            # The key every model's dict stores it under (#605): the
            # restored model keeps its standard errors and bounds.
            out["covariance"] = covariance.tolist()
            # How it was worked out: "information", "godambe" or "rank".
            out["covariance_method"] = self._covariance_method
        out.update(self._saved_family())
        return stamp_schema(out)

    def _saved_family(self) -> dict:
        """Entries a family of more than two series saves over the
        bivariate copula's (none here); stamped with the rest."""
        return {}

    def _saved_covariance(self) -> npt.NDArray | None:
        """The covariance :meth:`to_dict` stores: the model's, where it
        has one (computed now if need be), else ``None``."""
        try:
            return self._joint_covariance()
        except ValueError:
            return None

    @classmethod
    def from_dict(cls, model_dict: dict) -> CopulaModel:
        """Rebuild a copula model from a :meth:`to_dict` dictionary."""
        import surpyval

        from .archimedean import AMH, Clayton, Frank, Gumbel, Independence, Joe
        from .elliptical import Gaussian, StudentT

        families = {
            c.name: c
            for c in (
                Independence,
                Clayton,
                Gumbel,
                Frank,
                Gaussian,
                Joe,
                AMH,
                StudentT,
            )
        }
        from ._nd_model import restored_family

        copula_name = model_dict["copula"]
        many = restored_family(model_dict)
        if many is not None:
            # (a copula of more than two series, and its model class)
            families[copula_name] = many
            if not issubclass(cls, many._model_cls()):
                cls = many._model_cls()
        if copula_name not in families:
            raise ValueError(
                f"Unknown copula family {copula_name!r}; expected one of "
                f"{sorted(families)}. A custom copula cannot be rebuilt "
                "from its name alone."
            )
        margins = []
        for i, m in enumerate(model_dict["margins"]):
            if m is None:
                raise ValueError(
                    f"Margin {i} was not serialisable (it has no `to_dict`), "
                    "so this copula model cannot be rebuilt."
                )
            margins.append(surpyval.from_dict(m))
        family: Any = families[copula_name]
        if many is None:
            family = family.rotated(model_dict.get("rotation", 0))
        model = cls(
            family,
            model_dict["params"],
            margins,
            data=None,
            how=model_dict.get("how", "given"),
            k=model_dict.get("k"),
        )
        model.maximum = restored_maximum(model_dict)
        model.maximum_gap = restored_gap(model_dict)
        if "covariance" in model_dict:
            size = len(model_dict["covariance"])
            model._covariance = onp.array(
                model_dict["covariance"], dtype=float
            ).reshape(size, size)
            # (A dict written before the key has a parametric fit's.)
            model._covariance_method = model_dict.get(
                "covariance_method",
                "information" if model.method == "MLE" else "godambe",
            )
        # Dicts written before the likelihood was stored have none; such a
        # model (like a ``from_params`` one) has no likelihood to report.
        # "neg_ll" is the key of a dict written before v0.23.
        key = "_neg_ll" if "_neg_ll" in model_dict else "neg_ll"
        if key in model_dict:
            model._neg_ll = float(model_dict[key])
            # Dicts written before "ic_n" stored the weighted row count,
            # the sample size BIC then used.
            model._n_obs = float(
                model_dict["ic_n"]
                if "ic_n" in model_dict
                else model_dict["n_obs"]
            )
        return model

    def __repr__(self) -> str:
        param_str = ", ".join(
            f"{n}={p:.4g}" for n, p in zip(self.parameter_names, self.params)
        )
        margin_names = [
            getattr(getattr(m, "dist", m), "name", "?") for m in self.margins
        ]
        family = self.copula.name
        if self.copula.rotation:
            family += f" (rotated {self.copula.rotation} degrees)"
        return (
            "Copula SurPyval Model"
            "\n====================="
            f"\nCopula    : {family}"
            f"\nParameters: {param_str if param_str else '(none)'}"
            f"\nMargins   : {', '.join(margin_names)}"
            f"\nFitted by : {self.method}"
        )
