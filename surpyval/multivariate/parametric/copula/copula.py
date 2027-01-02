"""Base copula and the censoring/truncation-aware joint likelihood.

A bivariate copula ``C(u, v; theta)`` links two uniform margins. With
real margins ``F_1, F_2`` and ``u = F_1(x_1)``, ``v = F_2(x_2)`` the joint
CDF is ``H(x_1, x_2) = C(F_1(x_1), F_2(x_2))``. Every censoring/truncation
type reduces to evaluating ``C`` and its partial derivatives at the
margin-transformed bounds -- so the whole likelihood is assembled from just
four primitives::

    C(u, v)              the copula CDF
    du = dC/du           the h-function P(V <= v | U = u)
    dv = dC/dv
    c  = d2C/du dv        the copula density

Each observed dimension contributes ``d/du`` (and its margin density);
each right/left/interval-censored dimension contributes a difference of
``C`` evaluated at its bounds. The per-dimension operators below make that
bookkeeping uniform across all 16 bivariate censoring combinations. A row
right- or left-censored in both dimensions is the copula's mass in a
quadrant, and one observed and one right-censored an h-function's
complement; those are evaluated directly by the family (``_quadrant``,
``_du_upper``, ``_dv_upper``), since as differences of ``C`` they lose
every digit where they are small (#619).
"""

from __future__ import annotations

import functools
import inspect
import itertools
import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd import elementwise_grad
from scipy.optimize import minimize, minimize_scalar

import surpyval.utils.boxed_numpy as np
from surpyval.multivariate.parametric.data import series_columns
from surpyval.univariate.parametric.fitters import (
    verified_maximum,
    verify_or_polish,
)
from surpyval.utils.dataframe import (
    call_fit,
    frame_column,
    frame_columns,
    require_frame,
)
from surpyval.utils.distribution_argument import (
    distribution_of,
    which_was_meant,
)
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    combined_gap,
    combined_maximum,
    fitted_anyway,
    maximum_warnings_quiet,
    no_maximum_refusal,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel

# Margin probabilities are kept strictly inside (0, 1): the Archimedean
# generators blow up at the boundary and the optimiser only ever needs
# interior values.
_U_CLIP = 1e-10
# Likelihoods, masses and densities are floored here before their log, so a
# zero gives a large finite negative log rather than -inf.
_LOG_FLOOR = 1e-300


#: The likelihood of a row with an interval is a difference of
#: probabilities, off by about 1e-16 times the parameter. Below the first of
#: these it is taken from the smaller of them, in logs
#: (``Copula._log_factor``, which costs more), or is not known where that has
#: lost its digits too; where the family has no such form it is not known
#: below the second.
_SMALL_DIFFERENCE, _LOST_DIFFERENCE = 1e-6, 1e-12

#: Why a fit whose row stands at that floor is not verified.
_BELOW_FLOATS = (
    "at it a row, or a truncation window, has a probability too small for "
    "floating point, so the likelihood there is not known. Another answer is "
    "likely to fit better: check that the row is right, or pass an `init` "
    "with weaker dependence"
)

#: A parameter this near a closed bound of its family is on it, where the
#: likelihood does not tell the two apart (``Copula._onto_closed_bounds``)
_ON_BOUND = 1e-8


def _log_density_of(margin: Any, x: Any) -> npt.NDArray:
    """The log of a margin's density at ``x``: where the density is too small
    for a float, the log hazard less the cumulative hazard, which are not;
    and ``_LOG_FLOOR``'s where that is not known either."""
    with onp.errstate(all="ignore"):
        density = onp.asarray(margin.df(x), dtype=float)
        out = onp.log(onp.clip(density, _LOG_FLOOR, None))
        lost = density <= _LOG_FLOOR
        if onp.any(lost) and hasattr(margin, "Hf") and hasattr(margin, "hf"):
            at = onp.asarray(x, dtype=float)[lost]
            logs = onp.log(onp.asarray(margin.hf(at), dtype=float))
            logs = logs - onp.asarray(margin.Hf(at), dtype=float)
            deep = onp.isfinite(logs) & (logs < onp.log(_LOG_FLOOR))
            out[lost] = onp.where(deep, logs, out[lost])
    return out


def _at_rows(params: Any, rows: npt.NDArray) -> Any:
    """``params`` for some of the rows: itself, but for a parameter with a
    value for each row (``RowTheta``), which is taken at ``rows``."""
    if not any(onp.ndim(p) for p in params):
        return params
    return [p[rows] if onp.ndim(p) else p for p in params]


def _describe(margin: Any) -> str:
    """A margin as the user wrote it: ``the string 'Weibull'``, ``the
    Weibull fitter``, ``a Parametric model``, ..."""
    if isinstance(margin, str):
        return f"the string {margin!r}"
    if isinstance(margin, type):
        return f"the class {margin.__name__}"
    if hasattr(margin, "fit"):
        name = getattr(margin, "name", None)
        if not isinstance(name, str):
            name = type(margin).__name__.rstrip("_")
        return f"the {name} fitter"
    return f"a {type(margin).__name__}"


def _check_margins(margins: Any, D: int, fitted_only: bool) -> list:
    """The ``margins`` of a copula fit (``fitted_only=False``: fitters or
    fitted models) or of ``from_params`` (fitted models), as a list of
    ``D``; anything else raises a ``ValueError`` saying what is expected
    (#663): a fitter's name as a string, a single fitter for both
    dimensions, or the wrong number used to fail inside numpy or with an
    ``AttributeError``."""
    example = (
        "[Weibull.from_params([10, 2]), LogNormal.from_params([2, 0.5])]"
        if fitted_only
        else "[Weibull, Weibull]"
    )
    if margins is None:
        raise ValueError(
            f"margins must be provided, one per dimension: e.g. {example}."
        )
    if isinstance(margins, str) or not isinstance(
        margins, (list, tuple, onp.ndarray)
    ):
        raise ValueError(
            f"margins must be a list of {D} margins, one per dimension (e.g. "
            f"{example}); got {_describe(margins)}."
        )
    margins = list(margins)
    if len(margins) != D:
        raise ValueError(
            f"A copula of {D} series needs {D} margins, one per dimension; "
            f"got {len(margins)}."
        )
    for d, margin in enumerate(margins):
        if isinstance(margin, str):
            named = f"surpyval.{distribution_of(margin) or margin}"
            instead = (
                f"a fitted model, e.g. {named}.from_params(...)"
                if fitted_only
                else f"the fitter itself ({named})"
            )
            raise ValueError(
                f"Margin {d} is {_describe(margin)}: pass {instead}, not "
                "its name."
            )
        is_model = all(
            callable(getattr(margin, a, None)) for a in ("ff", "df")
        )
        if fitted_only and not is_model:
            raise ValueError(
                f"Margin {d} is not a fitted univariate model (it needs `ff` "
                f"and `df`), but {_describe(margin)}; build one with e.g. "
                "`Weibull.from_params`."
            )
        # (a regression's margin is CopulaRegression's: a copula alone has
        # no covariates to give it)
        used = getattr(margin, "fit", getattr(margin, "ff", None))
        if (
            isinstance(margin, type)
            or not callable(used)
            or "Z" in inspect.signature(used).parameters
        ):
            raise ValueError(
                f"Margin {d} is {_describe(margin)}: each margin is a "
                "univariate fitter (e.g. surpyval.Weibull) or a fitted "
                "univariate model (with `ff` and `df`)."
                + which_was_meant(margin)
            )
    return margins


#: The dependence measures, which check their parameters against the
#: family's range (#664).
_DOMAIN_CHECKED = ("kendall_tau", "spearman_rho", "tail_dependence")


def _domain_checked(method: Callable[..., Any]) -> Callable[..., Any]:
    """``method`` (a dependence measure of the parameters) refusing a
    parameter outside the family's range: a Gumbel ``kendall_tau(0.5)``
    gave -1.0, a Clayton ``kendall_tau(-0.5)`` -0.333 (#664)."""

    @functools.wraps(method)
    def checked(self: Copula, *params: Any, **kwargs: Any) -> Any:
        self._check_domain(params, kwargs, method.__name__)
        return method(self, *params, **kwargs)

    checked._domain_checked = True  # type: ignore[attr-defined]
    return checked


@refuses_fit_bayes(
    "A copula",
    (
        "no Bayesian target is written for a copula: its parameters are the "
        "dependence's and every margin's, the margins are fitted first and "
        "held by default (how='IFM', a two-stage pseudo-likelihood whose "
        "posterior would leave their uncertainty out), and its censored "
        "likelihood is not one the Bayesian engines have been checked on"
    ),
    "Use fit and its bounds; each margin alone has a Bayesian fit "
    "(Weibull.fit_bayes).",
)
class Copula(ToldApart):
    """Bivariate copula family.

    Subclasses define :meth:`cdf` (and, for speed/stability, may override the
    partial derivatives, dependence measures and sampler). The fitting,
    likelihood and default autograd-based derivatives live here.
    """

    name: str = "Copula"
    #: How many axes of a ``MultivariateSurpyvalData`` the family takes:
    #: exactly two series. Data with any other number is refused.
    n_axes: int = 2
    #: Why a family of two series does not take more, and what to use
    #: instead, for the refusal of more (:meth:`_check_series`).
    _two_series_only: str | None = None
    # Parameter bounds in the same ``(low, high)`` form the univariate
    # fitters use, so ``bounds_convert`` can map them to unbounded space.
    bounds: tuple = ((0, None),)
    parameter_names: list[str] = ["theta"]
    #: The Frechet bounds the family reaches only as its parameter runs to
    #: a limit: ``+1`` the comonotone copula (perfect positive dependence),
    #: ``-1`` the countermonotone one, each mapped to that limit as the
    #: fit's warning names it (see :meth:`_warn_if_perfectly_dependent`).
    #: Empty for a family that is not known to reach either.
    dependence_limits: dict = {}
    #: The parameter values, on a bound of the family's range, at which it
    #: is the independence copula (Clayton's ``theta = 0``, Gumbel's and
    #: Joe's ``theta = 1``): a fit that ends there on data the family
    #: cannot model warns (#664).
    independence_at: dict = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A family's own dependence measures check their parameters too.
        for name in _DOMAIN_CHECKED:
            method = cls.__dict__.get(name)
            if callable(method) and not getattr(
                method, "_domain_checked", False
            ):
                setattr(cls, name, _domain_checked(method))

    def _check_domain(self, params: tuple, kwargs: dict, what: str) -> None:
        """Refuse a parameter of a dependence measure outside the family's
        range, naming the range (a value on a finite bound, the family's
        limit there, is accepted)."""
        names = list(self.parameter_names)
        values = list(params) + [
            kwargs[n] for n in names[len(params) :] if n in kwargs
        ]
        for name, value, (low, high) in zip(names, values, self.bounds):
            try:
                v = float(value)
            except (TypeError, ValueError):
                continue  # not a single number: the method's own business
            if not (
                onp.isnan(v)
                or (low is not None and v < low)
                or (high is not None and v > high)
            ):
                continue
            closed = name in self.closed_bounds
            lo = "(-inf" if low is None else f"{'[' if closed else '('}{low:g}"
            hi = (
                "inf)" if high is None else f"{high:g}{']' if closed else ')'}"
            )
            raise ValueError(
                f"{self.name} copula {what}: {name} = {v:g} is outside the "
                f"family's range, {name} in {lo}, {hi}."
            )

    def _check_series(self, series: int) -> None:
        """Refuse more than two series for a family that says why it takes
        only two."""
        if self._two_series_only is not None and series > 2:
            raise ValueError(
                f"{self!r} takes two series, got {series}: "
                f"{self._two_series_only}."
            )

    def _at_independence(self, params: Any) -> npt.NDArray:
        """Whether each parameter is at (within 1e-6 of) the bound of the
        family's range where it is the independence copula."""
        params = onp.atleast_1d(onp.asarray(params, dtype=float))
        out = onp.zeros(len(self.parameter_names), dtype=bool)
        for i, name in enumerate(self.parameter_names):
            if name in self.independence_at and i < params.size:
                at = float(self.independence_at[name])
                out[i] = abs(params[i] - at) <= 1e-6 * max(1.0, abs(at))
        return out

    def _run_off(self, params: Any) -> npt.NDArray:
        """Whether each parameter has run off to a limit where the
        likelihood no longer depends on it to working precision (the t
        copula's ``nu``): the covariance is then taken with it held."""
        return onp.zeros(len(self.parameter_names), dtype=bool)

    def _warn_if_at_independence(self, data: Any, theta: npt.NDArray) -> None:
        """Warn when a fit ends at the family's independence bound
        (#664): a Clayton, Gumbel or Joe copula on negatively dependent
        data. It is the constrained maximum -- a maximum on a bound of the
        parameter space, verified as the univariate fits' are -- but it
        says only that the family cannot model the data's dependence, and
        its standard error and Wald bound do not exist."""
        at = self._at_independence(theta)
        if not at.any():
            return
        from scipy.stats import kendalltau

        both = (data.c[:, 0] == 0) & (data.c[:, 1] == 0)
        tau = (
            float(kendalltau(data.x[both, 0], data.x[both, 1]).statistic)
            if both.sum() >= 3
            else onp.nan
        )
        params = ", ".join(
            f"{name} = {float(theta[i]):.4g}"
            for i, name in enumerate(self.parameter_names)
            if at[i]
        )
        base = getattr(self, "base", self)
        rotate = ""
        if base.rotatable and onp.isfinite(tau):
            turn = 90 if (tau < 0) == (self.rotation in (0, 180)) else 0
            rotate = f", or the {base.name} copula with rotation={turn}"
        observed = (
            f" (Kendall's tau of the fully observed pairs is {tau:.3g})"
            if onp.isfinite(tau)
            else ""
        )
        warnings.warn(
            f"The {self.name} copula fit ended at {params}, the bound of "
            "the family's range where it is the independence copula: the "
            f"data's dependence{observed} is outside what the family can "
            "model. The estimate is the independence copula, with no "
            "standard error or Wald bound; compare a family that covers "
            f"the data's dependence (Frank or Gaussian take either "
            f"sign{rotate}).",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def __repr__(self) -> str:
        return f"{self.name} copula"

    # -- the four copula primitives ---------------------------------------
    def cdf(self, u: Any, v: Any, *params: Any) -> Any:
        """The copula :math:`C(u, v)`; defined by each family."""
        raise NotImplementedError

    def du(self, u: Any, v: Any, *params: Any) -> Any:
        """``dC/du`` -- the h-function :math:`P(V \\le v \\mid U = u)`.

        The default differentiates :meth:`cdf` with autograd; override it
        when a closed form is known. ``u`` and ``v`` broadcast against each
        other, and the result has their common shape.
        """
        # autograd's elementwise gradient is the gradient of the *sum* of
        # the outputs, so it is only elementwise when each output depends on
        # its own input alone: broadcast first, or a scalar ``u`` with an
        # array ``v`` returned one summed derivative.
        u_b, v_b = _broadcast_pair(u, v)
        return elementwise_grad(lambda a: self.cdf(a, v_b, *params))(
            onp.asarray(u_b, dtype=float)
        )

    def dv(self, u: Any, v: Any, *params: Any) -> Any:
        """``dC/dv``, the h-function :math:`P(U \\le u \\mid V = v)`;
        ``u`` and ``v`` broadcast as for :meth:`du`."""
        u_b, v_b = _broadcast_pair(u, v)
        return elementwise_grad(lambda b: self.cdf(u_b, b, *params))(
            onp.asarray(v_b, dtype=float)
        )

    def pdf(self, u: Any, v: Any, *params: Any) -> Any:
        """``d2C/du dv`` -- the copula density. The default differentiates
        :meth:`du` with autograd; ``u`` and ``v`` broadcast as for
        :meth:`du`."""
        u_b, v_b = _broadcast_pair(u, v)
        return elementwise_grad(lambda b: self.du(u_b, b, *params))(
            onp.asarray(v_b, dtype=float)
        )

    # -- the other quadrants (#619) ----------------------------------------
    # A censored row's likelihood is the copula's mass in a quadrant at
    # ``(u, v)``, or an h-function's complement. Formed from ``C`` (as
    # ``1 - u - v + C`` for the upper quadrant) they are differences of
    # numbers near 1 where they are small -- under strong negative
    # dependence, below rounding -- so each family evaluates them directly
    # where it can; these defaults are the differences.

    #: Whether ``C(u, v) = C(v, u)``: then each quadrant's mirror image is
    #: the quadrant with its arguments swapped. True for every built-in
    #: family (a rotation by 90 or 270 degrees is not).
    exchangeable: bool = False

    def _survival(self, u: Any, v: Any, *params: Any) -> Any:
        """:math:`P(U > u, V > v) = 1 - u - v + C(u, v)`, the joint
        survival function of the copula (Nelsen 2006, section 2.6)."""
        return ((1.0 - v) - u) + self.cdf(u, v, *params)

    def _below_above(self, u: Any, v: Any, *params: Any) -> Any:
        """:math:`P(U \\le u, V > v) = u - C(u, v)`."""
        return u - self.cdf(u, v, *params)

    def _above_below(self, u: Any, v: Any, *params: Any) -> Any:
        """:math:`P(U > u, V \\le v) = v - C(u, v)`."""
        if self.exchangeable:
            return self._below_above(v, u, *params)
        return v - self.cdf(u, v, *params)

    def _du_upper(self, u: Any, v: Any, *params: Any) -> Any:
        """:math:`P(V > v \\mid U = u) = 1 - \\partial C / \\partial u`."""
        return 1.0 - self.du(u, v, *params)

    def _dv_upper(self, u: Any, v: Any, *params: Any) -> Any:
        """:math:`P(U > u \\mid V = v) = 1 - \\partial C / \\partial v`."""
        if self.exchangeable:
            return self._du_upper(v, u, *params)
        return 1.0 - self.dv(u, v, *params)

    def _quadrant(
        self, u: Any, v: Any, upper_u: bool, upper_v: bool, params: Any
    ) -> Any:
        """The copula's mass in a quadrant at ``(u, v)``: :math:`P(U
        \\lessgtr u, V \\lessgtr v)`, above ``u`` where ``upper_u`` (and
        likewise ``v``)."""
        if upper_u and upper_v:
            return self._survival(u, v, *params)
        if upper_u:
            return self._above_below(u, v, *params)
        if upper_v:
            return self._below_above(u, v, *params)
        return self.cdf(u, v, *params)

    # -- dependence measures (closed-form overrides preferred) ------------
    def kendall_tau(self, *params: float) -> float:
        """Kendall's tau.

        The default integrates :math:`\\tau = 1 - 4 \\int_0^1 \\int_0^1
        \\frac{\\partial C}{\\partial u} \\frac{\\partial C}{\\partial v}
        \\, du \\, dv` by Gauss-Legendre quadrature (400 nodes per margin:
        accurate to about 1e-10 at a tau of 0.5 and 1e-8 at 0.8, the
        integrand sharpening along the diagonal as the dependence grows);
        families with a closed form override it. It used to estimate tau
        from 50 000 simulated pairs, with an error near 1e-3.

        A parameter outside the family's range raises a ``ValueError``
        naming the range (a Gumbel's ``kendall_tau(0.5)`` used to give
        -1.0), as do :meth:`spearman_rho` and :meth:`tail_dependence`.
        """
        u, v, w = _quadrature_grid()
        du = onp.asarray(self.du(u, v, *params), dtype=float)
        dv = onp.asarray(self.dv(u, v, *params), dtype=float)
        return float(1.0 - 4.0 * onp.sum(w * du * dv))

    def spearman_rho(self, *params: float) -> float:
        """Spearman's rho.

        The default integrates :math:`\\rho_S = 12 \\int_0^1 \\int_0^1
        C(u, v) \\, du \\, dv - 3` by Gauss-Legendre quadrature (400 nodes
        per margin, accurate to about 1e-11 for the built-in families);
        families with a closed form override it. It used to estimate rho
        from 50 000 simulated pairs, which was up to 5e-3 off (Clayton,
        Gumbel).
        """
        u, v, w = _quadrature_grid()
        C = onp.asarray(self.cdf(u, v, *params), dtype=float)
        return float(12.0 * onp.sum(w * C) - 3.0)

    def tail_dependence(self, *params: float) -> tuple:
        """Lower/upper tail-dependence coefficients ``(lambda_L, lambda_U)``.

        Default ``(0.0, 0.0)`` (no tail dependence); families override.
        """
        return (0.0, 0.0)

    # -- sampling ---------------------------------------------------------
    def sample_uv(
        self,
        size: int,
        params: Any,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Draw ``(u, v)`` pairs by conditional inversion of the h-function.

        ``u`` is uniform; given ``u`` and a uniform ``w``, ``v`` solves
        ``dC/du(u, v) = w`` (a CDF in ``v``, hence monotone) by bisection.
        Override for families with a direct sampler (e.g. Gaussian).
        """
        rng = as_generator(random_state)
        u = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        w = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=size)
        v = self._invert_du(u, w, params)
        return u, v

    def _invert_du(
        self,
        u: npt.NDArray,
        w: npt.NDArray,
        params: Any,
        iters: int = 60,
    ) -> npt.NDArray:
        lo = onp.full_like(onp.asarray(u, dtype=float), _U_CLIP)
        hi = onp.full_like(lo, 1 - _U_CLIP)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            over = onp.asarray(self.du(u, mid, *params)) > w
            hi = onp.where(over, mid, hi)
            lo = onp.where(over, lo, mid)
        return 0.5 * (lo + hi)

    # -- likelihood primitives -------------------------------------------
    def _eval(
        self,
        u: Any,
        v: Any,
        diff_u: bool,
        diff_v: bool,
        params: Any,
    ) -> Any:
        # The upper end of a right-censored slot is exactly 1, where every
        # copula has C(1, v) = v and dC/dv(1, v) = 1 (and symmetrically):
        # those are used as they are, rather than the family's formula at
        # 1 - 1e-10, which was off by up to 1e-10 and for a family whose
        # CDF is an integral (the Student-t) cost three quarters of a
        # doubly right-censored row.
        u_one = not diff_u and bool(onp.all(onp.asarray(u) == 1.0))
        v_one = not diff_v and bool(onp.all(onp.asarray(v) == 1.0))
        if u_one or v_one:
            shape = onp.broadcast_shapes(onp.shape(u), onp.shape(v))
            if diff_u or diff_v:
                return onp.ones(shape)
            other = onp.ones(shape) if u_one and v_one else (v if u_one else u)
            return onp.broadcast_to(onp.asarray(other, dtype=float), shape)
        u = np.clip(u, _U_CLIP, 1 - _U_CLIP)
        v = np.clip(v, _U_CLIP, 1 - _U_CLIP)
        if diff_u and diff_v:
            return self.pdf(u, v, *params)
        if diff_u:
            return self.du(u, v, *params)
        if diff_v:
            return self.dv(u, v, *params)
        return self.cdf(u, v, *params)

    @staticmethod
    def _op_terms(code: int, upoint: Any, ulo: Any, uhi: Any) -> list:
        """Per-dimension operator: list of ``(coef, u_value, differentiate)``.

        Applying the tensor product of the two dimensions' operators to ``C``
        yields the row's likelihood (densities for observed dims are added
        separately by the caller).
        """
        if code == 0:  # observed -> differentiate this slot
            return [(1.0, upoint, True)]
        if code == -1:  # left censored -> value at u
            return [(1.0, upoint, False)]
        if code == 1:  # right censored -> C(.,1) - C(.,u)
            return [(1.0, onp.ones_like(upoint), False), (-1.0, upoint, False)]
        # interval censored -> C(.,uhi) - C(.,ulo)
        return [(1.0, uhi, False), (-1.0, ulo, False)]

    def _direct_likelihood(
        self, a: int, b: int, u0: Any, u1: Any, params: Any
    ) -> Any:
        """The copula factor of rows with censoring codes ``a``, ``b``
        evaluated directly, or ``None`` where it is a difference of the
        operators' terms (an interval, or an observed slot with a
        left-censored one).

        A right- or left-censored pair is a quadrant's mass (the upper
        quadrant for a doubly right-censored row, which was ``1 - u - v +
        C(u, v)``: noise, or the log floor, under strong negative
        dependence, #619), and an observed slot with a right-censored one
        an h-function's complement (which was ``1 - dC/du``).
        """
        if a in (-1, 1) and b in (-1, 1):
            return self._quadrant(u0, u1, a == 1, b == 1, params)
        if a == 0 and b == 1:
            return self._du_upper(u0, u1, *params)
        if a == 1 and b == 0:
            return self._dv_upper(u0, u1, *params)
        return None

    def _log_factor(
        self, a: int, b: int, ends0: tuple, ends1: tuple, params: Any
    ) -> Any:
        """The log of the copula factor of rows with censoring codes ``a``,
        ``b`` whose factor itself is past the range of a float, from a form
        in logs (``_scores.log_factor``): a row the copula all but rules
        out has a log-likelihood of -1e4 and less, and a floor under it
        made it cheap, and the fit follow the other rows. So did the
        rounding of a difference, for a row with an interval, which is
        taken here below ``_SMALL_DIFFERENCE``. ``ends0`` and
        ``ends1`` are each slot's ``(u, ulo, uhi)``. ``nan`` or ``None``
        where there is no such form, and the row keeps ``_LOG_FLOOR``
        (:meth:`_tail_is_known`)."""
        from surpyval.multivariate.parametric.copula._scores import log_factor

        if not any(onp.ndim(p) for p in params):
            return log_factor(self, a, b, ends0, ends1, params)
        # (a parameter for each row, ``RowTheta``: the forms in logs take one
        # number, and the rows that need them are few)
        out = onp.full(onp.shape(ends0[0]), onp.nan)
        values = onp.column_stack(
            [onp.broadcast_to(p, out.shape) for p in params]
        )
        each, of = onp.unique(values, axis=0, return_inverse=True)
        for i, value in enumerate(each):
            rows = onp.ravel(of) == i
            logs = log_factor(
                self,
                a,
                b,
                tuple(e[rows] for e in ends0),
                tuple(e[rows] for e in ends1),
                value,
            )
            if logs is None:
                return None
            out[rows] = logs
        return out

    def _operator_likelihood(
        self, a: int, b: int, d0: Any, d1: Any, mask: Any, params: Any
    ) -> Any:
        """The copula factor of the rows ``mask`` (codes ``a``, ``b``) as
        the tensor product of the two slots' operators applied to ``C``."""
        t0 = self._op_terms(a, d0["u"][mask], d0["ulo"][mask], d0["uhi"][mask])
        t1 = self._op_terms(b, d1["u"][mask], d1["ulo"][mask], d1["uhi"][mask])
        L = onp.zeros(int(mask.sum()))
        for coef0, u0, du0 in t0:
            for coef1, u1, du1 in t1:
                L = L + coef0 * coef1 * onp.asarray(
                    self._eval(u0, u1, du0, du1, params)
                )
        return L

    def _pair_loglik(
        self, params: Any, d0: Any, d1: Any, known: Any = None
    ) -> Any:
        """Per-row log-likelihood for two prepared dimensions ``d0, d1``.
        ``known``, a boolean array where given, is set to ``False`` for the
        rows that stand at the floor."""
        if "place" in d0 or "place" in d1:
            return self._past_the_ends(params, [d0, d1], known)
        c0, c1 = d0["c"], d1["c"]
        N = len(c0)
        ll = onp.zeros(N)

        for a in onp.unique(c0):
            for b in onp.unique(c1):
                mask = (c0 == a) & (c1 == b)
                if not mask.any():
                    continue
                L = self._direct_likelihood(
                    a, b, d0["u"][mask], d1["u"][mask], params
                )
                if L is None:
                    L = self._operator_likelihood(a, b, d0, d1, mask, params)
                logL = onp.log(onp.clip(L, _LOG_FLOOR, None))
                least = _SMALL_DIFFERENCE if 2 in (a, b) else _LOG_FLOOR
                lost = ~((L > least) & (L < onp.inf))
                if lost.any():
                    ends = [
                        tuple(d[k][mask][lost] for k in ("u", "ulo", "uhi"))
                        for d in (d0, d1)
                    ]
                    at = onp.flatnonzero(mask)[lost]
                    logs = self._log_factor(
                        a, b, ends[0], ends[1], _at_rows(params, at)
                    )
                    found = onp.zeros(int(lost.sum()), dtype=bool)
                    if logs is not None:
                        found = onp.isfinite(logs)
                        logL[lost] = onp.where(found, logs, logL[lost])
                    if known is not None:
                        least = 0.0
                        if 2 in (a, b):
                            least = (
                                _LOST_DIFFERENCE
                                if logs is None
                                else _SMALL_DIFFERENCE
                            )
                        L = onp.broadcast_to(L, mask[mask].shape)[lost]
                        gone = ~(found | (L > max(least, _LOG_FLOOR)))
                        known[at[gone]] = False
                if a == 0:
                    logL = logL + d0["logf"][mask]
                if b == 0:
                    logL = logL + d1["logf"][mask]
                ll[mask] = logL

        if d0["has_trunc"] or d1["has_trunc"]:
            ll = ll - self._trunc_logmass(params, d0, d1, known)
        if "windows" in d0 or "windows" in d1:
            from ._small_windows import IMPOSSIBLE

            self._small_windows(ll, params, d0, d1, known)
            if known is not None:
                known[ll <= IMPOSSIBLE] = False
        for d in (d0, d1):
            if "beside" in d:
                ll = ll + d["beside"]
        return ll

    def _past_the_ends(
        self, params: Any, dims: list, known: Any
    ) -> npt.NDArray:
        """:meth:`_rows_loglik` where a row of a series lies past a margin's
        scores (``_small_windows.at_the_ends``): the copula's part is worked
        out at two scores for that end, and a row is known where they agree.
        They do not for a copula whose dependence goes on into that tail,
        whose part depends on how far out the row is; the value is then, if
        lower, that next to the last score."""
        from ._small_windows import (
            AT_THE_ENDS,
            IMPOSSIBLE,
            LAST_SCORE,
            at_the_ends,
        )

        placed = onp.zeros(len(dims[0]["c"]), dtype=bool)
        share = onp.zeros(placed.shape)
        for d in dims:
            if "place" in d:
                placed |= d["place"] != 0
                share = share + d["share"]

        def at(end: float) -> npt.NDArray:
            ends = [at_the_ends(d, end) for d in dims]
            return onp.asarray(self._rows_loglik(params, ends, known))

        near, far = (at(end) for end in AT_THE_ENDS)
        agree = onp.abs(near - far) <= 1e-9 * onp.maximum(onp.abs(near), 1.0)
        apart = placed & ~agree
        if apart.any():
            last = at(LAST_SCORE)
            last = onp.where(last > IMPOSSIBLE, last, onp.nan)
            lowest = onp.fmin(onp.fmin(near, far), last)
            near = onp.where(apart, lowest, near)
        if known is not None:
            known[placed & (~agree | (share <= IMPOSSIBLE))] = False
        return near + share

    def _small_windows(
        self, ll: Any, params: Any, d0: Any, d1: Any, known: Any
    ) -> None:
        """Put into ``ll`` the rows with an interval, or a truncation
        window, that holds next to none of its margin, from the margins'
        logs (``_small_windows.py``)."""
        from ._small_windows import HELD, rows_loglik

        rows = onp.zeros(ll.shape, dtype=bool)
        for d in (d0, d1):
            if "windows" in d:
                rows |= d["small"]
        at = onp.flatnonzero(rows)
        if not at.size:
            return
        values = onp.column_stack(
            [onp.broadcast_to(p, ll.shape)[at] for p in params]
            or [onp.zeros(at.size)]
        )
        each, of = onp.unique(values, axis=0, return_inverse=True)
        for i, value in enumerate(each):
            own = at[onp.ravel(of) == i]
            found = rows_loglik(self, value[: len(params)], (d0, d1), own)
            here = ~onp.isnan(found)
            ll[own[here]] = found[here]
            if known is not None:
                known[own] = here & (found != HELD)

    def _boundary_cdf(self, u: Any, v: Any, params: Any) -> Any:
        """``C(u, v)`` with the boundary values every copula shares.

        ``C(0, v) = C(u, 0) = 0``, ``C(u, 1) = u`` and ``C(1, v) = v``.
        The truncation window's untruncated sides sit exactly on that
        boundary, where a family's formula can divide by zero (Clayton's
        ``u ** -theta`` at ``u = 0``); only interior points reach it.
        """
        u = onp.asarray(u, dtype=float)
        v = onp.asarray(v, dtype=float)
        u, v = onp.broadcast_arrays(u, v)
        zero = (u <= 0) | (v <= 0)
        u_one = u >= 1
        v_one = v >= 1
        interior = ~(zero | u_one | v_one)
        out = onp.where(v_one, u, onp.where(u_one, v, 0.0))
        out = onp.where(zero, 0.0, out)
        if interior.any():
            out = out.copy()
            out[interior] = onp.asarray(
                self.cdf(u[interior], v[interior], *params)
            )
        return out

    def _trunc_logmass(
        self, params: Any, d0: Any, d1: Any, known: Any = None
    ) -> Any:
        """Log copula mass over the per-row truncation rectangle.

        A row truncated on the left only, in both series, has the upper
        quadrant at its truncation points as its rectangle, which is
        evaluated directly (:meth:`_survival`, #619). ``known`` as for
        :meth:`_pair_loglik`."""
        ul0, ur0 = d0["ul"], d0["ur"]
        ul1, ur1 = d1["ul"], d1["ur"]
        upper = (ur0 >= 1.0) & (ur1 >= 1.0)
        mass = onp.empty(onp.shape(ul0))
        mass[upper] = self._boundary_survival(ul0[upper], ul1[upper], params)
        rest = ~upper
        ul0, ur0, ul1, ur1 = ul0[rest], ur0[rest], ul1[rest], ur1[rest]
        mass[rest] = (
            self._boundary_cdf(ur0, ur1, params)
            - self._boundary_cdf(ul0, ur1, params)
            - self._boundary_cdf(ur0, ul1, params)
            + self._boundary_cdf(ul0, ul1, params)
        )
        out = onp.log(onp.clip(mass, _LOG_FLOOR, None))
        lost = ~(mass > _LOG_FLOOR)
        if lost.any():
            found = onp.zeros(mass.shape, dtype=bool)
            above = lost & upper & (d0["ul"] > 0.0) & (d1["ul"] > 0.0)
            above &= (d0["ul"] < 1.0) & (d1["ul"] < 1.0)
            if above.any():
                ends = [(d["ul"][above],) * 3 for d in (d0, d1)]
                logs = self._log_factor(1, 1, ends[0], ends[1], params)
                if logs is not None:
                    found[above] = onp.isfinite(logs)
                    out[above] = onp.where(found[above], logs, out[above])
            lost &= ~found
        taken = self._closed_windows(out, params, d0, d1, known)
        if known is not None:
            known[lost & ~taken] = False
        return out

    def _closed_windows(
        self, out: Any, params: Any, d0: Any, d1: Any, known: Any
    ) -> npt.NDArray:
        """Put into ``out`` the log mass of the windows closed on the right
        in either series (and not open on both sides in the other): the
        four-term difference of the CDF is rounding where the mass is
        small, so each that is small is taken as the row of its codes is, an
        interval in a series closed on both sides. Returns which were."""
        taken = onp.zeros(out.shape, dtype=bool)
        codes = []
        for d in (d0, d1):
            low, high = d["ul"], d["ur"]
            starts, stops = low > 0.0, high < 1.0
            code = onp.where(stops, onp.where(starts, 2, -1), 1)
            code = onp.where(starts | stops, code, 0)
            codes.append(onp.where((low < 1.0) & (high > low), code, 0))
        for a in (-1, 1, 2):
            for b in (-1, 1, 2):
                if a == b == 1:
                    continue
                mask = (codes[0] == a) & (codes[1] == b)
                mask &= ~(out > onp.log(_SMALL_DIFFERENCE))
                if not mask.any():
                    continue
                taken |= mask
                ends = [
                    (d["ul" if c == 1 else "ur"][mask], d["ul"][mask])
                    + (d["ur"][mask],)
                    for c, d in ((a, d0), (b, d1))
                ]
                if 2 in (a, b):
                    logs = self._log_factor(a, b, ends[0], ends[1], params)
                    if logs is None:
                        mass = onp.exp(out[mask])
                        if known is not None:
                            known[mask] &= mass > _LOST_DIFFERENCE
                        continue
                else:
                    mass = onp.asarray(
                        self._quadrant(
                            ends[0][0], ends[1][0], a == 1, b == 1, params
                        )
                    )
                    logs = onp.log(onp.clip(mass, _LOG_FLOOR, None))
                    lost = ~(mass > _LOG_FLOOR)
                    if lost.any():
                        small = self._log_factor(
                            a,
                            b,
                            tuple(e[lost] for e in ends[0]),
                            tuple(e[lost] for e in ends[1]),
                            params,
                        )
                        logs[lost] = onp.nan if small is None else small
                found = onp.isfinite(logs)
                out[mask] = onp.where(found, logs, out[mask])
                if known is not None:
                    known[mask] &= found | (
                        out[mask] > onp.log(_SMALL_DIFFERENCE)
                    )
        return taken

    def _boundary_survival(self, u: Any, v: Any, params: Any) -> Any:
        """:math:`P(U > u, V > v)` with the boundary values every copula
        shares, as :meth:`_boundary_cdf`: ``1 - v`` at ``u = 0``, ``1 -
        u`` at ``v = 0`` and 0 at ``u = 1`` or ``v = 1``."""
        u = onp.asarray(u, dtype=float)
        v = onp.asarray(v, dtype=float)
        u_zero, v_zero = u <= 0, v <= 0
        one = (u >= 1) | (v >= 1)
        interior = ~(u_zero | v_zero | one)
        out = onp.where(u_zero, 1.0 - v, onp.where(v_zero, 1.0 - u, 0.0))
        out = onp.where(one, 0.0, out)
        if interior.any():
            out[interior] = onp.asarray(
                self._survival(u[interior], v[interior], *params)
            )
        return out

    # -- fitting ----------------------------------------------------------
    def _prepare_dim(
        self,
        margin: Any,
        x: Any,
        c: Any,
        xl: Any,
        xr: Any,
        tl: Any,
        tr: Any,
    ) -> dict:
        """Transform one dimension's data into copula (u-space) arrays.

        A non-parametric margin (e.g. a fitted ``KaplanMeier``) gives the
        semi-parametric pseudo-likelihood of Genest, Ghoudi and Rivest
        (1995): its step CDF is rescaled by ``N/(N+1)`` so the largest
        values stay inside the unit square, and it contributes no density
        term -- a step function has none, and the term would not depend
        on the copula parameter anyway.
        """
        from ._small_windows import from_the_start, with_model_windows

        semiparametric = _is_nonparametric(margin)
        if not semiparametric:
            x, c = from_the_start(margin, x, c, xl, xr)
        scale = 1.0
        if semiparametric:
            n_units = float(onp.max(getattr(margin, "r", [len(x)])))
            scale = n_units / (n_units + 1.0)
        u = onp.clip(
            scale * onp.asarray(margin.ff(x), dtype=float),
            _U_CLIP,
            1 - _U_CLIP,
        )
        # An interval may start at the edge of a margin's support (0 for a
        # LogNormal, whose ff takes log(0) = -inf on the way to the correct
        # value 0); that is not an error, so it is not reported as one.
        ulo = uhi = u
        if onp.any(onp.asarray(c) == 2):
            with onp.errstate(divide="ignore"):
                ulo = scale * onp.asarray(margin.ff(xl), dtype=float)
                uhi = scale * onp.asarray(margin.ff(xr), dtype=float)
        ulo = onp.clip(ulo, _U_CLIP, 1 - _U_CLIP)
        uhi = onp.clip(uhi, _U_CLIP, 1 - _U_CLIP)
        if semiparametric:
            logf = onp.zeros(onp.shape(u))
        else:
            logf = _log_density_of(margin, x)
        has_trunc = bool(onp.isfinite(tl).any() or onp.isfinite(tr).any())
        ul = scale * _ff_where_finite(margin, tl, 0.0)
        ur = onp.where(
            onp.isfinite(onp.asarray(tr, dtype=float)),
            scale * _ff_where_finite(margin, tr, 1.0),
            1.0,
        )
        out = {
            "c": onp.asarray(c, dtype=int),
            "u": u,
            "ulo": ulo,
            "uhi": uhi,
            "logf": logf,
            "ul": onp.clip(ul, 0.0, 1.0),
            "ur": onp.clip(ur, 0.0, 1.0),
            "has_trunc": has_trunc,
        }
        if semiparametric:
            return out
        return with_model_windows(out, margin, (x, xl, xr, tl, tr))

    def neg_ll(self, params: Any, dims: list, weights: npt.NDArray) -> float:
        """The copula-stage negative log-likelihood (used by the fit)."""
        ll = self._rows_loglik(params, dims)
        return -float(onp.sum(weights * ll))

    def _tail_is_known(self, params: Any, dims: list, weights: Any) -> bool:
        """Whether the likelihood of every counted row is known at
        ``params``: not a floor, put under a probability too small for a
        float where the family has no form of it in logs. A floor has no
        slope and is no likelihood, and says nothing of a maximum."""
        known = onp.ones(len(dims[0]["c"]), dtype=bool)
        with onp.errstate(all="ignore"):
            self._rows_loglik(params, dims, known)
        for d in dims:
            # (a density below the floor was taken in logs)
            known &= (d["c"] != 0) | (d["logf"] != onp.log(_LOG_FLOOR))
        return bool(onp.all(known | ~(onp.asarray(weights) > 0)))

    #: Nelder-Mead's options in the copula's own search (``_search_theta``);
    #: scipy's defaults for the bivariate families.
    _search_options: dict | None = None

    def _at_edge(self, theta: npt.NDArray) -> bool:
        """Whether the search's best point ``theta`` has reached an edge
        of the family where its likelihood can no longer be resolved, so
        that the search should stop there (``_StalledSearch``); a family
        with such an edge says so (the correlation matrix of an
        elliptical copula of three or more series), the others have
        none."""
        return False

    def _rows_loglik(self, params: Any, dims: list, known: Any = None) -> Any:
        """Each row's log-likelihood for the prepared dimensions ``dims``
        (a copula of more than two series has its own); ``known`` as for
        :meth:`_pair_loglik`."""
        return self._pair_loglik(params, dims[0], dims[1], known)

    def _model_cls(self) -> Any:
        """The class of the model a fit of this family returns."""
        from surpyval.multivariate.parametric.copula.copula_model import (
            CopulaModel,
        )

        return CopulaModel

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_cols: list[str],
        c_cols: list[str] | None = None,
        n_col: str | None = None,
        xl_cols: list[str] | None = None,
        xr_cols: list[str] | None = None,
        tl_cols: list[str] | None = None,
        tr_cols: list[str] | None = None,
        **fit_options: Any,
    ) -> Any:
        """Fit the copula and its margins to the columns of a
        :class:`pandas.DataFrame`.

        Each argument names, per dimension, the columns :meth:`fit` takes
        as arrays: ``x_cols=["a", "b"]`` reads the two series from columns
        ``a`` and ``b``. The names are those of the univariate
        ``fit_from_df`` (``Weibull.fit_from_df(df, x_col=..., c_col=...)``)
        with ``_cols`` for a list of columns, one per dimension
        (principle 21); every other :meth:`fit` option (``margins``,
        ``how``, ``init``) is passed to it unchanged.

        Parameters
        ----------
        df : pandas.DataFrame
            The data, one row per unit.
        x_cols : list of str
            The column of each dimension's values.
        c_cols : list of str, optional
            The column of each dimension's censoring flags. Defaults to
            every value observed.
        n_col : str, optional
            The column of row counts.
        xl_cols, xr_cols : list of str, optional
            The columns of each dimension's interval ends, where the
            censoring flag is 2.
        tl_cols, tr_cols : list of str, optional
            The columns of each dimension's left / right truncation.
        **fit_options
            Every other option of :meth:`fit`.

        Returns
        -------
        CopulaModel
            The model :meth:`fit` returns for the same arrays.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> df = pd.DataFrame(X, columns=["pump", "motor"])
        >>> model = Clayton.fit_from_df(
        ...     df, x_cols=["pump", "motor"], margins=[Weibull, Weibull]
        ... )
        >>> model.params.round(3)
        array([2.293])
        """
        df = require_frame(df)
        arrays, shape = series_columns(df, x_cols, c_cols, xl_cols, xr_cols)
        if n_col is not None:
            arrays["n"] = frame_column(df, n_col, "n_col")
        if tl_cols is not None or tr_cols is not None:
            lower = (
                onp.full(shape, -onp.inf)
                if tl_cols is None
                else frame_columns(df, tl_cols, "tl_cols", time=True).astype(
                    float
                )
            )
            upper = (
                onp.full(shape, onp.inf)
                if tr_cols is None
                else frame_columns(df, tr_cols, "tr_cols", time=True).astype(
                    float
                )
            )
            arrays["t"] = onp.stack([lower, upper], axis=-1)
        names = {k: f"{k}_cols" for k in ("x", "c", "xl", "xr")}
        names["n"] = "n_col"
        names["t"] = "tl_cols` / `tr_cols"
        return call_fit(self, arrays, names, fit_options)

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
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
        """Fit the copula and its margins to multivariate survival data.

        Parameters
        ----------
        x, c, n, t, xl, xr
            Multivariate survival data; see
            :class:`MultivariateSurpyvalData` for the accepted shapes.
            ``x`` can be a ``MultivariateSurpyvalData`` itself, with
            exactly two axes (a copula takes two series, ``n_axes``); the
            other data arguments are then left out.
        margins : sequence of length D
            Either surpyval distribution classes (e.g. ``surpyval.Weibull``)
            to be fitted, or already-fitted models exposing ``ff``/``df``.
            Under ``"IFM"`` a fitted model is used as it is. Under ``"MLE"``
            a fitted parametric model supplies the starting values and its
            configuration: it is re-estimated jointly with the copula with
            the same offset, limited-failure or zero-inflated option, and
            any parameters it was fitted with ``fixed`` stay at their
            values. A non-parametric margin (a class such as
            ``surpyval.KaplanMeier``, or a fitted non-parametric model) can
            only be used with ``"IFM"``: it gives the semi-parametric
            pseudo-likelihood estimator, and the likelihood and criteria
            then compare copula families with the same margins only.
        how : {"IFM", "MLE"}
            ``"IFM"`` (default) fits each margin independently then the
            single copula parameter (robust two-stage estimation).
            ``"MLE"`` jointly optimises copula parameter + margin parameters.
        init : array like, optional
            Starting value of the copula parameter(s) for the search, one per
            entry of ``parameter_names``, each strictly inside the family's
            ``bounds``. By default each family starts from its own guess
            (the built-in families match the empirical Kendall's tau).
        rotation : {0, 90, 180, 270}, optional
            Rotate the copula by this many degrees, in the convention of R's
            ``VineCopula`` (families 13, 23, 33 for the Clayton, ...):
            ``180`` is the survival copula, ``C(u, v) = u + v - 1 + C_0(1 -
            u, 1 - v)``, with the tail dependence moved to the other tail
            (a Clayton's to the upper tail, a Gumbel's or Joe's to the
            lower); ``90``, ``C(u, v) = v - C_0(1 - u, v)``, and ``270``,
            ``C(u, v) = u - C_0(u, 1 - v)``, give negative dependence with
            the family's shape, its tail in a corner where one series is
            short and the other long. The parameter keeps its own range
            (pyvinecopulib's convention; ``VineCopula`` writes it negated
            for 90 and 270). Only the Clayton, Gumbel and Joe copulas are
            rotated; for a radially symmetric family (Frank, Gaussian,
            Student-t) ``180`` is the family itself and ``90`` its negative
            parameter. Default 0, the family as it is.

        Returns
        -------
        CopulaModel
            The fitted model: the copula parameter(s) ``params`` and the
            fitted ``margins``, with the joint ``sf``/``cdf``/``pdf``,
            sampling, dependence measures and the likelihood-based
            ``log_likelihood``/``neg_ll``/``aic``/``bic``. Its
            ``maximum`` is ``"verified"`` where each stage of
            ``how="IFM"`` is proven to be at its own maximum: each margin
            fitted here, and the copula's parameter *with those margins*,
            which no other value beats by more than 1e-6 in the
            log-likelihood (``maximum_gap`` adds up the stages' own).
            It is not a statement about margins and copula together,
            which ``how="MLE"`` can fit better. The copula stage is proven
            for the Clayton, Gumbel, Joe, Frank and AMH copulas, their
            rotations and the Gaussian, on most data. A proof that would
            take more work than about that of the fit is given up, which
            leaves some fits, mostly with thousands of censored rows,
            ``"not proven"``.
            ``maximum`` is ``"not proven"`` when the search's answer only
            passes
            the package's check of a maximum (principle 13): the
            gradient of the negative log-likelihood in the check's scale
            (each parameter as the log of its distance from a one-sided
            bound, the logit between two, or as it is), each component
            times ``max(|u|, 1)`` and divided by the number of rows,
            below ``OPTIMUM_GTOL = 1e-4``, and a positive-definite
            Hessian. That puts the log-likelihood within about ``n *
            1e-8 / (2h)`` of the maximum, ``h`` the curvature per row in
            those scaled units, not every digit of the parameters on it
            (#1702).

        Raises
        ------
        NoFiniteMaximumError
            With ``how="IFM"``, where the likelihood is proven to have no
            maximum with these margins: every row observed in both series
            has exactly the same probability in each (or, for negative
            dependence, probabilities that add up to 1), or no row is
            observed in both and each is likeliest under perfect
            dependence.

        Warns
        -----
        UserWarning
            "No finite maximum" when the rows observed in both dimensions
            are perfectly dependent (Kendall's tau of +-1) and the family
            reaches that dependence only as its parameter runs to a limit:
            the returned parameter is then meaningless.
        UserWarning
            When the fit ends at the bound of the family's range where it is
            the independence copula (a Clayton, Gumbel or Joe copula on
            negatively dependent data): the family cannot model the data's
            dependence. The estimate is the constrained maximum
            (``maximum`` is "verified" where that is proven),
            with no standard error or Wald bound.

        Examples
        --------
        Simulate from a Clayton copula with Weibull margins, then recover
        it:

        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> X = Clayton.from_params([2.0], margins).random(300, random_state=0)
        >>> model = Clayton.fit(X, margins=[Weibull, Weibull])
        >>> model.params.round(3)
        array([2.293])
        >>> round(float(model.kendall_tau()), 3)
        0.534
        """
        if rotation:
            return self.rotated(rotation).fit(
                x,
                c=c,
                n=n,
                t=t,
                margins=margins,
                how=how,
                xl=xl,
                xr=xr,
                init=init,
            )
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
            check_axes,
        )

        if isinstance(x, MultivariateSurpyvalData):
            given = [
                k
                for k, v in (
                    ("c", c),
                    ("n", n),
                    ("t", t),
                    ("xl", xl),
                    ("xr", xr),
                )
                if v is not None
            ]
            if given:
                raise ValueError(
                    f"x is a MultivariateSurpyvalData, which holds the data: "
                    f"leave out {', '.join(given)} (they go in the data)."
                )
            data = x
        else:
            data = MultivariateSurpyvalData(x, c=c, n=n, t=t, xl=xl, xr=xr)
        self._check_series(data.D)
        check_axes(
            f"A {self.name} copula",
            data,
            self.n_axes,
            "two series" if self.n_axes == 2 else f"{self.n_axes} series",
        )
        margins = _check_margins(margins, data.D, fitted_only=False)

        check_option("how", how, ("IFM", "MLE"))
        if init is not None:
            init = self._check_init(init)

        margin_models = self._fit_margins(margins, data)
        gap: float | None = None
        if how == "IFM":
            self._refuse_if_it_runs_off(margin_models, data)
            theta, verified = self._search_theta(margin_models, data, init)
            searched = theta
            theta, gap = self._proven(margin_models, data, theta)
            if gap is not None:
                verified = True
            elif not onp.array_equal(searched, theta):
                # A likelier answer than the search's, not proven: it has to
                # pass the checks itself
                verified = self._passes_checks(margin_models, data, theta)
            # A margin passed already fitted is used as it is, so only the
            # margins fitted here count as estimated parameters.
            # A non-parametric margin has no parameter vector: the
            # criteria then count the copula's parameters only (and are a
            # pseudo-likelihood's, for comparing copula families with the
            # same margins).
            k = len(self.parameter_names) + sum(
                len(getattr(m, "params", ()))
                for m, given in zip(margin_models, margins)
                if hasattr(given, "fit") and not _is_nonparametric(m)
            )
        else:
            theta, margin_models, verified = self._fit_joint(
                margins, margin_models, data, init
            )
            # The joint search re-estimates every free margin parameter,
            # including an offset, cure or zero-inflation proportion.
            k = len(self.parameter_names) + sum(
                _JointMargin.n_free_of(m) for m in margin_models
            )

        dims = [
            self._prepare_dim(margin_models[d], *data.dimension(d))
            for d in range(data.D)
        ]
        known = bool(
            not onp.all(onp.isfinite(theta))
            or self._tail_is_known(theta, dims, data.n)
        )
        verified = verified and known

        # One warning per fit: perfect dependence explains any runaway,
        # and a likelihood with no maximum why the search was not
        # verified.
        fitted = [how == "MLE" or hasattr(m, "fit") for m in margins]
        if self._warn_if_perfectly_dependent(
            data, theta, dims, margin_models, fitted, how == "MLE"
        ):
            maximum = "no finite maximum"
        elif self._warn_if_no_maximum(margin_models, data, theta):
            maximum = "no finite maximum"
            self._warn_if_in_one_order(margin_models, data, theta, fitted)
        elif verified:
            maximum = reached(True, proven=gap is not None)
            self._warn_if_at_independence(data, theta)
            if not self._warn_if_nearly_perfect(data, theta, dims, fitted):
                self._warn_if_in_one_order(margin_models, data, theta, fitted)
        else:
            maximum = "unverified"
            if not self._warn_if_nearly_perfect(
                data, theta, dims, fitted, stopped=True
            ):
                highest = (
                    how == "IFM"
                    and not maximum_warnings_quiet()
                    and self._has_a_highest_point(dims, data.n, theta)
                )
                warn_unverified(
                    f"The {self.name} copula fit",
                    None if known else _BELOW_FLOATS,
                    known=(
                        "With these margins the likelihood has a highest "
                        "point, which the search may not have reached"
                        if known and highest
                        else None
                    ),
                )
        if how == "IFM":
            # The two-stage estimate is a maximum where each stage is: the
            # margins fitted here say what theirs reached (and warned).
            # With no parameter of its own the copula has no stage.
            stages = [
                SimpleNamespace(
                    maximum=getattr(m, "maximum", "not applicable"),
                    maximum_gap=getattr(m, "maximum_gap", None),
                )
                for m, given in zip(margin_models, margins)
                if hasattr(given, "fit")
            ]
            if self.parameter_names:
                stages.append(
                    SimpleNamespace(maximum=maximum, maximum_gap=gap)
                )
            maximum = combined_maximum(m.maximum for m in stages)
            gap = combined_gap(stages) if maximum == "verified" else None
        model = self._model_cls()(
            self, theta, margin_models, data=data, how=how, k=k
        )
        model.maximum, model.maximum_gap = maximum, gap
        # The margins this fit estimated (#540): under IFM a margin passed
        # already fitted is known, with no variance.
        model._margins_estimated = tuple(
            how == "MLE" or hasattr(given, "fit") for given in margins
        )
        # The margins as given, which a bootstrap refits with.
        model._margin_specs = tuple(margins)
        return model

    def _prepared(self, margin_models: list, data: Any) -> list:
        """Each dimension's data in the unit square (``_prepare_dim``), for
        the copula's likelihood as a function of its own parameters
        (``_small_windows.of_theta``)."""
        from ._small_windows import of_theta

        return [
            of_theta(self._prepare_dim(margin_models[d], *data.dimension(d)))
            for d in range(data.D)
        ]

    def _proven(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> tuple[npt.NDArray, float | None]:
        """``(theta, gap)``: the copula's parameters and, where it is proven
        that with these margins none are likelier by more than 1e-6, the
        most that any can be; otherwise ``None`` (``_proof.prove``). The
        parameters can move a little, to the top of their peak, or to a
        higher peak than the one the search found."""
        from surpyval.multivariate.parametric.copula import _proof

        if not _proof.covers(self) or theta.size != 1:
            return theta, None
        dims = self._prepared(margin_models, data)
        found = _proof.prove(self, dims, data.n, float(theta[0]))
        if found is None:
            return theta, None
        return onp.array([found.theta]), found.short_by

    def _passes_checks(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> bool:
        """Whether ``theta`` is a verified maximum for these margins, by the
        check of every fit (``verified_maximum``)."""
        dims = self._prepared(margin_models, data)

        def natural(params: npt.NDArray) -> float:
            return float(self.neg_ll(params, dims, data.n))

        n_obs = float(onp.sum(data.n))
        return bool(verified_maximum(natural, theta, self.bounds, n_obs))

    def _refuse_if_it_runs_off(self, margin_models: list, data: Any) -> None:
        """Refuse data on which, with these margins, the likelihood is
        proven to have no maximum (``_proof.runs_off``)."""
        if data.D == 2:
            self._refuse_rows_that_run_off(
                self._prepared(margin_models, data), data.n
            )

    def _refuse_rows_that_run_off(self, dims: list, weights: Any) -> None:
        """:meth:`_refuse_if_it_runs_off`, for two series' rows as they are
        prepared."""
        from surpyval.multivariate.parametric.copula import _existence, _proof

        if fitted_anyway() or not _proof.may_run_off(self):
            return
        way = _proof.runs_off(self, dims, weights)
        if way is None:
            way = _existence.mostly_tied(self, dims, weights)
        if way is None:
            return
        up = way.endswith("+")
        order = "the same order" if up else "opposite orders"
        limit = self.dependence_limits[1 if up else -1]
        if way.startswith("tied"):
            why = (
                "the rows, observed in both series, to which the margins give "
                + (
                    "one probability in the two"
                    if up
                    else "probabilities that add up to 1"
                )
                + " outnumber the others, and with nu small enough the "
                f"likelihood grows without bound as {limit}"
            )
        elif way.startswith("unbounded"):
            why = (
                f"in the rows observed in both, the two series are in exactly "
                f"{order}, and the margins give the "
                + (
                    "two values the same probability"
                    if up
                    else "two values probabilities that add up to 1"
                )
                + " in each, so the "
                f"likelihood grows without bound as {limit}"
            )
        else:
            why = (
                "no row is observed in both series, and every row is "
                f"likeliest where the two are in exactly {order}, which no "
                f"{self.name} copula has: the likelihood keeps rising as "
                f"{limit}"
            )
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                f"{self.name} copula",
                why,
                "Model one series as a function of the other if it is one; "
                "otherwise provide rows, observed in both series, that are "
                "not in that order",
            )
        )

    def _warn_if_no_maximum(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> bool:
        """A family whose likelihood can lack a finite maximum on data
        that are not perfectly dependent checks for it here (the Student-t
        copula's degrees of freedom), and says whether it warned; by
        default there is nothing to check."""
        return False

    def _warn_if_in_one_order(
        self,
        margin_models: list,
        data: Any,
        theta: npt.NDArray,
        fitted: list,
    ) -> None:
        """Warn of an estimate that perfect dependence could have given
        too (``fitted``: whether the fit estimated each margin): every row
        could lie on one curve of two of the series, and the fitted margins
        map one nearly onto the other, so that how nearly sets the parameter
        (Clayton 60 on ``x2 = log(x1)``). With both margins known the
        likelihood tells the two apart (#1931)."""
        from ._perfect import in_one_order

        signs = self.dependence_limits if self.n_axes == 2 else (1, -1)
        for i, j in itertools.combinations(range(self.n_axes), 2):
            if not (fitted[i] or fitted[j]):
                continue
            for sign in signs:
                if in_one_order(sign, data, i, j):
                    break
            else:
                continue
            both = onp.all(data.c[:, [i, j]] == 0, axis=1)
            order = "the same order" if sign > 0 else "opposite orders"
            warnings.warn(
                f"Series {i} and {j} are in {order} in every one of the "
                f"{int(onp.sum(data.n[both]))} rows that observe both, and no "
                "censored row says otherwise, so the data cannot tell their "
                "dependence from a perfect one. With margins fitted to the "
                f"same data the reported {self._reported(theta, i, j)} may "
                "say only how nearly those margins map one series onto the "
                "other, and its standard error does not allow for that. "
                f"If series {j} is a function of series {i}, model that "
                "relationship directly rather than with a copula; if not, "
                "pass margins fitted to other data.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
            return

    def _perfect_pairs(self) -> list:
        """The perfect dependences that the family only tends to: each the
        pairs of series, with the sign, that it takes together."""
        if self.n_axes == 2:
            return [[(0, 1, sign)] for sign in self.dependence_limits]
        pairs = itertools.combinations(range(self.n_axes), 2)
        return [[(i, j, 1) for i, j in pairs]]

    def _has_a_highest_point(
        self, dims: list, weights: Any, theta: npt.NDArray
    ) -> bool:
        """Whether that is proven, with these margins (``_existence``)."""
        from ._existence import copula_stage

        params = onp.asarray(theta, dtype=float)
        return copula_stage(self, dims, weights, params).exists is True

    def _warn_if_nearly_perfect(
        self,
        data: Any,
        theta: npt.NDArray,
        dims: list,
        fitted: list,
        stopped: bool = False,
    ) -> bool:
        """Warn of series that nearly determine each other: margins fitted to
        the data give them the same probabilities but for the accuracy of a
        fit, and the parameter says how nearly. ``stopped``: the search ended
        without a verified maximum. Returns whether the rows are so."""
        from ._perfect import nearly_on_the_line

        for pairs in self._perfect_pairs():
            if nearly_on_the_line(pairs, dims, data.n, fitted):
                break
        else:
            return False
        if maximum_warnings_quiet():
            return True
        i, j, sign = pairs[0]
        both = onp.all(data.c[:, [i, j]] == 0, axis=1)
        same = (
            "the same probability"
            if sign > 0
            else "probabilities that add up to 1"
        )
        lies = (
            "With these margins the likelihood has a highest point, and it "
            if self._has_a_highest_point(dims, data.n, theta)
            else "A highest point of the likelihood, if it has one, "
        )
        warnings.warn(
            f"Series {i} and {j} nearly determine each other: in every one "
            f"of the {int(onp.sum(data.n[both]))} rows that observe both, "
            f"the fitted margins give them {same}, as nearly as margins can "
            f"be fitted. {lies}lies at a dependence next to a "
            f"perfect one. The reported {self._reported(theta, i, j)} "
            + (
                "is where the search stopped, not a verified maximum, and "
                if stopped
                else ""
            )
            + "says only how nearly those margins map one series onto the "
            "other; the dependence measures and standard errors derived from "
            f"it mean little. If series {j} is a function of series {i}, "
            "model that relationship directly rather than with a copula; if "
            "not, pass margins fitted to other data.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return True

    def _reported(self, theta: npt.NDArray, i: int, j: int) -> str:
        """What the fit reports of the dependence of series ``i`` and ``j``,
        for a warning."""
        if self.n_axes != 2:
            return "dependence between them"
        return ", ".join(
            f"{name} = {value:.4g}"
            for name, value in zip(self.parameter_names, theta)
        )

    def _warn_if_perfectly_dependent(
        self,
        data: Any,
        theta: npt.NDArray,
        dims: list,
        margin_models: list,
        fitted: list,
        joint: bool,
    ) -> bool:
        """Warn when the likelihood grows without bound towards a perfect
        dependence, a Frechet bound the family reaches only in the limit of
        its parameter (#392).

        The criterion is on the data and the margins, not on the estimate
        (``_perfect.py``): every row seen in both series has the same
        probability in each (``u = v``, or ``u = 1 - v``), as with the
        non-parametric margins of two series in one order, or parametric
        ones fitted to data such as ``x2 = x1 / 2``, and no other row rules
        the dependence out. The search then stops wherever it gives up:
        Clayton theta 3.2e6, Frank 1.2e7, Gumbel 105.5 with a
        log-likelihood of inf, Gaussian rho at its cap of 0.9999. Where the
        margins are fitted with the copula (``joint``), they need only be able
        to do that.

        That the rows are in one order is not enough: two rows always are, or
        in the other, and with their margins held a row off the line makes the
        likelihood fall to nothing in the limit. Such a fit was told that it
        had no maximum, which it had. Returns whether it warned."""
        from ._perfect import runs_off

        for sign, limit in self.dependence_limits.items():
            if runs_off(sign, self, dims, margin_models, fitted, joint, data):
                break
        else:
            return False
        rows = int(onp.sum(data.n[onp.all(data.c == 0, axis=1)]))
        bound, kind, relation = (
            ("1", "comonotone", "increasing")
            if sign > 0
            else ("-1", "countermonotone", "decreasing")
        )
        params = ", ".join(
            f"{name} = {value:.4g}"
            for name, value in zip(self.parameter_names, theta)
        )
        margins = (
            "margins of these families can map one series onto the "
            "other in them, as near as a search can tell"
            if joint
            else "the margins map one series exactly onto the other in them"
        )
        warn_no_maximum(
            f"the {rows} row(s) observed in both dimensions are perfectly "
            f"{'concordant' if sign > 0 else 'discordant'} (Kendall's tau "
            f"= {bound}): {margins}, and the likelihood keeps increasing "
            f"towards the {kind} copula (a Frechet bound), which the "
            f"{self.name} family reaches only as {limit}",
            f"The reported {params} and the dependence measures derived "
            "from it are meaningless",
            (
                "hold the margins, fitted to more data than these rows "
                "(how='IFM'), or, if one variable is "
                if joint
                else "the data are perfectly dependent (one variable is "
            )
            + f"an {relation} function of the other"
            + (", " if joint else "): ")
            + "model that relationship directly rather than with a copula",
        )
        return True

    @takes_unit
    def from_params(self, params: Any, margins: Any, rotation: int = 0) -> Any:
        """
        Build a
        :class:`~surpyval.multivariate.parametric.copula.copula_model.CopulaModel`
        from a known parameter and margins, without fitting.

        Parameters
        ----------
        params : array like
            The copula parameter(s), e.g. ``[theta]`` (empty for the
            independence copula): one per entry of ``parameter_names``, each
            strictly inside the family's ``bounds`` (Gumbel's ``theta = 1``,
            the independence copula, is allowed too). Anything else raises
            ``ValueError``.
        margins : sequence of length 2
            Fitted (or ``from_params``) univariate models, one per
            dimension, each exposing ``ff`` and ``df``.
        rotation : {0, 90, 180, 270}, optional
            The rotation of the copula, as for :meth:`fit`.

        Returns
        -------
        CopulaModel
            The model, for evaluation and simulation.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton
        >>> margins = [
        ...     Weibull.from_params([10, 2]),
        ...     Weibull.from_params([20, 3]),
        ... ]
        >>> model = Clayton.from_params([2.0], margins)
        >>> round(float(model.kendall_tau()), 3)
        0.5
        """
        from surpyval.multivariate.parametric.copula.copula_model import (
            CopulaModel,
        )

        if rotation:
            return self.rotated(rotation).from_params(params, margins)
        if isinstance(margins, (list, tuple)):
            self._check_series(len(margins))
        params = self._check_params(params)
        margins = _check_margins(margins, 2, fitted_only=True)
        return CopulaModel(self, params, margins, data=None, how="given")

    #: Names of parameters whose finite bounds are themselves valid values
    #: (Gumbel's ``theta = 1`` is the independence copula). The fitter
    #: never reaches a bound, but ``from_params`` may be given one.
    closed_bounds: tuple = ()

    #: The rotation of the copula in degrees (see :meth:`rotated`): 0 for
    #: the family as it is.
    rotation: int = 0
    #: Whether :meth:`rotated` applies: the families whose rotations are
    #: new copulas (the asymmetric Archimedean ones).
    rotatable: bool = False

    def rotated(self, rotation: int) -> Copula:
        """The family rotated by ``rotation`` degrees (0, 90, 180 or 270),
        in R's ``VineCopula`` convention; see the ``rotation`` option of
        :meth:`fit`, which uses it. ``rotated(0)`` is the family itself.

        Examples
        --------
        >>> from surpyval.multivariate import Clayton
        >>> survival = Clayton.rotated(180)
        >>> survival.tail_dependence(2.0)
        (0.0, 0.7071067811865476)
        >>> Clayton.rotated(90).kendall_tau(2.0)
        -0.5
        """
        if rotation not in (0, 90, 180, 270):
            raise ValueError(
                f"rotation must be 0, 90, 180 or 270 degrees, got "
                f"{rotation!r}."
            )
        base = getattr(self, "base", self)
        if self.rotation:
            rotation = (self.rotation + rotation) % 360
        if rotation == 0:
            return base
        if not base.rotatable:
            raise ValueError(
                f"The {base.name} copula is not rotated: only the Clayton, "
                "Gumbel and Joe copulas are (a radially symmetric family is "
                "its own 180-degree rotation, and its 90-degree one is the "
                "family with the opposite dependence)."
            )
        cache = base.__dict__.setdefault("_rotations", {})
        if rotation not in cache:
            cache[rotation] = RotatedCopula(base, rotation)
        return cache[rotation]

    def _check_params(self, params: npt.ArrayLike) -> npt.NDArray:
        """Validate copula parameters given directly: one finite value per
        entry of ``parameter_names``, inside ``bounds``. An unchecked value
        silently gave a non-copula (a Clayton ``theta = -2`` has a negative
        density) or was clipped (a Gaussian ``rho = 1.5``)."""
        params = onp.atleast_1d(onp.asarray(params, dtype=float))
        if params.shape != (len(self.parameter_names),):
            raise ValueError(
                f"The {self.name} copula takes {len(self.parameter_names)} "
                f"parameter(s) {self.parameter_names}, got {params.tolist()}."
            )
        for name, value, (low, high) in zip(
            self.parameter_names, params, self.bounds
        ):
            closed = name in self.closed_bounds
            above = low is None or value > low or (closed and value == low)
            below = high is None or value < high or (closed and value == high)
            if not (onp.isfinite(value) and above and below):
                raise ValueError(
                    f"{self.name} copula parameter {name} = {value} is "
                    f"outside its bounds ({low}, {high})."
                )
        return params

    def _at_an_end(self, params: Any) -> npt.NDArray:
        """Whether each parameter is at an end of its family's range that
        is itself a copula of the family's: a closed one
        (``closed_bounds``, to within ``_ON_BOUND``) or independence
        (:meth:`_at_independence`). It has no Wald variance there."""
        params = onp.atleast_1d(onp.asarray(params, dtype=float))
        out = self._at_independence(params)
        for i, name in enumerate(self.parameter_names):
            if name in self.closed_bounds:
                for end in self.bounds[i]:
                    if end is not None:
                        out[i] |= abs(params[i] - end) <= _ON_BOUND * max(
                            1.0, abs(end)
                        )
        return out

    def _fit_margins(self, margins: Any, data: Any) -> list:
        models = []
        for d, margin in enumerate(margins):
            if not hasattr(margin, "fit"):
                models.append(margin)  # already a fitted model
                continue
            # Reuse the univariate fitter, honouring each margin's own
            # censoring. Interval entries (c == 2) are passed via xl/xr,
            # exactly as the univariate API expects.
            # Each margin is fitted with the rows' counts and its own
            # dimension's truncation window (a margin fitted without them
            # is biased, and the copula stage inherits the bias).
            xd, cd, xld, xrd, tld, trd = data._as_given(d)
            kwargs: dict = {"c": cd, "n": data.n}
            if onp.isfinite(tld).any():
                kwargs["tl"] = tld
            if onp.isfinite(trd).any():
                kwargs["tr"] = trd
            if (cd == 2).any():
                # surpyval mixes interval and point data in one 2-column x:
                # point rows have equal columns, interval rows carry [xl, xr].
                x2 = onp.column_stack(
                    [onp.where(cd == 2, xld, xd), onp.where(cd == 2, xrd, xd)]
                )
                models.append(margin.fit(x=x2, **kwargs))
            else:
                models.append(margin.fit(x=xd, **kwargs))
        return models

    def _bounds_transforms(self) -> tuple:
        from surpyval.univariate.parametric.fitters import bounds_convert

        param_map = {n: i for i, n in enumerate(self.parameter_names)}
        to_unbounded, to_bounded, const, _, _ = bounds_convert(
            None, self.bounds, None, param_map
        )
        return to_unbounded, to_bounded

    def _fit_theta(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The copula's parameters for the fitted margins (the second
        stage of IFM); see :meth:`_search_theta`."""
        return self._search_theta(margin_models, data, init)[0]

    def _search_theta(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, bool]:
        """``(theta, verified)``: the copula's parameters for the fitted
        margins, and whether they are a verified maximum
        (:meth:`_first_stage`)."""
        return self._first_stage(margin_models, data, init)[:2]

    def _first_stage(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, bool, list]:
        """:meth:`_search_theta`'s answer, and every top of the likelihood
        that was seen, the one that the search itself ended on first.

        The search is by Nelder-Mead in the unbounded space, and its answer
        verified as a maximum (principle 13; ``verified_maximum``, by
        central differences: the likelihood is not written for autograd).
        Nelder-Mead's tolerances are absolute, so an answer that is not
        verified is polished (``verify_or_polish``). A parameter on a bound
        of its family (the AMH's ``theta = 1``, a Clayton at its
        independence end) is a maximum there when the likelihood does not
        rise off it."""
        if not self.parameter_names:
            # (the independence copula: nothing to estimate)
            return onp.zeros(0), True, [onp.zeros(0)]
        dims = self._prepared(margin_models, data)
        to_unbounded, to_bounded = self._bounds_transforms()

        def obj(phi: npt.NDArray) -> float:
            params = to_bounded(phi)
            return self.neg_ll(params, dims, data.n)

        if init is None:
            init = self._init_theta(dims)
        # A start on (or outside) a bound maps to +-inf or NaN in the
        # unbounded space, from which Nelder-Mead never moves: the fit would
        # silently return the starting value. Refuse it instead (the
        # transform's own warning would only restate the error).
        with onp.errstate(divide="ignore", invalid="ignore"):
            start = onp.asarray(to_unbounded(init), dtype=float)
        if not onp.all(onp.isfinite(start)):
            raise ValueError(
                f"The starting value {onp.asarray(init).tolist()} of the "
                f"{self.name} copula is not strictly inside its bounds "
                f"{self.bounds}; pass `init` to fit."
            )
        # Towards a limit of the family (see
        # ``_warn_if_perfectly_dependent``) the likelihood overflows; the
        # search reads inf and nan correctly, so numpy's warnings about
        # them are noise (they were 230 raw warnings from a Gumbel fit).
        watch = _StalledSearch(obj, start.size, self._at_edge, to_bounded)
        with onp.errstate(all="ignore"):
            res = minimize(
                watch.objective,
                start,
                method="Nelder-Mead",
                options=self._search_options,
                callback=watch.callback,
            )
        theta = onp.asarray(to_bounded(res.x), dtype=float)
        n_obs = float(onp.sum(data.n))
        if not onp.isfinite(res.fun):
            return theta, False, [theta]

        def natural(params: npt.NDArray) -> float:
            return float(self.neg_ll(params, dims, data.n))

        # A parameter on a bound of the family where the likelihood is
        # highest (the AMH's theta = 1, a Clayton at its independence end)
        # is checked there (``verified_maximum``).
        theta = self._onto_closed_bounds(theta, natural)
        verified = verified_maximum(natural, theta, self.bounds, n_obs)
        if not verified:
            with onp.errstate(all="ignore"):
                res, _ = verify_or_polish(obj, res, n_obs, numerical=True)
            theta = self._onto_closed_bounds(
                onp.asarray(to_bounded(res.x), dtype=float), natural
            )
        # The search ends at the peak that it started on the side of; the
        # likelihood can be higher at another, or at the end of the range
        tops = [theta, *self._other_tops(theta, natural)]
        higher = self._highest(theta, natural, tops[1:])
        if higher is not None:
            theta, verified = higher, False
        if not verified:
            verified = verified_maximum(natural, theta, self.bounds, n_obs)
        return theta, verified, tops

    def _higher_elsewhere(
        self, theta: npt.NDArray, natural: Callable[..., float]
    ) -> npt.NDArray | None:
        """The likeliest of :meth:`_other_tops`, where that is likelier than
        ``theta``; else ``None``."""
        return self._highest(theta, natural, self._other_tops(theta, natural))

    @staticmethod
    def _highest(
        theta: npt.NDArray, natural: Callable[..., float], tops: list
    ) -> npt.NDArray | None:
        with onp.errstate(all="ignore"):
            best, at = natural(theta), None
            best -= 1e-9 * max(1.0, abs(best))
            for top in tops:
                value = natural(top)
                if value < best:
                    best, at = value, top
        return at

    def _other_tops(
        self, theta: npt.NDArray, natural: Callable[..., float]
    ) -> list:
        """The tops of the likelihood of the one parameter of the family, but
        for the one that ``theta`` is on, that a look along its range shows:
        of other peaks, and ends that belong to the range. None for a family
        of more than one parameter. An end that the range only tends to is no
        answer: where the likelihood rises to one, or past the last place
        looked at, that is left as it is."""
        if len(self.bounds) != 1:
            return []
        places = _along(self.bounds[0], bool(self.closed_bounds))

        def lost(value: float) -> float:
            """The negative log-likelihood, past every other where it is not
            known."""
            with onp.errstate(all="ignore"):
                found = natural(onp.array([value]))
            return found if onp.isfinite(found) else onp.inf

        here = lost(float(theta[0]))
        if not onp.isfinite(here):
            return []
        last = len(places) - 1
        values = onp.array([lost(at) for at in places])
        around = onp.r_[onp.inf, values, onp.inf]
        tops = []
        for i, at in enumerate(places):
            end = at in self.bounds[0]
            if not onp.isfinite(values[i]) or not (0 < i < last or end):
                continue
            if values[i] > min(around[i], around[i + 2]):
                continue
            if not end and (
                values[i] >= here and places[i - 1] < theta[0] < places[i + 1]
            ):
                # (the peak that the search ended on)
                continue

            def top_within(low: float, high: float) -> tuple:
                # (to all digits only where it can be the answer)
                size = max(1.0, abs(low), abs(high))
                for within in (1e-3, 1e-9):
                    found = minimize_scalar(
                        lost,
                        bounds=(low, high),
                        method="bounded",
                        options={"xatol": within * size},
                    )
                    if found.fun > here + 0.01:
                        break
                return found.fun, float(found.x)

            low, high = places[max(i - 1, 0)], places[min(i + 1, last)]
            found = [min((values[i], at), top_within(low, high))]
            if end:
                # A peak can be hidden between the two places before an end
                low, high = (1, 2) if i == 0 else (last - 2, last - 1)
                hidden = top_within(places[low], places[high])
                if hidden[0] < min(values[low], values[high]):
                    found.append(hidden)
            for _, top in found:
                moved = self._onto_closed_bounds(onp.array([top]), natural)
                if abs(moved[0] - theta[0]) > 1e-6 * max(1.0, abs(theta[0])):
                    tops.append(moved)
        return tops

    def _onto_closed_bounds(
        self, theta: npt.NDArray, natural: Callable[..., float]
    ) -> npt.NDArray:
        """``theta`` with each parameter that has a closed bound
        (``closed_bounds``) and lies within ``_ON_BOUND`` of it moved onto
        it, where the likelihood there is no lower, beyond its rounding.
        The search's map reaches a finite bound only where its ``tanh``
        rounds to 1, so whether a fit at the bound returned the bound
        itself or a value a few ulps inside it depended on where
        Nelder-Mead stopped (the AMH's ``theta = 1`` was
        ``0.9999999999999996`` with scipy 1.18, #1812). Inside it by so
        little no difference can be taken, and the fit had no standard
        errors, not even its other parameters' (#1814)."""
        out = onp.array(theta, dtype=float)
        for i, (name, (low, high)) in enumerate(
            zip(self.parameter_names, self.bounds)
        ):
            if name not in self.closed_bounds:
                continue
            for bound in (low, high):
                if bound is None or out[i] == bound:
                    continue
                if abs(out[i] - bound) > _ON_BOUND * max(1.0, abs(bound)):
                    continue
                moved = out.copy()
                moved[i] = bound
                with onp.errstate(all="ignore"):
                    here = natural(out)
                    if natural(moved) <= here + 1e-12 * max(1.0, abs(here)):
                        out = moved
        return out

    def _fit_joint(
        self,
        margins: Any,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple:
        # Start from the IFM solution, then refine copula + margin params
        # jointly. Each margin is rebuilt from its parameter vector at every
        # step with the configuration it was fitted with (offset,
        # limited-failure or zero-inflated, and any fixed parameters kept
        # at their values); rebuilding a plain distribution of its family
        # silently dropped all of that.
        joint = [
            _JointMargin(margin_models[d], data, d) for d in range(data.D)
        ]
        if type(self)._search_theta is Copula._search_theta:
            tops = self._first_stage(margin_models, data, init)[2]
        else:
            tops = [self._fit_theta(margin_models, data, init)]
        n_cop = len(self.parameter_names)
        splits = onp.cumsum([j.n_free for j in joint])[:-1]
        to_unbounded, to_bounded = self._bounds_transforms()

        def unpack(phi: npt.NDArray) -> tuple:
            theta = to_bounded(phi[:n_cop])
            parts = onp.split(phi[n_cop:], splits)
            return theta, [j.build(part) for j, part in zip(joint, parts)]

        def obj(phi: npt.NDArray) -> float:
            theta, models = unpack(phi)
            if any(m is None for m in models):
                return onp.inf  # a margin parameter left its bounds
            dims = [
                self._prepare_dim(models[d], *data.dimension(d))
                for d in range(data.D)
            ]
            return self.neg_ll(theta, dims, data.n)

        def start_at(theta: npt.NDArray, rest: list) -> npt.NDArray:
            # The two-stage estimate may sit on a closed bound (the AMH's
            # theta = 1, where the search's transform saturated), which the
            # unbounded space cannot hold: the joint search starts just inside.
            with onp.errstate(divide="ignore", invalid="ignore"):
                start = onp.asarray(to_unbounded(theta), dtype=float)
            if not onp.all(onp.isfinite(start)):
                start = onp.asarray(
                    to_unbounded(self._just_inside(theta)), dtype=float
                )
            return onp.concatenate([start, *rest])

        def climbed(start: npt.NDArray) -> tuple:
            """Where the search from ``start`` ends, whether that is a
            verified maximum, its parameters, and the copula's likelihood
            there with its margins held."""
            with onp.errstate(all="ignore"):  # as in ``_fit_theta``
                res = minimize(
                    obj,
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-6},
                )
                # Accepted as a maximum only where it is one (principle 13),
                # polished where it is not, as in ``_search_theta``.
                verified = False
                if onp.isfinite(res.fun):
                    res, verified = verify_or_polish(
                        obj, res, float(onp.sum(data.n)), numerical=True
                    )
            theta, models = unpack(res.x)
            theta = onp.asarray(theta, dtype=float)
            if any(m is None for m in models):
                return res, verified, theta, models, None
            dims = [
                self._prepare_dim(models[d], *data.dimension(d))
                for d in range(data.D)
            ]

            def natural(params: npt.NDArray) -> float:
                return float(self.neg_ll(params, dims, data.n))

            theta = self._onto_closed_bounds(theta, natural)
            return res, verified, theta, models, natural

        def lost(end: tuple) -> float:
            """The negative log-likelihood where a climb ended."""
            value = onp.inf if end[4] is None else end[4](end[2])
            return value if onp.isfinite(value) else onp.inf

        # Which of the tops that were seen with the margins held is the best
        # once they move as well only a climb from each says
        rest = [j.start for j in joint]
        ends = [climbed(start_at(theta, rest)) for theta in tops]
        best = ends[0]
        for end in ends[1:]:
            # (as good is not better: the first stage's own stays)
            if lost(end) < lost(best) - 1e-9 * max(1.0, abs(lost(best))):
                best = end
        # With these margins another top can be higher (as in
        # ``_search_theta``): the search goes on from there
        higher = None
        if best[4] is not None:
            higher = self._higher_elsewhere(best[2], best[4])
        if higher is not None:
            again = climbed(start_at(higher, [best[0].x[n_cop:]]))
            best = min((best, again), key=lost)
        first, last = onp.concatenate(rest), best[0].x[n_cop:]
        if best[1] and onp.any(onp.abs(last) > _FAR_MARGIN * onp.abs(first)):
            # A margin far from its own fit can be on its way to nowhere,
            # along a ridge so flat that each place on it passes for a
            # maximum: a second search says whether it goes on
            again = climbed(best[0].x)
            if lost(again) < lost(best) - _GOES_ON:
                best = (*again[:1], False, *again[2:])
        res, verified, theta, models, natural = best
        if natural is None or not self._on_a_closed_bound(theta):
            return theta, models, verified

        # With the parameter on an end of its range the margins are climbed
        # alone: the joint search held them to one just inside of it
        def margins_alone(part: npt.NDArray) -> float:
            built = [
                j.build(p) for j, p in zip(joint, onp.split(part, splits))
            ]
            if any(m is None for m in built):
                return onp.inf
            dims = [
                self._prepare_dim(built[d], *data.dimension(d))
                for d in range(data.D)
            ]
            return self.neg_ll(theta, dims, data.n)

        part = res.x[n_cop:]
        n_obs = float(onp.sum(data.n))
        if not part.size:
            return theta, models, verified
        with onp.errstate(all="ignore"):
            alone = minimize(
                margins_alone,
                part,
                method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": 1e-6},
            )
            if not alone.fun <= lost(best):
                return theta, models, verified
            alone, ok = verify_or_polish(
                margins_alone, alone, n_obs, numerical=True
            )
        built = [j.build(p) for j, p in zip(joint, onp.split(alone.x, splits))]
        dims = [
            self._prepare_dim(built[d], *data.dimension(d))
            for d in range(data.D)
        ]
        ok = ok and verified_maximum(
            lambda params: float(self.neg_ll(params, dims, data.n)),
            theta,
            self.bounds,
            n_obs,
        )
        return theta, built, ok

    def _on_a_closed_bound(self, theta: npt.NDArray) -> bool:
        """Whether a parameter is at an end that belongs to its range."""
        return any(
            name in self.closed_bounds and value in bound
            for name, value, bound in zip(
                self.parameter_names, theta, self.bounds
            )
        )

    def _just_inside(self, theta: npt.NDArray) -> npt.NDArray:
        """``theta`` with any value on (or beyond) a finite bound moved
        1e-9 of the way (relative to the bound) inside it."""
        out = onp.array(theta, dtype=float)
        for i, (low, high) in enumerate(self.bounds):
            if low is not None and out[i] <= low:
                out[i] = low + 1e-9 * max(1.0, abs(low))
            if high is not None and out[i] >= high:
                out[i] = high - 1e-9 * max(1.0, abs(high))
        return out

    def _init_theta(self, dims: list) -> npt.NDArray:
        """Initial parameter guess, strictly inside ``bounds``.

        Per parameter: 1 when that is strictly inside its bounds (the
        historical default), otherwise the midpoint of a finite interval or
        one unit inside a single finite bound. A fixed 1 sat on the bound of
        a family such as ``(-1, 1)``, where the bounds transform gives an
        infinite start and the search never moved. The built-in families
        override this with a data-driven guess; a user can pass ``init`` to
        :meth:`fit`.
        """
        starts = []
        for low, high in self.bounds:
            if (low is None or low < 1.0) and (high is None or 1.0 < high):
                starts.append(1.0)
            elif low is not None and high is not None:
                starts.append(0.5 * (low + high))
            elif low is not None:
                starts.append(low + 1.0)
            else:
                starts.append(high - 1.0)
        return onp.asarray(starts, dtype=float)

    def _check_init(self, init: npt.ArrayLike) -> npt.NDArray:
        """Validate a user's ``init``: one value per parameter, each
        strictly inside its bounds (a start on a bound cannot move)."""
        init = onp.atleast_1d(onp.asarray(init, dtype=float))
        if init.shape != (len(self.parameter_names),):
            raise ValueError(
                f"init must have one value per copula parameter "
                f"{self.parameter_names}, got {init.tolist()}"
            )
        for name, value, (low, high) in zip(
            self.parameter_names, init, self.bounds
        ):
            inside = (
                bool(onp.isfinite(value))
                and (low is None or value > low)
                and (high is None or value < high)
            )
            if not inside:
                raise ValueError(
                    f"init for {name} must be strictly inside its bounds "
                    f"({low}, {high}), got {value}"
                )
        return init

    @staticmethod
    def _emp_tau(dims: list) -> float:
        """Empirical Kendall's tau over rows where both dims are observed."""
        from scipy.stats import kendalltau

        both = (dims[0]["c"] == 0) & (dims[1]["c"] == 0)
        if both.sum() < 3:
            return 0.0
        tau = kendalltau(dims[0]["u"][both], dims[1]["u"][both]).statistic
        return 0.0 if not onp.isfinite(tau) else float(tau)


# The base class's own dependence measures check their parameters too.
for _name in _DOMAIN_CHECKED:
    setattr(Copula, _name, _domain_checked(Copula.__dict__[_name]))


#: How many times its size in the margin's own fit makes a parameter of a
#: margin far from it in a joint fit, and how much higher a second search from
#: there ends that had not come to rest
_FAR_MARGIN, _GOES_ON = 100.0, 1e-6


class _JointMargin:
    """One margin's parameters in the joint (``how="MLE"``) search.

    The margin is re-estimated with the configuration it was fitted with:
    its full parameter vector is laid out as the model's ``param_map`` --
    the offset ``gamma`` (if any), the distribution's parameters, the
    limited-failure ``p`` and the zero-inflation ``f0`` -- and the
    parameters fixed at fit time stay at their values. ``gamma`` is kept
    below the dimension's smallest time, and ``p`` and ``f0`` inside
    (0, 1), through the same unbounded transforms the univariate fitters
    use. The distribution's own parameters are searched as they are (a
    step out of their bounds scores ``inf``), as they always were.
    """

    def __init__(self, model: Any, data: Any, d: int) -> None:
        from surpyval.univariate.parametric.fitters import bounds_convert
        from surpyval.univariate.parametric.parametric import Parametric

        if not isinstance(model, Parametric):
            raise ValueError(
                f"how='MLE' re-estimates every margin, so margin {d} must "
                "be a parametric distribution (e.g. surpyval.Weibull) or a "
                f"model fitted with one; got {type(model).__name__}. Use "
                "how='IFM' to keep this margin as it is."
            )
        self.dist = model.dist
        self.offset = bool(model.offset)
        self.lfp = bool(model.lfp)
        self.zi = bool(model.zi)
        self.k = len(model.params)
        full: list = []
        bounds: list = []
        if self.offset:
            upper = self._gamma_upper(data, d)
            gamma = float(model.gamma)
            if gamma >= upper:
                # Fitted to other data: start just inside this data.
                gamma = upper - 1e-6 * max(abs(upper), 1.0)
            full.append(gamma)
            bounds.append((None, upper))
        full.extend(onp.asarray(model.params, dtype=float).tolist())
        bounds.extend([(None, None)] * self.k)
        if self.lfp:
            full.append(float(model.lfp_p))
            bounds.append((0, 1))
        if self.zi:
            full.append(float(model.f0))
            bounds.append((0, 1))
        self.fixed = sorted(int(i) for i in model._user_fixed_idx())
        self.free = [i for i in range(len(full)) if i not in self.fixed]
        self.n_free = len(self.free)
        to_unb, self._to_bounded = bounds_convert(
            None, bounds, None, {str(i): i for i in range(len(full))}
        )[:2]
        self._full = onp.asarray(full, dtype=float)
        self._unbounded = onp.asarray(to_unb(self._full), dtype=float)
        self.start = self._unbounded[self.free]

    @staticmethod
    def _gamma_upper(data: Any, d: int) -> float:
        """The offset must stay below every time of the dimension (the
        univariate fitter's bound), ignoring exact zeros for a
        zero-inflated margin."""
        x, c, xl, _, _, _ = data._as_given(d)
        times = onp.where(c == 2, xl, x)
        times = times[onp.isfinite(times)]
        positive = times[times != 0]
        return float(onp.min(positive if positive.size else times))

    @staticmethod
    def n_free_of(model: Any) -> int:
        """Parameters of a margin the joint search estimated: all of its
        parameters (with ``gamma``, ``p``, ``f0``) but the fixed ones."""
        fixed: set = getattr(model, "_user_fixed_idx", lambda: set())()
        return int(model.k) - len(fixed)

    def build(self, phi: npt.NDArray) -> Any:
        """The margin for the free parameters ``phi`` (unbounded space), or
        ``None`` if a distribution parameter is outside its bounds."""
        unbounded = self._unbounded.copy()
        unbounded[self.free] = phi
        full = onp.asarray(self._to_bounded(unbounded), dtype=float)
        full[self.fixed] = self._full[self.fixed]  # exactly as fixed
        i = 0
        gamma = p = f0 = None
        if self.offset:
            gamma, i = full[0], 1
        end = i + self.k
        params = full[i:end]
        i = end
        if self.lfp:
            p, i = full[i], i + 1
        if self.zi:
            f0 = full[i]
        try:
            model = self.dist.from_params(params, gamma=gamma, lfp_p=p, f0=f0)
        except ValueError:
            return None
        if self.fixed:
            # Kept so the margin reports its fixed parameters (and its own
            # parameter count) as the fitted margin did.
            model.fitting_info = {"fixed_idx": list(self.fixed)}
        return model


@functools.lru_cache(maxsize=1)
def _quadrature_grid(nodes: int = 400) -> tuple:
    """Tensor Gauss-Legendre rule on the unit square: flat ``u``, ``v`` and
    weights ``w`` (summing to 1), for the dependence-measure integrals."""
    x, w = onp.polynomial.legendre.leggauss(nodes)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    u, v = onp.meshgrid(x, x, indexing="ij")
    return u.ravel(), v.ravel(), onp.outer(w, w).ravel()


class RotatedCopula(Copula):
    """A copula family rotated by 90, 180 or 270 degrees (R's
    ``VineCopula`` convention); made by :meth:`Copula.rotated` and the
    ``rotation`` option of ``fit`` and ``from_params``.

    With ``C_0`` the family, the rotations are

    * 90: ``C(u, v) = v - C_0(1 - u, v)``,
    * 180: ``C(u, v) = u + v - 1 + C_0(1 - u, 1 - v)`` (the survival
      copula),
    * 270: ``C(u, v) = u - C_0(u, 1 - v)``,

    and every primitive, measure and draw follows from the family's: each
    quadrant's mass (the CDF among them) and each h-function is the
    family's at the reflected point, evaluated directly rather than as the
    differences above (#619). The
    parameters, their names and bounds are the family's.
    """

    _two_series_only = (
        "a rotation is of two series only. Use the family as it is "
        "(rotation=0) for up to ten series, choosing it by its tail, or "
        "join rotated pairs in a Vine"
    )

    def __init__(self, base: Copula, rotation: int) -> None:
        self.base = base
        self.rotation = rotation
        self.name = base.name
        self.bounds = base.bounds
        self.parameter_names = list(base.parameter_names)
        self.closed_bounds = base.closed_bounds
        self.independence_at = base.independence_at
        # A quarter turn swaps the comonotone and countermonotone limits
        flip = -1 if rotation in (90, 270) else 1
        self.dependence_limits = {
            flip * sign: limit
            for sign, limit in base.dependence_limits.items()
        }

    def __repr__(self) -> str:
        return f"{self.name} copula rotated {self.rotation} degrees"

    def _flips(self) -> tuple[bool, bool]:
        """Whether the first and the second coordinate are reflected."""
        return self.rotation in (90, 180), self.rotation in (180, 270)

    def _reflect(self, u: Any, v: Any) -> tuple:
        """``(u, v)`` in the family's own orientation."""
        f0, f1 = self._flips()
        return (1.0 - u if f0 else u), (1.0 - v if f1 else v)

    # Each quadrant of the rotated copula is a quadrant of the family at
    # the reflected point (the one with each reflected side turned over),
    # which the family evaluates directly (#619): the 90-degree rotation's
    # upper quadrant is the family's ``P(U <= 1 - u, V > v)``, where the
    # formula ``1 - u - v + C(u, v)`` cancelled to nothing.
    def _quadrant(
        self, u: Any, v: Any, upper_u: bool, upper_v: bool, params: Any
    ) -> Any:
        f0, f1 = self._flips()
        a, b = self._reflect(u, v)
        return self.base._quadrant(a, b, upper_u != f0, upper_v != f1, params)

    def cdf(self, u: Any, v: Any, *params: Any) -> Any:
        return self._quadrant(u, v, False, False, params)

    def _survival(self, u: Any, v: Any, *params: Any) -> Any:
        return self._quadrant(u, v, True, True, params)

    def _below_above(self, u: Any, v: Any, *params: Any) -> Any:
        return self._quadrant(u, v, False, True, params)

    def _above_below(self, u: Any, v: Any, *params: Any) -> Any:
        return self._quadrant(u, v, True, False, params)

    # The h-functions likewise: P(V <= v | U = u) is the family's
    # P(V > 1 - v | U = .) when the second side is reflected.
    def du(self, u: Any, v: Any, *params: Any) -> Any:
        a, b = self._reflect(u, v)
        if self._flips()[1]:
            return self.base._du_upper(a, b, *params)
        return self.base.du(a, b, *params)

    def _du_upper(self, u: Any, v: Any, *params: Any) -> Any:
        a, b = self._reflect(u, v)
        if self._flips()[1]:
            return self.base.du(a, b, *params)
        return self.base._du_upper(a, b, *params)

    def dv(self, u: Any, v: Any, *params: Any) -> Any:
        a, b = self._reflect(u, v)
        if self._flips()[0]:
            return self.base._dv_upper(a, b, *params)
        return self.base.dv(a, b, *params)

    def _dv_upper(self, u: Any, v: Any, *params: Any) -> Any:
        a, b = self._reflect(u, v)
        if self._flips()[0]:
            return self.base.dv(a, b, *params)
        return self.base._dv_upper(a, b, *params)

    def pdf(self, u: Any, v: Any, *params: Any) -> Any:
        return self.base.pdf(*self._reflect(u, v), *params)

    def kendall_tau(self, *params: float) -> float:
        tau = self.base.kendall_tau(*params)
        return -tau if self.rotation in (90, 270) else tau

    def spearman_rho(self, *params: float) -> float:
        rho = self.base.spearman_rho(*params)
        return -rho if self.rotation in (90, 270) else rho

    def tail_dependence(self, *params: float) -> tuple:
        """``(lambda_L, lambda_U)``: the family's, swapped by a half turn.
        A quarter turn moves the family's tail dependence to a corner where
        one series is short and the other long, which neither coefficient
        measures, so both are 0."""
        lower, upper = self.base.tail_dependence(*params)
        if self.rotation == 180:
            return (upper, lower)
        return (0.0, 0.0)

    def sample_uv(
        self,
        size: int,
        params: Any,
        random_state: int | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        u, v = self.base.sample_uv(size, params, random_state)
        f0, f1 = self._flips()
        return (1.0 - u if f0 else u), (1.0 - v if f1 else v)

    def _bounds_transforms(self) -> tuple:
        return self.base._bounds_transforms()

    def _init_theta(self, dims: list) -> npt.NDArray:
        # The family's guess from the data reflected back to its own
        # orientation.
        reflected = [
            {**dim, "u": 1.0 - dim["u"]} if flip else dim
            for dim, flip in zip(dims, self._flips())
        ]
        return self.base._init_theta(reflected)


def _broadcast_pair(u: Any, v: Any) -> tuple:
    """``u`` and ``v`` broadcast to their common shape.

    Adding zeros keeps an autograd-traced argument traced (``pdf``
    differentiates ``du`` through its ``v``), which
    ``numpy.broadcast_arrays`` would not.
    """
    zeros = onp.zeros(onp.broadcast_shapes(onp.shape(u), onp.shape(v)))
    return u + zeros, v + zeros


def _perfect_dependence(data: Any) -> tuple[int, int]:
    """Whether the rows observed in every dimension are perfectly
    dependent: ``(1, rows)`` if perfectly concordant, ``(-1, rows)`` if
    perfectly discordant, else ``(0, rows)``, with ``rows`` their count.

    This is Kendall's tau-b of those rows at +-1, decided exactly rather
    than in floating point: among the distinct pairs, no value of either
    coordinate repeats (a tie in one coordinate only lowers tau-b; a
    repeated row is tied in both and does not count) and the second
    coordinate, in the order of the first, only rises (or only falls).
    It takes two distinct pairs.
    """
    both = onp.all(data.c == 0, axis=1) & (data.n > 0)
    rows = int(onp.sum(data.n[both]))
    # Sorted by the first coordinate (then the second)
    pairs = onp.unique(data.x[both], axis=0)
    m = pairs.shape[0]
    if m < 2 or any(onp.unique(pairs[:, d]).size < m for d in (0, 1)):
        return 0, rows
    step = onp.diff(pairs[:, 1])
    if onp.all(step > 0):
        return 1, rows
    if onp.all(step < 0):
        return -1, rows
    return 0, rows


def _is_nonparametric(margin: Any) -> bool:
    """True for a fitted non-parametric margin (a step CDF, no params)."""
    from surpyval.distribution import NonParametricDistribution

    return isinstance(margin, NonParametricDistribution)


def _ff_where_finite(margin: Any, t: Any, fill: float) -> npt.NDArray:
    """``margin.ff(t)`` at finite ``t``, ``fill`` at the infinite defaults.

    Evaluating a margin at +-inf warns (``log(-inf)`` for a LogNormal), so
    the infinite entries -- "no truncation on this side" -- are never
    passed to it.
    """
    t = onp.asarray(t, dtype=float)
    finite = onp.isfinite(t)
    out = onp.full(t.shape, fill, dtype=float)
    if finite.any():
        out[finite] = onp.asarray(margin.ff(t[finite]), dtype=float)
    return out


def _along(bounds: tuple, closed: bool) -> list:
    """Places along the range ``bounds`` of a copula's one parameter, from
    next to independence to where a rank correlation is next to 1, with its
    finite ends where they are ``closed``."""
    low, high = bounds
    if low is not None and high is not None:
        shares = [0.01, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99]
        inner = [low + (high - low) * share for share in shares]
        return [low, *inner, high] if closed else inner
    steps = [0.1, 0.3, 0.8, 2.0, 4.0, 8.0, 16.0, 32.0]
    if low is not None:
        inner = [low + step for step in steps]
        return [low, *inner] if closed else inner
    if high is not None:
        inner = [high - step for step in reversed(steps)]
        return [*inner, high] if closed else inner
    steps = [0.5, 2.0, 5.0, 10.0, 20.0, 40.0]
    return [*(-step for step in reversed(steps)), 0.01, *steps]


class _StalledSearch:
    """Ends a copula's Nelder-Mead search (``_search_theta``) that can make
    no more progress, by raising ``StopIteration`` from its callback (as
    the univariate fitters' runaway watch does):

    - its best point has reached an edge of the family (``_at_edge``): a
      correlation matrix running to a singular one, where the likelihood
      keeps rising and ``1 - rho`` holds only a few significant digits,
      so that the likelihood jumps by up to 0.0035 between neighbouring
      floats (#1919);
    - its simplex has collapsed onto its best point to within a few
      units in the last place: every point it last tried lies there, so
      its tolerance on the likelihood (``fatol``), unmet only because the
      likelihood differs at those neighbouring floats, never will be.

    Either way the search would otherwise go on to its iteration limit
    (20,000 iterations, up to half an hour, depending on the last bits a
    CPU's vector instructions give). Its best point is kept and is then
    verified like any other (``verified_maximum``, polished where it is
    not one), and a correlation matrix at the edge is reported as having
    no finite maximum, so a stopped search is never accepted silently
    (principle 13).
    """

    #: How many units in the last place of each coordinate (of at least
    #: 1) a point may lie from the best one and count as on it.
    ULPS = 4.0

    def __init__(
        self,
        fun: Callable[[npt.NDArray], float],
        n: int,
        at_edge: Callable[[npt.NDArray], bool],
        to_bounded: Callable[[npt.NDArray], npt.NDArray],
    ) -> None:
        self.fun = fun
        self.at_edge = at_edge
        self.to_bounded = to_bounded
        # A simplex has n + 1 points; two of its iterations' worth of
        # trial points
        self.keep = 2 * (n + 1)
        self.tried: list = []
        #: Why the search was stopped ("edge" or "collapsed"), or None.
        self.stopped: str | None = None

    def objective(self, phi: npt.NDArray) -> float:
        self.tried.append(onp.array(phi, dtype=float))
        del self.tried[: -self.keep]
        return self.fun(phi)

    def callback(self, intermediate_result: Any) -> None:
        best = onp.asarray(intermediate_result.x, dtype=float)
        with onp.errstate(all="ignore"):
            if self.at_edge(onp.asarray(self.to_bounded(best), dtype=float)):
                self.stopped = "edge"
                raise StopIteration
        if len(self.tried) < self.keep:
            return
        ulp = self.ULPS * onp.spacing(onp.maximum(onp.abs(best), 1.0))
        if all(onp.all(onp.abs(p - best) <= ulp) for p in self.tried):
            self.stopped = "collapsed"
            raise StopIteration
