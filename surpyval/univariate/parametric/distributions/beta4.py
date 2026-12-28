from __future__ import annotations

from typing import Any

import autograd.numpy as np
import numpy.typing as npt
from autograd.scipy.special import betaln as abetaln
from scipy.optimize import OptimizeResult
from scipy.special import betaincinv, comb, digamma

from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.autograd_gamma_compat import betainc as abetainc
from surpyval.utils.autograd_gamma_compat import betainccln as abetainccln
from surpyval.utils.autograd_gamma_compat import betaincln as abetaincln
from surpyval.utils.no_maximum import warn_no_maximum
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import power_product
from ._beta4_limits import (
    Differences,
    FarLimit,
    best_member,
    far_limits,
    rounding,
)


def _power_log(k: Boxable, z: Boxable) -> Boxable:
    r""":math:`k \ln z` for :math:`z \geq 0`, with its limit at
    :math:`z = 0`: :math:`-\infty`, 0 or :math:`\infty` as ``k`` is
    positive, 0 or negative. The log sees a positive argument only, so
    nothing warns and no nan enters a gradient."""
    positive = z > 0.0
    at_zero = np.where(k > 0.0, -np.inf, np.where(k < 0.0, np.inf, 0.0))
    return np.where(positive, k * np.log(np.where(positive, z, 1.0)), at_zero)


def _power_log1m(k: Boxable, x: Boxable) -> Boxable:
    r""":math:`k \ln(1 - x)` for :math:`x \leq 1`, with its limit at
    :math:`x = 1` as :func:`_power_log` has it at 0, from ``log1p``: the
    log of a rounded ``1 - x`` lost ``eps`` of it, which a shape ``k`` of
    1e3 made a relative 1e-11 of a Beta's log density near 0."""
    below = x < 1.0
    at_one = np.where(k > 0.0, -np.inf, np.where(k < 0.0, np.inf, 0.0))
    return np.where(below, k * np.log1p(-np.where(below, x, 0.0)), at_one)


_CONSEQUENCE = (
    "The reported parameters are where the search stopped (they change with "
    "the data's units), and their standard errors and bounds are "
    "meaningless"
)
#: What a Beta4 fit with no maximum uses instead of its bounds (#1862).
_NO_MAXIMUM_USE = (
    "how='MPS' (maximum product of spacings, Cheng and Amin 1983), "
    "which has an estimate here, and the bootstrap or BCa bounds "
    "of that fit; or, where the ends of the support are known, fix "
    "them with fixed={'a': ..., 'b': ...}, which leaves a "
    "two-parameter Beta on [a, b] with every bound"
)
_ADVICE = (
    "fit with how='MPS' (maximum product of spacings), which is finite here "
    "and the same in any units"
)


class Beta4_(OptimisedFitMixin, ParametricFitter):
    r"""
    The four-parameter (generalised) Beta distribution.

    The standard :class:`Beta` distribution is supported on ``[0, 1]``.
    The four-parameter Beta generalises it to an arbitrary finite
    interval ``[a, b]`` by introducing a location parameter ``a`` (the
    lower bound) and a scale that stretches the unit interval out to an
    upper bound ``b``. If ``Y`` is a standard Beta random variable then
    ``X = a + (b - a) Y`` is four-parameter Beta distributed.

    Because the support ``[a, b]`` is itself estimated, this is the
    distribution to reach for when data are bounded on *both* sides but
    neither bound is zero — the case where ``Beta(..., offset=True)``
    would (deliberately) refuse, since a one-sided offset cannot move the
    lower bound while keeping the upper bound pinned at 1.

    .. note::
       Fit it with ``how="MPS"`` (maximum product of spacings). Its
       likelihood is unbounded: with a shape below 1 the density is
       infinite at a support end, so a maximum-likelihood fit can run
       an end onto the smallest or largest observation, where there is no
       maximum, and its answer then depends on the data's units. Such a fit
       warns "No finite maximum". MPS scores an end gap of zero as minus
       infinity, so its estimates are finite, consistent (Cheng & Amin,
       1983) and the same in any units. MLE stays the default, as for
       every distribution, and is fine when the data put both shapes above
       1.

       The Wald bounds on the parameters need more. An end of the support
       is a regular parameter only where its shape is above 2 (Smith,
       1985). At 2 the information on the end is infinite and its
       estimate converges faster than ``1 / sqrt(n)`` (still normal, at
       the rate ``sqrt(n log n)``); below 2 it is not normal. Either way
       the Wald interval from the observed information is not its
       interval. With four parameters the first-order approximation is
       also slow to arrive, as a wider support with larger shapes fits
       nearly as well. Both are properties of the method. At alpha = 2
       (on the edge), beta = 3 and n = 200 the 95% Wald bounds on
       ``alpha``, ``beta``, ``a`` and ``b`` covered 0.83, 0.79, 0.68 and
       0.74, every miss on the side of a narrower support with smaller
       shapes, which leaves the fitted curve in place. The Wald bounds on
       its functions (``cb``, ``quantile_cb``, ``mean_cb``) covered 0.90
       to 0.96: use those. Its likelihood-ratio bounds on the parameters
       were not studied; the interval on an end of the support stops at
       its extreme observation.

       On a fit with no finite maximum (an end run onto
       its extreme observation) every bound is refused, whatever its
       ``method=`` (Wald, the default, likelihood-ratio, bootstrap or
       BCa), and ``likelihood_contour`` too: the fit is where the search
       stopped, not an estimate, so no interval about it has a meaning
       (#1862). A plot of it draws no band. Refit with ``how="MPS"`` and
       use its bootstrap bounds, or fix the ends where they are known.

       The likelihood can also rise as an end of the support runs off,
       towards a gamma distribution from the other end (reflected, where it
       is the lower end that runs off), or a Normal: the data then have no
       use for that end. The fit warns "No finite maximum", names the
       distribution to fit instead, and stands next to that limit: its curve
       is the limit's, and its parameters say only that the support is
       wide.

       A fit with a maximum can still have a likelihood-ratio region that
       reaches an extreme observation, where the likelihood is unbounded.
       The bounds that this concerns warn (#1872): each is then over the
       fits on the estimate's side of that place, and the degenerate ones
       are left out. Hold the ends if you know them, or use ``how="MPS"``
       and its bootstrap bounds.

       Any other can still be short of its region, above all where the data
       are interval-censored (#1872), and says so unless both ends are held.
       ``bound_check`` can show that one is short; it cannot confirm that
       one is not, and does not say so. Compare with
       ``method="bootstrap"``.
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support
        """

    # How the parameters move with the time (rescale_time): alpha and beta have
    # no unit; the ends a and b are times.
    _time_roles = ("shape", "shape", "time", "time")

    #: What the likelihood-ratio interval on a parameter says where its
    #: profile ran up to where the likelihood is unbounded
    #: (``ParametricSearches._lr_side_warnings``).
    _lr_unbounded = (
        "The likelihood is unbounded where an end of the support meets its "
        "extreme observation with a shape below 1 (Smith 1985), and the "
        "profile ran there; fix the ends with fixed={'a': value, "
        "'b': value} for a bound from a maximum, or fit with how='MPS' and "
        "use its bootstrap bounds."
    )

    @staticmethod
    def _lr_rounding(params: Any) -> float:
        """About what rounding moves one observation's log-likelihood
        (``ParametricProblem.full_neg_ll``): the shapes times the rounding
        of its place in the support, ``(x - a) / (b - a)``. As an end of the
        support runs off, to the gamma or the Normal that the family tends
        to, its shape grows without limit."""
        return 4.0 * float(np.finfo(float).eps) * float(params[0] + params[1])

    @staticmethod
    def _lr_far_neg_ll(
        data: SurpyvalData, idx: int, value: float, near: float
    ) -> float:
        """The least negative log-likelihood with parameter ``idx`` held at
        ``value`` and the end of the support on the other side at
        infinity: with ``alpha`` or ``a`` held, ``b`` and ``beta`` there,
        where the family is a gamma of shape ``alpha`` that starts at
        ``a``; with ``beta`` or ``b`` held, that gamma reflected. The
        members near it have shapes too large for double precision
        (``_lr_rounding``). ``near`` is the least distance of the end
        that stays from its extreme time. ``inf`` for truncated data, and
        for a shape that rounding would decide here too."""
        from scipy.optimize import minimize
        from scipy.special import gammainc, gammaincc, gammaln

        no_shape = idx < 2 and not 1e-300 < value < 1e300
        if no_shape or np.any(np.isfinite(data.t)) or np.isinf(value):
            return np.inf
        flip = idx in (1, 3)
        sign = -1.0 if flip else 1.0
        exact, below, above = data.x_o, data.x_l, data.x_r
        n_below, n_above = data.n_l, data.n_r
        first, second = data.x_il, data.x_ir
        if flip:
            below, above, n_below, n_above = above, below, n_above, n_below
            first, second = second, first
        exact, below, above = sign * exact, sign * below, sign * above
        first, second = sign * first, sign * second
        times = np.concatenate([exact, below, above, first, second])
        failed_by = np.concatenate([exact, below, second])
        start = float(np.min(failed_by))
        middle, spread = float(np.mean(times)), float(np.std(times))
        if not spread > 0:
            return np.inf

        def neg_ll(v: npt.NDArray) -> float:
            # (the mean, and the end or the shape: with the scale in place
            # of the mean they are all but one at a large shape)
            mean = middle + spread * v[1]
            if idx < 2:
                shape, end = value, start - near - np.exp(v[0])
            else:
                shape, end = np.exp(v[0]), sign * value
            scale = (mean - end) / shape
            if not scale > 0:
                return np.inf
            if not 4.0 * np.finfo(float).eps * shape * data.n.sum() < 1e-7:
                return np.inf
            y = (exact - end) / scale
            out = np.sum(
                data.n_o
                * (
                    (shape - 1.0) * np.log(y)
                    - y
                    - gammaln(shape)
                    - np.log(scale)
                )
            )

            def at(x: npt.NDArray) -> npt.NDArray:
                return np.maximum((x - end) / scale, 0.0)

            out += np.sum(n_below * np.log(gammainc(shape, at(below))))
            out += np.sum(n_above * np.log(gammaincc(shape, at(above))))
            lo, hi = at(first), at(second)
            inside = np.where(
                lo > shape,
                gammaincc(shape, lo) - gammaincc(shape, hi),
                gammainc(shape, hi) - gammainc(shape, lo),
            )
            out += np.sum(data.n_i * np.log(inside))
            return -float(out) if np.isfinite(out) else np.inf

        if idx < 2:
            gap = start - near - (middle - spread * np.sqrt(value))
            v0 = [np.log(max(gap, 0.01 * spread)), 0.0]
        else:
            v0 = [2.0 * np.log(abs(middle - sign * value) / spread), 0.0]
        with np.errstate(all="ignore"):
            f, v = np.inf, np.array(v0, dtype=float)
            for _ in range(3):
                res = minimize(
                    neg_ll,
                    v,
                    method="L-BFGS-B",
                    jac="3-point",
                    options={"ftol": 1e-14, "gtol": 1e-7},
                )
                gained, f, v = f - float(res.fun), float(res.fun), res.x
                if not gained > 1e-9:
                    break
        return f

    @staticmethod
    def _lr_far_members(params: Any) -> list[tuple[float, ...]]:
        """The members with the mean and the variance of ``params`` and one
        end of the support 10, 100 or 3,000 standard deviations from the
        mean: on the way to the gamma distribution that the family tends to
        as an end runs off. A likelihood-ratio search on truncated data
        starts from them too (``SplitStartSearch``).

        They are at set distances, so that an end that has run off is
        brought back as well: a search stopped with ``b`` as far as double
        precision allows (``_lr_rounding``), at 0.795 for the 95% upper
        bound on a survival of 0.801."""
        # (in ratios, and by roots: far out a shape's square is no double)
        alpha, beta, a, b = np.asarray(params, dtype=float)
        members: list[tuple[float, ...]] = []
        with np.errstate(all="ignore"):
            width, total = b - a, alpha + beta
            below, above = alpha / total, beta / total
            mean = a + width * below
            spread = width * below**0.5 * above**0.5 / (total + 1.0) ** 0.5
            for off in (10.0, 100.0, 3000.0):
                far = off * spread
                for low, high in ((mean - far, b), (a, mean + far)):
                    under, over = mean - low, high - mean
                    size = (under / spread) * (over / spread) - 1.0
                    at = under / (under + over)
                    member = (at * size, (1.0 - at) * size, low, high)
                    if np.all(np.isfinite(member)) and min(member[:2]) > 0:
                        members.append(tuple(float(v) for v in member))
        return members

    def _lr_extremes(
        self,
        model: Any,
        kind: str,
        at: Any,
        crit: float,
        want: tuple[bool, bool],
    ) -> npt.NDArray:
        """The likelihood-ratio bounds on failures at known ages, from the
        region over the two ends of the support (``_beta4_region``)."""
        from .._beta4_region import extremes

        return extremes(model, kind, at, crit, want)

    def _lr_can_be_short(self, fixed: Any) -> str | None:
        """When a likelihood-ratio bound can be short of its region with
        nothing else to say so (#1872), which every one then warns of;
        ``None`` where both ends are among the parameters ``fixed``: that
        is the two-parameter Beta."""
        if {"a", "b"} <= set(fixed):
            return None
        return (
            "the search can miss a part of a Beta4's region where the data "
            "are interval-censored, and where they allow a shape below 1, at "
            "which the likelihood is unbounded"
        )

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=4,
            bounds=((0, None), (0, None), (None, None), (None, None)),
            # The support [a, b] is data-dependent and resolved from the
            # fitted ``a`` (param 2) and ``b`` (param 3) parameters.
            support=(np.nan, np.nan),
            parameter_names=["alpha", "beta", "a", "b"],
            param_map={"alpha": 0, "beta": 1, "a": 2, "b": 3},
            plot_x_scale="linear",
        )
        # The four-parameter Beta has no linearising probability plot.
        self.supports_mpp = False
        # ``a`` and ``b`` supply the left and right support bounds.
        self.support_param_index = (2, 3)

    def _check_params(self, params: Any) -> None:
        # Each parameter is unbounded on its own, so from_params used to
        # accept a > b -- a model whose sf was 0 everywhere.
        if not params[2] < params[3]:
            raise ValueError(
                f"{self.name} needs a < b; got a = {params[2]}, "
                f"b = {params[3]}"
            )

    def _warn_if_at_limit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """Warn when the fit ran a support end onto an observation with its
        shape below 1, where the likelihood is unbounded (#385, #392).

        With ``alpha < 1`` the density grows without bound at ``a``, so
        moving ``a`` onto the smallest exactly observed value makes the
        likelihood infinite: the four-parameter Beta has no maximum
        likelihood estimate there (Smith, 1985; ``beta < 1`` at ``b``
        likewise). The fit then stops wherever its search gave up, and the
        answer depends on the data's units: shapes of 1.00 and 1.19 on
        the registry's fixture, 0.18 and 0.18 on the same data times 7.3.
        The criterion is that end resting on the extreme observation to
        half the digits of the support's width (``sqrt(eps)``), which a
        fit with an interior maximum -- the end strictly outside the data,
        where the density at the extreme is finite -- does not reach.
        Maximum product of spacings has no such limit: an end gap of zero
        scores minus infinity, and its fit is the same in any units.
        """
        ends = self._ends_on_extremes(
            surv_data, results.get("params", []), shape_below_1=True
        )
        if not ends:
            return False
        warn_no_maximum(
            "the Beta4 likelihood is unbounded: a shape below 1 makes the "
            "density infinite at a support end, and the fit ran "
            + " and ".join(ends.values()),
            _CONSEQUENCE,
            _ADVICE,
        )
        return True

    def _ends_on_extremes(
        self,
        surv_data: SurpyvalData,
        params: Any,
        shape_below_1: bool,
    ) -> dict[str, str]:
        """``{"a": ..., "b": ...}``, a description of each support end that
        rests on its extreme exact observation (to ``sqrt(eps)`` of the
        width, see ``_warn_if_at_limit``), with its shape below 1 if
        ``shape_below_1``."""
        params = np.asarray(params, dtype=float)
        if params.size != 4 or not np.all(np.isfinite(params)):
            return {}
        alpha, beta, a, b = params
        x = np.asarray(surv_data.x, dtype=float)
        if x.ndim != 1:
            return {}
        exact = x[np.asarray(surv_data.c) == 0]
        if exact.size == 0 or not b > a:
            return {}
        close = np.sqrt(np.finfo(float).eps) * (b - a)
        ends = {}
        if (alpha < 1 or not shape_below_1) and exact.min() - a <= close:
            ends["a"] = (
                f"a = {a:.6g} on the smallest observation "
                f"{exact.min():.6g} with alpha = {alpha:.4g}"
            )
        if (beta < 1 or not shape_below_1) and b - exact.max() <= close:
            ends["b"] = (
                f"b = {b:.6g} on the largest observation "
                f"{exact.max():.6g} with beta = {beta:.4g}"
            )
        return ends

    def _ends_on_data(
        self, surv_data: SurpyvalData, params: Any
    ) -> dict[str, str]:
        """Those of :meth:`_ends_on_extremes`, whatever the shapes, that
        are on their observation by the range of the data too, where the
        shape there is 1 or more.

        A support that has run off at its other end, to 1e6 ranges of the
        data or more, is so wide that an end 0.026 above data between 0.4
        and 0.97 was "on" the largest, with a shape of 2.8 (#2043). An end
        with a shape below 1 is where the likelihood grows without bound
        however wide the support is."""
        ends = self._ends_on_extremes(surv_data, params, False)
        if not ends:
            return ends
        alpha, beta, a, b = (float(v) for v in params)
        x = np.asarray(surv_data.x, dtype=float)
        exact = x[np.asarray(surv_data.c) == 0]
        finite = x[np.isfinite(x)]
        near = np.sqrt(np.finfo(float).eps) * (finite.max() - finite.min())
        if alpha >= 1 and exact.min() - a > near:
            ends.pop("a", None)
        if beta >= 1 and b - exact.max() > near:
            ends.pop("b", None)
        return ends

    def _at_unbounded_edge(
        self, surv_data: SurpyvalData, values: dict
    ) -> list[str]:
        """The support ends a search has run onto their extreme
        observations, whatever the shapes there (#584).

        A search that reaches that edge has found where the likelihood is
        unbounded: with the end there, a shape below 1 makes it infinite,
        and with a shape above 1 the search is held at the edge only by
        the data (beyond it the likelihood is not defined). It stops
        there, and no rung after it could verify a maximum: on the
        registry's fixture BFGS ran ``a`` onto the smallest observation
        (alpha = 1.0014) and the other four rungs took 4 s to end
        "unverified" at a worse point (log-likelihood 4.00 against
        4.18)."""
        params = [values.get(name) for name in self.parameter_names]
        return list(self._ends_on_extremes(surv_data, params, False))

    def _no_maximum(
        self, surv_data: SurpyvalData, params: Any, fixed: set[str]
    ) -> tuple[str, str] | None:
        """Why a maximum-likelihood fit at ``params`` has no bounds of any
        kind, and what to use instead, as ``(why, use)``; ``None`` where
        it has them (#1862).

        A fit that ran a support end onto its extreme observation
        (:meth:`_at_unbounded_edge`, which makes its ``maximum`` "no finite
        maximum") is not a maximum: the likelihood rises without bound there
        along the end's shape below 1, so the fit is where the search stopped.
        There is no likelihood region to bound (on the registry's fixture the
        likelihood-ratio bounds moved by up to 3 on the logit scale with the
        last bits of the critical value), the curvature the Wald bound reads
        describes no estimate (on the fixture three of the four variances are
        negative), and the bootstrap's refits run to the edges too. An end
        whose shape the user held at 1 or more (``fixed``) is not unbounded
        there. A fit with both ends strictly outside the data is a local
        maximum, as an offset fit with a shape above 1 is (#1689), and keeps
        its bounds."""
        params = np.asarray(params, dtype=float)
        ends = self._ends_on_data(surv_data, params)
        shape = {"a": 0, "b": 1}
        names = self.parameter_names
        held = [
            end
            for end in ends
            if names[shape[end]] in fixed and params[shape[end]] >= 1
        ]
        for end in held:
            del ends[end]
        if not ends:
            return None
        infinite = " and ".join(
            f"{names[shape[end]]} below 1 makes the density infinite at "
            f"{end}"
            for end in ends
        )
        why = (
            "the fit ran "
            + " and ".join(ends.values())
            + f", where the likelihood is unbounded ({infinite}), so "
            "there is no maximum-likelihood estimate (Smith 1985): the "
            "fit is where the search stopped, and no interval about it "
            "has a meaning, Wald (the curvature there), likelihood-ratio "
            "(no maximum to measure from) or bootstrap (its refits run to "
            "the edges too)"
        )
        return why, _NO_MAXIMUM_USE

    def _no_maximum_without_data(self) -> tuple[str, str]:
        """:meth:`_no_maximum` for a model restored without its data from
        a fit that had no maximum (``to_dict`` records it as
        ``"no_maximum"``): the observation cannot be named, the rest is
        the same (#1862)."""
        why = (
            "it was fitted by maximum likelihood with a support end run "
            "onto its extreme observation, where the likelihood is "
            "unbounded (a shape below 1 makes the density infinite there), "
            "so there is no maximum-likelihood estimate (Smith 1985), and "
            "this model, restored without its data, keeps only where the "
            "search stopped: no interval about it has a meaning, Wald (the "
            "stored covariance is the curvature there), likelihood-ratio "
            "or bootstrap"
        )
        return why, "a refit to the data, with " + _NO_MAXIMUM_USE

    def _warn_runaway(
        self,
        surv_data: SurpyvalData,
        runaway: list[str],
        results: dict,
        offset: bool = False,
        by_limit: bool = False,
    ) -> None:
        """The Beta4's own words for a search stopped at an edge
        (:meth:`_at_unbounded_edge`)."""
        ends = self._ends_on_data(surv_data, results["params"])
        if not set(runaway) <= set(ends):
            return super()._warn_runaway(
                surv_data, runaway, results, offset, by_limit
            )
        warn_no_maximum(
            "the Beta4 likelihood is unbounded: a shape below 1 makes the "
            "density infinite at a support end, and the search ran "
            + " and ".join(ends[name] for name in runaway),
            _CONSEQUENCE,
            _ADVICE,
        )

    def _runaway_advice(
        self, runaway: list[str], values: dict, offset: bool = False
    ) -> str:
        """The family's limits as its support runs off (``_beta4_limits``):
        a gamma distribution from the end that stays, or a Normal."""
        if min(values["alpha"], values["beta"]) > 1e3:
            return (
                "as both ends of its support run off the Beta4 approaches a "
                "Normal distribution: fit surpyval.Normal instead"
            )
        if "b" in runaway and "a" not in runaway:
            return (
                "as b grows the Beta4 approaches a gamma distribution that "
                "starts at a: fit surpyval.Gamma with offset=True instead"
            )
        if "a" in runaway and "b" not in runaway:
            return (
                "as a falls the Beta4 approaches a gamma distribution "
                "reflected, which ends at b: fit surpyval.Gamma to the "
                "times with their signs changed, with offset=True, instead"
            )
        return super()._runaway_advice(runaway, values, offset)

    def _fit_numerically(
        self,
        model: Any,
        fitting_info: Any,
        surv_data: SurpyvalData,
        tl: Any,
        tr: Any,
        how: str,
        offset: bool,
        zi: bool,
        lfp: bool,
        fixed: dict[str, float] | None,
        heuristic: str,
        init: Any,
        rr: str,
        on_d_is_0: bool,
        turnbull_estimator: str,
    ) -> dict:
        """The base's; and a maximum-likelihood search that stopped far out,
        or at no maximum, is compared with the family's limits.

        As an end of the support runs off the Beta4 tends to a gamma
        distribution (``_beta4_limits``). Where that describes the data the
        likelihood rises, by less and less, all the way out, and where a
        search stopped on the way hung on the processor: at a deviance 0.09
        above the limit's on one, and 1e-6 on another. Of 100 random fits
        27 ended below a limit, by up to 0.17 in log-likelihood. They now
        say that there is no maximum, and stand next to the limit where they
        were short of it by more than ``_SHORT_BY`` (``_next_to``).
        A verified maximum with both ends within a range of the data was
        never below one, and is left as it is."""

        def search(info: dict, start: Any) -> dict:
            return super(Beta4_, self)._fit_numerically(
                model,
                info,
                surv_data,
                tl,
                tr,
                how,
                offset,
                zi,
                lfp,
                fixed,
                heuristic,
                start,
                rr,
                on_d_is_0,
                turnbull_estimator,
            )

        results = search(fitting_info, init)
        if (
            how != "MLE"
            or offset
            or zi
            or lfp
            or fixed
            or model.hr != 1
            or not self._may_be_short(surv_data, results)
        ):
            return results
        differences = Differences.of(surv_data)

        def neg_ll(params: npt.NDArray) -> float:
            # (none where it would be rounding)
            if differences.lost_by(params):
                return np.inf
            with np.errstate(all="ignore"):
                return float(
                    self._neg_ll_func(surv_data, *params, 0.0, 0.0, 1.0)
                )

        reached = float(results["_neg_ll"])
        if not differences.right(self, results["params"]):
            reached = np.inf
        limits = far_limits(surv_data)
        if not limits:
            return results
        margin = 1e-9 * max(1.0, abs(limits[0].neg_ll))
        # (far out a member can seem better than the limit by its rounding)
        margin += rounding(results["params"], float(np.sum(surv_data.n)))
        if reached < limits[0].neg_ll - margin:
            return results
        start = best_member(neg_ll, limits[0])
        if start is None:
            return self._next_to(model, results, limits[0], reached, neg_ll)
        # A member is more likely than the limit: there is a maximum by it
        info: dict = {}
        again = search(info, start)
        better = again.get("_neg_ll", np.inf) < reached
        better = better and differences.right(self, again["params"])
        if again.get("_verified", False) and better:
            fitting_info.clear()
            fitting_info.update(info)
            results = again
        model.fitting_info = fitting_info
        return results

    #: How many ranges of the data an end of the support is from them before
    #: a verified maximum is compared with the family's limits. (The nearest
    #: of those found below a limit was 4.6 from them.)
    _FAR_END = 1.0

    #: How far below a limit, in log-likelihood, a search has to have stopped
    #: for its parameters to be moved next to it: 0.01 of deviance, which no
    #: bound shows.
    _SHORT_BY = 5e-3

    def _may_be_short(self, surv_data: SurpyvalData, results: dict) -> bool:
        """Whether a search's ``results`` can be short of a limit of the
        family: it verified no maximum, or an end of the support is far
        from the data, and it did not run onto an observation."""
        params = np.asarray(results["params"], dtype=float)
        if not np.all(np.isfinite([*params, results["_neg_ll"]])):
            return False
        if self._ends_on_data(surv_data, params):
            return False
        if not results.get("_verified", False):
            return True
        x = np.asarray(surv_data.x, dtype=float)
        x = x[np.isfinite(x)]
        low, high = x.min(), x.max()
        far = max(low - params[2], params[3] - high)
        return bool(far > self._FAR_END * (high - low))

    def _next_to(
        self,
        model: Any,
        results: dict,
        limit: FarLimit,
        reached: float,
        neg_ll: Any,
    ) -> dict:
        """A search's ``results`` with the parameters that run off to
        ``limit``, a limit of the family that none of its members is more
        likely than, named; and with the parameters next to it, where the
        search stopped, at a ``reached`` negative log-likelihood, more than
        ``_SHORT_BY`` below it: at the furthest member whose own is not
        rounding."""
        from surpyval.univariate.parametric.fitters.mle import (
            fitted_covariance,
        )

        out = dict(results)
        for nearer in (1.0, 10.0, 100.0, 1000.0):
            member = limit.next_to(float(np.sum(model.surv_data.n)), nearer)
            value = neg_ll(member)
            if np.isfinite(value):
                break
        if reached > limit.neg_ll + self._SHORT_BY and value < reached:
            info = model.fitting_info
            u = np.asarray(info["transform"](member), dtype=float)
            with np.errstate(all="ignore"):
                covariance, hess_inv = fitted_covariance(
                    model, u, 4, (0.0, 0.0, 1.0), (False,) * 3, {}
                )
            out.update(
                params=member,
                _neg_ll=value,
                log_likelihood=-value,
                _covariance=covariance,
                hess_inv=hess_inv,
                res=OptimizeResult(x=u, fun=value, success=False, message=""),
            )
        off = ["beta", "b"] if limit.side > 0 else ["alpha", "a"]
        if limit.shape > 1e3:
            off = list(self.parameter_names)
        out.update(
            _verified=False,
            _warning=None,
            _unverified_reason=None,
            _off_bound=None,
            _runaway=off,
            _runaway_by_limit=True,
            _falling_to_0=[],
            _runaway_limits={name: float("nan") for name in model.param_map},
        )
        return out

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        x = np.asarray(data.x, dtype=float)
        if (data.c == 0).all():
            x = np.repeat(x, data.n)

        span = x.max() - x.min()
        if span <= 0:
            span = 1.0

        # Place the initial bounds just outside the observed range so that
        # every observed point sits strictly inside (a, b).
        a = x.min() - 0.05 * span
        b = x.max() + 0.05 * span

        u = (x - a) / (b - a)
        mean = u.mean()
        var = u.var()
        if var <= 0:
            var = 1e-3
        term1 = (mean * (1 - mean) / var) - 1
        alpha = max(term1 * mean, 0.5)
        beta = max(term1 * (1 - mean), 0.5)

        return np.array([alpha, beta, a, b], dtype=float)

    def _z(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        """Standardise ``x`` onto the unit interval."""
        return (x - a) / (b - a)

    def sf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Survival (or reliability) function for the four-parameter Beta
        distribution:

        .. math::
            R(x) = 1 - I_{z}\left(\alpha, \beta\right), \quad
            z = \frac{x - a}{b - a}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Beta4
        >>> x = np.array([2.1, 2.2, 2.3, 2.4, 2.5])
        >>> Beta4.sf(x, 3, 4, 2, 3)
        array([0.98415, 0.90112, 0.74431, 0.54432, 0.34375])
        """
        # 1 - F where F is below 1/2, and the upper tail itself (from its
        # log) where it is small: 1 - F was 0 where R is 1e-30 (#442).
        ff = self.ff(x, alpha, beta, a, b)
        return np.where(
            ff < 0.5, 1.0 - ff, np.exp(self.log_sf(x, alpha, beta, a, b))
        )

    def ff(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the four-parameter
        Beta distribution:

        .. math::
            F(x) = I_{z}\left(\alpha, \beta\right), \quad
            z = \frac{x - a}{b - a}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Beta4
        >>> x = np.array([2.1, 2.2, 2.3, 2.4, 2.5])
        >>> Beta4.ff(x, 3, 4, 2, 3)
        array([0.01585, 0.09888, 0.25569, 0.45568, 0.65625])
        """
        z = np.clip(self._z(x, a, b), 0.0, 1.0)
        return abetainc(alpha, beta, z)

    def df(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Density function for the four-parameter Beta distribution:

        .. math::
            f(x) = \frac{\left(x - a\right)^{\alpha - 1}
            \left(b - x\right)^{\beta - 1}}{B\left(\alpha, \beta\right)
            \left(b - a\right)^{\alpha + \beta - 1}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Beta4
        >>> x = np.array([2.1, 2.2, 2.3, 2.4, 2.5])
        >>> Beta4.df(x, 3, 4, 2, 3)
        array([0.4374, 1.2288, 1.8522, 2.0736, 1.875 ])
        """
        # From the log density: the powers and B(alpha, beta) of the
        # algebraic form overflow separately at extreme shapes (at alpha =
        # 1000 on [-1e6, 1e6], (b - a)^999 raised OverflowError) although
        # the density is an ordinary number (#445).
        return np.exp(self.log_df(x, alpha, beta, a, b))

    def hf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Instantaneous hazard rate for the four-parameter Beta
        distribution.

        .. math::
            h(x) = \frac{f(x)}{R(x)}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.
        """
        # df = 0 and sf = 0 above the support made hf return NaN (0/0)
        # for x > b; the hazard is 0 below the support (no mass yet) and
        # infinite at/above the upper bound (no survivors) (#289).
        # On the log scale: df/sf was inf (or 0/0) once sf underflowed
        # (#443).
        x_arr = np.asarray(x, dtype=float)
        log_hf = self.log_df(x_arr, alpha, beta, a, b) - self.log_sf(
            x_arr, alpha, beta, a, b
        )
        out = np.where(x_arr < a, 0.0, np.exp(log_hf))
        return np.where(x_arr >= b, np.inf, out)

    def Hf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Cumulative hazard rate for the four-parameter Beta distribution.

        .. math::
            H(x) = -\ln\left(R(x)\right)

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.
        """
        return -self.log_sf(x, alpha, beta, a, b)

    def qf(
        self, u: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Quantile function for the four-parameter Beta distribution:

        .. math::
            q(u) = a + \left(b - a\right) I^{-1}_{u}\left(\alpha, \beta\right)

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Beta distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Beta4
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> Beta4.qf(u, 3, 4, 2, 3)
        array([2.20090888, 2.26864915, 2.32332388, 2.37307973, 2.42140719])
        """
        return a + (b - a) * betaincinv(alpha, beta, u)

    def isf(
        self, s: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``: ``b - (b - a)`` times the quantile at ``s`` of
        the standard Beta with the shapes swapped below ``s = 1/2``, and
        ``qf(1 - s)`` above it.

        Examples
        --------
        >>> from surpyval import Beta4
        >>> Beta4.isf([0.5, 1e-300], 3, 4, 2, 3).round(6)
        array([2.421407, 3.      ])
        """
        from .beta import Beta

        s = np.asarray(s, dtype=float)
        upper = s < 0.5
        swapped = Beta.qf(np.where(upper, s, 0.25), beta, alpha)
        return np.where(
            upper,
            b - (b - a) * swapped,
            self.qf(np.where(upper, 0.5, 1.0 - s), alpha, beta, a, b),
        )

    def mean(
        self, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Mean of the four-parameter Beta distribution

        .. math::
            E = a + \left(b - a\right)\frac{\alpha}{\alpha + \beta}

        Parameters
        ----------

        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Beta distribution

        Examples
        --------
        >>> from surpyval import Beta4
        >>> Beta4.mean(3, 4, 2, 3)
        2.4285714285714284
        """
        return a + (b - a) * alpha / (alpha + beta)

    def moment(
        self, m: int, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        m-th (non central) moment of the four-parameter Beta distribution.

        Computed from the standard Beta moments via the binomial
        expansion of :math:`\left(a + (b - a) U\right)^m`.

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Beta distribution

        Examples
        --------
        >>> from surpyval import Beta4
        >>> Beta4.moment(1, 3, 4, 2, 3)
        np.float64(2.428571428571429)
        """
        # over the larger end, whose power is put back last: a sum of powers
        # that overflow with opposite signs is no number
        size = np.maximum(np.abs(a), np.abs(b))
        a, scale = a / size, b / size - a / size
        total = 0.0
        for k in range(m + 1):
            # k-th raw moment of the standard Beta(alpha, beta)
            u_moment = np.exp(abetaln(k + alpha, beta) - abetaln(alpha, beta))
            total = total + comb(m, k) * a ** (m - k) * scale**k * u_moment
        return power_product(total, (size, m))

    def _central_moments(
        self, k: int, alpha: Any, beta: Any, a: Any, b: Any
    ) -> list:
        """The mean and the central moments to order ``k``, at most 4, from
        the closed forms of the skewness and the kurtosis: the raw moments
        of a range far from 0 have their digits in common."""
        total, product = alpha + beta, alpha * beta
        var = self._var(alpha, beta, a, b)
        skewness = (
            2.0
            * (beta - alpha)
            * np.sqrt((total + 1.0) / product)
            / (total + 2.0)
        )
        kurtosis = (
            3.0
            * ((total + 1.0) / (total + 2.0))
            * ((2.0 * total**2 / product + total - 6.0) / (total + 3.0))
        )
        out = [
            a + (b - a) * alpha / total,
            var,
            skewness * var**1.5,
            kurtosis * var**2,
        ]
        return out[:k]

    def _var(self, alpha: Any, beta: Any, a: Any, b: Any) -> Any:
        total = alpha + beta
        standard = (alpha / total) * (beta / total) / (total + 1.0)
        return power_product(standard, (b - a, 2))

    def entropy(
        self, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        r"""

        Differential entropy of the four-parameter Beta distribution.

        Equal to the standard Beta entropy plus :math:`\ln(b - a)` for the
        change of scale.

        Parameters
        ----------

        alpha : numpy array or scalar
            The first shape parameter for the Beta distribution
        beta : numpy array or scalar
            The second shape parameter for the Beta distribution
        a : numpy array or scalar
            The lower bound of the support
        b : numpy array or scalar
            The upper bound of the support

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Beta distribution
        """
        standard = (
            abetaln(alpha, beta)
            - (alpha - 1) * digamma(alpha)
            - (beta - 1) * digamma(beta)
            + (alpha + beta - 2) * digamma(alpha + beta)
        )
        return standard + np.log(b - a)

    def log_df(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        # The density is zero outside [a, b]; evaluating the power terms
        # there returned arbitrary nonzero, negative, or NaN values
        # (fractional powers of negative bases), so hf inherited garbage
        # on any grid extending past the fitted support (#280). At an edge
        # the limit is taken: 0, the constant, or inf as the shape there
        # is above, at or below 1.
        x = np.asarray(x, dtype=float)
        inside = (x >= a) & (x <= b)
        xc = np.where(inside, x, 0.5 * (a + b))
        log_df = (
            _power_log(alpha - 1.0, (xc - a) / (b - a))
            + _power_log(beta - 1.0, (b - xc) / (b - a))
            - abetaln(alpha, beta)
            - np.log(b - a)
        )
        return np.where(inside, log_df, -np.inf)

    def log_ff(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        z = np.clip(self._z(x, a, b), 0.0, 1.0)
        return abetaincln(alpha, beta, z)

    def log_sf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, a: Boxable, b: Boxable
    ) -> Boxable:
        # The upper tail's own log (log(1 - F) lost R below 1e-16, #442,
        # and was -inf where R underflowed, #443), as the lower tail of the
        # mirrored Beta at (b - x) / (b - a) where that is small: taken from
        # x, not as 1 - z, it keeps its digits near b.
        z = np.clip(self._z(x, a, b), 0.0, 1.0)
        zc = np.clip((b - x) / (b - a), 0.0, 1.0)
        return np.where(
            zc < 0.5,
            abetaincln(beta, alpha, zc),
            abetainccln(alpha, beta, z),
        )

    def _mrl_inside(self, x: Any, *params: Any) -> Any:
        r"""In closed form, from the other end of the support:
        :math:`E[b - T \mid T > x] = (b - a) \frac{\beta}{\alpha + \beta}
        I_w(\beta + 1, \alpha) / I_w(\beta, \alpha)`, with :math:`w = (b -
        x) / (b - a)`. (A large :math:`\beta` leaves too few digits in what
        is left of :math:`b - x`, and has the integral.)"""
        alpha, beta, a, b = params
        if beta > 1e4:
            return super()._mrl_inside(x, *params)
        with np.errstate(all="ignore"):
            ratio = np.exp(
                self.log_sf(x, alpha, beta + 1.0, a, b)
                - self.log_sf(x, *params)
            )
        return (b - x) - (b - a) * beta / (alpha + beta) * ratio

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return self.qf(y, *params)

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return self.ff(y, *params)

    def _plot_x_bounds(
        self, x: npt.NDArray, params: npt.NDArray
    ) -> tuple[float, float] | None:
        return float(params[2]), float(params[3])


Beta4: Beta4_ = Beta4_("Beta4")
