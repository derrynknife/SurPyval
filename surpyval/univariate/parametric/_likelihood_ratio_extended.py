"""The likelihood-ratio bounds of an offset, limited-failure-population or
zero-inflated model.

``ExtendedLikelihoodRatio`` runs the searches of ``LikelihoodRatioSearches``
over every fitted parameter of such a model -- the offset ``gamma``, the
distribution's own, the limited-failure proportion ``lfp_p`` and the
zero-inflation fraction ``f0`` -- in the order of the model's
``param_map``. A :class:`Parametric` model with any of the three hands
its ``param_cb``, ``cb``, ``quantile_cb``, ``mean_cb`` and ``mrl_cb``
with ``method="lr"`` to one, so that the bounds profile the extra
parameters as well, and bound them.

Two things differ from a plain model's searches:

- ``lfp_p`` and ``f0`` have a closed edge (``lfp_p = 1``, every unit can
  fail; ``f0 = 0``, none is dead on arrival) at which the model is the
  plain one, and their estimates can sit on it. A side of the interval
  towards the edge is the edge itself wherever the profile deviance there
  is within the critical value (``_lr_param_side``); with the estimate on
  the edge the other side is walked out in the parameter itself, where
  the deviance has curvature, rather than in its logit, which maps the
  edge to infinity.
- A function of time is the model's own (``sf`` with the extra mass and
  the offset), and at a time before the estimated offset it is at the
  edge of its range at the estimate but not over the whole region: its
  bound is searched from a point of the region where the offset is below
  that time (``_OffsetStartSearch``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from copy import copy
from typing import Any, cast

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval._likelihood_ratio.search import LR_RESOLVED as _LR_RESOLVED
from surpyval._likelihood_ratio.search import LR_UNREACHABLE as _LR_UNREACHABLE
from surpyval._likelihood_ratio.search import LikelihoodProblem, LimitFit
from surpyval._likelihood_ratio.search import LRCoord as _LRCoord
from surpyval._likelihood_ratio.search import LRPath as _LRPath
from surpyval._likelihood_ratio.search import PsiBoundSearch as _PsiBoundSearch
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.utils.validation import BOUNDS, CB_ON, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

#: A profile deviance at the closed edge of ``lfp_p`` or ``f0`` below this
#: means the estimate is on the edge (``ExtendedLikelihoodRatio``): the
#: side away from it is walked out in the parameter itself.
_LR_ON_EDGE = 1e-3

#: The most points ``ExtendedLikelihoodRatio._towards_limit`` solves on
#: the offset's profile, at ``spread * 10**k`` below its estimate.
_LR_LIMIT_RUNGS = 8

#: The most the deviance rises from the fit to ``lfp_p`` at 1, the others
#: held, for the searches to move it in its edge coordinate
#: (``ExtendedLikelihoodRatio._lr_edges``): the rise that sets the
#: coordinate's own scale, so 1 is within that scale of the estimate.
_LR_NEAR_EDGE = 1.0

#: The first step of that walk where the parameter has no Wald standard
#: error (an estimate on the edge has none).
_LR_EDGE_STEP = 1e-3


class _OffsetStartSearch(_PsiBoundSearch):
    """``_PsiBoundSearch`` for a function that is at an edge of its range
    at the estimate but not over the whole likelihood region: the
    survival at a time before the estimated offset is 1 there (its logit
    is infinite), and below 1 wherever the region holds an offset below
    that time.

    The bound on the side away from the edge is searched as usual, from
    the point of the region found so far (the parameters' walks and the
    traced boundary) where the function is most extreme on that side; the
    side at the edge is the edge. Where no point of the region found has
    the function inside its range, both bounds are the edge, as for a
    plain model.
    """

    def run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        psi_hat = self.psi_of(self.theta_of(self.u_hat))
        if not onp.isinf(psi_hat):
            return super().run(want_lower, want_upper, seeds, trace)
        side = 1.0 if psi_hat > 0 else -1.0
        best, best_psi = None, np.nan
        points = [u for group in seeds for u in group] + list(trace or [])
        with np.errstate(all="ignore"):
            for u in points:
                u = self.model._lr_start(u, self.box)
                psi = self.psi_of(self.theta_of(u))
                if not onp.isfinite(psi) or not self.dev_u(u) <= self.crit:
                    continue
                if best is None or side * (psi - best_psi) < 0:
                    best, best_psi = u, float(psi)
        if best is None:
            return psi_hat, psi_hat
        # The searches' origin and first start: a point of the region
        # where the function is inside its range.
        self.u_hat = np.asarray(best, dtype=float)
        lower, upper = super().run(
            want_lower and side > 0, want_upper and side < 0, seeds, trace
        )
        if side > 0:
            return lower, psi_hat if want_upper else np.nan
        return psi_hat if want_lower else np.nan, upper


class ExtendedProblem(LikelihoodProblem):
    """The likelihood an ``ExtendedLikelihoodRatio``'s searches move
    over: the model's, as a function of the vector ``phi`` of every
    fitted parameter (``gamma``, the core parameters, ``lfp_p``, ``f0``),
    with its known hazard ratio, within their declared bounds; and the
    model's own functions at ``phi`` for a band. Read from ``searches``
    as they are when asked."""

    def __init__(self, searches: ExtendedLikelihoodRatio) -> None:
        self.searches = searches

    @property
    def family(self) -> Any:
        return self.searches.dist

    def full_neg_ll(self, theta: npt.NDArray) -> float:
        e = self.searches
        core, gamma, p, f0 = e._split(np.asarray(theta, dtype=float))
        return float(
            e.dist._neg_ll_func(e.surv_data, *core, gamma, f0, p, hr=e.hr)
        )

    def declared_bounds(self) -> list[tuple[Any, Any]]:
        return self.searches._bounds

    def mp_neg_ll(self) -> Callable[[list], Any] | None:
        """The likelihood at 50 digits of an offset model with no other
        extra parameter (no limited failure proportion, zero inflation or
        hazard ratio): the distribution's of the times less the offset
        (``precision.parametric_neg_ll``); ``None`` otherwise, or where
        the family gives no functions at 50 digits."""
        from surpyval._likelihood_ratio.precision import parametric_neg_ll

        e = self.searches
        if (
            e._gamma_idx is None
            or e._p_idx is not None
            or e._f0_idx is not None
            or e.hr != 1.0
        ):
            return None
        base = parametric_neg_ll(e.dist, e.surv_data)
        if base is None:
            return None
        g, core = e._gamma_idx, list(e._core_idx)

        def neg_ll(phi: list) -> Any:
            return base([phi[k] for k in core], phi[g])

        return neg_ll

    def limit_fits(self) -> list[LimitFit]:
        """The family an offset model tends to as its offset runs to
        minus infinity, fitted to the data (``_lr_offset_limit``), with
        the offset's lower side as its path and the sides of the core
        parameters that run to it (``family._offset_limit_sides``)."""
        e = self.searches
        fit = e._lr_offset_limit()
        if fit is None:
            return []
        assert e._gamma_idx is not None
        core = getattr(e.dist, "_offset_limit_sides", ())
        sides = tuple((e._core_idx[k], float(d)) for k, d in core)
        return [LimitFit(fit, (e._gamma_idx, -1.0), sides)]

    def limits(self) -> list[tuple[float, float]]:
        # The offset's upper bound is already the data's (``_offset_upper``)
        return [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self.searches._bounds
        ]

    def profile_starts(self) -> Callable[..., list] | None:
        """The family's own starts for a profile search and, of a
        limited-failure model, the fit with ``lfp_p`` at the share of the
        units that failed (``_lr_failed_share``).

        With another parameter held, the likelihood can have two minima in
        ``lfp_p`` and the rest: at 1, where the model is the plain one with
        a later life, and inside, where the units that survived never
        fail. The searches start from the fit and from the walk's own
        points, so with the estimate at or near 1 they could all end at
        the first: a Weibull's 80% upper bound on ``beta`` came back open
        where it is 5.81. Without right truncation the best ``lfp_p`` is
        never below the share that failed, whatever the other parameters,
        so that share is the other end to start from."""
        family = super().profile_starts()
        share = self.searches._lr_failed_share()
        if share is None:
            return family

        def starts(searches: Any, theta: npt.NDArray, idx: int) -> list:
            out = [] if family is None else list(family(searches, theta, idx))
            if idx != searches._p_idx:
                at = onp.array(theta, dtype=float)
                at[searches._p_idx] = share
                out.append(at)
            return out

        return starts

    def function(self, name: str) -> Callable[..., Any]:
        """The model's own function ``name`` at ``phi``, ``f(x, *phi)``,
        of the time itself (``gamma`` is in ``phi``: the mixin's searches
        subtract the searches' ``gamma``, 0)."""
        e = self.searches

        def f(x: npt.NDArray, *phi: Any) -> Any:
            with np.errstate(all="ignore"):
                value = getattr(e._at(onp.asarray(phi)), name)(x)
                return onp.atleast_1d(onp.asarray(value, dtype=onp.float64))

        return f


class ExtendedLikelihoodRatio(EstimateAtOneHalf):
    """The likelihood-ratio searches of a fitted offset, limited-failure
    or zero-inflated :class:`Parametric` model ``model``, over the vector
    ``phi`` of its fitted parameters in the order of ``model.param_map``:
    ``gamma`` first with an offset, the distribution's parameters, then
    ``lfp_p`` and ``f0``.

    ``held`` adds parameters (by position in ``phi``) to those the user
    fixed: the summary bounds of a limited-failure model with its
    proportion at 1 search the slice of the region where it stays there
    (see ``Parametric._lr_summary``).
    """

    method = "MLE"
    # What the mixin's own entry points check: the extra parameters are
    # in ``phi`` here, and its functions of time take ``phi`` whole.
    offset = False
    lfp = False
    zi = False
    gamma = 0.0
    f0 = 0.0
    lfp_p = 1.0
    _psi_search_class = _OffsetStartSearch

    def __init__(self, model: Any, held: set[int] | None = None) -> None:
        self.model = model
        self.dist = model.dist
        self.surv_data = model.surv_data
        # A known hazard ratio enters the likelihood, held fixed
        self.hr = float(getattr(model, "hr", 1.0))
        pmap = model.param_map
        self.names = sorted(pmap, key=pmap.__getitem__)
        core_names = sorted(
            model.dist.param_map, key=model.dist.param_map.__getitem__
        )
        self._core_idx = [pmap[name] for name in core_names]
        self._gamma_idx = pmap.get("gamma") if model.offset else None
        self._p_idx = pmap.get(model.lfp_name) if model.lfp else None
        self._f0_idx = pmap.get("f0") if model.zi else None
        # An offset's profiles tend to a limiting model along narrow
        # valleys (a Gamma's to the Normal): ``_lr_follow_valley``
        self._follows_valleys = self._gamma_idx is not None
        phi = onp.empty(len(self.names))
        phi[self._core_idx] = onp.asarray(model.params, dtype=float)
        for idx, value in (
            (self._gamma_idx, model.gamma),
            (self._p_idx, model.lfp_p),
            (self._f0_idx, model.f0),
        ):
            if idx is not None:
                phi[idx] = float(value)
        self.params = phi
        self._bounds = [
            (lo, hi) for lo, hi in model.bounds  # gamma's upper: the data's
        ]
        # The closed edges: the plain model is there.
        self._closed_edges: dict[int, float] = {}
        if self._p_idx is not None:
            self._closed_edges[self._p_idx] = 1.0
        if self._f0_idx is not None:
            self._closed_edges[self._f0_idx] = 0.0
        self._held = set(model._user_fixed_idx()) | set(held or ())
        # A copy of the model whose parameters are set to the point a
        # function is evaluated at (``_at``): its own functions, with the
        # offset, the extra mass and their guards.
        self._scratch = copy(model)
        self.hess_inv = self._wald_covariance()

    # -- what the searches read --------------------------------------------
    def _user_fixed_idx(self) -> set:
        return self._held

    def _lr_extended(self) -> None:
        # These are the searches over every fitted parameter already (a
        # hazard ratio, ``self.hr``, is in their likelihood and functions)
        return None

    def _lr_problem(self) -> ExtendedProblem:
        """The likelihood the searches move over (``ExtendedProblem``),
        kept (dropped when the searches pickle, as every ``_lr_``
        attribute is). The mixin's hooks (``_lr_full_neg_ll``,
        ``_lr_lean_data``, ``_lr_declared_bounds``, ``_lr_limits``,
        ``_lr_plain``, ``_lr_function``) ask it."""
        kept = self.__dict__.get("_lr_problem_kept")
        if kept is None:
            kept = self.__dict__["_lr_problem_kept"] = ExtendedProblem(self)
        return kept

    def _lr_failed_share(self) -> float | None:
        """The share of the units that failed, where ``lfp_p`` is searched
        for and some did not; ``None`` otherwise."""
        if self._p_idx is None or self._p_idx in self._held:
            return None
        c = onp.asarray(self.surv_data.c)
        n = onp.asarray(self.surv_data.n, dtype=float)
        share = float(n[c != 1].sum() / n.sum())
        return share if 0.0 < share < 1.0 else None

    def _split(self, phi: npt.NDArray) -> tuple[npt.NDArray, Any, Any, Any]:
        """``(core, gamma, p, f0)`` of the vector ``phi``."""
        core = phi[self._core_idx]
        gamma = 0.0 if self._gamma_idx is None else phi[self._gamma_idx]
        p = 1.0 if self._p_idx is None else phi[self._p_idx]
        f0 = 0.0 if self._f0_idx is None else phi[self._f0_idx]
        return core, gamma, p, f0

    def _at(self, phi: npt.NDArray) -> Any:
        """The model at ``phi`` (the copy ``_scratch``, set there)."""
        core, gamma, p, f0 = self._split(onp.asarray(phi, dtype=float))
        s = self._scratch
        s.params = onp.array(core, dtype=float)
        s.gamma = float(gamma)
        s.lfp_p = float(p)
        s.f0 = float(f0)
        # (``mean`` keeps what it computed)
        s.__dict__.pop("_mean", None)
        return s

    def _wald_covariance(self) -> npt.NDArray:
        """The scale the searches start from (``hess_inv``): the inverse
        of the likelihood's Hessian over the free parameters, the offset
        among them, taken in the search coordinates and carried to
        ``phi``; ``nan`` for a parameter on the closed edge of its space,
        or wherever the Hessian is not positive definite there (the
        offset's likelihood is not regular for a shape below 2), where
        the model's own covariance is used for the others. The searches
        go on without a scale where it is ``nan``."""
        k = len(self.params)
        out = onp.full((k, k), onp.nan)
        coords, _ = self._lr_coords()
        free = [
            j
            for j in range(k)
            if j not in self._held
            and onp.isfinite(coords[j].to_u(self.params[j]))
            and abs(coords[j].to_u(self.params[j])) < 30.0
        ]
        if free:
            u_hat = onp.array([coords[j].to_u(self.params[j]) for j in free])

            def nll_u(u: npt.NDArray) -> float:
                phi = onp.array(self.params, dtype=float)
                phi[free] = [coords[j].from_u(v) for j, v in zip(free, u)]
                return float(self._lr_full_neg_ll(phi))

            try:
                from numdifftools import Hessian  # type: ignore

                with np.errstate(all="ignore"):
                    hess = onp.asarray(Hessian(nll_u)(u_hat), dtype=float)
                    cov_u = onp.linalg.inv(hess)
                    onp.linalg.cholesky(cov_u)
                slopes = onp.array(
                    [coords[j].slope(self.params[j]) for j in free]
                )
                cov = cov_u * onp.outer(slopes, slopes)
                if onp.all(onp.isfinite(cov)):
                    out[onp.ix_(free, free)] = cov
                    return out
            except (onp.linalg.LinAlgError, ValueError, ArithmeticError):
                pass
        # The model's covariance (the distribution's parameters, lfp_p,
        # f0), without the offset's
        kept: Any = getattr(self.model, "_covariance", None)
        if kept is not None:
            cov = kept
            order = list(self._core_idx)
            for idx in (self._p_idx, self._f0_idx):
                if idx is not None:
                    order.append(idx)
            cov = onp.asarray(cov, dtype=float)
            if cov.shape == (len(order), len(order)):
                out[onp.ix_(order, order)] = cov
        for j, edge in self._closed_edges.items():
            if self.params[j] == edge:
                out[j, :] = onp.nan
                out[:, j] = onp.nan
        return out

    # -- the parameters' sides -------------------------------------------
    def _edge_deviance(self, idx: int) -> float:
        """The profile deviance with ``lfp_p`` or ``f0`` (``idx``) on its
        closed edge, kept."""
        kept = self.__dict__.setdefault("_lr_edge_dev", {})
        if idx not in kept:
            nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
            edge = self._closed_edges[idx]
            with np.errstate(all="ignore"):
                nll = self._profile_neg_ll(idx, edge)
            dev = 2.0 * (nll - nll_hat)
            # A profile a hair below the estimate's is the estimate on the
            # edge, where the fit stopped short of it
            kept[idx] = max(float(dev), 0.0) if not onp.isnan(dev) else dev
        return kept[idx]

    def _lr_edges(self) -> list[tuple[float | None, float | None]]:
        """The edge coordinates' scales
        (``LikelihoodRatioSearches._lr_edges``), with one for ``lfp_p``
        wherever its closed edge, 1, is within that scale of the estimate
        (``_LR_NEAR_EDGE``).

        The searches moved ``lfp_p`` in its logit, scaled by the logit's
        Wald standard error. With the estimate at 1, where the fit stops a
        few millionths short, or a few thousandths below it, that is in
        the hundreds or thousands: a search from the estimate ran to the
        end of the logit, or did not move, and kept an ``lfp_p`` of 1
        where the deviance falls all the way in to 0.4. It read the plain
        model's profile for the limited-failure one's: a Weibull's 95%
        upper bound on ``beta`` was 4.44 for 6.05, with no warning
        (#2026)."""
        edges = super()._lr_edges()
        idx = self._p_idx
        if idx is None or idx in self._held or edges[idx][1] is not None:
            return edges
        theta = onp.asarray(self.params, dtype=float)
        key = theta.tobytes()
        kept = self.__dict__.get("_lr_p_edge_kept")
        if kept is None or kept[0] != key:
            at_one = theta.copy()
            at_one[idx] = 1.0
            scale = None
            with ignoring_warnings(), onp.errstate(all="ignore"):
                nll_hat = float(self._lr_neg_ll(theta))
                # (``_lr_raw_neg_ll``: 1 can be a little better than a fit
                # that stopped short of it, where ``_lr_neg_ll`` is nan)
                rise = 2.0 * (float(self._lr_raw_neg_ll(at_one)) - nll_hat)
                if rise <= _LR_NEAR_EDGE:
                    scale = self._lr_edge_scale(idx, 1.0, -1.0, 1.0, nll_hat)
            kept = self.__dict__["_lr_p_edge_kept"] = (key, scale)
        out = list(edges)
        out[idx] = (edges[idx][0], kept[1])
        return out

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """One side of the likelihood-ratio interval on ``phi[idx]``; see
        ``LikelihoodRatioSearches._lr_param_side``.

        For ``lfp_p`` and ``f0`` a side towards their closed edge (1 and
        0) is the edge wherever the profile deviance there is within
        ``crit``: the plain model is not excluded. With the estimate on
        the edge (the deviance there below ``_LR_ON_EDGE``) the other side
        is walked out in the parameter itself (``_lr_side_from_edge``)."""
        edge = self._closed_edges.get(idx)
        if edge is None:
            if self._corner_side(idx, crit, direction):
                coords, _ = self._lr_coords()
                return float(coords[idx].edge(direction))
            if self._limit_side(idx, crit, direction):
                return self._side_is_edge(idx, crit, direction)
            value = super()._lr_param_side(idx, crit, direction)
            value = self._offset_to_corner(idx, crit, direction, value)
            # An open side (no crossing found, ``_lr_param_side``) is
            # settled by the limit as one not found is: the edge, exactly,
            # where the profile converges on a limit inside the region
            key = self._lr_key(idx, crit, direction)
            opened = key in self.__dict__.get("_lr_open", {})
            limited = self._offset_to_limit(
                idx, crit, direction, onp.nan if opened else value
            )
            return value if opened and onp.isnan(limited) else limited
        key = self._lr_key(idx, crit, direction)
        cache = self.__dict__.setdefault("_lr_sides", {})
        if key in cache:
            return cache[key]
        theta_hat = float(self.params[idx])
        d_edge = self._edge_deviance(idx)
        toward = direction * (edge - theta_hat) >= 0
        if toward and d_edge <= crit:
            cache[key] = float(edge)
            self.__dict__.setdefault("_lr_points", {})[key] = []
            return float(edge)
        if not toward and d_edge < _LR_ON_EDGE:
            value = self._lr_side_from_edge(idx, crit, direction, key)
            cache[key] = value
            return value
        return super()._lr_param_side(idx, crit, direction)

    def _offset_to_corner(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """The offset's upper side where its walk ran into noise a hair
        below the first failure: the first failure. Near the corner the
        searches stop at whichever wall the refused likelihood leaves
        them (``_corner_side``), and the deviance there is noise
        (``_lr_walk``'s *Resolution*); the walk had got within the corner
        gap of ``_lr_corner`` before it, which is where the offset's
        interval ends."""
        if not (onp.isnan(value) and idx == self._gamma_idx and direction > 0):
            return value
        hi = self._bounds[idx][1]
        key = self._lr_key(idx, crit, direction)
        unresolved = self.__dict__.get("_lr_unresolved", {})
        beyond = unresolved.get(key)
        if hi is None or beyond is None:
            return value
        if float(hi) - beyond > 1e-6 * (float(hi) - float(self.params[idx])):
            return value
        del unresolved[key]
        self.__dict__["_lr_sides"][key] = float(hi)
        return float(hi)

    def _lr_offset_limit(self) -> Any:
        """The family's limit as the offset runs to -inf
        (``fitters.mle.offset_limit_fit``), fitted to the data, kept;
        ``None`` where there is no such limit (see ``_limit_deviance``)."""
        if "_lr_offset_limit_kept" not in self.__dict__:
            fit = None
            if self._gamma_idx is not None and not self._held:
                from .fitters.mle import offset_limit_fit

                fit = offset_limit_fit(self.model)()
                if fit is not None and not onp.isfinite(fit._neg_ll):
                    fit = None
            self.__dict__["_lr_offset_limit_kept"] = fit
        return self.__dict__["_lr_offset_limit_kept"]

    def _lr_limit_nll(self) -> float | None:
        """The negative log-likelihood of the family's limit as the offset
        runs to -inf (``_lr_offset_limit``); ``None`` where there is no
        such limit (see ``_limit_deviance``)."""
        fit = self._lr_offset_limit()
        return None if fit is None else float(fit._neg_ll)

    def _lr_supremum_nll(self) -> float | None:
        """The family's limit as the offset runs to -inf
        (``_lr_limit_nll``) where it fits the data better than the fit:
        the likelihood's supremum is then there, not at the fit (which
        has run off towards it, or stopped at a lower local maximum), and
        the deviances of the likelihood-ratio bounds are measured from it
        (``_lr_reference_nll``). An offset LogNormal of 40 near-Normal
        values stopped at gamma = -68.1, its deviance from the Normal
        0.375: its bounds were measured from that point, and too wide."""
        return self._lr_limit_nll()

    def _limit_deviance(self) -> float | None:
        """The deviance of the family's limit as the offset runs to -inf
        (the Normal for a Gamma or a LogNormal, the Logistic for a
        LogLogistic, the smallest extreme value distribution for a
        Weibull; ``fitters.mle.offset_limit``) against the fit, kept;
        ``None`` where there is no such limit (no offset, a limited
        failure population, zero inflation, a hazard ratio, a family
        without one, or a parameter held fixed, which the limit cannot
        follow) or its own fit is not a verified maximum."""
        if "_lr_limit_dev" not in self.__dict__:
            dev = None
            if self._gamma_idx is not None and not self._held:
                nll = self._lr_limit_nll()
                if nll is not None:
                    nll_hat = self._lr_neg_ll(
                        onp.asarray(self.params, dtype=float)
                    )
                    dev = 2.0 * (nll - nll_hat)
                    dev = float(dev) if onp.isfinite(dev) else None
            self.__dict__["_lr_limit_dev"] = dev
        return self.__dict__["_lr_limit_dev"]

    def _towards_limit(self, d_lim: float) -> list[float]:
        """The profile deviance of the offset at ``gamma_hat - spread *
        10**k``, ``k = 0, 1, ...`` (``spread`` the range of the data),
        while the searches settle it (``_profile_neg_ll`` gives ``nan``
        where they cannot) and it stays within ``_LR_RESOLVED`` of the
        limit's deviance ``d_lim`` or below it, kept."""
        if "_lr_towards_limit" not in self.__dict__:
            idx = self._gamma_idx
            assert idx is not None
            theta_hat = float(self.params[idx])
            nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
            x = onp.asarray(self.surv_data.x, dtype=float)
            x = x[onp.isfinite(x)]
            spread = float(x.max() - x.min()) if x.size else 0.0
            spread = spread if spread > 0 else max(1.0, abs(theta_hat))
            devs: list[float] = []
            for k in range(_LR_LIMIT_RUNGS):
                with np.errstate(all="ignore"):
                    nll = self._profile_neg_ll(
                        idx, theta_hat - spread * 10.0**k
                    )
                dev = 2.0 * (nll - nll_hat)
                if not onp.isfinite(dev) or dev > d_lim + _LR_RESOLVED:
                    break
                devs.append(float(dev))
            self.__dict__["_lr_towards_limit"] = devs
        return self.__dict__["_lr_towards_limit"]

    def _lr_edge_limit(
        self, idx: int, direction: Any, nll_hat: float
    ) -> float | None:
        """The offset's lower side runs to the family's limit as the
        offset runs to -inf: its deviance there is the limit's
        (``_limit_deviance``), from ``nll_hat``."""
        if idx == self._gamma_idx and direction < 0:
            nll = self._lr_limit_nll()
            if self._limit_deviance() is None or nll is None:
                return None
            return float(2.0 * (nll - nll_hat))
        return super()._lr_edge_limit(idx, direction, nll_hat)

    def _limit_side(self, idx: int, crit: float, direction: Any) -> bool:
        """Whether the offset's lower side is minus infinity because the
        family's limit as the offset runs to -inf (``_limit_deviance``)
        fits the data at least as well as the offset fit (its deviance
        at most ``_LR_RESOLVED``, and below ``crit``).

        The likelihood's supremum is then at the limit (or the fit has
        run off towards it), not at a finite offset, so no offset down to
        -inf is excluded. The walk is not run: far out it reads noise as
        a crossing (an offset LogNormal of 40 near-Normal values, limit
        deviance -0.34, gave -3.4e14 at 99%; LogLogistic fits run off to
        offsets of -4e4 gave -2.8e8) or gives up (``nan``)."""
        if not (idx == self._gamma_idx and direction < 0):
            return False
        d_lim = self._limit_deviance()
        return d_lim is not None and d_lim <= min(_LR_RESOLVED, crit)

    def _offset_to_limit(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float:
        """The offset's lower side where its walk could not settle the
        profile (``value`` nan): minus infinity where the family's limit
        as the offset runs to -inf is inside the region.

        As the offset runs to -inf the profile deviance tends to the
        limit's (``_limit_deviance``), along a valley the searches lose
        far out (a Weibull's shape and scale run to infinity together,
        and its likelihood loses its last digits there), so the walk gave
        up before the edge. The bound is the edge where the limit's
        deviance is below ``crit``, and the profile on the way to it
        (``_towards_limit``) stays below ``crit``, rising at each of at
        least three settled points, the last within a quarter of the gap
        between the limit's deviance and ``crit`` of the limit's. Then
        the profile is converging on a limit inside the region. Otherwise
        ``value`` (``nan``, with the warning) stands: the bound is not
        determined."""
        if not (onp.isnan(value) and idx == self._gamma_idx and direction < 0):
            return value
        d_lim = self._limit_deviance()
        if d_lim is None or d_lim + _LR_RESOLVED >= crit:
            return value
        devs = self._towards_limit(d_lim)
        rising = all(b > a for a, b in zip(devs, devs[1:]))
        if not (
            len(devs) >= 3
            and rising
            and max(devs) < crit
            and d_lim - devs[-1] <= 0.25 * (crit - d_lim)
        ):
            return value
        return self._side_is_edge(idx, crit, direction)

    def _side_is_edge(self, idx: int, crit: float, direction: Any) -> float:
        """Keep the edge of parameter ``idx``'s space as its side
        ``direction`` at ``crit``, and return it."""
        coords, _ = self._lr_coords()
        edge = float(coords[idx].edge(direction))
        key = self._lr_key(idx, crit, direction)
        self.__dict__.get("_lr_unresolved", {}).pop(key, None)
        self.__dict__.get("_lr_open", {}).pop(key, None)
        self.__dict__.setdefault("_lr_sides", {})[key] = edge
        self.__dict__.setdefault("_lr_points", {}).setdefault(key, [])
        return edge

    def _lr_side_from_edge(
        self, idx: int, crit: float, direction: Any, key: tuple
    ) -> float:
        """The side ``direction`` of the interval on ``lfp_p`` or ``f0``
        (``idx``) whose estimate is on its closed edge, walked out in the
        parameter itself: steps doubling from its Wald standard error
        (``_LR_EDGE_STEP`` without one) to the first that reaches
        ``crit``, that step walked again in eight, and the crossing solved
        by ``brentq``; the far edge of the space where the deviance stays
        below ``crit`` to it (it cannot: there the data have no
        likelihood); ``nan`` where the deviance is not finite.

        In the logit, which the other parameters' walks move in, the edge
        is at infinity, and the deviance rises by about 1e-8 per unit
        there: the walk took that for a profile levelling off below the
        critical value, and the bound for the far edge."""
        coords, _ = self._lr_coords()
        coord: _LRCoord = coords[idx]
        far = coord.lo if direction < 0 else coord.hi
        theta_hat = float(self.params[idx])
        nll_hat = self._lr_neg_ll(onp.asarray(self.params, dtype=float))
        path = _LRPath()
        solved: dict[float, float] = {}

        def dev(v: float) -> float:
            v = float(v)
            if v not in solved:
                nll = self._profile_neg_ll(idx, v, path=path)
                solved[v] = 2.0 * (nll - nll_hat)
            return solved[v]

        def f(v: float) -> float:
            d = dev(v)
            return (_LR_UNREACHABLE if d == np.inf else d) - crit

        # Always a matrix here: these searches set their own
        # (``_wald_covariance``, ``nan`` where it has no scale)
        cov = cast(npt.NDArray, self._lr_wald_cov())
        var = cov[idx, idx]
        step = float(onp.sqrt(var)) if onp.isfinite(var) and var > 0 else 0.0
        step = step if step > 0 else _LR_EDGE_STEP
        prev = theta_hat
        value = onp.nan
        with np.errstate(all="ignore"):
            for _ in range(80):
                v = theta_hat + direction * step
                step *= 2.0
                at_far = direction * (v - far) >= 0
                if at_far:
                    v = float(far)
                if dev(v) >= crit:
                    for s in onp.linspace(prev, v, 9)[1:]:
                        if dev(s) >= crit:
                            a, b = sorted((prev, float(s)))
                            try:
                                value = float(
                                    brentq(f, a, b, xtol=1e-12, rtol=1e-10)
                                )
                            except ValueError:
                                value = onp.nan
                            break
                        if not onp.isfinite(dev(s)):
                            break
                        prev = float(s)
                    break
                if not onp.isfinite(dev(v)):
                    break
                if at_far:
                    value = float(far)
                    break
                prev = v
        self._lr_keep_points(idx, key, coord, path, crit, nll_hat)
        return value

    def _ensure_surv_data(self) -> None:
        # (the model's, which it made available)
        return None

    # -- an offset fit on the first failure ---------------------------------
    def _lr_unbounded_fit(self) -> bool:
        """Whether the offset fit is not a maximum because the likelihood
        is unbounded as the offset approaches the first failure: its own
        likelihood is not finite; or it rises towards the first failure
        (the deviance with the offset moved half its gap there, the other
        parameters held, is below 0, or no double lies between) and the
        base density at its origin is not finite and positive, so that
        it rises without bound (infinite for a Weibull, Gamma or
        LogLogistic shape below 1; the LogNormal's along a path; Smith,
        1985; Cheng and Amin, 1983, as at the corner, ``_lr_corner``).
        There is then no maximum-likelihood estimate. An Exponential's
        density is finite and positive at its origin: its likelihood
        rises to a genuine maximum on the first failure."""
        j = self._gamma_idx
        if j is None or j in self._held:
            return False
        hi = self._bounds[j][1]
        if hi is None:
            return False
        theta = onp.asarray(self.params, dtype=float)
        with np.errstate(all="ignore"), ignoring_warnings():
            nll_hat = float(self._lr_raw_neg_ll(theta))
            if not onp.isfinite(nll_hat):
                return True
            origin = onp.ravel(
                onp.asarray(
                    self.dist.df(onp.array([0.0]), *theta[self._core_idx]),
                    float,
                )
            )[0]
            if onp.isfinite(origin) and origin > 0:
                return False
            half = theta.copy()
            half[j] = theta[j] + 0.5 * (float(hi) - theta[j])
            if half[j] in (theta[j], float(hi)):
                return True
            nll_half = float(self._lr_raw_neg_ll(half))
        return bool(onp.isfinite(nll_half) and nll_half < nll_hat)

    def _lr_rises_to_edge(self, theta: npt.NDArray) -> bool:
        """Whether the likelihood at ``theta`` keeps rising as the offset
        moves towards the first failure, the rest held, at every halving
        of its gap down to the last double: unbounded there (a
        LogNormal's), not a maximum short of it. A likelihood that is not
        finite at ``theta`` counts as rising."""
        j = cast(int, self._gamma_idx)
        hi = float(self._bounds[j][1])
        with np.errstate(all="ignore"), ignoring_warnings():
            last = float(self._lr_raw_neg_ll(theta))
            if not onp.isfinite(last):
                return True
            point = theta.copy()
            while True:
                nxt = point[j] + 0.5 * (hi - point[j])
                if nxt in (point[j], hi):
                    return True
                point[j] = nxt
                nll = float(self._lr_raw_neg_ll(point))
                if not (onp.isfinite(nll) and nll < last):
                    return False
                last = nll

    def _refuse_unbounded_fit(self) -> None:
        """A likelihood-ratio bound of an offset fit whose likelihood is
        unbounded at the first failure (``_lr_unbounded_fit``) is
        refused: the interval is defined from the maximum, and there is
        none."""
        j = self._gamma_idx
        if j is None or not self._lr_unbounded_fit():
            return
        hi = float(self._bounds[j][1])
        theta = onp.asarray(self.params, dtype=float)
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(
                    self.dist.df(onp.array([0.0]), *theta[self._core_idx]),
                    float,
                )
            )[0]
        # A family whose theory has its likelihood unbounded for all data
        # (the LogNormal's, along a path: Hill 1963) is unbounded whatever
        # the probe with the rest held finds.
        theory = getattr(self.dist, "_offset_unbounded", None)
        if (
            theory is None
            and not onp.isposinf(origin)
            and not self._lr_rises_to_edge(theta)
        ):
            # The density at the offset is 0 (a Weibull shape above 1):
            # the likelihood rises towards the first failure from the fit
            # and turns down before it, so the fit is short of a maximum
            # inside
            raise ValueError(
                "method='lr': this offset fit is not the maximum of the "
                "likelihood, which still rises as the offset moves towards "
                f"the first failure ({hi:.6g}) and has its maximum short of "
                "it. Refit (from another start, init=...), or fix the "
                "offset with fixed={'gamma': value}."
            )
        why = (
            "the density at the offset is infinite, or grows without "
            "bound, as a shape below 1 makes it"
            if theory is None
            else "for every sample, along a path to it"
        )
        raise ValueError(
            "method='lr': the likelihood of this offset fit is unbounded "
            f"as the offset approaches the first failure ({hi:.6g}; {why}), "
            "so there is no maximum-likelihood estimate and no "
            f"likelihood-ratio interval ({theory or 'Smith 1985'}). Fit "
            "with how='MPS' (maximum product of spacings, Cheng and Amin "
            "1983) and use method='bootstrap', or fix the offset with "
            "fixed={'gamma': value}."
        )

    # -- the offset's corner ------------------------------------------------
    def _lr_corner(self, crit: float) -> bool:
        """Whether the likelihood region at ``crit`` reaches the corner of
        an offset model where the likelihood is unbounded: the offset on
        the first failure, with a base density at its origin that is not
        finite and positive (a Weibull, Gamma or LogLogistic shape below
        1 makes it infinite; the LogNormal reaches it along a path on
        which the likelihood grows without bound; Smith, 1985, Hill,
        1963). The offset's interval then runs up to the first failure
        (its profile deviance stays below ``crit`` there), and the region
        holds points of any likelihood: the extreme of a function over it
        is not defined. An Exponential's density is finite and positive
        at its origin, and its maximum on the first failure is genuine.
        """
        j = self._gamma_idx
        if j is None or j in self._held:
            return False
        hi = self._bounds[j][1]
        if hi is None:
            return False
        core = onp.asarray(self.params[self._core_idx], dtype=float)
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(self.dist.df(onp.array([0.0]), *core), float)
            )[0]
        if onp.isfinite(origin) and origin > 0:
            return False
        # Reached at a lower level, it is reached at this one: the region
        # grows with the level (the walk there can stop a hair short of
        # the first failure, where its searches lose the narrow valley)
        reached = self.__dict__.setdefault("_lr_corner_at", set())
        if any(c <= crit for c in reached):
            return True
        gap = float(hi) - self._lr_param_side(j, crit, 1.0)
        if gap <= 1e-6 * (float(hi) - float(self.params[j])):
            reached.add(float(crit))
            return True
        return False

    def _infinite_at_origin(self, core: npt.NDArray) -> bool:
        """Whether the base density at its origin is infinite at the core
        parameters ``core`` (a Weibull, Gamma or LogLogistic shape below
        1): with the offset on the first failure the likelihood there is
        unbounded."""
        with np.errstate(all="ignore"):
            origin = onp.ravel(
                onp.asarray(self.dist.df(onp.array([0.0]), *core), float)
            )[0]
        return bool(onp.isposinf(origin))

    def _corner_side(self, idx: int, crit: float, direction: Any) -> bool:
        """Whether the side ``direction`` of the interval on the core
        parameter ``idx`` is the edge of its space because the region at
        ``crit`` reaches the offset's corner (``_lr_corner``).

        There the region holds every core point whose base density at its
        origin is infinite, with the offset a hair below the first
        failure: the likelihood is unbounded at each, so no such point is
        excluded at any level, and those points are joined to one another
        through the corner. Where values of ``idx`` towards its edge have
        such points (a Gamma ``alpha`` below 1 and every ``beta``, with the
        shape below 1), the side is that edge. The profile walk cannot find
        it: the searches' likelihood above the fit's maximum is refused
        (``_lr_neg_ll``), and the minimum they report near the corner is
        whichever wall they stop at, which changed with the last bits of
        the arithmetic (a 95% bound of 0.081 on a Gamma ``alpha`` whose 80%
        bound was 0, on Linux x86-64 only)."""
        if idx not in self._core_idx:
            return False
        if not self._lr_corner(crit):
            return False
        coords, _ = self._lr_coords()
        k = self._core_idx.index(idx)
        core_hat = onp.asarray(self.params[self._core_idx], dtype=float)
        others = [
            (i, j)
            for i, j in enumerate(self._core_idx)
            if j != idx and j not in self._held
        ]
        coord = coords[idx]
        lo_u, hi_u = coord.ends
        w_hat = float(
            onp.clip(coord.to_u(float(self.params[idx])), lo_u, hi_u)
        )
        grid = onp.linspace(-20.0, 20.0, 81)

        def has_corner_point(value: float) -> bool:
            core = core_hat.copy()
            core[k] = value
            if self._infinite_at_origin(core):
                return True
            for i, j in others:
                u_j = coords[j].to_u(float(self.params[j]))
                lo_j, hi_j = coords[j].ends
                for u in onp.clip(u_j + grid, lo_j, hi_j):
                    trial = core.copy()
                    trial[i] = coords[j].from_u(float(u))
                    if self._infinite_at_origin(trial):
                        return True
            return False

        # Values ever nearer the edge (10, 20 and 40 units of the search
        # coordinate out from the estimate) must each have a corner point.
        steps = (10.0, 20.0, 40.0)
        with np.errstate(all="ignore"):
            for s in steps:
                u = float(onp.clip(w_hat + direction * s, lo_u, hi_u))
                if not has_corner_point(coord.from_u(u)):
                    return False
        return True

    def _warn_corner(self, what: str) -> None:
        warnings.warn(
            f"The likelihood-ratio region of this offset model at this "
            f"level reaches the first failure with its offset, where the "
            f"likelihood is unbounded (the density at the offset is not "
            f"finite and positive, and a smaller shape makes it "
            f"infinite): the data cannot rule out that degenerate fit at "
            f"this level, and the extreme of {what} over the region is "
            f"not defined, so nan is returned. The interval on the offset "
            f"itself, param_cb('gamma', method='lr'), runs up to the first "
            f"failure. A larger alpha_ci, more failures, or "
            f"method='bootstrap' gives a bound.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        check_option("bound", bound, BOUNDS)
        check_option("on", on, CB_ON)
        alpha_ci, bound = signed_side(alpha_ci, bound)
        if self._lr_corner(critical_value(alpha_ci, bound)):
            self._warn_corner(f"{on} at each time")
            t = onp.atleast_1d(t)
            shape = (t.size, 2) if bound == "two-sided" else (t.size,)
            return onp.full(shape, onp.nan)
        return super()._cb_lr(t, on, alpha_ci, bound)

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        alpha_ci, bound = signed_side(alpha_ci, bound)
        if self._lr_corner(critical_value(alpha_ci, bound)):
            self._warn_corner(what)
            n = len(fns)
            shape = (n, 2) if bound == "two-sided" else (n,)
            return onp.full(shape, onp.nan)
        return super()._summary_cb_lr(
            fns, alpha_ci, bound, what, scale, limit_fns
        )
