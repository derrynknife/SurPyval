"""The likelihood-ratio region of a ``ChangePoint`` fit, for the bounds
on a function of its parameters.

The region of a change-point model is long and curved: a slower base
curve with a small ``ratio`` fits nearly as well as a faster one with a
large ``ratio``, and the shared search, which starts from the region's
boundary along straight rays from the estimate, can stop part of the way
along it (#1922: 1.175 for an upper bound of 1.493 at 99%).

One direction of the region is known in closed form. With the shape of
the curve held (its other parameters and ``ratio``), the failures of a
Poisson process expected over the observation, ``M``, scale with one
amplitude, and the log-likelihood is ``n log M - M`` plus a constant: its
maximum is at ``M = n``, and it is ``d`` below that where

    r - 1 - log(r) = d / n,      r = M / n,

whose two roots are ``-W(-exp(-1 - d / n))``, ``W`` the two real branches
of Lambert's function (Cook and Lawless 2007, section 3.2, for the
profile over the amplitude). A function's extreme over the region is then
the extreme, over the shape alone, of the function at one of those two
roots. It is smooth and has no constraint: at the edge of the region the
two roots meet, and move apart as a square root inwards, so the extreme
is inside. ``ChangePointRegion`` finds it by the simplex method
of Nelder and Mead, and gives it to the shared search as one more point of
the region's boundary to start from. The shared search, and the check
after it, are as they are for every other model.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import lambertw

from surpyval._likelihood_ratio.check import instead_text, side_text
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.warnings import caller_stacklevel

#: By a base model's class: the position of the parameter that scales it
#: (the other parameters held), and the parameters at which its cumulative
#: intensity is ``c`` times that at ``p``.
_AMPLITUDE: dict[str, tuple[int, Callable[[npt.NDArray, float], Any]]] = {
    "GoelOkumoto": (0, lambda p, c: (p[0] * c, *p[1:])),
    "YamadaDelayedS": (0, lambda p, c: (p[0] * c, *p[1:])),
    "RayleighDefects": (0, lambda p, c: (p[0] * c, *p[1:])),
    "InflectionS": (0, lambda p, c: (p[0] * c, *p[1:])),
    "HPP": (0, lambda p, c: (p[0] * c, *p[1:])),
    "Duane": (1, lambda p, c: (p[0], p[1] * c, *p[2:])),
    "CrowAMSAA": (0, lambda p, c: (p[0] * c ** (-1.0 / p[1]), *p[1:])),
    "CoxLewis": (0, lambda p, c: (p[0] + np.log(c), *p[1:])),
    "MusaOkumoto": (1, lambda p, c: (p[0] * c, p[1] / c, *p[2:])),
}

#: The simplex search is started again from where it ended, at most this
#: many times, until that moves the function out by less than ``_GAIN``.
_RESTARTS = 6
_GAIN = 1e-6
#: The point given to the shared search is this share of the critical
#: value inside the region, so that rounding does not put it outside.
_INSIDE = 1e-10
#: The share of the critical value at which the region's ends in ``ratio``
#: are taken as starts. At half, a start missed the end of the region
#: where the base curve is a constant rate, which joins it only near its
#: edge (0.461 for an upper bound of 0.502 on an intensity).
_NEAR_END = 0.9


#: Lambert's function's branches of the two roots, below 1 and above it.
_BRANCHES = np.array([0, -1])


class _OverAmplitude:
    """The likelihood of ``fitter`` on the data split ``s``
    (``split_for_nhpp_likelihood``, none right truncated) maximised over
    the amplitude of its cumulative intensity: ``top(theta)`` gives the
    negative log-likelihood there and ``c``, how many times the
    cumulative intensity at ``theta`` has that amplitude. The constant is
    that of ``neg_ll``, read at ``params``."""

    def __init__(
        self,
        fitter: Any,
        s: dict,
        neg_ll: Callable[[npt.NDArray], float],
        params: npt.NDArray,
    ) -> None:
        def joined(*keys: str) -> npt.NDArray:
            return np.concatenate(
                [np.asarray(s[k], dtype=float).ravel() for k in keys]
            )

        self.fitter = fitter
        self.x = joined("x_o")
        # (the stretches with a count of failures come first)
        self.starts = joined(
            "x_left_prev", "x_i_l", "x_o_prev", "x_right_prev"
        )
        self.ends = joined("x_left", "x_i_r", "x_o", "x_right")
        self.counts = joined("n_left", "n_i")
        self.n = float(self.x.size + self.counts.sum())
        self.constant = 0.0
        _, c = self.top(params)
        # (at params, M is n / c, not n)
        here = self.n / c - self.n * (1.0 + np.log(1.0 / c))
        self.constant = neg_ll(params) - here - self.top(params)[0]

    def top(self, theta: npt.NDArray) -> tuple[float, float]:
        """The least negative log-likelihood over the amplitude at the
        shape of ``theta``, and its ``c`` (the class's docstring)."""
        span = self.fitter.cif(self.ends, *theta) - self.fitter.cif(
            self.starts, *theta
        )
        c = self.n / float(np.sum(span))
        ll = float(np.sum(self.fitter.log_iif(self.x, *theta)))
        if self.counts.size:
            counted = span[: self.counts.size]
            seen = self.counts > 0
            ll += float(np.sum(self.counts[seen] * np.log(counted[seen])))
        return self.constant - ll - self.n * np.log(c) + self.n, c


class ChangePointRegion(LikelihoodRegion):
    """``LikelihoodRegion`` of a ``ChangePoint`` fit whose bounds on a
    function of the parameters also start from the function's extreme over
    the region as found over the shape of the curve alone (the module's
    docstring)."""

    #: The base model's entry of ``_AMPLITUDE``, and the likelihood
    #: maximised over the amplitude.
    _scaling: tuple[int, Callable[[npt.NDArray, float], Any]]
    _amplitude: _OverAmplitude

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None = None,
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """``LikelihoodRegion._cb_lr_psi_bounds``, with the extreme over
        the shape on each side asked for added to the traced points."""
        found = [
            self._extreme_over_shape(psi_of, free, crit, side)
            for side, want in ((-1.0, want_lower), (1.0, want_upper))
            if want
        ]
        points = [u for u in found if u is not None]
        return super()._cb_lr_psi_bounds(
            psi_of,
            free,
            crit,
            want_lower,
            want_upper,
            ends,
            box,
            seeds,
            [*(trace or []), *points] if points else trace,
            unsettled=unsettled,
        )

    def _extreme_over_shape(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        direction: float,
    ) -> npt.NDArray | None:
        """The point of the region's boundary, in the search coordinates,
        at which ``psi_of`` is most extreme on the side ``direction``;
        ``None`` where there is none to find (a critical value of 0).

        The search over the shape of the curve runs from the estimate and
        from near each end of the region in ``ratio``
        (``_shape_starts``): a function can have an extreme near each, as
        the intensity before the change does."""
        if not crit > 0:
            return None
        with np.errstate(all="ignore"):
            found = [
                self._shape_search(psi_of, crit, direction, s)
                for s in self._shape_starts(crit)
            ]
        theta = min(found, key=lambda f: f[0])[1]
        if theta is None:
            return None
        coords, _ = self._lr_coords()
        u = np.array([coords[j].to_u(theta[j]) for j in free])
        return u if np.all(np.isfinite(u)) else None

    def _shape(self) -> list[int]:
        """The parameters of the curve's shape, by position."""
        at = self._scaling[0]
        return [j for j in range(len(self.params)) if j != at]

    def _shape_starts(self, crit: float) -> list[npt.NDArray]:
        """The shapes the searches at ``crit`` start from: the estimate's,
        and where ``ratio`` is least and greatest over the region at
        ``_NEAR_END`` of ``crit``, which is inside this one and reaches
        nearly as far. Kept: they depend on the fit and the level
        alone."""
        kept = self.__dict__.setdefault("_lr_shape_starts", {})
        if crit not in kept:
            coords, _ = self._lr_coords()
            shape = self._shape()
            s_hat = np.array([coords[j].to_u(self.params[j]) for j in shape])
            last = coords[-1]
            starts = [s_hat]
            for side in (-1.0, 1.0):
                _, theta = self._shape_search(
                    lambda theta: last.to_u(theta[-1]),
                    _NEAR_END * crit,
                    side,
                    s_hat,
                )
                if theta is not None:
                    starts.append(
                        np.array([coords[j].to_u(theta[j]) for j in shape])
                    )
            kept[crit] = starts
        return kept[crit]

    def _shape_search(
        self,
        psi_of: Callable[[npt.NDArray], float],
        crit: float,
        direction: float,
        start: npt.NDArray,
    ) -> tuple[float, npt.NDArray | None]:
        """The extreme of ``psi_of`` over the region at ``crit`` on the
        side ``direction``, searched for over the shape from ``start``:
        how far out it is, negated (what is minimised), and its point
        (``None``, and ``inf``, where the start has none)."""
        coords, _ = self._lr_coords()
        scaled = self._scaling[1]
        shape = self._shape()
        nll_hat = self._lr_reference_nll()
        inside = crit * (1.0 - _INSIDE)
        top, n = self._amplitude.top, self._amplitude.n

        def furthest(s: npt.NDArray) -> tuple[float, npt.NDArray | None]:
            """The boundary's point further out at the shape ``s``."""
            theta = self.params.copy()
            theta[shape] = [coords[j].from_u(v) for j, v in zip(shape, s)]
            nll, c = top(theta)
            left = inside - 2.0 * (nll - nll_hat)
            if not left >= 0:
                return np.inf, None
            w = -np.exp(-1.0 - left / (2.0 * n))
            pair = [
                np.array(scaled(theta, c * r), dtype=float)
                for r in -lambertw(w, _BRANCHES).real
            ]
            values = [direction * psi_of(theta) for theta in pair]
            if not np.all(np.isfinite(values)):
                return np.inf, None
            k = int(np.argmax(values))
            return -float(values[k]), pair[k]

        s, size = start, self._shape_steps(shape, crit)
        best = furthest(s)
        for _ in range(_RESTARTS):
            res = minimize(
                lambda s: furthest(s)[0],
                s,
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack([s, s + np.diag(size)]),
                    "xatol": 1e-4,
                    "fatol": 0.1 * _GAIN,
                    "maxiter": 200 * len(shape),
                },
            )
            if not res.fun < best[0]:
                break
            gain = best[0] - res.fun
            s, best = np.asarray(res.x), furthest(res.x)
            if gain < _GAIN:
                break
        return best

    def _shape_steps(self, shape: list[int], crit: float) -> npt.NDArray:
        """The simplex's first steps: half of each coordinate's Wald
        interval at ``crit``, at most 1 (1/2 without a covariance)."""
        cov = self._lr_wald_cov()
        steps = np.full(len(shape), 0.5)
        if cov is not None:
            coords, _ = self._lr_coords()
            sd = np.sqrt(np.diag(cov))[shape] * np.abs(
                [1.0 / coords[j].slope(self.params[j]) for j in shape]
            )
            wald = 0.5 * np.sqrt(crit) * sd
            fine = np.isfinite(wald) & (wald > 0)
            steps[fine] = np.minimum(wald[fine], 1.0)
        return steps


def change_point_region(model: Any, *args: Any, **kwargs: Any) -> Any:
    """The searches over the likelihood of ``model``, a ``ChangePoint``
    fit (``LikelihoodRegion``'s arguments): a ``ChangePointRegion``, or
    the plain ``LikelihoodRegion`` where the log-likelihood is not ``n log
    M - M`` in the amplitude (right-truncated data), whose bounds on a
    function say that they can stop short (``warn_may_stop_short``)."""
    from surpyval.utils.model_data import event_data

    scaling = _AMPLITUDE.get(type(model.dist.base).__name__.rstrip("_"))
    s = event_data(model).split_for_nhpp_likelihood()
    if scaling is None or np.size(s["sel_to"]) or np.size(s["gap_to"]):
        plain: Any = LikelihoodRegion(*args, **kwargs)
        plain.may_stop_short = True
        return plain
    region: Any = ChangePointRegion(*args, **kwargs)
    region._scaling = scaling
    with np.errstate(all="ignore"):
        region._amplitude = _OverAmplitude(
            model.dist, s, region.neg_ll, region.params
        )
    return region


def warn_may_stop_short(region: Any, alpha_ci: float, bound: str) -> None:
    """Warn that a likelihood-ratio bound on a function of a change-point
    fit found by the shared search alone (``change_point_region``) can
    stop short of its region, which is long and curved: on fits whose
    bounds could be compared, about one end in 40 did (#1922)."""
    if not getattr(region, "may_stop_short", False):
        return
    if bound != "two-sided" and alpha_ci == 0.5:
        # (the region is the fit)
        return
    warnings.warn(
        "The likelihood-ratio bound"
        f"{side_text(alpha_ci, bound)} of this change-point fit to "
        "right-truncated data can stop short of its region: the values "
        "the data do not reject lie along a curve that the search does "
        f"not always follow to its end. {instead_text()}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )
