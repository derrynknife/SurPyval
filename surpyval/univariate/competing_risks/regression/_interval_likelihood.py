"""
The joint likelihood of a parametric competing-risks regression whose data
hold left-censored (``c = -1``) or interval-censored (``c = 2``) rows.

With exact and right-censored rows only, the likelihood is a product of one
factor per cause, and :class:`ParametricCompetingRisksRegression` fits each
cause's regression on its own. A unit with covariates :math:`Z` known to
have failed from cause :math:`k` somewhere in :math:`(a, b]` contributes
instead

.. math::
    \\mathrm{CIF}_k(b \\mid Z) - \\mathrm{CIF}_k(a \\mid Z) =
    \\int_a^b f_k(u \\mid Z) \\prod_{j \\neq k} S_j(u \\mid Z)\\,du,

which holds every cause's parameters, so the causes are fitted together:
one maximum-likelihood search over all of their parameters, with the joint
inverse Hessian as the covariance. It is the likelihood of
:mod:`~surpyval.univariate.competing_risks.parametric._interval_likelihood`
(the fit without covariates) with each row at its own covariates, and as
there a failure in a window whose cause is not known contributes the
probability of a failure of any cause there, :math:`S(a \\mid Z) - S(b
\\mid Z)`, which needs no quadrature, and an entry time ``tl`` divides a
row's contribution by :math:`S(t_l \\mid Z)`.

The integral is taken on the cause's own share of the window: with
:math:`v` from 0 to 1 the share of cause :math:`k`'s own probability in the
window that has gone by, :math:`S_k(u) = S_k(a)\\{1 - v D\\}`, :math:`D = 1
- S_k(b) / S_k(a)`, the integrand is the other causes' survival, which is
bounded and falls. The rule is Gauss-Legendre on panels halved until the
integral at a reference value of the parameters holds to about
:math:`10^{-12}`, for every window at once; the nodes are then held in
time, so the likelihood is a smooth function of the parameters that
autograd differentiates. The fit sets the nodes again at its answer until
the answer no longer moves. Where a cause's shape is near 0 and a part of
its failures that counts comes at ages too small for a floating-point
number, the nodes start at a small age and
:func:`~surpyval.univariate.competing_risks.parametric._interval_likelihood.chance_before`
gives the chance before it, as there.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad
from autograd.extend import defvjp, primitive
from autograd.tracer import getval, isbox

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.parametric.fitters import bounds_convert
from surpyval.univariate.regression._aliasing import collect_aliased
from surpyval.univariate.regression._closed_form_qf import (
    baseline_inverse,
    closed_form_times,
)
from surpyval.univariate.regression._fit_skeleton import (
    Centring,
    LogLinearPhi,
    alias_coefficients,
    coefficient_map,
    finite_start,
    judge_search,
    natural_information,
    one_sided_positions,
    optimise_ph,
    origin_entry,
    say_verdict,
)
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)
from surpyval.univariate.regression.royston_parmar_regression import (
    RoystonParmarRegression,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.covariates import coefficient_floor, in_age_units
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)
from surpyval.utils.warnings import ignoring_warnings

from .._alone import lacks, seen_by
from .._given_entry import CauseLife, Rows, far_rows, ll_of
from ..parametric._interval_likelihood import (
    GL_W,
    GL_X,
    LADDER,
    LEFT_OUT,
    PANEL_BASE,
    PANEL_RTOL,
    PANEL_TO_ONE,
    PANEL_TO_ZERO,
    SMALL_AGE,
    at_every_window,
    chance_before,
    early_windows,
    first_age,
)
from ._no_maximum import refuse_one_age, refuse_separated_cause

#: The families whose causes are fitted jointly.
JOINT_KINDS = (
    PROPORTIONAL_HAZARD,
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_ODDS,
    ACCELERATED_LIFE,
)
# The one-panel rule tried first on a window away from the start of the
# support, where the integrand is smooth.
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_X = 0.5 * (_GL16_X + 1.0)
_GL16_W = 0.5 * _GL16_W
# The most times a panel is halved, and the times the nodes are set again.
_MAX_HALVINGS = 40
_MAX_ROUNDS = 6
# The most times the way back to the start of a search that ended below it is
# halved.
_MAX_BACK = 12
# A rise of the cause's cumulative hazard over the window, as a share of what
# it comes to, too small to tell from rounding: the window is then integrated
# in time. (Only such a window is short. One whose whole hazard is next to
# nothing, as before a cause begins, can be wide, with all of it at its end.)
_NO_RISE = 1e-14
# The panels towards a window's start where another cause strikes there: all
# that counts can be at a share of 1e-25 of the cause's own, of a law in its
# early tail
_PANEL_STRUCK = np.concatenate(
    [10.0 ** np.arange(-60.0, -16.0), PANEL_TO_ZERO]
)


# -- sums over the nodes of each window, which autograd can differentiate --


@primitive
def _segment_sum(v: Any, starts: npt.NDArray, counts: npt.NDArray) -> Any:
    """The sum of ``v`` over each run of rows, ``counts`` long from
    ``starts``."""
    return np.add.reduceat(v, starts)


@primitive
def _segment_repeat(v: Any, starts: npt.NDArray, counts: npt.NDArray) -> Any:
    """Each value of ``v`` at every row of its run."""
    return np.repeat(v, counts)


defvjp(
    _segment_sum,
    lambda ans, v, starts, counts: (
        lambda g: _segment_repeat(g, starts, counts)
    ),
    argnums=(0,),
)
defvjp(
    _segment_repeat,
    lambda ans, v, starts, counts: lambda g: _segment_sum(g, starts, counts),
    argnums=(0,),
)


def _plain(v: Any) -> Any:
    """``v`` without the traces of autograd around it."""
    while isbox(v):
        v = getval(v)
    return v


# -- the causes ------------------------------------------------------------


@dataclass
class Cause:
    """One cause's regression in the joint fit: its family's functions and
    how its parameters are held. ``model`` is the cause's own approximate
    fit (:func:`starts`), which gives the parameters' names, the held and
    aliased ones, and the ``center`` its baseline is searched at."""

    label: Any
    model: Any
    fitter: Any
    lo: float
    center: npt.NDArray | None
    params: npt.NDArray  # the start, every parameter, held ones included
    free: list[int]
    bounds: list
    names: list[str]

    @classmethod
    def of(cls, label: Any, model: Any) -> Cause:
        names = list(model.parameter_names)
        held = model._held()
        if model._fit_centring is not None:
            params, center = model._fit_centring[:2]
        else:
            params, center = model._eval_params(), model.center
        bounds = list(model._parameter_bounds())
        declared = getattr(model.model, "phi_bounds", None)
        if model.kind == PROPORTIONAL_HAZARD and declared is not None:
            # (a custom link's parameters can have bounds of their own)
            Z = np.asarray(model.data.Z, dtype=float)
            of_phi = list(declared(Z) if callable(declared) else declared)
            bounds = [*bounds[: model.k_dist], *of_phi]
        return cls(
            label=label,
            model=model,
            fitter=model.model,
            lo=float(model.distribution.support[0]),
            center=(
                np.asarray(center, dtype=float)
                if center is not None and np.any(center)
                else None
            ),
            params=np.array(params, dtype=float),
            free=[i for i, name in enumerate(names) if name not in held],
            bounds=bounds,
            names=names,
        )

    def rows(self, Z: npt.NDArray) -> npt.NDArray:
        return Z if self.center is None else Z - self.center

    def Hf(self, x: Any, Z: Any, params: Any) -> Any:
        return self.fitter.Hf(x, Z, *params)

    def log_df(self, x: Any, Z: Any, params: Any) -> Any:
        return self.fitter.log_df(x, Z, *params)

    def times(
        self,
        h: npt.NDArray,
        Z: npt.NDArray,
        params: npt.NDArray,
        lower: npt.NDArray,
        upper: npt.NDArray,
    ) -> npt.NDArray:
        """The time at which the cumulative hazard at each row of ``Z``
        (centred) reaches ``h``, known to be in ``[lower, upper]``: in
        closed form where the family has one, else by Newton's method kept
        inside the bracket."""
        out = np.full(h.shape, np.nan)
        with np.errstate(all="ignore"):
            if self.model.kind == ACCELERATED_LIFE:
                inverse = baseline_inverse(self.model.distribution)
                if inverse is not None:
                    by_row = self.fitter._dist_params_by_row(
                        self.fitter._stress_matrix(Z), tuple(params)
                    )
                    out = np.asarray(inverse(np.log(h), *by_row), float)
            else:
                found = closed_form_times(self.fitter, params, Z, h)
                if found is not None:
                    out = found
        left = np.flatnonzero(~np.isfinite(out))
        if left.size:
            out[left] = self._solve(
                h[left], Z[left], params, lower[left], upper[left]
            )
        return np.clip(out, lower, upper)

    def _solve(
        self,
        h: npt.NDArray,
        Z: npt.NDArray,
        params: npt.NDArray,
        lower: npt.NDArray,
        upper: npt.NDArray,
    ) -> npt.NDArray:
        lo, hi = np.array(lower, dtype=float), np.array(upper, dtype=float)
        lo = np.where(np.isfinite(lo), lo, np.maximum(self.lo, -np.inf))
        with np.errstate(all="ignore"), ignoring_warnings(RuntimeWarning):
            step = np.maximum(1.0, np.abs(hi))
            for _ in range(200):
                # (a baseline on the whole line: down to where H < h)
                far = ~np.isfinite(lo)
                if not far.any():
                    break
                at = np.where(far, hi - step, hi)
                below = np.asarray(self.Hf(at, Z, params), float) < h
                lo = np.where(far & below, at, lo)
                step = step * 2.0
            u = 0.5 * (lo + hi)
            for _ in range(200):
                H = np.asarray(self.Hf(u, Z, params), dtype=float)
                high = H >= h
                hi = np.where(high, u, hi)
                lo = np.where(high, lo, u)
                rate = np.exp(
                    np.asarray(self.log_df(u, Z, params), dtype=float) + H
                )
                new = u - (H - h) / rate
                new = np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
                still = np.abs(new - u) <= 1e-13 * np.abs(new)
                u = new
                if np.all(still):
                    break
        return u


# -- the data --------------------------------------------------------------


@dataclass
class _At:
    """Points in time as one cause sees them: those above its support's
    lower end, the others moved inside it (their value is replaced), and
    each one's covariates, centred for that cause."""

    mask: npt.NDArray
    safe: npt.NDArray
    Z: npt.NDArray

    @classmethod
    def of(cls, cause: Cause, x: npt.NDArray, Z: npt.NDArray) -> _At:
        mask = np.isfinite(x) & (x > cause.lo)
        inside = cause.lo + 1.0 if np.isfinite(cause.lo) else 0.0
        return cls(mask, np.where(mask, x, inside), cause.rows(Z))

    def H(self, cause: Cause, params: Any) -> Any:
        """The cumulative hazard, 0 below the support."""
        if not self.mask.any():
            return anp.zeros(self.mask.shape)
        H = cause.Hf(self.safe, self.Z, params)
        return H if self.mask.all() else anp.where(self.mask, H, 0.0)


@dataclass
class _Windows:
    """The windows of one cause's failures, and their quadrature (set by
    :meth:`JointRegression.adapt`): every node of every window in turn,
    ``counts`` a window from ``starts``."""

    n: npt.NDArray
    a: npt.NDArray
    b: npt.NDArray
    Z: npt.NDArray
    U: npt.NDArray = field(default_factory=lambda: np.zeros(0))
    log_w: npt.NDArray = field(default_factory=lambda: np.zeros(0))
    starts: npt.NDArray = field(default_factory=lambda: np.zeros(0, int))
    counts: npt.NDArray = field(default_factory=lambda: np.zeros(0, int))
    at: list = field(default_factory=list)
    # the windows whose nodes start at a small age and not at 0, every
    # window's place among them, and every cause's view of that age
    early: npt.NDArray = field(default_factory=lambda: np.zeros(0, int))
    place: npt.NDArray = field(default_factory=lambda: np.zeros(0, int))
    early_at: list = field(default_factory=list)


class JointRegression:
    """The joint likelihood: the causes and the rows, those with the same
    values merged. ``theta`` is every cause's free parameters in turn."""

    def __init__(
        self,
        causes: list[Cause],
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        e: npt.NDArray,
        tl: npt.NDArray | None,
    ) -> None:
        self.causes = causes
        xl, xr = _ends(x)
        c = np.asarray(c, dtype=float)
        n = np.asarray(n, dtype=float)
        Z = np.asarray(Z, dtype=float)
        entry = (
            np.full(c.shape, -np.inf)
            if tl is None
            else np.asarray(tl, dtype=float)
        )
        ci = np.full(c.shape, -1.0)
        for i, cause in enumerate(causes):
            ci[label_mask(e, cause.label)] = i
        # The rows with the same values as one, in one order whatever
        # order they were given in.
        key = np.column_stack([c, ci, xl, xr, entry, Z])
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        n = np.bincount(np.ravel(inverse), weights=n, minlength=len(uniq))
        c, ci, xl, xr, entry = uniq[:, :5].T
        Z = uniq[:, 5:]
        # every row, for those taken given their start (_given_entry)
        self.Z = Z
        self.table = Rows(
            n, c, ci.astype(int), np.where(c == -1, entry, xl), xr, entry
        )
        self.n_obs = float(n.sum())
        self.n_ic = float(ic_sample_size(c, n))
        window = (c == -1) | (c == 2)
        lower = np.where(c == -1, entry, xl)
        exact, cens, entered = c == 0, c == 1, np.isfinite(entry)
        # What each cumulative hazard is multiplied by: - n at an exact or
        # right-censored time (but a cause's own exact failures, whose
        # density has it), + n at an entry.
        points = np.concatenate([xl[exact], xl[cens], entry[entered]])
        rows = np.concatenate([Z[exact], Z[cens], Z[entered]])
        times = np.concatenate([-n[exact], -n[cens], n[entered]])
        own = np.concatenate(
            [ci[exact], np.full(int(cens.sum() + entered.sum()), -1.0)]
        )
        place = np.concatenate(
            [np.flatnonzero(which) for which in (exact, cens, entered)]
        )
        self.linear, self.exact, self.windows = [], [], []
        # which row each of these is
        self.index_linear, self.index_exact, self.index_window = [], [], []
        for i, cause in enumerate(causes):
            use = (own != i) & (points > cause.lo)
            self.linear.append(
                (times[use], _At.of(cause, points[use], rows[use]))
            )
            self.index_linear.append(place[use])
            mine = exact & (ci == i)
            self.exact.append((n[mine], xl[mine], cause.rows(Z[mine])))
            self.index_exact.append(np.flatnonzero(mine))
            mine = window & (ci == i)
            self.index_window.append(np.flatnonzero(mine))
            self.windows.append(
                _Windows(
                    n[mine],
                    np.maximum(lower[mine], cause.lo),
                    xr[mine],
                    Z[mine],
                )
            )
        unknown = window & (ci == -1)
        starts_at = min(cause.lo for cause in causes)
        if (xr[unknown] <= starts_at).any():
            raise ValueError(
                "A left- or interval-censored row with no cause ends at or "
                "before the start of every cause's support "
                f"({starts_at:g}): no failure can fall in it. Check those "
                "rows' times, or leave them out."
            )
        self.index_unknown = np.flatnonzero(unknown)
        self.n_unknown = n[unknown]
        self.unknown = [
            (
                _At.of(cause, lower[unknown], Z[unknown]),
                _At.of(cause, xr[unknown], Z[unknown]),
            )
            for cause in causes
        ]
        # Where each cause's parameters are, among all of them (free and
        # held) and among the free ones.
        sizes = [len(cause.names) for cause in causes]
        self.offsets = np.cumsum([0] + sizes)
        self.free = np.array(
            [
                int(start) + j
                for start, cause in zip(self.offsets, causes)
                for j in cause.free
            ],
            dtype=int,
        )
        self.start = np.concatenate([cause.params for cause in causes])
        # The estimate and its covariance, where the causes are searched,
        # which the likelihood-ratio bounds search from (:func:`fit`).
        self.estimate: npt.NDArray | None = None
        self.covariance: npt.NDArray | None = None

    # -- parameters --------------------------------------------------------

    def full(self, theta: Any) -> list[list]:
        """Every parameter of each cause, from the free ones ``theta``."""
        values: list = list(self.start)
        for pos, i in enumerate(self.free):
            values[i] = theta[pos]
        return self.split(values)

    def split(self, values: Any) -> list[list]:
        """Every parameter, cut into the causes'."""
        return [
            [values[j] for j in range(a, b)]
            for a, b in zip(self.offsets[:-1], self.offsets[1:])
        ]

    # -- the quadrature ----------------------------------------------------

    def adapt(self, params: list) -> None:
        """Set every window's nodes for each cause's ``params``."""
        values = [np.asarray([float(v) for v in p]) for p in params]
        with np.errstate(all="ignore"), ignoring_warnings(RuntimeWarning):
            for i, w in enumerate(self.windows):
                if w.n.size:
                    self._adapt_cause(i, w, values)

    def _adapt_cause(self, i: int, w: _Windows, params: list) -> None:
        ages = np.zeros(w.n.size)
        self._set_nodes(i, w, params, ages)
        lost = ~np.isfinite(w.log_w) | (w.U < SMALL_AGE)
        if self.causes[i].lo == 0 and lost.any():
            ages = self._first_ages(i, w, params)
            if ages.any():
                self._set_nodes(i, w, params, ages)
        w.early, w.place = early_windows(ages)
        w.early_at = [
            _At.of(cause, ages[w.early], w.Z[w.early]) for cause in self.causes
        ]

    def _first_ages(self, i: int, w: _Windows, params: list) -> npt.NDArray:
        """The age the nodes of each of cause ``i``'s windows are to start
        from, 0 where they can start from 0: where too much of the window's
        integral is at ages at which a cause's hazard is no number."""
        own = self.causes[i]
        win = np.repeat(np.arange(w.n.size), w.counts)

        def usable(ages: npt.NDArray, at: list) -> npt.NDArray:
            """Which of the ``ages``, ``at`` as the causes see them, have
            a hazard that is a number for every cause."""
            log_f = own.log_df(at[i].safe, at[i].Z, params[i])
            out = np.isfinite(np.asarray(log_f, dtype=float))
            for cause, seen, p in zip(self.causes, at, params):
                log_f = cause.log_df(seen.safe, seen.Z, p)
                rate = np.exp(np.asarray(log_f, dtype=float))
                # (H is computed from x / scale, 0 where x may not be)
                H = np.asarray(seen.H(cause, p), dtype=float)
                known = np.isfinite(rate) & ((H > 0) | (rate * ages < 1e-300))
                # (a cause that starts at a later age has no hazard there)
                out &= known | ~seen.mask
            return out

        seen = np.isfinite(w.log_w) & usable(w.U, w.at)
        smallest = np.array(w.b)
        np.minimum.at(smallest, win[seen], w.U[seen])
        # (every node may be at an age that rounds to 0: on the ladder too)
        lost = np.unique(win[~seen & ~(w.a[win] > own.lo)])
        ages = (w.b[lost][:, None] * LADDER).ravel()
        rows = np.repeat(lost, LADDER.size)
        on = usable(ages, [_At.of(c, ages, w.Z[rows]) for c in self.causes])
        np.minimum.at(smallest, rows[on], ages[on])
        Z = own.rows(w.Z)
        before = -np.expm1(-_numeric_H(own, smallest, Z, params[i]))
        whole = -np.expm1(-_numeric_H(own, w.b, Z, params[i]))
        early = (
            ~(w.a > own.lo)
            & (smallest < w.b)
            & (before > LEFT_OUT * whole)
            & (np.bincount(win[~seen], minlength=w.n.size) > 0)
        )
        return np.where(early, first_age(smallest, w.b), 0.0)

    def _set_nodes(
        self, i: int, w: _Windows, params: list, ages: npt.NDArray
    ) -> None:
        """The nodes of cause ``i``'s windows, those with an age in
        ``ages`` from there and not from 0."""
        own, mine = self.causes[i], params[i]
        Z_own = own.rows(w.Z)
        start = ~(w.a > own.lo)
        lower_end = np.where(ages > 0, ages, w.a)
        none = start & ~(ages > 0)
        H_a = np.where(
            none,
            0.0,
            _numeric_H(own, np.where(none, w.b, lower_end), Z_own, mine),
        )
        H_b = _numeric_H(own, w.b, Z_own, mine)
        share = -np.expm1(H_a - H_b)  # D of the module docstring
        # (that at the end can be infinite, of a very steep law)
        timed = ~((share > 0) & (H_a < H_b * (1.0 - _NO_RISE)))

        def nodes(k: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
            """The time of share ``v`` of window ``k``."""
            return own.times(
                H_a[k] - np.log1p(-v * share[k]),
                Z_own[k],
                mine,
                lower_end[k],
                w.b[k],
            )

        def others(k: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
            """The log of the other causes' survival over the window's
            nodes, from its value at the window's start."""
            out = np.zeros(u.shape)
            for j, cause in enumerate(self.causes):
                if j != i:
                    at = _At.of(cause, u, w.Z[k])
                    out -= np.asarray(at.H(cause, params[j]), dtype=float)
            return out

        k = np.flatnonzero(~timed)
        if k.size:
            win, v, weight = _rule(
                k,
                start,
                share,
                lambda k, v: others(k, nodes(k, v)),
            )
            U = nodes(win, v)
            log_w = (
                np.log(weight)
                + np.log(share[win])
                - H_a[win]
                - np.asarray(own.log_df(U, Z_own[win], mine), dtype=float)
            )
        else:
            win, U, log_w = np.zeros(0, int), np.zeros(0), np.zeros(0)
        k = np.flatnonzero(timed)
        if k.size:
            # A window too short, or too far in the tail, for the cause's
            # own probability to tell its ends apart: in time.
            lower = lower_end[k]
            lower = np.where(np.isfinite(lower), lower, w.b[k] - 1.0)
            width = w.b[k] - lower
            U = np.concatenate(
                [U, (lower[:, None] + width[:, None] * GL_X).ravel()]
            )
            log_w = np.concatenate(
                [log_w, np.log(width[:, None] * GL_W).ravel()]
            )
            win = np.concatenate([win, np.repeat(k, GL_X.size)])
        # (a node where the density is 0 or infinite in floating point
        # carries nothing)
        order = np.argsort(win, kind="stable")
        win, U, log_w = win[order], U[order], log_w[order]
        w.log_w = np.where(np.isfinite(log_w), log_w, -np.inf)
        w.U = np.where(np.isfinite(log_w), U, w.b[win])
        w.counts = np.bincount(win, minlength=w.n.size)
        w.starts = np.concatenate([[0], np.cumsum(w.counts)[:-1]]).astype(int)
        w.at = [_At.of(cause, w.U, w.Z[win]) for cause in self.causes]

    # -- the likelihood ----------------------------------------------------

    def log_windows(self, i: int, params: list) -> Any:
        """The log of each of cause ``i``'s windows' probability,
        ``CIF_i(b | Z) - CIF_i(a | Z)``."""
        w = self.windows[i]
        at = w.at[i]
        log_f = w.log_w + self.causes[i].log_df(at.safe, at.Z, params[i])
        for j, cause in enumerate(self.causes):
            if j != i:
                log_f = log_f - w.at[j].H(cause, params[j])
        # (summed about the largest term, which underflows in no window)
        raw = np.asarray(_plain(log_f), dtype=float)
        top = np.maximum.reduceat(raw, w.starts)
        top = np.where(np.isfinite(top), top, 0.0)
        scaled = anp.exp(log_f - np.repeat(top, w.counts))
        chance = _segment_sum(scaled, w.starts, w.counts)
        if w.early.size:
            H, log_h = [], []
            for j, cause in enumerate(self.causes):
                at = w.early_at[j]
                H.append(at.H(cause, params[j]))
                log_h.append(cause.log_df(at.safe, at.Z, params[j]) + H[j])
            others = [(H[j], log_h[j]) for j in range(len(H)) if j != i]
            before = chance_before(H[i], log_h[i], others)
            before = before * np.exp(-top[w.early])
            chance = chance + at_every_window(before, w.place)
        return top + anp.log(chance)

    def neg_ll(self, params: list) -> Any:
        """The negative log-likelihood at each cause's ``params``, with
        the nodes last set by :meth:`adapt`."""
        far = far_rows(
            self._lives([[_plain(v) for v in p] for p in params]), self.table
        )
        if far.any():
            near = self._without(far)
            return near._neg_ll(params) - ll_of(
                self._lives(params), self.table, far
            )
        return self._neg_ll(params)

    def _lives(self, params: list) -> list[CauseLife]:
        """Each cause's functions of ages, as :func:`ll_of` takes them."""

        def of(cause: Cause, p: Any) -> CauseLife:
            def Hf(x: npt.NDArray, rows: npt.NDArray) -> Any:
                return _At.of(cause, x, self.Z[rows]).H(cause, p)

            def hf(x: npt.NDArray, rows: npt.NDArray) -> Any:
                at = _At.of(cause, x, self.Z[rows])
                rate = cause.fitter.hf(at.safe, at.Z, *p)
                return rate if at.mask.all() else anp.where(at.mask, rate, 0.0)

            return CauseLife(Hf, hf)

        return [of(cause, p) for cause, p in zip(self.causes, params)]

    def _without(self, far: npt.NDArray) -> JointRegression:
        """The likelihood of the rows that are not ``far``, with their
        nodes."""

        def some(at: _At, kept: npt.NDArray) -> _At:
            return _At(at.mask[kept], at.safe[kept], at.Z[kept])

        out = copy.copy(self)
        out.linear, out.exact, out.windows = [], [], []
        for i in range(len(self.causes)):
            kept = ~far[self.index_linear[i]]
            times, at = self.linear[i]
            out.linear.append((times[kept], some(at, kept)))
            kept = ~far[self.index_exact[i]]
            n, x, Z = self.exact[i]
            out.exact.append((n[kept], x[kept], Z[kept]))
            kept = ~far[self.index_window[i]]
            w = self.windows[i]
            nodes = np.repeat(kept, w.counts)
            counts = w.counts[kept]
            # (none that starts at a small age is far)
            out.windows.append(
                replace(
                    w,
                    n=w.n[kept],
                    log_w=w.log_w[nodes],
                    counts=counts,
                    starts=np.cumsum(counts) - counts,
                    at=[some(at, nodes) for at in w.at],
                    place=w.place[kept],
                )
            )
        kept = ~far[self.index_unknown]
        out.n_unknown = self.n_unknown[kept]
        out.unknown = [(some(a, kept), some(b, kept)) for a, b in self.unknown]
        return out

    def _neg_ll(self, params: list) -> Any:
        """:meth:`neg_ll` by the nodes alone."""
        ll: Any = 0.0
        for i, cause in enumerate(self.causes):
            times, at = self.linear[i]
            if times.size:
                ll = ll + anp.sum(times * cause.Hf(at.safe, at.Z, params[i]))
            n, x, Z = self.exact[i]
            if n.size:
                ll = ll + anp.sum(n * cause.log_df(x, Z, params[i]))
            if self.windows[i].n.size:
                ll = ll + anp.sum(
                    self.windows[i].n * self.log_windows(i, params)
                )
        if self.n_unknown.size:
            # S(a) - S(b), as log S(a) + log(1 - S(b) / S(a))
            H_a: Any = 0.0
            H_b: Any = 0.0
            for cause, (at_a, at_b), p in zip(
                self.causes, self.unknown, params
            ):
                H_a = H_a + at_a.H(cause, p)
                H_b = H_b + at_b.H(cause, p)
            ll = ll + anp.sum(
                self.n_unknown * (-H_a + anp.log(-anp.expm1(H_a - H_b)))
            )
        return -ll

    def reported(self, values: npt.NDArray) -> npt.NDArray:
        """Every parameter as the causes' models report them, from those
        the likelihood is searched in (the baseline at the centre of the
        covariates, moved to ``Z = 0``)."""
        out = [
            (
                p
                if cause.model._fit_centring is None
                else np.asarray(_centring(cause).to_origin(p), dtype=float)
            )
            for cause, p in zip(self.causes, self.split(np.asarray(values)))
        ]
        return np.concatenate([np.asarray(p, dtype=float) for p in out])

    def _recentred(self, centers: list) -> JointRegression:
        """A copy whose causes' covariates are about ``centers``."""
        moves = []
        for cause, center in zip(self.causes, centers):
            old = 0.0 if cause.center is None else cause.center
            moves.append(old - (0.0 if center is None else center))
        if not any(np.any(m) for m in moves):
            return self
        out = copy.copy(self)
        out.causes = [
            replace(cause, center=center)
            for cause, center in zip(self.causes, centers)
        ]

        def moved(at: _At, i: int) -> _At:
            return _At(at.mask, at.safe, at.Z + moves[i])

        out.linear = [
            (t, moved(at, i)) for i, (t, at) in enumerate(self.linear)
        ]
        out.exact = [
            (n, x, Z + moves[i]) for i, (n, x, Z) in enumerate(self.exact)
        ]
        out.unknown = [
            (moved(a, i), moved(b, i)) for i, (a, b) in enumerate(self.unknown)
        ]
        out.windows = []
        for w in self.windows:
            w = copy.copy(w)
            w.at = [moved(at, i) for i, at in enumerate(w.at)]
            w.early_at = [moved(at, i) for i, at in enumerate(w.early_at)]
            out.windows.append(w)
        return out


# -- the pieces of the quadrature ------------------------------------------


def _ends(x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """Each row's lower and upper time."""
    x = np.asarray(x, dtype=float)
    return (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])


def _centring(cause: Cause) -> Centring:
    """How the cause's baseline moves between its centre and ``Z = 0``."""
    entry = origin_entry(cause.model.kind, cause.model.distribution)
    assert cause.center is not None
    return Centring(cause.center, cause.model.k_dist, entry[1], entry[0])


def _numeric_H(
    cause: Cause, x: npt.NDArray, Z: npt.NDArray, params: npt.NDArray
) -> npt.NDArray:
    return np.asarray(cause.Hf(x, Z, params), dtype=float)


def _rule(
    windows: npt.NDArray, start: npt.NDArray, share: npt.NDArray, log_phi: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The window, position in (0, 1) and weight of every node of a rule
    for the integral over (0, 1) of ``exp(log_phi(window, v))`` in each of
    ``windows``: eight Gauss-Legendre points on panels, halved where a
    panel and its halves differ by more than ``PANEL_RTOL`` of the window's
    integral, or the sixteen points of one panel where they give the same
    to that. The panels of a window from the start of the support
    (``start``) are graded towards it, as are those of one that starts where
    another cause is striking: its integrand is highest there, and where it
    has fallen to less than half by the first of the points, all of the
    integral can be before them. The panels of one that takes nearly all of
    what is left of the cause (``share`` near 1) towards its end, where
    the integrand's derivatives in the parameters are integrably
    singular."""
    size = int(windows.max()) + 1
    begins = np.repeat(windows, 2)
    at = np.tile([0.0, PANEL_BASE[1] * GL_X[0]], windows.size)
    level, by_then = log_phi(begins, at).reshape(-1, 2).T
    struck = np.zeros(start.shape, dtype=bool)
    struck[windows] = by_then < level - np.log(2.0)
    start = start | struck
    k_all, lo_all, hi_all = [], [], []
    for graded, towards in (
        (~start, PANEL_BASE),
        (start & ~struck, PANEL_TO_ZERO),
        (struck, _PANEL_STRUCK),
    ):
        for late in (False, True):
            these = windows[
                graded[windows] & ((share[windows] > 0.99) == late)
            ]
            if not these.size:
                continue
            edges = np.unique(
                np.concatenate(
                    [
                        PANEL_BASE,
                        towards,
                        PANEL_TO_ONE if late else PANEL_BASE,
                    ]
                )
            )
            m = edges.size - 1
            k_all.append(np.repeat(these, m))
            lo_all.append(np.tile(edges[:-1], these.size))
            hi_all.append(np.tile(edges[1:], these.size))
    k, lo, hi = (np.concatenate(v) for v in (k_all, lo_all, hi_all))
    top = np.zeros(size)

    def logs(k: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
        out = log_phi(np.repeat(k, v.shape[1]), v.ravel()).reshape(v.shape)
        return np.where(np.isnan(out), -np.inf, out)

    def points(lo: npt.NDArray, hi: npt.NDArray) -> npt.NDArray:
        return lo[:, None] + (hi - lo)[:, None] * GL_X

    def panel(k: Any, lo: Any, hi: Any) -> npt.NDArray:
        phi = np.exp(logs(k, points(lo, hi)) - top[k][:, None])
        return (hi - lo) * (phi @ GL_W)

    first = logs(k, points(lo, hi))
    top = np.full(size, -np.inf)
    np.maximum.at(top, k, first.max(axis=1))
    top = np.where(np.isfinite(top), top, 0.0)
    whole = (hi - lo) * (np.exp(first - top[k][:, None]) @ GL_W)
    kept: list[tuple] = []
    done = np.zeros(size)
    for _ in range(_MAX_HALVINGS):
        mid = 0.5 * (lo + hi)
        left, right = panel(k, lo, mid), panel(k, mid, hi)
        total = done + np.bincount(k, left + right, minlength=size)
        split = np.abs(left + right - whole) > PANEL_RTOL * total[k]
        kept.append((k[~split], lo[~split], hi[~split]))
        done += np.bincount(k[~split], (left + right)[~split], minlength=size)
        k, whole = np.tile(k[split], 2), np.concatenate(
            [left[split], right[split]]
        )
        lo, hi = (
            np.concatenate([lo[split], mid[split]]),
            np.concatenate([mid[split], hi[split]]),
        )
        if not k.size:
            break
    kept.append((k, lo, hi))
    done += np.bincount(k, whole, minlength=size)
    k, lo, hi = (np.concatenate(v) for v in zip(*kept))

    # One panel of sixteen points where it is as good
    plain = windows[~start[windows] & (share[windows] <= 0.99)]
    if plain.size:
        v16 = np.tile(_GL16_X, (plain.size, 1))
        phi = np.exp(logs(plain, v16) - top[plain][:, None])
        good = np.abs(phi @ _GL16_W - done[plain]) <= PANEL_RTOL * done[plain]
        plain = plain[good]
        stay = ~np.isin(k, plain)
        k, lo, hi = k[stay], lo[stay], hi[stay]
    return (
        np.concatenate(
            [np.repeat(k, GL_X.size), np.repeat(plain, _GL16_X.size)]
        ),
        np.concatenate([points(lo, hi).ravel(), np.tile(_GL16_X, plain.size)]),
        np.concatenate(
            [
                ((hi - lo)[:, None] * GL_W).ravel(),
                np.tile(_GL16_W, plain.size),
            ]
        ),
    )


# -- the fit ---------------------------------------------------------------


def starts(
    labels: list,
    fitters: dict,
    inits: dict,
    x: npt.NDArray,
    Z: npt.NDArray,
    e: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray | None,
) -> tuple[list[Cause], dict[str, str]]:
    """Each cause's regression fitted on its own with every window as a
    time at its middle, a failure there for the cause's own and a censoring
    for any other's (or one with no cause recorded): the starting values
    of the joint fit, and the covariates the data cannot determine. Where
    that has no maximum (every failure in one window, say, is at one time),
    the cause's own windows are kept as windows; and where that has none
    either, its failures are also taken a fifth earlier and later.

    Data with no maximum because of the cause are refused first, by the
    rows as they were given (:mod:`._no_maximum`): that the middles of its
    windows are one age, say, tells nothing of the data. The second value
    says what the data lack for a cause that alone has none, where it is not
    proven that there is none (:mod:`~surpyval.utils.unsettled`)."""
    xl, xr = _ends(x)
    entry = np.full(c.shape, -np.inf) if tl is None else np.asarray(tl)
    window = (c == -1) | (c == 2)
    nameless = np.ones(c.shape, dtype=bool)
    for k in labels:
        nameless &= ~label_mask(e, k)
    out = []
    doubts = {}
    for k in labels:
        _check_family(k, fitters[k])
        lo = float(fitters[k].dist.support[0])
        lower = np.maximum(np.where(c == -1, entry, xl), lo)
        middle = np.where(np.isfinite(lower), 0.5 * (lower + xr), xr)
        own = label_mask(e, k) & (c != 1)
        dist = fitters[k].dist
        refuse_one_age(k, dist, *_from_cause(own, nameless, xl, xr, c), n)
        seen = seen_by(k, labels, lo, x, c, n, e, tl)
        try:
            # (a law at the very start of another's window)
            refuse_one_age(k, dist, *_from_cause(own, ~own, xl, xr, c), n)
        except NoFiniteMaximumError:
            doubts[f"cause {k!r}"] = lacks(seen)
        since = np.maximum(entry, lo)
        _refuse_separated(
            k,
            fitters[k],
            _as_ordered(own, nameless, xl, xr, c, since),
            Z,
            n,
            late=bool(np.any(entry > lo)),
        )
        times = np.where(window, middle, xl)

        def fitted(
            x_k: npt.NDArray, c_k: npt.NDArray, copies: int = 1, k: Any = k
        ) -> Any:
            extra = {} if tl is None else {"tl": np.tile(entry, copies)}
            with ignoring_warnings(), quiet_maximum_warnings():
                return fitters[k].fit(
                    x_k,
                    np.tile(Z, (copies, 1)),
                    c=c_k.astype(int),
                    n=np.tile(n, copies),
                    init=inits[k],
                    **extra,
                )

        flags, model = np.where(own, 0, 1), None
        try:
            model = fitted(times, flags)
        except NoFiniteMaximumError:
            pass
        kept = window & own
        if kept.any() and (
            model is None or model.maximum not in PASSED_CHECKS
        ):
            ends = np.where(kept[:, None], np.column_stack([xl, xr]), 0.0)
            ends = np.where(kept[:, None], ends, times[:, None])
            try:
                model = fitted(ends, np.where(kept, c, flags))
            except NoFiniteMaximumError:
                pass
        if model is None:
            about = [np.where(own, times * by, times) for by in (0.8, 1, 1.25)]
            late = np.tile(entry, 3)
            spread = np.concatenate(about)
            spread = np.where(spread > late, spread, np.tile(times, 3))
            # (rows made up to start from: nothing to refuse the data by)
            try:
                model = fitted(spread, np.tile(flags, 3), 3)
            except NoFiniteMaximumError:
                doubts[f"cause {k!r}"] = lacks(seen)
                with fit_anyway():
                    model = fitted(spread, np.tile(flags, 3), 3)
        out.append(Cause.of(k, model))
    return out, doubts


def _from_cause(
    own: npt.NDArray,
    nameless: npt.NDArray,
    xl: npt.NDArray,
    xr: npt.NDArray,
    c: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ages between which each unit failed from one cause (``own`` its
    failures'): a unit that failed from another in a window, or from a cause
    not known, is one known to have been running at its start. (What is said
    of one age needs no more; see :func:`_as_ordered`.) In another's window it
    ran on for a while after that: a law that gathers at its very start leaves
    it next to no chance."""
    low = np.where(c == -1, -np.inf, xl)
    low = np.where((c == 2) & ~own & ~nameless, np.nextafter(xl, np.inf), low)
    return low, np.where(own, xr, np.inf)


def _as_ordered(
    own: npt.NDArray,
    nameless: npt.NDArray,
    xl: npt.NDArray,
    xr: npt.NDArray,
    c: npt.NDArray,
    entry: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The same ages for the refusal of covariates that separate the units
    (:mod:`._no_maximum`), for which only their order counts. A window of
    the cause's own, or with no cause recorded, says that its unit was
    found failed if it starts at the unit's entry, and is otherwise given
    both its ends, which holds the unit still. One of another cause's is a
    unit still running for a while, of which the end of the window is as
    good an age as any."""
    window = (c == -1) | (c == 2)
    mine = own | (nameless & window)
    start = np.where(c == -1, entry, np.maximum(xl, entry))
    start = np.where(start <= entry, -np.inf, start)
    low = np.where(window, np.where(mine, start, xr), xl)
    return low, np.where(mine, xr, np.inf)


def _refuse_separated(
    k: Any,
    fitter: Any,
    ends: tuple[npt.NDArray, npt.NDArray],
    Z: npt.NDArray,
    n: npt.NDArray,
    late: bool,
) -> None:
    """Refuse covariates that separate the failures from the cause ``k``
    from the other units (``ends``: :func:`_as_ordered`), where its
    regression has a coefficient for each column of ``Z``. With entry times
    (``late``) that is known of proportional hazards only."""
    linear = LogLinearPhi.make_param_map
    kind = getattr(fitter, "_penalised_kind", ACCELERATED_LIFE)
    if (
        kind == ACCELERATED_LIFE
        or getattr(fitter, "phi_param_map", linear) is not linear
        or (late and kind != PROPORTIONAL_HAZARD)
    ):
        return
    names = coefficient_map(Z, fitter.param_map)
    with collect_aliased():  # (the cause's own fit says it)
        held = alias_coefficients(fitter, kind, Z, n, {}, names)
    free = [name for name in names if name not in held]
    refuse_separated_cause(
        k,
        fitter.dist,
        *ends,
        Z[:, [names[name] for name in free]],
        n,
        free,
        origin_entry(kind, fitter.dist) is not None,
    )


def _check_family(k: Any, fitter: Any) -> None:
    """Refuse a cause's regression that the joint fit does not take."""
    kind = getattr(fitter, "_penalised_kind", None)
    if kind is None and hasattr(fitter, "life_model"):
        kind = ACCELERATED_LIFE
    if kind not in JOINT_KINDS or isinstance(fitter, RoystonParmarRegression):
        raise ValueError(
            f"cause {k!r}: left- or interval-censored rows (c = -1 or 2) "
            "are fitted jointly over every cause's parameters, which is "
            "built for the proportional hazards, accelerated failure time, "
            "proportional odds and accelerated life regressions, not "
            f"{str(fitter).split(':')[0]}. Use one of "
            "those for each cause (WeibullPH, LogNormalAFT, WeibullPO, "
            "...), or give those failures a time."
        )
    if getattr(fitter.dist, "discrete", False):
        raise ValueError(
            f"cause {k!r}: left- or interval-censored rows are supported "
            f"with continuous baselines only; {fitter.dist.name} is "
            "discrete. Use a continuous baseline, or leave those rows out."
        )


@dataclass
class JointRegressionFit:
    """What :func:`fit` found: each cause's model at the joint estimate,
    the covariance of every parameter the models report (``None`` where
    the Hessian is not positive definite there), the likelihood ``data``
    and the information-criterion terms."""

    models: dict
    covariance: npt.NDArray | None
    neg_ll: float
    k: int
    n_ic: float
    data: JointRegression


def _inverse_at(information: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
    """The inverse of the ``information`` at ``theta``, each parameter in
    units of its own size: of its own spread where it is 0, or as good as
    that (the coefficient of a covariate that makes no difference), which is
    no unit."""
    with np.errstate(divide="ignore"):
        spread = 1.0 / np.sqrt(np.abs(np.diag(information)))
    unit = np.where(np.abs(theta) > 1e-100, np.abs(theta), spread)
    scale = np.outer(unit, unit)
    return np.linalg.inv(information * scale) * scale


def fit(
    causes: list[Cause],
    x: npt.NDArray,
    Z: npt.NDArray,
    e: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray | None,
) -> JointRegressionFit:
    """Maximise the joint likelihood from the causes' own approximate fits
    (:func:`starts`), by the search and the check of its answer that every
    parametric regression has (``_fit_skeleton.optimise_ph``,
    ``judge_search``), the quadrature set again at each answer until the
    answer no longer moves."""
    data = JointRegression(causes, x, Z, c, n, e, tl)
    names: list[str] = []
    bounds: list = []
    coefs: list[Any] = []
    baseline: list[tuple[int, str]] = []
    floor = np.ones(data.free.size)
    for cause, start in zip(causes, data.offsets):
        k_dist = cause.model.k_dist
        columns = []
        for j in cause.free:
            pos = len(names)
            names.append(f"{cause.label}: {cause.names[j]}")
            bounds.append(cause.bounds[j])
            if j < k_dist:
                baseline.append((pos, names[-1]))
            elif cause.model.kind != ACCELERATED_LIFE:
                coefs.append((pos, names[-1]))
                columns.append((pos, j - k_dist))
        if columns and len(cause.names) - k_dist == Z.shape[1]:
            floor = floor * coefficient_floor(floor.size, columns, Z)
        # (and a Gompertz's shape in the ages', #2373)
        own = dict(
            zip(range(len(names) - len(cause.free), len(names)), cause.free)
        )
        at = [own.get(pos, len(cause.names)) for pos in range(floor.size)]
        floor = in_age_units(floor, cause.model.dist, at, x)
    to_search, to_natural = bounds_convert(
        None, bounds, None, {name: i for i, name in enumerate(names)}
    )[:2]
    one_sided = one_sided_positions(bounds, range(len(bounds)))

    def objective(u: Any) -> Any:
        return data.neg_ll(data.full(to_natural(u)))

    def natural(u: npt.NDArray) -> npt.NDArray:
        return np.asarray(to_natural(u), dtype=float)

    with np.errstate(all="ignore"), ignoring_warnings(RuntimeWarning):
        u = np.asarray(to_search(data.start[data.free]), dtype=float)
        data.adapt(data.full(natural(u)))
        u0 = u = finite_start(objective, u, None)
        at_start = float(objective(u))
        res = optimise_ph(objective, u, quiet=True, floor=floor)
        for _ in range(_MAX_ROUNDS):
            data.adapt(data.full(natural(res.x)))
            res.fun = float(objective(res.x))
            before = np.array(res.x, dtype=float)
            verdict = judge_search(
                objective,
                res,
                coefs,
                u0,
                data.n_obs,
                floor=floor,
                one_sided=one_sided,
                baseline=baseline,
            )
            res = verdict.res
            moved = np.abs(res.x - before) / np.maximum(np.abs(res.x), floor)
            if verdict.maximum not in PASSED_CHECKS or np.max(moved) < 1e-7:
                break
        # (one that ran off has moved on since the nodes were set, and a law
        # that concentrates between them looks likelier than it is)
        data.adapt(data.full(natural(res.x)))
        res.fun = float(objective(res.x))
        if res.fun > at_start + 1e-6:
            verdict = _above_its_start(
                lambda v: data.adapt(data.full(natural(v))),
                objective,
                (np.asarray(u0, dtype=float), at_start),
                verdict,
            )
            res = verdict.res
        theta = natural(res.x)
        neg_ll = float(res.fun)
        information = natural_information(
            verdict.derivatives, lambda v: to_natural(v), res.x
        )
        full = np.array(data.start, dtype=float)
        full[data.free] = theta
        cov = None
        if information is not None and not verdict.no_maximum:
            cov = np.zeros((full.size, full.size))
            cov[np.ix_(data.free, data.free)] = _inverse_at(information, theta)
    models, reported = _place(data, full, cov, neg_ll, verdict)
    data.estimate, data.covariance = full, cov
    say_verdict(
        verdict,
        what="The joint fit of the causes (left- or interval-censored rows)",
        dist="/".join(
            dict.fromkeys(cause.model.distribution.name for cause in causes)
        ),
        values=dict(zip(names, theta)),
        seen=True,
    )
    return JointRegressionFit(
        models=models,
        covariance=reported,
        neg_ll=neg_ll,
        k=int(theta.size),
        n_ic=data.n_ic,
        data=data,
    )


def _above_its_start(
    adapt: Any, objective: Any, start: tuple, verdict: Any
) -> Any:
    """``verdict`` of a search that ended at a likelihood below that of its
    ``start`` (the point and its ``objective``, the nodes set for it), at the
    best point on the way back there. A law that concentrates between the
    nodes of a window is taken for likelier than it is, and the search went
    there. What it found to run off still does; one that found a maximum has
    not found the highest, and is then unverified."""
    begin, best = start
    x, value = begin, best
    at = np.array(verdict.res.x, dtype=float)
    for _ in range(_MAX_BACK):
        at = 0.5 * (at + begin)
        adapt(at)
        there = float(objective(at))
        if there < value:
            x, value = at, there
        elif value < best:
            break
    adapt(x)
    res = copy.copy(verdict.res)
    res.x, res.fun = np.array(x), value
    return verdict._replace(
        res=res,
        maximum=verdict.maximum if verdict.no_maximum else "unverified",
        derivatives=None,
        gap=None,
    )


def _place(
    data: JointRegression,
    full: npt.NDArray,
    cov: npt.NDArray | None,
    neg_ll: float,
    verdict: Any,
) -> tuple[dict, npt.NDArray | None]:
    """Each cause's model at the joint estimate ``full`` (its baseline
    where it was searched), as the cause's own fit reports one: the
    baseline moved to ``Z = 0`` where the family allows it
    (``Centring.finish``), with its block of the joint covariance; and the
    joint covariance of the parameters reported."""
    J = np.eye(full.size)
    params = data.split(full)
    models: dict = {}
    for i, cause in enumerate(data.causes):
        block = slice(int(data.offsets[i]), int(data.offsets[i + 1]))
        own = np.asarray(params[i], dtype=float)
        template = cause.model
        k_dist = template.k_dist
        at = own
        if template._fit_centring is not None:
            centers: list = [other.center for other in data.causes]
            centers[i] = None
            shifted = data._recentred(centers)

            def neg_ll_at_zero(*p: Any, i: int = i) -> float:
                return float(
                    shifted.neg_ll([*params[:i], list(p), *params[i + 1 :]])
                )

            names = [f"{cause.label}: {name}" for name in cause.names]
            at, _, move = _centring(cause).finish(
                own,
                neg_ll,
                neg_ll_at_zero,
                tuple(cause.bounds),
                template.distribution.name,
                [v for v in verdict.runaway if v in names],
                tuple(v for v in verdict.baseline if v in names),
                tuple(names[:k_dist]),
                ours=is_own(template.model),
                told=True,
            )
            J[block, block] = move
        model = template.with_params(at)
        model.maximum = verdict.maximum
        model._runaway = {}
        models[cause.label] = model
    if cov is None:
        return models, None
    moved = J @ cov @ J.T
    moved = 0.5 * (moved + moved.T)
    for i, cause in enumerate(data.causes):
        block = slice(int(data.offsets[i]), int(data.offsets[i + 1]))
        model = models[cause.label]
        if model.aliased.size:
            # No variance for a coefficient that was not estimated.
            lost = block.start + model.k_dist + model.aliased
            moved[lost, :] = np.nan
            moved[:, lost] = np.nan
    for i, cause in enumerate(data.causes):
        block = slice(int(data.offsets[i]), int(data.offsets[i + 1]))
        model = models[cause.label]
        model._restored_covariance = moved[block, block].copy()
        if model.kind != ACCELERATED_LIFE:
            # Its Wald bounds are computed where it was fitted, as the
            # cause's own fit's are.
            center = cause.center
            if center is None:
                center = np.zeros(len(cause.names) - model.k_dist)
            model._restored_inference = (
                np.asarray(params[i], dtype=float),
                np.asarray(center, dtype=float),
                cov[block, block].copy(),
            )
    return models, moved


class Searched:
    """The model as the likelihood-ratio bounds search it (``lr_curve``):
    ``with_params`` takes the parameters the joint likelihood was searched
    in, each cause's baseline at the centre of its covariates. A baseline
    at ``Z = 0`` far from the covariates is all but one direction with the
    coefficients, along which a search stops short."""

    def __init__(self, model: Any, data: JointRegression) -> None:
        self.model = model
        self.data = data
        # (what the warning of a bound not searched advises by)
        self._fit_rows = model._fit_rows

    def with_params(self, values: npt.NDArray) -> Any:
        return self.model.with_params(self.data.reported(values))


def region(data: JointRegression) -> Any:
    """The joint likelihood over every cause's parameters, as they were
    searched (:class:`Searched`), as the ``LikelihoodRegion`` the
    likelihood-ratio bounds search, with its exact gradient; the
    parameters held in the fit are held."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    def neg_ll(theta: npt.NDArray) -> float:
        return float(data.neg_ll(data.split(np.asarray(theta, dtype=float))))

    gradient = grad(lambda theta: data.neg_ll(data.split(theta)))

    def neg_ll_grad(theta: npt.NDArray) -> npt.NDArray:
        return np.asarray(gradient(np.asarray(theta, float)), dtype=float)

    params = np.asarray(data.estimate, dtype=float)
    held = set(range(params.size)) - {int(i) for i in data.free}
    names = [f"{c.label}: {name}" for c in data.causes for name in c.names]
    bounds = [b for cause in data.causes for b in cause.bounds]
    return LikelihoodRegion(
        neg_ll,
        params,
        names,
        bounds,
        held,
        data.covariance,
        neg_ll_grad=neg_ll_grad,
    )
