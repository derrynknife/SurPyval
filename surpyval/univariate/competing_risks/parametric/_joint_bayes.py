"""
The joint Bayesian target of a parametric competing-risks model whose data
hold failures found in a window (left censored, ``c = -1``, or interval
censored, ``c = 2``).

A unit known to have failed from cause :math:`k` somewhere in
:math:`(a, b]` contributes the probability of exactly that: that the
first failure of any cause fell in the window *and* was cause :math:`k`'s,

.. math::
    \\int_a^b h_k(u)\\, S(u)\\, du
    = \\int_a^b f_k(u) \\prod_{j \\neq k} S_j(u)\\, du
    = \\mathrm{CIF}_k(b) - \\mathrm{CIF}_k(a),

where :math:`S = \\prod_j S_j` is the all-cause survival. It is the
cause's *sub-density* integrated over the window, not the difference of
cause :math:`k`'s own (net) distribution, :math:`F_k(b) - F_k(a)`, which
would ignore the other causes acting inside the window. Every cause's
parameters are in that integral, so the posterior no longer splits into a
fit a cause; this target holds them all at once, for the shared engines
(the grid for up to three free parameters, Laplace beyond).

The rest of the likelihood is the maximum-likelihood fit's
(``_interval_likelihood``): an exact failure from cause :math:`k` at
:math:`x` gives :math:`h_k(x) S(x)`, a unit still working at :math:`x`
gives :math:`S(x)`, and every unit seen only from its entry time
:math:`t_l` is divided by :math:`S(t_l)`; a left-censored row's window
runs from its entry (or from the start). The rows are prepared by that
module, so the two fits read the data in the same way.

Here the likelihood is evaluated at many parameter points at once (the
grid's lattice), so the window's integral is taken afresh at each point,
on the cause's own probability scale :math:`p = F_k(u)` at that point's
parameters, where the integrand is the other causes' survival
(bounded by 1): a 48-point Gauss-Legendre rule with its nodes gathered at
both ends, as the Bayesian incidence's draws are taken. Where those nodes do
not follow the other causes' survival (it falls from 1 to 0 between two of
them, as where another cause comes long before this one), or the window is
too far in the cause's tail for that scale, the point is taken again with
the nodes where the chance is (:func:`_where_the_chance_is`). Where the
causes' shapes are so near 0 that some of the chance is at ages too small for
a floating-point number, that part of it is
:func:`~surpyval.univariate.competing_risks.parametric._interval_likelihood.chance_before`'s,
as in the maximum-likelihood fit (:func:`_with_the_first_ages`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.prior import JointPrior, PriorSpec
from surpyval.bayes.target import Target
from surpyval.serialisation import to_native
from surpyval.univariate.competing_risks._given_entry import (
    CauseLife,
    Rows,
    far_rows,
    parts_of,
)
from surpyval.univariate.competing_risks.labels import label_from_native
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.utils.warnings import ignoring_warnings

#: The rule on a window's probability scale (nodes gathered at both
#: ends by ``p = 3 v^2 - 2 v^3``).
_V, _W = np.polynomial.legendre.leggauss(48)
_V = 0.5 * (_V + 1.0)
_P_NODES = 3 * _V**2 - 2 * _V**3
_P_WEIGHTS = 0.5 * _W * 6 * _V * (1 - _V)
#: The rule is kept where the others' cumulative hazard rises by no more
#: than the first of these between two of its nodes that count (hold more
#: than ``_COUNTS`` of the integral): it is then right to about 1e-5 or
#: better, over 80,000 windows of four laws. Past the second it is not used,
#: and between them the one passes into the other, so that the likelihood
#: has no jump for a curvature by differences to meet. (Beside a cause that
#: starts steeply at an age of 0, a Normal or a Gumbel, whose window runs on
#: below 0, can be off by up to 5e-3 with the rule kept: the others' hazard
#: leaps in the middle of the window.)
_STEPS = (0.3, 0.5)
_COUNTS = 1e-9
#: The rule is kept where the window holds more of the cause's probability
#: by its end than this
_THIN = 1e-8
#: What lies this far below the top of the integrand, in logs, is left out
_DEEP = 45.0
#: The panels, as shares of the way from the integrand's top to where that
#: is so: finer next to the top, on either side. (On the way up to it a
#: LogLogistic beside another can be all but level over tens of units, and
#: then falls within one)
_LEFT = np.r_[
    np.arange(12.0, 0.0, -1.0) / 12.0, 2.0 ** -np.arange(4.0, 11.0), 0.0
]
_RIGHT = np.r_[0.0, 2.0 ** -np.arange(8.0, -1.0, -1.0)]
_PANEL_X, _PANEL_W = np.polynomial.legendre.leggauss(12)
#: The log of the smallest share of a window's end, or of the cause's
#: probability by then, that :func:`_where_the_chance_is` looks at
_LEAST = -690.0
#: The ages before this share of a window's end, or before the second of these,
#: are taken apart where they hold more than the third of the chance
_FIRST = (1e-280, 1e-290, 1e-8)
#: Windows a block of :func:`_where_the_chance_is`.
_WINDOWS = 8192
#: Parameter points a block of the vectorised likelihood.
_BLOCK = 2048


def _H(dist: Any, lo: float, x: npt.NDArray, p: list) -> npt.NDArray:
    """The cumulative hazard at ``x`` (broadcast against the parameters
    ``p``), 0 at or below the support's lower end ``lo``."""
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x) & (x > lo)
    inside = (lo + 1.0) if np.isfinite(lo) else 0.0
    safe = np.where(mask, x, inside)
    with np.errstate(all="ignore"):
        out = np.asarray(dist.Hf(safe, *p), dtype=float)
    return np.where(mask, out, 0.0)


def window_log_probability(
    i: int,
    a: npt.NDArray,
    b: npt.NDArray,
    dists: list,
    los: list,
    params: list,
) -> npt.NDArray:
    """
    The log probability that a unit fails first from cause ``i`` in each
    window ``(a, b]``, :math:`\\log \\int_a^b f_i(u) \\prod_{j \\neq i}
    S_j(u)\\,du`, at ``N`` parameter points at once: ``params[j]`` is
    cause ``j``'s parameters, each an ``(N, 1)`` column. Returns
    ``(N, len(a))``.
    """
    dist = dists[i]
    p_i = [q[:, :, None] for q in params[i]]  # (N, 1, 1)
    a = np.asarray(a, dtype=float)[None, :]
    b = np.asarray(b, dtype=float)[None, :]
    lo_i = los[i]
    from_start = ~np.isfinite(a) | (a <= lo_i)
    with np.errstate(all="ignore"):
        Pa = np.where(
            from_start,
            0.0,
            np.asarray(
                dist.ff(np.where(from_start, b, a), *params[i]), dtype=float
            ),
        )
        Pb = np.asarray(dist.ff(b, *params[i]), dtype=float)
    width = Pb - Pa  # (N, R)

    def others(u: npt.NDArray) -> npt.NDArray:
        """The cumulative hazard of the other causes."""
        H = np.zeros(u.shape)
        for j, d in enumerate(dists):
            if j != i:
                H = H + _H(d, los[j], u, [q[:, :, None] for q in params[j]])
        return H

    # On the cause's probability scale: int_{Pa}^{Pb} S_others(F^-1(p)) dp.
    P = Pa[..., None] + width[..., None] * _P_NODES  # (N, R, 48)
    with np.errstate(all="ignore"):
        U = np.asarray(dist.qf(np.clip(P, 0.0, 1.0), *p_i), dtype=float)
    # (a probability that rounds to 1 has no quantile but infinity)
    U = np.where(np.isposinf(U), b[..., None], U)
    ahead = np.where(from_start, lo_i, a)[..., None]
    H = others(np.concatenate([ahead * np.ones((len(U), 1, 1)), U], axis=2))
    g = np.exp(-H[..., 1:])
    g = np.where(np.isfinite(g), g, 0.0)
    parts = g * _P_WEIGHTS
    share = np.sum(parts, axis=-1)
    out = width * share
    # Whether the rule followed the others' survival: no large step next to
    # a node that counts
    counts = parts > _COUNTS * share[..., None]
    counts[..., 1:] |= counts[..., :-1]
    with np.errstate(all="ignore"):
        steps = np.where(counts, np.diff(H, axis=-1), 0.0)
        part = np.max(steps, axis=-1) - _STEPS[0]
        part = np.clip(part / (_STEPS[1] - _STEPS[0]), 0.0, 1.0)
        part = part**2 * (3.0 - 2.0 * part)
        part[~((share > 0) & (width > _THIN * Pb))] = 1.0
        out = np.where(out > 0, np.log(np.where(out > 0, out, 1.0)), -np.inf)
    again = np.flatnonzero(~(part == 0) & (Pb > 0))
    a, b = (np.broadcast_to(v, part.shape) for v in (a, b))
    from_start = np.broadcast_to(from_start, part.shape)
    for first in range(0, again.size, _WINDOWS):
        at = np.unravel_index(again[first : first + _WINDOWS], part.shape)
        columns = [[q[at[0], 0] for q in p] for p in params]
        for start in (True, False):
            some = from_start[at] == start
            if some.any():
                rows = tuple(k[some] for k in at)
                found = _where_the_chance_is(
                    i,
                    None if start else a[rows],
                    b[rows],
                    dists,
                    los,
                    [[q[some] for q in p] for p in columns],
                )
                w, old = part[rows], out[rows]
                with np.errstate(all="ignore"):
                    mixed = (1.0 - w) * old + w * found
                out[rows] = np.where(w < 1.0, mixed, found)
    if lo_i == 0 and from_start.any():
        _with_the_first_ages(out, i, b, from_start, dists, los, params)
    return out


def _with_the_first_ages(
    out: npt.NDArray,
    i: int,
    b: npt.NDArray,
    from_start: npt.NDArray,
    dists: list,
    los: list,
    params: list,
) -> None:
    """Sets the log probabilities ``out`` of the windows from the start of
    life to ``b`` that have a part of their chance at the smallest ages, where
    the other causes strike too. A quantile there rounds to an age of 0, at
    which no other cause has struck, and the chance was too high (#2436)."""
    u = np.maximum(b * _FIRST[0], _FIRST[1])
    with np.errstate(all="ignore"):
        H = [_H(d, lo, u, p) for d, lo, p in zip(dists, los, params)]
        others = np.minimum(sum(h for j, h in enumerate(H) if j != i), 1.0)
        early = -np.expm1(-H[i]) * others > _FIRST[2] * np.exp(out)
    found = np.flatnonzero(early & from_start & (u < b))
    for first in range(0, found.size, _WINDOWS):
        at = np.unravel_index(found[first : first + _WINDOWS], out.shape)
        own = [[q[at[0], 0] for q in p] for p in params]
        pairs = []
        with np.errstate(all="ignore"):
            for d, lo, p, h in zip(dists, los, own, H):
                x = np.where(u[at] > lo, u[at], lo + 1.0)
                pairs.append((h[at], np.asarray(d.log_df(x, *p)) + h[at]))
            rest = [pair for j, pair in enumerate(pairs) if j != i]
            before = np.log(joint.chance_before(*pairs[i], rest))
        # (from an age of 0, no matter: by the log of the age, from ``u`` on)
        since = np.log(u[at] / b[at])
        after = _where_the_chance_is(
            i, np.zeros(since.size), b[at], dists, los, own, since
        )
        out[at] = np.logaddexp(before, after)


def _where_the_chance_is(
    i: int,
    a: npt.NDArray | None,
    b: npt.NDArray,
    dists: list,
    los: list,
    params: list,
    least: float | npt.NDArray = _LEAST,
) -> npt.NDArray:
    """
    :func:`window_log_probability` for one window a parameter point, each
    parameter a value a window, with the nodes about the top of the
    integrand, from the ``least`` value of the log that it is taken over.

    With no start ``a`` the integral is over the log of the cause's own
    probability, and else over the log of the time since ``a``: there the
    integrand has one top, with a width that can be seen, however far below
    the window's end that is. The top, and the points on either side of it
    past which nothing counts, are found by a search on a grid that is
    narrowed, and the panels are set from them.
    """
    dist, every = dists[i], np.arange(b.size)[:, None]
    own = [q[:, None] for q in params[i]]
    b = b[:, None]

    def logs(s: npt.NDArray) -> npt.NDArray:
        """The log of the integrand."""
        if a is None:
            end = np.asarray(dist.ff(b, *own), dtype=float)
            u = np.asarray(dist.qf(np.minimum(end * np.exp(s), 1.0), *own))
            u = np.where(np.isposinf(u), b, u)
            out = np.log(end) + s
        else:
            begin = a[:, None]
            u = begin + (b - begin) * np.exp(s)
            out = np.asarray(dist.log_df(u, *own), dtype=float)
            out = out + np.log(b - begin) + s
        for j, d in enumerate(dists):
            if j != i:
                out = out - _H(d, los[j], u, [q[:, None] for q in params[j]])
        return np.where(np.isnan(out), -np.inf, out)

    with np.errstate(all="ignore"):
        least = np.broadcast_to(np.reshape(least, (-1, 1)), b.shape)
        low, high = least, np.zeros(b.shape)
        for size in (65,) + (9,) * 9:
            s = low + (high - low) * np.linspace(0.0, 1.0, size)
            values = logs(s)
            k = np.argmax(values, axis=1)[:, None]
            low = s[every, np.maximum(k - 1, 0)]
            high = s[every, np.minimum(k + 1, size - 1)]
        top, peak = values[every, k], s[every, k]
        ends = []
        for near, far in ((peak, least), (peak, np.zeros(b.shape))):
            for size in (17,) + (9,) * 5:
                s = near + (far - near) * np.linspace(0.0, 1.0, size)
                gone = logs(s) < top - _DEEP
                gone[:, -1] = True
                k = np.argmax(gone, axis=1)[:, None]
                near, far = s[every, np.maximum(k - 1, 0)], s[every, k]
            ends.append(far - peak)
        left, right = peak + ends[0] * _LEFT, peak + ends[1] * _RIGHT
        edges = np.concatenate([left, right[:, 1:]], axis=1)
        half = 0.5 * np.diff(edges, axis=1)[:, :, None]
        s = edges[:, :-1, None] + half * (1.0 + _PANEL_X)
        values = logs(s.reshape(b.size, -1)).reshape(s.shape)
        total = np.sum(
            np.exp(values - top[:, :, None]) * half * _PANEL_W, (1, 2)
        )
        found = top[:, 0] + np.log(total)
    return np.where(np.isfinite(top[:, 0]), found, -np.inf)


class JointCompetingRisksTarget(Target):
    """The likelihood of every cause's parameters at once (see the module
    description), for the shared Bayesian engines.

    Parameters
    ----------
    causes : list
        The causes, in order.
    dists : list
        Each cause's distribution.
    x, c, n, e, t
        The data as ``ParametricCompetingRisks._validate`` returns them.
    mle : ParametricCompetingRisks or None
        The joint maximum-likelihood fit to the same data.
    """

    tag = "competing_risks_joint"
    family = "competing-risks model"
    unit_name = "row"

    def __init__(
        self,
        causes: list,
        dists: list,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        e: npt.NDArray,
        t: npt.NDArray,
        mle: Any = None,
    ) -> None:
        self.causes = list(causes)
        self.dists = list(dists)
        self.prepared = joint.prepare(self.causes, self.dists, x, c, n, e, t)
        self.mle = mle
        self.data = (x, c, n, e, t)
        self.fixed = {}
        self.dist = None
        labels = [str(k) for k in self.causes]
        if len(set(labels)) < len(labels):
            labels = [repr(k) for k in self.causes]
        self.labels = labels
        self.names = []
        self.slices = []
        start = 0
        for label, d in zip(labels, self.dists):
            self.names += [f"{label}.{p}" for p in d.parameter_names]
            self.slices.append(slice(start, start + d.k))
            start += d.k
        self.bounds = []
        for d in self.dists:
            self.bounds += list(d.bounds)

    def name_of(self, cause: Any, parameter: str) -> str:
        """The target's name of a cause's parameter."""
        return f"{self.labels[self.causes.index(cause)]}.{parameter}"

    # -- the likelihood ------------------------------------------------------

    def _row_log_lik(self, theta: npt.NDArray) -> tuple[list, Any]:
        """Each group of rows' log-likelihood a row (not yet times its
        count) at ``(N, k)`` parameter points, ``[(values, counts,
        rows)]`` with ``rows`` the prepared rows they are, and the entry
        terms ``(values, counts, rows)`` (``None`` without left
        truncation), apart: :math:`+H(t_l)` a row seen from its entry."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        data = self.prepared
        dists, los = self.dists, data.los
        params = [
            [theta[:, s][:, j : j + 1] for j in range(d.k)]
            for s, d in zip(self.slices, dists)
        ]
        K = len(dists)

        def H_all(view_points: list) -> npt.NDArray:
            # sum_j H_j at the points (every cause's view of them)
            total: Any = 0.0
            for j in range(K):
                pts = view_points[j]
                x = np.where(pts.mask, pts.safe, -np.inf)
                total = total + _H(dists[j], los[j], x[None, :], params[j])
            return np.asarray(total) * np.ones((theta.shape[0], 1))

        out = []
        entry = None
        with np.errstate(all="ignore"):
            if data.n_censored.size:
                out.append(
                    (
                        -H_all(data.censored_at),
                        data.n_censored,
                        data.index_censored,
                    )
                )
            if data.n_entry.size:
                entry = (H_all(data.entry_at), data.n_entry, data.index_entry)
            for i, rows in enumerate(data.rows):
                if rows.n_exact.size:
                    pts = rows.exact_at[i]
                    log_f = np.asarray(
                        dists[i].log_df(pts.safe[None, :], *params[i]),
                        dtype=float,
                    )
                    log_f = np.where(pts.mask[None, :], log_f, -np.inf)
                    # f_i S_others = h_i S: log f_i - sum_{j != i} H_j
                    others = H_all(rows.exact_at) - _H(
                        dists[i],
                        los[i],
                        np.where(pts.mask, pts.safe, -np.inf)[None, :],
                        params[i],
                    )
                    out.append(
                        (log_f - others, rows.n_exact, rows.index_exact)
                    )
                if rows.n_window.size:
                    out.append(
                        (
                            window_log_probability(
                                i, rows.a, rows.b, dists, los, params
                            ),
                            rows.n_window,
                            rows.index_window,
                        )
                    )
            if data.n_unknown.size:
                # a failure of some cause in (a, b]: S(a) - S(b)
                H_a = H_all(data.unknown_a)
                H_b = H_all(data.unknown_b)
                gap = -np.expm1(H_a - H_b)
                out.append(
                    (
                        np.where(
                            gap > 0,
                            -H_a + np.log(np.where(gap > 0, gap, 1.0)),
                            -np.inf,
                        ),
                        data.n_unknown,
                        data.index_unknown,
                    )
                )
        far, values = self._given_entry(theta)
        if far.any():
            # (such a row has its entry in it)
            out = [
                (np.where(far[:, of], values[:, of], v), n, of)
                for v, n, of in out
            ]
            if entry is not None:
                v, n, of = entry
                entry = (np.where(far[:, of], 0.0, v), n, of)
        return out, entry

    def _given_entry(
        self, theta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Which rows lie so far out at each parameter point that they are
        taken given the unit was alive at their start (``_given_entry``),
        and the log-likelihood of those a unit: both ``(N, rows)``."""
        points, data = len(theta), self.prepared
        size = data.n_rows
        rows = Rows(*(np.tile(v, points) for v in data.table))

        def life(dist: Any, lo: float, s: slice) -> CauseLife:
            def at(name: str) -> Any:
                def of(x: npt.NDArray, by: npt.NDArray) -> npt.NDArray:
                    p = theta[by // size, s].T
                    inside = np.isfinite(x) & (x > lo)
                    safe = np.where(
                        inside, x, lo + 1.0 if np.isfinite(lo) else 0.0
                    )
                    found = np.asarray(getattr(dist, name)(safe, *p), float)
                    return np.where(inside, found, 0.0)

                return of

            return CauseLife(at("Hf"), at("hf"))

        lives = [life(*v) for v in zip(self.dists, data.los, self.slices)]
        values = np.zeros(size * points)
        with np.errstate(all="ignore"):
            far = far_rows(lives, rows, points)
            every = np.flatnonzero(far)
            for start in range(0, every.size, _BLOCK):
                these = np.zeros(far.size, dtype=bool)
                these[every[start : start + _BLOCK]] = True
                for by, part in parts_of(lives, rows, these):
                    values[by] += part
        return far.reshape(points, size), values.reshape(points, size)

    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        total = np.empty(theta.shape[0])
        for s in range(0, theta.shape[0], _BLOCK):
            block = theta[s : s + _BLOCK]
            ll = np.zeros(block.shape[0])
            groups, entry = self._row_log_lik(block)
            if entry is not None:
                groups = groups + [entry]
            with np.errstate(all="ignore"):
                for values, counts, _ in groups:
                    terms = np.where(counts[None, :] > 0, values, 0.0)
                    ll = ll + terms @ counts
            total[s : s + _BLOCK] = ll
        return np.where(np.isfinite(total), total, -np.inf)

    def neg_ll(self, theta: npt.NDArray) -> float:
        return -float(self.log_lik(np.asarray(theta, dtype=float))[0])

    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        """Each group of identical rows' log-likelihood a row (right
        censored, each cause's exact and window rows, then the failures
        in a window from an unknown cause), a row seen from its entry
        with its own entry term."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        groups, entry = self._row_log_lik(theta)
        if entry is not None:
            at_entry = np.zeros((theta.shape[0], self.prepared.n_rows))
            at_entry[:, entry[2]] = entry[0]
            groups = [
                (v + at_entry[:, rows], c, rows) for v, c, rows in groups
            ]
        return np.concatenate([v for v, _, _ in groups], axis=1)

    def unit_counts(self) -> npt.NDArray:
        data = self.prepared
        parts = [data.n_censored] if data.n_censored.size else []
        for rows in data.rows:
            if rows.n_exact.size:
                parts.append(rows.n_exact)
            if rows.n_window.size:
                parts.append(rows.n_window)
        if data.n_unknown.size:
            parts.append(data.n_unknown)
        return np.concatenate(parts)

    # -- the maximum-likelihood fit -----------------------------------------

    def estimates(self) -> npt.NDArray:
        return np.concatenate(
            [
                np.asarray(self.mle.models[k].params, dtype=float).ravel()
                for k in self.causes
            ]
        )

    def covariance(self) -> npt.NDArray:
        return np.asarray(self.mle._joint["covariance"], dtype=float)

    def maximum(self) -> str:
        if self.mle is None:
            return "unknown"
        return str(getattr(self.mle.models[self.causes[0]], "maximum", ""))

    def mle_interval(self, name: str, alpha_ci: float) -> tuple | None:
        if self.mle is None:
            return None
        i = self.names.index(name)
        for k, s, d in zip(self.causes, self.slices, self.dists):
            if s.start <= i < s.stop:
                try:
                    with ignoring_warnings(), np.errstate(all="ignore"):
                        ci = np.asarray(
                            self.mle.models[k].param_cb(
                                d.parameter_names[i - s.start],
                                alpha_ci=alpha_ci,
                            ),
                            dtype=float,
                        ).reshape(-1)
                except (ValueError, TypeError, KeyError, AttributeError):
                    return None
                if ci.size == 2 and np.all(np.isfinite(ci)):
                    return float(ci[0]), float(ci[1])
        return None

    def with_params(self, theta: npt.NDArray) -> Any:
        from surpyval.univariate.competing_risks.parametric import (
            parametric_competing_risks as pcr,
        )

        theta = np.asarray(theta, dtype=float).ravel()
        return pcr.ParametricCompetingRisks.from_fitted(
            {
                k: d.from_params(theta[s])
                for k, s, d in zip(self.causes, self.slices, self.dists)
            }
        )

    def check(self, bound: Any) -> None:
        for j in bound.spec.joint:
            if not isinstance(j, CauseJointPrior):
                raise ValueError(
                    "With failures found in a window (c = -1 or 2) the "
                    "causes are fitted together, and a joint prior is taken "
                    "a cause at a time ({cause: prior} or one for every "
                    f"cause); a joint prior ({type(j).__name__}) over the "
                    "causes' parameters together is not taken."
                )

    def describe_data(self) -> str:
        n = float(np.sum(np.asarray(self.data[2], dtype=float)))
        return f"{n:g} units, {len(self.causes)} causes fitted together"

    def to_dict(self) -> dict:
        raise ValueError(
            "The joint competing-risks target is saved with its "
            "BayesianCompetingRisks (to_dict), not alone."
        )

    def rows_to_dict(self) -> dict:
        """The data and the maximum-likelihood fit, for the dictionary of
        the ``BayesianCompetingRisks``, which holds the causes and their
        distributions."""
        x, c, n, e, t = self.data
        return {
            "data": {
                "x": np.asarray(x, dtype=float).tolist(),
                "c": np.asarray(c, dtype=float).tolist(),
                "n": np.asarray(n, dtype=float).tolist(),
                "e": [to_native(v) for v in e],
                "t": np.asarray(t, dtype=float).tolist(),
            },
            "mle": None if self.mle is None else self.mle.to_dict(),
        }

    @classmethod
    def from_rows(
        cls, causes: list, dists: list, saved: dict
    ) -> JointCompetingRisksTarget:
        """The target of ``causes`` and ``dists`` on the rows
        :meth:`rows_to_dict` wrote."""
        from surpyval.univariate.competing_risks.parametric import (
            parametric_competing_risks as pcr,
        )

        data = saved["data"]
        x, c, n, t = (np.asarray(data[k], dtype=float) for k in "xcnt")
        e = np.empty(len(data["e"]), dtype=object)
        e[:] = [label_from_native(v) for v in data["e"]]
        mle = None
        if saved.get("mle") is not None:
            mle = pcr.ParametricCompetingRisks.from_dict(saved["mle"])
        return cls(causes, dists, x, c, n, e, t, mle)


class CauseJointPrior(JointPrior):
    """One cause's joint prior (``prior.on_quantities``,
    ``prior.from_model``, ``prior.MultivariateNormal``, an earlier fit's
    data) in the joint target: its parameters renamed onto the cause's
    (``beta`` to ``a.beta``) and the prior bound to that cause's
    distribution, exactly as the cause's own ``fit_bayes`` binds it, on
    the cause's columns of the joint parameters.

    Parameters
    ----------
    inner : JointPrior
        The prior, as the cause's own fit takes it.
    label : str
        The cause's label in the target's names.
    dist : ParametricFitter
        The cause's distribution.
    held : list of str
        The cause's parameters held by ``prior.fixed`` (not covered by a
        prior on every free parameter).
    """

    def __init__(
        self, inner: JointPrior, label: str, dist: Any, held: list
    ) -> None:
        self.inner = inner
        self.label = label
        self.dist = dist
        self.is_likelihood = bool(inner.is_likelihood)
        self.proper = bool(inner.proper)
        own = (
            inner.names
            if inner.names is not None
            else [p for p in dist.parameter_names if p not in held]
        )
        self.names = (
            None if self.is_likelihood else [f"{label}.{p}" for p in own]
        )

    def bind(self, fit: Any) -> Any:
        from surpyval.bayes.prior import BoundPriors

        prefix = f"{self.label}."
        names = list(self.dist.parameter_names)
        fixed = {
            k[len(prefix) :]: float(v)
            for k, v in fit.fixed.items()
            if k.startswith(prefix) and k[len(prefix) :] in names
        }
        try:
            sub = BoundPriors(
                PriorSpec(joint=[self.inner]),
                self.dist,
                names,
                list(self.dist.bounds),
                False,
                False,
                False,
                fixed,
            )
        except ValueError as e:
            raise ValueError(f"Cause {self.label}: {e}") from None
        cols = [fit.free_names.index(prefix + n) for n in sub.free_names]
        density = sub._factors[-1]

        def log_density(phi: npt.NDArray) -> Any:
            return density(np.atleast_2d(phi)[:, cols])

        return log_density

    def describe(self) -> str:
        return f"cause {self.label}: {self.inner.describe()}"

    def to_dict(self) -> dict:
        return self.inner.to_dict()


def to_target_priors(
    priors_by_cause: dict, target: JointCompetingRisksTarget
) -> PriorSpec:
    """Each cause's priors under the target's names: a prior on a
    parameter renamed (``beta`` to ``a.beta``), and a joint prior bound
    to the cause (:class:`CauseJointPrior`)."""
    from surpyval.bayes.prior import Fixed

    single: dict = {}
    joint: list = []
    for k in target.causes:
        p = priors_by_cause.get(k)
        if p is None:
            continue
        dist = target.dists[target.causes.index(k)]
        try:
            spec = PriorSpec.parse(p)
        except ValueError as e:
            raise ValueError(f"Cause {k!r}: {e}") from None
        names = list(dist.parameter_names)
        for name, value in spec.single.items():
            if name not in names:
                raise ValueError(
                    f"Cause {k!r} has no parameter {name!r}; its "
                    f"parameters are {', '.join(names)}."
                )
            single[target.name_of(k, name)] = value
        held = [n for n, v in spec.single.items() if isinstance(v, Fixed)]
        label = target.labels[target.causes.index(k)]
        joint += [CauseJointPrior(j, label, dist, held) for j in spec.joint]
    return PriorSpec(single, joint)


__all__ = [
    "CauseJointPrior",
    "JointCompetingRisksTarget",
    "to_target_priors",
    "window_log_probability",
]
