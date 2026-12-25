"""Failure modes in the accelerated joint model: each mode has a clock of
its own.

Mode ``k``'s clock runs at the rate ``psi_k(s) = exp(gamma_k'z + eta_k(s))``,
the marker's part ``eta_k`` with that mode's effects, so that by age ``t`` the
item has used up the effective age ``A_k(t) = int_0^t psi_k(s) ds`` of it, and
the mode's hazard and cumulative hazard are its own baseline's there,

    h_k(t) = h0_k(A_k(t)) psi_k(t),     H_k(t) = H0_k(A_k(t)).

An item runs on while no mode has failed it, ``S(t) = exp(-sum_k H_k(t))``.
As with proportional hazards (:mod:`._likelihood`, "competing failure
modes"), a failure at a known age has the hazard of its mode, one of unknown
mode the sum of them, and one found in ``(l, u]`` by mode ``k`` the chance

    int_l^u h_k(s) exp(-sum_j (H_j(s) - H_j(l))) ds,

which does not factor by mode.

This module gives what differs from the proportional hazards modes: the
hazards along an interval (:func:`failing_ages`), the cumulative hazard over
one (:func:`log_cumhaz_between`) and the lifetime's terms of the search for
each item's most likely path (:func:`cause_mode_terms`). One mode's functions
of an age are :mod:`._aft`'s, with that mode's parameters.
"""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd.scipy.special import logsumexp

from ._aft import (
    _log_h0,
    _log_H0_between,
    _log_rate,
    log_age,
    log_age_between,
)
from ._likelihood import (
    AgeRule,
    JointArrays,
    Layout,
    PathFunction,
    _between,
    age_rule,
    cause_thetas,
)


def log_cumhaz_between(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
) -> Any:
    """``log (H(hi_i) - H(lo_i))`` of one mode (``theta`` its own) at the
    nodes ``(N, K)``, for ``0 <= lo < hi``: the baseline's between the
    effective age at ``lo`` and that plus the age used up over the interval,
    integrated directly."""
    log_width = log_age_between(theta, path, params, arrays, lo, hi, centre)
    log_lo = log_age(theta, path, params, arrays, lo, centre)
    return _log_H0_between(log_lo, log_width, theta, lo > 0)


#: The log of the age used up over no time, for :func:`_running`: finite, so
#: that its derivatives are 0 and not ``nan``.
_NONE = -1e6


def _running(log_parts: Any) -> Any:
    """The log of the running sums of ``exp(log_parts)`` ``(n, A, K)`` along
    its ages: each age's part added to that of the one before, then the pairs
    to the pairs before, and so on, in logs, so that none is lost beside a
    later one."""
    n, A, K = log_parts.shape
    back = 1
    while back < A:
        before = anp.concatenate(
            [np.full((n, back, K), _NONE), log_parts[:, :-back]], axis=1
        )
        log_parts = anp.logaddexp(log_parts, before)
        back *= 2
    return log_parts


def failing_ages(
    thetas: list,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    a: npt.NDArray,
    b: npt.NDArray,
    centre: float,
) -> tuple[AgeRule, npt.NDArray, Any, list]:
    """The accelerated :func:`._likelihood._failing_ages`: the rule for a
    failure in ``(a, b]``, its log weights ``(N, A)``, and at its ages and
    the nodes, ``(N, K, A)``, the cumulative hazard of every mode together
    from ``a``, and the log of each mode's hazard.

    The age used up from ``a`` to each age of the rule is the running sum of
    what is used up between one and the next, 15 points each: the work is in
    proportion to the number of ages. (From ``a`` to every one, by a rule as
    fine as the interval's, it is in proportion to its square: most of a fit
    to inspected items, whose rule has up to 240 ages.)"""
    rule = age_rule(a, b, path.cuts, path.finer)
    s = rule.ages
    n, A = s.shape
    K = params.shape[1]
    # the stretch up to each age of every row's rule as a row of its own
    again = np.repeat(np.arange(n), A)
    inner, inner_params = arrays.take(again), params[again]
    before = np.concatenate([a[:, None], s[:, :-1]], axis=1).ravel()
    # (none before the first age of a piece of no width: a cut at an end)
    some = s.ravel() > before
    ends = np.where(some, s.ravel(), before + 1.0)
    between = age_rule(before, ends, path.cuts)
    live = s > a[:, None]
    ages = np.where(live, s, a[:, None] + 1.0)
    begun = a > 0
    start = begun[:, None, None]

    H_to: Any = 0.0
    log_h = []
    for th in thetas:
        log_psi = _log_rate(
            th, path, inner_params, inner, between.ages, centre
        )
        part = logsumexp(between.logw[:, None, :] + log_psi, axis=-1)
        part = anp.reshape(anp.where(some[:, None], part, _NONE), (n, A, K))
        used = anp.where(live[..., None], _running(part), 0.0)
        log_lo = log_age(th, path, params, arrays, a, centre)[:, None, :]
        log_dH = _log_H0_between(
            anp.reshape(log_lo * np.ones((1, A, 1)), (n * A, K)),
            anp.reshape(used, (n * A, K)),
            th,
            begun[again],
        )
        H_to = H_to + anp.reshape(anp.exp(log_dH), (n, A, K))
        safe = anp.where(start, log_lo, 0.0)
        log_A = anp.where(start, anp.logaddexp(safe, used), used)
        rate = _log_rate(th, path, params, arrays, ages, centre)
        log_h.append(_log_h0(anp.transpose(log_A, (0, 2, 1)), th) + rate)
    with np.errstate(divide="ignore"):
        logw = np.where(live, rule.logw, -np.inf)
    return rule, logw, anp.transpose(H_to, (0, 2, 1)), log_h


def cause_mode_terms(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    d: npt.NDArray,
    t: npt.NDArray,
    upper: npt.NDArray | None,
    helpers: tuple,
) -> tuple:
    """The lifetime's part of :func:`._likelihood._mode_objective`, ``(f, g,
    H)``, with several accelerated modes: each mode's terms as
    :func:`._aft.mode_terms` has them, put together as
    :func:`._likelihood._cause_mode_terms` puts the proportional hazards
    ones. For a row that fails in ``(t, upper]`` the term is ``(1 -
    exp(-Delta)) Delta_k / Delta``, the interval's probability where the
    modes' hazards are in proportion over it, which places the nodes."""
    followed, log_effect, weighted = helpers
    thetas = cause_thetas(theta, layout)
    N, q = len(arrays.w), layout.q
    positive = t > 0
    safe = np.where(positive, t, 1.0)
    cause = np.asarray(arrays.e, dtype=int)
    failed = d > 0

    def effects(raw: list, th: dict) -> list:
        zeta = np.asarray(th["zeta"], dtype=float).reshape(-1)
        return [(zeta[j], m, J) for j, (_, m, J) in enumerate(raw)]

    def aged(over: AgeRule, raw: list, th: dict) -> tuple:
        """The log of the age used up over the rule's ages, and over its
        shares at them the mean gradient ``a`` of the log rate and that of
        the gradient's outer product."""
        lin = arrays.Z @ np.asarray(th["gamma"], dtype=float)
        terms = effects(raw, th)
        log_lam = lin[:, None] + over.logw + log_effect(terms)
        log_A = np.asarray(logsumexp(log_lam, axis=1))
        return (log_A, *weighted(np.exp(log_lam - log_A[:, None]), terms))

    f, g, H = np.zeros(N), np.zeros((N, q)), np.zeros((N, q, q))
    over = age_rule(np.zeros(N), safe, path.cuts, path.finer)
    raw = followed(over.ages)
    ages = []
    for th in thetas:
        log_A, a, S = aged(over, raw, th)
        ages.append(
            (
                np.where(positive, log_A, 0.0),
                np.where(positive[:, None], a, 0.0),
                np.where(positive[:, None, None], S, 0.0),
            )
        )
    # each item's share of the hazard it failed by: all its mode's, or of
    # every mode in proportion where that is not known
    shares = np.zeros((len(thetas), N))
    if failed.any():
        at_T = followed(safe[:, None])
        log_h, grads = np.empty((len(thetas), N)), []
        for k, th in enumerate(thetas):
            terms = effects(at_T, th)
            lin = arrays.Z @ np.asarray(th["gamma"], dtype=float)
            log_h[k] = (
                np.asarray(_log_h0(ages[k][0], th))
                + lin
                + log_effect(terms)[:, 0]
            )
            grads.append(
                (float(th["beta"]) - 1.0) * ages[k][1]
                + sum(effect * JT[:, 0] for effect, _, JT in terms)
            )
        unknown = cause < 0
        log_any = np.asarray(logsumexp(log_h, axis=0))
        for k in range(len(thetas)):
            mine = cause == k
            part = np.exp(log_h[k] - log_any)
            shares[k] = np.where(unknown, part, mine) * failed
            f = f - np.where(failed & mine, d * log_h[k], 0.0)
            g = g - (d * shares[k])[:, None] * grads[k]
        f = f - np.where(failed & unknown, d * log_any, 0.0)
    for th, (log_A, a, S), share in zip(thetas, ages, shares):
        beta, log_alpha = float(th["beta"]), np.log(float(th["alpha"]))
        H_t = np.where(positive, np.exp(beta * (log_A - log_alpha)), 0.0)
        outer = np.einsum("ni,nj->nij", a, a)
        f = f + H_t
        g = g + (beta * H_t)[:, None] * a
        weight = np.maximum(beta * H_t - d * share * (beta - 1.0), 0.0)
        H = (
            H
            + weight[:, None, None] * (S - outer)
            + (beta**2 * H_t)[:, None, None] * outer
        )
    if upper is None:
        return f, g, H
    rows, lo, hi = _between(t, upper)
    if not rows.any():
        return f, g, H
    over = age_rule(lo, hi, path.cuts, path.finer)
    raw = followed(over.ages)
    start = rows & (lo > 0)
    deltas, g_deltas = [], []
    for th, (log_A, a, _) in zip(thetas, ages):
        beta, log_alpha = float(th["beta"]), np.log(float(th["alpha"]))
        log_dA, da, _ = aged(over, raw, th)
        log_lo = np.where(start, log_A, 0.0)
        grown = np.logaddexp(0.0, log_dA - log_lo)
        H_lo = np.exp(beta * (log_lo - log_alpha))
        H_own = np.exp(beta * (log_dA - log_alpha))
        delta = np.where(start, H_lo * np.expm1(beta * grown), H_own)
        # (the difference of the two ends' hazards from expm1, as for one
        # mode, so that a narrow interval keeps its digits)
        by_dA = beta * np.where(
            start,
            H_lo * np.exp((beta - 1.0) * grown + log_dA - log_lo),
            H_own,
        )
        by_lo = beta * np.where(
            start, H_lo * np.expm1((beta - 1.0) * grown), 0.0
        )
        g_delta = by_dA[:, None] * da + by_lo[:, None] * a
        deltas.append(np.where(rows, delta, 0.0))
        g_deltas.append(np.where(rows[:, None], g_delta, 0.0))
    delta = np.where(rows, sum(deltas), 1.0)
    g_delta = sum(g_deltas)
    small = -np.expm1(-delta)
    f = f - np.where(rows, np.log(small), 0.0)
    g = g - np.where(rows, 1.0 / np.expm1(delta), 0.0)[:, None] * g_delta
    curve = np.where(rows, np.exp(-delta) / small**2, 0.0)
    H = H + curve[:, None, None] * np.einsum("ni,nj->nij", g_delta, g_delta)
    for k in range(len(thetas)):
        mine = rows & (cause == k)
        if not mine.any():
            continue
        own = np.where(mine, deltas[k], 1.0)
        f = f - np.where(mine, np.log(own) - np.log(delta), 0.0)
        g = g - np.where(mine, 1.0, 0.0)[:, None] * (
            g_deltas[k] / own[:, None] - g_delta / delta[:, None]
        )
    return f, g, H
