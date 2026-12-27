"""Misclassified states under each other's names.

Where the readings may be wrong either way about, calling state ``r`` the
state ``o``, and ``o`` the state ``r``, throughout (the moves in and out, the
initial probabilities, and what each is recorded as) gives another model
with the same chance of every reading. It is in the same family where the
moves and the misclassifications that are allowed are the same with the two
names exchanged. The likelihood then has every peak twice, and one of a pair
has both states recorded as the other more often than as themselves. The names
mean that a state is mostly recorded as itself, so the fit is the other of
the pair (:func:`as_named`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def as_named(lik: Any, theta: npt.NDArray) -> npt.NDArray:
    """The search vector ``theta``, or the one with the same likelihood in
    which no two states are each mostly recorded as the other."""
    hidden, layout = lik.hidden, lik.engine.layout
    logit = {pair: k for k, pair in enumerate(hidden.free_pairs)}
    for r, o in logit:
        if r < o and (o, r) in logit:
            eta = theta[layout.P :]
            if eta[logit[r, o]] > 0 and eta[logit[o, r]] > 0:
                other = _exchanged(hidden, layout, theta, r, o)
                if other is None:
                    continue
                was, now = lik.fun(theta), lik.fun(other)
                if abs(now - was) <= 1e-7 * (1.0 + abs(was)):
                    theta = other
    return theta


def _exchanged(
    hidden: Any, layout: Any, theta: npt.NDArray, r: int, o: int
) -> "npt.NDArray | None":
    """``theta`` with the states ``r`` and ``o`` exchanged; ``None`` where
    that is not in the family."""
    name = np.arange(hidden.K)
    name[[r, o]] = o, r
    moves = list(zip(hidden.tm.from_index(), hidden.tm.to_index()))
    place = {(int(a), int(b)): h for h, (a, b) in enumerate(moves)}
    to = [place.get((int(name[a]), int(name[b])), -1) for a, b in moves]
    if -1 in to or np.any(~np.isnan(hidden.held)):
        return None
    out = np.array(theta, dtype=float)
    P, H = layout.P, layout.H
    for where in (np.arange(H), *layout.cov_index, *layout.period_index):
        if np.unique(where).size == H:  # (else one for every move)
            out[np.asarray(where)[to]] = theta[where]
    n_e, eta = hidden.n_e, theta[P:]
    read = {
        s: [b for a, b in hidden.free_pairs if a == s] + [s] for s in (r, o)
    }
    if set(read[r]) != set(read[o]):
        return None
    # A state's readings: those of the other, against its own name in place
    # of the other's
    keys = hidden.free_pairs
    rows = [
        (keys.index((s, k)), [(int(name[s]), k), (int(name[s]), s)])
        for s in (r, o)
        for k in read[s]
        if k != s
    ]
    mix = np.eye(n_e)
    for at, (plus, less) in rows:
        mix[at] = 0.0
        for key, by in ((plus, 1.0), (less, -1.0)):
            if key[0] != key[1]:
                mix[at, keys.index(key)] += by
    found = _mixed(hidden.effects, eta[: hidden.n_emit], n_e, mix)
    if found is None:
        return None
    out[P : P + hidden.n_emit] = found
    free = [int(s) for s in hidden.initial_free]
    if not free:
        given = hidden.initial_given
        return out if given[r] == given[o] else None
    if (r in free) != (o in free):
        return None
    if r not in free:
        return out
    # The initial probabilities' logits, against the first state's
    mix = np.zeros((len(free) - 1, len(free)))
    for j, s in enumerate(free[1:]):
        mix[j, free.index(int(name[s]))] += 1.0
        mix[j, free.index(int(name[free[0]]))] -= 1.0
    found = _mixed(
        hidden.initial_effects,
        eta[hidden.n_emit :],
        hidden.n_pi,
        mix[:, 1:],
    )
    if found is None:
        return None
    out[P + hidden.n_emit :] = found
    return out


def _mixed(
    effects: Any, eta: npt.NDArray, n: int, mix: npt.NDArray
) -> "npt.NDArray | None":
    """The logits ``eta[:n]`` as ``mix @ logits``, and each covariate's
    coefficients on them (the rest of ``eta``) alike; ``None`` where one
    would act on a logit that it is not to act on, or is measured
    otherwise on another."""
    out = np.array(eta, dtype=float)
    out[:n] = mix @ eta[:n]
    for column in np.unique(effects.col):
        here = np.flatnonzero(effects.col == column)
        if np.ptp(effects.mean[here]) or np.ptp(effects.sd[here]):
            return None
        whole = np.zeros(n)
        whole[effects.on[here]] = eta[n + here]
        whole = mix @ whole
        rest = np.setdiff1d(np.arange(n), effects.on[here])
        if np.any(whole[rest] != 0):
            return None
        out[n + here] = whole[effects.on[here]]
    return out
