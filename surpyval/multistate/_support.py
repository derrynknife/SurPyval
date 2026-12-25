r"""Where an additive hazards transition of a multi-state model may not be
below 0, and what is said where it is.

An additive hazard :math:`h_0(t) + \beta' Z` can be below 0. As in a single
additive hazards model (``univariate.regression.additive_hazards``) the fit
keeps it from that where a unit was seen: at every inspection each hazard
out of the state that it was in, and at the end of a move's interval that of
the move made. Where a unit's own window opens or closes (its entry, the
start of the clock, a right truncation) nothing was seen, and only the
cumulative hazard is kept from below 0: that of all the ways out of the state
together, or of each where its likelihood is one of its own. In between, a
hazard can be negative and the chance of staying above 1, and each interval's
own chance is above 0 and at most 1.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from surpyval.multistate._interval import IntervalLikelihood

#: The times in each spell that its hazards are looked at, for the warning
_LOOKED = 65


def is_additive(model: Any) -> bool:
    """Whether the covariates add to ``model``'s hazard."""
    additive = getattr(model, "_is_additive", None)
    return bool(callable(additive) and additive())


def signed_hazard(
    model: Any, t: npt.NDArray, Z: npt.NDArray, rate: bool
) -> npt.NDArray:
    """The cumulative hazard of a regression model (its hazard with
    ``rate``) at the times ``t`` and the rows ``Z``: an additive one as it
    is, below 0 too, where its own functions are ``nan``."""
    if not is_additive(model):
        return np.asarray((model.hf if rate else model.Hf)(t, Z), dtype=float)
    f = model.model.hf if rate else model.model.Hf
    out = np.ravel(np.asarray(model._eval(f, t, Z, 0.0, raw=True), float))
    if np.any(out < 0):
        # (covariates at the centre of the fit, but for the rounding)
        rounded = model._rounded_below_0(t, model._centred(Z))
        out = np.where(rounded & (out < 0), 0.0, out)
    return out


class Seen:
    """The times at which each unit of an :class:`IntervalLikelihood` was
    seen in a state, or its window opens or closes, on the clock of its
    hazards. (On the reset clock none for a spell whose entry is known only
    to lie between two times.)"""

    def __init__(self, lik: IntervalLikelihood) -> None:
        self.lik = lik
        forward = lik.clock == "forward"
        taken = lik.rows.copy()
        for chain in lik.chains:
            taken[chain] = True
        known = lik.prev < 0
        entry = np.where(lik.start, -np.inf, lik.entry)
        entry = np.where(known, entry, -np.inf)
        since = np.zeros(entry.size)
        if not forward:
            # (a time in the state)
            since = np.where(lik.start, 0.0, lik.entry)
            taken &= known
        k = np.flatnonzero(taken)
        interval = lik.width[k] > 0
        # For each time: the state, the spell whose covariates it takes, the
        # time before which its unit's window is not open, whether it is
        # past its close, and the one move asked about (-1: every one)
        every = np.full(k.size, -1)
        opens = np.where(known[k], entry[k], -np.inf)
        parts = [
            # (seen in the state: at the start of an interval, or its exit)
            (k, lik.g[k], lik.xl[k] - since[k], opens, k, every, False),
            # (at an interval's end, seen to have made the move)
            *self._ends(lik, k[interval], since),
        ]
        entered = k[np.isfinite(opens) & forward]
        if entered.size:
            at = lik.entry[entered]
            parts.append((entered, lik.g[entered], at, at, entered, -1, True))
        if forward:
            # (and in the state that it moved into)
            moved = k[interval]
            moved = moved[np.isin(lik.h[moved], lik.frm)]
            row = np.where(lik.succ[moved] >= 0, lik.succ[moved], moved)
            closed = lik.xr[moved] >= lik.closes[moved]
            parts.append(
                (moved, lik.h[moved], lik.xr[moved], -np.inf, row, -1, closed)
            )
        columns = [
            np.concatenate([np.broadcast_to(p[j], p[0].shape) for p in parts])
            for j in range(1, 7)
        ]
        self.state, self.time, self.opens, self.row = columns[:4]
        self.move, self.closed = columns[4:]

    @staticmethod
    def _ends(lik: IntervalLikelihood, k: npt.NDArray, since: Any) -> list:
        """The ends of the intervals of the spells ``k``."""
        time = lik.xr[k] - since[k]
        closed = lik.xr[k] >= lik.closes[k]
        return [(k, lik.g[k], time, -np.inf, k, lik.h[k], closed)]

    def values(self, models: list, share: bool = False) -> npt.NDArray:
        """The hazards that may not be below 0 where a unit was seen, and
        the cumulative hazards out of the states, or with ``share`` what the
        covariates leave of the baselines' own there."""
        lik = self.lik
        apart = lik.apart()
        out = []
        for state in np.unique(self.state):
            ways = np.flatnonzero(lik.frm == state)
            if not any(is_additive(models[h]) for h in ways):
                continue
            at = np.flatnonzero(self.state == state)
            time, row = self.time[at], self.row[at]
            total = np.zeros(at.size)
            of_base = np.zeros(at.size)
            for h in ways:
                own = np.ravel(lik.hazard(models[h], time, row, False))
                base = own
                if share:
                    base = _of_the_baseline(models[h], time, own, False)
                total, of_base = total + own, of_base + base
                if not is_additive(models[h]):
                    continue
                if apart[h]:
                    # (a likelihood of its own, of one way out)
                    out.append(_part(own, base) if share else own)
                seen = (self.move[at] == -1) | (self.move[at] == lik.to[h])
                seen &= ~self.closed[at]
                seen &= time > np.maximum(self.opens[at], lik.lows[h])
                rate = np.ravel(
                    lik.hazard(models[h], time[seen], row[seen], True)
                )
                if share:
                    base = _of_the_baseline(models[h], time[seen], rate, True)
                    rate = _part(rate, base)
                out.append(rate)
            if not apart[ways].all():
                out.append(_part(total, of_base) if share else total)
        return np.concatenate(out) if out else np.zeros(0)


def _part(value: npt.NDArray, base: npt.NDArray) -> npt.NDArray:
    """``value / base``; where there is no ``base``, 1 or, below 0, -1."""
    none = np.where(value < 0, -1.0, 1.0)
    return np.where(base > 0, value / np.where(base > 0, base, 1.0), none)


def _of_the_baseline(
    model: Any, t: npt.NDArray, own: npt.NDArray, rate: bool
) -> npt.NDArray:
    """An additive model's baseline hazard (cumulative without ``rate``),
    or ``own``, the hazard of another."""
    if not is_additive(model):
        return own
    f = model.model.hf_dist if rate else model.model.Hf_dist
    low = float(model.distribution.support[0])
    base = model._eval_params()[: model.k_dist]
    inside = t >= low
    at = np.where(inside, t, low + 1.0 if np.isfinite(low) else 0.0)
    values = np.ravel(np.asarray(f(at, *base), dtype=float))
    return np.where(inside, np.broadcast_to(values, t.shape), 0.0)


def defined_start(models: list, neg_ll: Any) -> list:
    """``models``, or where their likelihood is not defined (an additive
    hazard is below 0 where a unit was seen) the nearest ones towards those
    without covariate effects, whose hazards are their baselines', that have
    one."""
    if np.isfinite(neg_ll(models)):
        return models
    additive = [is_additive(m) for m in models]
    if not any(additive):
        return models
    for keep in (*(0.5 ** np.arange(1, 7)), 0.0):
        tried = []
        for m, added in zip(models, additive):
            if added:
                at = np.array(m._estimates(), dtype=float)
                at[m.k_dist :] *= keep
                m = m.with_params(at)
            tried.append(m)
        if np.isfinite(neg_ll(tried)):
            return tried
    return models


def refuse_undefined_fit(models: list, names: list, what: str) -> None:
    """The refusal of a joint fit (named ``what``) that found no parameters
    at which the likelihood is defined, of the transitions ``names``."""
    from surpyval.univariate.regression._prediction import ph_model_named

    message = (
        f"{what} found no parameters at which the likelihood of this data is "
        "defined, so there is no fit to give. "
    )
    added = [(m, n) for m, n in zip(models, names) if is_additive(m)]
    if added:
        named = " and ".join(repr(n) for _, n in added)
        ph = ph_model_named(added[0][0].distribution)
        message += (
            "An additive hazard h_0(t) + beta'Z may not be below 0 where a "
            f"unit was seen. Fit {named} with a proportional hazards model"
            f"{ph}, whose hazard is never below 0, or with an additive one "
            "on another baseline (ExponentialAH)."
        )
    else:
        message += (
            "Use a simpler distribution for a transition whose moves are "
            "few or close together (Exponential)."
        )
    raise ValueError(message)


def warn_on_edge(what: str, models: list, names: list) -> None:
    """The warning of a joint fit (named ``what``) that ends where an
    additive hazard is 0 at a time at which a unit was seen."""
    from surpyval.univariate.regression._prediction import ph_model_named
    from surpyval.utils.warnings import caller_stacklevel

    added = [(m, n) for m, n in zip(models, names) if is_additive(m)]
    named = " and ".join(repr(n) for _, n in added)
    ph = ph_model_named(added[0][0].distribution)
    warnings.warn(
        f"{what} ended on the boundary of the support of the additive "
        f"hazards of {named}: at a time at which a unit was seen the "
        "covariate term cancels the baseline, so the hazard (or the "
        "cumulative hazard) is 0 there. Without that limit the likelihood "
        "would rise further. The maximum is on the boundary, not at a "
        "stationary point, so the standard errors and Wald bounds are "
        "approximate, and the fit may have stopped short of it. A "
        f"proportional hazards model{ph} has no such boundary.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_outside(lik: IntervalLikelihood, models: list, names: list) -> None:
    """The warning of a joint fit whose additive hazards are below 0 inside
    the time that a unit spent in a state, where nothing was seen of it:
    once, naming the transitions."""
    from surpyval.univariate.regression._prediction import ph_model_named
    from surpyval.utils.warnings import caller_stacklevel

    if not any(is_additive(m) for m in models):
        return
    forward = lik.clock == "forward"
    k = np.flatnonzero(lik.rows | (lik.kind == "nodes"))
    entry = np.where(lik.start, 0.0, lik.entry)[k]
    # (from where its move into the state can first have been)
    late = lik.prev[k] >= 0
    entry[late] = lik.xl[lik.prev[k][late]]
    begin, end = entry, lik.xr[k]
    if not forward:
        begin, end = np.zeros(k.size), end - entry
    part = np.linspace(0.0, 1.0, _LOOKED) ** 2
    said: list[int] = []
    until, most, spells = -np.inf, 0.0, np.zeros(k.size, dtype=bool)
    for state in np.unique(lik.g[k]):
        ways = np.flatnonzero(lik.frm == state).tolist()
        at = np.flatnonzero(lik.g[k] == state)
        if not any(is_additive(models[h]) for h in ways):
            continue
        time = begin[at][:, None] + (end - begin)[at][:, None] * part
        row = np.repeat(k[at], _LOOKED)

        def read(h: int, rate: bool) -> npt.NDArray:
            values = lik.hazard(models[h], time.ravel(), row, rate)
            return np.asarray(values, dtype=float).reshape(time.shape)

        with np.errstate(all="ignore"):
            total = np.sum([read(h, False) for h in ways], axis=0)
            # (the first of its times is where the unit's window opens)
            above = total[:, :1] - total
            for h in ways:
                if not is_additive(models[h]):
                    continue
                below = read(h, True)[:, 1:] < 0
                if not below.any():
                    continue
                said.append(h)
                spells[at] |= below.any(axis=1)
                until = max(until, float(np.max(time[:, 1:][below])))
        rises = above > 1e-9
        if rises.any():
            until = max(until, float(np.max(time[rises])))
            most = max(most, float(np.max(above[rises])))
    if not said:
        return
    named = " and ".join(repr(names[h]) for h in said)
    clock = "t" if forward else "the time in the state"
    s = "s" if len(said) > 1 else ""
    warnings.warn(
        f"The additive hazard{s} h_0(t) + beta'Z of the transition{s} {named} "
        f"{'are' if s else 'is'} negative for {int(spells.sum())} of the "
        f"{k.size} spells, between the times at which their units were seen "
        f"(up to {clock} = {until:.4g} at the latest): the model is not a "
        "distribution there for those covariates (the chance of staying in "
        f"the state goes up again, by a factor of {np.exp(most):.4g} at "
        "most). The fit keeps the hazards from below 0 at every time at which "
        "a unit was seen. Predictions where they are negative are not given; "
        "a proportional hazards model"
        f"{ph_model_named(models[said[0]].distribution)} has no such limit.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )
