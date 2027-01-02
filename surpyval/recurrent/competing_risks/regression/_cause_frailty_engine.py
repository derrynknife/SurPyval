"""
The likelihood of :class:`CauseSpecificFrailty` and its search: Poisson
processes of several event types on each item, whose intensities one gamma
frailty of the item multiplies.

Given its frailty ``u`` an item's events of type ``k`` have intensity ``u
lambda_k(t)``. With ``N`` events of any type at times ``t_j`` of types
``k_j``, and ``A`` the sum over the types of their cumulative intensities
over the item's observation at ``u = 1``, its likelihood is ``prod_j
lambda_{k_j}(t_j)`` times ``E[u^N exp(-u A)]``, which for the gamma frailty
of mean 1 and variance ``theta`` is the closed form of
:mod:`surpyval.recurrent.shared_frailty`: the frailty sees only the item's
count of events and its cumulative intensity, whatever their types.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.tracer import getval

import surpyval.utils.boxed_numpy as anp
from surpyval.recurrent._baseline_slopes import baseline_slopes
from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent._frailty_proof import prove_causes
from surpyval.recurrent.joint_frailty import minimise
from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.recurrent.regression.nhpp_proportional_intensity import (
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.shared_frailty import THETA_ZERO
from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.univariate.regression._fit_skeleton import (
    judge_search,
    say_verdict,
)
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    no_maximum_refusal,
)
from surpyval.utils.no_maximum_proof import Model, raising_direction, rows_of
from surpyval.utils.recurrent_utils import handle_xicn, validate_nhpp_data
from surpyval.utils.warnings import ignoring_warnings

from ..parametric.cause_specific_nhpp import CauseSpecificNHPP, cause_rows

#: At or below this an estimated ``theta`` is taken to be 0.
_THETA_SMALL = 1e-6


def _log_gamma_moment(N: npt.NDArray, A: Any, theta: Any) -> Any:
    """The sum over the items of ``log E[u^N e^{-uA}]`` less the terms
    ``log(1 + k theta)``, which do not depend on ``A``."""
    tail = anp.log1p(theta * A)
    return -anp.sum(N * tail) - anp.sum(tail) / theta


class CauseHistories:
    """The histories as the likelihood reads them: each item's window of
    observation, covariates and number of events of any type, and each
    type's event times. (An item has one window: observation with gaps is
    refused with event types, by ``handle_xicn``.)"""

    def __init__(self, data: Any) -> None:
        rows = np.asarray(data.i, dtype=object).tolist()
        self.items = np.asarray(list(data.ids), dtype=object).tolist()
        position = {item: k for k, item in enumerate(self.items)}
        first, _ = data.item_rows()
        entry, end = data.item_observation_windows()
        self.start = np.asarray(entry, dtype=float)
        self.end = np.asarray(end, dtype=float)
        Z = getattr(data, "Z", None)
        Z = (
            np.zeros((len(rows), 0))
            if Z is None
            else np.asarray(Z, dtype=float).reshape(len(rows), -1)
        )
        self.Z = Z[first]
        self.event_types = list(data.event_types)
        failed = np.asarray(data.c) == 0
        x = np.asarray(data.x, dtype=float)
        masks = [failed & label_mask(data.e, k) for k in self.event_types]
        self.times = [x[m] for m in masks]
        self.event_Z = [Z[m] for m in masks]
        of_row = np.array([position[k] for k in rows], dtype=int)
        self.N = np.bincount(of_row[failed], minlength=len(self.items)).astype(
            float
        )
        #: Every k of sum_{k < N} log(1 + k theta), over the items.
        self.steps = np.concatenate(
            [np.arange(n) for n in self.N.astype(int)] + [np.zeros(0)]
        ).astype(float)


class CauseFrailtyLikelihood:
    """The negative log marginal likelihood of the natural parameters
    ``[*baseline_1, *coefficients_1, *baseline_2, ..., theta]``: autograd's
    of an autograd array, a float's of a plain one. A class rather than a
    closure, so that a fitted model pickles."""

    def __init__(
        self, histories: CauseHistories, dists: list, scale: Any = 1.0
    ) -> None:
        self.h = histories
        self.dists = list(dists)
        p = histories.Z.shape[1]
        self.Z = histories.Z / scale
        self.event_Z = [Z / scale for Z in histories.event_Z]
        #: Where each type's baseline and coefficients are.
        self.parts, at = [], 0
        for dist in self.dists:
            k = len(dist.parameter_names)
            self.parts.append((slice(at, at + k), slice(at + k, at + k + p)))
            at += k + p
        self.size = at + 1
        # At the edge of its support (age 0 of a power law) a cumulative
        # intensity is 0, and its derivatives are not taken. (An item
        # with no entry given is observed from there, or from 0.)
        self.ends = []
        for dist in self.dists:
            lower = float(getattr(dist, "support", (-np.inf, np.inf))[0])
            edge = lower if np.isfinite(lower) else 0.0
            start = np.where(np.isfinite(self.h.start), self.h.start, edge)
            pair = []
            for t in (self.h.end, start):
                inside = t != edge
                pair.append((np.where(inside, t, edge + 1.0), 1.0 * inside))
            self.ends.append(pair)

    def exposures(self, params: Any) -> list:
        """Each type's cumulative intensity over each item's window, at
        frailty 1."""
        out = []
        for dist, (base, coef), (end, start) in zip(
            self.dists, self.parts, self.ends
        ):
            b = [params[j] for j in range(base.start, base.stop)]
            value = end[1] * dist.cif(end[0], *b) - start[1] * dist.cif(
                start[0], *b
            )
            if self.Z.shape[1]:
                value = value * anp.exp(anp.dot(self.Z, params[coef]))
            out.append(value)
        return out

    def item_exposure(self, params: Any) -> Any:
        """Each item's cumulative intensity over the types, at frailty
        1."""
        parts = self.exposures(params)
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    def __call__(self, params: Any) -> Any:
        ll: Any = 0.0
        for dist, (base, coef), times, Z in zip(
            self.dists, self.parts, self.h.times, self.event_Z
        ):
            b = [params[j] for j in range(base.start, base.stop)]
            ll = ll + anp.sum(dist.log_iif(times, *b))
            if Z.shape[1]:
                ll = ll + anp.sum(anp.dot(Z, params[coef]))
        A = self.item_exposure(params)
        theta = params[self.size - 1]
        if not float(getval(theta)) >= THETA_ZERO:
            return -(ll - anp.sum(A) + 0.0 * theta)
        return -(
            ll
            + anp.sum(anp.log1p(theta * self.h.steps))
            + _log_gamma_moment(self.h.N, A, theta)
        )

    def value(self, params: Any) -> float:
        """The value as a float, ``nan`` or ``inf`` outside its range."""
        with np.errstate(all="ignore"):
            return float(self(np.asarray(params, dtype=float)))

    def gradient(self, params: Any) -> npt.NDArray:
        """The slope at a plain array. In an item's cumulative intensity
        ``A`` the negative log-likelihood has the slope ``(1 + N theta) / (1
        + theta A)``, the frailty's mean given the item's events, and all but
        ``theta`` goes through that."""
        at = np.asarray(params, dtype=float)
        out = np.zeros(self.size)
        with np.errstate(all="ignore"), ignoring_warnings():
            values = self.exposures(at)
            A, theta, N = sum(values), at[-1], self.h.N
            if theta >= THETA_ZERO:
                frailty = (1.0 + N * theta) / (1.0 + theta * A)
                share = A / (1.0 + theta * A)
                out[-1] = -(
                    np.sum(self.h.steps / (1.0 + theta * self.h.steps))
                    - N @ share
                    - np.sum(share) / theta
                    + np.sum(np.log1p(theta * A)) / theta**2
                )
            else:
                frailty = np.ones(N.size)
            for dist, (base, coef), (end, start), value, times, Z in zip(
                self.dists,
                self.parts,
                self.ends,
                values,
                self.h.times,
                self.event_Z,
            ):
                weight = frailty
                if Z.shape[1]:
                    weight = weight * np.exp(self.Z @ at[coef])
                    out[coef] = self.Z.T @ (frailty * value) - Z.sum(axis=0)
                out[base] = -baseline_slopes(
                    dist,
                    at[base],
                    times,
                    np.concatenate([end[0], start[0]]),
                    np.concatenate([weight * end[1], -weight * start[1]]),
                )
        return out


class Search:
    """The negative log-likelihood on the search scale: the baselines'
    parameters unconstrained and in their own units, the coefficients of
    the covariates in units of their spread (an aliased one left out, at
    0), and the log of ``theta`` last (left out where it is held at 0)."""

    def __init__(
        self,
        lik: CauseFrailtyLikelihood,
        units: npt.NDArray,
        kept: npt.NDArray,
        no_frailty: bool,
    ) -> None:
        self.lik, self.units = lik, units
        self.no_frailty = no_frailty
        bounds: list = []
        free: list[int] = []
        #: (position in the search, column of Z) of each coefficient
        self.coefs: list[tuple[int, int]] = []
        for dist, (base, coef) in zip(lik.dists, lik.parts):
            bounds += [*dist.bounds, *[(None, None)] * lik.Z.shape[1]]
            free += range(base.start, base.stop)
            for j in kept.tolist():
                self.coefs.append((len(free), j))
                free.append(coef.start + j)
        self.free = np.array(free, dtype=int)
        self.to_natural, self.to_search = unconstraining_maps(bounds)

    def natural(self, u: Any) -> Any:
        """The likelihood's parameters at the search's ``u``."""
        parts: list = [0.0 * u[0]] * (self.lik.size - 1)
        for at, j in enumerate(self.free.tolist()):
            parts[j] = u[at] * self.units[j]
        base = self.to_natural(anp.array(parts))
        theta = 0.0 * u[0] if self.no_frailty else anp.exp(u[self.free.size])
        return anp.concatenate([base, anp.array([theta])])

    def search(self, natural: npt.NDArray) -> npt.NDArray:
        """The search's vector at the likelihood's parameters."""
        nat = np.asarray(natural, dtype=float)
        u = (self.to_search(nat[:-1]) / self.units)[self.free]
        return u if self.no_frailty else np.r_[u, np.log(nat[-1])]

    def __call__(self, u: Any) -> Any:
        with np.errstate(all="ignore"):
            return self.lik(self.natural(u))


def _running_off(
    h: CauseHistories, k: int, line: str | None, kept: npt.NDArray
) -> tuple[bool, npt.NDArray] | None:
    """A proven direction for :func:`refuse_run_off`, or ``None``: whether
    the baseline's shape moves along it, and which of the covariates
    ``kept`` do. ``line`` is what the log of the baseline intensity is a
    straight line in, ``"log time"`` or ``"time"`` (``None`` for a constant
    one)."""
    # (an item with no entry given is watched from 0)
    start = np.where(np.isfinite(h.start), h.start, 0.0)
    some = h.end > start
    start, end, Z = start[some], h.end[some], h.Z[some][:, kept]
    events, columns = h.times[k], np.vstack([h.event_Z[k][:, kept], Z])

    def moved(
        ages: npt.NDArray, columns: npt.NDArray, spread: bool = False
    ) -> npt.NDArray | None:
        # The events' rows come first, each as a failure at its age; the
        # others are items still watched at theirs
        until = np.where(np.arange(ages.size) < events.size, ages, np.inf)
        found = raising_direction(
            Model(True, spread), rows_of(ages, until, columns), spread
        )
        return None if found is None else np.flatnonzero(found)

    found = moved(np.ones(len(columns)), columns)
    if found is not None:
        return False, found
    if line == "log time":
        # (a power law's shape only rises)
        found = moved(np.concatenate([events, end]), columns, spread=True)
        return None if found is None else (True, found)
    if line == "time":
        # Time as one more covariate, whose coefficient has either sign:
        # an item is then looked at where its watch starts too
        columns = np.column_stack(
            [np.concatenate([events, end, start]), np.vstack([columns, Z])]
        )
        found = moved(np.ones(len(columns)), columns)
        return None if found is None else (True, found[found > 0] - 1)
    return None


def refuse_run_off(
    h: CauseHistories, k: int, dist: Any, kept: npt.NDArray, names: list
) -> None:
    """Refuse histories proven to have no maximum because of the events of
    the ``k``-th type.

    That type's log intensity can take a direction that leaves it as it is
    at each of its events and lowers it, or leaves it, everywhere an item
    was watched (``regression._separation``: a group of items without an
    event of the type, or every event at the end of what was watched).
    Along it the items' cumulative intensities fall. An item's likelihood,
    the mean of ``u**N exp(-u A)`` over its frailty, rises as ``A`` falls,
    whatever ``theta`` and the other types' parameters are. So none are
    the best."""
    if not refusal_wanted() or run_offs_are_kept():
        return
    line = getattr(dist, "_log_intensity_line", None)
    found = _running_off(h, k, line, kept)
    if found is None:
        return
    with_shape, moved = found
    cause = h.event_types[k]
    listed = ", ".join(repr(names[kept[j]]) for j in moved)
    coefficients = f"the coefficient{'' if len(moved) == 1 else 's'} of "
    if not with_shape:
        why = (
            f"it keeps rising as {coefficients}{listed} for {cause!r} "
            f"run{'s' if len(moved) == 1 else ''} off (a covariate separates "
            f"the items that had an event of type {cause!r} from those that "
            "had none, as a group of items with none does)"
        )
        advice = (
            "Merge the group with another, leave the covariate out, or give "
            "that event type and a similar one the same label"
        )
    else:
        shape = getattr(dist, "_shape_parameter", "the baseline's shape")
        also = f", and {coefficients}{listed} with it" if len(moved) else ""
        why = (
            f"it keeps rising as {shape} of {cause!r} runs off{also} (every "
            f"{cause!r} event is at one end of what was watched with its "
            "covariates)"
        )
        advice = (
            "Watch for longer, or give that event type a constant baseline "
            f"(baseline={{{cause!r}: HPP, ...}})"
        )
    raise NoFiniteMaximumError(
        no_maximum_refusal("CauseSpecificFrailty", why, advice)
    )


def baseline_starts(
    data: Any, h: CauseHistories, dists: list, kept: npt.NDArray, names: list
) -> list:
    """Each type's baseline fitted alone to its own events, without
    covariates or frailty; data a type's baseline cannot be fitted to are
    refused, naming the type."""
    windows = {k: CauseSpecificNHPP._item_window(data, k) for k in data.ids}
    out = []
    for k, (cause, dist) in enumerate(zip(h.event_types, dists)):
        x, i, c, tl = cause_rows(data, cause, windows)
        with ignoring_warnings():
            own = handle_xicn(x, i, c, tl=tl)
        try:
            validate_nhpp_data(own, dist)
        except ValueError as err:
            raise ValueError(f"Events of type {cause!r}: {err}") from err
        refuse_run_off(h, k, dist, kept, names)
        with ignoring_warnings():
            out.append(
                np.asarray(
                    ProportionalIntensityNHPP._baseline_start(own, dist),
                    dtype=float,
                )
            )
    return out


def maximise(
    data: Any,
    histories: CauseHistories,
    dists: list,
    kept: npt.NDArray,
    init: npt.NDArray | None,
    names: list,
) -> dict:
    """The maximum of the marginal likelihood: the parameters (an aliased
    coefficient ``nan``), whether ``theta`` is at its boundary 0, the
    log-likelihood of the model without frailty, and what the search
    reached. ``names`` are the covariates'."""
    p = histories.Z.shape[1]
    # Each coefficient searched in its covariate's own scale
    sd = histories.Z.std(axis=0) if p else np.ones(0)
    sd = np.where(sd > 0, sd, 1.0)
    lik = CauseFrailtyLikelihood(histories, dists, sd)
    n_obs = float(histories.N.sum())
    starts = baseline_starts(data, histories, dists, kept, names)
    first = np.zeros(lik.size)
    units = np.ones(lik.size - 1)
    to_sd = np.ones(lik.size)
    for dist, (base, coef), start in zip(dists, lik.parts, starts):
        first[base] = start
        if hasattr(dist, "_search_units"):
            units[base] = np.asarray(dist._search_units(data), dtype=float)
        to_sd[coef] = sd

    null = Search(lik, units, kept, no_frailty=True)
    u0 = null.search(first)
    res0 = minimise(null, u0)
    if not np.isfinite(res0.fun) or res0.fun >= 1e300:
        raise ValueError(
            "The likelihood of the model without frailty could not be "
            "evaluated on these data, so the frailty fit has no start; "
            "check the data (CauseSpecificProportionalIntensity, the model "
            "without the frailty, says what is wrong with them)."
        )
    at_null = np.asarray(null.natural(res0.x), dtype=float)

    # A start for theta from the items' counts about their means
    A = np.asarray(lik.item_exposure(at_null), dtype=float)
    spread = float(np.sum((histories.N - A) ** 2 - histories.N))
    moment = float(np.clip(spread / max(np.sum(A**2), 1e-300), 0.02, 5.0))
    tried = [np.r_[at_null[:-1], moment]]
    if abs(np.log(moment / 0.5)) >= np.log(2.0):
        tried.append(np.r_[at_null[:-1], 0.5])
    if init is not None:
        tried.insert(0, np.asarray(init, dtype=float) * to_sd)
    search = Search(lik, units, kept, no_frailty=False)
    best, begun = None, None
    for natural in tried:
        with np.errstate(all="ignore"):
            u = search.search(natural)
        if not np.all(np.isfinite(u)):
            continue
        res = minimise(search, u)
        if best is None or (np.isfinite(res.fun) and res.fun < best.fun):
            best, begun = res, u
    theta = 0.0
    if best is not None and np.isfinite(best.fun):
        theta = float(np.exp(best.x[-1]))
    # (a proof moves the fit as that of a shared frailty does: ``_settled``)
    own = None
    for _ in range(3):
        zero = (
            best is None
            or not best.fun < res0.fun - 1e-8
            or not theta > _THETA_SMALL
        )
        chosen, res = (null, res0) if zero else (search, best)
        origin = u0 if zero else begun
        verdict = judge_search(chosen, res, chosen.coefs, origin, n_obs)
        found = np.asarray(chosen.natural(verdict.res.x), dtype=float)
        gap = None
        if verdict.no_maximum or not np.isfinite(verdict.res.fun):
            break
        if verdict.maximum in PASSED_CHECKS and estimates_only_active():
            break
        told = prove_causes(lik, kept, found, in_fit=True)
        gap, better = told.gap, told.better
        if own is not None and gap is not None:
            own = None
        if better is None or not better[1] > 0:
            break
        if own is None and not told.exists:
            own = verdict, found, zero
        # A better fit turned up on the way: the search goes on from there
        with np.errstate(all="ignore"):
            onward = search.search(better[0])
            res = minimise(search, onward)
        if not res.fun < verdict.res.fun - PROVEN_WITHIN:
            break
        best, begun, theta = res, onward, float(np.exp(res.x[-1]))
    if own is not None:
        verdict, found, zero = own
        gap = None
    at = found / to_sd
    lost = np.setdiff1d(np.arange(p), kept)
    for _, coef in lik.parts:
        at[coef.start + lost] = np.nan
    if gap is None:
        say_verdict(verdict, "The fit of the event types and their frailty")
    return {
        "params": at,
        "theta_zero": bool(zero),
        "ll_null": -float(null(res0.x)),
        "maximum": verdict.maximum if gap is None else "verified",
        "maximum_gap": gap,
    }
