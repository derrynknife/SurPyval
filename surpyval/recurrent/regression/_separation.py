"""Whether a proportional intensity model has a maximum, told before the
search and with a proof.

With events at exact times the log-likelihood is, over the stretches of time
watched with their covariates ``Z``, a sum of ``log lambda(t) + gamma'Z``
over the events less the integral of ``lambda(t) exp(gamma'Z)``. Where the
log of the baseline intensity is a straight line ``a + b v`` in ``v``, the
log of time (``CrowAMSAA``, ``Duane``) or time itself (``CoxLewis``), it is
concave in ``(a, b, gamma)``: there is one peak, or a *direction* ``(da, db,
dgamma)`` along which it never falls. That is one along which

- ``da + db v + dgamma'Z`` is 0 at every event,
- and not above 0 anywhere watched: at the end of every stretch, and for a
  ``db`` below 0 (which a power law cannot have) at its start.

The likelihood then only rises, from any parameters, if it moves at all. So
each event is a unit that failed at a known age, and the end of each stretch
one still running, in the proof that the life regressions use
(:mod:`surpyval.utils.no_maximum_proof`): a linear programme, whose answer is
worked out again in exact arithmetic. With covariates that change, every
stretch of one value has its own end and start. A constant rate has no
``db``.

For any other baseline with a free scale the directions with ``db = 0`` prove
the same: they change the likelihood through the covariates' factor alone,
to 0 over time with no event.

**Late starts.** A power law's ``b`` stops at 0. If something was watched from
time 0 the likelihood is 0 there. If nothing was, it is that of the rate ``c
exp(gamma'Z) / t``, and without a direction there is a maximum exactly where
the likelihood rises from the best such rate (:func:`_rises_from_reciprocal`).

**Counts over intervals.** The log of the number expected in an interval
moves by as much as ``da + dgamma'Z`` along a direction with ``db = 0``, as
the log of the rate does at an event of known time, so those directions prove
the same. The others do not, and are not looked for. Right-truncated data are
not judged.

**With a frailty.** The items of a cluster share a factor ``u`` of their
intensities, and the cluster's likelihood is the product of its events'
intensities times ``E[u**D exp(-u A)]``, for ``D`` events and a cumulative
intensity ``A``. A direction above leaves the first as it is and lowers ``A``,
in some cluster to less than it was, and the mean of ``u**D exp(-u A)`` rises
as ``A`` falls, whatever the law of ``u``. So each direction proves the same
for a fit with a frailty, whatever its variance. What is said of late starts is
not said by a direction, and is not used there.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.univariate.regression._no_maximum import (
    PENALISE_IT,
    refusal_wanted,
)
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import Model, raising_direction, rows_of

#: The slope of the log-likelihood in ``b`` at the rate ``c / t``, per event
#: and in the logs' own spread, that is a tie: the rounding of the logs. (A
#: maximum so near the edge has a ``b`` of that order.)
_TIE = 1e-13


class Watched(NamedTuple):
    """The time watched, in stretches of one value of the covariates, and
    the events."""

    start: npt.NDArray
    end: npt.NDArray
    Z: npt.NDArray
    events: npt.NDArray
    Z_events: npt.NDArray
    #: Whether the time of every event is known (one of a count has that
    #: of the end of its interval in ``events``).
    exact: bool = True


def watched_of(data: Any) -> Watched | None:
    """The :class:`Watched` of the recurrent ``data`` with covariates;
    ``None`` where an item is in the data because it failed (right
    truncation)."""
    s = data.split_for_nhpp_likelihood()
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None
    Z = np.asarray(data.Z, dtype=float)
    left, inside = np.asarray(s["n_left"]) > 0, np.asarray(s["n_i"]) > 0
    parts = [
        (s["x_o_prev"], s["x_o"], s["mask_o"]),
        (s["x_right_prev"], s["x_right"], s["mask_right"]),
        (s["x_left_prev"], s["x_left"], s["mask_left"]),
        (s["x_i_l"], s["x_i_r"], s["mask_i"]),
    ]
    return _watched(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.vstack([Z[p[2]] for p in parts]),
        np.concatenate([s["x_o"], s["x_left"][left], s["x_i_r"][inside]]),
        np.vstack(
            [Z[s["mask_o"]], Z[s["mask_left"]][left], Z[s["mask_i"]][inside]]
        ),
        not (left.any() or inside.any()),
    )


def watched_of_rows(rows: dict) -> Watched:
    """:func:`watched_of` the start-stop rows of a ``fit_tvc``
    (``handle_recurrent_tvc``)."""
    c = np.asarray(rows["c"])
    counted = (c == 2) & (np.asarray(rows["n"]) > 0)
    Z = np.asarray(rows["Z"], dtype=float)
    failed = (c == 0) | counted
    return _watched(
        rows["xl"],
        rows["xr"],
        Z,
        rows["xr"][failed],
        Z[failed],
        not counted.any(),
    )


def _watched(
    start: Any, end: Any, Z: Any, events: Any, at: Any, exact: bool
) -> Watched:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    some = end > start
    return Watched(
        start[some],
        end[some],
        Z[some],
        np.asarray(events, dtype=float),
        np.asarray(at, dtype=float),
        exact,
    )


def _running_off(
    watched: Watched, constant: bool, line: str | None
) -> tuple[str, npt.NDArray] | None:
    """How the likelihood runs off, and the columns of the covariates that
    move with it: ``"covariates"`` (they alone), or with the baseline's shape,
    or that alone, ``"end"`` (a power law's, which only rises) or ``"shape"``
    (either way); ``None`` where no direction is proven."""
    start, end, Z, events, Z_events, exact = watched

    def moved(
        ages: npt.NDArray, columns: npt.NDArray, spread: bool = False
    ) -> npt.NDArray | None:
        # The events' rows come first; the others are still running
        until = np.where(np.arange(ages.size) < events.size, ages, np.inf)
        found = raising_direction(
            Model(constant, spread), rows_of(ages, until, columns), spread
        )
        return None if found is None else np.flatnonzero(found)

    columns = np.vstack([Z_events, Z])
    # (at one age, whatever it is: no direction here depends on it)
    found = moved(np.ones(len(columns)), columns)
    if found is not None:
        return "covariates", found
    if not exact:
        return None
    if line == "log time":
        found = moved(np.concatenate([events, end]), columns, spread=True)
        return None if found is None else ("end", found)
    if line == "time":
        # (time as one more covariate: its coefficient has either sign)
        columns = np.column_stack(
            [
                np.concatenate([events, end, start]),
                np.vstack([Z_events, Z, Z]),
            ]
        )
        found = moved(np.ones(len(columns)), columns)
        return None if found is None else ("shape", found[found > 0] - 1)
    return None


def _rises_from_reciprocal(watched: Watched) -> bool:
    """Whether the log-likelihood of a power law rises with ``b`` from the
    best rate ``c exp(gamma'Z) / t``, for data with no direction, nothing of
    them watched from time 0. That rate is constant in the log of time, so
    it is a Poisson regression of the events on the logs' spans; ``True``
    too where that is not solved well enough to tell."""
    start, end, Z, events, Z_events, _ = watched
    last = end.max()
    w, y = np.log(start / last), np.log(end / last)
    v = np.log(events / last)
    middle, spread = Z.mean(axis=0), Z.std(axis=0)
    varies = spread > 0
    X = np.column_stack(
        [np.ones(len(Z)), (Z - middle)[:, varies] / spread[varies]]
    )
    at = np.column_stack(
        [np.ones(len(v)), (Z_events - middle)[:, varies] / spread[varies]]
    )
    span, square = y - w, 0.5 * (y - w) * (y + w)
    # (a full set of columns: a combination of the others changes nothing)
    _, held, V = finite_svd(X, full_matrices=False)
    basis = V[held > 1e-10 * held[0]].T
    X, at = X @ basis, at @ basis
    theta = finite_lstsq(
        X, np.full(len(X), np.log(v.size / span.sum())), rcond=None
    )[0]
    seen = at.sum(axis=0)
    for _ in range(200):
        rate = np.exp(X @ theta) * span
        score = seen - X.T @ rate
        information = (X.T * rate) @ X
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return True
        # (a rate that jumps more than e**2 is stepped towards)
        theta = theta + step / max(1.0, 0.5 * float(np.max(np.abs(X @ step))))
        if np.max(np.abs(X @ step)) < 1e-13:
            break
    rate = np.exp(X @ theta)
    slope = float(v.sum() - rate @ square)
    # How far off the best rate can still be, and what it is worth
    score = seen - X.T @ (rate * span)
    off = finite_lstsq((X.T * (rate * span)) @ X, score, rcond=None)[0]
    error = 10.0 * abs(float((X.T @ (rate * square)) @ off))
    return slope + error > _TIE * v.size * -float(w.min())


def no_maximum(
    dist: Any,
    watched: Watched | None,
    free: npt.NDArray,
    names: list[str],
    varying: bool = False,
    frailty: bool = False,
    penalised: bool = False,
) -> str | None:
    """Why a proportional intensity model of the baseline ``dist`` (``None``
    for a constant rate) has no maximum on ``watched``, and what to do;
    ``None`` where that is not proven. ``names`` are the covariates', and
    ``free`` the columns whose coefficients are estimated; ``varying``
    covariates (``fit_tvc``) have no penalised or Bayesian fit, nor has one
    with a ``frailty``. A fit with a penalty (``penalised``) that leaves the
    ``free`` columns alone needs one on them."""
    varying = varying or frailty
    if watched is None or not (watched.events.size and watched.end.size):
        return None
    watched = watched._replace(
        Z=watched.Z[:, free], Z_events=watched.Z_events[:, free]
    )
    line = getattr(dist, "_log_intensity_line", None)
    constant = dist is None or bool(getattr(dist, "has_scale", False))
    found = _running_off(watched, constant, line)
    shape = getattr(dist, "_shape_parameter", "")
    if found is None:
        late = watched.exact and np.all(watched.start > 0)
        if frailty or line != "log time" or not late:
            return None
        if _rises_from_reciprocal(watched):
            return None
        why = (
            f"the likelihood keeps rising as {shape} falls to 0 (nothing was "
            "watched from time 0, and with the covariates allowed for the "
            "events come sooner after the start than any power law puts them)"
        )
        fix = (
            "Use a CoxLewis baseline, whose rate can fall faster, or give "
            "each item's record from time 0 if there is one"
        )
        return _said(why, fix, varying)
    way, moved = found
    listed = ", ".join(repr(names[free[j]]) for j in moved)
    one = len(moved) == 1
    coefficients = f"the coefficient{'' if one else 's'} of {listed}"
    if way == "covariates":
        why = (
            f"the likelihood keeps rising as {coefficients} "
            f"run{'s' if one else ''} off (a covariate separates the events "
            "from time watched without one, as a group of items with no "
            "event does)"
        )
        fix = (
            "Merge the group with another, or leave the covariate out"
            if varying
            else "Merge the group with another, leave the covariate out, or "
            "fit ProportionalIntensityHPP with a penalty (penalizer=0.1, "
            "say)"
        )
        if penalised:
            return _said(why, PENALISE_IT.rstrip("."), True)
        return _said(why, fix, varying, [names[free[j]] for j in moved])
    also = f", and {coefficients} with it" if len(moved) else ""
    end = "the very end" if way == "end" else "one end"
    why = (
        f"the likelihood keeps rising as {shape} runs off{also} (every "
        f"event is at {end} of what was watched with its covariates)"
    )
    fix = (
        "Fit ProportionalIntensityHPP (a constant baseline), watch for "
        "longer, or leave the covariate out"
    )
    return _said(why, fix, varying)


def _said(
    why: str, fix: str, varying: bool, held: list[str] | None = None
) -> str:
    """The refusal, for the reason ``why``, with what to do: a prior is the
    last of it, on the coefficients ``held`` that run off (the default one
    is too wide to place them well) or on every parameter."""
    if held:
        given = ", ".join(
            f"{name!r}: surpyval.prior.between(-2, 2)" for name in held
        )
        prior = (
            f"; or say with fit_bayes how large "
            f"{'it' if len(held) == 1 else 'they'} can be (priors={{{given}}},"
            " say)"
        )
    else:
        prior = "; or give the parameters priors, with fit_bayes"
    return (
        f"The proportional intensity fit has no maximum: {why}. {fix}"
        f"{'' if varying else prior}."
    )


def refuse_or_flag(why: str | None) -> bool:
    """Refuse a fit that has no maximum, for the reason ``why``
    (:func:`no_maximum`), or where the caller counts such fits (a bootstrap)
    or does not need the maximum (a Bayesian fit) say that it is one."""
    if why is None:
        return False
    if refusal_wanted() and not run_offs_are_kept():
        raise NoFiniteMaximumError(why)
    return True


def coefficient_names(model: Any, count: int) -> list[str]:
    """The names of the covariates of ``model``, as its printout has
    them."""
    given = getattr(model, "feature_names", None)
    return list(given) if given else [f"coef_{j}" for j in range(count)]
