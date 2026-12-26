"""The likelihoods of the recurrent-event models with a frailty, as
:mod:`surpyval.utils.frailty_proof` reads them: whether a fit is proven to be
the maximum over every variance there is, and whether there is one.

**Nested frailty.** An item's intensity has two gamma factors, its cluster's
``v`` of variance :math:`\\theta_c` and its own of variance
:math:`\\theta_i`. At fixed variances the log-likelihood is concave in the
intensity (an integral over ``log v`` of a function log-concave in both). What
is proven is that there is a maximum, wherever there is one with a rate for
each item and no direction of ``regression._separation``. With ``n`` and ``A``
an item's:

- *Items that differ without end.* Given ``v`` an item adds at most
  :math:`(v A)^{-n} e^{J(n, n, \\theta_i)}`. The powers of ``v`` cancel those
  of the events. So whatever :math:`\\theta_c` the log-likelihood is at most
  that with a rate for each item plus the sum of the ``J``, which falls to
  minus infinity.
- *Clusters that do.* The density of ``log v`` is at most :math:`a^a e^{-a} /
  \\Gamma(a)`, with :math:`a = 1 / \\theta_c`, which falls to 0. A cluster
  with an event has an item with one. The rest of its items are bounded as
  above, and the integral over all of ``log v`` of what is left is
  :math:`\\Gamma(n) A^{-n}` for that item, whatever :math:`\\theta_i`. So the
  log-likelihood is at most that with a rate for each item, plus a number, plus
  the log of that density's height for each cluster with an event.
- *In between* both variances are bounded, and the directions are those
  without a frailty. So the points as good as the fit are a closed and
  bounded set.

That a nested fit is the highest is proven on request where both variances
are above 0 (:mod:`surpyval.recurrent._nested_frailty_proof`)."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.recurrent.parametric.spline_nhpp import SplineNHPP
from surpyval.utils import maximum_proof
from surpyval.utils.frailty_proof import (
    Family,
    Gamma,
    Histories,
    InverseGaussian,
    LogNormal,
    Verdict,
    Windows,
    best_points,
    prove,
    proves_none,
    runs_to_the_end,
)
from surpyval.utils.intensity_proof import process_of
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.own_law import known_class

_LAWS: dict = {
    "gamma": Gamma,
    "lognormal": LogNormal,
    "inverse_gaussian": InverseGaussian,
}


class Line(NamedTuple):
    """The coordinates ``(a, b)`` of a baseline whose log intensity is a
    straight line, on a scale of its own."""

    #: ``v`` at an age.
    v: Callable[[NDArray], NDArray]
    #: From the baseline's parameters to ``(a, b)``, and back.
    to: Callable[[NDArray], NDArray]
    back: Callable[[NDArray], NDArray]


def line_of(dist: Any, last: float, span: float) -> "Line | None":
    """The :class:`Line` of the baseline ``dist`` on data that end at the
    age ``last`` and cover ``span`` of it; ``None`` for one whose log
    intensity is not known to be a line."""
    base = process_of(dist)
    if base is None:
        return None
    if base.positive:
        zero, unit = float(np.log(last)), 1.0

        def v(x: NDArray) -> NDArray:
            with np.errstate(divide="ignore"):
                return np.log(x) - zero

    else:
        zero, unit = last, span

        def v(x: NDArray) -> NDArray:
            return (x - zero) / unit

    def to(p: NDArray) -> NDArray:
        a, b = base.to(p)
        return np.array([a + b * zero + np.log(unit), b * unit])

    def back(t: NDArray) -> NDArray:
        b = t[1] / unit
        return np.asarray(base.back([t[0] - b * zero - np.log(unit), b]))

    return Line(v, to, back)


def histories(
    S: NDArray,
    n: NDArray,
    windows: Windows,
    slopes: "NDArray | None" = None,
    at_end: bool = False,
) -> "Histories | None":
    """The :class:`Histories` of the clusters that were watched for some
    time; ``None`` where one that was not has an event, or where a count is
    not a whole number."""
    some = windows.high > windows.low
    windows = Windows(*(np.asarray(part)[some] for part in windows))
    watched = np.isin(np.arange(n.size), windows.cluster)
    if not (np.all(watched | (n == 0)) and np.all(n == np.round(n))):
        return None
    if not n.sum() > 0:
        return None
    return Histories(S, n, windows, slopes, at_end)


def shared_histories(
    dist: Any, layout: Any, Z: NDArray
) -> "tuple[Histories, Line] | None":
    """The :class:`Histories` of a shared-frailty process with the covariates
    ``Z`` of its rows, whose ``phi`` is ``(a, b, *coefficients)``."""
    if isinstance(dist, SplineNHPP):
        return _spline_histories(dist, layout, Z)
    start, end, event = layout.prev, layout.x, layout.event
    last = float(end.max())
    span = last - float(start.min())
    if not (np.isfinite(span) and span > 0):
        return None
    line = line_of(dist, last, span)
    if line is None:
        return None
    m = len(Z)
    X = np.column_stack([np.ones(m), np.zeros(m), Z])
    low, high = line.v(start), line.v(end)
    S = np.r_[event.sum(), high[event].sum(), Z[event].sum(axis=0)]
    # A row that starts where the one before ended goes on with it
    goes_on = (
        (low[1:] == high[:-1])
        & (layout.group[1:] == layout.group[:-1])
        & np.all(Z[1:] == Z[:-1], axis=1)
    )
    first = np.flatnonzero(np.r_[True, ~goes_on])
    found = histories(
        S,
        layout.n_events,
        Windows(
            low[first],
            high[np.r_[first[1:], m] - 1],
            X[first],
            np.ones(first.size, dtype=int),
            layout.group[first],
        ),
        at_end=_all_at_the_end(layout),
    )
    return None if found is None else (found, line)


def _all_at_the_end(layout: Any) -> bool:
    """Whether every event is at the last age of its own cluster."""
    last = np.full(layout.n_events.size, -np.inf)
    np.maximum.at(last, layout.group, layout.x)
    at = layout.event
    return bool(np.all(layout.x[at] == last[layout.group[at]]))


#: The clusters up to which a proof is made at every fit, by the frailty.
#: The rule is that it takes at most a fifth of the rest of the fit's time or
#: so, in nine fits of ten: up to these it was 0.15 to 0.22. A log-normal's
#: needs an integral to each cluster (0.25 with 50 clusters), and an inverse
#: Gaussian's fit is the quickest of the three (0.23 or more from 10 clusters
#: on). With more clusters only a proof of a few ceilings is made (one of no
#: frailty, mostly), and :func:`check_shared` makes the rest.
_AT_A_FIT = {"gamma": 100, "lognormal": 25, "inverse_gaussian": 8}
_FEW = 8


def _for_a_fit(family: Family, law: str) -> Family:
    """``family``, to give a proof up that would take a fit too long."""
    if family.h.G > _AT_A_FIT[law]:
        family.most = _FEW
    return family


def _spline_histories(
    dist: SplineNHPP, layout: Any, Z: NDArray
) -> "tuple[Histories, Line] | None":
    """:func:`shared_histories` of a spline, for systems all watched from age
    0 without a break: its coefficients in units of the basis."""
    start, end, event = layout.prev, layout.x, layout.event
    goes_on = (
        (start[1:] == end[:-1])
        & (layout.group[1:] == layout.group[:-1])
        & np.all(Z[1:] == Z[:-1], axis=1)
    )
    first = np.flatnonzero(np.r_[True, ~goes_on])
    if np.any(start[first] != 0) or not np.all(end > 0):
        return None
    m, none = first.size, np.zeros((int(event.sum()), Z.shape[1]))
    until = end[np.r_[first[1:], len(end)] - 1]
    at, rises = dist._rows(end[event]), dist._rows(end[event], 1)
    size = np.maximum(np.abs(dist._rows(until)).max(axis=0), 1e-300)
    found = histories(
        np.r_[(at / size).sum(axis=0), Z[event].sum(axis=0)],
        layout.n_events,
        Windows(
            np.zeros(m),
            np.ones(m),
            np.column_stack([dist._rows(until) / size, Z[first]]),
            np.full(m, -1),
            layout.group[first],
        ),
        np.column_stack([rises / size, none]),
    )
    line = Line(np.log, lambda p: p * size, lambda t: t / size)
    return None if found is None else (found, line)


def prove_spline(
    dist: Any,
    data: Any,
    params: NDArray,
    Z: NDArray,
    held: "list[int] | tuple[int, ...]" = (),
) -> "tuple[NDArray, float | None] | None":
    """:func:`surpyval.utils.intensity_proof.prove_intensity` for a spline
    with covariates that stay as they are, where every system is watched from
    age 0 and every event's age is known: the likelihood is concave."""
    if not isinstance(dist, SplineNHPP) or np.any(
        np.isin(np.asarray(data.c), (-1, 2))
        | np.isfinite(np.asarray(data.tr, dtype=float))
    ):
        return None
    k = len(dist.parameter_names)
    kept = np.setdiff1d(np.arange(Z.shape[1]), np.asarray(held, int) - k)
    if len(held) != Z.shape[1] - kept.size:
        return None
    rows = np.asarray(data.i, dtype=object).tolist()
    code = {item: at for at, item in enumerate(dict.fromkeys(rows))}
    group = np.array([code[item] for item in rows], dtype=int)
    event = np.asarray(data.c) == 0
    layout = SimpleNamespace(
        prev=np.asarray(data.get_previous_x(), dtype=float),
        x=np.asarray(data.x, dtype=float),
        event=event,
        group=group,
        n_events=np.bincount(group[event], minlength=len(code)).astype(float),
    )
    sd = Z[:, kept].std(axis=0) if kept.size else np.ones(0)
    found = shared_histories(dist, layout, Z[:, kept] / sd)
    if found is None:
        return None
    h, line = found
    family, zero = Gamma(h), np.zeros((1, 1))

    def fun(phi: NDArray) -> "tuple[float, NDArray]":
        points = h.at(phi[None])
        value = family.value(points, zero)[0]
        return float(value), family.slopes(points, zero)[0][0]

    with np.errstate(all="ignore"):
        phi = np.r_[line.to(params[:k]), params[k:][kept] * sd]
        proof = maximum_proof.prove(
            fun,
            lambda t: family.slopes(h.at(t[None]), zero)[1][0],
            phi,
            lambda t: bool(np.isfinite(fun(t)[0])),
        )
    if not proof.holds:
        return params, None
    if not proof.moved:
        return params, proof.short_by
    out = np.array(params, dtype=float)
    out[:k] = line.back(proof.at[:k])
    out[k + kept] = proof.at[k:] / sd
    # (between the failures the best of all splines can fall: no process)
    return (out, proof.short_by) if dist._rises(out[:k]) else (params, None)


def _put(params: NDArray, free: NDArray, values: NDArray) -> NDArray:
    """``params`` with ``values`` at ``free``, and 0 where aliased."""
    out = np.nan_to_num(params, nan=0.0)
    out[free] = values
    return out


def _by_the_models_rule(
    verdict: Verdict,
    family: Family,
    phi: NDArray,
    params: NDArray,
    k: int,
    neg_ll: "Callable[[NDArray], float]",
) -> Verdict:
    """``verdict`` for the model's own log-likelihood, ``-neg_ll``, whose
    log-normal integral is by a rule of fewer nodes: what the two differ by at
    the fit, beyond the constant that they differ by without a frailty, is
    added to the gap."""
    if not isinstance(family, LogNormal):
        return verdict
    at, none = params.copy(), params.copy()
    none[k] = 0.0
    points = family.h.at(phi[None])
    mine = [
        float(family.value(points, np.array([[theta]]))[0])
        for theta in (float(params[k]), 0.0)
    ]
    rise = neg_ll(none) - neg_ll(at)
    gap = float(verdict.gap or 0.0) + abs(rise - (mine[0] - mine[1]))
    if not gap <= PROVEN_WITHIN:
        return verdict._replace(
            gap=None,
            why="the model's own rule for the integral differs by more than "
            "is to be proven",
        )
    return verdict._replace(gap=gap)


def check_shared(model: Any) -> Verdict:
    """:func:`prove_shared` of a fitted ``SharedFrailtyModel``, whatever its
    size. ``better``, if there is any, is ``(params, theta)``."""
    lik = getattr(model, "_lik", None)
    if lik is None or lik.n_frailty != 1:
        return Verdict(None, None, "the model was restored without its data")
    if model.maximum not in PASSED_CHECKS:
        return Verdict(None, None, "the fit did not pass its checks")
    params = np.asarray(model.params, dtype=float)
    kept = np.flatnonzero(~np.isnan(params[lik.k + 1 :]))
    free = np.r_[np.arange(lik.k + 1), lik.k + 1 + kept]
    sd = lik.Z[:, kept].std(axis=0) if kept.size else np.ones(0)
    unit = np.r_[np.ones(lik.k + 1), sd]
    told = prove_shared(
        lik.dist,
        lik.layout,
        lik.Z[:, kept] / sd,
        params[free] * unit,
        model.family,
        neg_ll=lambda at: float(model._neg_ll(_put(params, free, at / unit))),
    )
    if told.better is None:
        return told
    better = params.copy()
    better[free] = told.better[0] / unit
    return told._replace(better=(better, told.better[1]))


def has_maximum(
    model: Any, by_the_fit: bool = True
) -> "tuple[bool | None, str]":
    """Whether the likelihood of a fitted ``SharedFrailtyModel``,
    ``NestedFrailtyModel`` or ``CauseSpecificFrailty`` has a maximum on its
    data, over every intensity and every variance, and why: ``True``,
    ``False``, or ``None`` where it is not known. Without ``by_the_fit`` a
    fit that is proven to be the maximum is not taken as an answer."""
    if by_the_fit and getattr(model, "maximum_gap", None) is not None:
        return True, "the fit is proven to be the maximum"
    lik = getattr(model, "_lik", None)
    if lik is None:
        return None, "the model was restored without its data"
    law = _LAWS.get(getattr(model, "family", "gamma"))
    if law is None:
        return None, "nothing is proven of this frailty"
    params = np.asarray(model.params, dtype=float)
    if hasattr(lik, "h"):
        base, coef = lik.parts[0]
        kept = np.flatnonzero(~np.isnan(params[coef]))
        parts = cause_histories(lik.h, lik.dists, lik.Z, lik.event_Z, kept)
        found = None if parts is None else (parts[0], parts[1][1:])
        dists, coefs = lik.dists, [params[c][kept] for _, c in lik.parts]
        bases = [params[b] for b, _ in lik.parts]
        span = 1.0 if parts is None else parts[1][0]
    else:
        at = lik.k + lik.n_frailty
        kept = np.flatnonzero(~np.isnan(params[at:]))
        sd = lik.Z[:, kept].std(axis=0) if kept.size else np.ones(0)
        one = shared_histories(lik.dist, lik.layout, lik.Z[:, kept] / sd)
        found = None if one is None else (one[0], [one[1]])
        dists, coefs = [lik.dist], [params[at:][kept] * sd]
        bases, span = [params[: lik.k]], 1.0
    if found is None:
        return None, "the log intensity is not known to be a line"
    h, lines = found
    if h.rises is not None:
        return None, "of a spline it is only known where the fit is proven"
    nested = getattr(lik, "n_frailty", 1) == 2
    phi, edges = _coordinates(h, dists, lines, bases, coefs, span)
    if edges:
        with np.errstate(all="ignore"):
            none = not nested and len(dists) == 1
            none = none and proves_none(law(h, edges), phi)
        if none:
            return False, "the likelihood rises as the shape falls to 0"
        return None, (
            "nothing was watched from age 0, and the likelihood may be "
            "highest as the shape goes to 0"
        )
    family = law(h)
    if h.at_end and not nested and runs_to_the_end(family, phi):
        return False, (
            "the likelihood rises to a limit as the shape and the "
            "variance run off, and reaches it nowhere"
        )
    with np.errstate(all="ignore"):
        # (a ceiling at one variance is only found where no direction leaves
        # the likelihood level or rising, and these are the same at each)
        some = family.ceilings(phi[None], np.zeros(1))
        off = None if some is None else family.runs_off(some.phi[0])
    if some is None:
        return None, "without a frailty there may be no maximum"
    if len(dists) == 1 and not hasattr(lik, "h"):
        tied = tied_at_the_end(lik.dist, lik.layout, model.family)
        if tied is not None:
            return False, tied
    if off is None and not nested and _skewed_to_the_left(family):
        return True, (
            "the logs of the ends are skewed to the left, so that some "
            "point is above the limit as the shape and the variance run off"
        )
    if off is None:
        return None, (
            "the shape may run off with a variance that does, as where every "
            "event is at the very end of its own system's watch"
        )
    return True, (
        "the likelihood falls away as the intensity or a variance runs off"
    )


def _skewed_to_the_left(family: Family) -> bool:
    """Whether a log-normal frailty has a maximum though every event is at
    the end of its cluster's watch: every cluster has one, was watched once
    and from age 0 on a power law, without covariates. The limit as the
    shape runs off is a Normal law of the ends, on the log of age, and next
    to it the likelihood is that of a law skewed to the left."""
    h = family.h
    if not (isinstance(family, LogNormal) and h.at_end):
        return False
    v = h.windows.high
    if np.any(h.n != 1) or v.size != h.G or h.S.size != 2:
        return False
    if np.any(np.isfinite(h.windows.low)) or not np.ptp(v) > 0:
        return False
    z = (v - v.mean()) / v.std()
    # (beyond what rounding the logs can make of ends that are close together)
    return bool(np.mean(z**3) < -1e-9 - 1e-11 / v.std())


def prove_shared(
    dist: Any,
    layout: Any,
    Z: NDArray,
    params: NDArray,
    family: str,
    in_fit: bool = False,
    neg_ll: "Callable[[NDArray], float] | None" = None,
) -> Verdict:
    """What is proven of a shared-frailty fit's ``params``, ``(*baseline,
    theta, *coefficients)`` with the covariates ``Z``: the most that the
    log-likelihood is higher anywhere, or better parameters."""
    law = _LAWS.get(family)
    found = shared_histories(dist, layout, Z)
    if law is None or found is None or not np.all(np.isfinite(params)):
        return Verdict(None, None, "not a likelihood of this form")
    h, line = found
    k = len(dist.parameter_names)
    with np.errstate(all="ignore"):
        phi = np.r_[line.to(params[:k]), params[k + 1 :]]
        whole = law(h, edge_of(dist, h, 1))
        if in_fit:
            whole = _for_a_fit(whole, family)
        verdict = prove(whole, phi, params[k])
        if verdict.gap is not None and neg_ll is not None:
            verdict = _by_the_models_rule(
                verdict, whole, phi, params, k, neg_ll
            )
        if verdict.better is None:
            return verdict
        at, theta = verdict.better
        better = np.r_[line.back(at[:k]), theta, at[k:]]
    return verdict._replace(better=(better, theta))


def tied_at_the_end(dist: Any, layout: Any, family: str) -> "str | None":
    r"""Why a gamma or log-normal frailty leaves no maximum where every event
    is at the last age of its own cluster, and a cluster has two or more.

    Let the shape ``b`` grow with the level at :math:`a = -b v_0`, ``v_0`` the
    first of the clusters' ends ``v_g``, the coefficients at 0, and the
    variance be ``b`` (gamma) or :math:`b^2` (log-normal). A cluster's
    cumulative intensity is :math:`e^{b (v_g - v_0)} / b` times the number of
    its items that end last, near enough, and its events add
    :math:`n_g b (v_g - v_0)`. With the law's :math:`\psi` a cluster with an
    event then adds :math:`(n_g - 1) \log b` and a bounded number, and one
    without a bounded number. So the likelihood has no bound."""
    if family not in ("gamma", "lognormal") or process_of(dist) is None:
        return None
    if not (np.any(layout.n_events >= 2) and _all_at_the_end(layout)):
        return None
    shape = getattr(dist, "_shape_parameter", "the shape")
    return (
        "The shared-frailty fit has no maximum: the likelihood rises "
        f"without end as {shape} and the variance of the frailty do "
        "(every event is at the very end of what was watched of its own "
        "cluster, and a cluster has two or more). Watch for longer, or leave "
        "out 'frailty'."
    )


def no_best_shape(
    dist: Any, layout: Any, Z: NDArray, family: str, part: bool = False
) -> "str | None":
    """Why a shared-frailty process has no maximum with ``dist`` as its
    intensity, where that is proven: :func:`tied_at_the_end`; or a power law
    where nothing was watched from age 0, and the likelihood rises as the
    shape falls to 0 (:func:`surpyval.utils.frailty_proof.proves_none`); or
    one event at most to a cluster, at its end, and a gamma frailty
    (:func:`surpyval.utils.frailty_proof.runs_to_the_end`). It needs no
    fit.

    With ``part`` the model is one end of a nested frailty, where the other
    variance is 0. That the likelihood has no bound there, or that it rises
    in one direction whatever the frailty, is so of the nested model too. That
    it stays below a limit is not, and is not asked.
    """
    tied = tied_at_the_end(dist, layout, family)
    if tied is not None:
        return tied
    if not Z.shape[1] and process_of(dist) is not None:
        # (a direction: with covariates ``regression._separation`` has it)
        if np.all(layout.x[layout.event] == layout.x.max()):
            shape = getattr(dist, "_shape_parameter", "the shape")
            return (
                "The shared-frailty fit has no maximum: the likelihood keeps "
                f"rising as {shape} runs off, whatever the variance of the "
                "frailty (every event is at the very end of all that was "
                "watched). Watch for longer, or fit HPP."
            )
    law = _LAWS.get(family)
    found = None if part else shared_histories(dist, layout, Z)
    if law is None or found is None:
        return None
    h, _ = found
    phi = np.zeros(h.S.size)
    phi[1] = 1.0
    phi[0] = np.log(h.S[0] / h.at(phi[None]).A.sum())
    shape = getattr(dist, "_shape_parameter", "the shape")
    if h.at_end and runs_to_the_end(law(h), phi):
        return (
            "The shared-frailty fit has no maximum: the likelihood rises "
            f"to a limit as {shape} and the variance of the frailty run "
            "off, and reaches it nowhere (every event is at the very end of "
            "what was watched of its own cluster, one to a cluster). Watch "
            "for longer, or leave out 'frailty'."
        )
    edges = edge_of(dist, h, 1)
    if not edges:
        return None
    phi[1] = 0.0
    phi[0] = np.log(h.S[0] / h.at(phi[None]).A.sum())
    if not proves_none(law(h, edges), phi):
        return None
    return (
        "The shared-frailty fit has no maximum: the likelihood keeps rising "
        f"as {shape} falls to 0, whatever the variance of the frailty "
        "(nothing was watched from time 0, and the events come sooner after "
        "the start than any power law puts them). Use CoxLewis, whose rate "
        "can fall faster, or give each item's record from time 0 if there "
        "is one."
    )


#: The variances at which :func:`ordinary_peak` looks
_LOOKED = np.r_[0.0, np.geomspace(1e-3, 1e3, 70)]


def ordinary_peak(
    dist: Any, layout: Any, Z: NDArray, family: str
) -> "tuple[NDArray, float] | None":
    """The highest peak of a likelihood that has no maximum
    (:func:`no_best_shape`), as the parameters of :func:`prove_shared` and the
    variance: a variance at which the best likelihood is higher than at those
    beside it, 0 among them. ``None`` where it only rises."""
    law, found = _LAWS.get(family), shared_histories(dist, layout, Z)
    if law is None or found is None:
        return None
    h, line = found
    whole, edges = law(h), edge_of(dist, h, 1)
    phi = np.zeros((1, h.S.size))
    phi[0, 1] = 1.0
    at, values = [], []
    with np.errstate(all="ignore"):
        phi[0, 0] = np.log(h.S[0] / h.at(phi).A.sum())
        for theta in _LOOKED:
            best = best_points(
                h, whole.value, whole.slopes, phi, np.array([[theta]])
            )
            if best is None:
                break
            phi = best[0]
            at.append(phi[0])
            values.append(float(best[1][0]))
    room = 1e-8 * max(1.0, abs(values[0])) if values else 0.0
    peaks = [
        k
        for k in range(len(values) - 1)
        if values[k] > values[k + 1] + room
        and (k == 0 or values[k] > values[k - 1] + room)
        and not (edges and at[k][1] <= 0)
    ]
    if not peaks:
        return None
    k = max(peaks, key=lambda j: values[j])
    theta = float(_LOOKED[k])
    return np.r_[line.back(at[k][:2]), theta, at[k][2:]], theta


def edge_of(dist: Any, h: Histories, slope: int) -> "tuple[int, ...]":
    """The position ``slope`` of a power law's shape, where its likelihood
    does not fall away as the shape goes to 0: nothing was watched from age
    0 with it. Empty for any other."""
    base = process_of(dist)
    if base is None or not base.positive:
        return ()
    low = h.windows.low[h.windows.slope == slope]
    return (slope,) if np.all(np.isfinite(low)) else ()


def _coordinates(
    h: Histories,
    dists: list,
    lines: list,
    bases: list,
    coefs: list,
    span: float,
) -> "tuple[NDArray, tuple[int, ...]]":
    """Where the baselines' parameters ``bases`` and the coefficients
    ``coefs`` of each type are in ``phi``, and the shapes with an edge
    (:func:`edge_of`). A type of no line has a constant rate, over an age in
    units of ``span``."""
    phi: list = []
    edges: tuple = ()
    at = 0
    with np.errstate(all="ignore"):
        for dist, line, base, coef in zip(dists, lines, bases, coefs):
            if line is None:
                phi.append(np.log(base * span))
            else:
                edges += edge_of(dist, h, at + 1)
                phi.append(line.to(base))
            phi.append(coef)
            at += phi[-2].size + coef.size
    return np.concatenate(phi), edges


def cause_histories(
    h: Any, dists: list, Z: NDArray, event_Z: list, kept: NDArray
) -> "tuple[Histories, list] | None":
    """The :class:`Histories` of ``CauseSpecificFrailty`` (its
    ``CauseHistories``, ``h``), whose ``phi`` is each type's ``(a, b,
    *coefficients)`` in turn, or ``(a, *coefficients)`` for a constant rate,
    with the types' :class:`Line` (``None`` for that)."""
    # (an item with no entry given is watched from 0)
    start = np.where(np.isfinite(h.start), h.start, 0.0)
    last = float(h.end.max())
    span = last - float(start.min())
    if not (np.isfinite(span) and span > 0):
        return None
    lines: list = []
    for dist in dists:
        constant = known_class(dist) == "HPP" and type(
            dist
        ).__module__.endswith("parametric.hpp")
        line = None if constant else line_of(dist, last, span)
        if line is None and not constant:
            return None
        lines.append(line)
    q, m = kept.size, h.end.size
    d = sum((1 if line is None else 2) + q for line in lines)
    S = np.zeros(d)
    parts, at = [], 0
    for line, times, Zk in zip(lines, h.times, event_Z):
        k = 1 if line is None else 2
        X = np.zeros((m, d))
        X[:, at] = 1.0
        X[:, at + k : at + k + q] = Z[:, kept]
        S[at] = times.size
        S[at + k : at + k + q] = Zk[:, kept].sum(axis=0)
        if line is None:
            low, high = start / span, h.end / span
        else:
            low, high = line.v(start), line.v(h.end)
            S[at + 1] = line.v(times).sum()
        slope = np.full(m, -1 if line is None else at + 1)
        parts.append((low, high, X, slope, np.arange(m)))
        at += k + q
    windows = Windows(*(np.concatenate(part) for part in zip(*parts)))
    found = histories(S, h.N, windows)
    return None if found is None else (found, [span, *lines])


def check_causes(model: Any) -> Verdict:
    """:func:`prove_causes` of a fitted ``CauseSpecificFrailty``, whatever its
    size. ``better``, if there is any, is ``(params, theta)``."""
    lik = getattr(model, "_lik", None)
    if lik is None:
        return Verdict(None, None, "the model was restored without its data")
    if model.maximum not in PASSED_CHECKS:
        return Verdict(None, None, "the fit did not pass its checks")
    params = np.asarray(model.params, dtype=float)
    kept = np.flatnonzero(~np.isnan(params[lik.parts[0][1]]))
    told = prove_causes(lik, kept, np.nan_to_num(params, nan=0.0))
    if told.better is None:
        return told
    better = np.where(np.isnan(params), np.nan, told.better[0])
    return told._replace(better=(better, told.better[1]))


def prove_causes(
    lik: Any, kept: NDArray, params: NDArray, in_fit: bool = False
) -> Verdict:
    """What is proven of the ``params`` of a ``CauseSpecificFrailty``, on the
    scale of its likelihood ``lik``: as :func:`prove_shared`. The covariates
    ``kept`` have coefficients."""
    found = cause_histories(lik.h, lik.dists, lik.Z, lik.event_Z, kept)
    if found is None:
        return Verdict(None, None, "not a likelihood of this form")
    h, (span, *lines) = found
    phi, edges = _coordinates(
        h,
        lik.dists,
        lines,
        [params[base] for base, _ in lik.parts],
        [params[coef][kept] for _, coef in lik.parts],
        span,
    )
    with np.errstate(all="ignore"):
        whole = Gamma(h, edges)
        if in_fit:
            _for_a_fit(whole, "gamma")
        verdict = prove(whole, phi, params[-1])
        if verdict.better is None:
            return verdict
        at, theta = verdict.better
        out = np.zeros(params.size)
        out[-1] = theta
        k = 0
        for line, (base, coef) in zip(lines, lik.parts):
            if line is None:
                out[base], k = np.exp(at[k : k + 1]) / span, k + 1
            else:
                out[base], k = line.back(at[k : k + 2]), k + 2
            out[coef.start + kept] = at[k : k + kept.size]
            k += kept.size
    return verdict._replace(better=(out, theta))
