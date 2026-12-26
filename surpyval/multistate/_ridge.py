"""Whether a joint fit of several transitions has a likelihood without a
highest point, as an additive hazards transition's own fit can
(``univariate.regression.additive_hazards._ridge``).

A transition on an additive hazards model whose baseline can concentrate at
one time gives its last exactly known move a density without limit there. In
a joint likelihood (interval-censored moves, right-truncated units) its
other factors are chances, at most 1, but they are shared with the other
transitions, so the limit is not written out: the likelihood itself is read
at two points on the way to it. It has no highest point where it rises
between them as the log of the baseline's hazard does. A climb that is not
seen there is not ruled out: in a model seen at visits with a state on the
way, a death may be one the transition's hazard need not explain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import PASSED_CHECKS

#: Twice on the way: the baseline's hazard at the last move, in units of
#: 1 / its time. (A Gompertz's cumulative hazard overflows past 709.)
_HAZARDS = {"Gompertz": (400.0, 690.0)}
_HAZARDS_ELSE = (1e5, 1e7)
#: The most the covariates add to a hazard there, in the same units
_ADDED = 0.02
#: How near the rise must be to the one of the density, relative
_NEAR = 0.02


def spell_moves(data: Any, Z: npt.NDArray, clock: str) -> Any:
    """``moves(h)`` of :func:`flag_ridge` for spells ``data``, with the
    covariate row of each in ``Z``."""
    tm = data.tm
    time = data.x.astype(float)
    if clock == "reset":
        time = time - np.where(np.isfinite(data.tl), data.tl, 0.0)

    def moves(h: int) -> Moves | None:
        at_risk = data.g == tm.from_index()[h]
        moved = at_risk & (data.h == tm.to_index()[h])
        return _moves(time, Z, data.n, moved, at_risk, ~data.interval)

    return moves


def visit_moves(pdata: Any, clock: str) -> Any:
    """``moves(h)`` of :func:`flag_ridge` for units seen at visits, some of
    whose moves are timed exactly (``obstype``); none on the reset clock,
    where the time a unit entered its state is not known."""
    tm = pdata.tm
    k = pdata.intervals()
    seen = pdata.kind[k] != 0
    Z = np.asarray(pdata.Z, dtype=float)[k - 1]

    def moves(h: int) -> Moves | None:
        if clock == "reset":
            return None
        moved = seen & pdata.obs[k, tm.to_index()[h]]
        every = np.ones(k.size, dtype=bool)
        return _moves(pdata.x[k], Z, np.ones(k.size), moved, every, every)

    return moves


def up_to(data: Any, succ: npt.NDArray, clock: str) -> Any:
    """``cut(h, last)`` of :func:`flag_ridge`: the spells ``data`` with
    each interval that holds ``last``, the time of the ``h``-th
    transition's last exactly known move, ended there. The hazard past it
    is without limit on the way, and the likelihood with it not a number.
    A move in the shorter interval is no more likely, so a likelihood that
    rises without limit so cut does as it was given. ``succ`` is the spell
    that each one's move began (``IntervalLikelihood.succ``)."""

    def cut(h: int, last: float) -> Any:
        xl = data.x if data.xl is None else data.xl
        end = np.full(data.x.shape, last)
        if clock == "reset":
            end = end + np.where(np.isfinite(data.tl), data.tl, 0.0)
        at_risk = data.g == data.tm.from_index()[h]
        rows = np.flatnonzero(at_risk & (xl < end) & (end < data.x))
        x, tl = data.x.astype(float), data.tl.astype(float)
        x[rows] = end[rows]
        for k in rows[succ[rows] >= 0]:
            tl[succ[k]] = min(tl[succ[k]], end[k])
        return replace(data, x=x, tl=tl)

    return cut


@dataclass(frozen=True)
class Moves:
    """A transition's moves, for :func:`flag_ridge`: the covariate rows at
    which its hazard must be positive, those at which it must not be
    negative, the time of its last exactly known move (on its model's
    clock), and the units that made it then."""

    positive: npt.NDArray
    signed: npt.NDArray
    last: float
    units: float


def _moves(
    time: npt.NDArray,
    Z: npt.NDArray,
    n: npt.NDArray,
    moved: npt.NDArray,
    at_risk: npt.NDArray,
    exact: npt.NDArray,
) -> Moves | None:
    """:class:`Moves` from the rows, or ``None`` with no move timed."""
    exact = moved & exact
    if not exact.any():
        return None
    last = float(np.max(time[exact]))
    here = exact & (time == last)
    return Moves(Z[moved & ~here], Z[at_risk], last, float(np.sum(n[here])))


def _climbs(joint: Any, h: int, moves: Any, neg_lls: Any) -> bool:
    """Whether the likelihood rises without limit as the baseline of the
    ``h``-th transition concentrates at its last move."""
    from surpyval.univariate.regression._prediction import baseline_kind
    from surpyval.univariate.regression.additive_hazards._ridge import (
        RIDGE_PATHS,
        allowed_coefficients,
    )
    from surpyval.utils.warnings import ignoring_warnings

    model = joint.models[h]
    additive = getattr(model, "_is_additive", None)
    if not (callable(additive) and additive()):
        return False
    kind = baseline_kind(model.distribution)
    path = RIDGE_PATHS.get(kind)
    names = list(model.parameter_names)
    held = {i for i, name in enumerate(names) if name in model._held()}
    k = int(model.k_dist)
    if path is None or any(i in held for i in range(k)):
        return False
    found = moves(h)
    if found is None:
        return False
    last = found.last
    if path.positive and not last > 0:
        return False
    positive, signed = (
        np.asarray(model._centred(Z), dtype=float)
        for Z in (found.positive, found.signed)
    )
    params = np.asarray(model._eval_params(), dtype=float)
    free = [j for j in range(params.size - k) if j + k not in held]
    coef = allowed_coefficients(positive, signed, params[k:], free)
    if coef is None:
        return False
    if not any(params[k:][i - k] for i in held):
        # (any multiple of them is allowed too: small beside the hazards
        # read, whatever the unit of time)
        most = float(np.max(np.abs(signed @ coef), initial=0.0))
        if most > 0 and last != 0:
            coef = coef * (_ADDED / (most * abs(last)))
    size = path.hazard(last) * last
    pair = _HAZARDS.get(kind, _HAZARDS_ELSE)
    rise = found.units * float(np.log(pair[1] / pair[0]))

    def rises(read: Any) -> bool:
        values = []
        for hazard in pair:
            models = list(joint.models)
            at = np.array([*path.params(last, size / hazard), *coef])
            at[np.isnan(np.asarray(model.params, dtype=float))] = np.nan
            with np.errstate(all="ignore"), ignoring_warnings():
                try:
                    models[h] = model.with_params(at)
                    values.append(-float(read(models)))
                except (ValueError, ArithmeticError):
                    return False
        return bool(abs(values[1] - values[0] - rise) <= _NEAR * rise)

    return any(rises(read) for read in neg_lls(h, last))


def flag_ridge(joint: Any, moves: Any, neg_lls: Any) -> Any:
    """The joint fit, its ``maximum`` ``"local maximum"`` in place of
    ``"verified"`` where the likelihood of one of its additive hazards
    transitions has no highest point; ``moves(h)`` gives the ``h``-th
    transition's (:class:`Moves`), and ``neg_lls(h, last)`` the
    likelihoods to read for it in turn, until one rises: functions of the
    transitions' models, none higher than the fit's (:func:`up_to`). Its
    estimates and covariance are of the peak it found, as they were."""
    if joint.maximum not in PASSED_CHECKS:
        return joint
    if any(
        _climbs(joint, h, moves, neg_lls) for h in range(len(joint.models))
    ):
        return replace(joint, maximum="local maximum")
    return joint
