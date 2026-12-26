"""Competing risks whose causes all have a constant hazard, with windows:
the proof that a fit of the causes together is the maximum
(:mod:`surpyval.utils.constant_rates_proof`).

An Exponential's hazard is constant in time and a Rayleigh's in the square
of it, so a fit is covered where its causes are all of the first or all of
the second: with no covariates always, and with covariates in proportional
hazards and accelerated failure time regressions, whose log hazard is linear
in them, where every window's cause is known. The proof takes a few passes
over the rows, about a hundredth of what the fit takes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
)
from surpyval.utils.aliases import own_name
from surpyval.utils.constant_rates_proof import (
    LEFT,
    STAYED,
    WINDOW,
    Rows,
    concave_shortfall,
    has_maximum,
    proven,
    rising_direction,
    split_shortfall,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: The families with a hazard that is constant in a power of the time, and
#: the power.
_POWERS = {"Exponential": 1, "Rayleigh": 2}


def power_of(dists: list) -> "int | None":
    """The power of the time in which the hazards of all of ``dists`` are
    constant, or ``None`` where there is none."""
    powers = {_POWERS.get(own_name(dist)) for dist in dists}
    return powers.pop() if len(powers) == 1 else None


def rows_of(
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
    power: int,
) -> Rows:
    """The data as :class:`~surpyval.utils.constant_rates_proof.Rows`, in
    the ``power`` of the time."""
    x = np.asarray(x, dtype=float)
    xl, xr = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    c = np.asarray(c)
    since = np.zeros(c.shape) if entry is None else np.maximum(entry, 0.0)
    window = (c == -1) | (c == 2)
    # (a window cannot open before the entry)
    a = np.where(c == -1, since, np.maximum(xl, since))
    way = np.full(c.shape, -1)
    for i, cause in enumerate(causes):
        way[label_mask(e, cause) & (c != 1)] = i

    def between(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
        return (high - low) * (1.0 if power == 1 else high + low)

    return Rows(
        kind=np.select([c == 1, c == 0], [STAYED, LEFT], WINDOW),
        way=way,
        time=between(since, a),
        width=np.where(window, between(a, np.where(window, xr, a)), 0.0),
        n=np.asarray(n, dtype=float),
    )


def gap_of(rows: Rows, models: list, neg_ll: float) -> "float | None":
    """The ``maximum_gap`` of the causes' fitted distributions ``models``,
    or ``None`` where the fit is not proven to be the maximum."""
    rates = np.array([float(np.ravel(m.Hf(1.0))[0]) for m in models])
    return proven(split_shortfall(rows, rates), neg_ll)


def links_linearly(fitter: Any) -> bool:
    """Whether the covariates act on ``fitter`` by the exponential of a sum
    with a coefficient each."""
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi

    linear = LogLinearPhi.make_param_map
    return getattr(fitter, "phi_param_map", linear) is linear


def _log_linear(fitter: Any) -> bool:
    """Whether the log of a constant baseline's hazard is linear in the
    covariates under ``fitter``."""
    kind = getattr(fitter, "_penalised_kind", None)
    return links_linearly(fitter) and kind in (
        PROPORTIONAL_HAZARD,
        ACCELERATED_FAILURE_TIME,
    )


def design_of(
    causes: list, params: list, Z: npt.NDArray, centred: bool = True
) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None":
    """The log hazards of the fitted ``causes`` (``_interval_likelihood.
    Cause``), with the parameters ``params`` of each, as ``design @ theta +
    offset``: ``(design, theta, offset)``, a constant and a coefficient for
    each free one of the cause's; ``None`` where they are not of that
    form. Without ``centred`` the covariates are as given, exactly, and the
    constant is the log hazard at 0 (``theta`` is not to be used then)."""
    size, ways = Z.shape[0], len(causes)
    columns: list[npt.NDArray] = []
    theta: list[float] = []
    offset = np.zeros((size, ways))
    for i, (cause, p) in enumerate(zip(causes, params)):
        k_dist = cause.model.k_dist
        if not _log_linear(cause.fitter) or k_dist != 1:
            return None
        own = cause.rows(Z) if centred else Z
        # The log of the hazard at each covariate alone, less that at 0
        far = np.abs(own).max(axis=0, initial=0.0)
        far = np.where(far > 0, far, 1.0)
        at = np.vstack([np.zeros(Z.shape[1]), np.diag(far)])
        with np.errstate(all="ignore"):
            logs = np.log(
                np.ravel(np.asarray(cause.Hf(np.ones(len(at)), at, p), float))
            )
        effects = (logs[1:] - logs[0]) / far
        free = [j - k_dist for j in cause.free if j >= k_dist]
        if len(cause.names) - k_dist != Z.shape[1]:
            return None
        held = np.setdiff1d(np.arange(Z.shape[1]), free)
        offset[:, i] = own[:, held] @ effects[held]
        if 0 in cause.free:
            columns.append(np.zeros((size, ways)))
            columns[-1][:, i] = 1.0
            theta.append(logs[0])
        else:
            offset[:, i] += logs[0]
        for j in free:
            columns.append(np.zeros((size, ways)))
            columns[-1][:, i] = own[:, j]
            theta.append(effects[j])
    if not theta:
        return None
    design = np.stack(columns, axis=2)
    values = np.array(theta)
    if centred and not np.all(np.isfinite([*values, *offset.ravel()])):
        return None
    return design, values, offset


def regression_gap(
    rows: Rows, causes: list, params: list, Z: npt.NDArray, neg_ll: float
) -> "float | None":
    """The ``maximum_gap`` of a competing-risks regression's causes fitted
    together at ``params``, or ``None`` where the fit is not proven to be the
    maximum."""
    found = design_of(causes, params, np.asarray(Z, dtype=float))
    if found is None:
        return None
    return proven(concave_shortfall(rows, *found), neg_ll)


def maximum_exists(
    rows: Rows, causes: "list | None" = None, Z: Any = None
) -> "tuple[bool | None, str]":
    """Whether data have a maximum under causes that all have a constant
    hazard, and why (``constant_rates_proof.has_maximum``): without
    covariates, or for the regressions ``causes``."""
    if causes is None:
        return has_maximum(rows)
    design = _exact_design(causes, Z)
    if design is None:
        return None, "the log hazards are not linear in the covariates"
    return has_maximum(rows, design)


def _exact_design(causes: list, Z: Any) -> "npt.NDArray | None":
    params = [cause.params for cause in causes]
    found = design_of(causes, params, np.asarray(Z, dtype=float), False)
    return None if found is None else found[0]


_NO_TIME = (
    "No finite maximum: no unit is known to have run for any time without a "
    "failure (every one was found failed at its first inspection), so the "
    "likelihood keeps rising with the hazards. Take units that were "
    "inspected before they failed, or that are still running, too."
)


def refuse_no_maximum(
    rows: Rows, causes: "list | None" = None, Z: Any = None
) -> None:
    """Refuse (:class:`~surpyval.utils.no_maximum.NoFiniteMaximumError`)
    data proven to have no maximum under causes that all have a constant
    hazard, or the regressions ``causes``: some of their
    coefficients can move so that no row's likelihood falls in the end, and
    one rises (not where a refusal is not wanted: ``refusal_wanted``)."""
    if not refusal_wanted():
        return
    if np.any((rows.kind == LEFT) & ~(rows.time > 0)):
        return  # (the fit says of a failure at its entry what is wrong)
    if causes is None:
        if has_maximum(rows)[0] is False:
            raise NoFiniteMaximumError(_NO_TIME)
        return
    design = _exact_design(causes, Z)
    if design is None:
        return
    along = rising_direction(rows, design)
    if along is None or not along.size:
        return
    names = [
        (i, cause, j) for i, cause in enumerate(causes) for j in cause.free
    ]
    moved: dict[int, list[str]] = {}
    for (i, cause, j), by in zip(names, along):
        if by and j >= cause.model.k_dist:
            moved.setdefault(i, []).append(repr(cause.names[j]))
    if not moved:
        raise NoFiniteMaximumError(_NO_TIME)
    listed = " and ".join(
        f"the coefficient(s) of {', '.join(names)} for cause "
        f"{causes[i].label!r}"
        for i, names in moved.items()
    )
    raise NoFiniteMaximumError(
        f"No finite maximum: the likelihood keeps rising as {listed} run to "
        "infinity: the covariates single out units of which it is known "
        "only from what, or by when, they failed, or that did not fail from "
        "some cause. Merge the group with another, or leave the covariate "
        "out."
    )
