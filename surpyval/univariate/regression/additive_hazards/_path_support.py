"""Whether a Wald bound along a covariate path of an additive hazards model
reaches parameters at which the failure rate is negative on the way.

The other bounds of these models are at a covariate row, and ask whether
``inf h_0 + beta'(Z - center)`` can be below 0, the least baseline hazard
over all times (``_warn_wald_past_support``). Along a path a row is in force
for a part of the time only, and the baseline's hazard can be well above its
least value then, so here the hazard is taken at the times each row is in
force (#1987).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from surpyval.utils.linalg import delta_method_se
from surpyval.utils.warnings import caller_stacklevel

from .._prediction import LEAST_AT_ENDS, baseline_kind
from ..tvc_path import CovariatePath, inside_ends

#: Into how many equal stretches the time asked about is cut, where the
#: hazard on a stretch can be least inside it: along a path that is not a
#: step schedule, and on a baseline whose hazard can be a bathtub.
_STRETCHES = 64

#: The hazard is taken just after the start of the support as well as at it,
#: this far into the first stretch. At 0 itself a Weibull's or a Gamma's is
#: infinite for a shape below 1, however near 1, and its uncertainty cannot
#: be read there.
_JUST_AFTER = 1e-3


def _stretches(
    model: Any,
    x: npt.NDArray,
    path: Any,
    xl: Any,
    origin: float,
    mesh: npt.NDArray | None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """The stretches ``(a, b)`` between ``origin`` and each of the times
    ``x``, each of the times an end, and for each the two (or, along a
    path, the two just inside it) to take the hazard at, ``(m, 2)``, with
    the covariate rows in force there, ``(m, 2, p)``."""
    start = float(model.distribution.support[0])
    low = max(min(origin, float(x.min())), start)
    high = max(origin, float(x.max()))
    schedule = model._to_schedule(path, xl)
    on_path = isinstance(schedule, CovariatePath)
    cuts = [x, [origin]]
    if on_path or baseline_kind(model.distribution) not in LEAST_AT_ENDS:
        cuts.append(np.linspace(low, high, _STRETCHES + 1))
    if on_path:
        cuts.append(schedule.breakpoints(high) if high > 0 else [])
        cuts.append([] if mesh is None else mesh)
    else:
        starts, ends, rows = model._tvc_segments(
            schedule, max(high, 0.0), model._tvc_reach(schedule, x)
        )
        cuts += [starts, ends]
    edges = np.unique(np.concatenate([np.asarray(c, float) for c in cuts]))
    edges = edges[(edges >= low) & (edges <= high)]
    if edges[0] == start:
        soon = edges[0] + _JUST_AFTER * (edges[1] - edges[0])
        edges = np.insert(edges, 1, soon)
    a, b = edges[:-1], edges[1:]
    if on_path:
        t = inside_ends(a, b)
        at = np.asarray(schedule._values(t.ravel()), dtype=float)
        return a, b, t, at.reshape(a.size, 2, -1)
    t = np.column_stack([a, b])
    # The row in force on (start, end]; the first and last hold beyond
    k = np.searchsorted(ends, 0.5 * (a + b), side="left")
    at = np.asarray(rows, dtype=float)[np.clip(k, 0, len(ends) - 1)]
    return a, b, t, np.repeat(at[:, None, :], 2, axis=1)


def least_hazard(
    model: Any,
    t: npt.NDArray,
    rows: npt.NDArray,
    params: npt.NDArray,
    center: Any,
    cov: npt.NDArray,
    z: float,
) -> npt.NDArray:
    """The lower end, ``z`` standard errors out, of the interval of the
    hazard ``h_0(t) + beta'(Z - center)`` at each time ``t`` and row.

    ``h_0`` is never negative, and near 0 its standard error is no guide to
    how low it can be, so its own lower end is taken on its log (on itself
    for the Exponential, as the bounds at a row take it), and the two parts
    are put together with their correlation (the MOVER interval of a sum,
    Zou and Donner 2008). Where ``h_0`` is 0 this is the lower end of
    ``beta'(Z - center)``, which is the check of the bounds at a row."""
    k = int(model.k_dist)
    params = np.nan_to_num(np.asarray(params, dtype=float))
    cov = np.asarray(cov, dtype=float)
    usable = np.isfinite(np.diag(cov))
    cov = np.where(usable[:, None] & usable[None, :], cov, 0.0)
    rows_c = np.nan_to_num(np.asarray(model._centred(rows, center), float))
    none = np.zeros_like(rows_c)

    def parts(p: npt.NDArray) -> npt.NDArray:
        # The baseline's hazard (at a row of zeros), the effect, their sum
        h = np.asarray(model.model.hf(t, none, *p), dtype=float)
        h, effect = np.broadcast_to(h, t.shape), rows_c @ p[k:]
        return np.stack([h, effect, h + effect])

    with np.errstate(all="ignore"):
        h0, _, h = parts(params)
        se_0, se_b, se = np.nan_to_num(
            delta_method_se(parts, params, cov, scale_free=True)
        )
        if baseline_kind(model.distribution) == "Exponential":
            down_0 = z * se_0
        else:
            down_0 = -h0 * np.expm1(-z * se_0 / h0)
        down_0 = np.where(h0 > 0, down_0, 0.0)
        both = 2.0 * se_0 * se_b
        corr = np.where(both > 0, (se**2 - se_0**2 - se_b**2) / both, 0.0)
        down_b = z * se_b
        square = down_0**2 + down_b**2 + 2.0 * corr * down_0 * down_b
        down = np.sqrt(np.maximum(square, 0.0))
        # (a Weibull's hazard is infinite at 0 for a shape below 1)
        out = np.where(np.isposinf(h0), np.inf, h - down)
    # An end below 0 by the rounding of beta'(Z - center) alone is not
    size = np.abs(params) + 10.0 * np.sqrt(np.abs(np.diag(cov)))
    return out + model._covariate_rounding(rows_c, size, center)


def least_between(
    model: Any,
    rows: npt.NDArray,
    last: npt.NDArray,
    start: float | None,
    params: npt.NDArray,
    center: Any,
    cov: npt.NDArray,
    z: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The least, over the times from ``start`` (the support's by default)
    to ``last[i]``, of the hazard at each covariate row ``rows[i]``: the
    lower end of its interval (:func:`least_hazard`), and its value at
    ``params``. ``inf`` where there is no time between them; ``-inf``, which
    leaves the check over all times to decide, where one of them is not
    finite."""
    lower = float(model.distribution.support[0])
    first = lower if start is None else max(lower, start)
    last = np.asarray(last, dtype=float)
    low, own = np.full((2, last.size), np.inf)
    if not np.isfinite(first):
        # From -inf, where the baseline's hazard has died away
        any_time = last > first
        rows_c = np.asarray(model._centred(rows, center), dtype=float)
        effect = rows_c @ np.nan_to_num(params[int(model.k_dist) :])
        low[any_time], own[any_time] = -np.inf, effect[any_time]
        return low, own
    unknown = np.isnan(last) | np.isposinf(last)
    low[unknown], own[unknown] = -np.inf, np.nan
    at = np.flatnonzero(~unknown & (last > first))
    if not at.size:
        return low, own
    if baseline_kind(model.distribution) in LEAST_AT_ENDS:
        share = np.array([0.0, _JUST_AFTER, 1.0])
    else:
        share = np.append(_JUST_AFTER, np.linspace(0.0, 1.0, _STRETCHES + 1))
    t = (first + (last[at] - first)[:, None] * share).ravel()
    each = np.repeat(rows[at], share.size, axis=0)
    for out, sided in ((low, z), (own, 0.0)):
        found = least_hazard(model, t, each, params, center, cov, sided)
        out[at] = np.min(found.reshape(at.size, -1), axis=1)
    return low, own


def warn_path_past_support(
    model: Any,
    x: npt.NDArray,
    path: Any,
    xl: Any,
    given: float | None,
    mesh: npt.NDArray | None,
    out: npt.NDArray,
    params: npt.NDArray,
    center: Any,
    cov: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> None:
    """Warn, once, of the times ``x`` at which the Wald bound ``out`` of
    ``cb_tvc`` along ``path`` can reach parameters at which the failure
    rate is negative between 0 (or ``given``) and that time: those where
    the lower end of its interval at the level asked
    (:func:`least_hazard`) is below 0 somewhere on the way. ``mesh`` is
    the quadrature's, along a ``CovariatePath``. The bound is unchanged."""
    origin = 0.0 if given is None else float(given)
    known = ~np.isnan(np.asarray(out, float).reshape(x.size, -1)).all(axis=1)
    finite = known & np.isfinite(x)
    if given is not None:
        finite &= x > origin  # (survival is certain up to there)
    # (nothing happens before the support)
    finite &= x > float(model.distribution.support[0])
    if not np.any(finite & (x != origin)):
        return
    a, b, t, rows = _stretches(model, x[finite], path, xl, origin, mesh)
    z = float(ndtri(1.0 - alpha_ci / (2.0 if bound == "two-sided" else 1.0)))
    low = least_hazard(
        model, t.ravel(), rows.reshape(t.size, -1), params, center, cov, z
    )
    negative = np.any(low.reshape(t.shape) < 0, axis=1)
    if not negative.any():
        return
    a, b = a[negative], b[negative]
    between = (a[None, :] >= np.minimum(x, origin)[:, None]) & (
        b[None, :] <= np.maximum(x, origin)[:, None]
    )
    hit = finite & between.any(axis=1)
    if not hit.any():
        return
    warnings.warn(
        "cb_tvc(method='wald'): at {} of the {} times the bound can reach "
        "parameters at which the failure rate h_0(t) + {} is negative "
        "somewhere along the path up to that time, where the model is not a "
        "distribution. Treat the bound there as approximate, and compare it "
        "with method='bootstrap' where this fit offers it.".format(
            int(hit.sum()),
            x.size,
            "beta'(Z(t) - center)" if np.any(center) else "beta'Z(t)",
        ),
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )
