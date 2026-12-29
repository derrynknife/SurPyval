"""Proof that a fitted intensity is the maximum of its likelihood
(:mod:`surpyval.utils.maximum_proof`), for the processes whose
log-likelihood is concave.

The log intensity of a Crow-AMSAA or Duane process, per unit of the log of
the age, is ``a + b v`` with ``v`` that log, and of a Cox-Lewis process,
per unit of the age, with ``v`` the age. An event at a known time adds
``a + b v``, and the time an item was watched takes away the integral of
its exponential, which is convex. So the log-likelihood is concave in
``(a, b)``, and in the coefficients of a proportional intensity, which add
to ``a``. A count over an interval adds the log of such an integral, which
is not, so data with one are proven here only for a constant rate, whose
integral is its exponential times the time. Items that are in the data only
because they failed are not."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    cox_lewis_coordinates,
    crow_amsaa_coordinates,
    duane_coordinates,
    flat_of,
    in_the_set,
    with_coefficients,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.maximum_proof import prove
from surpyval.utils.own_law import family_of

_WHERE = "surpyval.recurrent.parametric."
#: By the module and the name of the class: a process of the user's own can
#: have any intensity.
_PROCESSES = {
    (_WHERE + "crow_amsaa", "CrowAMSAA"): crow_amsaa_coordinates,
    (_WHERE + "duane", "Duane"): duane_coordinates,
    (_WHERE + "cox_lewis", "CoxLewis"): cox_lewis_coordinates,
}


class _Windows(NamedTuple):
    """The stretches of age that were watched, each with one value of the
    covariates, and how many events each holds."""

    start: NDArray
    end: NDArray
    events: NDArray
    Z: NDArray
    #: Whether each event was at a known age, the end of its stretch.
    known: bool


def _windows_of(data: Any, Z: "ArrayLike | None") -> "_Windows | None":
    """The windows of ``data`` (an ``EventHistoryData``), with the
    covariates ``Z`` of its rows; ``None`` where an item is in the data
    because it failed."""
    split = data.split_for_nhpp_likelihood()
    if np.size(split["sel_to"]) or np.size(split["gap_to"]):
        return None
    parts = (
        ("x_o_prev", "x_o", "mask_o", 1.0),
        ("x_right_prev", "x_right", "mask_right", 0.0),
        ("x_left_prev", "x_left", "mask_left", split["n_left"]),
        ("x_i_l", "x_i_r", "mask_i", split["n_i"]),
    )
    end = [np.asarray(split[part[1]], dtype=float) for part in parts]
    if Z is None:
        covariates = np.zeros((sum(e.size for e in end), 0))
    else:
        rows = np.asarray(Z, dtype=float)
        covariates = np.vstack([rows[split[part[2]]] for part in parts])
    counted = np.r_[split["n_left"], split["n_i"]]
    return _Windows(
        np.concatenate([split[part[0]] for part in parts]),
        np.concatenate(end),
        np.concatenate(
            [np.broadcast_to(part[3], e.shape) for part, e in zip(parts, end)]
        ),
        covariates,
        not np.any(counted > 0),
    )


def prove_intensity(
    dist: Any,
    data: Any,
    params: ArrayLike,
    Z: "ArrayLike | None" = None,
    held: Sequence[int] = (),
) -> "tuple[NDArray, float | None] | None":
    """The parameters proven to maximise the likelihood of the process
    ``dist`` on ``data`` (an ``EventHistoryData``), from ``params``, where a
    search stopped, and the most that the log-likelihood can be below its
    maximum there: ``(params, gap)``.

    ``gap`` is ``None``, and the parameters as given, where the likelihood
    is concave and no maximum could be proven: there is none, but for
    likelihoods so flat that rounding hides it. The result is ``None`` where
    the likelihood is not known to be concave, and nothing can be said.

    ``dist`` is ``None`` for a constant rate, the first of the parameters.
    For a proportional intensity ``Z`` are the covariates of the rows, and
    ``params`` ends with their coefficients. ``held`` are the positions of
    the parameters that are not estimated (an aliased coefficient, at 0).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import CrowAMSAA
    >>> from surpyval.utils.intensity_proof import prove_intensity
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [3, 9, 14, 21, 25], [0, 0, 0, 0, 1]
    >>> data = handle_xicn(x, None, c, None)
    >>> params, gap = prove_intensity(CrowAMSAA, data, [5.0, 1.0])
    >>> model = CrowAMSAA.fit(x, c=c)
    >>> near = np.allclose(params, model.params, rtol=1e-3)
    >>> bool(near), bool(gap < 1e-6)
    (True, True)
    """
    windows = _windows_of(data, Z)
    return None if windows is None else _prove(dist, windows, params, held)


def prove_intensity_rows(
    dist: Any,
    rows: "dict[str, NDArray]",
    params: ArrayLike,
    held: Sequence[int] = (),
) -> "tuple[NDArray, float | None] | None":
    """:func:`prove_intensity` for covariates that change with time: the
    start-stop ``rows`` of a proportional intensity's ``fit_tvc``, each
    watched from ``xl`` to ``xr`` with its own covariates."""
    c = np.asarray(rows["c"])
    counted = np.where(c == 2, np.asarray(rows["n"], dtype=float), 0.0)
    windows = _Windows(
        np.asarray(rows["xl"], dtype=float),
        np.asarray(rows["xr"], dtype=float),
        np.where(c == 0, 1.0, counted),
        np.asarray(rows["Z"], dtype=float),
        not np.any(counted > 0),
    )
    return _prove(dist, windows, params, held)


def _prove(
    dist: Any, windows: _Windows, params: ArrayLike, held: Sequence[int]
) -> "tuple[NDArray, float | None] | None":
    """:func:`prove_intensity` on the ``windows`` watched."""
    params = np.asarray(params, dtype=float)
    held = list(held)
    base: "Coordinates | None" = cox_lewis_coordinates
    if dist is None:
        # A constant rate is a Cox-Lewis process that does not trend
        given = np.insert(params, 1, 0.0)
        given[0] = np.log(given[0])
        still = [1, *(i + 1 for i in held)]
    else:
        base = process_of(dist)
        given, still = params, held
        if not windows.known:
            return None
    if base is None or not np.all(np.isfinite(given)):
        return None
    where = with_coefficients(base, 2, given.size - 2, scaled=False)
    equations = [where.held[i](given[i]) for i in still if i in where.held]
    if len(equations) < len(still):
        return None
    flat = flat_of(given.size, equations)
    at = _derivatives(windows, where.positive != ())

    def fun(s: NDArray) -> "tuple[float, NDArray]":
        value, slope, _ = at(flat.up(s))
        return value, flat.A.T @ slope

    def inside(s: NDArray) -> bool:
        t = flat.up(s)
        return bool(np.all(np.isfinite(t))) and in_the_set(where.positive, t)

    with np.errstate(all="ignore"):
        proof = prove(
            fun,
            lambda s: flat.A.T @ at(flat.up(s))[2] @ flat.A,
            flat.down(np.asarray(where.to(given), dtype=float)),
            inside,
        )
        if not proof.holds:
            return params, None
        if not proof.moved:
            return params, proof.short_by
        values = np.array(where.back(flat.up(proof.at)), dtype=float)
        if dist is None:
            values = np.r_[np.exp(values[0]), values[2:]]
    values[held] = params[held]
    return values, proof.short_by


def held_by_the_model(
    proven: ArrayLike, held: ArrayLike, value: float, before: float
) -> bool:
    """Whether a proof of the parameters ``proven`` is one of the model's:
    ``held`` is what they are once through the scale that they were
    searched on, ``value`` the model's own negative log-likelihood there,
    and ``before`` where its search stopped.

    A Duane process that rises late has a ``b`` below the smallest number
    that a float holds, 1e-327 for a shape of 83 over 8,760 hours: its
    maximum is known, and no parameters are at it.

    Examples
    --------
    >>> from surpyval.utils.intensity_proof import held_by_the_model
    >>> held_by_the_model([83.0, 0.0], [83.0, 1e-12], 1e300, 4.9)
    False
    >>> held_by_the_model([1.5, 2e-3], [1.5, 2e-3], 4.9, 4.9)
    True
    """
    return bool(
        value < 1e300
        and value <= before + 1e-9 * max(abs(before), 1.0)
        and np.allclose(held, proven, rtol=1e-11, atol=0.0)
    )


def beyond_a_float(dist: Any, beyond: bool) -> "dict[str, str]":
    """What :func:`~surpyval.utils.no_maximum.warn_unverified` says of a fit
    of the process ``dist`` that is not proven, more than of any other: of a
    Duane process whose best ``b`` no float holds (``beyond``;
    :func:`held_by_the_model`), an age to the power of minus the shape."""
    process = process_of(dist) if beyond else None
    if process is crow_amsaa_coordinates:
        return {
            "reason": "its best alpha, the age by which one event is "
            "expected, is smaller than any number that can be stored, as the "
            "shape is next to 0",
            "advice": "fit Duane instead, the same law, whose parameters hold "
            "it",
        }
    if process is not duane_coordinates:
        return {}
    return {
        "reason": "its b, an age to the power of minus the shape, is too "
        "small for a float where events come late in the time watched",
        "advice": "fit CrowAMSAA instead, the same law with an age in the "
        "place of b",
    }


def process_of(dist: Any) -> "Coordinates | None":
    """The coordinates of the process ``dist``, one of the package's own;
    ``None`` for any other.

    Examples
    --------
    >>> from surpyval.recurrent import HPP, CoxLewis
    >>> from surpyval.utils.intensity_proof import process_of
    >>> process_of(CoxLewis) is None, process_of(HPP) is None
    (False, True)
    """
    family = family_of(dist) if is_own(dist) else None
    if family is None:
        return None
    return _PROCESSES.get((family.__module__, family.__name__))


def _derivatives(
    windows: _Windows, powers: bool
) -> Callable[[NDArray], "tuple[float, NDArray, NDArray]"]:
    """The log-likelihood in ``(a, b, *coefficients)``, less what does not
    depend on them, with its gradient and minus its second derivative: the
    sum of ``a + b v + gamma'Z`` over the events, less the integral of its
    exponential over ``v`` where each item was watched. ``v`` is the log of
    the age (``powers``) or the age."""
    start, end, count, Z, _ = windows
    with np.errstate(divide="ignore"):
        low, high = (np.log(start), np.log(end)) if powers else (start, end)
    # The events' own sums: their number, and those of their v and Z
    some = count > 0
    events = np.r_[
        count.sum(), count[some] @ high[some], count[some] @ Z[some]
    ]
    watched = end > start
    low, high, Z = low[watched], high[watched], Z[watched]
    if low.size:
        # A window that starts where the one before it ends, with the same
        # covariates, continues it (an item's, from failure to failure)
        goes_on = (low[1:] == high[:-1]) & np.all(Z[1:] == Z[:-1], axis=1)
        first = np.flatnonzero(np.r_[True, ~goes_on])
        low, high, Z = (
            low[first],
            high[np.r_[first[1:], low.size] - 1],
            Z[first],
        )

    def at(t: NDArray) -> "tuple[float, NDArray, NDArray]":
        b = float(t[1])
        # The integral over v is taken from the end where the exponential
        # is the larger: v = top - sign s
        top, sign = (high, 1.0) if b >= 0 else (low, -1.0)
        rows = np.column_stack([np.ones(top.size), top, Z])
        scale = np.exp(rows @ t)
        size, first, second = (
            scale * part for part in _tail_integrals(abs(b), high - low)
        )
        slope = events - size @ rows
        slope[1] += sign * float(first.sum())
        minus = rows.T @ (size[:, None] * rows)
        across = sign * (first @ rows)
        minus[1] -= across
        minus[:, 1] -= across
        minus[1, 1] += float(second.sum())
        return float(events @ t - size.sum()), slope, minus

    return at


def _tail_integrals(b: float, width: NDArray) -> "list[NDArray]":
    """The integrals of ``exp(-b s)``, ``s exp(-b s)`` and ``s^2 exp(-b
    s)`` for ``s`` from 0 to each ``width`` (it may be infinite), ``b`` at
    or above 0."""
    far = np.isinf(width)
    u = np.where(far, 1.0, b * width)
    # Their closed forms lose digits for a small u: by the series there
    near = u < 1.0
    small, large = np.where(near, u, 0.0), np.where(near, 1.0, u)
    fall = np.exp(-large)
    closed = [
        (1.0 - fall) / large,
        (1.0 - (1.0 + large) * fall) / large**2,
        (2.0 - (2.0 + 2.0 * large + large**2) * fall) / large**3,
    ]
    out = []
    for power, form in enumerate(closed, start=1):
        series, term = np.zeros(width.size), np.ones(width.size)
        for j in range(20):
            series = series + term / (j + power)
            term = term * -small / (j + 1)
        whole = float(max(power - 1, 1)) / b**power if b > 0 else np.inf
        over = np.where(far, 0.0, width) ** power
        out.append(np.where(far, whole, over * np.where(near, series, form)))
    return out
