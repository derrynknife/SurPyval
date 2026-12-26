"""What is proven of a one-sample fit by ``how="MPS"``, ``"MSE"``, ``"MPP"``
or ``"MOM"``, asked of the fitted model: whether its measure has a best answer
at all, and whether the fit is it.

The arguments are in ``fitters.spacings_proof``, ``fitters.offset_spacings``,
``fitters.squares_proof``, ``fitters.plot_proof`` and
``fitters.moments_proof``. This module only reads the model for them. The
existence is quick; the check of a Weibull, LogNormal or LogLogistic with an
offset by spacings takes about a second.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from .fitters import (
    moments_proof,
    offset_spacings,
    plot_proof,
    spacings_proof,
    squares_proof,
)

_NO_RULE = "SurPyval has no proof for this family and these options"
_AT_FIT = "proven when the model was fitted"


class Finding(NamedTuple):
    """What is proven of a fit."""

    #: ``"proven"`` (the fit is the best, to within ``gap``), ``"exists"``
    #: (there is a best answer; whether the fit is it is not known),
    #: ``"beaten"`` (``params`` are better, by ``by``), ``"none"`` (no answer
    #: is the best) or ``"not known"``
    status: str
    #: Whether there is a best answer; ``None``, not known
    maximum_exists: "bool | None"
    #: In the measure's own units: the log of the product of spacings, the
    #: sum of squares, the correlation of the plot (0 for a line, which is
    #: exact), and the squared distance between the moments
    gap: "float | None" = None
    by: "float | None" = None
    params: Any = None
    why: str = ""


def _held(model: Any) -> "dict[int, float] | None":
    """The parameters held at their values, by position; ``None`` where the
    model does not say (one restored from a dictionary)."""
    from .fitters.mle import _held_values

    info = getattr(model, "fitting_info", None)
    if not info or "fixed_idx" not in info:
        return None
    return _held_values(model)


def _params(model: Any) -> list:
    own = [float(p) for p in np.atleast_1d(model.params)]
    return [float(model.gamma), *own] if model.offset else own


def exists(model: Any) -> "tuple[bool | None, str]":
    """Whether the measure of a fitted ``model`` has a best answer:
    ``(True, why)``, ``(False, why)`` or ``(None, why)``, not known.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import exists
    >>> x = [3, 5, 8, 13]
    >>> [
    ...     exists(sp.Weibull.fit(x, how=how))[0]
    ...     for how in ("MPS", "MSE", "MPP", "MOM")
    ... ]
    [True, True, True, True]
    """
    found = check(model, slow=False)
    return found.maximum_exists, found.why


def check(model: Any, slow: bool = True) -> Finding:
    """What is proven of a fitted ``model``; without ``slow`` only what
    takes no longer than a small part of a fit.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import check
    >>> x = [11.0, 12.5, 14.0, 17.0, 21.0, 30.0]
    >>> found = check(sp.Weibull.fit(x, how="MPS", offset=True))
    >>> found.status, found.gap < 1e-6
    ('proven', True)
    """
    if model.method == "MPS":
        return _spacings(model, slow)
    if model.method == "MSE":
        return _squares(model)
    if model.method == "MPP":
        return _plot(model)
    if model.method == "MOM":
        return _moments(model)
    raise ValueError(f"no measure of its own is known for {model.method!r}")


def _said(known: "bool | None", why: str) -> Finding:
    status = {True: "exists", False: "none", None: "not known"}[known]
    return Finding(status, known, why=why)


def _spacings(model: Any, slow: bool) -> Finding:
    gap = getattr(model, "_spacings_gap", None)
    if gap is not None:
        return Finding("proven", True, gap=gap, why=_AT_FIT)
    held = _held(model)
    if held is None:
        return _said(None, "the model does not say what was held fixed")
    data = model.data
    rows = spacings_proof.spacings_of(data["x"], data["c"], data["n"])
    window = (model.tl, model.tr)
    offset = bool(model.offset)
    known, why = spacings_proof.best_exists(
        model.dist, rows, offset, held, window
    )
    if known is False:
        why = f"the product keeps rising towards {why}"
    if slow and known is None and not offset:
        proof = spacings_proof.prove_in_window(
            model.dist, rows, model.params, window, held
        )
        if proof is not None and proof.holds and not proof.moved:
            return Finding(
                "proven", True, gap=proof.short_by, why="it is concave"
            )
    free = offset and not held and not np.any(np.isfinite(window))
    if known is not None or not (free and slow):
        return _said(known, why)
    params = _params(model)
    found = offset_spacings.best_offset(model.dist, rows, params)
    if found is None:
        return _said(None, _NO_RULE)
    if found.short_by is None:
        return _said(found.exists, found.reason)
    if found.better is not None:
        return Finding(
            "beaten",
            found.exists,
            by=found.short_by,
            params=found.better,
            why="another offset spaces the data more evenly",
        )
    return Finding(
        "proven",
        found.exists,
        gap=found.short_by,
        why="by a ceiling over every offset",
    )


def _squares(model: Any) -> Finding:
    from .fitters.mse import plotted_points

    gap = getattr(model, "_squares_gap", None)
    if gap is not None:
        return Finding("proven", True, gap=gap, why=_AT_FIT)
    held = _held(model)
    if held is None or held or model.offset:
        return _said(None, _NO_RULE)
    data = model.data
    x, p = plotted_points(data["x"], data["c"], data["n"], data["t"])
    reached = float(np.sum((model.dist.ff(x, *model.params) - p) ** 2))
    known, why = squares_proof.best_exists(model.dist, x, p, reached)
    if known is False:
        return _said(False, f"the squares keep falling towards {why}")
    if x.size:
        found = squares_proof.least_squares_ceiling(
            model.dist, x, p, model.params
        )
        if found is not None and found.short_by is not None:
            if found.better is None:
                return Finding("proven", known, gap=found.short_by, why=why)
            return Finding(
                "beaten",
                known,
                by=found.short_by,
                params=found.better,
                why="another member is nearer the points",
            )
    return _said(known, why)


def _plot(model: Any) -> Finding:
    from .fitters.mpp import _offset_cap, plotted_points

    gap = getattr(model, "_plot_gap", None)
    if gap is not None:
        why = _AT_FIT if model.offset else "a line by least squares is exact"
        return Finding("proven", True, gap=gap, why=why)
    if hasattr(model.dist, "mpp"):
        return _said(
            None,
            "the best line crosses 0 after the first failure, and the offset "
            "is held just before that: the nearer the better",
        )
    if "heuristic" not in (getattr(model, "fitting_info", None) or {}):
        return _said(None, "the model does not say how it was plotted")
    data = model.data
    _, x, y = plotted_points(model)
    found = plot_proof.straightest(
        model.dist, x, y, float(model.gamma), _offset_cap(data["x"], data["c"])
    )
    if found is None:
        return _said(None, _NO_RULE)
    return _said(found.exists, found.reason)


def _moments(model: Any) -> Finding:
    from .fitters.mom import _MATCHED

    held = _held(model)
    if held is None or held:
        return _said(None, _NO_RULE)
    x = np.repeat(model.data["x"], np.asarray(model.data["n"], dtype=int))
    known, why = moments_proof.solution_exists(
        model.dist, x, bool(model.offset)
    )
    res = getattr(model, "res", None)
    off = 0.0 if res is None else float(res.fun)
    if known and off <= _MATCHED:
        return Finding("proven", True, gap=off, why=why)
    return _said(known, why)
