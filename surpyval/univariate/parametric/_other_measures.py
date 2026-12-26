"""What is proven of a one-sample fit by ``how="MPS"``, ``"MSE"``, ``"MPP"``
or ``"MOM"``, for ``model.maximum_exists`` and ``model.maximum_check()``
(``utils.maximum_check``, whose table names these functions).

The arguments are in ``fitters.spacings_proof``, ``fitters.offset_spacings``,
``fitters.squares_proof``, ``fitters.plot_proof`` and
``fitters.moments_proof``. This module only reads the model for them. What a
fit proves as it is made is on the model already (``_proof``), and is not
asked again.

A gap is in the measure's own units: the log of the product of spacings, the
sum of squares, the correlation of the plot (0 for a line, which is exact), and
the squared distance between the moments.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .fitters import (
    moments_proof,
    offset_spacings,
    spacings_proof,
    squares_proof,
)

_NO_RULE = "SurPyval has no proof for this family and these options"


def _held(model: Any) -> "dict[int, float] | None":
    """The parameters held at their values, by position; ``None`` where the
    model does not say (one restored from a dictionary)."""
    from .fitters.mle import _held_values

    info = getattr(model, "fitting_info", None)
    if not info or "fixed_idx" not in info:
        return None
    return _held_values(model)


def _said(known: "bool | None", why: str) -> MaximumCheck:
    if known is None:
        return MaximumCheck.not_known(why)
    return MaximumCheck.exists(why) if known else MaximumCheck.none(why)


def data_have_one(
    dist: Any, surv_data: Any, how: str, offset: bool, fixed: "dict | None"
) -> bool:
    """Whether data are proven to have a best answer, and not a whole line of
    them, by ``how``, ``"MPS"`` or
    ``"MSE"``, before they are fitted.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     data_have_one,
    ... )
    >>> data = sp.SurpyvalData([1.0, 1.0, 2.0], c=[0, 0, 1])
    >>> data_have_one(sp.Weibull, data, "MPS", False, None)
    True
    """
    x, c, n = surv_data.x, surv_data.c, surv_data.n
    if how == "MPS":
        if np.any(np.asarray(c) == 2):
            return False
        held = {dist.param_map.get(k): v for k, v in (fixed or {}).items()}
        if None in held or offset and fixed:
            return False
        window = (float(surv_data.tl[0]), float(surv_data.tr[0]))
        rows = spacings_proof.spacings_of(x, c, n)
        known, many = spacings_proof.best_exists(
            dist, rows, offset, held, window
        )
        return bool(known and not many)
    from .fitters.mse import plotted_points

    if offset or fixed:
        return False
    points = plotted_points(x, c, n, surv_data.t)
    return bool(squares_proof.best_exists(dist, *points)[0])


# -- spacings ----------------------------------------------------------------


def _rows(model: Any) -> spacings_proof.Spacings:
    data = model.data
    return spacings_proof.spacings_of(data["x"], data["c"], data["n"])


def _with_offset(model: Any) -> list:
    return [float(model.gamma), *(float(p) for p in model.params)]


def spacings_exist(model: Any) -> Existence:
    """Whether a fit by spacings has a best answer.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     spacings_exist,
    ... )
    >>> spacings_exist(sp.Gamma.fit([3, 5, 8, 13], how="MPS")).exists
    True
    """
    held = _held(model)
    if held is None:
        return Existence(None, "the model does not say what was held fixed")
    rows, window = _rows(model), (model.tl, model.tr)
    offset = bool(model.offset)
    known, why = spacings_proof.best_exists(
        model.dist, rows, offset, held, window
    )
    if known is False:
        return Existence(False, f"the product keeps rising towards {why}")
    if known is None and _free_offset(model, held):
        if offset_spacings.beats_the_limit(
            model.dist, rows, _with_offset(model)
        ):
            return Existence(
                True,
                "the fit spaces the data better than any law that the "
                "family tends to",
            )
    return Existence(known, why)


def _free_offset(model: Any, held: dict) -> bool:
    window = np.isfinite([model.tl, model.tr])
    return bool(model.offset) and not held and not np.any(window)


def check_spacings(model: Any) -> MaximumCheck:
    """The slower proof of a fit by spacings: a ceiling over every offset,
    about a second.

    Examples
    --------
    >>> import surpyval as sp
    >>> x = [11.0, 12.5, 14.0, 17.0, 21.0, 30.0]
    >>> model = sp.Weibull.fit(x, how="MPS", offset=True)
    >>> model.maximum_exists, model.maximum_check().status
    (True, 'proven')
    """
    known = spacings_exist(model)
    held = _held(model)
    if held is None or known.exists is False:
        return _said(*known)
    rows = _rows(model)
    if not model.offset:
        proof = spacings_proof.prove_in_window(
            model.dist, rows, model.params, (model.tl, model.tr), held
        )
        if proof is not None and proof.holds and not proof.moved:
            return MaximumCheck.proven(
                float(proof.short_by or 0.0), "it is concave"
            )
        return _said(*known)
    if not _free_offset(model, held):
        return _said(*known)
    params = _with_offset(model)
    found = offset_spacings.best_offset(model.dist, rows, params)
    if found is None:
        return _said(*known)
    if found.short_by is None:
        return _said(found.exists, found.reason)
    if found.better is not None:
        # (more than PROVEN_WITHIN better, by the ceiling's own arithmetic)
        by = _spaced(model, found.better) - _spaced(model, params)
        if by > 0:
            return MaximumCheck.beaten(
                found.better, by, "another offset spaces the data better"
            )
    if found.better is not None or not found.short_by <= 2 * PROVEN_WITHIN:
        return _said(found.exists, "the fit is not within 2e-6 of the best")
    return MaximumCheck.proven(
        found.short_by, "by a ceiling over every offset", exists=found.exists
    )


def _spaced(model: Any, params: Any) -> float:
    """The log of the product of spacings, with the offset first."""
    data = model.data
    value = model.dist.neg_mean_D(
        data["x"] - params[0],
        data["c"],
        data["n"],
        -np.inf,
        np.inf,
        *params[1:],
    )
    return -float(value) * float(np.sum(data["n"]))


# -- least squares -----------------------------------------------------------


def _points(model: Any) -> "tuple[Any, Any]":
    from .fitters.mse import plotted_points

    data = model.data
    return plotted_points(data["x"], data["c"], data["n"], data["t"])


def _squares(model: Any, points: "tuple[Any, Any]", params: Any) -> float:
    x, p = points
    return float(np.sum((model.dist.ff(x, *params) - p) ** 2))


def squares_exist(model: Any) -> Existence:
    """Whether a least-squares fit has a best answer.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     squares_exist,
    ... )
    >>> squares_exist(sp.Gamma.fit([3, 5, 8, 13], how="MSE")).exists
    True
    """
    held = _held(model)
    if held is None or held or model.offset:
        return Existence(None, _NO_RULE)
    points = _points(model)
    known, why = squares_proof.best_exists(
        model.dist, *points, _squares(model, points, model.params)
    )
    if known is False:
        why = f"the squares keep falling towards a law with {why}"
    return Existence(known, why)


def check_squares(model: Any) -> MaximumCheck:
    """The proof of a least-squares fit to more points than are looked at as
    it is made."""
    known = squares_exist(model)
    held = _held(model)
    if known.exists is False or held is None or held or model.offset:
        return _said(*known)
    points = _points(model)
    found = squares_proof.least_squares_ceiling(
        model.dist, *points, model.params
    )
    if found is None or found.short_by is None:
        return _said(*known)
    value = _squares(model, points, model.params)
    if squares_proof.is_the_least(found, value):
        if known.exists and known.why:
            # (nearly as good as the best, but at a law that is no member)
            return _said(*known)
        if known.exists is None:
            # (the squares may fall by less than that without end)
            return MaximumCheck.not_known(
                f"no member's sum of squares is lower by more than "
                f"{found.short_by:.2g}, but whether one is the lowest is "
                f"open: {known.why}"
            )
        return MaximumCheck.proven(
            found.short_by, "by a bound on every member of the family"
        )
    if found.better is None:
        return _said(*known)
    by = value - _squares(model, points, found.better)
    if not by > 0:
        return _said(*known)
    return MaximumCheck.beaten(
        found.better, by, "another member is nearer the points"
    )


# -- moments -----------------------------------------------------------------


def moments_exist(model: Any) -> Existence:
    """Whether some member has the sample's moments.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     moments_exist,
    ... )
    >>> moments_exist(sp.Weibull.fit([3, 5, 8, 13], how="MOM")).exists
    True
    """
    if model.method == "MOM" and hasattr(model, "data"):
        info = getattr(model, "fitting_info", None) or {}
        if "fixed_idx" in info and not info["fixed_idx"]:
            n = np.asarray(model.data["n"], dtype=int)
            return Existence(
                *moments_proof.solution_exists(
                    model.dist,
                    np.repeat(model.data["x"], n),
                    bool(model.offset),
                )
            )
    return Existence(None, _NO_RULE)


def check_moments(model: Any) -> MaximumCheck:
    """The proof of a fit by moments: how far its own are from the
    sample's."""
    from .fitters.mom import _MATCHED

    known = moments_exist(model)
    res = getattr(model, "res", None)
    off = 0.0 if res is None else float(res.fun)
    if known.exists and off <= _MATCHED:
        return MaximumCheck.proven(off, known.why)
    return _said(*known)
