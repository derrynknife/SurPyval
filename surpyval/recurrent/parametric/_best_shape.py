"""The best curve of an intensity model among many shapes, to start a
search from.

A curve ``c F(t)`` has an amplitude ``c``, best at a value that the data
give at once, and a shape. The models here have one shape parameter each,
so all of their curves can be looked over, one shape at a time, from a
straight line (or parabola) to one that levels off within a tiny part of
the time watched. A search from the best of them cannot stop at a lower
peak, nor run past a peak to the edge of the parameters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

#: How soon the curves looked at bend: the last time in the data over the
#: time in which one does, four to a decade. (Below the first a curve is a
#: straight line to 1e-5.)
_BENDS = 10.0 ** np.arange(-5.0, 12.01, 0.25)


def _shapes(kind: str, last: float) -> list[tuple]:
    """The model ``kind``'s parameters at each shape, the amplitude at 1,
    for data that run to ``last``; none for a model that this module does
    not know, or with two shape parameters (``InflectionS``)."""
    if kind in ("GoelOkumoto", "YamadaDelayedS"):
        return [(1.0, b / last) for b in _BENDS]
    if kind == "RayleighDefects":
        return [(1.0, last / b) for b in _BENDS]
    if kind == "MusaOkumoto":
        return [(b / last, 1.0) for b in _BENDS]
    return []


def likeliest_shape(fitter: Any, data: Any) -> tuple | None:
    """``(log-likelihood, parameters)`` of the most likely of the curves
    looked at; ``None`` for a model with no such grid, or right-truncated
    data (the best amplitude is then not known at once). ``fitter`` is the
    model or one on another clock (``EffortClock``).

    Examples
    --------
    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent.parametric._best_shape import likeliest_shape
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn(
    ...     [1, 2, 4, 9, 20], c=[0, 0, 0, 0, 1], as_recurrent_data=True
    ... )
    >>> value, params = likeliest_shape(GoelOkumoto, data)
    >>> params.round(3)
    array([4.015, 0.281])
    """
    from ._change_point_region import _AMPLITUDE, _kind

    kind = _kind(getattr(fitter, "base", fitter))
    s = data.split_for_nhpp_likelihood()
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None

    def joined(*keys: str) -> npt.NDArray:
        return np.concatenate([np.asarray(s[k], dtype=float) for k in keys])

    start = joined("x_o_prev", "x_right_prev", "x_left_prev", "x_i_l")
    end = joined("x_o", "x_right", "x_left", "x_i_r")
    events = np.size(s["x_o"]) + np.sum(s["n_left"]) + np.sum(s["n_i"])
    neg_ll = fitter.create_negll_func(data)
    best = None
    with np.errstate(all="ignore"):
        last = float(np.max(fitter._curve_times(end)))
        for shape in _shapes(kind, last):
            expected = np.sum(fitter.cif(end, *shape))
            expected -= np.sum(fitter.cif(start, *shape))
            params = _AMPLITUDE[kind][1](np.array(shape), events / expected)
            value = -float(neg_ll(np.array(params)))
            if np.isfinite(value) and (best is None or value > best[0]):
                best = value, np.array(params, dtype=float)
    return best
