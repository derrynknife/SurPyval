"""The best curve of an intensity model among many shapes, to start a
search from.

A curve ``c F(t)`` has an amplitude ``c``, best at a value that the data
give at once, and a shape. The models here have one shape parameter each,
so all of their curves can be looked over, one shape at a time, from a
straight line (or parabola) to one that levels off within a tiny part of
the time watched. A search from the best of them cannot stop at a lower
peak, nor run past a peak to the edge of the parameters. ``InflectionS``
has two, and is looked over along some lines of them, for a least squares
fit (its likelihood has a search of its own, ``_inflection_region``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

#: The shapes looked at first, as powers of 10, eight to a decade (a dip of
#: the Rayleigh model's was lost between four): how soon
#: a curve bends (the last time in the data over the time in which it does;
#: below the first a curve is a straight line to 1e-5), the powers of a
#: power law, and the e-folds of a rising Cox-Lewis rate up to the last
#: time (past 700 of them the model's own curve overflows).
_BENDS = np.arange(-5.0, 12.01, 0.125)
_POWERS = np.arange(-4.0, 3.01, 0.125)
_RISES = np.arange(-5.0, 2.81, 0.125)
#: The lines looked along for ``InflectionS``: ``psi`` held (0 is
#: Goel-Okumoto), and the time of the inflection held, as a share of the
#: last time, along which a rise steepens there (``psi = exp(b t)``).
_PSI = (-0.99, -0.8, 0.0, 4.0, 40.0)
_INFLECTIONS = (0.03, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
#: How many of the dips seen among them are followed to the bottom before
#: one is chosen: two can be as low as each other to within the grid.
_DIPS = 4


def _shapes(kind: str, last: float) -> list[tuple[Callable, npt.NDArray]]:
    """The model ``kind``'s shapes, for data that run to ``last``: its
    parameters at a shape ``u``, and the grid of ``u``. Empty for a model
    that this module does not know. The amplitude is 1 at first, or for the
    power laws and a rising rate about 1 at the last time."""
    if kind in ("GoelOkumoto", "YamadaDelayedS"):
        return [(lambda u: (1.0, 10.0**u / last), _BENDS)]
    if kind == "RayleighDefects":
        return [(lambda u: (1.0, last / 10.0**u), _BENDS)]
    if kind == "MusaOkumoto":
        return [(lambda u: (10.0**u / last, 1.0), _BENDS)]
    if kind == "CrowAMSAA":
        return [(lambda u: (last, 10.0**u), _POWERS)]
    if kind == "Duane":
        return [(lambda u: (10.0**u, last ** -(10.0**u)), _POWERS)]
    if kind == "CoxLewis":
        return [
            (lambda u: (0.0, -(10.0**u) / last), _BENDS),
            (lambda u: (-(10.0**u), 10.0**u / last), _RISES),
        ]
    if kind == "InflectionS":
        return [
            (lambda u, psi=psi: (1.0, 10.0**u / last, psi), _BENDS[::2])
            for psi in _PSI
        ] + [
            (
                lambda u, m=m: (1.0, 10.0**u / last, np.exp(10.0**u * m)),
                _RISES[::2],
            )
            for m in _INFLECTIONS
        ]
    return []


def _least(
    fitter: Any, last: float, times: Callable, loss: Callable
) -> tuple[float, npt.NDArray] | None:
    """The least ``loss(params)`` over the shapes of ``fitter``'s curve,
    each with its amplitude multiplied by ``times(params)``, and those
    parameters; ``None`` for a model with no shapes here. ``fitter`` is a
    model, or one on another clock with no parameter of its own
    (``EffortClock``)."""
    from ._change_point_region import _AMPLITUDE, _kind

    kind = _kind(getattr(fitter, "base", fitter))
    known = _AMPLITUDE.get(kind)
    dips: list[tuple] = []

    def at(u: float, shape: Callable) -> tuple[float, npt.NDArray]:
        assert known is not None
        params = np.array(shape(u), dtype=float)
        params = np.array(known[1](params, times(params)), dtype=float)
        value = float(loss(params)) if np.all(np.isfinite(params)) else np.inf
        return (value if np.isfinite(value) else np.inf), params

    with np.errstate(all="ignore"):
        for shape, grid in _shapes(kind, last):
            if len(shape(0.0)) != len(fitter.parameter_names):
                return None
            values = np.array([at(u, shape)[0] for u in grid])
            around = np.pad(values, 1, constant_values=np.inf)
            low = (values <= around[:-2]) & (values <= around[2:])
            for k in np.flatnonzero(low & np.isfinite(values)).tolist():
                ends = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
                dips.append((values[k], float(grid[k]), ends, shape))
        found = []
        for _, u, ends, shape in sorted(dips, key=lambda d: d[0])[:_DIPS]:
            res = minimize_scalar(
                lambda v, shape=shape: at(v, shape)[0],
                bounds=ends,
                method="bounded",
                options={"xatol": 1e-4},
            )
            found += [at(u, shape), at(float(res.x), shape)]
    return min(found, key=lambda f: f[0]) if found else None


def closest_shape(
    fitter: Any, q: npt.NDArray, mcf: npt.NDArray
) -> tuple[float, npt.NDArray] | None:
    """``(squared error, parameters)`` of the closest curve to ``mcf``, at
    the times ``q``, over every shape; ``None`` for a model with no shapes
    here (:func:`_least`).

    Examples
    --------
    An early event and two later ones: the closest curve passes through the
    first of them, at 1, and is level after it.

    >>> import numpy as np
    >>> from surpyval.recurrent import YamadaDelayedS
    >>> from surpyval.recurrent.parametric._best_shape import closest_shape
    >>> q, mcf = np.array([0.01, 1.65, 2.57, 5.57]), np.array([1, 2, 3, 3])
    >>> error, params = closest_shape(YamadaDelayedS, q, mcf)
    >>> round(error, 3), YamadaDelayedS.cif(q, *params).round(2)
    (0.667, array([1.  , 2.67, 2.67, 2.67]))
    """

    from ._inflection_cover import closest

    both = closest(fitter, q, mcf)
    if both is not None:
        return both

    def times(params: npt.NDArray) -> float:
        # (the MCF's regression on the curve, through the origin)
        curve = np.asarray(fitter.cif(q, *params), dtype=float)
        return float(np.sum(curve * mcf) / np.sum(curve**2))

    return _least(
        fitter,
        float(np.max(fitter._curve_times(q))),
        times,
        lambda params: np.sum((fitter.cif(q, *params) - mcf) ** 2),
    )


def likeliest_shape(
    fitter: Any, data: Any
) -> tuple[float, npt.NDArray] | None:
    """``(log-likelihood, parameters)`` of the most likely curve over every
    shape; ``None`` for a model with no shapes here (:func:`_least`), for
    ``InflectionS`` (``_inflection_region.most_likely``), and on
    right-truncated data (the best amplitude is then not known at once).

    Examples
    --------
    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent.parametric._best_shape import likeliest_shape
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [1, 2, 4, 9, 20], [0, 0, 0, 0, 1]
    >>> data = handle_xicn(x, c=c, as_recurrent_data=True)
    >>> value, params = likeliest_shape(GoelOkumoto, data)
    >>> params.round(2), GoelOkumoto.fit(x, c=c).params.round(2)
    (array([4.03, 0.24]), array([4.03, 0.24]))
    """
    from ._change_point_region import _kind

    s = data.split_for_nhpp_likelihood()
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None
    if _kind(getattr(fitter, "base", fitter)) == "InflectionS":
        return None

    def joined(*keys: str) -> npt.NDArray:
        return np.concatenate([np.asarray(s[k], dtype=float) for k in keys])

    start = joined("x_o_prev", "x_right_prev", "x_left_prev", "x_i_l")
    end = joined("x_o", "x_right", "x_left", "x_i_r")
    events = np.size(s["x_o"]) + np.sum(s["n_left"]) + np.sum(s["n_i"])

    def times(params: npt.NDArray) -> float:
        # (the events seen over those the curve expects)
        rise = fitter.cif(end, *params) - fitter.cif(start, *params)
        return float(events / np.sum(rise))

    best = _least(
        fitter,
        float(np.max(fitter._curve_times(end))),
        times,
        fitter.create_negll_func(data),
    )
    return None if best is None else (-best[0], best[1])
