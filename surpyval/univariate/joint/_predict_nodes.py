r"""Where a prediction's integrals are taken (#2234).

A prediction averages ``exp(-H(t | b))``, times the density of the item's
readings and of the prior, over the item's varying path parameters ``b``.
The adaptive Gauss-Hermite grid (:meth:`._likelihood.Model.
prediction_nodes`) is centred and scaled at the integrand's own peak, and is
exact where the integrand is a normal's times a polynomial. Where the marker
acts strongly it is neither: the survival cuts the normal off, over a
distance of one over the hazard's slope, and a rule of that shape follows
the cut slowly. With a slope of 3 (the log of the cumulative hazard, per
standard deviation of the parameters) its 15 points are 7% off in a small
chance of failure.

Such a cut is across one direction, the hazard's slope in ``b``. So there

- along that direction the rule is the trapezoid's in ``v``, over the range
  in which the integrand is not negligible, at the distances ``c + w
  sinh(v)`` from the mode: ``c`` is where the cumulative hazard is 1 (the
  cut), and ``w`` a few times its width, one over the slope. The points are
  close together at the cut and spread out away from it, so a steeper slope
  takes few more (some 45 at a slope of 1.1, 150 at 3,000);
- across it, where the hazard is level, it is the Gauss-Hermite grid still.

An item's slope is taken in the parameters' scale given its readings, which
tell it more closely than the prior does. Below :data:`STEEP` the grid is
kept, to the last bit.

The hazard is integrated over age by 15 points (``GL_NODES``), which is off
by 1e-3 where its log rises by 24 on the way (and by 1e-6 at most where it
falls). Where it rises by more than :data:`SPLIT_FROM` the interval is split
into pieces of at most :data:`RISE`, as it is split at a lag
(``PathFunction.cuts``).

Beyond five varying parameters there is no grid, and a prediction is
Laplace's approximation. That is off by more than 0.1% from a slope of
:data:`LAPLACE_STEEP` or so, and says so (:func:`_warn_rough`).
"""

from __future__ import annotations

import copy
import dataclasses
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

from ._likelihood import (
    JointArrays,
    Model,
    _path_params,
    _whitened_objective,
    cause_thetas,
    continued_modes,
    gh_grid,
    lifetime_functions,
    log_integrand,
    numeric_theta,
    predictor,
)

#: The slope from which the steep rule is used, by the number of varying
#: parameters: where the grid's error in a chance of failure is about 1e-6
#: (15 points a parameter for one and two, 9 for three, 7 beyond).
STEEP = {1: 1.1, 2: 1.1, 3: 0.8, 4: 0.65, 5: 0.65}
#: The points across the slope, a parameter.
ACROSS = {1: 1, 2: 9, 3: 7, 4: 5, 5: 5}
#: The step of ``v`` along it, at most, and ``w`` times the slope.
STEP = 0.15
WIDTH = 2.5
#: The points are no further apart than this at the mode, where the normal
#: is, however far from it the cut is.
AT_MODE = 0.5
#: The slope from which Laplace's approximation is off by more than 0.1%
#: in a chance of failure (1e-3 at 0.3, 7e-3 at 0.5, 9e-2 at 1).
LAPLACE_STEEP = 0.3
#: The integrand is left out where it is below its peak by this, in logs.
DROP = 34.0
#: The log weight of a node that only fills its row up: the integrand is 0
#: there against the others', and its differences are still numbers.
NOTHING = -1e4
#: The rise of the log hazard along the ages from which their integral is
#: split: its 15 points are within 2e-5 up to here.
SPLIT_FROM = 12.0
#: The rise over a piece, at most (within 1e-6).
RISE = 8.0
#: The most pieces.
PIECES = 32
#: The log of a cumulative hazard past which the survival is nothing: how
#: steeply it came there is of no matter.
GONE = 4.0


def placed(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    steep_at: npt.NDArray | None = None,
    warn: bool = True,
) -> tuple[Model, Any]:
    """``(model, nodes)`` for the integrals of items still running at the
    ages ``t`` with their readings: ``model`` with its age integral split
    where it needs to be, and the nodes. ``steep_at``: the ages whose
    cumulative hazard the integrand is multiplied by a function of, where
    not ``t`` (the chance of failing by each age, on the density at
    ``t``). ``warn``: say so where the integrals may still be more than
    0.1% out."""
    theta = numeric_theta(theta)
    later = t if steep_at is None else steep_at

    def at_modes(model: Model) -> tuple:
        return continued_modes(
            theta, model.layout, model.path, arrays, t, model.centre
        )

    mode, root = at_modes(model)
    cuts = _cuts(theta, model, arrays, mode, root, later)
    if cuts:
        path = copy.copy(model.path)
        path.cuts = tuple(sorted({*path.cuts, *cuts}))
        model = dataclasses.replace(model, path=path)
        mode, root = at_modes(model)
    nodes = model.prediction_nodes(mode, root, theta, arrays, t)
    q = model.layout.q
    if q:
        C, slope, log_H = _slopes(theta, model, arrays, later, mode)
        steepness = np.linalg.norm(slope, axis=1)
        steep = np.isfinite(steepness)
        if not isinstance(nodes, tuple):
            if warn and np.any(steepness[steep] > LAPLACE_STEEP):
                _warn_rough()
            return model, nodes
        steep &= steepness > STEEP[q]
        if steep.any():
            nodes = _steep(
                theta, model, arrays, t, mode, nodes, C, slope, log_H, steep
            )
    return model, nodes


def _warn_rough() -> None:
    """Say that a prediction may be more than 0.1% out, and what to do."""
    warnings.warn(
        "A prediction of this joint model may be more than 0.1% out: it "
        "averages over more than five varying path parameters by Laplace's "
        "approximation, which is rough where the marker acts strongly. Fit "
        "with fewer varying parameters (varying=), which are integrated on "
        "a grid.",
        stacklevel=caller_stacklevel(),
    )


def _cuts(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    mode: npt.NDArray,
    root: npt.NDArray,
    t: npt.NDArray,
) -> list[float]:
    """The ages to split the hazard's integral at, so that the marker's
    part of its log rises by at most :data:`RISE` or so between two of
    them. For the rows where it rises by more than :data:`SPLIT_FROM` in
    all, at the mode or three standard deviations either way along a
    column of its root, on a path the item may still be running on
    (:data:`GONE`); no cut for the others, and most often for none."""
    q = mode.shape[1]
    # each row's ages, in sixteenths of its last
    ages = t[:, None] * np.linspace(0.0, 1.0, 17)[1:]
    steps = 3.0 * np.concatenate([np.zeros((1, q)), np.eye(q), -np.eye(q)])
    b = mode[:, None, :] + np.einsum("nij,kj->nki", root, steps)
    params = np.asarray(_path_params(theta, model.layout, arrays.Z, b))
    pieces = np.zeros(len(t))
    with np.errstate(all="ignore"):
        running = _log_hazard_at(theta, model, arrays, b, t) < GONE
        for th in cause_thetas(theta, model.layout):
            eta = np.asarray(
                predictor(th, model.path, params, ages, model.centre)
            )
            total = eta - np.minimum.accumulate(eta, axis=-1)
            climbs = running & (np.max(total, axis=-1) > SPLIT_FROM)
            rise = 16.0 * np.max(np.diff(eta, axis=-1), axis=-1) / RISE
            pieces = np.maximum(
                pieces, np.max(np.where(climbs, rise, 0.0), axis=1)
            )
    rows = pieces > 1.0
    if not rows.any():
        return []
    last = float(np.max(t[rows]))
    apart = float(np.min(t[rows] / np.ceil(pieces[rows])))
    count = int(min(np.ceil(last / apart), PIECES))
    return (last * np.arange(1, count) / count).tolist()


def _log_hazard_at(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    b: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The log of the cumulative hazard to ``t``, of every cause, at the
    nodes ``b`` ``(N, K, q)``."""
    cumhaz = lifetime_functions(model.layout)[0]
    params = _path_params(theta, model.layout, arrays.Z, b)
    each = [
        np.asarray(cumhaz(th, model.path, params, arrays, t, model.centre))
        for th in cause_thetas(theta, model.layout)
    ]
    return np.logaddexp.reduce(each, axis=0)


def _slopes(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``(C, slope, log_H)`` of each item: the scale ``C`` ``(N, q, q)`` of its
    varying parameters given its readings (the hazard left out), and the
    slope ``(N, q)`` of the log of its cumulative hazard to ``t`` at the
    mode, in that scale, and that log there."""
    layout = model.layout
    N, q = mode.shape
    V = list(layout.varying)
    L = theta["L"]
    mean = theta["mu"][V][None, :] + arrays.Z @ theta["Delta"][V].T
    none = np.zeros(N)
    with np.errstate(all="ignore"):
        z = np.linalg.solve(L, (mode - mean).T).T
        curvature = _whitened_objective(
            theta,
            layout,
            model.path,
            arrays,
            mean,
            none,
            none,
            model.centre,
            True,
            None,
        )(z)[3]
        C = L @ np.swapaxes(np.linalg.inv(np.linalg.cholesky(curvature)), 1, 2)
        h = 1e-3
        around = np.concatenate([np.eye(q), -np.eye(q), np.zeros((1, q))]) * h
        log_H = _log_hazard_at(
            theta,
            model,
            arrays,
            mode[:, None, :] + np.einsum("nij,kj->nki", C, around),
            t,
        )
        slope = (log_H[:, :q] - log_H[:, q:-1]) / (2 * h)
        return C, slope, log_H[:, -1]


def _steep(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
    nodes: tuple,
    C: npt.NDArray,
    slope: npt.NDArray,
    log_H: npt.NDArray,
    steep: npt.NDArray,
) -> tuple:
    """``nodes`` with those of the ``steep`` items replaced (module
    docstring), by their :func:`_slopes`; the others' are as they were,
    their rows filled up where the steep ones have more nodes."""
    N, q = mode.shape
    rows = np.flatnonzero(steep)
    sub = arrays.take(rows)
    at, C, slope = mode[rows], C[rows], slope[rows]
    # The first axis along the slope, the others across it
    Q = np.linalg.qr(
        np.concatenate(
            [slope[:, :, None], np.broadcast_to(np.eye(q), (len(rows), q, q))],
            axis=2,
        )
    )[0]
    axes = C @ Q
    along = axes[:, :, 0]

    def height(a: npt.NDArray) -> npt.NDArray:
        """The log integrand ``(n, K)`` at distances ``a`` along it."""
        b = at[:, None, :] + a[:, :, None] * along[:, None, :]
        with np.errstate(all="ignore"):
            v = np.asarray(
                log_integrand(
                    theta,
                    model,
                    sub,
                    (b, np.zeros(a.shape)),
                    t[rows],
                    np.zeros(len(rows)),
                    True,
                )
            )
        return np.where(np.isnan(v), -np.inf, v)

    low, high = _ends(height, len(rows))
    # (the first axis is the slope's own way, up or down)
    steepness = np.sum(slope[:, None, :] @ Q[:, :, :1], axis=(1, 2))
    centre = np.clip(-log_H[rows] / steepness, low, high)
    width = WIDTH / np.abs(steepness)
    first = np.arcsinh((low - centre) / width)
    span = np.arcsinh((high - centre) / width) - first
    step = np.minimum(STEP, AT_MODE / np.hypot(width, centre))
    count = int(np.ceil(np.max(span / step))) + 1
    v = first[:, None] + span[:, None] * np.linspace(0.0, 1.0, count)
    a = centre[:, None] + width[:, None] * np.sinh(v)
    log_step = np.log(width * span / (count - 1))[:, None] + np.log(np.cosh(v))
    x, logw = (
        gh_grid(q - 1, ACROSS[q], model.prune)
        if q > 1
        else (np.zeros((1, 0)), np.zeros(1))
    )
    across = np.sqrt(2.0) * np.einsum("nij,kj->nki", axes[:, :, 1:], x)
    b = (
        at[:, None, None, :]
        + a[:, :, None, None] * along[:, None, None, :]
        + across[:, None, :, :]
    ).reshape(len(rows), -1, q)
    weights = (
        (log_step[:, :, None] + logw + np.sum(x**2, axis=1)).reshape(
            len(rows), -1
        )
        + np.log(np.abs(np.linalg.det(C)))[:, None]
        + 0.5 * (q - 1) * np.log(2.0)
    )
    old_b, old_w = nodes
    K = max(b.shape[1], old_b.shape[1] if not steep.all() else 0)
    out_b = np.repeat(mode[:, None, :], K, axis=1)
    out_w = np.full((N, K), NOTHING)
    gentle = np.flatnonzero(~steep)
    if gentle.size:
        out_b[gentle, : old_b.shape[1]] = old_b[gentle]
        out_w[gentle, : old_b.shape[1]] = old_w[gentle]
    out_b[rows, : b.shape[1]] = b
    out_w[rows, : b.shape[1]] = weights
    return out_b, out_w


def _ends(height: Any, n: int) -> tuple[npt.NDArray, npt.NDArray]:
    """The distances either way at which the ``n`` log integrands have
    fallen by :data:`DROP` from their value at 0, to a fiftieth of the
    way: beyond them they are negligible. Where the readings and the prior
    are normal in the parameters that is by ``sqrt(2 DROP)``, and sooner
    where the hazard cuts them off; it is looked for further out for a
    path that is curved in them."""
    at = np.arange(n)
    far = 1.1 * np.sqrt(2.0 * DROP)
    # both ways at once, on distances a fifth apart, then within one
    out = far * 0.8 ** np.arange(31)[::-1]
    for _ in range(6):
        both = np.concatenate([-out[::-1], [0.0], out])
        v = height(np.broadcast_to(both, (n, both.size)))
        floor = v[:, out.size] - DROP
        above = v > floor[:, None]
        if not (above[:, 0].any() or above[:, -1].any()):
            break
        out = 2.0 * out
    ends = []
    # The furthest distance above the floor each way, and the next one out
    first = np.maximum(np.argmax(above, axis=1), 1)
    last = np.minimum(
        both.size - 1 - np.argmax(above[:, ::-1], axis=1), both.size - 2
    )
    inner = np.stack([both[first], both[last]], axis=1)
    outer = np.stack([both[first - 1], both[last + 1]], axis=1)
    share = np.linspace(0.0, 1.0, 11)
    fine = inner[:, :, None] + (outer - inner)[:, :, None] * share
    above = (
        height(fine.reshape(n, -1)).reshape(fine.shape) > floor[:, None, None]
    )
    for side in (0, 1):
        reach = share.size - 1 - np.argmax(above[:, side, ::-1], axis=1)
        ends.append(fine[at, side, np.minimum(reach + 1, share.size - 1)])
    return ends[0], ends[1]
