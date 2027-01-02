"""The log of a multivariate normal's chance of a rectangle, however small.

``_rectangle.rectangle`` has the chance itself, which is nothing below 1e-308:
three lives each seen only past an age that one in 1e120 reaches have less
than that together. The likelihood needs its log.

:func:`log_normal_rectangle` takes the vector's coordinates one by one, as
Genz (1992), each given the ones before. Far out, where the chance is made
of a few odd draws, that is tilted as Botev (2017, *JRSS B* 79, 125-148): each
coordinate is taken from a normal of another mean, cut to its own range, the
means being those at which the largest weight is the smallest. They are the
saddle point of a function that is convex in the one and concave in the other
set of variables (:func:`_saddle`). The weights left are level, so that few
nodes do: a tanh-sinh rule in each coordinate but the last for three and four
series, and the lattice of ``_rectangle`` for more. Each says how far off it
may be, and where that is too much (series that are nearly one) a finer rule
is tried, and then ``rectangle``.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import log_ndtr, ndtri_exp

from ._rectangle import _LATTICE_N, _lattice, rectangle
from ._scores import _log_diff_ndtr, _log_normal_box
from .elliptical import _tanh_sinh

_LOG_ROOT_2PI = 0.5 * float(onp.log(2.0 * onp.pi))
#: The steps of the rule in each coordinate, by how many coordinates there
#: are, the next where the one before is not near enough. The rule of twice
#: the step is among its nodes, and says how far off it may be: the error is
#: about the square of that one's.
_STEPS: dict = {2: (1.0 / 6.0, 1.0 / 16.0), 3: (1.0 / 6.0, 1.0 / 10.0)}
#: How far the two may be apart; and for the lattice, two of half the points,
#: whose error is the difference itself
_APART, _APART_LATTICE = 1e-5, 1e-3
#: A node of less weight than this is left out
_LEAST_WEIGHT = 1e-15
#: The least chance that ``rectangle`` is asked for
_LEAST_CHANCE = 1e-280
#: The most nodes times rows worked out at once
_BLOCK = 2**18
#: The rounds of Newton's method for the saddle point, and the least step
_ROUNDS, _LEAST = 100, 1e-10
#: The pieces of a range, and the points in each, for the mean and the
#: variance of a normal cut to it
_CUTS = onp.array([0.0, 0.05, 0.3, 1.0])
_X, _W = onp.polynomial.legendre.leggauss(12)
_SHARE = (_CUTS[:-1, None] + onp.diff(_CUTS)[:, None] * 0.5 * (_X + 1)).ravel()
_LOG_W = onp.log((onp.diff(_CUTS)[:, None] * 0.5 * _W).ravel())


def _log_sum(logs: npt.NDArray, axis: int = -1) -> npt.NDArray:
    top = onp.max(logs, axis=axis, keepdims=True)
    top = onp.where(onp.isfinite(top), top, 0.0)
    total = onp.sum(onp.exp(logs - top), axis=axis)
    return onp.squeeze(top, axis) + onp.log(total)


def _log_chance(a: Any, b: Any, width: Any) -> npt.NDArray:
    """``log(Phi(b) - Phi(a))``, ``width`` being ``b - a`` to all of its
    digits."""
    out = onp.asarray(_log_diff_ndtr(a, b))
    size = onp.fmin(onp.abs(a), onp.abs(b))
    narrow = width * (1.0 + size) < 1e-3
    if narrow.any():
        middle = onp.where(narrow, 0.5 * (a + b), 0.0)
        w = onp.where(narrow, width, 0.0)
        level = onp.log(w) - 0.5 * middle**2 - _LOG_ROOT_2PI
        level = level + w * w * (middle**2 - 1.0) / 24.0
        out = onp.where(narrow, level, out)
    return out


def _moments(a: Any, b: Any, width: Any) -> tuple:
    """``(mean, variance)`` of a standard normal cut to ``(a, b)``."""
    # (seen from the end nearer to 0)
    with onp.errstate(invalid="ignore"):
        turn = a + b < 0
    near, far = onp.where(turn, -b, a), onp.where(turn, -a, b)
    # Where it is not across the top of the density, or is narrow: by the
    # distance from the near end, on the scale of the fall from there
    reach = 80.0 / (near + onp.sqrt(onp.maximum(near, 0.0) ** 2 + 80.0))
    reach = onp.where(near > -0.5, reach, onp.inf)
    size = onp.where(near < 0, width, onp.fmin(width, reach))
    size = onp.where(onp.isfinite(size), size, 1.0)
    y = size[..., None] * _SHARE
    logs = _LOG_W - y * (near[..., None] + 0.5 * y)
    p = onp.exp(logs - logs.max(axis=-1, keepdims=True))
    p = p / p.sum(axis=-1, keepdims=True)
    step = onp.sum(p * y, axis=-1)
    mean = near + step
    variance = onp.sum(p * (y - step[..., None]) ** 2, axis=-1)
    across = (near < 0) & ~(width < 0.5)
    if across.any():
        x, z = near[across], far[across]
        log_p = _log_diff_ndtr(x, z)
        low, high = (
            onp.exp(-0.5 * e**2 - _LOG_ROOT_2PI - log_p) for e in (x, z)
        )
        own = low - high
        ends = [onp.where(onp.isfinite(e), e, 0.0) for e in (x, z)]
        mean[across] = own
        variance[across] = 1.0 + ends[0] * low - ends[1] * high - own**2
    return onp.where(turn, -mean, mean), variance


def _saddle(a: Any, b: Any, width: Any, L: Any) -> npt.NDArray:
    """The means to tilt by, ``0`` for the last coordinate: at the saddle
    point of ``sum_i mu_i^2 / 2 - x_i mu_i + log(Phi(b_i - mu_i - c_i) -
    Phi(a_i - mu_i - c_i))``, ``c = L x``, by Newton's method, from each
    coordinate at its mean in its range given the ones before. Any means give
    the same integral, so that one short of it is no error."""
    m, k = a.shape
    n = k - 1
    x = onp.zeros((m, k))
    for i in range(n):
        c = onp.einsum("mj,mj->m", L[:, i, :i], x[:, :i])
        x[:, i] = c * 0.0 + _moments(a[:, i] - c, b[:, i] - c, width[:, i])[0]
    mu = onp.zeros((m, k))

    def slopes(x: Any, mu: Any) -> tuple:
        shift = mu + onp.einsum("mij,mj->mi", L, x)
        mean, variance = _moments(a - shift, b - shift, width)
        by_x = onp.einsum("mij,mi->mj", L, mean) - mu
        by_mu = mu - x + mean
        return onp.hstack([by_x[:, :n], by_mu[:, :n]]), variance

    f, variance = slopes(x, mu)
    size = onp.abs(f).max(axis=1)
    moving = onp.ones(m, dtype=bool)
    J = onp.zeros((m, 2 * n, 2 * n))
    at = onp.arange(n)
    for _ in range(_ROUNDS):
        # (the variance less 1 is how the log chance curves)
        D = (variance - 1.0)[:, :, None] * L
        J[:, :n, :n] = onp.einsum("mki,mkj->mij", L, D)[:, :n, :n]
        J[:, n:, :n] = D[:, :n, :n]
        J[:, n + at, at] -= 1.0
        J[:, :n, n:] = onp.swapaxes(J[:, n:, :n], 1, 2)
        J[:, n:, n:] = 0.0
        J[:, n + at, n + at] = variance[:, :n]
        try:
            step = onp.linalg.solve(J, -f[:, :, None])[:, :, 0]
        except onp.linalg.LinAlgError:
            break
        step = onp.where(onp.isfinite(step), step, 0.0)
        part = onp.ones(m)
        for _ in range(30):
            new_x, new_mu = x.copy(), mu.copy()
            new_x[:, :n] += (part * moving)[:, None] * step[:, :n]
            new_mu[:, :n] += (part * moving)[:, None] * step[:, n:]
            new_f, new_variance = slopes(new_x, new_mu)
            new_size = onp.abs(new_f).max(axis=1)
            worse = moving & ~(new_size < size)
            if not worse.any():
                break
            part = onp.where(worse, 0.25 * part, part)
        better = moving & (new_size < size)
        x = onp.where(better[:, None], new_x, x)
        mu = onp.where(better[:, None], new_mu, mu)
        f = onp.where(better[:, None], new_f, f)
        variance = onp.where(better[:, None], new_variance, variance)
        size = onp.where(better, new_size, size)
        moving = better & (size > _LEAST * (1.0 + onp.abs(mu).max(axis=1)))
        if not moving.any():
            break
    return mu


@functools.cache
def _nodes(dims: int, step: float | None) -> tuple:
    """``(w, 1 - w, log weight, log weight in the coarser rule)`` of each
    node, of the tanh-sinh rule of that ``step`` or (``None``) the
    lattice."""
    if step is None:
        w = _lattice(dims)
        # (the same lattice, half a step on)
        w = onp.vstack([w, 1.0 - onp.abs(1.0 - w - 1.0 / _LATTICE_N)])
        w = onp.clip(w, 1e-16, 1.0 - 1e-16)
        half = len(w) // 2
        fine = onp.full(len(w), -onp.log(len(w)))
        coarse = onp.where(onp.arange(len(w)) < half, -onp.log(half), -onp.inf)
        return w, 1.0 - w, fine, coarse
    z, zc, weights = _tanh_sinh(step=step)
    with onp.errstate(divide="ignore"):
        one = onp.log(weights)
    # (every other node, from the middle one)
    middle = int(onp.argmax(weights))
    some = onp.full(one.size, -onp.inf)
    some[middle % 2 :: 2] = one[middle % 2 :: 2] + onp.log(2.0)
    grid = onp.stack(
        onp.meshgrid(*[onp.arange(z.size)] * dims, indexing="ij"), axis=-1
    ).reshape(-1, dims)
    fine, coarse = one[grid].sum(axis=1), some[grid].sum(axis=1)
    keep = fine > onp.log(_LEAST_WEIGHT)
    grid = grid[keep]
    return z[grid], zc[grid], fine[keep], coarse[keep]


def _cut_normal(a: Any, b: Any, w: Any, wc: Any) -> npt.NDArray:
    """The quantile at ``w`` (``wc`` is ``1 - w``) of a standard normal cut
    to ``(a, b)``."""
    with onp.errstate(invalid="ignore"):
        turn = a + b > 0
    # (in the lower tail, from the end further out)
    near, far = onp.where(turn, -a, b), onp.where(turn, -b, a)
    share = onp.where(turn, w, wc)
    log_near, log_far = log_ndtr(near), log_ndtr(far)
    log_p = log_near + onp.log1p(
        share * onp.expm1(onp.fmin(log_far - log_near, 0.0))
    )
    z = onp.clip(ndtri_exp(log_p), far, near)
    return onp.where(turn, -z, z)


def _tilted(a: Any, b: Any, corr: Any, steps: tuple, near: float) -> tuple:
    """``(log chance, whether it is near enough)`` of each row's
    rectangle, by the first of the rules ``steps`` that is."""
    m, k = a.shape
    width = b - a
    # The least likely coordinate first
    order = onp.argsort(_log_chance(a, b, width), axis=1, kind="stable")
    a, b, width = (
        onp.take_along_axis(v, order, axis=1) for v in (a, b, width)
    )
    L = onp.linalg.cholesky(corr[order[:, :, None], order[:, None, :]])
    own = onp.diagonal(L, axis1=1, axis2=2)
    a, b, width = a / own, b / own, width / own
    L = onp.tril(L / own[:, :, None], -1)
    mu = _saddle(a, b, width, L)
    out, sure = onp.full(m, onp.nan), onp.zeros(m, dtype=bool)
    for step in steps:
        rows = onp.flatnonzero(~sure)
        if not rows.size:
            break
        fine, coarse = _by_nodes(
            a[rows], b[rows], width[rows], L[rows], mu[rows], step
        )
        out[rows] = fine
        # (one of no chance at all in either is not)
        sure[rows] = onp.abs(fine - coarse) <= near
    return out, sure


def _by_nodes(
    a: Any, b: Any, width: Any, L: Any, mu: Any, step: float | None
) -> tuple:
    """``(log chance, log chance by the coarser rule)``, in the order and the
    units of :func:`_tilted`."""
    m, k = a.shape
    w, wc, fine, coarse = _nodes(k - 1, step)
    out = onp.empty((2, m))
    block = max(_BLOCK // len(w), 1)
    for start in range(0, m, block):
        rows = slice(start, start + block)
        some = mu[rows].shape[0]
        x = onp.zeros((some, len(w), k))
        logs = onp.zeros((some, len(w)))
        for i in range(k):
            shift = mu[rows, i, None]
            if i:
                shift = shift + onp.einsum(
                    "mnj,mj->mn", x[:, :, :i], L[rows, i, :i]
                )
            low, high = a[rows, i, None] - shift, b[rows, i, None] - shift
            span = onp.broadcast_to(width[rows, i, None], low.shape)
            logs += _log_chance(low, high, span)
            if i < k - 1:
                mean = mu[rows, i, None]
                x[:, :, i] = mean + _cut_normal(low, high, w[:, i], wc[:, i])
                logs += mean * (0.5 * mean - x[:, :, i])
        logs = onp.where(onp.isnan(logs), -onp.inf, logs)
        out[0, rows] = _log_sum(logs + fine)
        out[1, rows] = _log_sum(logs + coarse)
    return out[0], out[1]


def log_normal_rectangle(
    lo: npt.NDArray, hi: npt.NDArray, corr: npt.NDArray
) -> npt.NDArray:
    """The log of the chance that a standard normal vector of the correlations
    ``corr`` is in each row's rectangle, however small. ``nan`` where it is
    not known well enough."""
    m, k = lo.shape
    if k == 0:
        return onp.zeros(m)
    if k == 1:
        return _log_chance(lo[:, 0], hi[:, 0], hi[:, 0] - lo[:, 0])
    if k == 2:
        return _of_a_pair(lo, hi, float(corr[0, 1]))
    steps = _STEPS.get(k - 1, (None,))
    near = _APART if k - 1 in _STEPS else _APART_LATTICE
    try:
        out, sure = _tilted(lo, hi, corr, steps, near)
    except onp.linalg.LinAlgError:
        out, sure = onp.full(m, onp.nan), onp.zeros(m, dtype=bool)
    if not sure.all():
        rows = onp.flatnonzero(~sure)
        chance = onp.asarray(rectangle(lo[rows], hi[rows], corr))
        known = chance > _LEAST_CHANCE
        out[rows] = onp.where(
            known, onp.log(onp.where(known, chance, 1.0)), onp.nan
        )
    return out


def _of_a_pair(lo: npt.NDArray, hi: npt.NDArray, r: float) -> npt.NDArray:
    """:func:`log_normal_rectangle` for two series: the integral over the
    less likely of the two of the chance of the other given it, whose top is
    between 0, the limits and where the other's mean passes a limit, and which
    falls faster from there than a normal."""
    least = onp.argmin(_log_diff_ndtr(lo, hi), axis=1)
    every = onp.arange(lo.shape[0])
    x0, x1 = lo[every, least], hi[every, least]
    y0, y1 = lo[every, 1 - least], hi[every, 1 - least]
    ends = onp.column_stack([x0, x1, r * y0, r * y1])
    ends = onp.where(onp.isfinite(ends), ends, 0.0)
    return onp.asarray(
        _log_normal_box(
            onp.maximum(x0, ends.min(axis=1, initial=0.0) - 12.0),
            onp.minimum(x1, ends.max(axis=1, initial=0.0) + 12.0),
            y0,
            y1,
            r,
        )
    )
