"""The integral over an item's path parameters where the hazard is very steep
in them.

The likelihood of an item is an integral over its path parameters ``b``, by a
grid of 7 points a parameter about the peak of the integrand
(:func:`._likelihood.adaptive_nodes`). That needs the integrand to be smooth
over the spread of ``b``. With a steep hazard it is not: the cumulative hazard
``H`` goes from nothing to 100 and more within a small part of that spread, and
an item's chance of still running from 1 to 0. The grid is out by up to 0.1 an
item there, and the peak itself is hard to find.

The nodes of this module are for that. An item's path parameters given its
readings alone are smooth, so the nodes are laid out about their mode, on
lines in the one direction in which ``log H`` changes (5 lines for two
parameters, one for one). On each line ``log H`` crosses 0 at most twice, as
it is close to a highest of straight lines. The nodes crowd at the crossings
and at the mode, each piece in equal steps of ``asinh`` of the distance over
the crossing's own width, so that a width of a millionth of the spread takes
as few of them as one of a tenth.

A search holds its nodes while it moves the parameters
(:func:`.joint_ph._descend`), and the crossings move with the parameters, by
many times their width. So the nodes of a line move with its crossing, the one
nearer to the mode (:meth:`SteepNodes.moved`): a shift of all of them changes
no integral over the line.

There are some 400 nodes an item, for the 49 of the grid, so they are for the
way to an endless hazard only (:mod:`._ends`), and for one or two varying
parameters.
"""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from . import _likelihood as lk

#: How far the lines are looked along for where ``log H`` crosses 0, in
#: standard deviations of the item's parameters given its readings, by how
#: many points at first ...
_FAR = 1000.0
_LOOK = 81
#: ... and how far the nodes go past the last crossing (or the mode).
_PAST = 9.0
#: The most steps that a crossing is then found by, and how near 0 ``log H``
#: is to be there.
_STEPS = 60
_NEAR = 1e-9
#: The step of ``log H``'s differences, in standard deviations.
_STEP = 1e-4
#: From a crossing halfway to the next the nodes are in panels of 14 points,
#: each at most this long in ``asinh`` of the distance over the width.
_PANEL = 4.0
_X, _W = np.polynomial.legendre.leggauss(14)
#: A node whose term is below ``exp(-18)`` of its item's largest is left out.
_NOTHING = 18.0


class SteepNodes(tuple):
    """An item's nodes ``(b, logw)`` as :func:`._likelihood.adaptive_nodes`
    gives them, which move with the crossing of the line they are on."""

    #: ``((ages, points, gains), ...)``: for ``log H`` at the ages ``(N,)``,
    #: the point ``(N, M, q)`` of each line where it crosses 0 and 1 over its
    #: slope along the line there: 0 where the line does not move with that.
    crossings: tuple = ()
    #: The line ``(N, K)`` that each node is on.
    line: npt.NDArray
    #: A standard deviation along the lines, ``(N, q)``.
    way: npt.NDArray

    def moved(self, log_H: Any) -> tuple:
        """The nodes ``(b, logw)`` where the parameters have moved from
        those they were placed at; ``log_H(b, ages)`` there."""
        if not self.crossings:
            return self[0], self[1]
        shift: Any = 0.0
        for ages, points, gains in self.crossings:
            here = -log_H(points, ages) * gains
            shift = shift + anp.where(gains == 0, 0.0, here)
        rows = np.arange(len(self.line))[:, None]
        own = shift[rows, self.line]
        return self[0] + own[:, :, None] * self.way[:, None, :], self[1]


#: The lines, in each direction across, and those of the grid that checks it.
LINES = 5
#: The most items that such nodes are for (a search by them holds 40 to 70 MB
#: an item where the integrals over age are split finely).
_MOST_ITEMS = 50


def can_be_steep(model: Any, arrays: Any) -> bool:
    """Whether there are such nodes for ``model`` and the items ``arrays``:
    those of one cause of failure, with one or two varying parameters, and
    with no reading known as a range (an item's parameters given its readings
    are then not as good as normal)."""
    layout = model.layout
    return (
        layout.q in (1, 2)
        and layout.n_causes == 1
        and not model.laplace
        and not arrays.within.any()
        and len(arrays.w) <= _MOST_ITEMS
    )


def _pieces(centre: npt.NDArray, width: npt.NDArray, to: npt.NDArray) -> tuple:
    """Nodes and their log weights from ``centre`` as far as ``to`` (a
    distance with its sign), crowded at ``centre`` on the scale ``width``."""
    far = np.arcsinh(np.abs(to) / width)[..., None]
    panels = max(1, int(np.ceil(np.max(far) / _PANEL)))
    at = (np.arange(panels)[:, None] + (_X + 1.0) / 2.0).ravel() / panels
    share = np.tile(_W / 2.0, panels) / panels
    y, width = far * at, width[..., None]
    s = centre[..., None] + np.sign(to)[..., None] * width * np.sinh(y)
    with np.errstate(divide="ignore"):
        logw = np.log(far * share * width) + np.log(np.cosh(y))
    return s, logw


class _Lines:
    """Lines in the direction in which each item's ``log H`` at ``ages``
    rises, about the ``mode`` of its parameters given its readings, in the
    standard deviations ``root`` of them."""

    def __init__(
        self,
        log_H: Any,
        ages: npt.NDArray,
        mode: npt.NDArray,
        root: npt.NDArray,
        across: int,
    ) -> None:
        self.log_H, self.mode, self.root = log_H, mode, root
        N, q = mode.shape
        # the direction where the line through the mode crosses
        along = self._rise(mode, ages)
        for _ in range(2):
            self._lay(along, np.zeros((1, q - 1)))
            (s, _), (found, _) = self.crossings(ages)
            along = self._rise(self.at(np.where(found, s, 0.0))[:, 0], ages)
        if q == 1:
            self._lay(along, np.zeros((1, 0)))
            self.log_line = np.zeros(1)
        else:
            z, logw = lk.gh_grid(q - 1, across)
            self._lay(along, np.sqrt(2.0) * z)
            half = 0.5 * (q - 1) * np.log(2.0)
            self.log_line = logw + np.sum(z**2, axis=1) + half
        size = np.abs(np.diagonal(root, axis1=1, axis2=2))
        self.log_size = np.sum(np.log(size), axis=1)

    def _rise(self, b: npt.NDArray, ages: npt.NDArray) -> npt.NDArray:
        """The unit direction in which ``log H`` rises most at ``b``."""
        q = b.shape[1]
        steps = _STEP * np.concatenate([np.eye(q), -np.eye(q)])
        near = b[:, None, :] + np.einsum("nij,kj->nki", self.root, steps)
        v = self.log_H(near, ages)
        rise = v[:, :q] - v[:, q:]
        rise = np.where(np.isfinite(rise), rise, 0.0)
        size = np.linalg.norm(rise, axis=1, keepdims=True)
        first = np.eye(q)[0]
        return np.where(size > 0, rise / np.where(size > 0, size, 1.0), first)

    def _lay(self, along: npt.NDArray, others: npt.NDArray) -> None:
        """Lay the lines ``along``, one through each of ``others`` ``(M, q -
        1)`` in the directions across."""
        q = along.shape[1]
        # (the reflection that takes the first direction to ``along``)
        u = along - np.eye(q)[0]
        size = np.linalg.norm(u, axis=1, keepdims=True)
        u = np.where(size > 1e-12, u / np.where(size > 1e-12, size, 1.0), 0.0)
        turned = np.eye(q) - 2.0 * np.einsum("ni,nj->nij", u, u)
        axes = self.root @ turned
        self.way = axes[:, :, 0]
        self.through = self.mode[:, None, :] + np.einsum(
            "nij,mj->nmi", axes[:, :, 1:], others
        )

    def at(self, s: npt.NDArray) -> npt.NDArray:
        """The parameters ``(N, M, ..., q)`` at the places ``s`` ``(N, M,
        ...)`` along the lines."""
        shape = (len(s), 1) + (1,) * (s.ndim - 2) + (-1,)
        ahead = s[..., None] * self.way.reshape(shape)
        middle = self.through.reshape(
            self.through.shape[:2] + (1,) * (s.ndim - 2) + (-1,)
        )
        return middle + ahead

    def log_H_at(self, s: npt.NDArray, ages: npt.NDArray) -> npt.NDArray:
        """``log H`` at the places ``s`` ``(N, M, J)``."""
        b = self.at(s)
        flat = b.reshape(len(s), -1, b.shape[-1])
        return self.log_H(flat, ages).reshape(s.shape)

    def crossings(self, ages: npt.NDArray) -> tuple:
        """``((up, down), (rises, falls))``: where ``log H`` at ``ages``
        last goes above 0 along each line, and where it first goes below,
        and whether it does."""
        look = np.sinh(np.linspace(-1.0, 1.0, _LOOK) * np.arcsinh(_FAR))
        shape = self.through.shape[:2] + (_LOOK,)
        v = self.log_H_at(np.broadcast_to(look, shape), ages)
        above = v >= 0
        rises = ~above[..., :-1] & above[..., 1:]
        falls = above[..., :-1] & ~above[..., 1:]
        # (the last rise, the first fall)
        last = _LOOK - 2 - np.argmax(rises[..., ::-1], axis=-1)
        first = np.argmax(falls, axis=-1)
        places = []
        for has, k in ((rises.any(-1), last), (falls.any(-1), first)):
            ends = [
                np.take_along_axis(v, j[..., None], -1)[..., 0]
                for j in (k, k + 1)
            ]
            s = self._between(look[k], look[k + 1], ends, has, ages)
            places.append(s)
        return tuple(places), (rises.any(-1), falls.any(-1))

    def _between(
        self,
        a: npt.NDArray,
        b: npt.NDArray,
        ends: list,
        has: npt.NDArray,
        ages: npt.NDArray,
    ) -> npt.NDArray:
        """Where ``log H`` is 0 between ``a`` and ``b``, with ``ends`` its
        values there, of the lines that ``has`` it: by straight lines
        between two points on either side, halving the value at one that
        stays for a second step (the Illinois rule)."""
        fa, fb = (np.clip(f, -1e300, 1e300) for f in ends)
        s, side = 0.5 * (a + b), np.zeros(a.shape)
        for step in range(_STEPS):
            straight = np.isfinite(fa) & np.isfinite(fb) & (fa != fb)
            # (every third step halves, for a line far from straight)
            straight &= step % 3 != 2
            gap = np.where(straight, fb - fa, 1.0)
            s = np.where(straight, b - fb * (b - a) / gap, 0.5 * (a + b))
            f = np.clip(
                self.log_H_at(s[..., None], ages)[..., 0], -1e300, 1e300
            )
            if np.all(~has | (np.abs(f) < _NEAR) | (np.abs(b - a) < 1e-15)):
                break
            left = np.sign(f) == np.sign(fa)
            fb = np.where(left & (side == -1), 0.5 * fb, np.where(left, fb, f))
            fa = np.where(~left & (side == 1), 0.5 * fa, np.where(left, f, fa))
            a, b = np.where(left, s, a), np.where(left, b, s)
            side = np.where(left, -1, 1)
        return s

    def slopes(self, s: npt.NDArray, ages: npt.NDArray) -> npt.NDArray:
        """The slope of ``log H`` along the lines at ``s`` ``(N, M)``."""
        h = _STEP * np.maximum(np.abs(s), 1e-3)
        near = np.stack([s + h, s - h], axis=-1)
        v = self.log_H_at(near, ages)
        return (v[..., 0] - v[..., 1]) / (near[..., 0] - near[..., 1])


def steep_nodes(
    theta: dict,
    model: Any,
    arrays: Any,
    found: tuple,
    lifetime: tuple,
    readings: bool,
    across: int,
) -> SteepNodes:
    """The nodes for the items ``arrays`` at ``theta``, about the ``(mode,
    root)`` ``found`` of their parameters given their readings (or before
    any), with ``across`` lines a direction across. ``lifetime`` is ``(t, d,
    upper)`` as :func:`._likelihood.log_integrals` takes them."""
    t, d, upper = lifetime
    theta = lk.numeric_theta(theta)
    mode, root = found
    N, q = mode.shape
    log_H = _log_H(theta, model, arrays)

    def quiet(b: npt.NDArray, ages: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(log_H(b, ages), dtype=float)

    late = None if upper is None else np.isfinite(upper)
    # (an item found failed at its first look is cut at its upper end alone)
    first = t if late is None else np.where(t > 0, t, np.where(late, upper, t))
    every = [first]
    if late is not None and np.any(late & (t > 0)):
        every.append(np.where(late, upper, first))
    lines = _Lines(quiet, first, mode, root, across)
    M = lines.through.shape[1]
    places, widths = [np.zeros((N, M))], [np.ones((N, M))]
    gains, at_ages = [], []
    for ages in every:
        for s, has in zip(*lines.crossings(ages)):
            with np.errstate(all="ignore"):
                gain = 1.0 / lines.slopes(s, ages)
            has = has & np.isfinite(gain) & (gain != 0)
            places.append(np.where(has, s, 0.0))
            widths.append(np.where(has, np.clip(np.abs(gain), 1e-9, 1), 1.0))
            gains.append(np.where(has, gain, 0.0))
            at_ages.append(ages)
    # each line moves with its crossing that is nearest to the mode
    away = [
        np.where(g != 0, np.abs(s), np.inf) for g, s in zip(gains, places[1:])
    ]
    nearest = np.argmin(np.stack(away), axis=0)
    crossings = tuple(
        (ages, lines.at(s), np.where(nearest == k, gain, 0.0))
        for k, (ages, s, gain) in enumerate(zip(at_ages, places[1:], gains))
        if np.any((nearest == k) & (gain != 0))
    )
    centre, width = np.stack(places, axis=-1), np.stack(widths, axis=-1)
    order = np.argsort(centre, axis=-1, kind="stable")
    centre = np.take_along_axis(centre, order, -1)
    width = np.take_along_axis(width, order, -1)
    # (as fine beside a crossing as the crossing itself needs there)
    apart = np.abs(centre[..., :, None] - centre[..., None, :])
    width = np.min(width[..., None, :] + apart, axis=-1)
    halfway = 0.5 * np.diff(centre, axis=-1)
    edge = np.full((N, M, 1), _PAST)
    left = np.concatenate([-edge, -halfway], axis=-1)
    right = np.concatenate([halfway, edge], axis=-1)
    # (both ways at once, for as many panels each)
    ways = np.stack([left, right], axis=-1)
    s, logw = _pieces(centre[..., None], width[..., None], ways)
    s = s.reshape(N, M, centre.shape[-1], -1)
    logw = logw.reshape(s.shape)
    logw = logw + lines.log_line[:, None, None]
    line = np.broadcast_to(np.arange(M)[:, None, None], s.shape)
    line = line.reshape(N, -1)
    b = lines.at(s.reshape(N, M, -1)).reshape(N, -1, q)
    logw = logw.reshape(N, -1) + lines.log_size[:, None]
    # without the nodes that add nothing
    with np.errstate(all="ignore"):
        term = np.asarray(
            lk.log_integrand(
                theta, model, arrays, (b, logw), t, d, readings, upper
            )
        )
    term = np.where(np.isfinite(term), term, -np.inf)
    heaviest = np.argsort(-term, axis=1, kind="stable")
    term = np.take_along_axis(term, heaviest, 1)
    kept = int(np.max(np.sum(term >= term[:, :1] - _NOTHING, axis=1)))
    heaviest = heaviest[:, : max(kept, 1)]
    nodes = SteepNodes(
        (
            np.take_along_axis(b, heaviest[..., None], 1),
            np.take_along_axis(logw, heaviest, 1),
        )
    )
    nodes.crossings = crossings
    nodes.line = np.take_along_axis(line, heaviest, 1)
    nodes.way = lines.way
    return nodes


def _log_H(theta: dict, model: Any, arrays: Any) -> Any:
    """``log_H(b, ages)``: the log of each item's cumulative hazard at its
    age, at path parameters ``(N, K, q)``."""
    cumhaz = lk.lifetime_functions(model.layout)[0]

    def log_H(b: Any, ages: npt.NDArray) -> Any:
        params = lk._path_params(theta, model.layout, arrays.Z, b)
        return cumhaz(theta, model.path, params, arrays, ages, model.centre)

    return log_H


def moved(theta: dict, model: Any, arrays: Any, nodes: tuple) -> tuple:
    """The nodes ``(b, logw)`` of ``nodes`` at ``theta``: where they are, for
    those that do not move."""
    if not isinstance(nodes, SteepNodes):
        return nodes
    return nodes.moved(_log_H(theta, model, arrays))
