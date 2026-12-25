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

So there the average is taken along lines in the direction of the hazard's
slope at the mode (:func:`_steep`):

- on each line the cut, where the cumulative hazard to that age is 1, is
  found (:func:`_lines`), either side of the line's least hazard: a high
  level ends one item and a steep path another, so there may be two, and
  they are not at one distance from line to line. With several failure
  modes it is where that hazard is 1 more than at the integrand's peak on
  the line: one that the marker hardly moves may be 1 anywhere on it, far
  from where another cuts the normal off. The rule is Gauss and
  Legendre's in ``v``, at the distances ``c + w sinh(v)`` from the mode:
  ``c`` is the cut, and ``w`` a few times its width, one over the slope
  there. The points are close together at the cut and spread out away from
  it, so a steeper slope takes few more;
- across the lines, for two parameters it is the trapezoid's, which is
  exact but for 1e-6 where the cut is straight or bends gently. Where the
  integral differs from that on every second line by more than
  :data:`SETTLED` of the chance it is for, it is Gauss and Kronrod's rule
  on intervals, halved where they have not settled. For more parameters it
  is a Gauss-Hermite grid, a larger one until it settles.

An integral that does not settle says so (:func:`_warn_unsettled`): where the
last rule is more than :data:`ROUGH` from a rougher one, or, for three
parameters, has moved by more than :data:`STILL_MOVES` from the rule before.

An item's slope is taken in the parameters' scale given its readings, which
tell it more closely than the prior does. With several modes the largest of
their own slopes counts too, and for the chance of failing by each of them
the difference between two (:data:`APART`). Below :data:`STEEP`, at the mode
and (with half as much again) :data:`AWAY` from it, the grid is kept, to
the last bit.

Above it the grid is kept too where two smaller ones agree with it
(:func:`_enough`), as they do on an ordinary fit at late ages: the lines
take several times as long.

The hazard is integrated over age by 15 points (``GL_NODES``), which is off
by 1e-3 where its log rises or falls by 24 on the way. Where it moves by
more than :data:`SPLIT_FROM` the interval is split, as it is split at a lag
(``PathFunction.cuts``): evenly where it rises, into pieces of at most
:data:`RISE`, and by halves towards the first age where it falls. For a
large shape, whose hazard is all at the end of an item's life, it is split
towards both ends (:data:`SHAPES`).

The ages of one call share these decisions (the pieces of the age integral
are those of the steepest of them, and the lines' points those that the
longest of a few lines needs), so ages asked for apart can differ from the
same ages together by the rules' errors. What each age then needs is worked
out a few at a time, nodes included (:func:`placed`), so the memory a
prediction takes hardly grows with the ages asked for (#2266).

Beyond five varying parameters there is no grid, and a prediction is
Laplace's approximation. That is off by more than 0.1% from a slope of
:data:`LAPLACE_STEEP` or so, and says so (:func:`_warn_rough`).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import warnings
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

from ._likelihood import (
    GH_PREDICT,
    JointArrays,
    Model,
    _path_params,
    _whitened_objective,
    adaptive_nodes,
    age_pieces,
    cause_thetas,
    continued_modes,
    gh_grid,
    lifetime_functions,
    log_integrals,
    log_integrand,
    log_prior,
    log_readings,
    modes,
    numeric_theta,
    predictor,
)

#: The slope from which the steep rule is used, by the number of varying
#: parameters: where the grid's error in a chance of failure is about 1e-6
#: (15 points a parameter for one and two, 9 for three, 7 beyond).
STEEP = {1: 1.1, 2: 1.1, 3: 0.8, 4: 0.65, 5: 0.65}
#: ... and the difference between the slopes of two failure modes from which
#: it is used for the chance of failing by each: their shares of the hazard
#: change over a distance of one over that, though the hazard does not where
#: the marker brings one on and holds the other off.
APART = 1.5
#: The Gauss-Hermite points across the slope, a parameter, in turn.
ACROSS = {3: (7, 11, 15), 4: (5, 7, 9), 5: (5,)}
#: For two parameters, the lines' distance apart at first, and the furthest
#: of them, in standard deviations.
ACROSS_STEP = 0.45
FAR_ACROSS = 7.2
#: The most turns of halving the intervals across it.
HALVINGS = 9
#: The step of ``v`` along it, at most, and ``w`` times the slope.
STEP = 0.2
WIDTH = 2.5
#: The points are no further apart than this at the mode, where the normal
#: is, however far from it the cut is.
AT_MODE = 0.5
#: The slope from which Laplace's approximation is off by more than 0.1%
#: in a chance of failure (1e-3 at 0.3, 7e-3 at 0.5, 9e-2 at 1).
LAPLACE_STEEP = 0.3
#: The integrand is left out where it is below its peak by this, in logs.
DROP = 34.0
#: ... and by this many standard deviations of a normal.
FAR = 8.4
#: The log hazard of a point where it is not a number. (Not less: that of a
#: path that curves up is over 1e6 at a thousand ``alpha``, and a search
#: for the cut that starts where it has been cut short finds no slope.)
HUGE = 1e100
#: The relative change of an integral, from a rule of half the points,
#: from which it has settled, and from which it is said to be rough.
SETTLED = 4e-4
ROUGH = 1e-3
#: ... and the change, from the last rule across the slope but one to the
#: last, from which it is said to be rough too, by the number of varying
#: parameters: a rough rule can be as far out as the one it is held against.
#: Of 155 random predictions over 0.1% out at a thousand ``alpha``, ROUGH
#: alone told of 114 and both of 126; of the 64 over 1%, of 62 and of 63.
STILL_MOVES = {3: 2e-3}
#: The relative change of an integral, from the adaptive grid to two of
#: three and four points a parameter fewer, up to which the grid is kept
#: however steep the hazard.
AGREE = 2e-5
#: The least share of an integral that a chance is told from it with.
LEAST = 1e-4
#: How far from the mode the slope is looked at too, in standard
#: deviations: the hazard may be steep on one side of it only.
AWAY = 2.5
#: The lines times pieces of the ages evaluated at once, at most.
CHUNK = 2000
#: The nodes times pieces of the ages evaluated at once, at most, for the
#: integrals themselves.
PART = 100_000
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
#: The shape of a Weibull hazard up to which 15 points are within 1e-7, and
#: how finely the integral is split up to each larger one
#: (``PathFunction.finer``), within as much.
SHAPES = ((12.0, 0), (34.0, 1), (200.0, 2), (2000.0, 3), (np.inf, 4))
#: The cumulative hazard up to which the chance of failing by a mode is
#: integrated over age by one rule of 15 points (within 5e-6), and the most
#: times an interval is halved for it.
EARLY = 10.0
MOST_HALVES = 80
#: The shape of a hazard up to which that rule does for the hazard's own rise
#: with age (within 1e-5); the most that the log of one with a larger shape
#: rises by it over a piece (within 1e-6); the cumulative hazard past which
#: nothing is left of an item; and how far below 0 the log of one is that has
#: done nothing to it yet (1e-7 of what follows), and that has done so little
#: that the rule for the hazard alone does, where that needs no split
#: (:data:`SHAPES`).
LARGE_SHAPE = 5.0
SHAPE_RISE = 4.0
NO_MORE = 45.0
NOTHING_YET = 16.0
LITTLE_YET = 4.0
#: The log of a cumulative hazard past which the survival is nothing: how
#: steeply it came there is of no matter.
GONE = 4.0


#: Whether to say that an integral may be out, or what is given the function
#: that says it, for a caller that may not use the integral.
Warn = bool | Callable[[Callable[[], None]], None]


def _say(warn: Warn, what: Callable[[], None]) -> None:
    if callable(warn):
        warn(what)
    elif warn:
        what()


#: Some rows of a prediction's integrals, and what makes their nodes: ``(b,
#: log_w)``, or Laplace's.
Part = tuple[npt.NDArray, Callable[[], Any]]


def placed(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    steep_at: npt.NDArray | None = None,
    warn: Warn = True,
) -> tuple[Model, Iterator[Part]]:
    """``(model, parts)`` for the integrals of items still running at the
    ages ``t`` with their readings: ``model`` with its age integral split
    where it needs to be, and the nodes, a few rows at a time. Each part is
    ``(rows, nodes)``, with ``nodes()`` those rows' nodes; every row is in
    one, in no order. An integral by parts (:func:`integrals`) takes a
    bounded memory; so do the nodes, where each part is let go before the
    next is asked for. ``steep_at``: the ages whose cumulative hazard the
    integrand is multiplied by a function of, where not ``t`` (the chance of
    failing by each age, by each mode, on the density at ``t``); from the age
    on by which the likeliest path has as good as half failed the nodes are
    those for it (:func:`_half_failed`), where the hazard is steep then.
    ``warn``: say so, once the last part is out, where the integrals may
    still be more than 0.1% out; or a function, which is given what would say
    it instead."""
    theta = numeric_theta(theta)
    later = t if steep_at is None else steep_at
    if model.layout.survival == "PH":
        shape = float(np.max(theta["beta"]))
        model = model.split(next(k for most, k in SHAPES if shape <= most))

    mode, root = continued_modes(
        theta, model.layout, model.path, arrays, t, model.centre
    )
    mode, root = _alive(theta, model, arrays, t, mode, root)
    cuts = _cuts(theta, model, arrays, mode, root, later)
    if cuts:
        path = copy.copy(model.path)
        path.cuts = tuple(sorted({*path.cuts, *cuts}))
        model = dataclasses.replace(model, path=path)
        mode, root = modes(
            theta,
            model.layout,
            path,
            arrays,
            np.zeros(len(t)),
            t,
            model.centre,
            start=mode,
        )
        mode, root = _alive(theta, model, arrays, t, mode, root)
    if steep_at is not None:
        half = _half_failed(theta, model, arrays, t, mode, later)
        if model.layout.q in STEEP:
            # (where the hazard is not steep then, it may be at the age)
            then = _slopes(theta, model, arrays, half, mode)
            lines = _too_steep(then) | _far_apart(then)
            half = np.where(lines, half, later)
        later = half
    q = model.layout.q
    turns = _laplace_parts if q and q not in GH_PREDICT else _grid_parts
    return model, turns(theta, model, arrays, t, later, mode, root, warn)


def _half_failed(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
    later: npt.NDArray,
) -> npt.NDArray:
    """The age by which an item running at ``t`` on its path ``mode`` fails
    with a chance of a half, for each row, or ``later`` where it does not by
    then.

    That is where the failure modes compete, and where a path decides which
    of them it fails by. At an age by which nearly all have failed the
    hazard of one with a large shape is all there is to see, however little
    it depends on the path: the nodes for it saw no slope, and the split
    between the modes was up to 0.04 out, and fell with age."""

    def hazard(age: npt.NDArray) -> npt.NDArray:
        log_H = _log_hazard_at(theta, model, arrays, mode[:, None], age)
        return np.nan_to_num(np.exp(log_H[:, 0]), nan=np.inf)

    with np.errstate(all="ignore"):
        so_far = np.where(t > 0, hazard(np.where(t > 0, t, 1.0)), 0.0)
        half = so_far + np.log(2.0)
        low, high = np.maximum(t, 1e-26 * later), later
        fails = hazard(later) > half
        if not fails.any():
            return later
        for _ in range(30):
            middle = np.sqrt(low * high)
            past = hazard(middle) > half
            low = np.where(past, low, middle)
            high = np.where(past, middle, high)
    return np.where(fails, high, later)


def _few(rows: npt.NDArray, model: Model, each: int) -> Iterator[Any]:
    """``rows`` as many at a time as :data:`PART` takes at ``each`` nodes a
    row."""
    size = max(1, PART // (each * age_pieces(model.path)))
    for lo in range(0, len(rows), size):
        yield rows[lo : lo + size]


def _by_rows(
    f: Callable[[Any], tuple], model: Model, n: int, each: int
) -> tuple:
    """``f(rows)``, a tuple of arrays with a row for each, of all ``n`` rows:
    a few at a time (:func:`_few`), put together."""
    parts = [f(rows) for rows in _few(np.arange(n), model, each)]
    if len(parts) == 1:
        return parts[0]
    return tuple(np.concatenate(each) for each in zip(*parts))


def _laplace_parts(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    later: npt.NDArray,
    mode: npt.NDArray,
    root: npt.NDArray,
    warn: Warn,
) -> Iterator[Part]:
    """:func:`placed`'s one part by Laplace's approximation, whose integrand
    is evaluated a few rows at a time (:func:`._laplace._values`)."""
    nodes = model.prediction_nodes(mode, root, theta, arrays, t)
    if warn:
        steepness = _slopes(theta, model, arrays, later, mode)[2]
        steep = np.isfinite(steepness)
        if np.any(steepness[steep] > LAPLACE_STEEP):
            _say(warn, _warn_rough)
    yield np.arange(len(t)), functools.partial(_given, nodes)


def _given(nodes: Any) -> Any:
    return nodes


def _grid_parts(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    later: npt.NDArray,
    mode: npt.NDArray,
    root: npt.NDArray,
    warn: Warn,
) -> Iterator[Part]:
    """:func:`placed`'s parts on the grid, and along lines for the steep
    rows. The grid's nodes are made each time they are asked for: that takes
    little, and they are the most of what a prediction would hold."""
    q = model.layout.q

    def grid(rows: npt.NDArray) -> tuple:
        return model.prediction_nodes(
            mode[rows], root[rows], theta, arrays, t[rows]
        )

    steep = np.zeros(len(t), dtype=bool)
    if q:
        found = _slopes(theta, model, arrays, later, mode)
        C, slope, steepness, _, apart = found
        steep = _too_steep(found)
        if steep.any():
            steep &= ~_enough(
                theta, model, arrays, t, later, mode, root, grid, steep
            )
        if later is not t:
            # the modes' shares, which a grid good for the survival may miss
            steep |= _far_apart(found)
            larger = np.linalg.norm(apart, axis=1) > steepness
            slope = np.where(larger[:, None], apart, slope)
    each = grid(np.zeros(1, dtype=int))[1].shape[1]
    for rows in _few(np.flatnonzero(~steep), model, each):
        yield rows, functools.partial(grid, rows)
    if steep.any():
        settled = yield from _steep(
            theta, model, arrays, t, later, mode, grid, C, slope, steep
        )
        if warn and not settled:
            _say(warn, _warn_unsettled)


def in_order(parts: Iterable[Part]) -> npt.NDArray:
    """The places of the rows, in order, in ``parts`` put end to end."""
    return np.argsort(np.concatenate([rows for rows, _ in parts]))


def integrals(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    parts: list[Part],
    t: npt.NDArray,
    d: npt.NDArray,
) -> Any:
    """:func:`log_integrals` with the readings, by :func:`placed`'s
    ``parts``."""
    return anp.concatenate(
        [
            log_integrals(
                theta,
                model,
                arrays.take(rows),
                nodes(),
                t[rows],
                d[rows],
                True,
            )
            for rows, nodes in parts
        ]
    )[in_order(parts)]


def fails_in_pieces(
    theta: dict,
    whole: Model,
    model: Model,
    arrays: JointArrays,
    nodes: tuple,
    u: float,
    x: npt.NDArray,
) -> npt.NDArray:
    """The ages, a row for each of ``x``, between which the chance of failing
    by a mode from ``u`` is integrated in turn (the row's last repeated, to
    one length): those ``model``'s age integral was split at (``whole``'s
    not), and ``u`` plus the halves of ``x - u``, down to the first by which
    the cumulative hazard of the median path of those that fail is at most
    :data:`EARLY`. Before them, from ``x`` down, come the pieces that a shape
    above :data:`LARGE_SHAPE` needs (:func:`_by_shape`).

    The failures come early in a long interval, as the survival has died
    away long before its end, and the 15 points of the whole of it see few
    of them: the split between the modes was 0.4% out at ten scales and 8%
    at a thousand."""
    n = len(x)
    zero, start = np.zeros(n), np.full(n, u)

    def log_at(t: npt.NDArray) -> npt.NDArray:
        return np.asarray(
            log_integrand(theta, model, arrays, nodes, t, zero, True)
        )

    log_p = log_at(start)
    seen = np.where(np.isfinite(log_p), log_p, -np.inf)
    p = np.exp(seen - np.max(seen, axis=1, keepdims=True))
    chains = []
    for shape in sorted({*np.ravel(theta["beta"])}, reverse=True):
        if shape > LARGE_SHAPE:
            chains.append(
                _by_shape(shape, p, lambda t: log_p - log_at(t), u, x)
            )
            x = chains[-1][:, -1]

    def median(t: npt.NDArray) -> npt.NDArray:
        H = np.where(p > 0, log_p - log_at(t), np.inf)
        order = np.argsort(np.nan_to_num(H, nan=np.inf), axis=1)
        fails = np.nan_to_num(p * -np.expm1(-H))
        share = np.cumsum(np.take_along_axis(fails, order, 1), axis=1)
        at = np.argmax(share >= 0.5 * share[:, -1:], axis=1)
        return np.take_along_axis(H, order, 1)[np.arange(n), at]

    halves = np.zeros(n, dtype=int)
    for _ in range(MOST_HALVES):
        more = median(u + (x - u) * 0.5**halves) > EARLY
        if not more.any():
            break
        halves += more
    added = np.setdiff1d(model.path.cuts, whole.path.cuts)
    if not halves.any() and not added.size and not chains:
        return np.stack([start, x], axis=1)
    rows = []
    for i, (x_i, count) in enumerate(zip(x, halves)):
        cut = u + (x_i - u) * 0.5 ** np.arange(count, 0, -1)
        above = np.concatenate([[x_i], *(chain[i] for chain in chains)])
        inside = added[(added > u) & (added < np.max(above))]
        rows.append(np.unique(np.concatenate([[u], cut, inside, above])))
    most = max(len(row) for row in rows)
    return np.stack([np.pad(r, (0, most - len(r)), "edge") for r in rows])


def all_in_pieces(
    theta: dict,
    whole: Model,
    model: Model,
    arrays: JointArrays,
    nodes: tuple,
    u: float,
    x: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`fails_in_pieces` for ages ``x`` that share their ``nodes``: one
    row of ages for them all, those of the last of ``x`` with every ``x``
    among them, and how many of its pieces come before each."""
    last = np.array([np.argmax(x)])
    own = tuple(each[last] for each in nodes)
    row = fails_in_pieces(
        theta, whole, model, arrays.take(last), own, u, x[last]
    )[0]
    # (past its last age every path has failed)
    x = np.minimum(x, row[-1])
    row = np.union1d(row, x)
    return row, np.searchsorted(row, x)


def _by_shape(
    shape: float,
    p: npt.NDArray,
    hazard: Callable[[npt.NDArray], npt.NDArray],
    u: float,
    x: npt.NDArray,
) -> npt.NDArray:
    """The ages, a row for each of ``x``, descending, between which the
    failures of a large ``shape`` come: ``x``, or the age by which every path
    has failed where that is before it, and on down by :data:`SHAPE_RISE` of
    the log hazard at a time, to where it has done nothing yet on any path
    (or ``u``). They all come in the last ``1 / shape`` or so of that,
    wherever in ``(u, x]`` it is. ``p``: the paths' shares; ``hazard(t)``:
    their cumulative hazards from ``u`` to the ages ``t``."""
    counts = p > 1e-9

    def least(t: npt.NDArray) -> npt.NDArray:
        H = np.nan_to_num(hazard(t), nan=np.inf)
        return np.min(np.where(counts, H, np.inf), axis=1)

    # between where a path is left and where none is, to a piece's width
    left, none = np.full(len(x), u), np.array(x, dtype=float)
    over = least(x) > NO_MORE
    near = 1.0 + SHAPE_RISE / shape
    for _ in range(MOST_HALVES):
        open_ = over & (none > near * left)
        if not open_.any():
            break
        middle = np.where(left > 0, np.sqrt(left * none), none / 2.0)
        gone = least(middle) > NO_MORE
        none = np.where(open_ & gone, middle, none)
        left = np.where(open_ & ~gone, middle, left)
    H = np.where(counts, np.nan_to_num(hazard(none), nan=np.inf), 1.0)
    # (a double's largest is e^710)
    most = np.log(np.clip(np.max(H), 1.0, 1e300))
    yet = LITTLE_YET if shape <= SHAPES[0][0] else NOTHING_YET
    count = int(np.ceil((yet + most) / SHAPE_RISE))
    down = np.exp(-SHAPE_RISE / shape * np.arange(count + 1))
    return np.maximum(none[:, None] * down, u)


def _alive(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
    root: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(mode, root)``, searched for again from further off for the rows
    where the item cannot be running to ``t`` at the mode found
    (:data:`GONE`): at ages far past any life the search stops on a slope
    so steep that its steps lead nowhere, short of the paths that fall."""
    q = mode.shape[1]
    if not q:
        return mode, root
    with np.errstate(all="ignore"):
        log_H = _log_hazard_at(theta, model, arrays, mode[:, None], t)
    rows = np.flatnonzero(log_H[:, 0] > GONE)
    if not rows.size:
        return mode, root
    sub, at = arrays.take(rows), t[rows]
    none = np.zeros(rows.size)
    C, slope, steepness = _slopes(theta, model, sub, at, mode[rows])[:3]
    with np.errstate(all="ignore"):
        way = np.nan_to_num(slope / steepness[:, None])
    along = np.einsum("nij,nj->ni", C, way)
    out = FAR * 0.8 ** np.arange(31)[::-1]
    a = np.concatenate([[0.0], -out, out])
    b = mode[rows][:, None] + a[None, :, None] * along[:, None]

    def height(b: npt.NDArray) -> npt.NDArray:
        def of(i: Any) -> tuple:
            here = (b[i], np.zeros(b[i].shape[:2]))
            with np.errstate(all="ignore"):
                v = log_integrand(
                    theta, model, sub.take(i), here, at[i], none[i], True
                )
            return (np.nan_to_num(np.asarray(v), nan=-np.inf),)

        return _by_rows(of, model, len(b), b.shape[1])[0]

    first = height(b)
    best = np.argmax(first, axis=1)
    again, scale = modes(
        theta,
        model.layout,
        model.path,
        sub,
        none,
        at,
        model.centre,
        start=b[np.arange(rows.size), best],
    )
    better = height(again[:, None])[:, 0] > first[:, 0]
    mode, root = mode.copy(), root.copy()
    mode[rows[better]], root[rows[better]] = again[better], scale[better]
    return mode, root


def _warn_unsettled() -> None:
    """Say that a prediction may be more than 0.1% out, and what to do."""
    warnings.warn(
        "A prediction of this joint model may be more than 0.1% out: the "
        "marker acts so strongly that the average over the item's varying "
        "path parameters did not settle on the closest grid. Fit with fewer "
        "varying parameters (varying=), or check the marker's effect.",
        stacklevel=caller_stacklevel(),
    )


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
    """The ages to split the hazard's integral at (module docstring): for
    the rows where the marker's part of its log rises or falls by more than
    :data:`SPLIT_FROM` in all, at the mode or three standard deviations
    either way along a column of its root, on a path the item may still be
    running on (:data:`GONE`); no cut for the others, and most often for
    none."""
    q = mode.shape[1]
    n = len(t)
    if not n:
        return []

    def of(i: Any) -> tuple:
        return _spacing(theta, model, arrays.take(i), mode[i], root[i], t[i])

    closest = np.stack(_by_rows(of, model, n, 2 * (1 + 2 * q)))
    cuts = np.zeros(0)
    rises, falls = closest < t
    if rises.any():
        last = np.max(t[rises])
        count = int(min(np.ceil(last / np.min(closest[0])), PIECES))
        cuts = last * np.arange(1, count) / count
    if falls.any():
        # the first ages are all that counts there: close together at them
        last = np.max(t[falls])
        halves = np.arange(1, np.ceil(np.log2(last / np.min(closest[1]))) + 1)
        cuts = np.union1d(cuts, last * 0.5**halves)
    return cuts.tolist()


def _spacing(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    mode: npt.NDArray,
    root: npt.NDArray,
    t: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The least distances apart, for each row, of the cuts that a rise and
    a fall of its hazard need (:func:`_cuts`; ``inf`` where none)."""
    q = mode.shape[1]
    # each row's ages, in sixteenths of its last
    ages = t[:, None] * np.linspace(0.0, 1.0, 17)[1:]
    steps = 3.0 * np.concatenate([np.zeros((1, q)), np.eye(q), -np.eye(q)])
    b = mode[:, None, :] + np.einsum("nij,kj->nki", root, steps)
    params = np.asarray(_path_params(theta, model.layout, arrays.Z, b))
    # (the least distance apart that each way needs, and the age it is to)
    closest = np.full((2, len(t)), np.inf)
    with np.errstate(all="ignore"):
        running = _log_hazard_at(theta, model, arrays, b, t) < GONE
        for th in cause_thetas(theta, model.layout):
            eta = np.asarray(
                predictor(th, model.path, params, ages, model.centre)
            )
            for k, way in enumerate((eta, -eta)):
                total = way - np.minimum.accumulate(way, axis=-1)
                far = running & (np.max(total, axis=-1) > SPLIT_FROM)
                rate = np.max(np.diff(way, axis=-1), axis=-1) * 16.0
                apart = t[:, None] * RISE / np.where(far, rate, 0.0)
                apart = np.where(apart > 0.0, apart, np.inf)
                closest[k] = np.minimum(closest[k], np.min(apart, axis=1))
    return closest[0], closest[1]


def _log_hazard_at(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    b: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The log of the cumulative hazard to ``t``, of every cause, at the
    nodes ``b`` ``(N, K, q)``."""
    each = _log_hazards_at(theta, model, arrays, b, t)
    return np.logaddexp.reduce(each, axis=0)


def _log_hazards_at(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    b: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """:func:`_log_hazard_at` by each cause, ``(causes, N, K)``."""
    n, K = b.shape[:2]
    most = max(1, PART // age_pieces(model.path))
    if n * K > most and n > 1:
        rows = _few(np.arange(n), model, K)
        return np.concatenate(
            [
                _log_hazards_at(theta, model, arrays.take(i), b[i], t[i])
                for i in rows
            ],
            axis=1,
        )
    if K > most:
        # one item's many points (three parameters or more), some at a time
        return np.concatenate(
            [
                _log_hazards_at(theta, model, arrays, b[:, lo : lo + most], t)
                for lo in range(0, K, most)
            ],
            axis=2,
        )
    cumhaz = lifetime_functions(model.layout)[0]
    params = _path_params(theta, model.layout, arrays.Z, b)
    return np.array(
        [
            cumhaz(th, model.path, params, arrays, t, model.centre)
            for th in cause_thetas(theta, model.layout)
        ]
    )


def _slopes(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
) -> tuple[npt.NDArray, ...]:
    """``(C, slope, steepness, steepest, apart)`` of each item: the scale ``C``
    ``(N, q, q)`` of its varying parameters given its readings (the hazard
    left out); the slope ``(N, q)`` of the log of its cumulative hazard to
    ``t`` at the mode, in that scale, and its size; the largest size of it
    :data:`AWAY` from the mode; and the largest difference ``(N, q)`` between
    two causes' own slopes at the mode."""

    def of(i: Any) -> tuple:
        return _slopes_of(theta, model, arrays.take(i), t[i], mode[i])

    q = mode.shape[1]
    return _by_rows(of, model, len(t), 2 * q * (1 + 2 * q))


def _slopes_of(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
) -> tuple[npt.NDArray, ...]:
    """:func:`_slopes` of a few items."""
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
        # ... at the mode, and either way along each column of the scale
        away = np.concatenate([np.zeros((1, q)), np.eye(q), -np.eye(q)]) * AWAY
        h = 1e-3
        around = np.concatenate([np.eye(q), -np.eye(q)]) * h
        points = (away[:, None, :] + around).reshape(-1, q)
        each = _log_hazards_at(
            theta,
            model,
            arrays,
            mode[:, None, :] + np.einsum("nij,kj->nki", C, points),
            t,
        )
        both = np.logaddexp.reduce(each, axis=0)[None]
        # of all the causes together, and of each
        log_H = np.concatenate([both, each])
        log_H = log_H.reshape(-1, N, len(away), 2, q)
        slopes = (log_H[:, :, :, 0] - log_H[:, :, :, 1]) / (2 * h)
        steepness = np.linalg.norm(slopes, axis=3)
        # (where nothing survives, one cause's own is of no matter)
        steepness[1:, both[0, :, 0] > GONE] = 0.0
        steepest = np.max(np.nan_to_num(steepness), axis=(0, 2))
        own = slopes[1:, :, 0]
        between = np.nan_to_num(own[:, None] - own).reshape(-1, N, q)
        most = np.argmax(np.linalg.norm(between, axis=2), axis=0)
        apart = between[most, np.arange(N)]
        slope, steepness = slopes[0, :, 0], steepness[0, :, 0]
        return C, slope, steepness, steepest, apart


def _too_steep(found: tuple) -> npt.NDArray:
    """The mask of the rows whose hazard is too steep for the grid, by what
    :func:`_slopes` ``found``."""
    q = found[1].shape[1]
    steepness, steepest = found[2:4]
    steep = (steepness > STEEP[q]) | (steepest > 1.5 * STEEP[q])
    return np.isfinite(steepness) & steep


def _far_apart(found: tuple) -> npt.NDArray:
    """... and of those whose modes' own slopes are :data:`APART`."""
    return np.linalg.norm(found[4], axis=1) > APART


def _enough(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    later: npt.NDArray,
    mode: npt.NDArray,
    root: npt.NDArray,
    grid: Callable[[npt.NDArray], tuple],
    steep: npt.NDArray,
) -> npt.NDArray:
    """The mask of the ``steep`` rows whose integrals the ``grid`` has
    right: two smaller grids have them within :data:`AGREE`."""
    points = GH_PREDICT[mode.shape[1]]
    rows = np.union1d([0], np.flatnonzero(steep))
    none = np.zeros(len(t))

    def integral(
        grid: Callable[[npt.NDArray], tuple], to: npt.NDArray
    ) -> npt.NDArray:
        each = grid(rows[:1])[1].shape[1]
        with np.errstate(all="ignore"):
            return np.concatenate(
                [
                    np.asarray(
                        log_integrals(
                            theta,
                            model,
                            arrays.take(some),
                            grid(some),
                            to[some],
                            none[some],
                            True,
                        )
                    )
                    for some in _few(rows, model, each)
                ]
            )

    def smaller(points: int) -> Callable[[npt.NDArray], tuple]:
        return lambda some: adaptive_nodes(mode[some], root[some], points)

    log_A = integral(grid, later)
    total = integral(grid, none if later is t else t)
    with np.errstate(all="ignore"):
        scale = np.minimum(1.0, np.expm1(total - log_A))
        if later is t:
            apart = np.abs(np.expm1(log_A[0] - log_A))
            scale[1:] = np.minimum(scale, apart)[1:]
        change = np.zeros(len(rows))
        for fewer in (points - 3, points - 4):
            other = integral(smaller(fewer), later)
            change = np.maximum(change, np.abs(np.expm1(other - log_A)))
        fine = change <= AGREE * np.maximum(scale, LEAST)
    out = np.zeros(len(steep), dtype=bool)
    out[rows] = fine
    return out


def _rules(q: int) -> list[tuple]:
    """The rules across the slope, in turn until the integral settles:
    ``(y, w, rough)``, the points ``(J, q - 1)`` in standard deviations,
    their weights, and the weights of a rougher rule on the same points."""
    if q == 1:
        return [(np.zeros((1, 0)), np.ones(1), np.ones(1))]
    if q == 2:
        # the trapezoid's, against every second point of it
        half = 2 * int(round(FAR_ACROSS / ACROSS_STEP / 2))
        y = ACROSS_STEP * np.arange(-half, half + 1)
        every_second = np.where(np.arange(y.size) % 2 == 0, 2.0, 0.0)
        return [
            (
                y[:, None],
                np.full(y.size, ACROSS_STEP),
                ACROSS_STEP * every_second,
            )
        ]
    rules = []
    for points in ACROSS[q]:
        (y, w), (z, v) = (
            (
                np.sqrt(2.0) * x,
                np.exp(logw + np.sum(x**2, axis=1)) * 2.0 ** ((q - 1) / 2),
            )
            for x, logw in (gh_grid(q - 1, n) for n in (points, points - 2))
        )
        rules.append(
            (
                np.concatenate([y, z]),
                np.concatenate([w, np.zeros(len(z))]),
                np.concatenate([np.zeros(len(y)), v]),
            )
        )
    return rules


def _steep(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    later: npt.NDArray,
    mode: npt.NDArray,
    grid: Callable[[npt.NDArray], tuple],
    C: npt.NDArray,
    slope: npt.NDArray,
    steep: npt.NDArray,
) -> Generator[Part, None, bool]:
    """The parts of the ``steep`` items (module docstring), each as soon as
    its integrals have settled, and at the end whether all of them did."""
    q = mode.shape[1]
    rows = np.flatnonzero(steep)
    # The first axis along the slope, the others across it
    eye = np.broadcast_to(np.eye(q), (len(rows), q, q))
    Q = np.linalg.qr(np.concatenate([slope[rows][:, :, None], eye], axis=2))[0]
    axes = C[rows] @ Q
    log_det = np.log(np.abs(np.linalg.det(C[rows])))
    # (the first row is the age the others' chance of failing is from)
    first = np.nan
    if later is t and not steep[0]:
        start = np.array([0])
        first = log_integrals(
            theta,
            model,
            arrays.take(start),
            grid(start),
            t[:1],
            np.zeros(1),
            True,
        )[0]

    def lines(
        some: npt.NDArray, y: npt.NDArray
    ) -> Iterator[tuple[npt.NDArray, list[_Lines]]]:
        """The integrals along the lines at ``y`` ``(n, J, q - 1)`` of
        the steep rows ``some``, a few of them at a time."""
        size = max(1, CHUNK // (y.shape[1] * age_pieces(model.path)))
        for lo in range(0, len(some), size):
            i = some[lo : lo + size]
            yield (
                i,
                _on_lines(
                    theta,
                    model,
                    arrays.take(rows[i]),
                    None if later is t else t[rows[i]],
                    later[rows[i]],
                    mode[rows[i]],
                    axes[i],
                    y[lo : lo + size],
                    log_det[i],
                ),
            )

    def off(A: Any, rough: Any, total: Any, some: npt.NDArray) -> Any:
        """The change ``rough`` of the integrals ``A`` against what is
        told from them: ``A``, the chance of failing ``total - A``, and
        that from the first row; but :data:`LEAST` of ``A`` at least."""
        with np.errstate(all="ignore"):
            scale = np.minimum(A, total - A)
            if later is t:
                apart = np.abs(np.exp(first - peak[some]) - A)
                scale = np.where(
                    rows[some] == 0, scale, np.minimum(scale, apart)
                )
            return rough / np.maximum(scale, LEAST * A)

    left = np.arange(len(rows))
    peak = np.zeros(len(rows))
    before = np.full(len(rows), np.nan)
    settled = True
    rules = _rules(q)
    for turn, (y, w, rough) in enumerate(rules):
        # (a bend in two parameters is followed below)
        last = turn == len(rules) - 1 and q != 2
        again = []
        for some, parts in lines(
            left, np.broadcast_to(y, (len(left), *y.shape))
        ):
            peak[some] = [np.max(p.log_A) for p in parts]
            A, total = (
                np.array([np.exp(v - peak[i]) for v, i in zip(each, some)])
                for each in (
                    [p.log_A for p in parts],
                    [p.log_total for p in parts],
                )
            )
            if np.isnan(first):
                first = peak[0] + np.log(A[0] @ w)
            change = off(A @ w, np.abs(A @ (rough - w)), total @ w, some)
            # (nan: an age that no item survives to)
            more = change >= SETTLED
            again.append(some[more])
            if last:
                settled &= not np.any(change > ROUGH)
                moved = np.abs(np.exp(before[some] - peak[some]) - A @ w)
                moves = off(A @ w, moved, total @ w, some)
                settled &= not np.any(moves > STILL_MOVES.get(q, np.inf))
                more[:] = False
            before[some] = peak[some] + np.log(A @ w)
            yield from _own_parts(
                model,
                mode,
                rows[some[~more]],
                [_kept([p], [w]) for p, m in zip(parts, more) if not m],
            )
        left = np.concatenate(again)
        if not left.size:
            break
    if q == 2 and left.size:
        # A bend across the slope: Gauss-Kronrod's rule on intervals, of
        # which those furthest from settling are halved
        x, w, rough = _kronrod()
        ends = np.linspace(-FAR_ACROSS, FAR_ACROSS, 5)
        new = [
            (int(i), float(a), float(b))
            for i in left
            for a, b in zip(ends[:-1], ends[1:])
        ]
        pieces: list[_Piece] = []
        for turn in range(HALVINGS):
            low, high = np.array([[a, b] for _, a, b in new]).T
            half = (high - low) / 2
            y = (low + half)[:, None] + half[:, None] * x
            owner = np.array([i for i, _, _ in new])
            found = (
                p for _, some in lines(owner, y[:, :, None]) for p in some
            )
            for span, h, p in zip(new, half, found):
                each, total = (
                    np.exp(v - peak[span[0]]) * h
                    for v in (p.log_A, p.log_total)
                )
                pieces.append(
                    _Piece(
                        *span, each @ w, abs(each @ (rough - w)), total @ w, p
                    )
                )
            of = np.array([p.item for p in pieces])
            A, error, total = (
                np.bincount(of, [getattr(p, name) for p in pieces], len(rows))
                for name in ("A", "error", "total")
            )
            change = off(A[left], error[left], total[left], left)
            least = np.full(len(rows), np.inf)
            unsettled = left[change >= SETTLED]
            least[unsettled] = error[unsettled] / np.bincount(of)[unsettled]
            again = [p for p in pieces if p.error >= least[p.item]]
            if not again or turn == HALVINGS - 1:
                break
            pieces = [p for p in pieces if p.error < least[p.item]]
            new = [
                (p.item, a, b)
                for p in again
                for a, b in (
                    (p.low, (p.low + p.high) / 2),
                    ((p.low + p.high) / 2, p.high),
                )
            ]
        settled &= not np.any(change > ROUGH)
        by_item: dict[int, list[_Piece]] = {int(i): [] for i in left}
        for piece in pieces:
            by_item[piece.item].append(piece)
        yield from _own_parts(
            model,
            mode,
            rows[left],
            [
                _kept(
                    [p.lines for p in own],
                    [w * (p.high - p.low) / 2 for p in own],
                )
                for own in by_item.values()
            ],
        )
    return settled


def _own_parts(
    model: Model, mode: npt.NDArray, rows: npt.NDArray, own: list[tuple]
) -> Iterator[Part]:
    """The parts of ``rows`` with nodes ``(b, log_w)`` of their ``own``, as
    many each time as :data:`PART` takes at the most nodes any of them
    has."""
    pieces = age_pieces(model.path)
    counts = np.array([len(w) for _, w in own], dtype=int)
    lo = 0
    while lo < len(rows):
        widest = np.maximum.accumulate(counts[lo:])
        fits = widest * np.arange(1, len(rows) - lo + 1) * pieces <= PART
        hi = lo + max(1, int(np.sum(fits)))
        some = rows[lo:hi]
        yield some, functools.partial(_filled, mode[some], own[lo:hi])
        lo = hi


def _filled(mode: npt.NDArray, own: list[tuple]) -> tuple:
    """The nodes ``own`` of each row as one array, the shorter rows filled
    up with their mode, of no weight."""
    K = max(1, *(len(w) for _, w in own))
    b = np.repeat(mode[:, None, :], K, axis=1)
    log_w = np.full((len(mode), K), NOTHING)
    for row, (own_b, own_w) in enumerate(own):
        b[row, : len(own_w)] = own_b
        log_w[row, : len(own_w)] = own_w
    return b, log_w


@dataclasses.dataclass
class _Lines:
    """An item's points on some lines: ``b`` ``(K, q)``, their log weights
    along the lines, each one's line and its log integrand; and the logs
    of the lines' integrals, of the item running and of all of it."""

    b: npt.NDArray
    log_w: npt.NDArray
    line: npt.NDArray
    height: npt.NDArray
    log_A: npt.NDArray
    log_total: npt.NDArray


@dataclasses.dataclass
class _Piece:
    """An interval across the slope of the steep row ``item``: its
    integral, that one's error, and the integral of all."""

    item: int
    low: float
    high: float
    A: float
    error: float
    total: float
    lines: _Lines


def _kept(parts: list[_Lines], weights: list) -> tuple:
    """The nodes ``(b, log_w)`` of the lines ``parts`` with ``weights``
    across, but for those at which the integrand is negligible."""
    with np.errstate(divide="ignore"):
        across = [np.log(w)[p.line] for p, w in zip(parts, weights)]
    height = np.concatenate([p.height + w for p, w in zip(parts, across)])
    keep = height > np.max(height) - DROP
    b = np.concatenate([p.b for p in parts])
    log_w = np.concatenate([p.log_w + w for p, w in zip(parts, across)])
    return b[keep], log_w[keep]


@functools.cache
def _kronrod() -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``(x, w, rough)``: the 15 points of Gauss-Kronrod's rule on ``(-1,
    1)``, their weights, and those of Gauss's on 7 of them."""
    x = [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
    ]
    x += [
        0.864864421759769072789712788640926,
        0.741531185599394439863864773280788,
    ]
    x += [
        0.586087235467691130294144258693,
        0.405845151377397166906606412076961,
    ]
    x += [0.207784955007898467600689403773245]
    w = [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
    ]
    w += [
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
    ]
    w += [
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
    ]
    w += [0.204432940075298892414161999234649]
    middle = 0.209482141084727828012999174891714
    gauss = np.zeros(15)
    gauss[1::2] = np.polynomial.legendre.leggauss(7)[1]
    return (
        np.array([*(-np.array(x)), 0.0, *x[::-1]]),
        np.array([*w, middle, *w[::-1]]),
        gauss,
    )


def _on_lines(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    u: npt.NDArray | None,
    t: npt.NDArray,
    mode: npt.NDArray,
    axes: npt.NDArray,
    y: npt.NDArray,
    log_det: npt.NDArray,
) -> list[_Lines]:
    """Each item's integrals along the lines at ``y`` (:func:`_lines`):
    of its survival to ``t``, and of 1 (of its survival to ``u``, where
    given)."""
    b, log_w, line = _lines(theta, model, arrays, t, mode, axes, y)
    log_w = log_w + log_det[:, None]
    with np.errstate(all="ignore"):
        params = _path_params(theta, model.layout, arrays.Z, b)
        every = np.asarray(
            log_prior(theta, model.layout, arrays.Z, b)
            + log_readings(theta, model.path, params, arrays)
            + log_w
        )
        running = every - np.exp(_log_hazard_at(theta, model, arrays, b, t))
        if u is not None:
            every = every - np.exp(_log_hazard_at(theta, model, arrays, b, u))
        sums = []
        for v in (running, every):
            v[np.isnan(v)] = -np.inf
            top = np.max(v, axis=1, keepdims=True)
            total = np.zeros((y.shape[1], len(mode)))
            np.add.at(total, line, np.exp(v - top).T)
            sums.append(np.log(total.T) + top)
    height = running if u is None else every
    return [
        _Lines(b[i], log_w[i], line, height[i], sums[0][i], sums[1][i])
        for i in range(len(mode))
    ]


def _lines(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
    axes: npt.NDArray,
    y: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``(b, log_w, on_line)``: the points of the ``n`` items on the lines
    along the first of their ``axes`` at the distances ``y`` ``(n, J, q -
    1)`` along the others, ``(n, K, q)``; their log weights along the
    lines; and each point's line. A line is in two pieces, from the least
    hazard on it either way, each by Gauss-Legendre in ``v``. With several
    causes the cut is where the cumulative hazard is 1 more than at the peak
    of the integrand on the line, and its width one over the slope of the
    hazard itself there, not of its log."""
    n, J = y.shape[:2]
    base = mode[:, None, :] + np.einsum("nij,nkj->nki", axes[:, :, 1:], y)
    along = axes[:, :, 0]

    def points(a: npt.NDArray) -> npt.NDArray:
        """The parameters at the distances ``a`` ``(n, J, m)``."""
        b = base[:, :, None, :] + a[..., None] * along[:, None, None, :]
        return b.reshape(n, -1, b.shape[-1])

    def hazard(a: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            H = _log_hazard_at(theta, model, arrays, points(a), t)
        return np.nan_to_num(H.reshape(a.shape), nan=HUGE).clip(-HUGE, HUGE)

    far = _reach(theta, model, arrays, t, mode, along)[:, None, None]
    grid = far * np.linspace(-1.0, 1.0, 17)
    grid = np.broadcast_to(grid, (n, J, 17))
    H = hazard(grid)
    least = np.argmin(H, axis=2)[..., None]
    lowest = np.take_along_axis(H, least, axis=2)
    split = np.take_along_axis(grid, least, axis=2)
    if np.any((lowest > 0.0) & (np.abs(split) < far)):
        # a valley between two cuts: its floor
        apart = far / 8.0
        for _ in range(4):
            near = (split + apart * np.linspace(-1, 1, 9)).clip(-far, far)
            height = hazard(near)
            at = np.argmin(height, axis=2)[..., None]
            split = np.take_along_axis(near, at, axis=2)
            lowest = np.take_along_axis(height, at, axis=2)
            apart = apart / 4.0
    several = len(cause_thetas(theta, model.layout)) > 1
    level = np.where(lowest > 0.0, lowest + 1.0, 0.0)
    if several:
        peak = _peaks(theta, model, arrays, t, points, grid)
        at_peak = hazard(peak)
    b, log_w, on_line = [], [], []
    for side in (-1.0, 1.0):
        end = side * far
        if several:
            # what is lost past the peak: a cause that is much the same all
            # along the line may have a cumulative hazard of 1 anywhere on it
            here = np.where(side * (peak - split) > 0.0, at_peak, lowest)
            level = np.maximum(
                np.logaddexp(here, 0.0), here + np.log1p(np.exp(-GONE))
            )
        length = np.abs(end - split)
        if not np.any(length > 0.0):
            continue
        # The cut: Newton's from the first point past it, whence it never
        # overshoots where the hazard's log is convex, as a sum of
        # exponentials' is
        past = (H > level) & (side * (grid - split) > 0.0)
        cut = np.any(past, axis=2, keepdims=True)
        out = np.where(past, side * grid, np.inf).min(axis=2, keepdims=True)
        centre = np.where(cut, side * out, end)
        steep = np.zeros(centre.shape)
        for _ in range(8 if cut.any() else 0):
            h = 1e-5 * far
            three = hazard(centre + h * np.array([-1.0, 0.0, 1.0]))
            steep = np.abs(three[..., 2:] - three[..., :1]) / (2 * h)
            move = (three[..., 1:2] - level) / np.maximum(steep, 1e-9)
            to = centre - side * np.where(cut, move, 0.0)
            centre = np.minimum(
                np.maximum(to, np.minimum(split, end)), np.maximum(split, end)
            )
            if np.all(np.abs(move * steep)[cut] < 0.1):
                break
        if several:
            # (points closer still than by e times gain nothing)
            steep = steep * np.exp(np.clip(level, 0.0, 1.0))
        width = np.where(
            cut, np.minimum(WIDTH / np.maximum(steep, 1e-9), far), far
        )
        step = np.minimum(STEP, AT_MODE / np.hypot(width, centre))
        step = step / model.closer
        first = np.arcsinh((np.minimum(split, end) - centre) / width)
        span = np.arcsinh((np.maximum(split, end) - centre) / width) - first
        count = int(np.ceil(np.max(span / step) * np.pi / 16.0)) * 8
        x, weight = _legendre(count)
        v = first + span * (x + 1.0) / 2.0
        with np.errstate(divide="ignore"):
            each = (
                np.log(width * span / 2.0)
                + np.log(weight)
                + np.log(np.cosh(v))
            )
        b.append(points(centre + width * np.sinh(v)))
        log_w.append(each.reshape(n, -1))
        on_line.append(np.repeat(np.arange(J), count))
    return (
        np.concatenate(b, axis=1),
        np.concatenate(log_w, axis=1),
        np.concatenate(on_line),
    )


def _peaks(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    points: Callable[[npt.NDArray], npt.NDArray],
    grid: npt.NDArray,
) -> npt.NDArray:
    """The distance ``(n, J, 1)`` along each line to the peak of the
    integrand of the survival to ``t``, to a hundredth or so of the reach of
    its ``grid`` ``(n, J, 17)``; ``points``: the parameters at distances."""
    far = grid[:, :1, -1:]
    zero = np.zeros(len(t))
    near, apart = grid, far / 8.0
    peak = grid[..., :1]
    for _ in range(3):
        b = points(near)
        with np.errstate(all="ignore"):
            height = log_integrand(
                theta, model, arrays, (b, np.zeros(b.shape[:2])), t, zero, True
            )
        height = np.nan_to_num(np.asarray(height), nan=-np.inf)
        at = np.argmax(height.reshape(near.shape), axis=2)[..., None]
        peak = np.take_along_axis(near, at, axis=2)
        near = (peak + apart * np.linspace(-1, 1, 9)).clip(-far, far)
        apart = apart / 4.0
    return peak


@functools.lru_cache(maxsize=64)
def _legendre(count: int) -> tuple[npt.NDArray, npt.NDArray]:
    return np.polynomial.legendre.leggauss(count)


def _reach(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    t: npt.NDArray,
    mode: npt.NDArray,
    along: npt.NDArray,
) -> npt.NDArray:
    """The distance ``(n,)`` from the mode by which the log integrand has
    fallen by :data:`DROP` both ways: where the readings and the prior are
    normal in the parameters, :data:`FAR`; further for a path that is
    curved in them."""
    n = len(mode)
    far = np.full(n, FAR)
    for _ in range(6):
        b = mode[:, None, :] + (
            far[:, None, None]
            * np.array([-1.0, 0.0, 1.0])[None, :, None]
            * along[:, None, :]
        )
        with np.errstate(all="ignore"):
            v = np.asarray(
                log_integrand(
                    theta,
                    model,
                    arrays,
                    (b, np.zeros((n, 3))),
                    t,
                    np.zeros(n),
                    True,
                )
            )
        short = np.any(v[:, ::2] > v[:, 1:2] - DROP, axis=1)
        if not short.any():
            break
        far = np.where(short, 2.0 * far, far)
    return far
