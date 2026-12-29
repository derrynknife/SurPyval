"""The best ExpoWeibull or GeneralizedGamma on rows without windows, worked
out and not searched for: ``fit(..., solve=True)``.

At a fixed shape the log-likelihood is concave in the other two numbers, for
rows of every kind (``docs/proofs/larger_families.rst``, Lemma 1). So the best
over these two is one curve over the shape. It is climbed at once at many
shapes; at each of its humps the shape is made exact, and the ceilings of that
page (Theorems 4 to 6, and 8 to 11) say what no member is above, those next to
the laws that the family only comes near to included. Where a ceiling meets a
member that is better than the best one known, the rest is done again from it.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.solved_peaks import (
    Found,
    Peak,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.maximum_proof import not_below_rounding
from surpyval.utils.own_law import known_class

Array = npt.NDArray

#: The families that this is for
FAMILIES = ("ExpoWeibull_", "GeneralizedGamma_")

#: How far above the answer anything may be, for it to be called the best
WITHIN = 1e-6
#: The most work, in shapes times rows: about half a minute
WORK = 29_000_000
#: And the most shapes
_SHAPES = 15_000
#: Where the first is not shown, how far above anything can be is asked for in
#: these steps
_WIDER = (1e-4, 1e-2, 1.0)
#: The rows from which on a ceiling takes about the same number of shapes on
#: any data
_MANY = 20_000
#: The rows of a kind that are enough to look for the places on
_ENOUGH = 1_000
#: A shape beyond which no walk starts
_FAR_OUT = 14.0
#: How often it is begun again from a better member
_AGAIN = 8


class _Family(NamedTuple):
    """What the two families do by names of their own."""

    law: Any
    proof: Any
    grid: Array
    #: The shapes that an answer is looked for between
    ends: "tuple[float, float]"
    params: Any
    moved: Any
    #: About how many shapes a ceiling takes on 100,000 rows and more, one
    #: within WITHIN and each of _WIDER: where that is too much work for the
    #: first, a wider one is asked for at once
    take: "tuple[int, ...]"


def _family(dist: Any) -> "_Family | None":
    # (imported here: the modules of the proofs import the fitters)
    from surpyval.univariate.parametric import (
        _expo_weibull_maximum,
        _generalized_gamma_censored,
    )

    name = known_class(dist)
    if not is_own(dist):
        return None
    if name == "ExpoWeibull_":
        far = np.array([7.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0, 40.0])
        return _Family(
            _expo_weibull_maximum.LAW,
            _expo_weibull_maximum,
            np.concatenate([np.arange(-8.0, 6.1, 0.35), far]),
            (-20.0, 200.0),
            _expo_weibull_maximum.params,
            lambda shape, rho, a, to: (rho, a),
            (285, 250, 210, 170),
        )
    if name == "GeneralizedGamma_":
        out = 0.25 * 1.3 ** np.arange(13)
        return _Family(
            _generalized_gamma_censored._LAW,
            _generalized_gamma_censored,
            np.concatenate([-out[::-1], [-0.12, 0.0, 0.12], out]),
            (-40.0, 40.0),
            _generalized_gamma_censored.parameters,
            _generalized_gamma_censored._moved,
            (175, 150, 120, 90),
        )
    return None


def rows_of(dist: Any, data: Any) -> Any:
    """The rows on the scaled log ages; ``None`` where this method does not
    serve: another family, windows, weights that differ, or one age that
    explains every row."""
    from surpyval.univariate.parametric._maximum_exists import (
        failure_ranges,
        meeting_time,
    )
    from surpyval.univariate.parametric._shape_profile import scaled

    w = getattr(data, "w", None)
    if w is not None and np.ptp(np.asarray(w, dtype=float)) > 0:
        return None
    if _family(dist) is None:
        return None
    # (watched from age 0 on is no truncation)
    tl, tr = np.asarray(data.t, dtype=float).T
    if np.any(tl > 0) or np.any(np.isfinite(tr)):
        return None
    rows = failure_ranges(dist, data)
    if not len(rows.start) or meeting_time(rows) is not None:
        return None
    return scaled(*rows[:3])


def _climbed(
    kind: _Family, rows: Any, start: "tuple[float, float, float]", to: Array
) -> Any:
    """The best other two numbers at the shapes ``to``, from a member."""
    from surpyval.univariate.parametric._shape_profile import climb

    each = (np.full(len(to), v) for v in start)
    rho, a = kind.moved(*each, to)
    return climb(kind.law, rows, to, rho, a)


def _polished(
    kind: _Family, rows: Any, at: "tuple[float, float, float]", step: float
) -> "tuple[float, tuple[float, float, float], bool]":
    """The top of the curve over the shape by the member ``at``, by parabolas
    through three of its values ever closer together, and its value; and
    whether it is a top: level to a twentieth of the way over which the curve
    falls by a number that is well above the values' rounding, on either
    side."""
    best, seen = at, -np.inf
    here = at[0]
    for _ in range(30):
        step = min(step, 0.25 * (kind.ends[1] - kind.ends[0]))
        here = float(np.clip(here, kind.ends[0] + step, kind.ends[1] - step))
        to = np.array([here - step, here, here + step])
        top = _climbed(kind, rows, best, to)
        value = np.where(np.isfinite(top.value), top.value, -np.inf)
        i = int(np.argmax(value))
        if value[i] > seen:
            seen = float(value[i])
            best = float(to[i]), float(top.rho[i]), float(top.a[i])
        off = float(np.max(np.where(np.isfinite(top.error), top.error, 0.0)))
        bend = value[0] - 2.0 * value[1] + value[2]
        if not np.isfinite(bend) or bend >= -4.0 * off:
            # (level to rounding, or a valley)
            here, step = float(to[i]), step * (2.0 if i != 1 else 0.3)
            if abs(bend) <= 4.0 * off and step < 1e-6:
                break
            continue
        away = float(np.clip(0.5 * (value[0] - value[2]) / bend, -2.0, 2.0))
        here += step * away
        # (a fall of 1e-6 from the top tells its place to 1e-4 of the shape's
        # standard error)
        fall = max(1e-6, 8.0 * off)
        close = np.sqrt(-fall / bend) * step
        if abs(away) < 0.05 and close / 2.0 <= step <= 2.0 * close:
            top = _climbed(kind, rows, best, np.array([here]))
            if top.value[0] >= seen - 1e-12 * (1.0 + abs(seen)):
                seen = max(seen, float(top.value[0]))
                best = here, float(top.rho[0]), float(top.a[0])
            return seen, best, True
        step = max(close, 0.2 * step) if i == 1 else step
    return seen, best, False


def _shown(
    kind: _Family,
    rows: Any,
    value: float,
    at: tuple,
    step: float,
    others: "list[float]",
) -> bool:
    """Whether there is a peak within ``step`` of the shape of the member
    ``at`` and nearer than each of the ``others``: the curve is lower at both
    ends of a stretch about it that holds none of them, whatever the other two
    numbers are."""
    from surpyval.univariate.parametric._shape_profile import RADIUS, shapes

    for part in (0.003, 0.03, 0.3, 1.0):
        if any(abs(one - at[0]) <= part * step for one in others):
            break
        to = at[0] + part * step * np.array([-1.0, 1.0])
        each = (np.full(2, v) for v in at)
        rho, a = kind.moved(*each, to)
        ends = shapes(kind.law, rows, to, rho, a, RADIUS)
        if np.all(ends.high < value - _rounding(kind, rows, at)):
            return True
    return False


def _top(
    kind: _Family,
    rows: Any,
    at: "tuple[float, float, float]",
    step: float,
    wide: float,
) -> "tuple[float, tuple[float, float, float], float]":
    """:func:`_polished`, with ``wide`` where that is a top, else 0."""
    value, best, is_top = _polished(kind, rows, at, step)
    return value, best, wide if is_top else 0.0


def _condensed(rows: Any) -> Any:
    """About :data:`_ENOUGH` rows of each kind in place of more: those with
    neighbouring ages as one, at their mean. They only tell where to begin."""
    if max(len(rows.x), len(rows.r), len(rows.l), len(rows.s)) <= _ENOUGH:
        return rows

    def fewer(n: Array, *ages: Array) -> "list[Array]":
        if len(n) <= _ENOUGH:
            return [*ages, n]
        order = np.lexsort(ages[::-1])
        at = np.linspace(0, len(n), _ENOUGH + 1).astype(int)[:-1]
        total = np.add.reduceat(n[order], at)
        mean = [np.add.reduceat((n * y)[order], at) / total for y in ages]
        return [*mean, total]

    return type(rows)(
        *fewer(rows.n_x, rows.x),
        *fewer(rows.n_r, rows.r),
        *fewer(rows.n_l, rows.l),
        *fewer(rows.n_i, rows.s, rows.e),
    )


def _humps(
    kind: _Family, data: Any
) -> "list[tuple[float, tuple[float, float, float], float]]":
    """The tops of the curve that its values on a grid of shapes show, the
    highest first, each with the distance to its neighbours on the grid; 0
    where it is at an end of that, or no top was found by it."""
    every, rows = data.rows, _condensed(data.rows)
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    middle = 0.0, 1.0, float(np.mean(y))
    first = _climbed(kind, rows, middle, np.zeros(1))
    start = 0.0, float(first.rho[0]), float(first.a[0])
    shape = kind.grid
    top = _climbed(kind, rows, start, shape)
    value = np.where(np.isfinite(top.value), top.value, -np.inf)
    near = np.concatenate([[-np.inf], value, [-np.inf]])
    is_top = (near[1:-1] >= near[:-2]) & (near[1:-1] > near[2:])
    out = []
    for i in np.flatnonzero(is_top & np.isfinite(value)):
        at = float(shape[i]), float(top.rho[i]), float(top.a[i])
        if 0 < i < len(shape) - 1:
            wide = float(min(np.diff(shape[i - 1 : i + 2])))
            out.append(_top(kind, rows, at, 0.3 * wide, wide))
        else:
            out.append(_top(kind, rows, at, 0.3, 0.0))
    if rows is not every:
        # (each is made exact on all the rows, from within about a standard
        # error)
        step = 1.0 / np.sqrt(every.units)
        out = [_top(kind, every, at, step, w) for _, at, w in out]
    return sorted(out, key=lambda one: -one[0])


def solve(dist: Any, data: Any, within: float = WITHIN) -> "Found | None":
    """The best answers of ``dist`` on ``data``; ``None`` where the method
    does not serve (:func:`rows_of`).

    Examples
    --------
    >>> from surpyval import ExpoWeibull, SurpyvalData
    >>> from surpyval.univariate.parametric._solved_shapes import (
    ...     solve,
    ... )
    >>> x = [2, 3, 4, 5, 5, 6, 7, 9, 12, 20, 8, 15]
    >>> data = SurpyvalData(x, c=[0] * 10 + [1] * 2)
    >>> found = solve(ExpoWeibull, data)
    >>> found.exists, found.gap <= 1e-6
    (True, True)
    """
    kind, scaled = _family(dist), rows_of(dist, data)
    if kind is None or scaled is None:
        return None
    with np.errstate(all="ignore"):
        return _solved(kind, scaled, within)


def _solved(kind: _Family, data: Any, within: float) -> "Found | None":
    rows, proof = data.rows, kind.proof
    # (an interval takes about as long as sixteen other rows)
    each = len(rows.x) + len(rows.r) + len(rows.l) + 16 * len(rows.s) + 1
    left = min(_SHAPES, WORK // each)
    if each > _MANY:
        # (with that many a ceiling that takes far more shapes than it should
        # does not come nearer: an interval far down the tail can keep it so)
        left = min(left, kind.take[0] * 3 // 2)
    tops = _humps(kind, data)
    if not tops:
        return None
    highest, used, rounds = None, 0, 0
    steps = [within, *(w for w in _WIDER if w > within)]
    enough = [w for w, many in zip(steps, kind.take) if many <= left]
    asked = enough[0] if enough else steps[-1]
    # (members come as near to the best limit as one likes, so nothing can be
    # shown below it)
    limit = proof.best_limit(data) - data.on_the_ages(0.0)
    for _ in range(_AGAIN if enough else 0):
        value, at, _ = tops[0]
        level = max(_as_good(kind, rows, tops)[1], limit)
        rounds += 1
        if limit > value and not abs(at[0]) < _FAR_OUT:
            # (on its way to a limit: the walk starts nearer to the middle)
            to = np.array([np.copysign(_FAR_OUT, at[0])])
            top = _climbed(kind, rows, at, to)
            at = float(to[0]), float(top.rho[0]), float(top.a[0])
            value = float(top.value[0])
        # (``within`` is how far the ceiling is above the member given)
        far = level + asked - value
        found = proof.ceiling(rows, at, level + asked, far, left - used)
        used += found.shapes
        if found.highest is not None:
            highest = found.highest
            break
        if found.best > level + asked:
            tops.insert(0, _top(kind, rows, found.member, 0.05, 0.1))
            tops.sort(key=lambda one: -one[0])
            asked = enough[0]
        else:
            wider = [w for w in _WIDER if w > asked]
            if not wider or used >= left:
                break
            asked = wider[0]
    as_good, level = _as_good(kind, rows, tops)
    value, at, _ = tops[0]
    params = np.array(kind.params(data, at), dtype=float)
    said = proof.exists(data, params)
    level = level if said.exists else max(level, limit)
    gap = np.inf if highest is None else max(highest - level, 0.0)
    gap = not_below_rounding(gap, max(rows.units, abs(value)))
    ended = gap <= within
    why = "" if ended else "its bounds did not come nearer"
    hidden = 4.0 * _rounding(kind, rows, tops[0][1]) > within
    if gap > within and (used >= left or not enough or enough[0] > within):
        why = "that would have taken too much work"
    if not ended and hidden:
        why = "rounding hides the rest"
    best: "list[Peak]" = []
    lower: "list[Peak]" = []
    places: "list[float]" = []
    for k, (value, at, wide) in enumerate(tops):
        if any(abs(at[0] - one) < 1e-3 for one in places):
            continue
        # (a second top is a peak only if it is shown to be one)
        if k and not (
            wide > 0 and _shown(kind, rows, value, at, wide, places)
        ):
            continue
        places.append(at[0])
        own = np.array(kind.params(data, at), dtype=float)
        peak = Peak(at[0], own, data.on_the_ages(value), np.nan, True)
        (best if k in as_good else lower).append(peak)
    # (which of them is the highest hangs on the processor: the one with the
    # largest shape is the first)
    best.sort(key=lambda one: -one.b)
    return Found(
        best if said.exists else [],
        float(gap),
        ended,
        why,
        bool(said.exists),
        data.on_the_ages(limit),
        used * each,
        used,
        rounds,
        tuple(lower),
    )


def _rounding(kind: _Family, rows: Any, at: tuple) -> float:
    from surpyval.univariate.parametric._shape_profile import terms

    return float(terms(kind.law, rows, *(np.array([v]) for v in at)).error[0])


def _as_good(
    kind: _Family, rows: Any, tops: "list[tuple]"
) -> "tuple[set[int], float]":
    """Which of the ``tops``, the highest first, are as good as the first as
    far as their rounding tells, and a number that none of these is below."""
    good, first, least = {0}, 0.0, np.inf
    for k, (value, at, _) in enumerate(tops):
        off = _rounding(kind, rows, at)
        # (and what a climb leaves of the way to the top)
        short = 1e-8 + 1e-13 * abs(value)
        first = value - off if k == 0 else first
        if value + off + short < first:
            break
        good.add(k)
        least = min(least, value - off)
    return good, least
