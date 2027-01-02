r"""Whether a product of spacings has a best answer, and the proof that a
fit by ``how="MPS"`` is it.

The product is a likelihood
---------------------------
Take the ``m`` different ages of the exact failures, in order, ``n_j`` of
them at ``x_j``. The measure adds up

- :math:`\log\{F(x_{j+1}) - F(x_j)\}` for each two neighbours, with
  :math:`\log F(x_1)` before the first and :math:`\log\{1 - F(x_m)\}` after
  the last;
- :math:`(n_j - 1) \log f(x_j)` for each tied age;
- :math:`\log\{1 - F\}` of each unit still running, and :math:`\log F` of
  each found failed;

and, inside a common window, takes the log of the window's probability away
once for each of those. That is, term by term, the log-likelihood of *made
up rows*: one unit that failed between each two neighbours, one found failed
by the first age, one still running at the last, ``n_j - 1`` exact failures
at each tied age, and the censored units as they are, all with the window.
So whatever is proven of the likelihood of such rows holds here, word for
word. A unit known to have failed between two ages is a row as it is, as the
other censored units are: the log of its own chance.

When there is a best answer
---------------------------
*Without an offset or a window*: as the likelihood of the made up rows has
(``_maximum_exists``). For a Weibull, LogNormal, LogLogistic, Normal,
Logistic, Gumbel, GumbelLEV, Gamma, Beta or Gompertz two different ages of
failure are enough, whatever else is in the data: no one age lies both by
the first and after the last, and there is a range between them.

*An Exponential or a Rayleigh with an offset*, with two different ages of
failure: always. With ``z = a + b x`` and ``b > 0``, every spacing is
concave in ``(a, b)``. As ``b`` falls to 0 the spacing between the two
falls to 0; as it grows the share still running after the last does; and
for a given ``b`` the first spacing keeps ``a`` from one side and the last
from the other.

*A Weibull, LogNormal or LogLogistic with an offset*: see
``offset_spacings``.

*A Uniform* on failures alone, ``N`` of them, not all at one age: always. With
``p`` and ``q`` the room before the first and after the last, and ``r`` the
range of the ages, the measure is :math:`\log p + \log q - (N + 1) \log(r + p
+ q)` and a constant. For a given :math:`p + q` it is highest with the two
equal, and then where both are :math:`r / (N - 1)`, the only place where its
slope is 0.

Only one, and the fit is it
---------------------------
For the first seven families, and a BirnbaumSaunders, Exponential or
Rayleigh, the made up rows' log-likelihood is concave in the coordinates of
``fitters.concave``, and so is the measure. Then the planes of
``utils.maximum_proof`` prove the fit the best, as they do a likelihood's.
The rows are worked out here in numpy (``_line_laws``), and the proof takes
about a millisecond.

*None* can only be with every exact failure at one age ``x``. If they are
tied, or some unit is censored at another age, whether there is a best answer
is again that of the made up rows: none if no unit was found failed before
``x`` and none was still running after it, as the law can gather there; and,
for one failure alone at ``x``, none either if the units found failed are on
average no later than those still running (the flat law). The fit then warns
(:func:`best_exists`).

*Many.* With a single failure and no unit at another age the measure is that
of the chance of failure by ``x`` alone, and every member with the best chance
(a half, for the failure by itself) is a best answer: a whole line of them.

*A window* leaves an Exponential's and a Rayleigh's log-likelihood concave,
and the proof is that of the likelihood (:func:`prove_in_window`), slower.

*Open*: any other family in a window; a Gamma, Beta, InverseGaussian or
Gompertz, whose log-likelihood is not known to be concave where a failure is
known to a range; the families of three parameters or more.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN, Proof, prove

from . import _line_laws as laws
from ._line_laws import LineRows, log_likelihood
from .concave import (
    Flat,
    coordinates,
    family_of,
    flat_of,
    prove_in,
    running_at_start,
)

_Array = npt.NDArray[np.float64]


class Spacings(NamedTuple):
    """The rows whose likelihood is the product of spacings of some data."""

    #: The different ages of failure, in order, and how many were at each
    ages: _Array
    ties: _Array
    #: The units found failed and still running, and how many of each
    left: _Array
    n_left: _Array
    right: _Array
    n_right: _Array
    #: The units found failed between two ages, and how many of each
    low: _Array = np.empty(0)
    high: _Array = np.empty(0)
    n_between: _Array = np.empty(0)

    @property
    def known(self) -> _Array:
        """The ages of the failures, or, with none, of the censored rows."""
        return self.ages if self.ages.size else self.all

    @property
    def all(self) -> _Array:
        """Every age in the rows."""
        return np.concatenate(
            [self.ages, self.left, self.right, self.low, self.high]
        )

    @property
    def found(self) -> float:
        """The earliest age by which some unit was found failed, but for the
        failures at a known age."""
        return float(np.min(np.r_[self.left, self.high], initial=np.inf))


def spacings_of(
    x: Any, c: Any, n: Any, dist: Any = None, offset: bool = False
) -> Spacings:
    """The made up rows of data ``x`` (an age for each row, or the two ends
    of a range) with flags ``c`` and counts ``n``: for a fit of ``dist``,
    without the units still running at the start of its support, which say
    nothing (``concave.running_at_start``). A range from the start of the
    support is that of a unit found failed by its end.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     spacings_of,
    ... )
    >>> rows = spacings_of([3.0, 1.0, 3.0, 5.0], [0, 0, 0, 1], [1, 1, 1, 2])
    >>> rows.ages.tolist(), rows.ties.tolist(), rows.right.tolist()
    ([1.0, 3.0], [1.0, 2.0], [5.0])
    >>> import surpyval as sp
    >>> spacings_of([0.0, 3.0], [1, 0], [2, 1], sp.Weibull).right.size
    0
    >>> looked = [[0.0, 2.0], [2.0, 4.0], [3.0, 3.0]]
    >>> rows = spacings_of(looked, [2, 2, 0], [1, 5, 1], sp.Weibull)
    >>> rows.left.tolist(), rows.low.tolist(), rows.high.tolist()
    ([2.0], [2.0], [4.0])
    """
    x, n = np.asarray(x, dtype=float), np.asarray(n, dtype=float)
    c = np.array(c)
    low = high = x
    if x.ndim == 2:
        low, high = x.T
        start = -np.inf
        if dist is not None and not offset and np.isfinite(dist.support[0]):
            start = float(dist.support[0])
        ranges = c == 2
        c[ranges & (low <= start)] = -1
        c[ranges & (high == np.inf)] = 1
        x = np.where(c == -1, high, low)
    between = c == 2
    ages, at = np.unique(x[c == 0], return_inverse=True)
    ties = np.bincount(at.ravel(), n[c == 0], ages.size)
    # (a unit found failed by an infinite age says nothing, nor one still
    # running at minus infinity or at the start of the law)
    left, right = (c == -1) & (x < np.inf), (c == 1) & (x > -np.inf)
    if dist is not None:
        right &= ~running_at_start(dist, x, c, offset)
    return Spacings(
        ages,
        ties,
        x[left],
        n[left],
        x[right],
        n[right],
        low[between],
        high[between],
        n[between],
    )


def as_data(rows: Spacings) -> Any:
    """The made up rows as data of their own (a ``SurpyvalData``)."""
    from surpyval.utils.surpyval_data import SurpyvalData

    left, right = rows.left, rows.right
    ages, tied = rows.ages, rows.ties > 1
    ends = np.concatenate([ages[:1], ages[1:], ages[-1:], ages[tied]])
    starts = np.concatenate([ages[:1], ages[:-1], ages[-1:], ages[tied]])
    first = np.array([-1, *[2] * (ages.size - 1), 1] if ages.size else [])
    flags = np.r_[first, np.zeros(tied.sum())]
    counts = np.r_[np.ones(first.size), rows.ties[tied] - 1.0]
    starts = np.concatenate([starts, left, right, rows.low])
    ends = np.concatenate([ends, left, right, rows.high])
    others = [np.full(left.size, -1), np.ones(right.size)]
    others.append(np.full(rows.low.size, 2))
    return SurpyvalData(
        np.column_stack([starts, ends]),
        c=np.concatenate([flags, *others]).astype(int),
        n=np.concatenate([counts, rows.n_left, rows.n_right, rows.n_between]),
    )


# -- the coordinates ---------------------------------------------------------


class _Line(NamedTuple):
    """A family with ``z = a + b y``, ``y`` the age or its log."""

    law: laws.Law
    #: Whether ``y`` is the log of the age
    logs: bool
    #: The median-like position ``y0`` with ``z = 0``, and ``b``
    to: Callable[..., tuple]
    #: The parameters by them
    back: Callable[..., tuple]
    #: The value ``b`` has whatever the parameters, for a family with one
    only: "float | None" = None


def _log_shape(law: laws.Law) -> _Line:
    return _Line(
        law, True, lambda p: (np.log(p[0]), p[1]), lambda m, b: (np.exp(m), b)
    )


def _scale(law: laws.Law, logs: bool = False) -> _Line:
    return _Line(
        law, logs, lambda p: (p[0], 1.0 / p[1]), lambda m, b: (m, 1.0 / b)
    )


_LINES: "dict[str, _Line]" = {
    "Weibull_": _log_shape(laws.SMALLEST),
    "LogLogistic_": _log_shape(laws.LOGISTIC),
    "LogNormal_": _scale(laws.NORMAL, True),
    "Normal_": _scale(laws.NORMAL),
    "Logistic_": _scale(laws.LOGISTIC),
    "Gumbel_": _scale(laws.SMALLEST),
    "GumbelLEV_": _scale(laws.LARGEST),
    # Weibulls of a known shape: rate x, and (x / sigma)^2 / 2
    "Exponential_": _Line(
        laws.SMALLEST,
        True,
        lambda p: (-np.log(p[0]), 1.0),
        lambda m, b: (np.exp(-m),),
        1.0,
    ),
    "Rayleigh_": _Line(
        laws.SMALLEST,
        True,
        lambda p: (np.log(p[0]) + 0.5 * np.log(2.0), 2.0),
        lambda m, b: (np.exp(m - 0.5 * np.log(2.0)),),
        2.0,
    ),
}

#: With an offset, the first parameter: laws that start at 0, moved and
#: stretched
_MOVED: "dict[str, _Line]" = {
    "Exponential_": _Line(
        laws.EXPONENTIAL,
        False,
        lambda p: (p[0], p[1]),
        lambda m, b: (m, b),
    ),
    "Rayleigh_": _Line(
        laws.RAYLEIGH,
        False,
        lambda p: (p[0], 1.0 / p[1]),
        lambda m, b: (m, 1.0 / b),
    ),
}


class Posed(NamedTuple):
    """A measure as the log-likelihood of rows on a line, in coordinates in
    which it is concave."""

    law: laws.Law
    rows: LineRows
    #: What parameters held at their values leave of the coordinates
    flat: Flat
    to: Callable[[_Array], _Array]
    back: Callable[[_Array], _Array]
    #: Whether a point is in the set
    inside: Callable[[_Array], bool]
    #: A linear function of the coordinates that is added
    line: _Array = np.zeros(2)

    def at(self, s: _Array) -> "tuple[float, _Array, _Array]":
        t = self.flat.up(s)
        value, grad, info = log_likelihood(self.law, self.rows, t)
        A = self.flat.A
        return (
            value + float(self.line @ t),
            A.T @ (grad + self.line),
            A.T @ info @ A,
        )

    def prove(self, t: _Array) -> Proof:
        """The proof from the coordinates ``t``."""
        seen: dict = {}

        def at(s: _Array) -> "tuple[float, _Array, _Array]":
            key = s.tobytes()
            if key not in seen:
                seen[key] = self.at(s)
            return seen[key]

        proof = prove(
            lambda s: at(s)[:2],
            lambda s: at(s)[2],
            self.flat.down(t),
            lambda s: self.inside(self.flat.up(s)),
        )
        return proof._replace(at=self.flat.up(proof.at))


def _rows_on(
    rows: Spacings,
    design: Callable[[_Array], _Array],
    width: Callable[[_Array, _Array], _Array],
    slope: Callable[[_Array], _Array],
) -> LineRows:
    ages, tied = rows.ages, rows.ties > 1
    # (with no exact failure there is no spacing, only the censored rows)
    one = np.ones(ages[:1].size)
    low, high = np.r_[ages[:-1], rows.low], np.r_[ages[1:], rows.high]
    return LineRows(
        design(low),
        width(low, high),
        np.r_[np.ones(ages[1:].size), rows.n_between],
        design(np.r_[ages[:1], rows.left]),
        np.r_[one, rows.n_left],
        design(np.r_[ages[-1:], rows.right]),
        np.r_[one, rows.n_right],
        design(ages[tied]),
        slope(ages[tied]),
        rows.ties[tied] - 1.0,
    )


def _pose_line(
    line: _Line, rows: Spacings, fixed: "dict[int, float]", moved: bool
) -> "Posed | None":
    def y(x: _Array) -> _Array:
        return np.log(x) if line.logs else x

    # From the middle of the ages, so that ``a`` and ``b`` keep their digits
    # where these lie far from 0 for their range
    middle = float(np.median(y(rows.known)))

    def design(x: _Array) -> _Array:
        return np.column_stack([np.ones(x.size), y(x) - middle])

    def width(low: _Array, high: _Array) -> _Array:
        gap = np.log1p((high - low) / low) if line.logs else high - low
        return np.column_stack([np.zeros(low.size), gap])

    def slope(x: _Array) -> _Array:
        by = 1.0 / x if line.logs else np.ones(x.size)
        return np.column_stack([np.zeros(x.size), by])

    equations: list = []
    if line.only is not None:
        equations.append(((0.0, 1.0), line.only))
    for i, value in fixed.items():
        if i == 0:
            m = line.to((value, 1.0))[0]
            equations.append(((1.0, m - middle), 0.0))
        else:
            equations.append(((0.0, 1.0), line.to((1.0, value))[1]))
    if len(equations) > 1:
        return None
    first = min(float(np.min(rows.ages, initial=np.inf)), rows.found)
    first -= middle

    def to(p: _Array) -> _Array:
        m, b = line.to(p)
        return np.array([b * (middle - m), b], dtype=float)

    def back(t: _Array) -> _Array:
        return np.array(line.back(middle - t[0] / t[1], t[1]), dtype=float)

    def inside(t: _Array) -> bool:
        return bool(t[1] > 0 and (not moved or t[0] + t[1] * first > 0))

    return Posed(
        line.law,
        _rows_on(rows, design, width, slope),
        flat_of(2, equations),
        to,
        back,
        inside,
    )


def _pose_birnbaum_saunders(
    rows: Spacings, fixed: "dict[int, float]"
) -> "Posed | None":
    """``z = u sqrt(x / m) - v / sqrt(x / m)``, ``m`` a middle age."""
    if 0 in fixed:
        # (alpha held at a value is no linear equation)
        return None
    middle = float(np.median(rows.known))

    def design(x: _Array) -> _Array:
        root = np.sqrt(x / middle)
        return np.column_stack([root, -1.0 / root])

    def width(low: _Array, high: _Array) -> _Array:
        a, b = np.sqrt(low / middle), np.sqrt(high / middle)
        gap = (high - low) / middle / (a + b)
        return np.column_stack([gap, gap / (a * b)])

    def slope(x: _Array) -> _Array:
        root = np.sqrt(x / middle)
        return np.column_stack([1.0 / root, root**-3]) / (2.0 * middle)

    def to(p: _Array) -> _Array:
        root = np.sqrt(p[1] / middle)
        return np.array([1.0 / (p[0] * root), root / p[0]], dtype=float)

    def back(t: _Array) -> _Array:
        return np.array([(t[0] * t[1]) ** -0.5, middle * t[1] / t[0]])

    equations: list = [((v / middle, -1.0), 0.0) for v in fixed.values()]
    return Posed(
        laws.NORMAL,
        _rows_on(rows, design, width, slope),
        flat_of(2, equations),
        to,
        back,
        lambda t: bool(np.all(t > 0)),
    )


def pose(
    dist: Any, rows: Spacings, offset: bool, fixed: "dict[int, float]"
) -> "Posed | None":
    """The measure of ``dist`` on ``rows`` with no window, in coordinates in
    which it is concave; ``None`` where none are known. ``fixed`` has the
    parameters held at their values, by position (the offset first)."""
    if not rows.known.size:
        return None
    family = family_of(dist)
    if offset:
        line = _MOVED.get(family)
        if line is None or rows.low.size:
            # (an offset can be inside a range, whose lower end then says
            # nothing: another function of the coordinates there)
            return None
        return _pose_line(line, rows, fixed, True)
    if family == "BirnbaumSaunders_":
        return _pose_birnbaum_saunders(rows, fixed)
    line = _LINES.get(family)
    return None if line is None else _pose_line(line, rows, fixed, False)


# -- the answers -------------------------------------------------------------


def windowed(dist: Any, tl: float, tr: float, offset: bool) -> bool:
    """Whether the data are seen through a window: one given that cuts
    something of the family's support off. A support without ends of its own
    (a Uniform's are its parameters, and its ``support`` is not a number) is
    cut by any."""
    low, high = dist.support
    fixed = np.isfinite(low) or np.isfinite(high)
    if offset or (np.isnan(low) or np.isnan(high)) or not fixed:
        return bool(np.isfinite(tl) or np.isfinite(tr))
    return bool(tl > low or tr < high)


#: The families of two parameters that have, at any age above 0, any chance of
#: failure between 0 and 1, whatever one of the two is
_ANY_CHANCE = {name for name, line in _LINES.items() if line.only is None} | {
    "Gamma_",
    "InverseGaussian_",
    "BirnbaumSaunders_",
}

#: Why there are best answers and no single one
_MANY = (
    "every row is at one age and no failure is tied there: every law with "
    "the best chance of failure by it is as good, so that there is no one "
    "best answer"
)


def _one_age(rows: Spacings) -> bool:
    """Whether the measure is one of the chance of failure by one age alone,
    for a family with a second parameter to spare."""
    ages = rows.all
    return bool(
        np.all(ages == ages[0])
        and np.all(rows.ties <= 1)
        and (rows.ages.size or (rows.left.size and rows.right.size))
    )


def first_is_tied(rows: Spacings, end: float = np.inf) -> bool:
    """Whether several units failed at the first age, and none is known to
    have failed before it, as one is that was still running in a window with
    an ``end`` before it. The product of spacings with an offset has no upper
    limit then.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     first_is_tied, spacings_of,
    ... )
    >>> rows = spacings_of([1, 2, 2, 3], [1, 0, 0, 0], [1, 1, 1, 1])
    >>> first_is_tied(rows), first_is_tied(rows, end=1.5)
    (True, False)
    """
    return bool(
        rows.ages.size
        and rows.ties[0] > 1
        and min(rows.found, end) >= rows.ages[0]
    )


def best_exists(
    dist: Any,
    rows: Spacings,
    offset: bool = False,
    fixed: "dict[int, float] | None" = None,
    window: "tuple[float, float]" = (-np.inf, np.inf),
) -> "tuple[bool | None, str]":
    """Whether some parameters of ``dist`` have the highest product of
    spacings, read from the data: ``True`` (with a reason where they are many,
    a whole line of them); ``False``, with the law that it
    keeps rising towards; or ``None``, not known, with why.

    Examples
    --------
    One exact failure at 7, and one before 12: the closer a Weibull gathers
    around 7 the better.

    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     best_exists, spacings_of,
    ... )
    >>> best_exists(sp.Weibull, spacings_of([7.0, 12.0], [0, -1], [1, 1]))[0]
    False
    >>> best_exists(sp.Weibull, spacings_of([7.0, 12.0], [0, 0], [1, 1]))
    (True, '')
    """
    shapes = ("Weibull_", "LogNormal_", "LogLogistic_")
    if (
        offset
        and not fixed
        and family_of(dist) in shapes
        and first_is_tied(rows, window[1])
    ):
        # (in windows too: each has a chance of 1 at most, to divide by)
        return False, (
            f"a law that starts at the first failure ({rows.ages[0]:g}), "
            "with ever more of its mass just after it"
        )
    if windowed(dist, *window, offset):
        return None, "the data are seen through a window"
    if family_of(dist) == "Uniform_" and not offset and not fixed:
        if _uniform(rows) is None:
            return None, "no rule is proven for these rows"
        return True, ""
    if offset:
        family = family_of(dist)
        if family in _MOVED and not fixed and rows.ages.size > 1:
            return True, ""
        return None, "the offset can fall without bound"
    from .._maximum_exists import read_data

    if family_of(dist) in _ANY_CHANCE and _one_age(rows):
        if fixed:
            return None, "every row is at one age"
        return True, _MANY
    names = sorted(dist.param_map, key=dist.param_map.__getitem__)
    held = {names[i]: v for i, v in (fixed or {}).items()}
    answer = read_data(dist, as_data(rows), fixed=held)
    if answer is None:
        return None, "no rule is proven for this fit"
    if answer.limit is None and answer.refusal is None:
        return True, ""
    law = "" if answer.limit is None else answer.limit.what
    if answer.level:
        # (refused as a fit, for having no single best answer)
        return True, _MANY
    if answer.refusal is None:
        return None, f"it has to beat {law}"
    return False, law or "a law that gathers at one time"


def prove_best(
    dist: Any,
    rows: Spacings,
    params: npt.ArrayLike,
    offset: bool = False,
    fixed: "dict[int, float] | None" = None,
    window: "tuple[float, float]" = (-np.inf, np.inf),
) -> "tuple[Proof, npt.NDArray] | None":
    """The proof that no parameters of ``dist`` have a higher product of
    spacings than ``params`` (the offset first), and the parameters it is
    of: these, or those that Newton's method leads to where these are more
    than ``PROVEN_WITHIN`` short in its log. ``None`` where the measure is
    not known to be concave.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     prove_best, spacings_of,
    ... )
    >>> x = [3.0, 5.0, 8.0, 13.0]
    >>> model = sp.Weibull.fit(x, how="MPS")
    >>> rows = spacings_of(x, [0, 0, 0, 0], [1, 1, 1, 1])
    >>> proof, _ = prove_best(sp.Weibull, rows, model.params)
    >>> proof.holds, proof.short_by < 1e-6
    (True, True)
    """
    if windowed(dist, *window, offset):
        return None
    if family_of(dist) == "Uniform_" and not offset and not fixed:
        return _prove_uniform(rows, np.asarray(params, dtype=float))
    posed = pose(dist, rows, offset, fixed or {})
    params = np.asarray(params, dtype=float)
    if posed is None or not posed.flat.A.shape[1]:
        return None
    with np.errstate(all="ignore"):
        t = posed.to(params)
        if not np.all(np.isfinite(t)):
            return None
        proof = posed.prove(t)
        if not proof.holds and offset and not fixed:
            proof = _on_a_kink(posed, rows, params, t) or proof
        return proof, posed.back(proof.at) if proof.moved else params


def prove_in_window(
    dist: Any,
    data: Any,
    params: npt.ArrayLike,
    fixed: "dict[int, float] | None" = None,
) -> "Proof | None":
    """The proof of a fit seen through windows, by that of the likelihood of
    the made up rows ``data`` (``spacings_in_a_window.made_up_rows``), each in
    its own (``concave.prove_in``): an Exponential's or a Rayleigh's, as no
    other is known to be concave with a range inside a window. It takes about
    as long as the fit. ``None`` where there is none.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     prove_in_window,
    ... )
    >>> from surpyval.univariate.parametric.fitters.spacings_in_a_window import (  # noqa: E501
    ...     made_up_rows,
    ... )
    >>> x = [3.0, 5.0, 8.0, 13.0]
    >>> model = sp.Exponential.fit(x, how="MPS", tl=2.0)
    >>> rows = made_up_rows(x, [0] * 4, [1] * 4, (2.0, float("inf")))
    >>> prove_in_window(sp.Exponential, rows, model.params).holds
    True
    """
    known = coordinates(dist, data, fixed or {})
    if known is None:
        return None
    params = np.asarray(params, dtype=float)
    held = [known.held[i](v) for i, v in (fixed or {}).items()]
    proven = prove_in(
        lambda p: dist._neg_ll_func(data, *p, 0.0, 0.0, 1.0),
        (known.to, known.back, known.positive),
        flat_of(params.size, held),
        params,
    )
    return None if proven is None else proven[0]


def _uniform(rows: Spacings) -> "tuple[float, float, float, float] | None":
    """The first and the last age, the room beside each at the Uniform with
    the highest product of spacings, and the number of failures; ``None``
    where this is not known."""
    if rows.ages.size < 2 or rows.all.size > rows.ages.size:
        return None
    first, last = float(rows.ages[0]), float(rows.ages[-1])
    units = float(rows.ties.sum())
    return first, last, (last - first) / (units - 1.0), units


def _prove_uniform(
    rows: Spacings, params: npt.NDArray
) -> "tuple[Proof, npt.NDArray] | None":
    known = _uniform(rows)
    if known is None:
        return None
    first, last, room, units = known
    best = np.array([first - room, last + room])
    p, q = first - params[0], params[1] - last
    if not (p > 0 and q > 0):
        return None
    wide = last - first + 2.0 * room
    short = 2.0 * np.log(room) - np.log(p) - np.log(q)
    short += (units + 1.0) * np.log((params[1] - params[0]) / wide)
    gap = max(float(short), 0.0) + 1e-12
    gap += 64.0 * float(np.finfo(float).eps) * units * abs(np.log(wide))
    if gap <= PROVEN_WITHIN:
        return Proof(params, gap, False), params
    return Proof(best, 1e-12, True), best


def _on_a_kink(
    posed: Posed, rows: Spacings, params: npt.NDArray, t: npt.NDArray
) -> "Proof | None":
    r"""The proof for an Exponential whose best offset is the age ``c`` of a
    unit still running, which adds :math:`-\max(z(c), 0)`: with a kink there,
    so that no slope is 0. For any :math:`0 \le \lambda \le 1` that is at
    most :math:`-\lambda z(c)`, and the two are equal at the offset. So with
    :math:`-\lambda z(c)` in its place the measure is no lower anywhere,
    concave and smooth, and is highest at the offset for the one
    :math:`\lambda` that makes its slope there 0."""
    if posed.law is not laws.EXPONENTIAL or not rows.right.size:
        return None
    c = rows.right[np.argmin(np.abs(rows.right - params[0]))]
    same = rows.right == c
    units = float(rows.n_right[same].sum())
    others = pose_moved(
        rows._replace(right=rows.right[~same], n_right=rows.n_right[~same])
    )
    # z(c) = a + b (c - middle), of the same coordinates (the middle is that
    # of the failures)
    z = np.array([1.0, posed.to(np.array([c, 1.0]))[0] * -1.0])
    if not rows.ages.size or c >= rows.ages[0]:
        return None
    along = others._replace(flat=flat_of(2, [(tuple(z), 0.0)]))
    top = along.prove(np.array([-z[1] * t[1], t[1]]))
    if not top.holds:
        return None
    slope = log_likelihood(others.law, others.rows, top.at)[1]
    share = float(slope @ z) / float(z @ z) / units
    if not 0.0 <= share <= 1.0:
        return None
    proof = others._replace(line=-share * units * z).prove(top.at)
    if not proof.holds or proof.moved:
        return None
    return proof._replace(moved=True)


def pose_moved(rows: Spacings) -> Posed:
    """The measure of an Exponential with an offset."""
    posed = _pose_line(_MOVED["Exponential_"], rows, {}, True)
    assert posed is not None
    return posed
