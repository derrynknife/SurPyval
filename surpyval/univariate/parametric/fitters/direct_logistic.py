"""The maximum-likelihood fit of a logistic law whose log odds are a straight
line in the age, its log, and any covariates, worked out by Newton's steps.

The log odds of having failed by an age are ``z = b y + a + coefs'Z`` with
``b`` above 0. Minus the log-likelihood is convex in the unknowns for units
found failed at a known age, by an age or between two, and for units still
running (known since Pratt, 1981, and Burridge, 1981), so there is one best
answer at most, and Newton's steps, halved while they do not go down enough,
end at it. How far off it is where they end is Theorem 4 of
``docs/proofs/logistic_solved.rst``. ``fitters.direct_shape`` asks for the
answer without covariates.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_triangular
from scipy.special import expit

from surpyval.utils.newton_down import (
    Half,
    descend,
    gap_by,
    half_of,
    lengths,
)

Array = npt.NDArray
#: One over the scale of a logistic law with a spread of 1
_SLOPE = float(np.pi / np.sqrt(3.0))


class Line(NamedTuple):
    """The best straight line for the log odds: ``params`` are ``b``, ``a``
    and the coefficients, with their covariance; the log-likelihood there, but
    for what does not hang on them; the most that it can be higher anywhere;
    how many times the data were looked at; and the slope and the second
    slopes of minus the log-likelihood there."""

    params: Array
    covariance: Array
    log_likelihood: float
    gap: float
    looks: int
    slope: Array
    information: Array


class _Units(NamedTuple):
    """The units: a row of numbers ``r`` for each, with ``z = r @ unknowns``,
    for one that failed between two ages at the first; and its count or
    weight, by what is known of it. ``long`` is how much later the second age
    is. ``every`` are the rows of all ages."""

    failed: Array
    n_failed: Array
    running: Array
    n_running: Array
    found: Array
    n_found: Array
    low: Array
    n_low: Array
    long: Array
    every: Array


class _Look(NamedTuple):
    """At one place: minus the log-likelihood, ``z`` for the units in their
    order, and how much it grows between two ages."""

    value: float
    failed: Array
    running: Array
    found: Array
    low: Array
    apart: Array


def _look(units: _Units, at: Array) -> _Look:
    failed, running, found, low = (
        rows @ at
        for rows in (units.failed, units.running, units.found, units.low)
    )
    apart = at[0] * units.long
    value = float(
        units.n_failed @ (np.abs(failed) + 2.0 * _beyond(np.abs(failed)))
        + units.n_running @ _minus_log(-running)
        + units.n_found @ _minus_log(found)
    )
    if len(units.n_failed):
        value -= float(np.sum(units.n_failed) * np.log(at[0]))
    if len(low):
        # F(z2) - F(z1) = F(z2) S(z1) (1 - e^-(z2 - z1))
        value += float(
            units.n_low
            @ (
                _minus_log(low + apart)
                + _minus_log(-low)
                - np.log(-np.expm1(-apart))
            )
        )
    return _Look(value, failed, running, found, low, apart)


def _beyond(z: Array) -> Array:
    return np.log1p(np.exp(-z))


def _minus_log(z: Array) -> Array:
    """Minus the log of the logistic chance of ``z``."""
    return _beyond(np.abs(z)) + np.maximum(-z, 0.0)


def _slope(units: _Units, look: _Look, at: Array) -> Array:
    out = units.failed.T @ (units.n_failed * np.tanh(0.5 * look.failed))
    out += units.running.T @ (units.n_running * expit(look.running))
    out -= units.found.T @ (units.n_found * expit(-look.found))
    out[0] -= np.sum(units.n_failed) / at[0]
    if len(units.long):
        by_end = units.n_low * expit(-look.low - look.apart)
        out += units.low.T @ (units.n_low * expit(look.low) - by_end)
        in_b = by_end + units.n_low / np.expm1(look.apart)
        out[0] -= float(in_b @ units.long)
    return out


def _bend(z: Array) -> Array:
    return expit(z) * expit(-z)


def _matrix(units: _Units, look: _Look, at: Array) -> Array:
    """The second slopes (logistic_solved, Lemma 1)."""

    def squares(rows: Array, weight: Array) -> Array:
        return rows.T @ (weight[:, None] * rows)

    out = squares(units.failed, 2.0 * units.n_failed * _bend(look.failed))
    out += squares(units.running, units.n_running * _bend(look.running))
    out += squares(units.found, units.n_found * _bend(look.found))
    out[0, 0] += np.sum(units.n_failed) / at[0] ** 2
    if len(units.long):
        n = units.n_low
        out += squares(units.low, n * _bend(look.low))
        second = _second(units)
        out += squares(second, n * _bend(look.low + look.apart))
        half = 0.5 * units.long / np.sinh(0.5 * look.apart)
        out[0, 0] += float(n @ half**2)
    return out


def _second(units: _Units) -> Array:
    rows = units.low.copy()
    rows[:, 0] += units.long
    return rows


def _short_by(
    units: _Units, look: _Look, at: Array, slope: Array, half: Half
) -> "float | None":
    """How far above the least the value there can be (logistic_solved,
    Theorem 4), ``None`` where the look does not say."""
    if not at[0] > 0:
        return None
    in_b = np.zeros((1, len(at)))
    in_b[0, 0] = 1.0 / at[0]
    by_b = float(lengths(half, in_b)[0])
    fastest = float(np.max(lengths(half, units.every)))
    longest = float(np.max(look.apart, initial=0.0))
    fastest = max(fastest, (2.0 + longest) * by_b)
    step = float(lengths(half, slope[None, :])[0])
    if not step * fastest <= 0.5:
        return None
    return gap_by(step, fastest)[0]


def best_line(
    y: Array,
    c: Array,
    n: Array,
    long: "Array | None" = None,
    Z: "Array | None" = None,
) -> "Line | None":
    """The best ``b``, above 0, ``a`` and coefficients for units at ``y`` with
    the codes ``c``, 0 for a failure there, 1 for a unit still running, -1 for
    one that failed by ``y`` and 2 for one that failed between ``y`` and ``y +
    long``; the counts or weights ``n``; and the covariates ``Z``, a column
    for each and none for ``a``. ``None`` where there is no best answer, or it
    was not shown to be the best.

    ``y`` is best counted from an age among the units: its digits are those of
    the answer.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_logistic import (
    ...     best_line,
    ... )
    >>> y, c = np.array([-2.0, 0.0, 1.0, 2.0]), np.array([0, 0, 0, 1])
    >>> found = best_line(y, c, np.ones(4))
    >>> found.params.round(4).tolist(), found.looks < 9
    ([0.8817, -0.4319], True)
    """
    two = c == 2
    m = len(y)
    if not (m and np.all(np.isfinite(y)) and np.all(n > 0)):
        return None
    long = np.zeros(m) if long is None else np.where(two, long, 0.0)
    if not (np.all(np.isfinite(long)) and np.all(long[two] > 0)):
        return None
    Z = np.zeros((m, 0)) if Z is None else np.asarray(Z, dtype=float)
    if not np.all(np.isfinite(Z)):
        return None
    with np.errstate(all="ignore"):
        return _best(
            np.asarray(y, dtype=float),
            np.asarray(c),
            np.asarray(n, dtype=float),
            np.asarray(long, dtype=float),
            Z,
        )


def _best(y: Array, c: Array, n: Array, long: Array, Z: Array) -> Any:
    total = float(np.sum(n))
    share = n / total
    # Each column on a scale with a middle of 0 and a spread of 1
    middle = float(share @ (y + 0.5 * long))
    spread = float(np.sqrt(share @ (y + 0.5 * long - middle) ** 2))
    if not spread > 0:
        spread = float(np.max(long))
    centre = share @ Z
    widths = np.sqrt(share @ (Z - centre) ** 2)
    if not (0 < spread < np.inf and np.all(widths > 0)):
        return None
    rows = np.column_stack(
        [(y - middle) / spread, np.ones(len(y)), (Z - centre) / widths]
    )
    known, runs, by, two = (c == code for code in (0, 1, -1, 2))
    units = _Units(
        rows[known],
        n[known],
        rows[runs],
        n[runs],
        rows[by],
        n[by],
        rows[two],
        n[two],
        long[two] / spread,
        rows,
    )
    if two.any():
        units = units._replace(every=np.vstack([rows, _second(units)]))
    start = np.zeros(rows.shape[1])
    start[0] = _SLOPE
    found = descend(
        lambda at: _look(units, at),
        lambda look, at: _slope(units, look, at),
        lambda look, at: _matrix(units, look, at),
        lambda *seen: _short_by(units, *seen),
        start,
        total,
        # (units that were only looked at have a value at any b)
        anywhere=not (known.any() or two.any()),
    )
    if found is None:
        return None
    half = half_of(found.H)
    assert half is not None
    L, scale = half
    out = solve_triangular(L, np.diag(1.0 / scale), lower=True).T
    # Back to the columns as they were given
    back = np.diag(np.concatenate([[1.0 / spread, 1.0], 1.0 / widths]))
    back[1, 0] = -middle / spread
    back[1, 2:] = -centre / widths
    out = back @ out
    there = np.diag(np.concatenate([[spread, 1.0], widths]))
    there[1, 0] = middle
    there[1, 2:] = centre
    return Line(
        back @ found.at,
        out @ out.T,
        float(-found.value - np.sum(n[known]) * np.log(spread)),
        found.gap,
        found.looks,
        there.T @ found.slope,
        there.T @ found.H @ there,
    )
