r"""Proof of the maximum for constant rates out of one state: competing
risks whose causes are all Exponential, and states that are only ever left
for states that are not left again, seen at any times.

A unit leaves by one of the ways :math:`k`, at the constant rates
:math:`\lambda_k`, :math:`\Lambda` in all. With :math:`T` the time that it
is known to have stayed, a row adds to the log-likelihood

- still there: :math:`-\Lambda T`;
- left by :math:`k` at a known time: :math:`\log \lambda_k - \Lambda T`;
- found to have left by :math:`k` in the :math:`w` after :math:`T`, at a
  time not known: :math:`\log \int_0^w \lambda_k e^{-\Lambda (T + u)} du =
  \log \lambda_k - \Lambda T + \log\{(1 - e^{-\Lambda w}) / \Lambda\}`;
- found to have left so, by a way not known: :math:`-\Lambda T +
  \log(1 - e^{-\Lambda w})`.

(A late entry only moves :math:`T`, as the rates have no memory. A
Rayleigh's hazard is constant in the square of the time, which is put for
the time then.)

**The same rates for every unit** (:func:`split_shortfall`). With
:math:`\pi_k = \lambda_k / \Lambda` every row is one term in :math:`\pi`
and one in :math:`\Lambda`: the log-likelihood is
:math:`\sum_k D_k \log \pi_k + g(\Lambda)`, :math:`D_k` the units known to
have left by :math:`k` and

.. math::
    g(\Lambda) = \sum_{\text{known times}} (\log \Lambda - \Lambda T) +
    \sum_{\text{windows}} \{\log(1 - e^{-\Lambda w}) - \Lambda T\} -
    \sum_{\text{still there}} \Lambda T.

The first is highest at :math:`\pi_k = D_k / \sum_j D_j` and nowhere else
(Gibbs' inequality), and the most it can be above the fit's is a closed
form. Each term of :math:`g` is concave, so planes at two points bound it
(``maximum_proof.ceiling``).

*There is a maximum* exactly where some unit left and the times :math:`T`
are not all 0. If one is not, :math:`g` falls to minus infinity as
:math:`\Lambda` grows, and as it goes to 0. If they all are, no unit is
known to have stayed any time at all: every row is a window that opens at
the unit's entry, and :math:`g` rises for ever.

**Log rates linear in covariates** (:func:`concave_shortfall`),
:math:`\log \lambda_{ik} = \eta_{ik} = d_{ik}' \theta`, with no row whose
way out is not known. Minus the second derivative by :math:`\eta_i` of
a row is, with :math:`m` the mean and :math:`V` the variance of the time
stayed given what was seen,

.. math::
    \mathrm{diag}(\lambda) \, m - V \lambda \lambda'.

For any :math:`v`, :math:`(\sum_k \lambda_k v_k)^2 \le \Lambda \sum_k
\lambda_k v_k^2` (Cauchy and Schwarz), so it is positive semi-definite if
:math:`\Lambda V \le m`. Where the time is known :math:`V` is 0. In a window
:math:`m = T + E(u)` with :math:`u` an Exponential cut off at :math:`w`:
with :math:`y = \Lambda w`,

.. math::
    \Lambda E(u) = 1 - \frac{y}{e^y - 1}, \qquad
    \Lambda^2 V = 1 - \frac{y^2 e^y}{(e^y - 1)^2},

and :math:`\Lambda V \le E(u)` is :math:`y e^y \ge e^y - 1`, which holds at
every :math:`y \ge 0`, as :math:`e^{-y} \ge 1 - y`. So the log-likelihood is
concave in :math:`\theta`, and planes prove the maximum.

*Where the way out is not known* that is not so: such a row alone adds
:math:`\log(1 - e^{-\Lambda w})`, which with two ways out of rates 1 and
:math:`e^{\eta}` curves up in :math:`\eta` where :math:`\eta` is small.
Nothing is proven with covariates and such rows.

*There is a maximum*, with covariates, exactly where every direction
:math:`\delta` of :math:`\theta` along which no row falls in the end is one
along which no row changes (Rockafellar, 1970, *Convex Analysis*, theorem
27.1). With :math:`e_k = d_{ik}' \delta` the change of the log rates of row
``i``, its term does not fall in the end where

- still there: every :math:`e_j \le 0`;
- left by :math:`k`, at a known time or after some :math:`T > 0`: every
  :math:`e_j \le 0` and :math:`e_k = 0`;
- left by :math:`k` in a window that opens at its entry: :math:`e_k \ge 0`
  and :math:`e_k \ge e_j` for every :math:`j` (the term is
  :math:`\log(\lambda_k / \Lambda) + \log(1 - e^{-\Lambda w})`);

(a row of no time in which the unit stayed says nothing, and is left out; one
that left at a known time 0 adds :math:`\eta_{ik}` alone, which has no upper
bound: with such a row nothing but a rise is proven);
and it does not change where every :math:`e_j` is 0, which is where all of
these hold with equality. The conditions are linear in :math:`\delta`, so a
linear program answers it (:func:`has_maximum`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
    not_below_rounding,
)

#: What a row says of its unit: still there, left at a known time, or left
#: in a window.
STAYED, LEFT, WINDOW = 0, 1, 2


class Rows(NamedTuple):
    """What is known of each unit out of one state (the module docstring)."""

    #: ``STAYED``, ``LEFT`` or ``WINDOW``.
    kind: npt.NDArray
    #: The way out, by position; -1 where it stayed, or it is not known.
    way: npt.NDArray
    #: The time that the unit is known to have stayed.
    time: npt.NDArray
    #: The width of the window after that; 0 for no window.
    width: npt.NDArray
    #: How many units.
    n: npt.NDArray


def _window(
    total: npt.NDArray, w: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The mean and the variance of an Exponential of rate ``total`` cut
    off at ``w``."""
    y = total * w
    # (the closed forms lose their digits where y is small)
    small = y < 0.1
    y_ = np.where(small, 1.0, y)
    grown = -np.expm1(-y_)
    ratio = y_ * np.exp(-y_) / grown  # y / (e^y - 1)
    near = 0.5 - y / 12.0 + y**3 / 720.0 - y**5 / 30240.0 + y**7 / 1209600.0
    mean = np.where(small, w * near, (1.0 - ratio) / total)
    near = 1.0 / 12.0 - y**2 / 240.0 + y**4 / 6048.0 - y**6 / 172800.0
    var = np.where(small, w**2 * near, (1.0 - y_ * ratio / grown) / total**2)
    return mean, var


def _stay(rows: Rows, total: npt.NDArray) -> tuple:
    """The mean and the variance of the time each unit stayed, given what
    was seen of it, at the total rates ``total``."""
    mean, var = np.array(rows.time, dtype=float), np.zeros(rows.time.size)
    in_window = rows.kind == WINDOW
    if in_window.any():
        more, var[in_window] = _window(total[in_window], rows.width[in_window])
        mean[in_window] += more
    return mean, var


def split_shortfall(rows: Rows, rates: npt.ArrayLike) -> "float | None":
    r"""The most that the log-likelihood can be above its value at the
    ``rates``, the same for every unit, whatever the rates; ``None`` where
    that is not proven.

    Examples
    --------
    Two units left by the first way, at 1 and 3, one by the second between 2
    and 4, and one was there still at 5:

    >>> import numpy as np
    >>> from surpyval.utils.constant_rates_proof import Rows, split_shortfall
    >>> rows = Rows(
    ...     np.array([1, 1, 2, 0]), np.array([0, 0, 1, -1]),
    ...     np.array([1.0, 3.0, 2.0, 5.0]), np.array([0.0, 0.0, 2.0, 0.0]),
    ...     np.ones(4),
    ... )
    >>> total = 0.2517532
    >>> split_shortfall(rows, [total * 2 / 3, total / 3]) < 1e-7
    True
    >>> print(split_shortfall(rows, [0.2, 0.2]))
    None
    """
    rates = np.asarray(rates, dtype=float)
    total = float(rates.sum())
    named = rows.way >= 0
    left = np.bincount(rows.way[named], rows.n[named], rates.size)
    if not (np.all(rates > 0) and np.isfinite(total) and left.sum() > 0):
        return None
    # D sum p log(p / pi), of terms that are not negative:
    # r - 1 - log r, r = pi / p
    p = left / left.sum()
    if not np.all(p > 0):
        return None
    off = (rates / total - p) / p
    shares = float(left @ (off - np.log1p(off)))

    gone = rows.kind == LEFT
    in_window = rows.kind == WINDOW
    w, T = rows.width[in_window], float(rows.n @ rows.time)
    deaths, n_w = float(rows.n[gone].sum()), rows.n[in_window]

    def slope(at: npt.NDArray) -> npt.NDArray:
        y = at[0] * w
        return np.array([deaths / at[0] - T + n_w @ (w / np.expm1(y))])

    y = total * w
    curve = deaths / total**2 + float(
        n_w @ (w / (2.0 * np.sinh(0.5 * np.minimum(y, 1e3)))) ** 2
    )
    if not curve > 0:
        return None
    of_total = ceiling(
        slope,
        np.array([total]),
        np.array([[curve**-0.5]]),
        lambda at: bool(at[0] > 0),
    )
    if of_total is None or not np.isfinite(shares):
        return None
    return max(shares, 0.0) + of_total


def _log_rates(design: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
    return np.asarray(np.einsum("nkp,p->nk", design, theta))


def slope_and_information(
    rows: Rows,
    design: npt.NDArray,
    theta: npt.NDArray,
    offset: npt.ArrayLike = 0.0,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The gradient of the log-likelihood by ``theta``, and minus its
    second derivative, where the log rates are ``design @ theta + offset``
    (``design`` is ``(rows, ways, parameters)``) and every way out is
    known."""
    rate = np.exp(_log_rates(design, theta) + offset)
    mean, var = _stay(rows, rate.sum(axis=1))
    by_rate = -rate * mean[:, None]
    named = np.flatnonzero(rows.way >= 0)
    by_rate[named, rows.way[named]] += 1.0
    g = np.einsum("n,nk,nkp->p", rows.n, by_rate, design)
    H = np.einsum(
        "nk,nkp,nkq->pq", (rows.n * mean)[:, None] * rate, design, design
    )
    spread = np.einsum("nk,nkp->np", rate, design)
    H -= np.einsum("n,np,nq->pq", rows.n * var, spread, spread)
    return g, H


def concave_shortfall(
    rows: Rows,
    design: npt.NDArray,
    theta: npt.ArrayLike,
    offset: npt.ArrayLike = 0.0,
) -> "float | None":
    r"""The most that the log-likelihood can be above its value at
    ``theta``, whatever ``theta``, where the log rates are ``design @ theta
    + offset``; ``None`` where that is not proven. ``design`` is ``(rows,
    ways, parameters)``.

    Examples
    --------
    The rates of :func:`split_shortfall`'s example, a parameter each:

    >>> import numpy as np
    >>> from surpyval.utils.constant_rates_proof import (
    ...     Rows, concave_shortfall
    ... )
    >>> rows = Rows(
    ...     np.array([1, 1, 2, 0]), np.array([0, 0, 1, -1]),
    ...     np.array([1.0, 3.0, 2.0, 5.0]), np.array([0.0, 0.0, 2.0, 0.0]),
    ...     np.ones(4),
    ... )
    >>> design = np.broadcast_to(np.eye(2), (4, 2, 2))
    >>> rates = 0.2517532 * np.array([2 / 3, 1 / 3])
    >>> concave_shortfall(rows, design, np.log(rates)) < 1e-7
    True
    """
    theta = np.asarray(theta, dtype=float)
    if np.any((rows.kind != STAYED) & (rows.way < 0)):
        return None
    with np.errstate(all="ignore"):
        g, H = slope_and_information(rows, design, theta, offset)
        S = inverse_root(H)
        if S is None:
            return None
        return ceiling(
            lambda t: slope_and_information(rows, design, t, offset)[0],
            theta,
            S,
            lambda t: True,
            g,
        )


def proven(gap: "float | None", neg_ll: float) -> "float | None":
    """The ``maximum_gap`` of a fit that can be ``gap`` below the maximum,
    where that is little enough to be a proof; else ``None``."""
    if gap is None or not gap <= PROVEN_WITHIN:
        return None
    return not_below_rounding(gap, neg_ll)


def has_maximum(
    rows: Rows, design: "npt.NDArray | None" = None
) -> "tuple[bool | None, str]":
    """Whether the log-likelihood has a highest value that some finite
    parameters reach, and why: ``True``, ``False``, or ``None`` where that
    is not known. ``design`` as for :func:`concave_shortfall`; without it
    each way out has one rate, the same for every unit.

    A way out that no unit is known to have taken has its best rate at 0,
    which is no log rate: leave it out first.

    Examples
    --------
    Every unit was found to have left at the first look:

    >>> import numpy as np
    >>> from surpyval.utils.constant_rates_proof import Rows, has_maximum
    >>> rows = Rows(
    ...     np.array([2, 2]), np.array([0, 1]), np.zeros(2),
    ...     np.array([2.0, 1.0]), np.ones(2),
    ... )
    >>> has_maximum(rows)
    (False, 'no unit is known to have stayed for any time')
    """
    if design is None:
        if not np.any(rows.n[rows.kind != STAYED] > 0):
            return False, "no unit left"
        if not float(rows.n @ rows.time) > 0:
            return False, "no unit is known to have stayed for any time"
        return True, "some units left, and some are known to have stayed"
    if np.any((rows.kind != STAYED) & (rows.way < 0)):
        return None, "how some units left is not known"
    rise = rising_direction(rows, design)
    if rise is None:
        return None, "no direction was proven, or ruled out"
    if rise.size:
        return False, "the log-likelihood rises for ever along a direction"
    if np.any((rows.kind == LEFT) & ~(rows.time > 0) & (rows.n > 0)):
        # (a density at time 0 has no upper bound to argue by)
        return None, "a unit left at the very time of its entry"
    return True, "the log-likelihood falls in the end in every direction"


def rising_direction(rows: Rows, design: npt.NDArray) -> "npt.NDArray | None":
    """A direction of the parameters along which the log-likelihood rises
    for ever: no row falls in the end, and one rises (the module docstring).
    Proven in exact arithmetic, for the ``design`` as it is in floating
    point. Empty where a linear program finds none, and ``None`` where the
    two do not agree, or a way out is not known.

    Examples
    --------
    A group, the second column, from which every unit left by the first way
    at its first look, and another in which both were seen:

    >>> import numpy as np
    >>> from surpyval.utils.constant_rates_proof import Rows, rising_direction
    >>> rows = Rows(
    ...     np.array([2, 1, 1, 0]), np.array([0, 0, 1, -1]),
    ...     np.array([0.0, 3.0, 2.0, 5.0]), np.array([1.0, 0.0, 0.0, 0.0]),
    ...     np.ones(4),
    ... )
    >>> z = np.array([1.0, 0.0, 0.0, 0.0])
    >>> design = np.zeros((4, 2, 4))
    >>> design[:, 0, 0] = design[:, 1, 2] = 1
    >>> design[:, 0, 1] = design[:, 1, 3] = z
    >>> rising_direction(rows, design)
    array([ 0.,  1.,  0., -1.])
    """
    from scipy.optimize import linprog

    if np.any((rows.kind != STAYED) & (rows.way < 0)):
        return None
    if not np.all(np.isfinite(rows.width)):
        return None
    # A row that says nothing puts no condition on a direction, and does not
    # rise: a unit seen for no time, or of which there are none
    says = (rows.n > 0) & ((rows.kind != STAYED) | (rows.time > 0))
    rows, design = Rows(*(v[says] for v in rows)), design[says]
    d = design.shape[2]
    if not len(design):
        return np.zeros(0)
    # (one that left at time 0 adds the log of its own intensity alone)
    at_0 = (rows.kind == LEFT) & ~(rows.time > 0)
    fresh = (rows.kind == WINDOW) & ~(rows.time > 0)
    # Each condition as an ``a`` with ``a @ direction <= 0``, or 0; those of
    # a window from the entry are of differences, taken exactly below
    late = np.flatnonzero((rows.way >= 0) & ~fresh & ~at_0)
    named = design[fresh, rows.way[fresh]]
    pairs = np.concatenate(
        [
            _pairs(design[~fresh & ~at_0].reshape(-1, d)),
            _pairs(-design[at_0, rows.way[at_0]]),
            np.stack([np.zeros_like(named), named], axis=1),
            np.stack(
                [
                    design[fresh],
                    np.broadcast_to(named[:, None], design[fresh].shape),
                ],
                axis=2,
            ).reshape(-1, 2, d),
        ]
    )
    pairs = np.unique(pairs, axis=0)
    level = np.unique(design[late, rows.way[late]], axis=0)
    unit = np.abs(design).reshape(-1, d).max(axis=0)
    unit = np.where(unit > 0, unit, 1.0)
    A = (pairs[:, 0] - pairs[:, 1]) / unit
    if not np.any(A):
        return np.zeros(0)
    equal = level.size > 0
    # The furthest that the conditions can be from equalities
    found = linprog(
        A.sum(axis=0),
        A_ub=A,
        b_ub=np.zeros(len(A)),
        A_eq=level / unit if equal else None,
        b_eq=np.zeros(len(level)) if equal else None,
        bounds=[(-1.0, 1.0)] * d,
        method="highs",
    )
    if found.status != 0:
        return None
    if -found.fun <= 1e-9:
        return np.zeros(0)
    near = np.abs(A @ found.x) <= 1e-7
    exact = _exactly(pairs, level, near, found.x / unit)
    if exact is None:
        return None
    return exact


def _pairs(low: npt.NDArray) -> npt.NDArray:
    return np.stack([low, np.zeros_like(low)], axis=1)


def _exactly(
    pairs: npt.NDArray, level: npt.NDArray, near: npt.NDArray, x: npt.NDArray
) -> "npt.NDArray | None":
    """The direction ``x`` moved to where the conditions it all but meets
    with equality (``near``, and ``level``) are met exactly, if all of them
    then hold, and one is not an equality; else ``None``."""
    from fractions import Fraction

    def exact(row: npt.NDArray) -> list:
        return [Fraction(float(v)) for v in row]

    conditions = [
        [a - b for a, b in zip(exact(p), exact(q))] for p, q in pairs
    ]
    d = x.size
    held = [r for r, is_near in zip(conditions, near) if is_near]
    held += [exact(r) for r in level]
    # Reduced to echelon form: each pivot column in terms of the others
    solved: dict[int, list] = {}
    for row in held:
        row = list(row)
        for j, other in solved.items():
            if row[j]:
                by = row[j]
                row = [a - by * b for a, b in zip(row, other)]
        size = [abs(v) for v in row]
        if not any(size):
            continue
        j = size.index(max(size))
        row = [v / row[j] for v in row]
        for i, other in solved.items():
            if other[j]:
                by = other[j]
                solved[i] = [a - by * b for a, b in zip(other, row)]
        solved[j] = row
    largest = float(np.abs(x).max())
    out = [
        (
            Fraction(float(v) / largest).limit_denominator(10**6)
            if abs(v) > 1e-9 * largest
            else Fraction(0)
        )
        for v in x
    ]
    for j, row in solved.items():
        out[j] = -sum(
            (row[i] * out[i] for i in range(d) if i not in solved),
            Fraction(0),
        )
    slack = [sum(a * b for a, b in zip(row, out)) for row in conditions]
    if max(slack) > 0 or min(slack) == 0:
        return None
    return np.array([float(v) for v in out])
