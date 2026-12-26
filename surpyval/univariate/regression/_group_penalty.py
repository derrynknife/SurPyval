"""The group penalty of a penalised regression (``penalty_groups=``): the
columns of a group, such as the dummy columns of one categorical covariate,
enter the model or leave it together (Yuan and Lin 2006).

The penalised fit minimises

.. math::
    \\frac{1}{N} \\ell(\\theta) + \\sum_g \\lambda_g \\left(
        \\frac{1 - a}{2} \\lVert\\gamma_g\\rVert^2
        + a \\sqrt{p_g} \\, \\lVert\\gamma_g\\rVert \\right),

with :math:`p_g` the number of columns of the group and
:math:`\\lVert\\cdot\\rVert` the Euclidean norm (not squared, so a group's
coefficients are all 0 or, in general, none of them is). With groups of one
column it is the objective of
:mod:`surpyval.univariate.regression._penalised`, term by term.

**Standardisation within a group.** There are two in use and they give
different answers: dividing each column by its standard deviation, and
orthonormalising the group. ``standardise=True`` is the second here:
:math:`\\gamma_g` are the coefficients of the group's columns made
uncorrelated with variance 1 over the units, so
:math:`\\lVert\\gamma_g\\rVert` is the standard deviation, over the units, of
what the group adds to the linear predictor,
:math:`\\operatorname{sd}(Z_g \\beta_g)` (Simon and Tibshirani 2012: the
penalty on the group's fit). The answer then does not depend on how the
group is coded: the reference level of a categorical covariate, or any
other invertible recoding of the group's columns, changes the coefficients
and not the predictions. (So long as the unpenalised fit has that property:
the baseline must take up a constant in the linear predictor, as Cox's, a
Weibull's hazard, a scale parameter of an AFT model and a Royston-Parmar
spline do. A Weibull baseline of a proportional *odds* model does not, and
its unpenalised fit depends on the reference level too.) For one column it is
the division by the standard deviation. It needs the group's columns to be
linearly independent.
``standardise=False`` takes :math:`\\gamma_g = \\beta_g`; the first kind is
that, on covariates divided by their standard deviations beforehand.

The solver is a proximal Newton search: at each point the smooth part is
replaced by its quadratic model, whose minimum with the penalty is found by
block coordinate descent (each group's own problem solved exactly, by its
secular equation) and Newton steps on the groups not at 0, and a line search
keeps the objective falling. It ends on the optimality conditions, which are
then checked as for the lasso: the gradient of a group at 0 no longer than
its weight, and 0 elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from ._penalised import _rise, curves_at_a_peak

_EPS = float(np.finfo(float).eps)

#: The fits that take ``penalty_groups``, for a refusal's advice.
CARRIED_BY = (
    "It is built for CoxPH and for the parametric proportional hazards, "
    "accelerated failure time and proportional odds families (WeibullPH, "
    "WeibullAFT, WeibullPO and the others, and RoystonParmarPH and "
    "RoystonParmarPO), their fit, fit_tvc and fit_tvc_timeline"
)


def resolve_groups(
    penalty_groups: Any,
    p: int,
    names: list[str] | None = None,
    terms: dict[str, list[str]] | None = None,
) -> tuple:
    """``penalty_groups`` as one label (a string or an integer) per column
    of ``Z``, ``None`` for a column on its own, or a ``ValueError``.

    It is given so, or as a mapping of each group's name to its columns, by
    their positions or their ``names`` (those of a DataFrame ``Z``); the
    columns it leaves out are on their own.

    With a formula (``terms``, the names of each term's columns) a mapping
    may name a term for all its columns, the columns that it leaves out are
    grouped by their term, and ``"terms"`` groups every column so."""
    if isinstance(penalty_groups, str) and penalty_groups == "terms":
        if terms is None:
            raise ValueError(
                "penalty_groups='terms' makes a group of each term of a "
                "formula, and this fit has none: give the covariates to "
                "fit_from_df as `formula`, or `penalty_groups` as a dict of "
                "each group's name to its columns."
            )
        penalty_groups = {}
    if isinstance(penalty_groups, Mapping):
        labels = _labels_of_mapping(penalty_groups, p, names, terms or {})
        return _with_terms(labels, names, terms or {})
    if isinstance(penalty_groups, (str, bytes)) or not hasattr(
        penalty_groups, "__len__"
    ):
        raise ValueError(
            "`penalty_groups` must be one label per covariate column, or a "
            "dict of each group's name to its columns (or 'terms', with a "
            "formula); got {!r}.".format(penalty_groups)
        )
    given = list(penalty_groups)
    if len(given) != p:
        raise ValueError(
            "`penalty_groups` must have one label per covariate column ({}); "
            "got {}. Give None for a column on its own, or a dict of each "
            "group's name to its columns.".format(p, len(given))
        )
    return tuple(_label(v) for v in given)


def _label(value: Any) -> Any:
    """A group's label as a plain string or integer (or ``None``)."""
    if value is None:
        return None
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError(
        "A label in `penalty_groups` must be a string or a whole number (or "
        "None for a column on its own); got {!r}.".format(value)
    )


def _with_terms(
    labels: tuple, names: list[str] | None, terms: dict[str, list[str]]
) -> tuple:
    """``labels`` with the columns in no group, of a term of several columns,
    in a group of their term's name (which no group has yet)."""
    if names is None:
        return labels
    out = list(labels)
    for term, columns in terms.items():
        left = [
            j
            for j, name in enumerate(names)
            if labels[j] is None and name in columns
        ]
        if len(left) > 1:
            label = term
            while label in labels:
                label += " (the rest)"
            for j in left:
                out[j] = label
    return tuple(out)


def _labels_of_mapping(
    groups: Mapping,
    p: int,
    names: list[str] | None,
    terms: dict[str, list[str]],
) -> tuple:
    labels: list = [None] * p
    for key, columns in groups.items():
        label = _label(key)
        if label is None:
            raise ValueError(
                "A group in `penalty_groups` needs a name; got None."
            )
        if isinstance(columns, (str, int, np.integer)):
            columns = [columns]
        columns = list(columns)
        if not columns:
            raise ValueError(
                "The group {!r} of `penalty_groups` has no columns; leave "
                "it out.".format(key)
            )
        # (a term stands for its columns, unless a column has its name)
        columns = [
            column
            for given in columns
            for column in (
                terms[given]
                if given in terms and given not in (names or [])
                else [given]
            )
        ]
        for column in columns:
            j = _position(column, p, names, terms)
            if labels[j] is not None:
                raise ValueError(
                    "Column {!r} is given twice in `penalty_groups` (in {!r} "
                    "and {!r}); a column belongs to one group.".format(
                        column, labels[j], label
                    )
                )
            labels[j] = label
    return tuple(labels)


def _position(
    column: Any,
    p: int,
    names: list[str] | None,
    terms: dict[str, list[str]],
) -> int:
    """The position in ``Z`` of a column named, or numbered, in a group."""
    if isinstance(column, (int, np.integer)):
        if not 0 <= column < p:
            raise ValueError(
                "`penalty_groups` names column {} of a Z with columns 0 to "
                "{}.".format(column, p - 1)
            )
        return int(column)
    if names is None:
        raise ValueError(
            "`penalty_groups` names the column {!r}, but Z has no column "
            "names: give Z as a DataFrame to `fit`, or the column's "
            "position (from 0).".format(column)
        )
    at = [j for j, name in enumerate(names) if name == str(column)]
    if len(at) != 1:
        raise ValueError(
            "`penalty_groups` names the column {!r}, which is {} of Z "
            "({}){}.".format(
                column,
                "not a column" if not at else "the name of several columns",
                ", ".join(names),
                (
                    f", nor a term of the formula ({', '.join(terms)})"
                    if terms and not at
                    else ""
                ),
            )
        )
    return at[0]


def group_columns(labels: tuple) -> list[npt.NDArray]:
    """The columns of each group, in the order of their first columns; a
    column with the label ``None`` is a group of its own."""
    found: dict = {}
    for j, label in enumerate(labels):
        key = ("alone", j) if label is None else ("group", label)
        found.setdefault(key, []).append(j)
    return [np.array(v, dtype=int) for v in found.values()]


def check_grouped_penalty(
    pen: npt.NDArray, l1_ratio: float, labels: tuple
) -> None:
    """Refuse a penalty that has no group part, or that differs between the
    columns of one group."""
    if l1_ratio == 0.0 and np.any(pen > 0):
        raise ValueError(
            "`penalty_groups` has no effect with l1_ratio=0, a ridge "
            "penalty, which sets no coefficient to 0: leave l1_ratio out for "
            "the group lasso (or give a value between 0 and 1, for a ridge "
            "part beside it), or leave `penalty_groups` out."
        )
    for columns in group_columns(labels):
        if np.any(pen[columns] != pen[columns[0]]):
            raise ValueError(
                "The columns of one group take one penalty: `penalizer` is "
                "{} for the columns {} of the group {!r}. Give them the "
                "same value.".format(
                    pen[columns].tolist(),
                    columns.tolist(),
                    labels[columns[0]],
                )
            )


def group_transform(
    Z: npt.NDArray,
    weights: npt.NDArray,
    scale: npt.NDArray,
    labels: tuple,
    standardise: bool,
) -> npt.NDArray:
    """The matrix :math:`T` of :math:`b = T \\gamma`: ``b`` the coefficients
    of the columns divided by ``scale``, ``gamma`` those of the
    orthonormalised groups. It is the identity without standardisation and
    on the groups of one column."""
    from surpyval.univariate.regression._aliasing import (
        aliased_columns,
        constant_columns,
        describe_columns,
    )

    p = Z.shape[1]
    T = np.eye(p)
    if not standardise:
        return T
    w = np.asarray(weights, dtype=float)
    for columns in group_columns(labels):
        if columns.size == 1:
            continue
        Zg = Z[:, columns]
        centred = (Zg - w @ Zg / w.sum()) / scale[columns]
        C = (w[:, None] * centred).T @ centred / w.sum()
        bad = aliased_columns(C, Zg, constant_columns(Zg))
        if bad.size:
            raise ValueError(
                "The columns of the group {!r} of `penalty_groups` are not "
                "linearly independent over the units: column(s) {} of Z are "
                "constant, or combinations of the others with a constant, "
                "and standardise=True makes the group's columns "
                "uncorrelated, which needs them independent. Leave the "
                "column(s) out of Z (for the dummy columns of a categorical "
                "covariate, the reference level's and any level with no "
                "rows), or give standardise=False.".format(
                    labels[columns[0]], describe_columns(columns[bad])
                )
            )
        # C = L L', so |L'b| is sd(Z_g b) and b = L'^-1 gamma
        L = np.linalg.cholesky(C)
        T[np.ix_(columns, columns)] = np.linalg.inv(L).T
    return T


class GroupedSolution(NamedTuple):
    """The solver's answer in ``theta``; the fields are those of
    :class:`~surpyval.univariate.regression._penalised.PenalisedResult`."""

    x: npt.NDArray
    fun: float
    verified: bool
    violation: float
    effective_df: float


class _Problem(NamedTuple):
    """The smooth part with its derivatives, the ``blocks`` (the entries of
    ``theta`` of each penalised group) with the ``weights`` of their norms,
    and the ``free`` entries."""

    fun: Callable[[npt.NDArray], float]
    grad: Callable[[npt.NDArray], npt.NDArray]
    hess: Callable[[npt.NDArray], npt.NDArray]
    blocks: list[npt.NDArray]
    weights: npt.NDArray
    free: npt.NDArray

    def norms(self, theta: npt.NDArray) -> npt.NDArray:
        return np.array([np.linalg.norm(theta[b]) for b in self.blocks])

    def total(self, theta: npt.NDArray) -> float:
        return float(self.fun(theta)) + float(
            np.sum(self.weights * self.norms(theta))
        )

    def breaches(
        self, theta: npt.NDArray, g: npt.NDArray
    ) -> tuple[float, float]:
        """How far ``theta`` is from optimal, ``g`` the smooth part's
        gradient there: the largest entry of the objective's gradient over
        the free entries and the groups not at 0, and the largest excess of
        a gradient's length over the weight among the groups at 0."""
        moving = [np.abs(g[self.free])]
        at_zero = [0.0]
        for b, w in zip(self.blocks, self.weights):
            size = float(np.linalg.norm(theta[b]))
            if size > 0:
                moving.append(np.abs(g[b] + w * theta[b] / size))
            else:
                at_zero.append(float(np.linalg.norm(g[b])) - w)
        entries = np.concatenate(moving)
        return (float(np.max(entries)) if entries.size else 0.0), max(at_zero)


def _norm_curvature(b: npt.NDArray, w: float) -> npt.NDArray:
    """The Hessian of ``w |b|`` at ``b`` not 0 (0 for one entry)."""
    size = float(np.linalg.norm(b))
    u = b / size
    if b.size == 1:
        return np.zeros((1, 1))
    return (w / size) * (np.eye(b.size) - np.outer(u, u))


def solve_block(
    d: npt.NDArray, U: npt.NDArray, v: npt.NDArray, w: float
) -> npt.NDArray:
    """The ``b`` that minimises ``b'Qb / 2 - v'b + w |b|``, with
    ``Q = U diag(d) U'`` positive definite: 0 where ``|v| <= w``, and
    otherwise ``(Q + (w / s) I)^-1 v`` with ``s = |b|`` the root of
    ``sum((U'v)^2 / (d s + w)^2) = 1``."""
    length = float(np.linalg.norm(v))
    if length <= w:
        return np.zeros_like(v)
    if v.size == 1:
        return np.sign(v) * (length - w) / d
    r = U.T @ v

    def secular(s: float) -> float:
        return float(np.sum((r / (d * s + w)) ** 2)) - 1.0

    low, high = (length - w) / d.max(), (length - w) / d.min()
    if secular(low) <= 0:
        s = low
    elif secular(high) >= 0:
        s = high
    else:
        s = brentq(secular, low, high, xtol=1e-300, rtol=4 * _EPS)
    return U @ (r * s / (d * s + w))


def _quadratic_minimum(
    problem: _Problem, H: npt.NDArray, r: npt.NDArray, z: npt.NDArray
) -> npt.NDArray:
    """The minimum of ``z'Hz / 2 + r'z + sum(w |z_g|)``, ``H`` positive
    definite, from ``z``: block coordinate descent, and once the groups at 0
    settle, Newton steps on the others (kept if they reach the minimum)."""
    z = z.copy()
    free, blocks = problem.free, problem.blocks
    eigen = [np.linalg.eigh(H[np.ix_(b, b)]) for b in blocks]
    zero = problem.norms(z) == 0
    for _ in range(1000):
        before = z.copy()
        if free.size:
            H_ff = H[np.ix_(free, free)]
            v = -(r[free] + H[free] @ z - H_ff @ z[free])
            z[free] = np.linalg.solve(H_ff, v)
        for b, w, (d, U) in zip(blocks, problem.weights, eigen):
            v = -(r[b] + H[b] @ z - H[np.ix_(b, b)] @ z[b])
            z[b] = solve_block(d, U, v, w)
        now = problem.norms(z) == 0
        if np.array_equal(now, zero):
            polished = _quadratic_newton(problem, H, r, z)
            if polished is not None:
                return polished
        zero = now
        if np.max(np.abs(z - before)) <= 1e-14 * max(1.0, np.max(np.abs(z))):
            break
    return z


def _quadratic_newton(
    problem: _Problem, H: npt.NDArray, r: npt.NDArray, z: npt.NDArray
) -> npt.NDArray | None:
    """Newton steps for :func:`_quadratic_minimum` on the free entries and
    the groups not at 0; ``None`` where they do not reach its minimum."""
    z = z.copy()
    norms = problem.norms(z)
    moving = [
        (b, w) for b, w, s in zip(problem.blocks, problem.weights, norms) if s
    ]
    active = np.concatenate([problem.free, *(b for b, _ in moving)])
    active = active.astype(int)
    size = max(1.0, float(np.max(np.abs(r))))
    for _ in range(12):
        g = H @ z + r
        stationary, excess = problem.breaches(z, g)
        if stationary <= 1e-14 * size:
            return z if excess <= 1e-14 * size else None
        if active.size == 0:
            return None
        A = H.copy()
        for b, w in moving:
            length = float(np.linalg.norm(z[b]))
            if length == 0 or not np.isfinite(length):
                return None
            g[b] += w * z[b] / length
            A[np.ix_(b, b)] += _norm_curvature(z[b], w)
        z[active] -= np.linalg.solve(A[np.ix_(active, active)], g[active])
    return None


def solve_grouped(
    fun: Callable[[npt.NDArray], float],
    grad: Callable[[npt.NDArray], npt.NDArray],
    hess: Callable[[npt.NDArray], npt.NDArray],
    start: npt.NDArray,
    penalised: npt.NDArray,
    l2: npt.NDArray,
    groups: list[npt.NDArray],
    weights: npt.NDArray,
    tol: float,
) -> GroupedSolution:
    """Minimise ``fun(theta) + sum(l2 * b**2) / 2 + sum(weights * |b_g|)``,
    ``b = theta[penalised]`` and ``b_g`` its entries ``groups[g]``, by one
    search from ``start`` (the module's docstring says how), and check the
    optimality conditions."""
    pen = np.asarray(penalised, dtype=int)
    k = np.asarray(start).size

    def smooth(theta: npt.NDArray) -> float:
        return float(fun(theta)) + 0.5 * float(np.sum(l2 * theta[pen] ** 2))

    def smooth_grad(theta: npt.NDArray) -> npt.NDArray:
        g = np.array(grad(theta), dtype=float)
        g[pen] += l2 * theta[pen]
        return g

    def smooth_hess(theta: npt.NDArray) -> npt.NDArray:
        H = np.array(hess(theta), dtype=float)
        H[pen, pen] += l2
        return 0.5 * (H + H.T)

    kept = [i for i, w in enumerate(weights) if w > 0]
    blocks = [pen[groups[i]] for i in kept]
    in_block = np.zeros(k, dtype=bool)
    for b in blocks:
        in_block[b] = True
    problem = _Problem(
        smooth,
        smooth_grad,
        smooth_hess,
        blocks,
        np.asarray(weights, dtype=float)[kept],
        np.flatnonzero(~in_block),
    )
    with np.errstate(all="ignore"):
        theta = _proximal_newton(problem, np.array(start, dtype=float), tol)
        value = problem.total(theta)
        stationary, violation = problem.breaches(theta, smooth_grad(theta))
        # The curvature of the objective over the entries that move
        moving = np.zeros(k, dtype=bool)
        moving[problem.free] = True
        P = np.zeros((k, k))
        P[pen, pen] = l2
        slope = np.array(smooth_grad(theta), dtype=float)
        for b, w in zip(blocks, problem.weights):
            if np.any(theta[b] != 0):
                moving[b] = True
                P[np.ix_(b, b)] += _norm_curvature(theta[b], w)
                slope[b] += w * theta[b] / np.linalg.norm(theta[b])
        active = np.flatnonzero(moving)
        at = np.ix_(active, active)
        H = np.array(hess(theta), dtype=float)[at]
        A = H + P[at]
        minimum = not active.size or curves_at_a_peak(
            A,
            slope[active],
            np.isin(active, pen),
            rise=_rise(problem.total, theta, active),
        )
        try:
            df = float(np.trace(np.linalg.solve(A, H)))
        except np.linalg.LinAlgError:
            df = float("nan")
    limit = 1e3 * tol * max(1.0, abs(value))
    verified = (
        bool(np.isfinite(value))
        and minimum
        and stationary <= limit
        and violation <= limit
    )
    return GroupedSolution(theta, value, verified, violation, df)


def _proximal_newton(
    problem: _Problem, theta: npt.NDArray, tol: float
) -> npt.NDArray:
    """The search of :func:`solve_grouped`. As in the lasso's polish, a step
    that leaves the value within its rounding is kept only where it brings
    the point closer to optimal."""
    value = problem.total(theta)
    g = problem.grad(theta)
    breach = max(problem.breaches(theta, g))
    for _ in range(500):
        if breach <= 1e-3 * tol:
            break
        H = problem.hess(theta)
        if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
            break
        # A model that is not convex here, or is flat, is lifted until it is
        # curved: this changes the step, not where the search ends.
        eig = np.linalg.eigvalsh(H)
        floor = 1e-10 * max(float(np.max(np.abs(eig))), _EPS)
        if eig[0] < floor:
            H = H + (abs(float(eig[0])) + floor) * np.eye(theta.size)
        try:
            target = _quadratic_minimum(problem, H, g - H @ theta, theta)
        except (np.linalg.LinAlgError, ValueError):
            break
        step = target - theta
        fall = float(g @ step) + float(
            np.sum(
                problem.weights
                * (problem.norms(target) - problem.norms(theta))
            )
        )
        if not np.all(np.isfinite(step)) or not np.any(step):
            break
        slack = 1e-15 * max(1.0, abs(value))
        t, found = 1.0, False
        while t > 1e-12:
            new = target if t == 1.0 else theta + t * step
            new_value = problem.total(new)
            if np.isfinite(new_value) and new_value <= value + (
                1e-4 * t * min(fall, 0.0) + slack
            ):
                found = True
                break
            t /= 2
        if not found:
            break
        new_g = problem.grad(new)
        new_breach = max(problem.breaches(new, new_g))
        if new_value >= value - slack and not new_breach < breach:
            break
        theta, value, g, breach = new, min(value, new_value), new_g, new_breach
    return theta
