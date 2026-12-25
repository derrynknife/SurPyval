r"""The group lasso: covariates kept or dropped together.

A category of several levels enters a regression as several columns, and a
lasso, which penalises each column by itself, can keep one level and drop
another; which one depends on the level taken as the reference. The group
lasso (Yuan and Lin 2006; Kim, Kim and Kim 2006 for likelihoods) penalises
the size of a group's coefficients together. With groups :math:`g` of
:math:`p_g` columns the penalty of ``_penalised`` becomes

.. math::
    \sum_g \lambda_g \sqrt{p_g}\, \lVert b_g \rVert_g,

:math:`\lambda_g` the ``penalizer`` (the same for a group's columns). The
factor :math:`\sqrt{p_g}` keeps a group from being favoured for its number
of columns (Yuan and Lin's choice). A group of one column has the lasso's
own penalty. There is no ``l1_ratio``: neither a ridge part nor a lasso
within the groups (the sparse group lasso) is built.

**The size of a group.** With ``standardise=True`` it is
:math:`\lVert b_g \rVert_g = \sqrt{b_g' S_g b_g}`, :math:`S_g` the
covariance matrix of the group's columns (weighted by the counts, divisor
:math:`N`): the standard deviation of the group's part of the linear
predictor over the units. This is Yuan and Lin's penalty, whose columns are
orthonormal within a group. It depends on the group's columns only through
what they span, so another reference level of a category, or another
coding, gives the same fit, where the model's baseline takes up a constant
in the linear predictor (Cox and most of the parametric families: a scale
that a constant moves; not a proportional odds model on a Weibull
baseline, whose unpenalised fit depends on the reference too); for one
column it is :math:`|b| s`, the
lasso's. With ``standardise=False`` it is the plain length of
:math:`b_g`, which depends on the coding.

**The minimum.** It is where (the Karush-Kuhn-Tucker conditions), in
coefficients :math:`u_g` whose plain length is the group's size, with
:math:`f` the negative log-likelihood over :math:`N`,

.. math::
    \nabla_g f + \lambda_g \sqrt{p_g}\, \frac{u_g}{\lVert u_g \rVert} = 0
        \text{ where } u_g \ne 0, \qquad
    \lVert \nabla_g f \rVert \le \lambda_g \sqrt{p_g}
        \text{ where } u_g = 0.

**The degrees of freedom** that AIC and BIC count are :math:`\operatorname{tr}
[H (H + P)^{-1}]` over what is not at 0, :math:`H` the likelihood's second
derivatives and :math:`P` the penalty's (Vaiter, Deledalle and Peyré
2012). On an orthonormal design that is Yuan and Lin's: one for each group
kept, and :math:`(p_g - 1) \lVert b_g \rVert / \lVert b_g^{0} \rVert`,
:math:`b^{0}` the unpenalised estimates; and it needs no unpenalised fit,
which more covariates than the data support do not have.

:func:`solve_grouped` starts with every group at 0, and lets the groups
in that break the second condition, the worst first. The coefficients let
in are found by Newton's method, on which the penalty is smooth, and a group
goes back to 0 as soon as the second condition holds with it there. The
answer is checked against both conditions.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextvars import ContextVar
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

_GROUPS: ContextVar[tuple | None] = ContextVar(
    "surpyval_penalty_groups", default=None
)


@contextlib.contextmanager
def grouped_columns(labels: tuple | None) -> Iterator[None]:
    """Inside, a penalised fit penalises the columns with the same label
    together (``None``: each by itself). How ``fit(..., groups=)`` reaches
    the one function every penalised fit goes through."""
    token = _GROUPS.set(labels)
    try:
        yield
    finally:
        _GROUPS.reset(token)


def current_groups() -> tuple | None:
    """The labels :func:`grouped_columns` gives, one per column."""
    return _GROUPS.get()


def _plain(label: Any) -> Any:
    return label.item() if isinstance(label, np.generic) else label


def group_labels(
    groups: Any,
    names: Sequence | None,
    terms: "dict[str, list[str]] | None" = None,
) -> tuple:
    """``groups`` as given to a fit as one label per column: a sequence of
    them (columns with the same label are one group), or a dict ``{label:
    its columns}`` by name (``names``, the columns' names, where ``Z`` has
    them) or position, the columns in none each a group of their own.

    With a formula (``terms``, the names of each term's columns) a dict may
    name a term for all its columns, the columns it does not name are
    grouped by their term, and ``"terms"`` groups every column so."""
    if isinstance(groups, str) and groups == "terms":
        if terms is None:
            raise ValueError(
                "groups='terms' makes a group of each term of a formula, "
                "and this fit has none: give the covariates to fit_from_df "
                "as `formula`, or `groups` as a dict {label: [its columns]}."
            )
        groups = {}
    if isinstance(groups, str) or not (
        isinstance(groups, dict) or np.ndim(groups) == 1
    ):
        raise ValueError(
            "`groups` must give one label per covariate column, or be a "
            "dict {{label: [its columns]}} (or 'terms', with a formula); "
            "got {!r}.".format(groups)
        )
    if not isinstance(groups, dict):
        labels = tuple(_plain(g) for g in groups)
        missing = [i for i, g in enumerate(labels) if g is None or g != g]
        if missing:
            raise ValueError(
                "`groups` has no label for the column(s) {}: give every "
                "column one, a label of its own for a column on its "
                "own.".format(missing)
            )
        return labels
    if names is None:
        raise ValueError(
            "`groups` as a dict needs the columns' names: give `Z` as a "
            "DataFrame, or `groups` as one label per column."
        )
    known = [str(v) for v in names]
    terms = terms or {}
    found: dict[int, Hashable] = {}
    for label, members in groups.items():
        if isinstance(members, str) or np.ndim(members) != 1:
            members = [members]
        # (a term stands for its columns, unless a column has its name)
        members = [
            column
            for m in members
            for column in (
                terms[m]
                if isinstance(m, str) and m not in known and m in terms
                else [m]
            )
        ]
        for member in members:
            if isinstance(member, str) and member in known:
                j = known.index(member)
            elif not isinstance(member, str) and 0 <= int(member) < len(known):
                j = int(member)
            else:
                raise ValueError(
                    "`groups` names the column {!r} in {!r}, which is not a "
                    "column of `Z`: {}{}.".format(
                        member,
                        label,
                        known,
                        (
                            f", nor a term of the formula: {list(terms)}"
                            if terms
                            else ""
                        ),
                    )
                )
            if j in found:
                raise ValueError(
                    "`groups` puts the column {!r} in both {!r} and {!r}: "
                    "a column has one group.".format(known[j], found[j], label)
                )
            found[j] = _plain(label)
    # (a column on its own under its name, or its term's with a formula,
    # unless a group has that name)
    of_term = {c: term for term, columns in terms.items() for c in columns}
    own = [
        v if v not in groups else ("column", v)
        for v in (of_term.get(v, v) for v in known)
    ]
    return tuple(found.get(j, own[j]) for j in range(len(known)))


def members(labels: Sequence) -> list[npt.NDArray]:
    """The columns of each group, in the order of their first column."""
    order: dict = {}
    for j, label in enumerate(labels):
        order.setdefault(label, []).append(j)
    return [np.array(v, dtype=int) for v in order.values()]


def check_groups(labels: tuple, penalizer: npt.NDArray) -> list[npt.NDArray]:
    """The groups' columns, checked against the ``penalizer`` (one value
    per column)."""
    p = penalizer.size
    if len(labels) != p:
        raise ValueError(
            "`groups` must have one label per covariate column ({}); got "
            "{}.".format(p, len(labels))
        )
    groups = members(labels)
    for g in groups:
        if np.ptp(penalizer[g]) > 0:
            raise ValueError(
                "The columns {} are one group ({!r}) with different "
                "penalties {}: a group is penalised as a whole, so give its "
                "columns one `penalizer` (or `penalty_factor`).".format(
                    g.tolist(), labels[g[0]], penalizer[g].tolist()
                )
            )
    return groups


def group_roots(
    Z: npt.NDArray,
    weights: npt.NDArray,
    scale: npt.NDArray,
    groups: list[npt.NDArray],
    standardise: bool,
) -> list[npt.NDArray]:
    """For each group the matrix ``A`` with ``b = A u``: ``b`` the
    coefficients of the columns divided by ``scale``, ``u`` those whose
    plain length is the group's size (see the module's docstring). Refuses
    a group whose columns are linearly dependent, which has directions of
    size 0 that no penalty would hold."""
    out = []
    w = np.asarray(weights, dtype=float)
    for g in groups:
        if g.size == 1 or not standardise:
            out.append(np.eye(g.size))
            continue
        X = Z[:, g] / scale[g]
        X = X - w @ X / w.sum()
        S = (X * w[:, None]).T @ X / w.sum()
        values = np.linalg.eigvalsh(S)
        if values[0] <= 1e-10 * max(values[-1], 1e-300):
            raise ValueError(
                "The columns {} are one group and are linearly dependent (a "
                "column for every level of a category, or a constant one): "
                "leave one out, the reference level. Which one makes no "
                "difference to the fit.".format(g.tolist())
            )
        out.append(np.linalg.inv(np.linalg.cholesky(S)).T)
    return out


def _newton(
    total: Callable,
    slope: Callable,
    curvature: Callable,
    phi: npt.NDArray,
    free: npt.NDArray,
    to_zero: Callable,
    tol: float,
) -> tuple[npt.NDArray, bool]:
    """Minimise ``total`` over the entries ``free`` from ``phi`` by damped
    Newton steps, until none of its ``slope`` is above ``tol``. After each
    step ``to_zero(phi)`` may put a group at 0: then stop, and say so."""
    f = total(phi)
    for _ in range(200):
        g = slope(phi)[free]
        if not g.size or np.max(np.abs(g)) <= tol:
            break
        H = curvature(phi)[np.ix_(free, free)]
        step = None
        if np.all(np.isfinite(H)):
            lift = 0.0
            size = max(float(np.max(np.abs(np.diag(H)))), 1e-12)
            for _ in range(40):
                try:
                    L = np.linalg.cholesky(H + lift * np.eye(free.size))
                    step = -np.linalg.solve(L.T, np.linalg.solve(L, g))
                    break
                except np.linalg.LinAlgError:
                    lift = max(2 * lift, 1e-10 * size) * 5
        if step is None:
            step = -g
        t, moved = 1.0, False
        slack = 1e-15 * max(1.0, abs(f))
        for _ in range(60):
            new = phi.copy()
            new[free] += t * step
            f_new = total(new)
            if (
                np.isfinite(f_new)
                and f_new <= f + min(1e-4 * t * float(g @ step), 0.0) + slack
            ):
                moved = True
                break
            t /= 2
        if not moved:
            break
        near = np.max(np.abs(slope(new)[free])) >= np.max(np.abs(g))
        if f_new >= f - slack and near:
            break  # (at the rounding of the value, and no nearer)
        phi, f = new, f_new
        emptied = to_zero(phi)
        if emptied is not None:
            return emptied, True
    return phi, False


class _Problem:
    """The penalised objective in the coefficients whose plain length is
    each group's size, ``theta = T phi``, its derivatives and its search;
    :func:`solve_grouped` has the arguments."""

    def __init__(
        self,
        fun: Callable,
        grad: Callable,
        hess: Callable,
        k: int,
        index: npt.NDArray,
        groups: list[npt.NDArray],
        roots: list[npt.NDArray],
        l1: npt.NDArray,
        tol: float,
    ) -> None:
        self.fun, self.grad, self.hess, self.tol = fun, grad, hess, tol
        self.T = np.eye(k)
        always = np.ones(k, dtype=bool)
        # The groups that can be 0: (their entries, their weight)
        self.held: list[tuple[npt.NDArray, float]] = []
        for g, A, weight in zip(groups, roots, l1):
            rows = index[g]
            self.T[np.ix_(rows, rows)] = A
            if weight > 0:
                self.held.append((rows, float(weight)))
                always[rows] = False
        self.always = always
        self.peak = np.zeros(len(self.held))

    def smooth_slope(self, phi: npt.NDArray) -> npt.NDArray:
        slope = np.asarray(self.grad(self.T @ phi), dtype=float)
        return np.asarray(self.T.T @ slope, dtype=float)

    def total(self, phi: npt.NDArray) -> float:
        return float(self.fun(self.T @ phi)) + sum(
            float(weight * np.linalg.norm(phi[rows]))
            for rows, weight in self.held
        )

    def slope(self, phi: npt.NDArray) -> npt.NDArray:
        g = self.smooth_slope(phi)
        for rows, weight in self.held:
            size = np.linalg.norm(phi[rows])
            if size > 0:
                g[rows] += weight * phi[rows] / size
        return g

    def bend(self, phi: npt.NDArray) -> npt.NDArray:
        """The penalty's own second derivatives."""
        P = np.zeros((phi.size, phi.size))
        for rows, weight in self.held:
            u = phi[rows]
            size = np.linalg.norm(u)
            if size > 0:
                round_it = np.eye(u.size) - np.outer(u, u) / size**2
                P[np.ix_(rows, rows)] += weight * round_it / size
        return P

    def likelihood_bend(self, phi: npt.NDArray) -> npt.NDArray:
        H = np.asarray(self.hess(self.T @ phi), dtype=float)
        return np.asarray(self.T.T @ H @ self.T)

    def curvature(self, phi: npt.NDArray) -> npt.NDArray:
        return self.likelihood_bend(phi) + self.bend(phi)

    def inside(self, phi: npt.NDArray) -> npt.NDArray:
        """The entries not held at 0."""
        out = self.always.copy()
        for rows, _ in self.held:
            out[rows] = phi[rows].any()
        return np.flatnonzero(out)

    def breach(self, phi: npt.NDArray) -> tuple[float, int]:
        """The worst breach of optimality of the groups at 0, and whose."""
        g = self.smooth_slope(phi)
        out = [
            (float(np.linalg.norm(g[rows]) - weight), i)
            for i, (rows, weight) in enumerate(self.held)
            if not phi[rows].any()
        ]
        return max(out, default=(-np.inf, -1))

    def to_zero(self, phi: npt.NDArray) -> npt.NDArray | None:
        """``phi`` with a group at 0 where that is its best place, the
        others as they are; ``None`` where no group's is. Looked at once a
        group is half the size it had been, as the look costs a gradient."""
        for i, (rows, weight) in enumerate(self.held):
            size = float(np.linalg.norm(phi[rows]))
            if size == 0 or size > 0.5 * self.peak[i]:
                self.peak[i] = max(self.peak[i], size)
                continue
            without = phi.copy()
            without[rows] = 0.0
            if np.linalg.norm(self.smooth_slope(without)[rows]) <= weight:
                return without
        return None

    def let_in(self, phi: npt.NDArray, i: int) -> npt.NDArray | None:
        """``phi`` with the group ``i`` let in along its own slope, as far
        as lowers the objective; ``None`` where nothing does."""
        rows = self.held[i][0]
        g = self.smooth_slope(phi)[rows]
        way, f, t = -g / np.linalg.norm(g), self.total(phi), 1.0
        for _ in range(60):
            new = phi.copy()
            new[rows] = t * way
            value = self.total(new)
            if np.isfinite(value) and value < f:
                self.peak[i] = t
                return new
            t /= 2
        return None

    def search(self, phi: npt.NDArray) -> npt.NDArray:
        self.peak = np.array(
            [float(np.linalg.norm(phi[rows])) for rows, _ in self.held]
        )
        for _ in range(50 + 20 * len(self.held)):
            phi, emptied = _newton(
                self.total,
                self.slope,
                self.curvature,
                phi,
                self.inside(phi),
                self.to_zero,
                self.tol,
            )
            if emptied:
                continue
            worst, i = self.breach(phi)
            new = self.let_in(phi, i) if worst > self.tol else None
            if new is None:
                break
            phi = new
        return phi

    def judged(self, phi: npt.NDArray, hessian: str) -> Any:
        """The answer ``phi`` with its check and degrees of freedom."""
        from ._penalised import PenalisedResult

        value, active = self.total(phi), self.inside(phi)
        allowed = 1e3 * self.tol * max(1.0, abs(value))
        block = np.ix_(active, active)
        H, P = self.likelihood_bend(phi)[block], self.bend(phi)[block]
        worst = max(self.breach(phi)[0], 0.0)
        steepest = float(np.max(np.abs(self.slope(phi)[active]), initial=0.0))
        verified, df = False, 0.0 if not active.size else float("nan")
        if np.isfinite(value) and np.all(np.isfinite(H)):
            lowest = np.min(np.linalg.eigvalsh(H + P), initial=np.inf)
            verified = bool(
                worst <= allowed and steepest <= allowed and lowest > 0
            )
            if active.size and lowest != 0:
                df = float(np.trace(np.linalg.solve(H + P, H)))
        return PenalisedResult(
            self.T @ phi, value, verified, worst, df, hessian
        )


def solve_grouped(
    fun: Callable[[npt.NDArray], float],
    grad: Callable[[npt.NDArray], npt.NDArray],
    hess: Callable[[npt.NDArray], npt.NDArray] | None,
    start: npt.NDArray,
    index: npt.NDArray,
    groups: list[npt.NDArray],
    roots: list[npt.NDArray],
    l1: npt.NDArray,
    tol: float = 1e-9,
) -> Any:
    r"""Minimise ``fun(theta)`` plus the penalty of the module's docstring,
    ``l1`` (:math:`\lambda_g \sqrt{p_g}`) one value per group, on the
    entries ``index`` of ``theta``:
    a ``PenalisedResult``. The other arguments are ``solve_penalised``'s;
    as there, a search whose answer fails the check is run again from the
    unpenalised fit, and the better answer kept."""
    from ._penalised import finite_difference_hessian

    how = "exact"
    if hess is None:
        hess, how = finite_difference_hessian(grad), "finite differences"
    start = np.asarray(start, dtype=float)
    problem = _Problem(
        fun, grad, hess, start.size, index, groups, roots, l1, tol
    )
    back = np.linalg.inv(problem.T)
    empty = np.where(problem.always, back @ start, 0.0)
    first = problem.judged(problem.search(empty), how)
    if first.verified:
        return first
    try:
        whole = minimize(
            lambda th: float(fun(th)),
            start,
            jac=lambda th: np.asarray(grad(th), dtype=float),
            method="BFGS",
        )
        if not np.all(np.isfinite(whole.x)):
            return first
        second = problem.judged(problem.search(back @ whole.x), how)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return first
    better = np.isfinite(second.fun) and (
        not np.isfinite(first.fun)
        or second.fun < first.fun
        or (second.verified and second.fun <= first.fun + 1e-15)
    )
    return second if better else first
