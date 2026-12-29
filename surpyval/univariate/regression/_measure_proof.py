r"""The best answers of the regressions that are not fitted by a likelihood:
whether there is one, whether it is the only one, and how far a fit is from
it.

*AdditiveHazards.* Lin and Ying's equations :math:`A \beta = b` are the slope
of :math:`\beta' A \beta / 2 - b' \beta`, a parabola, as ``A`` is a sum of
squares. It has a lowest point: where :math:`d' A d = 0` the units at
risk have the same :math:`d' Z` at almost every age, and so at every event
above age 0 (a unit at risk there was at risk for some time before it), and
:math:`d' b = 0` too. A failure at age 0 comes before any time at risk, and can
leave a column that is aliased with an equation that nothing solves
(:func:`additive_hazards_exists`). It is the only one exactly when ``A`` has full rank;
the columns that leave it less are aliased. A fit whose slope is ``r`` is
:math:`r' A^{-1} r / 2` above the least, exactly (:func:`quadratic_gap`).

*AalenAdditive.* The same at each event time: the increment is the least
squares of the events on the covariates of the units at risk, with one answer
exactly when these have full rank, and the fit stops before the first event
time at which they do not.

*RankAFT, Gehan.* See :func:`gehan_gap`. (When there is a best answer is in
``rank_aft``: the fit refuses the data that have none, and otherwise there is
one, and only one.) For the log-rank weights there is no measure: the fit is a
root of a function that can have others.

*CoxAalen.* Where the additive covariates only divide the units into groups the
equations are the slope of the partial likelihood of a Cox model stratified by
the groups (``cox_aalen``), and the proof is that of ``CoxPH``
(:func:`grouped_gap`). With other additive covariates there is no measure
known behind them, the fit is a root, and there can be several: ages 0.253,
0.42, 1.453, 2.703, 2.886 and 14.371, the first and the third running, with an
additive covariate of -1.6, -0.2, -1, 1.6, -0.4 and 2.1 and a multiplicative
one of 3.3, 0.5, 5.1, -0.4, 0.4 and -1.4, have roots at -0.310, which the fit
gives, and at -2.981.

*QuantileRegression.* See :func:`level_gaps`: a linear programme at each
level, whose dual is a proof.

*BuckleyJames.* No measure is behind the equations. :func:`root_beside`
finds the exact root next to a fit. They can have several, or none.

*When a fit is called a root.* Its loss has to be within a billionth of the
size of the loss of the least that there is: of the fall from coefficients of 0
to the best ones (AdditiveHazards), of the loss itself (Gehan), or of one unit
of the standardised log time for each unit in the data (QuantileRegression, at
every level). A CoxAalen fit has to be within 1e-6 of the highest log partial
likelihood, as a Cox fit is held to. Else only that there is a root is said.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import log_sum_exp_shortfall

from .._other_theorems import named

_Array = npt.NDArray[np.float64]


def quadratic_gap(
    A: npt.ArrayLike, b: npt.ArrayLike, beta: npt.ArrayLike
) -> "float | None":
    """How far :math:`x' A x / 2 - b' x` is above its least at ``beta``;
    ``None`` where ``A`` is not positive definite.

    Examples
    --------
    >>> from surpyval.univariate.regression._measure_proof import (
    ...     quadratic_gap,
    ... )
    >>> quadratic_gap([[2.0]], [4.0], [2.0]), quadratic_gap([[2.0]], [4], [1])
    (0.0, 1.0)
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    r = A @ np.asarray(beta, dtype=float) - np.asarray(b, dtype=float)
    if not r.size:
        return 0.0
    unit = np.sqrt(np.diag(A))
    if not np.all(unit > 0):
        return None
    try:
        root = np.linalg.cholesky(A / np.outer(unit, unit))
    except np.linalg.LinAlgError:
        return None
    return 0.5 * float(np.sum(np.linalg.solve(root, r / unit) ** 2))


def additive_hazards_gap(model: Any) -> "float | None":
    """How far an ``AdditiveHazards`` fit is above the least of its loss."""
    kept = np.flatnonzero(~np.isnan(model.beta))
    return quadratic_gap(
        model._A[np.ix_(kept, kept)], model._b[kept], model.beta[kept]
    )


# -- RankAFT -----------------------------------------------------------------

#: The furthest step, in the smoothing's own standard deviations, for which
#: :func:`gehan_gap`'s bound holds
_FURTHEST = 2.5e-5


def gehan_gap(
    slope: npt.ArrayLike, bend: npt.ArrayLike, smoothing: npt.ArrayLike
) -> "float | None":
    r"""The most that the smoothed Gehan loss can be below its value at a
    point, anywhere, from its ``slope`` and second derivative ``bend`` there
    and the covariance of its ``smoothing``; ``None`` where that is not
    proven.

    The loss is a sum over pairs, each with a weight ``w`` and :math:`h(d) =
    d\,\Phi(d/r) + r\,\varphi(d/r)`, where ``d`` is linear in the
    coefficients: its slope is a covariate difference ``x``, and :math:`r^2 =
    x' \Gamma x`. (A pair with ``r = 0`` does not move.) The tangent of ``h``
    with any slope :math:`\lambda` in (0, 1) lies below it everywhere. So with
    slopes for which :math:`\sum w \lambda x = 0` the sum of the tangents is
    one number, below the loss at every value of the coefficients.

    Such slopes are :math:`\lambda = \Phi(u) + \varphi(u)\, x'k / r`, with
    :math:`u = d/r` and ``k`` the Newton step :math:`-H^{-1} U`: they add up
    to :math:`U + H k = 0`. A tangent is below ``h`` at the point by at most
    :math:`(\lambda - \Phi(u))^2 r / (2 \varphi)`, with the least
    :math:`\varphi` between ``u`` and where the slope is :math:`\lambda`.
    By Cauchy and Schwarz :math:`|x'k| / r \le \kappa`, with :math:`\kappa^2 =
    k' \Gamma^{-1} k`, whatever the pair. With :math:`\kappa \le 2.5 \times
    10^{-5}`, for a pair with :math:`|u| \le 1 / (1000 \kappa)` the
    :math:`\lambda` are in (0, 1), ``u`` moves by at most :math:`2 \kappa`,
    and :math:`\varphi` falls by less than one part in 400. In a pair beyond
    that ``u`` is over 40, and :math:`\varphi(u)` below :math:`10^{-347}`:
    its :math:`\lambda` is left at :math:`\Phi(u)`, and ``k`` is the step of
    the ``H`` without such pairs, which is the same to far more digits than
    are held. Added up, the loss is nowhere lower by more than :math:`0.51\,
    U' H^{-1} U`.

    ``H`` is positive definite, so that there is only one lowest point.

    Examples
    --------
    >>> from surpyval.univariate.regression._measure_proof import gehan_gap
    >>> round(gehan_gap([1e-6], [[2.0]], [[0.25]]) / 1e-12, 6)
    0.255
    >>> print(gehan_gap([1.0], [[2.0]], [[0.25]]))
    None
    """
    U = np.atleast_1d(np.asarray(slope, dtype=float))
    H = np.atleast_2d(np.asarray(bend, dtype=float))
    G = np.atleast_2d(np.asarray(smoothing, dtype=float))
    if not all(np.all(np.isfinite(v)) for v in (U, H, G)):
        return None
    unit = np.sqrt(np.maximum(np.diag(G), 0.0))
    if not np.all(unit > 0):
        return None
    # In the smoothing's own standard deviations
    U, H, G = U * unit, H * np.outer(unit, unit), G / np.outer(unit, unit)
    try:
        np.linalg.cholesky(H)
        np.linalg.cholesky(G)
        step = np.linalg.solve(H, U)
        kappa = float(np.sqrt(step @ np.linalg.solve(G, step)))
    except np.linalg.LinAlgError:
        return None
    if not kappa <= _FURTHEST:
        return None
    return 0.51 * float(U @ step)


class Loss(NamedTuple):
    """How far a fit is above the least of its loss, and the loss."""

    above: "float | None"
    loss: float


def rank_aft_gap(model: Any) -> "Loss | None":
    """:func:`gehan_gap` of a fitted ``RankAFT`` with Gehan weights, by a
    pass over its data; ``None`` for the log-rank weights."""
    from .rank_aft.rank_aft import smoothed_gehan

    if model.rank_weights != "gehan" or model._data is None:
        return None
    Y, delta, Z, w = model._data
    kept = np.flatnonzero(~np.isnan(model.beta))
    if not kept.size:
        return Loss(0.0, np.nan)
    loss, slope, bend = smoothed_gehan(
        -model.beta[kept], Y, delta, Z[:, kept], w, model._smoothing
    )
    return Loss(gehan_gap(slope, bend, model._smoothing), loss)


# -- CoxAalen ----------------------------------------------------------------


def grouped_gap(
    groups: "npt.NDArray | None",
    score: npt.NDArray,
    information: npt.NDArray,
    Z: npt.NDArray,
    events: float,
) -> "float | None":
    """The most that the partial likelihood behind a ``CoxAalen`` fit can be
    above its value there, where the additive covariates only divide the units
    into ``groups``; ``None`` where they do not, or it is not proven.
    ``score`` and ``information`` are at the fit, ``Z`` the multiplicative
    covariates and ``events`` the number of events used."""
    if groups is None:
        return None
    # (within a group: a covariate's mean over it is nothing to the stratum)
    inside = Z.astype(float).copy()
    for group in np.unique(groups):
        those = groups == group
        inside[those] -= inside[those].mean(axis=0)
    symmetric = 0.5 * (information + information.T)
    return log_sum_exp_shortfall(score, symmetric, inside, events)


# -- QuantileRegression ------------------------------------------------------


class Level(NamedTuple):
    """What is proven of one level of a quantile process."""

    tau: float
    #: How far the coefficients are above the least of the level's objective
    #: (in the units of the standardised log times), by the dual
    above: "float | None"
    #: Whether they are proven to be the only best ones
    only: bool


def level_gaps(model: Any) -> "list[Level]":
    r"""The proof of each level of a fitted ``QuantileRegression``.

    At a level the coefficients minimise :math:`\sum a_i (y_i - x_i'b)^+ + c_i
    (y_i - x_i'b)^- + g'b`, given those of the levels before. For any ``l``
    with :math:`-c \le l \le a` and :math:`X'l = g` each term is at least
    :math:`l_i (y_i - x_i' b)`, so that the sum is nowhere below :math:`y'l`.
    The programme gives the ``l`` with the highest :math:`y'l`, and the gap is
    what is left between the two.

    The best ``b`` is the only one if the rows with :math:`l_i` strictly
    between its ends have full rank: at any best ``b`` such a row has
    :math:`y_i = x_i' b`. Otherwise others can be as good, as where a quantile
    lies anywhere between two ages: the median of 1, 2, 3 and 4 is any number
    from 2 to 3. The levels above then start from the one that was chosen, and
    another choice would lead to another process.

    A level of a model whose coefficients are not those of its data has no
    gap here.

    It is a proof level by level: of the process as a whole there is no one
    measure."""
    from .quantile._process import ON_LINE, fit_process
    from .quantile.quantile_regression import level_grid

    Y, delta, Z, n = model._need_data()
    kept = np.setdiff1d(np.arange(Z.shape[1]), model.aliased)
    seen: list = []
    taus, start, slopes = fit_process(
        Y, delta, Z[:, kept], n, level_grid(model.step), model.method, seen
    )
    # What is proven is of these levels: the model's own must be the same, in
    # the log times that they give the units
    same = np.array_equal(taus, model.taus) and bool(
        np.max(
            np.abs(
                (model.intercepts - start)[:, None]
                + (model.coefs[:, kept] - slopes) @ Z[:, kept].T
            ),
            initial=0.0,
        )
        <= 1e-9 * (np.ptp(Y) or 1.0)
    )
    out = []
    for tau, X, y, a, c, g, b in seen:
        dual = _dual(X, y, a, c, g) if same else None
        if dual is None:
            out.append(Level(float(tau), None, False))
            continue
        off = y - X @ b
        value = a @ np.maximum(off, 0.0) + c @ np.maximum(-off, 0.0) + g @ b
        room = ON_LINE * np.maximum(a + c, 1e-300)
        free = (dual > -c + room) & (dual < a - room)
        only = np.linalg.matrix_rank(X[free]) == X.shape[1]
        out.append(Level(float(tau), float(value - y @ dual), bool(only)))
    return out


def _dual(
    X: npt.NDArray,
    y: npt.NDArray,
    a: npt.NDArray,
    c: npt.NDArray,
    g: npt.NDArray,
) -> "npt.NDArray | None":
    """The ``l`` with the highest ``y'l`` among those with ``X'l = g`` and
    ``-c <= l <= a``, made to meet both exactly, to rounding."""
    from scipy.optimize import linprog

    result = linprog(
        -y, A_eq=X.T, b_eq=g, bounds=np.column_stack([-c, a]), method="highs"
    )
    if result.status != 0:
        return None
    dual = np.clip(result.x, -c, a)
    # What rounding left of the equations, put on the rows with room
    free = (dual > -c) & (dual < a)
    if np.any(free):
        short = g - X.T @ dual
        dual[free] += finite_lstsq(X[free].T, short, rcond=None)[0]
        dual = np.clip(dual, -c, a)
    return dual


# -- BuckleyJames ------------------------------------------------------------


def buckley_james_step(
    gamma: npt.ArrayLike,
    Y: npt.NDArray,
    delta: npt.NDArray,
    Z: npt.NDArray,
    w: npt.NDArray,
) -> npt.NDArray:
    """What one round of the Buckley-James iteration makes of the slope
    ``gamma``, less ``gamma``: 0 at a root."""
    from .buckley_james.buckley_james import impute_censored, weighted_slope

    gamma = np.atleast_1d(np.asarray(gamma, dtype=float))
    return (
        weighted_slope(Z, impute_censored(Y, delta, Z @ gamma, w), w) - gamma
    )


class Root(NamedTuple):
    """The root of the Buckley-James equations next to a fit."""

    #: Whether there is one on the fit's own piece
    there: bool
    #: How far off it the fit is, in the largest change of a linear
    #: predictor between two units; how far a round moves it where there is
    #: none
    away: float
    slopes: npt.NDArray


def root_beside(model: Any) -> Root:
    r"""The exact root of the equations of a fitted ``BuckleyJames`` on the
    piece that its slopes are in, if there is one.

    A round of the iteration imputes from the order of the residuals. While no
    two of them change places it is linear in the slopes, so that on such a
    piece the root is the answer of a linear system, if that answer is on the
    piece. Between pieces the round jumps, and it can step over 0: the
    equations need not have a root at all, and can have several.

    *None:* times 5.96, 0.13, 0.92, 2.81, 3.92 and 1.97 with a covariate of
    2, 1, 0, 2, 0 and 3, the first and the last two of them running. The fit
    goes round a cycle and reports its middle, which is no root.

    *Several:* times 1.4, 0.81, 0.46, 0.68, 0.42, 1.11, 3.87 and 0.66 with a
    covariate of 2, 0, 1, 3, 1, 1, 1 and 2, the last of them running, have the
    two roots -0.0169 and -0.0363, as ``beta``.

    The answer holds for the data as given; it is no claim that this root is
    the only one."""
    if model._data is None:
        raise ValueError("the model does not carry the data of its fit")
    Y, delta, Z, w = model._data
    kept = np.flatnonzero(~np.isnan(model.beta))
    Z, gamma = Z[:, kept], -model.beta[kept]
    if not kept.size:
        return Root(True, 0.0, gamma)
    data = (Y, delta, Z, w)
    reach = np.ptp(Z, axis=0)

    def away(step: npt.NDArray) -> float:
        return float(np.abs(step) @ reach)

    def order(at: npt.NDArray) -> npt.NDArray:
        return np.argsort(Y - Z @ at, kind="stable")

    at, step = gamma, buckley_james_step(gamma, *data)
    for _ in range(3):
        # (a move this small leaves the residuals in their order, or shows
        # that two are level there)
        by = 1e-7 / reach
        J = np.column_stack(
            [
                (buckley_james_step(at + move, *data) - step) / by[j]
                for j, move in enumerate(np.diag(by))
            ]
        )
        try:
            nearer = at - np.linalg.solve(J, step)
        except np.linalg.LinAlgError:
            break
        there = buckley_james_step(nearer, *data)
        if not (np.all(np.isfinite(there)) and away(there) < away(step)):
            break
        at, step = nearer, there
        if away(step) < 1e-11:
            break
    same = np.array_equal(order(at), order(gamma))
    if away(step) < 1e-9 and (same or away(at - gamma) < 1e-4):
        return Root(True, away(at - gamma), at)
    return Root(False, away(buckley_james_step(gamma, *data)), gamma)


# -- asked of the model ------------------------------------------------------


def cox_aalen_gap(model: Any) -> "float | None":
    """:func:`grouped_gap` of a fitted ``CoxAalen``, by a pass over its
    data; ``None`` where other covariates than groups are additive, or it is
    not proven."""
    from ._risk_set_least_squares import own_units
    from .cox_aalen.cox_aalen import additive_groups, score_pieces

    x, c, n, tl, Z = model._fit_data
    add = np.setdiff1d(model.additive, model.aliased).astype(int)
    mult = np.setdiff1d(model.multiplicative, model.aliased).astype(int)
    groups = additive_groups(own_units(Z[:, add]).U)
    if groups is None:
        return None
    if not mult.size:
        return 0.0
    units = own_units(Z[:, mult])
    Zm = units.U[:, 1:]
    beta = model.beta[np.searchsorted(model.multiplicative, mult)]
    beta = beta * units.size
    X = np.eye(int(groups.max()) + 1)[groups]
    pieces = score_pieces(x, c, n, tl, X, Zm, beta, model.x)
    events = float(n[(c == 0) & (x <= model.x[-1])].sum())
    return grouped_gap(groups, pieces["U"], pieces["I"], Zm, events)


#: A fit is at the root where the loss that the equations are the slope of is
#: no lower anywhere by more than this share of its size
_CLOSE = 1e-9


def _root(
    gap: "float | None",
    size: float,
    why: str,
    exists_by: str = "",
    fit_by: str = "",
) -> MaximumCheck:
    """A root where the fit is within ``gap`` of the least of the loss that
    the equations are the slope of, and that is next to nothing beside the
    ``size`` of the loss; else only that there is one. ``exists_by`` and
    ``fit_by`` are the theorems of the two."""
    if gap is None or not gap <= _CLOSE * size:
        said = MaximumCheck.exists(f"{why}; that the fit is it is not shown")
        return replace(said, theorem=exists_by)
    said = MaximumCheck.root(f"{why}; the fit is within {max(gap, 0.0):.2g}")
    return replace(said, theorem=fit_by, exists_theorem=exists_by)


def additive_hazards_exists(model: Any) -> Existence:
    """Lin and Ying's equations have a root, unless a unit fails at age 0 and
    a column was left out: no time at risk is before that age, so that the
    failure is in ``b`` and not in ``A``. A column that is one number for all
    who outlast age 0 is 0 in ``A``, and its equation says ``0 = b``."""
    if getattr(model, "penalty", None) is not None:
        return Existence(None, "the fit is penalised")
    out = np.flatnonzero(np.isnan(model.beta))
    if out.size and model._fit_data is not None:
        x, c, n, Z = model._fit_data
        at_zero = (x <= 0) & (c == 0) & (n > 0)
        if np.any(at_zero):
            for j in out:
                z, later = Z[:, j], Z[(x > 0) & (n > 0), j]
                b = n[at_zero] @ (z[at_zero] - (n @ z) / n.sum())
                if np.all(later == later[:1]) and (
                    abs(b) > _CLOSE * n.sum() * np.ptp(z)
                ):
                    return Existence(
                        False,
                        f"the equation of column {j} has no root: a unit "
                        "fails at age 0, before any time at risk",
                        named(19),
                    )
            return Existence(
                None,
                "a unit fails at age 0, before any time at risk, and whether "
                "the equations of the columns left out have a root is not "
                "shown",
            )
    return Existence(
        True,
        "the equations are the slope of a parabola, with one lowest point",
        named(19),
    )


def check_additive_hazards(model: Any) -> MaximumCheck:
    """A fitted ``AdditiveHazards``.

    Examples
    --------
    >>> from surpyval import AdditiveHazards
    >>> Z = [[0.0], [1.0], [0.0], [1.0]]
    >>> AdditiveHazards.fit([1.0, 2.0, 3.0, 4.0], Z).maximum_check().status
    'root'
    """
    known = additive_hazards_exists(model)
    if known.exists is False:
        said = MaximumCheck.not_a_root(known.why, exists=False)
        return replace(said, theorem=known.theorem)
    if not known.exists:
        return MaximumCheck.not_known(known.why)
    kept = np.flatnonzero(~np.isnan(model.beta))
    A, b = model._A[np.ix_(kept, kept)], model._b[kept]
    # (the loss at its lowest is -b' A^-1 b / 2)
    size = quadratic_gap(A, b, np.zeros(kept.size)) if kept.size else 1.0
    gap = additive_hazards_gap(model)
    return _root(gap, size or 1e-300, known.why, known.theorem, named(19))


def aalen_exists(model: Any) -> Existence:
    """Aalen's estimate is a formula."""
    return Existence(
        True, "a least-squares fit at each event time, with one answer each"
    )


def check_aalen(model: Any) -> MaximumCheck:
    """A fitted ``AalenAdditive``: the formula is its own proof."""
    return MaximumCheck.root(aalen_exists(model).why)


def rank_aft_exists(model: Any) -> Existence:
    """Whether a fitted ``RankAFT``'s equations have a root: data on which
    the Gehan loss has no lowest point are refused."""
    if model.rank_weights != "gehan":
        return Existence(
            None,
            "the log-rank equations have no loss behind them: the fit is "
            "where the search settled, and other roots are not ruled out",
        )
    return Existence(
        True,
        "the smoothed Gehan loss is convex, with one lowest point",
        named(20),
    )


def check_rank_aft(model: Any) -> MaximumCheck:
    """A fitted ``RankAFT``."""
    known = rank_aft_exists(model)
    if not known.exists or model._data is None:
        return MaximumCheck.not_known(known.why)
    found = rank_aft_gap(model)
    if found is None:
        return _root(None, 0.0, known.why, known.theorem)
    if found.above == 0.0:
        # (no covariate left to estimate, or nothing above it)
        return replace(MaximumCheck.root(known.why), theorem=known.theorem)
    return _root(found.above, found.loss, known.why, known.theorem, named(21))


def check_cox_aalen(model: Any) -> MaximumCheck:
    """A fitted ``CoxAalen``."""
    gap = None
    if model._fit_data is not None and not np.size(model._ran_off):
        gap = cox_aalen_gap(model)
    if gap is not None:
        # (a log partial likelihood: 1e-6, as a Cox fit is held to)
        return _root(
            gap,
            1e-6 / _CLOSE,
            "the equations are the slope of a Cox model's partial likelihood, "
            "stratified by the additive groups",
        )
    return MaximumCheck.not_known(
        "not proven with additive covariates that are more than groups: the "
        "equations have no loss behind them, and can have several roots"
    )


def cox_aalen_exists(model: Any) -> Existence:
    """Whether a fitted ``CoxAalen``'s equations have a root."""
    found = check_cox_aalen(model)
    return Existence(found.maximum_exists, found.why)


def quantiles_exist(model: Any) -> Existence:
    """Each level that a ``QuantileRegression`` has is the best answer of a
    linear programme: the process stops where one has none."""
    return Existence(
        True,
        "a linear programme at each level, given the levels below it",
        named(23),
    )


def check_quantiles(model: Any) -> MaximumCheck:
    """A fitted ``QuantileRegression``, by the dual of each level."""
    why = quantiles_exist(model).why
    if model._data is None:
        return replace(MaximumCheck.exists(why), theorem=named(23))
    levels = level_gaps(model)
    gaps = [v.above for v in levels if v.above is not None]
    others = sum(not v.only for v in levels)
    if others:
        why += f"; at {others} of {len(levels)} levels others can be as good"
    size = float(np.sum(model._data[3]))
    gap = max(gaps) if len(gaps) == len(levels) else None
    return _root(gap, size, why, named(23), named(23))


#: How far a fit can be from a root, in the largest change of a linear
#: predictor between two units, and be said to be at it: the fit's own
#: tolerance, on a step, is 1e-5
_AT_A_ROOT = 1e-3


def check_buckley_james(model: Any) -> MaximumCheck:
    """A fitted ``BuckleyJames``."""
    if model._data is None:
        return MaximumCheck.not_known(
            "the model does not carry the data of its fit"
        )
    root = root_beside(model)
    if root.there and root.away <= _AT_A_ROOT:
        return MaximumCheck.root(
            f"the exact root is within {root.away:.2g} of the fit, in a "
            "linear predictor; the equations can have others"
        )
    if root.there:
        return MaximumCheck.not_a_root(
            f"the root beside the fit is {root.away:.2g} away, in a linear "
            "predictor",
            exists=True,
        )
    return MaximumCheck.not_a_root(
        f"one more round moves a linear predictor by {root.away:.2g}: the "
        "equations need not have a root"
    )


def buckley_james_exists(model: Any) -> Existence:
    """Whether a fitted ``BuckleyJames``'s equations have a root."""
    found = check_buckley_james(model)
    return Existence(found.maximum_exists, found.why)
