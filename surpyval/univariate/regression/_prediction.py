"""Conditional survival and quantiles of the regression models.

``cs(x, given, Z)`` (#581) is the univariate models' conditional survival
with the covariates of the regression models' ``sf(x, Z)``: the chance a
unit with covariates ``Z`` that has survived to ``given`` survives a
further ``x``. It is taken from the model's own cumulative hazard, as
:math:`\\exp(-(H(given + x \\mid Z) - H(given \\mid Z)))`, which stays
exact in the far tail where the ratio of survival functions underflows to
``0 / 0``.

``quantiles_by_inversion`` is the parametric regression models'
``qf(p, Z)`` (#571): the time at which the model's cumulative hazard
reaches :math:`-\\log(1 - p)`, solved for every probability at once.
``step_quantiles`` is that of the semi-parametric models, whose
predicted curve is a step function (#662): the first step time at which
the predicted failure probability reaches ``p``, ``nan`` where it never
does, as the non-parametric estimates' ``qf``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import has_functions_set
from surpyval.utils.numeric import solve_bracketed
from surpyval.utils.shapes import check_paired_rows, keeps_query_shape
from surpyval.utils.validation import (
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._every_peak import warn_if_left_out


def past_half_of(lacking: npt.NDArray) -> npt.NDArray:
    """Whether the engine's past-half rule refuses each column of
    ``lacking`` (one refit a row, ``True`` where it has no value)."""
    from surpyval._bootstrap import past_half

    return past_half(np.sum(lacking, axis=0), lacking.shape[0])


# What a whole-line additive hazards mean's bootstrap and Wald bounds name
# in their place where they cannot be had: the restricted mean needs no
# part of the life before 0. (Its likelihood-ratio bound is refused.)
_WHOLE_LINE_INSTEAD = (
    "rmst_cb(tau, Z), the mean up to a horizon tau, which needs no part "
    "of the life before 0"
)


def _baseline_kind(distribution: Any) -> str:
    """The baseline's family, read from its class, not its name:
    ``Gauss`` is a ``Normal_`` and ``Galton`` a ``LogNormal_``. (Of none of
    the package's, where a function was set on the object.)"""
    kind = type(distribution).__name__.rstrip("_")
    if has_functions_set(distribution):
        return f"{kind} with functions of your own"
    return kind


#: The name the packages beside this one import it by
baseline_kind = _baseline_kind


def ph_model_named(distribution: Any) -> str:
    """The proportional hazards model on the baseline, in a warning's
    words, by a name that exists: `` ({family}PH)`` where SurPyval has it,
    read by the baseline's class (``NormalPH`` for ``Gauss``), else
    `` (PH({name}))``, the ``PH`` factory of the baseline (``PH(Gompertz)``,
    #1992); nothing for a baseline SurPyval does not name."""
    import surpyval

    name = f"{_baseline_kind(distribution)}PH"
    if hasattr(surpyval, name):
        return f" ({name})"
    own = str(getattr(distribution, "name", ""))
    if type(getattr(surpyval, own, None)) is type(distribution):
        return f" (PH({own}))"
    return ""


#: Baselines whose hazard tends to 0 at an end of the support for every
#: value of the parameters, so that the least hazard is 0 exactly (in
#: SurPyval's parametrisation):
#: - Weibull: ``(beta / alpha) (x / alpha)^(beta - 1)`` is 0 at 0 for
#:   ``beta > 1`` and tends to 0 at infinity for ``beta < 1`` (``beta = 1``
#:   is the exponential, a measure-zero edge).
#: - LogNormal: tends to 0 at 0 and at infinity.
#: - Normal, Gumbel, Logistic, GumbelLEV: tend to 0 as ``x -> -inf`` (each
#:   increases: GumbelLEV's is ``u / (sigma (e^u - 1))``, ``u = e^-z``).
#: - Rayleigh: ``x / sigma^2``, 0 at 0.
#: - LogLogistic: ``(beta / alpha) (x / alpha)^(beta - 1) / (1 + (x /
#:   alpha)^beta)`` behaves as ``beta / x`` at infinity, for every
#:   ``alpha`` and ``beta``.
#: - InverseGaussian, BirnbaumSaunders: the density tends to 0 at 0
#:   (``exp(-lam / (2 x))`` and ``exp(-beta / (2 alpha^2 x))`` beat any
#:   power of ``x``) while ``sf`` tends to 1, so the hazard does.
_ZERO_FLOOR = frozenset(
    {
        "Weibull",
        "LogNormal",
        "Normal",
        "Gumbel",
        "Logistic",
        "GumbelLEV",
        "Rayleigh",
        "LogLogistic",
        "InverseGaussian",
        "BirnbaumSaunders",
    }
)

#: Baselines on the whole line whose hazard increases, so that where it
#: is not negative at 0 it is not negative after 0.
_INCREASING_WHOLE_LINE = frozenset(
    {"Normal", "Gumbel", "Logistic", "GumbelLEV"}
)

#: Baselines whose hazard is monotone, or rises to one peak and falls, for
#: every value of the parameters: its least value on an interval is at one
#: of the interval's ends, exactly (``_rmst_undefined``).
#: - Constant: Exponential. Monotone: Weibull, Gamma, Gompertz, Rayleigh,
#:   and the whole-line baselines above.
#: - One peak: LogNormal, InverseGaussian, BirnbaumSaunders, LogLogistic
#:   (its hazard falls throughout where the shape is 1 or less).
_LEAST_AT_ENDS = _INCREASING_WHOLE_LINE | frozenset(
    {
        "Exponential",
        "Weibull",
        "Gamma",
        "Gompertz",
        "Rayleigh",
        "LogNormal",
        "InverseGaussian",
        "BirnbaumSaunders",
        "LogLogistic",
    }
)

#: The name the packages beside this one import it by
LEAST_AT_ENDS = _LEAST_AT_ENDS


#: The probability of failure past which no life is left to move a mean.
_NO_LIFE_LEFT = 1.0 - 1e-15


def _rows_or_ph(distribution: Any) -> str:
    """What serves at every row where an additive hazards model is not a
    distribution."""
    return (
        "rows where the model is a distribution, or a proportional hazards "
        "model{}, which has no such limit".format(ph_model_named(distribution))
    )


def _refit_key(params: Any, center: Any) -> tuple:
    """A refit's parameters and baseline point, as a key."""
    c = None if center is None else np.asarray(center, float).tobytes()
    return np.asarray(params, dtype=float).tobytes(), c


# Expanding a bracket doubles its step: 2000 doublings pass the largest
# float from any start, so a search that has not reached its target by
# then never will (a cure fraction, or a hazard that stops growing).
_MAX_DOUBLINGS = 2000

#: A predicted failure probability within this of ``p`` counts as reaching
#: it in a step curve's quantile, the non-parametric ``qf``'s tolerance:
#: round-off in the curve would otherwise put the quantile a step late.
STEP_QF_TOL = 1e-9


class ConditionalSurvivalMixin:
    """``cs(x, given, Z)`` for a regression model with ``Hf(x, Z, ...)``.

    The host's ``Hf`` pairs rows of ``Z`` with the times as its ``sf``
    does; any further arguments of ``cs`` (``stratum``, ``group``,
    ``grid``, ...) are passed to it unchanged.
    """

    Hf: Callable[..., Any]

    def cs(
        self,
        x: npt.ArrayLike,
        given: npt.ArrayLike,
        Z: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        r"""
        Conditional survival: the probability that a unit with covariates
        ``Z`` that has survived to ``given`` survives a further ``x``,

        .. math::
            R(x \mid given, Z) = \frac{R(given + x \mid Z)}{R(given \mid Z)}
            = e^{-(H(given + x \mid Z) - H(given \mid Z))},

        the univariate models' ``cs(x, given)`` with the covariates of
        :meth:`sf` (#581).

        Parameters
        ----------
        x : array like or scalar
            The further durations.
        given : array like or scalar
            The ages already survived, broadcast against ``x`` (one age
            per unit and one ``x`` for all, say).
        Z : array like or DataFrame
            The covariates, paired with the times as :meth:`sf` pairs them:
            one row per element of ``x`` / ``given``, or a single row for
            all of them.
        *args, **kwargs
            Any further arguments of this model's :meth:`Hf` (``grid=True``
            for every time for every row; a Cox model's ``stratum``; a
            frailty model's ``group`` or ``frailty``).

        Returns
        -------
        cs : scalar or numpy array
            The conditional survival probabilities.

        Notes
        -----
        The ratio is taken from the model's cumulative hazard, which keeps
        it exact where :math:`R(given)` underflows (a unit far into the
        tail). Where :math:`R(given \mid Z) = 0` the conditional survival
        is undefined and ``nan`` is returned, as for the univariate
        models. A fleet's expected failures over a horizon, built on this,
        are :func:`surpyval.forecast`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)

        Two units, aged 2 and 8, surviving one more unit of time:

        >>> model.cs(1.0, [2.0, 8.0], [[0], [1]]).round(4)
        array([0.9362, 0.6843])
        >>> s = model.sf([3.0, 9.0], [[0], [1]])
        >>> (s / model.sf([2.0, 8.0], [[0], [1]])).round(4)
        array([0.9362, 0.6843])
        """
        xs, gs = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(given, dtype=float)
        )
        try:
            end = self.Hf(xs + gs, Z, *args, **kwargs)
        except TypeError as error:
            # An argument cs passed on that Hf does not take is cs's
            # mistake to report (#653), not Hf's.
            if "Hf()" not in str(error) or "argument" not in str(error):
                raise
            raise TypeError(str(error).replace("Hf()", "cs()")) from None
        start = self.Hf(gs, Z, *args, **kwargs)
        with np.errstate(invalid="ignore"):
            out = np.exp(np.asarray(start, dtype=float) - end)
        return out[()] if np.ndim(out) == 0 else out


def paired_probabilities(
    p: npt.ArrayLike, rows: npt.NDArray, grid: bool | None = None
) -> tuple[npt.NDArray, npt.NDArray, tuple[int, int] | None]:
    """The probabilities ``p`` (flat) and covariate ``rows`` of a
    regression model's ``qf(p, Z)``, one problem each: paired as ``sf``
    pairs times with rows (one row for every ``p``, or one ``p`` for
    every row), or, with ``grid``, every ``p`` for every row, with the
    ``(len(rows), len(p))`` shape to give the result. A ``qf`` that has no
    ``grid`` leaves it out, and the refusal of rows that do not pair does
    not name it (#2002). A probability outside [0, 1] is ``nan``, with one
    warning (#611)."""
    u = np.asarray(p, dtype=float).reshape(-1)
    rows = np.asarray(rows, dtype=float)
    shape = None
    if grid:
        shape = (rows.shape[0], u.size)
        u = np.tile(u, shape[0])
        rows = np.repeat(rows, shape[1], axis=0)
    else:
        check_paired_rows(
            u.size, rows.shape[0], grid=grid is not None, at="probability"
        )
        size = u.size if rows.shape[0] == 1 else max(u.size, rows.shape[0])
        u = np.broadcast_to(u, (size,))
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
    u = np.where(warn_outside_unit_interval(u), np.nan, u)
    return u, rows, shape


def unique_rows(rows: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The distinct covariate rows and, for each row, which it is: the
    curves of a step model are evaluated once per distinct row."""
    rows = np.asarray(rows, dtype=float)
    if rows.shape[0] == 0 or rows.shape[1] == 0:
        return rows[:1], np.zeros(rows.shape[0], dtype=int)
    uniq, inverse = np.unique(rows, axis=0, return_inverse=True)
    return uniq, np.ravel(inverse)


def step_quantiles(
    F: npt.NDArray, times: npt.NDArray, p: npt.NDArray
) -> npt.NDArray:
    """The first of ``times`` at which the failure probability ``F[k]``
    of problem ``k`` (the predicted curve at the step times, a row each,
    or one row for all) reaches ``p[k]``: ``nan`` where it never does (a
    curve that ends above ``1 - p``, as right censoring leaves it), and
    for a ``nan`` ``p``. A curve within ``STEP_QF_TOL`` of ``p`` counts
    as reaching it, and ``p = 0`` is the first time the curve rises above
    0, as for the non-parametric ``qf``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression._prediction import (
    ...     step_quantiles,
    ... )
    >>> F = np.array([[0.1, 0.5, 0.7], [0.2, 0.3, 0.4]])
    >>> step_quantiles(F, np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.5]))
    array([ 2., nan])
    """
    p = np.asarray(p, dtype=float)
    times = np.asarray(times, dtype=float)
    out = np.full(p.shape, np.nan)
    if not times.size or not p.size:
        return out
    target = np.maximum(p - STEP_QF_TOL, np.finfo(float).tiny)
    with np.errstate(invalid="ignore"):
        hit = np.asarray(F, dtype=float) >= target[:, None]
    found = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    out = np.where(found, times[first], np.nan)
    return np.where(np.isnan(p), np.nan, out)


def step_draws(
    H: npt.NDArray, times: npt.NDArray, U: npt.NDArray
) -> npt.NDArray:
    """Inverse-transform draws from a step cumulative hazard: for each
    uniform ``U`` (the survival probability the draw is to have), the
    first of ``times`` at which the non-decreasing ``H`` (the predicted
    cumulative hazard at those times) reaches ``-log(U)``. Where it never
    does -- the curve ends above ``U``, as right censoring leaves it --
    the draw is ``inf``: the unit outlives the data. A ``nan`` in ``H``
    (a missing covariate or stratum) gives ``nan`` draws.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression._prediction import step_draws
    >>> H = np.array([0.1, 0.1, 0.5])
    >>> step_draws(H, np.array([1.0, 2.0, 3.0]), np.array([0.95, 0.7, 0.5]))
    array([ 1.,  3., inf])
    """
    H = np.asarray(H, dtype=float)
    times = np.asarray(times, dtype=float)
    U = np.asarray(U, dtype=float)
    if np.isnan(H).any():
        return np.full(U.shape, np.nan)
    target = -np.log(U)
    idx = np.searchsorted(H, target, side="left")
    out = np.full(U.shape, np.inf)
    inside = idx < times.size
    out[inside] = times[idx[inside]]
    return out


def times_at_hazard(
    model: Any,
    params: npt.NDArray,
    rows: npt.NDArray,
    H_target: npt.NDArray,
    p: npt.NDArray | None = None,
) -> npt.NDArray:
    """The times at which the cumulative hazard of the parametric
    regression ``model`` at ``params`` and the centred covariate ``rows``
    (one per target) reaches each ``H_target``: ``0`` is the start of the
    support, ``inf`` its end, ``nan`` gives ``nan``.

    In closed form where the family and baseline have one
    (:func:`._closed_form_qf.closed_form_times`); every other target, and
    any the closed form cannot give as a finite float, by
    :func:`quantiles_by_inversion`. ``p``, where given, is ``1 -
    exp(-H_target)`` as the caller has it, which the inversion takes as
    it is."""
    from ._closed_form_qf import closed_form_times
    from ._count_life import count_quantiles, is_discrete

    if is_discrete(model.distribution):
        return count_quantiles(model, params, rows, H_target, p)
    H_target = np.asarray(H_target, dtype=float)
    rows = np.asarray(rows, dtype=float)
    out = closed_form_times(model.model, params, rows, H_target)
    lower, upper = (float(v) for v in model.distribution.support)
    if out is not None:
        out = np.where(H_target == 0, lower, out)
        out = np.where(H_target == np.inf, upper, out)
        todo = np.flatnonzero(np.isnan(out) & ~np.isnan(H_target))
        if not todo.size:
            return out
    else:
        out = np.full(H_target.shape, np.nan)
        todo = np.arange(H_target.size)
    with np.errstate(all="ignore"):
        if p is None:
            p = -np.expm1(-H_target)
        p = np.asarray(p, dtype=float)[todo]
        # The baseline's quantile, a start for each search.
        start = np.asarray(
            model.distribution.qf(
                np.clip(p, 0.0, 1.0), *params[: model.k_dist]
            ),
            dtype=float,
        ) * np.ones(p.shape)
    sub = rows[todo]
    out[todo] = quantiles_by_inversion(
        lambda t, k: model.model.Hf(t, sub[k], *params),
        p,
        model.distribution.support,
        start,
        lambda t, k: model.model.hf(t, sub[k], *params),
    )
    return out


def times_at_probability(
    model: Any,
    params: npt.NDArray,
    rows: npt.NDArray,
    p: npt.NDArray,
) -> npt.NDArray:
    """:func:`times_at_hazard` at the cumulative hazards ``-log(1 -
    p)``: the quantiles of a parametric regression at the probabilities
    ``p`` (in [0, 1] or ``nan``) and the centred covariate ``rows``."""
    with np.errstate(all="ignore"):
        p = np.asarray(p, dtype=float)
        H = -np.log1p(-p)
    return times_at_hazard(model, params, rows, H, p)


def quantiles_by_inversion(
    Hf: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    p: npt.NDArray,
    support: tuple[float, float],
    start: npt.NDArray,
    hf: Callable[[npt.NDArray, npt.NDArray], npt.NDArray] | None = None,
) -> npt.NDArray:
    """The times at which ``Hf(t, k)``, the cumulative hazard of problem
    ``k``, reaches ``-log(1 - p[k])``, for every ``k`` at once.

    ``p`` is in [0, 1] or ``nan`` (``nan`` gives ``nan``); ``p = 0`` is
    the start of the ``support`` and ``p = 1`` its end. Each search starts
    at ``start[k]`` (a finite guess inside the support, such as the
    baseline's quantile) and steps outward, doubling its step, until it
    brackets the target; a target never reached is ``inf`` (a cure
    fraction, or a hazard that stops growing). The brackets are then
    solved together to ``rtol=1e-12`` (:func:`solve_bracketed`).

    That tolerance is on the time, relative to the time itself, so where
    the quantile is far from 0 but close to where the hazard starts to
    accumulate -- an additive hazards model's support starting at -27, a
    small ``p`` there -- the cumulative hazard reached was off by 1e-5 of
    the target (#828). With the hazard ``hf(t, k)`` each answer is then
    taken by Newton's method on the cumulative hazard (a step is kept only
    where it stays in the bracket and brings the cumulative hazard closer
    to its target), which is accurate relative to the target.
    """
    lower, upper = (float(v) for v in support)
    out = np.full(p.shape, np.nan)
    out[p == 0] = lower
    out[p == 1] = upper
    k = np.flatnonzero((p > 0) & (p < 1))
    if not k.size:
        return out
    target = -np.log1p(-p[k])

    def gap(t: npt.NDArray, sel: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            H = np.asarray(Hf(t, k[sel]), dtype=float)
        return H - target[sel]

    guess = np.clip(np.asarray(start, dtype=float)[k], lower, upper)
    guess = np.where(np.isfinite(guess), guess, max(lower, 0.0))
    g_mid = gap(guess, np.arange(k.size))
    lo, g_lo = guess.copy(), g_mid.copy()
    hi, g_hi = guess.copy(), g_mid.copy()
    # Step down from the guess where it is past the target, up where it
    # is short of it; the start of the support has no hazard, so it ends
    # a downward search.
    _expand(gap, lo, g_lo, np.flatnonzero(g_mid > 0), -1, lower, target)
    _expand(gap, hi, g_hi, np.flatnonzero(g_mid < 0), +1, upper, target)
    # A bracket that ran off the floats: the quantile is past the largest
    # float on that side (or never reached, above).
    found = np.where(lo == -np.inf, -np.inf, np.inf)
    found = np.where(g_lo == 0, lo, np.where(g_hi == 0, hi, found))
    open_ = (g_lo < 0) & (g_hi > 0) & np.isfinite(lo) & np.isfinite(hi)
    if open_.any():
        sel = np.flatnonzero(open_)
        found[sel] = solve_bracketed(
            lambda t, s: gap(t, sel[s]),
            lo[sel],
            hi[sel],
            g_lo[sel],
            g_hi[sel],
            xtol=1e-300,
            rtol=1e-12,
        )
        if hf is not None:
            found[sel] = _newton_finish(
                gap, hf, k, sel, found[sel], lo[sel], hi[sel]
            )
    out[k] = found
    return out


def _newton_finish(
    gap: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    hf: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    k: npt.NDArray,
    sel: npt.NDArray,
    t: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    steps: int = 3,
) -> npt.NDArray:
    """Newton's steps on ``gap`` (the cumulative hazard less its target)
    from the bracketed answers ``t`` of the problems ``k[sel]``, with the
    hazard ``hf`` its derivative; a step is kept only where it stays in
    ``[lo, hi]`` and makes ``|gap|`` smaller.

    The bracket is widened by ``1e-10`` of ``|t|`` on each side: the
    cumulative hazard is computed in batches, and a vectorised ``exp`` or
    ``log`` may round the same time differently in a batch of another
    size, so the sign the bracket was found with can flip within a few
    ulps of its ends. An answer at an end of the bracket would then have
    no step that stays in it."""
    t = t.copy()
    slack = 1e-10 * np.abs(t)
    lo, hi = lo - slack, hi + slack
    with np.errstate(all="ignore"):
        g = gap(t, sel)
        for _ in range(steps):
            h = np.asarray(hf(t, k[sel]), dtype=float)
            new = t - g / h
            ok = np.isfinite(new) & (h > 0) & (new >= lo) & (new <= hi)
            if not ok.any():
                break
            g_new = gap(np.where(ok, new, t), sel)
            better = ok & (np.abs(g_new) < np.abs(g))
            if not better.any():
                break
            t = np.where(better, new, t)
            g = np.where(better, g_new, g)
    return t


def _expand(
    gap: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    end: npt.NDArray,
    g_end: npt.NDArray,
    active: npt.NDArray,
    direction: int,
    limit: float,
    target: npt.NDArray,
) -> None:
    """Move ``end`` (in place, with its ``g_end``) away from the guess in
    ``direction`` until ``gap`` changes sign or ``end`` reaches ``limit``.
    At a finite ``limit`` (the start or end of the support) the gap is
    known without evaluating: ``-target`` at the start, where nothing has
    happened yet."""
    step = np.maximum(np.abs(end), 1.0)
    for _ in range(_MAX_DOUBLINGS):
        if not active.size:
            return
        with np.errstate(over="ignore", invalid="ignore"):
            moved = end[active] + direction * step[active]
        at_limit = (moved <= limit) if direction < 0 else (moved >= limit)
        moved = np.where(at_limit, limit, moved)
        g = gap(moved, active)
        if direction < 0 and np.isfinite(limit):
            g = np.where(at_limit, -target[active], g)
        end[active], g_end[active] = moved, g
        crossed = (g <= 0) if direction < 0 else (g >= 0)
        stuck = at_limit | ~np.isfinite(moved)
        step[active] *= 2.0
        active = active[~(crossed | stuck)]


def _knots_of_a_cliff(
    sf: Callable[[npt.NDArray], npt.NDArray], t: npt.NDArray, S: npt.NDArray
) -> Callable[[float], npt.NDArray] | None:
    """``_knots_of_a_fall`` for a survival ``S`` at the times ``t`` that
    falls over many octaves, but by much of one octave's fall at once: the
    edges over that cliff, or ``None``.

    The steepest of the octaves is looked at in 64 parts with those on
    either side of it, and the parts around the steepest one again, while
    they hold half of the fall there and the steepest alone a tenth. (A
    Weibull life of shape 900 with a constant hazard besides, its cliff
    next to 1024, had a mean 4e-4 off.)"""
    steepest = int(np.argmax(S[:-1] - S[1:]))
    lo, hi = t[max(steepest - 1, 0)], t[min(steepest + 2, t.size - 1)]
    found = False
    for _ in range(6):
        t = np.linspace(lo, hi, 65)
        S = np.asarray(sf(t), dtype=float)
        falls = S[:-1] - S[1:]
        whole = float(S[0] - S[-1])
        if S.size != t.size or np.isnan(S).any() or not whole > 0:
            return None
        k = int(np.argmax(falls))
        if found and falls[k] < 0.1 * whole:
            break
        first, last = max(k - 8, 0), min(k + 9, 64)
        if S[first] - S[last] < 0.5 * whole or falls[k] < 0.1 * whole:
            return None
        lo, hi, found = t[first], t[last], True
    edges = np.linspace(lo, hi, 17)
    return lambda T: edges[edges <= T]


def _knots_of_a_fall(
    sf: Callable[[npt.NDArray], npt.NDArray], start: float
) -> Callable[[float], npt.NDArray] | None:
    """Panel edges over the fall of a survival ``sf`` that falls within a
    few octaves of time past ``start``, or over a cliff in a wider fall
    (``_knots_of_a_cliff``), for
    :func:`.tvc_path.integrate_to_infinity` (its ``knots``); ``None`` for
    one that falls more slowly, or has no value somewhere.

    The integral's panels end at powers of 2. Where nearly every life ends
    within 0.2% of one, no node of a panel fell inside the fall, both rules
    agreed on a survival of 1 up to the panel's end, and the mean was that
    end: 1024 for lives of 1024 with a scatter of 0.3. The fall is looked
    for between the powers of 2, 64 parts at a time."""
    t = start + 2.0 ** np.arange(-60, 61)
    for _ in range(5):
        S = np.asarray(sf(t), dtype=float)
        if S.size != t.size or np.isnan(S).any():
            return None
        near = 1e-12 * S[0]
        first = int(np.argmin(S >= S[0] - near)) - 1
        last = int(np.argmax(S <= S[-1] + near))
        if first < 0 or last <= first:
            return None
        if t.size == 121 and last - first > 4:
            return _knots_of_a_cliff(sf, t, S)
        lo, hi = t[first], t[last]
        if t.size != 121 and last - first > 8:
            break
        t = np.linspace(lo, hi, 65)
    edges = np.linspace(lo, hi, 17)
    return lambda T: edges[edges <= T]


class RestrictedMeanMixin:
    """``rmst``, ``rmst_cb`` and ``rmst_diff`` at covariates ``Z`` for a
    parametric regression model: the area under ``sf(t, Z)`` from 0 to
    ``tau``, by adaptive quadrature, with delta-method (and bootstrap)
    bounds from the fitted parameters' covariance.

    The host provides ``model.sf(x, Zc, *params)`` at centred covariate
    rows, ``distribution.support``, ``_prepare_Z``, ``_n_covariates``,
    ``_centred``, ``_eval_params``, ``_wald_state``, ``_check_inference``
    and ``_refuse_weighted_method``, as the parametric regression models
    do.
    """

    model: Any
    distribution: Any
    data: Any
    _prepare_Z: Callable[..., Any]
    _n_covariates: Callable[..., int]
    _centred: Callable[..., Any]
    _eval_params: Callable[..., Any]
    _wald_state: Callable[..., Any]
    _check_inference: Callable[..., None]
    _refuse_weighted_method: Callable[..., None]
    _is_additive: Callable[..., bool]
    _has_center: Callable[..., bool]
    center: Any

    def _rmst_tau(self, tau: Any, what: str) -> npt.NDArray:
        """The horizons as a flat array: the largest observed time where
        ``tau`` is None; a negative or infinite one is refused."""
        if tau is None:
            if getattr(self, "data", None) is None:
                raise ValueError(
                    f"{what}: this model holds no data to take the default "
                    "tau (the largest observed time) from; pass tau."
                )
            x = np.asarray(self.data.x, dtype=float)
            tau = float(np.max(x[np.isfinite(x)]))
        t = np.atleast_1d(np.asarray(tau, dtype=float)).reshape(-1)
        bad = ~np.isnan(t) & ~((t >= 0) & np.isfinite(t))
        if np.any(bad):
            raise ValueError(
                "{}: tau = {} is not a finite time at or above 0. The "
                "restricted mean is the area under sf(t, Z) from 0 to tau; "
                "for the area to infinity use mean(Z).".format(
                    what, t[bad].tolist()
                )
            )
        return t

    def _rmst_pairs(
        self, tau: Any, Z: Any, what: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The horizons and covariate rows paired, one row each (one
        ``tau`` for every row, or one row for every ``tau``)."""
        from surpyval.utils.shapes import check_paired_rows, covariate_rows

        t = self._rmst_tau(tau, what)
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        check_paired_rows(t.size, rows.shape[0], grid=False)
        n = max(t.size, rows.shape[0])
        t = np.broadcast_to(t, (n,)).copy()
        rows = np.ascontiguousarray(
            np.broadcast_to(np.asarray(rows, float), (n, rows.shape[1]))
        )
        return t, rows

    def _covariate_rounding(
        self, rows_c: npt.NDArray, params: Any, center: Any = None
    ) -> npt.NDArray:
        """The rounding error of ``beta'(Z - center)`` at each centred row
        ``rows_c`` of an additive hazards model: 8 eps of the size of what
        it is worked out from, ``sum |beta_j| (|Z_j| + |center_j|)``
        (``|Z_j|`` at most ``|Z_j - center_j| + |center_j|``). ``center`` is
        the point the rows are relative to, the model's by default.

        The covariate means of a centred fit, worked out again
        (``Z.mean(axis=0)``), can differ from ``center`` in the last bit,
        so ``beta'(Z - center)`` is about -1e-17 there, not 0: no
        negative hazard."""
        beta = np.abs(np.asarray(params, dtype=float)[self._k_dist() :])
        center = getattr(self, "center", None) if center is None else center
        c = np.zeros(beta.size) if center is None else np.asarray(center)
        size = np.abs(rows_c) + 2.0 * np.abs(np.asarray(c, dtype=float))
        return np.asarray(8.0 * np.finfo(float).eps * (size @ beta))

    def _k_dist(self) -> int:
        return int(cast(Any, self).k_dist)

    def _rmst_undefined(
        self,
        taus: npt.NDArray,
        rows_c: npt.NDArray,
        params: Any,
        center: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The pairs of horizon ``taus[i]`` and centred covariate row
        ``rows_c[i]`` at which an additive hazards model at ``params`` has
        no restricted mean, and those of them that have one at a shorter
        horizon: ``(undefined, later)`` (#1972).

        The model is a distribution only where the hazard ``h_0(t) + b``,
        ``b = beta'(Z - center)``, and its integral are not negative
        (#376, #828). On ``[0, tau]`` that is the hazard alone: the
        integral starts at ``H_0(0) >= 0``, so it can only turn negative
        after the hazard has. A pair is undefined where the least hazard
        on ``[0, tau]`` is below 0 by more than the rounding error of ``b``
        (:meth:`_covariate_rounding`, with ``center`` the point the rows
        are relative to), and ``later`` where the hazard is above 0 at the
        start all the same.

        ``b`` is constant, so the least hazard is where ``h_0`` is least:
        at 0 or ``tau``, exactly, for the baselines of
        ``_LEAST_AT_ENDS``. For any other (an ExpoWeibull's or a
        GeneralizedGamma's hazard can be a bathtub) it is the least of
        ``h_0`` at the ends and at the nodes the quadrature of
        ``_rmst_at`` takes for that pair alone, and of a minimisation
        between the neighbours of the least of them. A row with
        ``b >= 0`` has no negative hazard. No other family has such
        pairs."""
        none = np.zeros(taus.shape, dtype=bool)
        if not self._is_additive():
            return none, none.copy()
        lower = float(self.distribution.support[0])
        start = lower if np.isfinite(lower) and lower > 0 else 0.0
        with np.errstate(all="ignore"):

            def h(t: Any, rows: npt.NDArray) -> npt.NDArray:
                # (the most the hazard can be, given the rounding of b)
                t = np.broadcast_to(np.asarray(t, float), (rows.shape[0],))
                return np.asarray(
                    self.model.hf(t, rows, *params), float
                ) + self._covariate_rounding(rows, params, center)

            asked = np.all(np.isfinite(rows_c), axis=1) & (taus >= start)
            first = h(start, rows_c)
            undefined = asked & ((first < 0) | (h(taus, rows_c) < 0))
            if _baseline_kind(self.distribution) not in _LEAST_AT_ENDS:
                k = self._k_dist()
                b = np.asarray(rows_c @ np.asarray(params, float)[k:])
                for i in np.flatnonzero(asked & ~undefined & (b < 0)):
                    undefined[i] = self._dips_below_0(
                        h, start, float(taus[i]), rows_c[i : i + 1], params
                    )
            above = first > 2.0 * self._covariate_rounding(
                rows_c, params, center
            )
        return undefined, undefined & above

    def _dips_below_0(
        self,
        h: Callable[[Any, npt.NDArray], npt.NDArray],
        start: float,
        tau: float,
        row: npt.NDArray,
        params: Any,
    ) -> bool:
        """Whether the hazard ``h(t, row)`` is negative inside ``[start,
        tau]``: at a node of the quadrature of ``_rmst_at``, or where a
        minimisation between the neighbours of the least node ends."""
        from scipy.optimize import minimize_scalar

        nodes: list[float] = []
        self._rmst_at(np.array([tau]), row, params, nodes)
        t = np.unique(np.append(tau * np.array(nodes), [start, tau]))
        t = t[t >= start]
        at = h(t, np.repeat(row, t.size, axis=0))
        if np.any(at < 0):
            return True
        if t.size < 3 or np.all(np.isnan(at)):
            return False
        j = int(np.nanargmin(at))
        found = minimize_scalar(
            lambda v: float(h(v, row)[0]),
            bounds=(t[max(j - 1, 0)], t[min(j + 1, t.size - 1)]),
            method="bounded",
            options={"xatol": 1e-10 * max(tau, 1e-300)},
        )
        return bool(found.fun < 0)

    def _warn_rmst_undefined(
        self, what: str, undefined: npt.NDArray, later: npt.NDArray
    ) -> None:
        """One warning that counts the pairs ``undefined``
        (``_rmst_undefined``), whose restricted mean is ``nan``, and says
        what serves there: a shorter horizon only at the pairs ``later``."""
        k = int(undefined.sum())
        if not k:
            return
        bz = "beta'(Z - center)" if self._has_center() else "beta'Z"
        j = int(later.sum())
        shorter = (
            f"a shorter tau (at {j} of them, where the hazard turns negative "
            "only after 0), "
            if j
            else ""
        )
        warnings.warn(
            "{}: at {} of the {} pairs of tau and covariate row the additive "
            "hazard h_0(t) + {} is negative on part of [0, tau], where the "
            "model is not a distribution (sf is nan there), so the "
            "restricted mean is not defined at such a pair, and it and its "
            "bounds are nan. Use {}{}.".format(
                what,
                k,
                undefined.size,
                bz,
                shorter,
                _rows_or_ph(self.distribution),
            ),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _rmst_at(
        self,
        taus: npt.NDArray,
        rows_c: npt.NDArray,
        params: Any,
        nodes: list[float] | None = None,
    ) -> npt.NDArray:
        """``int_0^tau_i S(t | row_i) dt`` at the parameters ``params``
        for centred covariate rows ``rows_c``, as ``tau_i int_0^1 S(tau_i
        s | row_i) ds`` by one vector-valued adaptive quadrature (Gauss-
        Kronrod, to 1e-12 relative); ``S = 1`` below the support. Each
        ``s`` it takes is added to ``nodes``, where given. The integral
        alone: where an additive hazards model has no restricted mean
        (``_rmst_undefined``) it is a number all the same, and its
        callers say so."""
        from scipy.integrate import quad_vec

        from ._count_life import count_means, is_discrete

        out = np.full(taus.shape, np.nan)
        ok = ~np.isnan(taus) & np.all(np.isfinite(rows_c), axis=1)
        if is_discrete(self.distribution):
            out[ok] = count_means(
                lambda k, row: self.model.sf(k, row, *params),
                rows_c[ok],
                taus[ok],
            )
            return out
        # (nothing to integrate: a quadrature of 0 alone has no relative
        # error to reach, and does not end)
        out[ok & (taus == 0)] = 0.0
        ok &= taus != 0
        if not ok.any():
            return out
        t_ok, r_ok = taus[ok], rows_c[ok]
        lower = float(self.distribution.support[0])
        inside = lower + 1.0 if np.isfinite(lower) else 0.0

        def integrand(s: float) -> npt.NDArray:
            if nodes is not None:
                nodes.append(float(s))
            t = t_ok * s
            below = t < lower
            with np.errstate(all="ignore"):
                S = np.asarray(
                    self.model.sf(np.where(below, inside, t), r_ok, *params),
                    dtype=float,
                )
            return t_ok * np.where(below, 1.0, S)

        with np.errstate(all="ignore"):
            value, _ = quad_vec(
                integrand, 0.0, 1.0, epsabs=0.0, epsrel=1e-12, norm="max"
            )
        out[ok] = value
        return out

    def _rmst_wald(
        self,
        taus: npt.NDArray,
        rows: npt.NDArray,
        robust: bool,
        cluster: Any,
        undefined: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The restricted means and their delta-method standard errors,
        ``nan`` at the pairs ``undefined`` (``_rmst_undefined``)."""
        from surpyval.utils.linalg import delta_method_se

        params, center, cov = self._wald_state(robust, cluster, "wald")
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        value = self._rmst_at(taus, rows_c, params)
        with np.errstate(all="ignore"):
            se = delta_method_se(
                lambda p: self._rmst_at(taus, rows_c, p),
                params,
                cov,
                scale_free=True,
            )
        se = np.asarray(se, dtype=float)
        if undefined.any():
            value = np.where(undefined, np.nan, value)
            se = np.where(undefined, np.nan, se)
        return value, se

    @staticmethod
    def _rmst_logit_cb(
        value: npt.NDArray,
        se: npt.NDArray,
        taus: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The Wald bounds on the logit of ``value / tau``, which keep
        them in ``(0, tau)``; at a ``value`` of 0 or ``tau`` (or a zero
        standard error) the bound is the value."""
        from scipy.special import expit, ndtri

        from surpyval.utils.linalg import bound_signs

        alpha, signs = bound_signs(alpha_ci, bound)
        with np.errstate(all="ignore"):
            psi = np.log(value) - np.log(taus - value)
            se_psi = se * (1.0 / value + 1.0 / (taus - value))
            out = taus[:, None] * expit(
                psi[:, None] + signs * ndtri(1.0 - alpha) * se_psi[:, None]
            )
        edge = ~np.isfinite(psi) | (se == 0)
        out = np.where(edge[:, None], value[:, None], out)
        out = np.where(np.isnan(value)[:, None], np.nan, out)
        return out if bound == "two-sided" else out[:, 0]

    @wald_needs_a_maximum
    def rmst(
        self,
        tau: float | None,
        Z: Any,
        alpha_ci: float = 0.05,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> dict:
        r"""
        Restricted mean survival time up to ``tau`` of a unit with
        covariates ``Z``, with inference: the univariate models' ``rmst``
        with the covariates of :meth:`sf`.

        It is the expected time such a unit lives within the first
        ``tau`` of its life, the area under its predicted survival curve,

        .. math::
            \mu(\tau \mid Z) = \int_0^\tau S(t \mid Z)\, dt
            = E[\min(T, \tau) \mid Z],

        taken by adaptive quadrature (to 1e-12 relative). The standard
        error is the delta method's, from the gradient of
        :math:`\mu(\tau \mid Z)` in the parameters (central differences)
        and their covariance; the interval is that Wald bound on the
        logit of :math:`\mu/\tau`, so it stays in :math:`(0, \tau)`
        (:meth:`rmst_cb` with ``method="wald"``).

        An additive hazards model has no restricted mean at a row whose
        hazard :math:`h_0(t) + \beta' Z` is negative on part of
        :math:`[0, \tau]`: it is not a distribution there, and
        :meth:`sf` is ``nan``. The result is ``nan``, with one warning
        that counts such rows and says what to use instead. At the other
        rows the interval warns as :meth:`rmst_cb`'s Wald bound does.

        Parameters
        ----------
        tau : scalar or None
            The horizon; ``None`` takes the largest observed time.
        Z : array like or DataFrame
            One covariate row, or several (a result for each).
        alpha_ci : float, optional
            Significance level for the interval (default 0.05).
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance, as
            :meth:`cb` does with it. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit.

        Returns
        -------
        dict
            ``{"rmst", "se", "lower", "upper", "tau"}``, as the univariate
            models' ``rmst``: numbers for one row of ``Z``, arrays (one
            entry per row) for several.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> res = model.rmst(8.0, [1])
        >>> print(round(res["rmst"], 4), round(res["se"], 4))
        4.8975 0.3033
        """
        from surpyval.utils.validation import check_alpha_ci

        check_alpha_ci(alpha_ci)
        if tau is not None and np.size(tau) != 1:
            raise ValueError(
                "rmst takes one tau; rmst_cb bounds several at once."
            )
        self._check_inference()
        self._refuse_weighted_method("wald")
        t, rows = self._rmst_pairs(tau, Z, "rmst")
        undefined = self._rmst_checked("rmst", t, rows)
        value, se = self._rmst_wald(t, rows, robust, cluster, undefined)
        cb = self._rmst_logit_cb(value, se, t, alpha_ci, "two-sided")
        if self._is_additive() and not np.isnan(cb).all():
            params, center, cov = self._wald_state(robust, cluster, "wald")
            self._warn_wald_past_support(
                "rmst",
                np.asarray(rows, dtype=float),
                cb,
                params,
                center,
                cov,
                alpha_ci,
                "two-sided",
                undefined,
                compare="it with rmst_cb(method='bootstrap')",
                until=t,
                start=0.0,
            )
        out: dict[str, Any] = {
            "rmst": value,
            "se": se,
            "lower": cb[:, 0],
            "upper": cb[:, 1],
            "tau": float(t[0]),
        }
        if value.size == 1:
            return {k: float(np.ravel(v)[0]) for k, v in out.items()}
        return out

    def _rmst_checked(
        self, what: str, taus: npt.NDArray, rows: npt.NDArray
    ) -> npt.NDArray:
        """The pairs with no restricted mean at the estimate
        (``_rmst_undefined``), warned of once."""
        undefined, later = self._rmst_undefined(
            taus,
            np.asarray(self._centred(rows), dtype=float),
            self._eval_params(),
        )
        self._warn_rmst_undefined(what, undefined, later)
        return undefined

    @keeps_query_shape
    @wald_needs_a_maximum
    def rmst_cb(
        self,
        tau: npt.ArrayLike | None,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the restricted mean survival time
        :meth:`rmst` at covariates ``Z``, at one horizon or several.

        On an additive hazards model every bound is ``nan``, with one
        warning that counts them, at the pairs of ``tau`` and row whose
        restricted mean is not defined (:meth:`rmst`: the hazard is
        negative on part of ``[0, tau]``). At the other pairs, a bootstrap
        refit with no restricted mean is left out of the interval and
        counted in a warning, and past half of the refits the bound is
        refused; and the likelihood-ratio bound takes in the models of its
        region with none by their integral of ``sf``, up to ``tau``, as
        :meth:`cb` takes in those whose ``sf`` would be above 1. The Wald
        bound warns as :meth:`cb` does, of the rows where it can reach a
        negative failure rate.

        Parameters
        ----------
        tau : array like, scalar or None
            The horizons, paired with the rows of ``Z`` as :meth:`sf`
            pairs times with them (one row for every ``tau``, or one
            ``tau`` for every row); ``None`` takes the largest observed
            time.
        Z : array like or DataFrame
            The covariates.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default) is the delta method on the logit of
            ``rmst / tau``; ``'lr'`` the likelihood-ratio bound, the
            smallest and largest RMST over the parameters whose likelihood
            is within the critical value of the best (all the model's free
            parameters, as :meth:`cb` with ``method='lr'``; Cox & Hinkley
            1974, section 9.3), searched on the same logit scale; it is
            slower, and needs the data. ``'bootstrap'`` is the percentile
            interval of the RMST over the case bootstrap refits of
            :meth:`cb`, and ``'bca'`` the BCa interval of the same refits.
            Where the RMST is 0 (``tau = 0``) or ``tau`` (no failure is
            possible before ``tau``) every bound is that value.
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only).
            Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only), as for :meth:`cb`.
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance; ``method``
            must be ``"wald"``. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit.

        Returns
        -------
        numpy array
            The bound(s), one row per pair of ``tau`` and row of ``Z``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.rmst_cb(8.0, [[0], [1]]).round(3)
        array([[5.746, 6.735],
               [4.287, 5.467]])
        """
        from surpyval.utils.validation import (
            BOUNDS,
            check_alpha_ci,
            check_option,
        )

        from ._bootstrap import bound_method
        from ._inference import check_robust_request

        check_alpha_ci(alpha_ci)
        method = bound_method(self, "rmst_cb", method, bca=True)
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        self._check_inference(method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        t, rows = self._rmst_pairs(tau, Z, "rmst_cb")
        undefined = self._rmst_checked(f"rmst_cb(method={method!r})", t, rows)
        if method == "lr":
            from ._likelihood_ratio import rmst_cb_lr
            from .additive_hazards._constant_hazard import (
                constant_hazard_rmst_lr,
            )

            # (an additive hazard on an Exponential baseline is constant:
            # the restricted mean is a function of it alone)
            constant = _baseline_kind(self.distribution) == "Exponential"
            search = (
                constant_hazard_rmst_lr
                if constant and self._is_additive()
                else rmst_cb_lr
            )
            rows = np.asarray(rows, float)
            found = search(self, t, rows, alpha_ci, bound, undefined)
            warn_if_left_out(
                self,
                found,
                lambda m: m._rmst_at(
                    t, np.asarray(m._centred(rows), float), m._eval_params()
                ),
                "the restricted mean",
                alpha_ci,
                bound,
            )
            return found
        if method in ("bootstrap", "bca"):
            from ._bootstrap import function_bounds, refits

            if undefined.all():
                # No refit can give a bound: none is drawn.
                from surpyval._bootstrap import check_n_boot

                check_n_boot(n_boot)
                sides = (2,) if bound == "two-sided" else ()
                return np.full(t.shape + sides, np.nan)
            fits = refits(self, n_boot, random_state)
            if self._is_additive():
                return self._additive_rmst_bounds(
                    t, rows, undefined, fits, alpha_ci, bound, method
                )

            def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
                rows_c = np.asarray(self._centred(rows, center), float)
                return self._rmst_at(t, rows_c, p)

            return function_bounds(
                self, fits, value, None, alpha_ci, bound, method
            )
        value_, se = self._rmst_wald(t, rows, robust, cluster, undefined)
        out = self._rmst_logit_cb(value_, se, t, alpha_ci, bound)
        if self._is_additive() and not np.isnan(out).all():
            params, center, cov = self._wald_state(robust, cluster, method)
            self._warn_wald_past_support(
                "rmst_cb",
                np.asarray(rows, dtype=float),
                out,
                params,
                center,
                cov,
                alpha_ci,
                bound,
                undefined,
                until=t,
                start=0.0,
            )
        return out

    def _additive_rmst_bounds(
        self,
        taus: npt.NDArray,
        rows: npt.NDArray,
        undefined: npt.NDArray,
        fits: Any,
        alpha_ci: float,
        bound: str,
        method: str,
    ) -> npt.NDArray:
        """``rmst_cb(method='bootstrap' or 'bca')`` of an additive hazards
        model: the interval of each refit's restricted mean, ``nan`` at
        the pairs ``undefined`` at the estimate. A refit whose hazard is
        negative on part of ``[0, tau]`` at a pair has no restricted mean
        there (``_rmst_undefined``, at the refit's own baseline point): it
        is left out of that pair's interval and counted in one warning,
        and past half of the refits the engine refuses the bound, as for
        ``mean_cb`` (:meth:`_additive_mean_bounds`, #1939)."""

        def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
            rows_c = np.asarray(self._centred(rows, center), float)
            v = self._rmst_at(taus, rows_c, p)
            v[self._rmst_undefined(taus, rows_c, p, center)[0]] = np.nan
            # (a pair undefined at the estimate takes no part)
            v[undefined] = 0.0
            return v

        n = taus.size
        instead = "method='wald', which needs no refits"
        out, parts = self._bounds_of_defined(
            fits,
            value,
            undefined,
            alpha_ci,
            bound,
            method,
            "rmst_cb",
            instead,
            [
                f"the restricted mean to tau = {taus[i]:g} at position {i}"
                for i in range(n)
            ],
            "restricted mean",
            f"{n} pairs of tau and covariate row",
            "is negative on part of [0, tau], or their parameters ran off",
        )
        self._warn_refits_lacking(
            f"rmst_cb(method={method!r})", parts, instead
        )
        return out

    def _whole_line_mean(
        self, rows: npt.NDArray, params: Any, center: Any = None
    ) -> npt.NDArray:
        """The mean life of an additive hazards model at the covariate
        ``rows`` (as given, not centred), at the parameters ``params``
        with the baseline at ``center`` (the model's by default):
        :meth:`mean`'s, of the model at those parameters. On a baseline on
        the whole line that is ``int_0^inf S dt`` less the area under
        ``F`` before 0 (as ``mean_cb``'s Wald and bootstrap bounds read
        it); on any baseline it is ``nan`` at a row where the additive
        hazard turns negative (the model is no distribution there). Also
        ``nan`` for each row where the parameters make no model (a refit
        that ran off)."""
        from surpyval.utils.warnings import ignoring_warnings

        with ignoring_warnings():
            try:
                model = cast(Any, self).with_params(params)
            except ValueError:
                return np.full(rows.shape[0], np.nan)
            if center is not None:
                model.center = np.asarray(center, dtype=float)
            return np.atleast_1d(np.asarray(model.mean(rows), dtype=float))

    def _below_the_baseline(
        self, rows: npt.NDArray, params: Any, center: Any = None
    ) -> npt.NDArray:
        """The covariate ``rows`` (as given) at which an additive hazards
        model on a positive support, at ``params`` with the baseline at
        ``center`` (the model's by default), can have a negative hazard
        ``h_0(t) + b``, ``b = beta'(Z - center)``: ``b`` is below minus the
        least baseline hazard (:meth:`_hazard_floor`; 0 where that is not
        known) by more than its rounding error."""
        params = np.asarray(params, dtype=float)
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        with np.errstate(all="ignore"):
            b = rows_c @ params[self._k_dist() :]
            b = b + self._covariate_rounding(rows_c, params, center)
        kind, i, _ = self._hazard_floor(params)
        return b < (-params[i] if kind == "param" else 0.0)

    def _additive_mean(
        self, rows: npt.NDArray, params: Any, center: Any = None
    ) -> npt.NDArray:
        """The mean life of an additive hazards model at the covariate
        ``rows`` (as given), at ``params`` with the baseline at ``center``
        (the model's by default), as ``mean_cb``'s Wald and bootstrap
        bounds read it.

        It is :meth:`_mean_at`'s, but :meth:`mean`'s own on a baseline on
        the whole line, and where the hazard can be negative
        (:meth:`_below_the_baseline`): ``nan`` where it is, and the mean
        where it is so only past every life. A Weibull's hazard with a
        shape below 1 falls to 0 far out, where ``sf`` has long been 0;
        beyond, ``sf`` rises again, and :meth:`_mean_at` reads that as an
        infinite mean."""
        if not np.isfinite(float(self.distribution.support[0])):
            return self._whole_line_mean(rows, params, center)
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        out = self._mean_at(rows_c, params)
        below = self._below_the_baseline(rows, params, center)
        if below.any():
            out[below] = self._whole_line_mean(rows[below], params, center)
        return out

    def _additive_mean_bounds(
        self,
        rows: npt.NDArray,
        fits: Any,
        alpha_ci: float,
        bound: str,
        method: str,
    ) -> npt.NDArray:
        """``mean_cb(method='bootstrap' or 'bca')`` of an additive hazards
        model: the interval of each refit's mean at its parameters and
        baseline point (:meth:`_additive_mean`). A refit whose additive
        hazard turns negative somewhere (``h_0(t) + beta'Z < 0``; on the
        whole line, far before 0, where ``h_0`` dies away) is no
        distribution there and has no mean: it is left out of that row's
        interval, which is from the refits that have one, counted in one
        warning, and refused past half of the refits by the engine's rule,
        whose warning names what serves. A row whose mean at the estimate
        is not defined has a ``nan`` bound, said in the same warning
        (#1939; on a positive support #2006)."""
        whole_line = not np.isfinite(float(self.distribution.support[0]))

        def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
            return self._additive_mean(rows, p, center)

        params = self._eval_params()
        n = rows.shape[0]
        own = np.isnan(value(params))
        instead = (
            _WHOLE_LINE_INSTEAD
            if whole_line
            else "method='wald', which needs no refits"
        )
        # A row the engine refuses has a mean at the estimate, so its
        # hazard is negative nowhere: the bound named has a number there.
        out, parts = self._bounds_of_defined(
            fits,
            value,
            own,
            alpha_ci,
            bound,
            method,
            "mean_cb",
            instead,
            [f"the mean at covariate row {i}" for i in range(n)],
            "mean",
            f"{n} covariate rows",
            "turns negative somewhere, "
            + ("where h_0 dies away before 0, " if whole_line else "")
            + "or their parameters ran off",
        )
        if own.any():
            parts.append(
                "the mean is not defined at the estimate itself at {} of the "
                "{} covariate rows (mean() is nan there), so the bound is nan "
                "there".format(int(own.sum()), n)
            )
        # (a row counted for its refits has a mean at the estimate too)
        serves = not own.any() or self._rmst_serves(rows[own], params, None)
        self._warn_refits_lacking(
            f"mean_cb(method={method!r})",
            parts,
            instead if serves else _rows_or_ph(self.distribution),
        )
        return out

    def _rmst_serves(
        self, rows: npt.NDArray, params: Any, center: Any
    ) -> bool:
        """Whether ``rmst_cb`` has a number, whatever the horizon, at
        every one of the covariate ``rows``, whose mean is not defined:
        their hazard is negative before 0 alone. On the baselines of
        ``_INCREASING_WHOLE_LINE`` the hazard is least at 0 on every
        ``[0, tau]``, so that is ``_rmst_undefined``'s answer at the
        horizon 0; elsewhere it is not said."""
        if _baseline_kind(self.distribution) not in _INCREASING_WHOLE_LINE:
            return False
        if not np.all(np.isfinite(rows)):
            return False
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        undefined, _ = self._rmst_undefined(
            np.zeros(rows.shape[0]), rows_c, params, center
        )
        return not undefined.any()

    def _bounds_of_defined(
        self,
        fits: Any,
        value: Callable[..., npt.NDArray],
        own: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        name: str,
        instead: str,
        names: list[str],
        noun: str,
        places: str,
        why: str,
    ) -> tuple[npt.NDArray, list[str]]:
        """The bootstrap or BCa bounds, for the bound method ``name``, of
        ``value(params, center)``, a function (the ``noun``) an additive
        hazards model's refit does not always define (``nan``): a refit
        without it is left out of that value's interval, and past half of
        the refits the engine refuses the bound, naming it by ``names`` and
        pointing to ``instead``. A value not defined at the estimate
        (``own``) is ``nan``. Returned with the parts of the warning that
        counts the refits left out (over ``places``, for the reason
        ``why``; :meth:`_warn_refits_lacking`)."""
        from ._bootstrap import _jackknife, function_bounds

        kept_values: dict = {}

        def kept_value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
            out = value(p, center)
            kept_values[_refit_key(p, center)] = out
            # (the engine is not asked for a bound about no estimate)
            return out[~own]

        out = np.full(
            (own.size, 2) if bound == "two-sided" else own.size, np.nan
        )
        if own.all():
            fits.warn("", name)
            for f in fits.draws.fits:
                kept_value(f.params, f.center)
        else:
            out[~own] = function_bounds(
                self,
                fits,
                kept_value,
                None,
                alpha_ci,
                bound,
                method,
                skip_missing=True,
                instead=instead,
                name=name,
                names=[names[i] for i in np.flatnonzero(~own)],
            )
        none = np.array([[np.nan] * own.size])

        def lacking_of(keys: list) -> npt.NDArray:
            return np.array(
                [np.isnan(kept_values.get(k, none)) for k in keys], dtype=bool
            ).reshape(len(keys), -1)

        kept = fits.draws.fits
        lacking = lacking_of([_refit_key(f.params, f.center) for f in kept])
        # (a value refused past half is the engine's to say)
        open_ = ~past_half_of(lacking) & ~own
        shown = (lacking.sum(axis=0) > 0) & open_
        thin = np.zeros_like(shown)
        n_jack = 0
        have = np.zeros(own.size, dtype=int)
        if method == "bca":
            jack = [
                _refit_key(f.params, f.center) for f, _ in _jackknife(self)
            ]
            n_jack = len(jack)
            have = (~lacking_of(jack)).sum(axis=0)
            thin = (have < n_jack) & open_
        bz = "beta'(Z - center)" if self._has_center() else "beta'Z"

        def span(counts: list) -> str:
            counts = sorted(set(counts))
            if len(counts) == 1:
                return str(counts[0])
            return f"{counts[0]} to {counts[-1]}"

        parts = []
        if shown.any():
            counts = lacking.sum(axis=0)[shown].tolist()
            parts.append(
                "{} of the {} bootstrap refits {} no {} at {} of the {} "
                "(their additive hazard h_0(x) + {} {}, so they are not "
                "distributions there): they are left out, and the bound is "
                "from the refits that have one".format(
                    span(counts),
                    len(kept),
                    "has" if max(counts) == 1 else "have",
                    noun,
                    int(shown.sum()),
                    places,
                    bz,
                    why,
                )
            )
        if thin.any():
            few = thin & (2 * have < n_jack)
            parts.append(
                "at {} of the {} the BCa acceleration is from the {} of the "
                "{} jackknife refits that have a {}{}".format(
                    int(thin.sum()),
                    places,
                    span(have[thin].tolist()),
                    n_jack,
                    noun,
                    (
                        f" (fewer than half at {int(few.sum())} of them)"
                        if few.any()
                        else ""
                    ),
                )
            )
        return out, parts

    def _warn_refits_lacking(
        self, what: str, parts: list[str], instead: str
    ) -> None:
        """One warning of the refits left out of a bound
        (:meth:`_bounds_of_defined`), if any, and what to use instead."""
        from surpyval.utils.no_maximum import BootstrapRefitWarning

        if parts:
            warnings.warn(
                BootstrapRefitWarning(
                    "{}: {}. Use {}.".format(what, "; ".join(parts), instead)
                ),
                stacklevel=caller_stacklevel(),
            )

    def _mean_at(self, rows_c: npt.NDArray, params: Any) -> npt.NDArray:
        """The mean life, ``int_0^inf S(t | row) dt`` (less ``int_-inf^0
        F(t | row) dt`` for a baseline on the whole line), at the
        parameters ``params`` for the centred rows ``rows_c``: ``lower +
        m int_0^1 S(lower + m s / (1 - s)) / (1 - s)^2 ds`` by one
        vector-valued adaptive quadrature,
        ``m`` each row's median at ``params`` (so the integrand's scale
        is the row's own); ``S = 1`` below the support's start. A row
        alone, and the rows that quadrature does not suit, are integrated
        one by one, as :meth:`mean` is (:meth:`_mean_to_infinity`). On a
        discrete baseline the sum of ``S`` over the counts."""
        from scipy.integrate import quad_vec

        from ._count_life import count_means, is_discrete

        out = np.full(rows_c.shape[0], np.nan)
        ok = np.all(np.isfinite(rows_c), axis=1)
        if not ok.any():
            return out
        if is_discrete(self.distribution):
            out[ok] = count_means(
                lambda k, row: self.model.sf(k, row, *params), rows_c[ok]
            )
            return out
        r_ok = rows_c[ok]
        lower = float(self.distribution.support[0])
        start = lower if np.isfinite(lower) else 0.0
        if self._mean_alone(r_ok, params, start):
            out[ok] = self._mean_to_infinity(r_ok, params, start)
            return out
        with np.errstate(all="ignore"):
            median = np.asarray(
                self._mean_scale(r_ok, params, start), dtype=float
            )

        # The quadrature is for a survival that is gone at a million
        # typical lives, and for a median past the start. A survival that
        # is still there has an infinite mean if it levels off above 0 (a
        # cured fraction, a hazard that dies away), and a finite one if it
        # is only heavy-tailed (a log-logistic of shape 1.5); a median at
        # the start or before it (a Normal baseline of mean -40, more than
        # half of the units failed at 0) gives no scale (#2040). (A row
        # alone that comes here is integrated on its own from a tail that
        # falls no faster than 1 / t ** 5.)
        gone = 1e-30 if r_ok.shape[0] == 1 else 1e-12
        with np.errstate(all="ignore"):
            far = np.asarray(
                self.model.sf(start + 1e6 * median, r_ok, *params),
                dtype=float,
            )
            H_start = np.asarray(
                self.model.Hf(start, r_ok, *params), dtype=float
            )
        finite = ~(far > gone) & ~(H_start >= np.log(2.0))
        values = np.empty(r_ok.shape[0])
        for i in np.flatnonzero(~finite):
            values[i] = self._mean_to_infinity(r_ok[i : i + 1], params, start)
        if finite.any():
            r_fin, m_fin = r_ok[finite], median[finite]

            def integrand(s: float) -> npt.NDArray:
                if s >= 1.0:
                    return np.zeros(r_fin.shape[0])
                t = start + m_fin * s / (1.0 - s)
                with np.errstate(all="ignore"):
                    S = np.asarray(
                        self.model.sf(t, r_fin, *params), dtype=float
                    )
                return m_fin * S / (1.0 - s) ** 2

            with np.errstate(all="ignore"):
                value, _ = quad_vec(
                    integrand,
                    0.0,
                    1.0,
                    epsabs=0.0,
                    epsrel=1e-10,
                    norm="max",
                    limit=500,
                )
            values[finite] = start + value
            if not np.isfinite(lower):
                # A baseline on the whole line (Normal, Logistic, Gumbel):
                # the mean also takes off int_-inf^0 F(t | row) dt, as
                # mean() does.
                def below(s: float) -> npt.NDArray:
                    if s >= 1.0:
                        return np.zeros(r_fin.shape[0])
                    t = -m_fin * s / (1.0 - s)
                    with np.errstate(all="ignore"):
                        F = 1.0 - np.asarray(
                            self.model.sf(t, r_fin, *params), dtype=float
                        )
                    return m_fin * F / (1.0 - s) ** 2

                # Absolute to 1e-13 of the part above 0: the part below is
                # often 0 to double precision (a Normal far from 0), where
                # a purely relative tolerance cannot be met and the
                # quadrature ran to its limit (21,000 evaluations).
                scale = float(np.max(np.abs(value))) if value.size else 0.0
                with np.errstate(all="ignore"):
                    negative, _ = quad_vec(
                        below,
                        0.0,
                        1.0,
                        epsabs=1e-13 * scale,
                        epsrel=1e-10,
                        norm="max",
                        limit=500,
                    )
                # (an additive hazards model has no sf before 0 at a
                # fixed row: its mean needs a schedule, mean_tvc)
                negative = np.where(np.isfinite(negative), negative, np.nan)
                values[finite] = values[finite] - negative
        out[ok] = values
        return out

    def _mean_alone(
        self, rows_c: npt.NDArray, params: Any, start: float
    ) -> bool:
        """Whether :meth:`_mean_at` integrates ``rows_c`` on its own from
        the first (:meth:`_mean_to_infinity`): one row, as the
        likelihood-ratio search asks for hundreds of times, whose survival
        is defined at ``params``. That asks for ``sf`` at many times a
        call, where the median and the quadrature ask for one: 1 to 3 ms
        for 15 to 190, to the same accuracy (and it holds at a Weibull
        shape of 1000, where the quadrature steps over the time at which
        nearly every unit fails: ``_knots_of_a_fall``). An additive
        hazards model on the whole line has no such survival at a fixed
        row."""
        if rows_c.shape[0] != 1:
            return False
        additive = cast(Any, self)._is_additive()
        if additive and not np.isfinite(float(self.distribution.support[0])):
            return False
        t = start + 2.0 ** np.arange(-60, 61)
        with np.errstate(all="ignore"):
            S = np.asarray(self.model.sf(t, rows_c, *params), dtype=float)
        return not np.isnan(S).any()

    def _mean_to_infinity(
        self, row_c: npt.NDArray, params: Any, start: float
    ) -> float:
        """:meth:`_mean_at` of one centred row ``row_c`` (a 2-D array of
        one row), by the integral to infinity that :meth:`mean` takes
        (:func:`.tvc_path.integrate_to_infinity`): infinite where the
        survival levels off above 0 or falls no faster than ``1 / t``."""
        from .tvc_path import integrate_to_infinity

        model = cast(Any, self)
        scale = model._tvc_time_scale(start, row_c, params)
        rtol = model._tvc_rtol

        def sf(t: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                return np.ravel(self.model.sf(t, row_c, *params))

        above, tail = integrate_to_infinity(
            sf,
            start,
            scale,
            rtol,
            knots=_knots_of_a_fall(sf, start),
            settled=0.0,
        )
        if tail is not None:
            return np.inf
        if np.isfinite(float(self.distribution.support[0])):
            return start + above
        # (an additive hazards model has no sf before 0 at a fixed row)

        def ff(t: npt.NDArray) -> npt.NDArray:
            return 1.0 - sf(-t)

        below, tail = integrate_to_infinity(
            ff, 0.0, scale, rtol, knots=_knots_of_a_fall(ff, 0.0)
        )
        return above - below if tail is None else np.nan

    def _mean_scale(
        self, rows_c: npt.NDArray, params: Any, start: float
    ) -> npt.NDArray:
        """Each row's median above ``start`` at ``params``: the time where
        the cumulative hazard reaches ``log 2``, by bisection on the log
        scale (a typical life, to scale the integral of the mean), until
        no number is left between the two ends of any row."""
        lo = np.full(rows_c.shape[0], -50.0)
        hi = np.full(rows_c.shape[0], 50.0)
        target = np.log(2.0)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.all((mid == lo) | (mid == hi)):
                # Every later step would leave both ends' midpoint here
                break
            H = np.asarray(
                self.model.Hf(start + np.exp(mid), rows_c, *params),
                dtype=float,
            )
            above = H >= target
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        return np.exp(0.5 * (lo + hi))

    @wald_needs_a_maximum
    def mean_cb(
        self,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the mean life :meth:`mean` of a unit with
        covariates ``Z``: an accelerated life model's MTTF at a stress.

        Parameters
        ----------
        Z : array like or DataFrame
            One covariate row, or one row per unit (a bound for each).
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default) is the delta method on the log of the
            mean above the support's start (the mean itself for a baseline
            on the whole line), from its gradient in the parameters
            (central differences of the mean, the integral of
            :meth:`sf`) and their covariance, as the univariate models'
            ``mean_cb``. ``'bootstrap'`` is the percentile interval of the
            mean over the case bootstrap refits of :meth:`cb`, and
            ``'bca'`` the BCa interval of the same refits. ``'lr'``
            is the likelihood-ratio bound: the smallest and largest mean
            over the parameters whose likelihood is within the critical
            value of the best (all the model's free parameters, as
            :meth:`cb` with ``method='lr'``), searched on the log of the
            mean above the support's start; it is slower, and needs the
            data.

            On an additive hazards model, a row whose mean is not defined
            at the estimate (:meth:`mean` is ``nan``: the additive hazard
            turns negative somewhere) has a ``nan`` bound, said in a
            warning; a bootstrap refit with no mean at a row is left out
            of that row's interval and counted in a warning, and past
            half of the refits the bound is refused; a row whose Wald
            bound reaches parameters where the
            mean is not defined (the interval of ``beta'(Z - center)``,
            plus the baseline hazard's least value where that is not 0,
            goes below 0 on the side asked) keeps its bound, said in
            another: its coverage there is not known.
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only).
            Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only).
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance; ``method``
            must be ``"wald"``. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit.

        Returns
        -------
        numpy array
            The bound(s): one row (or value) per row of ``Z``. A mean that
            is infinite because the survival levels off above 0 has
            infinite bounds. One that is infinite for a heavy tail (a
            survival that falls no faster than ``1 / t``: a log-logistic
            life with a shape of at most 1) can be finite over part of the
            parameters the data allow: ``'lr'`` and the bootstraps then
            give the lower bound, and the Wald bounds are infinite, with a
            warning.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AcceleratedLife, Weibull
        >>> from surpyval.life_models import Power
        >>> np.random.seed(1)
        >>> stress = np.repeat([20.0, 30.0, 40.0], 40)
        >>> x = Weibull.random(120, 10, 3) * (100.0 / stress)
        >>> model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
        >>> round(float(model.mean(10.0)), 2)
        73.93
        >>> model.mean_cb(10.0).round(2)
        array([58.15, 94.  ])
        """
        from surpyval.utils.linalg import bound_signs, delta_method_se
        from surpyval.utils.shapes import covariate_rows
        from surpyval.utils.validation import (
            BOUNDS,
            check_alpha_ci,
            check_option,
        )

        from ._bootstrap import bound_method
        from ._inference import check_robust_request

        check_alpha_ci(alpha_ci)
        method = bound_method(self, "mean_cb", method, bca=True)
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        self._check_inference(method)
        check_option("bound", bound, BOUNDS)
        rows = np.asarray(
            covariate_rows(self._prepare_Z(Z), self._n_covariates()),
            dtype=float,
        )
        lower = float(self.distribution.support[0])
        if method == "lr":
            if self._is_additive() and not np.isfinite(lower):
                raise ValueError(
                    "mean_cb has no likelihood-ratio bound for an additive "
                    "hazards model with a baseline on the whole line (its "
                    "mean needs a schedule, mean_tvc): use method='wald' "
                    "or method='bootstrap'."
                )
            from surpyval._likelihood_ratio.check import bound_as_asked
            from surpyval.univariate.parametric._bound_check import (
                function_advice,
            )

            from ._likelihood_ratio import mean_cb_lr

            instead = function_advice(
                self, "mean", None, alpha_ci, bound, rows
            )
            warn_past_tested(alpha_ci, method, lambda: instead)
            asked = rows
            if self._is_additive():
                # (a row with no mean at the estimate has none to bound)
                params, center = self._eval_params(), self.center
                mean = self._additive_mean(rows, params, center)
                asked = np.where(np.isnan(mean)[:, None], np.nan, rows)
            with bound_as_asked(instead=instead):
                out = mean_cb_lr(self, asked, alpha_ci, bound)
            warn_if_left_out(
                self, out, lambda m: m.mean(asked), "the mean", alpha_ci, bound
            )
            if self._is_additive():
                out = self._undefined_mean_bounds(
                    rows, mean, params, center, out, method
                )
        elif method in ("bootstrap", "bca"):
            from ._bootstrap import function_bounds, refits

            fits = refits(self, n_boot, random_state)
            if self._is_additive():
                # Not every refit has a mean at every row, nor the
                # estimate; and on a baseline on the whole line the mean
                # takes off the area under F before 0, which _mean_at
                # does not work out: each refit's mean is mean()'s there,
                # as the Wald bound reads it.
                out = self._additive_mean_bounds(
                    rows, fits, alpha_ci, bound, method
                )
            else:

                def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
                    rows_c = np.asarray(self._centred(rows, center), float)
                    return self._mean_at(rows_c, p)

                out = function_bounds(
                    self,
                    fits,
                    value,
                    None,
                    alpha_ci,
                    bound,
                    method,
                    name="mean_cb",
                )
        else:
            params, center, cov = self._wald_state(robust, cluster, "wald")
            rows_c = np.asarray(self._centred(rows, center), dtype=float)

            additive = self._is_additive()
            whole_line = not np.isfinite(lower) and (
                additive or not np.any(center)
            )

            def mean_at(q: Any) -> npt.NDArray:
                if additive:
                    # On the whole line, centred or not, mean()'s, of the
                    # model at q with its baseline at the fit's centre,
                    # row by row (#1957).
                    return self._additive_mean(rows, q, center)
                if not whole_line:
                    return self._mean_at(rows_c, q)
                # A baseline on the whole line: the mean is mean()'s, with
                # its part before 0 (which an additive hazards model works
                # out along a schedule), at each parameter vector.
                with _ignoring_warnings():
                    model = cast(Any, self).with_params(q)
                    return np.atleast_1d(np.asarray(model.mean(rows), float))

            from surpyval.utils.warnings import (
                ignoring_warnings as _ignoring_warnings,
            )

            mean = mean_at(params)
            with np.errstate(all="ignore"):
                se = np.asarray(
                    delta_method_se(mean_at, params, cov, scale_free=True),
                    dtype=float,
                )
            alpha, signs = bound_signs(alpha_ci, bound)
            from scipy.special import ndtri

            z = ndtri(1.0 - alpha) * signs
            with np.errstate(all="ignore"):
                if np.isfinite(lower):
                    above = mean - lower
                    out = lower + above[:, None] * np.exp(
                        z * (se / above)[:, None]
                    )
                else:
                    out = mean[:, None] + z * se[:, None]
            out = out if bound == "two-sided" else out[:, 0]
            out = np.where(
                np.isinf(mean)[:, None] if out.ndim == 2 else np.isinf(mean),
                np.inf,
                out,
            )
            self._warn_infinite_means(rows_c, mean, params)
            if additive:
                out = self._undefined_mean_bounds(
                    rows, mean, params, center, out
                )
                self._warn_mean_bound_past_support(
                    rows, out, params, center, cov, alpha_ci, bound
                )
        return out[0] if out.shape[0] == 1 else out

    def _warn_infinite_means(
        self, rows_c: npt.NDArray, mean: npt.NDArray, params: npt.NDArray
    ) -> None:
        """Say that the Wald bounds on a ``mean`` that is infinite at the
        estimate ``params`` for a heavy tail (a survival that falls no
        faster than ``1 / t``) are infinite whatever finite means the data
        allow, which the other methods find (#2040). Not where the
        survival levels off above 0: no parameters nearby end that."""
        lower = float(self.distribution.support[0])
        start = lower if np.isfinite(lower) else 0.0
        model = cast(Any, self)

        def falls(i: int) -> bool:
            row = rows_c[i : i + 1]
            scale = model._tvc_time_scale(start, row, params)
            t = start + scale * 2.0 ** np.array([60.0, 64.0])
            with np.errstate(all="ignore"):
                near, far = np.ravel(self.model.sf(t, row, *params))
            return bool(far < (1 - 1e-6) * near)

        infinite = [int(i) for i in np.flatnonzero(np.isinf(mean))]
        heavy = [i for i in infinite if falls(i)]
        if not heavy:
            return
        others = (
            "'bootstrap'" if self._is_additive() else "'lr' or 'bootstrap'"
        )
        instead = "" if model.weighted else f": use method={others}"
        warnings.warn(
            f"The mean at the covariate rows {heavy} is infinite at the "
            "estimate (the survival falls no faster than 1 / t), and both "
            "its Wald bounds are given as infinite. The data may still "
            "allow a finite one, which the delta method cannot "
            f"show{instead}.",
            stacklevel=caller_stacklevel(),
        )

    def _undefined_mean_bounds(
        self,
        rows: npt.NDArray,
        mean: npt.NDArray,
        params: npt.NDArray,
        center: Any,
        out: npt.NDArray,
        method: str = "wald",
    ) -> npt.NDArray:
        """The ``mean_cb`` of an additive hazards model by ``method``,
        ``out``, with a ``nan`` bound at each covariate row whose mean is not
        defined at the estimate ``params`` (:meth:`mean` is ``nan``: the
        additive hazard turns negative somewhere, so the model is no
        distribution there), said in one warning (principle 13), as the
        bootstrap bound does (#1939, #1957). ``mean`` is the mean at the
        rows there (:meth:`_additive_mean`).

        The warning names ``rmst_cb`` only where the hazard is negative
        before 0 alone at every such row: on the whole line, where
        ``h_0(0) + beta'(Z - center) >= 0`` (the Gumbel, Logistic and
        Normal hazards increase, so it stays so after 0). Elsewhere the
        restricted mean meets the negative hazard too (#1972), and the
        warning says to query rows where the model is a distribution or
        to fit the proportional hazards model."""
        known = np.all(np.isfinite(rows), axis=1)
        own = np.isnan(mean) & known
        if not own.any():
            return out
        out = np.array(out, dtype=float)
        out[own] = np.nan
        centred = bool(np.any(center))
        bz = "beta'(Z - center)" if centred else "beta'Z"
        if self._rmst_serves(rows[own], params, center):
            instead = "use " + _WHOLE_LINE_INSTEAD
        else:
            instead = (
                "query rows where it is a distribution, or fit a "
                "proportional hazards model{}, which has no such "
                "limit".format(ph_model_named(self.distribution))
            )
        warnings.warn(
            "mean_cb(method={!r}): the mean is not defined at the "
            "estimate at {} of the {} covariate rows (mean() is nan there: "
            "the additive hazard h_0(x) + {} turns negative somewhere, so "
            "the model is not a distribution at those rows), so the bound "
            "is nan there; {}.".format(
                method, int(own.sum()), rows.shape[0], bz, instead
            ),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
        return out

    def _hazard_floor(self, params: npt.NDArray) -> tuple[str, int, str]:
        """The least value of the baseline hazard ``h_0`` over its
        support, at the estimate ``params``, read from the baseline's
        class: ``("zero", -1, "")`` where it is 0 for every value of the
        parameters (:data:`_ZERO_FLOOR`); ``("param", i, label)`` where
        it is the parameter ``params[i]``: the exponential's rate, a
        gamma's rate where its shape is 1 or less (its hazard falls to
        the rate), and a Gompertz's rate, its hazard at 0, where its shape
        is 0 or more (``rate exp(shape x)`` rises); ``("unknown", -1,
        "")`` for any other baseline.

        A gamma's least hazard jumps at shape 1 (from its rate to 0) and
        a Gompertz's at shape 0 (from its rate to 0, the limit at
        infinity of a falling hazard): the side is read at the estimate
        and the shape's own uncertainty is not carried. That matters only
        where the shape's interval spans that value, and little there:
        just past it the hazard dips below the rate only far out (gamma)
        or only slowly (Gompertz)."""
        kind = _baseline_kind(self.distribution)
        if kind in _ZERO_FLOOR:
            return "zero", -1, ""
        if kind == "Exponential":
            return "param", 0, cast(Any, self).parameter_names[0]
        if kind == "Gamma" and float(params[0]) <= 1.0:
            return "param", 1, "the rate (beta)"
        if kind == "Gamma":
            return "zero", -1, ""
        if kind == "Gompertz" and float(params[0]) >= 0.0:
            return "param", 1, "rate (the hazard at 0)"
        if kind == "Gompertz":
            return "zero", -1, ""
        return "unknown", -1, ""

    def _least_hazard_low(
        self,
        rows: npt.NDArray,
        params: npt.NDArray,
        center: Any,
        cov: npt.NDArray,
        alpha_ci: float,
        bound: str,
        at: int,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """The lower end, at each covariate row, of the Wald interval of an
        additive hazards model's least hazard ``q = inf h_0 + beta'(Z -
        center)`` at the level asked (one-sided for a one-sided
        ``bound``), with its standard error, its gradient in the
        parameters (one row each) and the covariance used, 0 at a
        parameter with none. ``inf h_0`` is the parameter ``at``
        (:meth:`_hazard_floor`), or 0 where ``at`` is negative."""
        from scipy.special import ndtri

        k = int(cast(Any, self).k_dist)
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        cov = np.asarray(cov, dtype=float)
        usable = np.isfinite(np.diag(cov))
        cov_u = np.where(usable[:, None] & usable[None, :], cov, 0.0)
        G = np.zeros((rows.shape[0], params.size))
        G[:, k:] = np.nan_to_num(rows_c)
        if at >= 0:
            G[:, at] = 1.0
        G[:, ~usable] = 0.0
        q_hat = G @ np.nan_to_num(np.asarray(params, dtype=float))
        with np.errstate(all="ignore"):
            se_q = np.sqrt(np.einsum("ri,ij,rj->r", G, cov_u, G))
        two = bound == "two-sided"
        z = ndtri(1.0 - (alpha_ci / 2.0 if two else alpha_ci))
        with np.errstate(invalid="ignore"):
            return q_hat - z * se_q, se_q, G, cov_u

    def _warn_wald_past_support(
        self,
        what: str,
        rows: npt.NDArray,
        out: npt.NDArray,
        params: npt.NDArray,
        center: Any,
        cov: npt.NDArray,
        alpha_ci: float,
        bound: str,
        named: npt.NDArray | None = None,
        compare: str | None = None,
        until: npt.ArrayLike | None = None,
        start: float | None = None,
    ) -> None:
        """Warn, once, of the covariate ``rows`` of an additive hazards
        model at which the Wald bounds ``out`` of ``what`` (``cb``,
        ``quantile_cb``, ``rmst_cb``, ``cs_cb``, ``rmst`` or
        ``rmst_diff``) can reach parameters at which the
        model is not a distribution: those where the lower end of the
        least hazard's own interval is below 0 (:meth:`_least_hazard_low`,
        the check of ``mean_cb``, whichever side is asked). Where the
        baseline's least hazard is not known it is taken as 0, which it is
        never below, so that is said as "may be". ``out`` has a bound a
        row, or several at the only row. The count is of the distinct
        rows (a query of one row at many times is one row), without those
        whose bounds are all ``nan``, or that the call has already warned
        of as no distribution at the estimate: the rows of the points
        ``named``. An end below 0 by no more than the rounding of
        ``beta'(Z - center)`` (the covariate means of a centred fit) is
        not negative. ``compare`` is what to compare with what, for a
        method that takes no ``method=``.

        ``until`` is the last time each value of ``out`` depends on the
        hazard at (one a value; the least value over all times stands in
        for it where it is not given, or not finite), and ``start`` the
        first, the support's by default: a hazard that is above 0 between
        them has nothing to say of the bound (:func:`least_between`).
        Where the hazard is negative there at the estimate itself, the
        warning says so."""
        if not self._is_additive():
            return
        from scipy.special import ndtri

        from .additive_hazards._path_support import least_between

        floor, at, _ = self._hazard_floor(params)
        n = rows.shape[0]
        low, _, _, cov_u = self._least_hazard_low(
            rows, params, center, cov, alpha_ci, bound, at
        )
        # (the rounding of beta'(Z - center), and of its standard error)
        size = np.array(params, dtype=float)
        size = np.abs(size) + 10.0 * np.sqrt(np.abs(np.diag(cov_u)))
        rows_c = np.asarray(self._centred(rows, center), dtype=float)
        slack = self._covariate_rounding(rows_c, size, center)
        known = ~np.isnan(np.asarray(out, dtype=float).reshape(n, -1))
        if what in ("cb", "quantile_cb") and np.all(np.isfinite(cov)):
            asked = until if what == "cb" else None
            self._warn_no_standard_error(what, out, asked, named)
        with np.errstate(invalid="ignore"):
            reach = (low < -slack) & known.any(axis=1)
        own = np.zeros(n, dtype=bool)
        if until is not None and reach.any():
            last = np.asarray(until, dtype=float).reshape(n, -1)
            given = known.reshape(n, last.shape[1], -1).any(axis=2)
            last = np.max(np.where(given, last, -np.inf), axis=1)
            z = float(ndtri(1.0 - alpha_ci / (1 + (bound == "two-sided"))))
            between, at_estimate = least_between(
                self, rows, last, start, params, center, cov, z
            )
            reach &= between < 0
            own = reach & (at_estimate < 0)
        distinct, which = unique_rows(rows)
        hit = np.zeros(distinct.shape[0], dtype=bool)
        hit[which[reach]] = True
        if named is not None:
            hit[which[np.asarray(named).reshape(n, -1).any(axis=1)]] = False
        itself = np.zeros(hit.size, dtype=bool)
        itself[which[own]] = True
        k = int((itself & hit).sum())
        if not hit.any():
            return
        warnings.warn(
            "{}: at {} of the {} covariate rows the bound can "
            "reach parameters at which the failure rate h_0(x) + {} {} "
            "negative at some times, where the model is not a distribution{}. "
            "Treat the bound there as approximate, and compare {} where this "
            "fit offers it.".format(
                what if compare else f"{what}(method='wald')",
                int(hit.sum()),
                distinct.shape[0],
                "beta'(Z - center)" if np.any(center) else "beta'Z",
                "may be" if floor == "unknown" else "is",
                (
                    f" (at {k} of them it is negative at the estimate itself)"
                    if k
                    else ""
                ),
                compare or "it with method='bootstrap'",
            ),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _warn_no_standard_error(
        self,
        what: str,
        out: npt.NDArray,
        at: npt.ArrayLike | None,
        named: npt.NDArray | None,
    ) -> None:
        """Warn of the points at which a Wald bound ``out`` of an additive
        hazards model is ``nan`` though its covariance is known: a quantile
        whose estimate is infinite, the hazard being negative before every
        failure. Those ``named`` were told of already, and at a time ``at``
        that is missing or infinite there is nothing to tell."""
        many = np.shape(out)[0]
        lost = np.isnan(np.asarray(out, dtype=float).reshape(many, -1))
        lost = lost.any(axis=1)
        if at is not None:
            lost &= np.broadcast_to(np.isfinite(np.ravel(at)), many)
        if named is not None:
            lost &= ~np.broadcast_to(np.ravel(named), many)
        if lost.any():
            warnings.warn(
                f"{what}(method='wald'): the bound is nan at "
                f"{int(lost.sum())} of the {lost.size} points asked, where "
                "the estimate has no finite value or no standard error: the "
                "failure rate h_0(x) + beta'Z is negative there or beside "
                "the fit, where the model is not a distribution. Ask at "
                "covariates inside the data, or fit a proportional hazards "
                f"model{ph_model_named(self.distribution)}.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )

    def _warn_mean_bound_past_support(
        self,
        rows: npt.NDArray,
        out: npt.NDArray,
        params: npt.NDArray,
        center: Any,
        cov: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> None:
        """Warn, once, of the rows of an additive hazards model's Wald
        ``mean_cb``, ``out``, whose bound reaches parameters where the mean
        is not defined (#1973, the maintainer, 21 Dec 2026).

        The mean exists only while ``q = inf h_0 + beta'(Z - center)``
        is not negative (the hazard ``h_0 + beta'(Z - center)`` must not
        turn negative; ``inf h_0`` is 0, or the parameter
        :meth:`_hazard_floor` names; on a baseline where it is not known,
        one warning says the check was not run). At each row whose bound
        is finite,
        the Wald interval of ``q``, at the level and side asked, is
        checked against 0. A side of the mean's bound depends on the side
        of ``q`` its delta-method point moves to: the point is ``theta +-
        z C grad(m) / se(m)``, which moves ``q`` by the sign of
        ``cov(q, m) = grad(q)' C grad(m)``, the derivative of the mean
        along ``C grad(q)``, worked out by one forward difference that
        raises ``q``. Two-sided, either side may: the lower side of the
        interval of ``q`` is checked. One-sided, only the side of the
        mean's bound that moves ``q`` down: ``'upper'`` where ``cov(q, m)
        < 0``, ``'lower'`` where it is positive (where the sign cannot be
        worked out, the row is checked)."""
        floor, at, label = self._hazard_floor(params)
        values = np.asarray(out, dtype=float).reshape(rows.shape[0], -1)
        finite = np.all(np.isfinite(values), axis=1)
        if not finite.any():
            return
        bz = "beta'(Z - center)" if np.any(center) else "beta'Z"
        if floor == "unknown":
            warnings.warn(
                "mean_cb(method='wald'): at {} of the {} covariate rows, "
                "whether the bound reaches parameters where the mean is not "
                "defined (where the additive hazard h_0(x) + {} turns "
                "negative) was not checked: the least value of the {} "
                "baseline's hazard is not known here. Where it does, the "
                "bound extends the mean's linear approximation past where "
                "the mean exists and its coverage is not known: treat it as "
                "approximate{}.".format(
                    int(finite.sum()),
                    rows.shape[0],
                    bz,
                    self.distribution.name,
                    (
                        ", or fit a proportional hazards model"
                        + ph_model_named(self.distribution)
                    ),
                ),
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        q_low, se_q, G, cov_u = self._least_hazard_low(
            rows, params, center, cov, alpha_ci, bound, at
        )
        two = bound == "two-sided"
        with np.errstate(invalid="ignore"):
            reach = finite & (q_low < 0)
        if reach.any():
            # A hazard below 0 only where no life is left (a Weibull's with
            # a shape below 1 dies away far out) leaves the mean as it is
            from scipy.special import ndtri

            from .additive_hazards._path_support import least_between

            with ignoring_warnings():
                last = np.asarray(cast(Any, self).qf(_NO_LIFE_LEFT, rows))
            z = float(ndtri(1.0 - alpha_ci / (2 if two else 1)))
            between, _ = least_between(
                self, rows, last.reshape(-1), None, params, center, cov, z
            )
            reach &= between < 0
        if not two:
            for i in np.flatnonzero(reach):
                v = cov_u @ G[i]
                step = 1e-4 / se_q[i]

                def mean_of(theta: npt.NDArray) -> float:
                    got = self._additive_mean(rows[i : i + 1], theta, center)
                    return float(got[0])

                with np.errstate(all="ignore"):
                    slope = mean_of(params + step * v) - mean_of(params)
                if np.isfinite(slope) and slope != 0:
                    # 'upper' moves q down where cov(q, m) < 0
                    reach[i] = (slope < 0) == (bound == "upper")
        count = int(reach.sum())
        if not count:
            return
        q = bz if floor == "zero" else f"{label} + {bz}"
        warnings.warn(
            "mean_cb(method='wald'): at {} of the {} covariate rows the bound "
            "reaches parameters where the mean is not defined (the {} of {} "
            "at this level goes below 0, where the additive hazard h_0(x) + "
            "{} turns negative); there it extends the mean's linear "
            "approximation past where the mean exists, and its coverage is "
            "not known: treat it as approximate, or fit a proportional "
            "hazards model{}.".format(
                count,
                rows.shape[0],
                "interval" if two else "one-sided interval",
                q,
                bz,
                ph_model_named(self.distribution),
            ),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    @wald_needs_a_maximum
    def rmst_diff(
        self,
        tau: float | None,
        Z_a: Any,
        Z_b: Any,
        alpha_ci: float = 0.05,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> dict:
        r"""
        Compare the restricted mean survival time of units with
        covariates ``Z_a`` and ``Z_b``: :func:`surpyval.rmst_diff` for two
        covariate rows of one model.

        The two RMSTs come from the same parameters, so they are not
        independent: the standard error of the difference is the delta
        method's on the difference itself,
        :math:`\sqrt{g^\top \Sigma g}` with :math:`g` the gradient of
        :math:`\mu(\tau \mid Z_a) - \mu(\tau \mid Z_b)`.

        On an additive hazards model the difference and its inference are
        ``nan``, with a warning, where either row has no restricted mean
        (:meth:`rmst`); elsewhere the interval warns as :meth:`rmst_cb`'s
        Wald bound does, of either row.

        Parameters
        ----------
        tau : scalar or None
            The common horizon; ``None`` takes the largest observed time.
        Z_a : array like or DataFrame
            The first covariate row.
        Z_b : array like or DataFrame
            The second covariate row.
        alpha_ci : float, optional
            Significance level for the interval and test (default 0.05).
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance. Default
            ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit.

        Returns
        -------
        dict
            ``{"difference", "se", "lower", "upper", "p_value", "ratio",
            "rmst_a", "rmst_b", "tau"}``, as :func:`surpyval.rmst_diff`:
            ``difference`` is ``rmst_a - rmst_b``, ``lower`` and ``upper``
            are ``difference +- z se`` and ``p_value`` is the two-sided
            z-test of ``difference == 0``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> res = model.rmst_diff(8.0, [0], [1])
        >>> print(round(res["difference"], 4), round(res["se"], 4))
        1.3943 0.3375
        """
        from scipy.stats import norm

        from surpyval.utils.linalg import delta_method_se
        from surpyval.utils.validation import check_alpha_ci

        check_alpha_ci(alpha_ci)
        if tau is not None and np.size(tau) != 1:
            raise ValueError("rmst_diff takes one tau.")
        self._check_inference()
        self._refuse_weighted_method("wald")
        t, rows_a = self._rmst_pairs(tau, Z_a, "rmst_diff")
        _, rows_b = self._rmst_pairs(t[0], Z_b, "rmst_diff")
        if rows_a.shape[0] != 1 or rows_b.shape[0] != 1:
            raise ValueError(
                "rmst_diff compares one covariate row with another: pass "
                "one row as Z_a and one as Z_b."
            )
        undefined = self._rmst_checked(
            "rmst_diff", np.repeat(t, 2), np.concatenate([rows_a, rows_b])
        )
        params, center, cov = self._wald_state(robust, cluster, "wald")
        ra = np.asarray(self._centred(rows_a, center), dtype=float)
        rb = np.asarray(self._centred(rows_b, center), dtype=float)

        def diff_of(p: npt.NDArray) -> npt.NDArray:
            return self._rmst_at(t, ra, p) - self._rmst_at(t, rb, p)

        mu_a = float(self._rmst_at(t, ra, params)[0])
        mu_b = float(self._rmst_at(t, rb, params)[0])
        mu_a = float("nan") if undefined[0] else mu_a
        mu_b = float("nan") if undefined[1] else mu_b
        diff = mu_a - mu_b
        with np.errstate(all="ignore"):
            se = float(
                np.ravel(
                    delta_method_se(diff_of, params, cov, scale_free=True)
                )[0]
            )
        se = float("nan") if undefined.any() else se
        z_crit = norm.ppf(1 - alpha_ci / 2)
        lower, upper = float(diff - z_crit * se), float(diff + z_crit * se)
        # (the one interval is each row's)
        self._warn_wald_past_support(
            "rmst_diff",
            np.concatenate([rows_a, rows_b]).astype(float),
            np.array([[lower, upper], [lower, upper]]),
            params,
            center,
            cov,
            alpha_ci,
            "two-sided",
            undefined,
            compare="each row's own with rmst_cb(method='bootstrap')",
            until=np.full(2, float(t[0])),
            start=0.0,
        )
        p_value = (
            float(2.0 * norm.sf(abs(diff) / se)) if se > 0 else float("nan")
        )
        return {
            "difference": float(diff),
            "se": se,
            "lower": lower,
            "upper": upper,
            "p_value": p_value,
            "ratio": float(mu_a / mu_b) if mu_b != 0 else float("nan"),
            "rmst_a": mu_a,
            "rmst_b": mu_b,
            "tau": float(t[0]),
        }


def conditional_on(Hd: npt.NDArray, on: str, bound: str) -> npt.NDArray:
    """Bounds on the cumulative hazard over the window, ``Hd`` (``[lower,
    upper]`` on its last axis for a two-sided bound), carried to ``on``:
    ``sf`` is ``exp(-Hd)`` with its ends swapped (it falls as ``Hd``
    rises), ``ff`` is ``1 - exp(-Hd)``; each kept in ``[0, 1]`` (an
    additive hazards model's ``Hd`` can be negative)."""
    with np.errstate(over="ignore", invalid="ignore"):
        if on == "Hf":
            return Hd
        if on == "ff":
            return np.clip(-np.expm1(-Hd), 0.0, 1.0)
        out = np.clip(np.exp(-Hd), 0.0, 1.0)
    if bound == "two-sided":
        return out[..., ::-1]
    return out


class ConditionalBoundsMixin:
    """``cs_cb(x, given, Z)``: bounds on the conditional survival (and the
    chance of failing in the window) of a parametric regression model,
    from the cumulative hazard over the window,
    ``H(given + x | Z) - H(given | Z)``: the delta method on its log
    (on itself for an additive hazards model, whose hazard can be
    negative), the likelihood-ratio extreme over the region, or the
    case bootstrap (its percentile or BCa interval).

    The host provides what ``RestrictedMeanMixin`` lists, and
    ``_is_additive``.
    """

    other_peaks: Any

    model: Any
    distribution: Any
    _prepare_Z: Callable[..., Any]
    _n_covariates: Callable[..., int]
    _centred: Callable[..., Any]
    _wald_state: Callable[..., Any]
    _check_inference: Callable[..., None]
    _refuse_weighted_method: Callable[..., None]
    _is_additive: Callable[..., bool]

    def _window_pairs(
        self, x: Any, given: Any, Z: Any
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, tuple]:
        """The windows ``(x, given)`` flattened and paired with the
        covariate rows (one row each), and the shape of the query."""
        from surpyval.utils.shapes import check_paired_rows, covariate_rows

        xs, gs = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(given, dtype=float)
        )
        shape = xs.shape
        xs, gs = xs.reshape(-1), gs.reshape(-1)
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        check_paired_rows(xs.size, rows.shape[0], grid=False)
        n = max(xs.size, rows.shape[0])
        if xs.size == 1 and n > 1:
            shape = (n,)
        xs = np.broadcast_to(xs, (n,)).copy()
        gs = np.broadcast_to(gs, (n,)).copy()
        rows = np.ascontiguousarray(
            np.broadcast_to(np.asarray(rows, float), (n, rows.shape[1]))
        )
        return xs, gs, rows, shape

    def _window_H(
        self,
        xs: npt.NDArray,
        gs: npt.NDArray,
        rows_c: npt.NDArray,
        params: Any,
    ) -> npt.NDArray:
        """``H(given + x | row) - H(given | row)`` at ``params``, for
        centred covariate rows; 0 where the window ends before the
        support starts."""
        lower = float(self.distribution.support[0])
        with np.errstate(all="ignore"):
            end = np.asarray(
                self.model.Hf(np.maximum(xs + gs, lower), rows_c, *params),
                dtype=float,
            )
            start = np.asarray(
                self.model.Hf(np.maximum(gs, lower), rows_c, *params),
                dtype=float,
            )
        return np.where(np.isinf(start), np.nan, end - start)

    @wald_needs_a_maximum
    def cs_cb(
        self,
        x: npt.ArrayLike,
        given: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        on: str = "sf",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the conditional survival :meth:`cs`, or on
        the chance of failing in the next window: for a unit with
        covariates ``Z`` that has survived to ``given``, the chance it
        survives (``on="sf"``) or fails (``on="ff"``) within a further
        ``x``.

        In words: a motor with covariates ``Z`` that has run 12,000 h
        has survived the risk it met so far; what is left is the risk it
        meets between 12,000 h and 12,000 h plus the window. That risk is
        the cumulative hazard over the window,

        .. math::
            \Delta H = H(given + x \mid Z) - H(given \mid Z), \qquad
            R(x \mid given, Z) = e^{-\Delta H}, \qquad
            F(x \mid given, Z) = 1 - e^{-\Delta H},

        and the bounds are bounds on :math:`\Delta H`, carried through
        those maps.

        Parameters
        ----------
        x : array like or scalar
            The window lengths.
        given : array like or scalar
            The ages already survived, broadcast against ``x``.
        Z : array like or DataFrame
            The covariates, paired with the windows as :meth:`cs` pairs
            them (one row per window, or one row for all).
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        on : {'sf', 'ff', 'Hf'}, optional
            ``'sf'`` (the default) bounds the conditional survival,
            ``'ff'`` the conditional failure probability ``1 - cs``,
            ``'Hf'`` the cumulative hazard over the window.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default) is the delta method on
            :math:`\log \Delta H` (on :math:`\Delta H` itself for an
            additive hazards model), from its gradient in the parameters
            and their covariance, as :meth:`cb`'s on the log of the
            cumulative hazard. On an additive hazards model it warns as
            :meth:`cb` does, of the rows where it can reach a negative
            failure rate. ``'lr'`` is the likelihood-ratio bound, the
            extreme of :math:`\Delta H` over the parameters' likelihood
            region, as :meth:`cb` with ``method='lr'``; it is slower and
            needs the data. ``'bootstrap'`` is the percentile interval
            over the case bootstrap refits of :meth:`cb`, and ``'bca'``
            the BCa interval of the same refits.
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only).
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only).
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance; ``method``
            must be ``"wald"``. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit.

        Returns
        -------
        numpy array
            The bound(s), shaped as the broadcast of ``x`` and ``given``
            (one per row of ``Z`` for a single window). Where nothing can
            happen in the window (it is empty, or ends before the support
            starts) the bound is the value itself; where the unit cannot
            have survived to ``given`` it is ``nan``, as :meth:`cs` is.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)

        The chance that a unit with ``Z = 1``, aged 8, fails in the next
        unit of time, and its 95% bounds:

        >>> round(1 - float(model.cs(1.0, 8.0, [1])), 4)
        0.3157
        >>> model.cs_cb(1.0, 8.0, [1], on="ff").round(4)
        array([0.2372, 0.4122])
        """
        from surpyval.utils.linalg import bound_signs, delta_method_se
        from surpyval.utils.validation import (
            BOUNDS,
            check_alpha_ci,
            check_option,
        )

        from ._bootstrap import bound_method
        from ._inference import check_robust_request

        check_alpha_ci(alpha_ci)
        method = bound_method(self, "cs_cb", method, bca=True)
        check_option("on", on, ("sf", "ff", "Hf"))
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        self._check_inference(method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        xs, gs, rows, shape = self._window_pairs(x, given, Z)
        if np.any(xs < 0):
            raise ValueError(
                "cs_cb: a window x must be at or above 0 (the time after "
                f"given); got {xs[xs < 0].tolist()}."
            )
        additive = self._is_additive()
        # sf falls as the hazard rises: its one-sided bound is the
        # hazard's other side
        side = bound
        if on == "sf" and bound != "two-sided":
            side = "upper" if bound == "lower" else "lower"
        if method == "lr":
            from surpyval._likelihood_ratio.check import bound_as_asked

            from ._likelihood_ratio import window_cb_lr

            with bound_as_asked(bound):
                Hd = window_cb_lr(self, xs, gs, rows, alpha_ci, side)
        elif method in ("bootstrap", "bca"):
            from ._bootstrap import function_bounds, refits

            fits = refits(self, n_boot, random_state)

            def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
                rows_c = np.asarray(self._centred(rows, center), float)
                H = self._window_H(xs, gs, rows_c, p)
                # An additive refit's hazard can be negative at the row,
                # where it is no distribution: as in every other bound, no
                # more survive the window than enter it.
                return np.maximum(H, 0.0) if additive else H

            out = function_bounds(
                self, fits, value, on, alpha_ci, bound, method
            )
            return out.reshape(shape + out.shape[1:])
        else:
            from scipy.special import ndtri

            params, center, cov = self._wald_state(robust, cluster, "wald")
            rows_c = np.asarray(self._centred(rows, center), dtype=float)
            H_hat = self._window_H(xs, gs, rows_c, params)
            alpha, signs = bound_signs(alpha_ci, side)
            k = ndtri(1.0 - alpha) * signs
            with np.errstate(all="ignore"):
                se = np.asarray(
                    delta_method_se(
                        lambda q: self._window_H(xs, gs, rows_c, q),
                        params,
                        cov,
                        scale_free=True,
                    ),
                    dtype=float,
                )
                if additive:
                    Hd = H_hat[:, None] + k * se[:, None]
                else:
                    Hd = H_hat[:, None] * np.exp(k * (se / H_hat)[:, None])
            # Nothing can happen in the window: the value is its own bound
            Hd = np.where((H_hat == 0)[:, None], 0.0, Hd)
            Hd = np.where(np.isnan(H_hat)[:, None], np.nan, Hd)
            if bound != "two-sided":
                Hd = Hd[:, 0]
            cast(Any, self)._warn_wald_past_support(
                "cs_cb",
                np.asarray(rows, dtype=float),
                Hd,
                params,
                center,
                cov,
                alpha_ci,
                bound,
                # (over a window of 0 the bound is exact)
                until=np.where(xs > 0, xs + gs, -np.inf),
            )
        out = conditional_on(Hd, on, bound)
        if method == "lr" and self.other_peaks:

            def of(m: Any) -> npt.NDArray:
                rows_c = np.asarray(m._centred(rows), float)
                H = m._window_H(xs, gs, rows_c, m._eval_params())
                return conditional_on(H, on, "upper")

            what = f"{on} over the window"
            warn_if_left_out(self, out, of, what, alpha_ci, bound)
        return out.reshape(shape + out.shape[1:])
