r"""
Continuously varying covariate paths for time-varying-covariate
*evaluation* (#172), and their steps for *fitting*.

A :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
describes a covariate that is constant between change-points, and along it
each family's cumulative hazard is an exact sum over the segments. A
:class:`CovariatePath` describes a covariate that changes *continuously*:
a ramp, a ramp-hold-step test profile, a thermal cycle, or a densely
sampled measured path. Along it the cumulative hazard is an integral,

.. math::
    H(t) = \int_0^t h\bigl(u \mid Z(u)\bigr)\, du ,

which ``sf_tvc`` / ``Hf_tvc`` evaluate by adaptive Gauss-Kronrod
quadrature (for accelerated failure time, the accelerated age
:math:`\psi(t) = \int_0^t \phi(Z(u))\,du` is integrated instead, and the
baseline evaluated once at it). Cox needs no quadrature: its baseline is
a step function, so only the covariate at the baseline's jump times
matters.

The quadrature integrates, on each panel, only the *difference* between
the hazard along the path and the hazard with the covariate frozen at the
panel's midpoint, and adds the exact frozen-covariate increment
``Hf(b, z) - Hf(a, z)``. On a flat stretch the difference is exactly
zero, so a flat path gives the step schedule's sum: the two are one
method.

``cb_tvc`` bounds the survival along a path by the delta method, on the
quadrature mesh adapted at the fitted parameters and then held fixed, and
``mean_tvc`` integrates it to infinity (:func:`integrate_to_infinity`), the
outer nodes being more query times of the same pass (#172 phase 2).

The path is an *external* covariate, known in advance (a planned load, a
test profile, ambient conditions): the survival along it is a probability
only when the path does not depend on the item's own failure process.

A model is *fitted* to steps (``fit_tvc``). An item record whose
time-varying covariates are a ``CovariatePath`` is fitted on the path cut
into steps, :meth:`CovariatePath.to_steps`: midpoint values, whose error
in the cumulative hazard falls with the square of the step, halved until
the fit stops moving (``surpyval.utils.surpyval_data``). Measured
covariates are fitted as the steps they were read at, with ``fit_tvc``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["CovariatePath"]


# Gauss-Kronrod 7/15 on [-1, 1]: the Kronrod nodes and weights, and the
# weights of the embedded 7-point Gauss rule on the same nodes (zero on the
# Kronrod-only nodes), from QUADPACK's qk15.
_XGK = np.array(
    [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144845693013,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.0,
    ]
)
_WGK = np.array(
    [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714,
    ]
)
_WG = np.array(
    [
        0.129484966168869693270611432679082,
        0.279705391489276667901467771423780,
        0.381830050505118944950369775488975,
        0.417959183673469387755102040816327,
    ]
)
_NODES = np.concatenate([-_XGK[:-1], _XGK[::-1]])
_W_KRONROD = np.concatenate([_WGK[:-1], _WGK[::-1]])
# The Gauss nodes are the odd-indexed Kronrod nodes (and 0).
_W_GAUSS = np.zeros(15)
_W_GAUSS[[1, 3, 5]] = _WG[:3]
_W_GAUSS[[13, 11, 9]] = _WG[:3]
_W_GAUSS[7] = _WG[3]


def _end_weights() -> npt.NDArray:
    """The weights ``(2, 15)`` on the values at the 15 nodes of the
    polynomial through them, at the panel's two ends, -1 and 1."""
    apart = _NODES[:, None] - _NODES[None, :]
    np.fill_diagonal(apart, 1.0)
    out = np.empty((2, _NODES.size))
    for row, end in enumerate((-1.0, 1.0)):
        to_end = np.tile(end - _NODES, (_NODES.size, 1))
        np.fill_diagonal(to_end, 1.0)
        out[row] = np.prod(to_end / apart, axis=1)
    return out


_W_ENDS = _end_weights()

#: A path whose knots and query times need more panels than this raises a
#: ``ValueError`` (it repeats too often for the horizon asked); refinement
#: stops before passing it, and warns.
_PANEL_CAP = 10**6
#: Rounds of bisection before the accuracy target is declared missed.
#: Each halves the panels near an undeclared jump, so 50 rounds close in
#: on one to rounding error.
_MAX_ROUNDS = 50
#: The geometric panels reach ``2^{-k}`` times the first edge (or the
#: model's time scale) towards 0, for hazards singular there (a Weibull
#: shape below 1, say); see :func:`path_mesh`.
_GRADING = 40
#: The rounding floor: a panel whose error estimate is below this many
#: machine epsilons of its integral of ``|h|`` cannot be improved.
_ROUNDING = 50 * np.finfo(float).eps
#: An additive hazard can come to 0 as its covariate does, where all that is
#: left of it is the rounding of what the covariate is computed from, which
#: no panel is small enough for (#2256). An error no larger, over the panel,
#: than this share of the model's own hazard is taken for that rounding once
#: this many halvings have not got rid of it.
_ROUNDING_SHARE = 1e-10
_ROUNDING_HALVINGS = 4


def _as_rows(values: Any, name: str) -> npt.NDArray:
    """``values`` as a finite ``(m, p)`` float array, or a ValueError
    naming the argument."""
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be numeric: {exc}") from exc
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(
            "'{}' must be one value per time, shape (m,) or (m, p); got "
            "shape {}".format(name, arr.shape)
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            "'{}' has a missing or infinite value; the covariate path of "
            "one unit must be complete".format(name)
        )
    return arr


def _as_period(period: float | None) -> float | None:
    if period is None:
        return None
    try:
        value = float(period)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'period' must be a positive number, got {period!r}"
        ) from exc
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"'period' must be a positive number, got {period!r}")
    return value


#: The most times whose values a path keeps for its check (:class:`_Read`),
#: and the most it notes from the calls between two checks.
_KEPT_TIMES = 50_000
_NOTED_TIMES = 10_000
#: At how many times of each a check asks the function again.
_ASKED_AGAIN = 16


class _Read:
    """What has been read of a path's function, so that the check for a
    brief change (:func:`finely_cut`) asks it only for the times it has not
    given: those the call itself read (:meth:`note`), and those of the
    checks before. A call's own answer never comes from here."""

    def __init__(self, evaluate: Callable) -> None:
        self._evaluate = evaluate
        self._known: tuple[npt.NDArray, npt.NDArray] | None = None
        self._noted: list[tuple[npt.NDArray, npt.NDArray]] = []
        self._room = _NOTED_TIMES
        #: Whether a check reads values kept from one before it
        self.older = False

    def note(self, u: npt.NDArray, values: npt.NDArray) -> None:
        """Keep the ``values`` just read at ``u``, while there is room."""
        if 0 < u.size <= self._room:
            self._room -= u.size
            # (copies: the function may write to its arrays again)
            self._noted.append((u.copy(), values.copy()))

    def settle(self) -> None:
        """Take in what was noted, for a check. The function is asked again
        at a few of the times kept and noted: one that gives another value
        now has changed (a variable it uses, say), and all is dropped."""
        noted, self._noted, self._room = self._noted, [], _NOTED_TIMES
        sets = [] if self._known is None else [self._known]
        if noted:
            # (in the order read, the oldest first)
            u, v = zip(*noted)
            sets.append((np.concatenate(u), np.concatenate(v)))
        self.older = self._known is not None
        if not sets:
            return
        few = [
            np.unique(np.linspace(0, t.size - 1, _ASKED_AGAIN).astype(int))
            for t, _ in sets
        ]
        t = np.concatenate([t[k] for (t, _), k in zip(sets, few)])
        was = np.concatenate([v[k] for (_, v), k in zip(sets, few)])
        now = self._evaluate(t, True)
        # (a vectorised function may round a value by where it stands)
        if np.max(np.abs(now - was)) > 1e-12 * np.max(np.abs(was)):
            self.forget()
        elif noted:
            t, at = np.unique(sets[-1][0], return_index=True)
            self._add(t, sets[-1][1][at])

    def forget(self) -> None:
        """Drop all that is kept."""
        self._known, self.older = None, False

    def _add(self, t: npt.NDArray, values: npt.NDArray) -> tuple:
        known = self._known
        if known is not None:
            t, at = np.unique(np.concatenate([known[0], t]), return_index=True)
            values = np.concatenate([known[1], values])[at]
        self._known = (t, values) if t.size <= _KEPT_TIMES else None
        return t, values

    def __call__(self, u: npt.NDArray, left: bool) -> npt.NDArray:
        """The function at ``u``, asked only for the times not known."""
        known = self._known
        if known is None:
            new = np.unique(u)
            t, values = self._add(new, self._evaluate(new, left))
        else:
            t, values = known
            at = np.searchsorted(t, u)
            unread = t[np.minimum(at, t.size - 1)] != u
            if not unread.any():
                return values[at]
            new = np.unique(u[unread])
            t, values = self._add(new, self._evaluate(new, left))
        return values[np.searchsorted(t, u)]


class CovariatePath:
    r"""
    A continuously varying covariate path ``Z(t)``: for evaluating a model
    along it, ``model.sf_tvc(x, path)`` and ``model.Hf_tvc(x, path)``, and,
    as the ``time_varying_covariates`` of item records, for fitting one on
    it.

    Build one with a class method rather than the raw constructor:

    * :meth:`from_points` -- straight lines between ``(time, value)``
      points, a repeated time being a jump (ramps, ramp-hold-step test
      profiles, sampled measurements);
    * :meth:`from_callable` -- a vectorised function of time (a thermal
      cycle, a fitted trend).

    Either can repeat with a ``period``. Calling the path, ``path(t)``,
    returns its values, one row per time, shape ``(n, p)``; at a jump the
    value *at* the jump time is the one before it (the left value), as for
    a covariate recorded in ``(start, stop]`` rows.

    Where :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
    describes a piecewise-constant path, whose survival is an exact sum
    over the segments, a ``CovariatePath`` is integrated by adaptive
    quadrature to a relative accuracy of about ``1e-10`` on the cumulative
    hazard (exactly, with no quadrature, for Cox). The path is measured from
    time ``0``, so for a prediction it must start at or before ``0``
    (:attr:`start`), and on a baseline defined below 0 at or before every
    time the answer depends on, to ``-inf`` for proportional hazards and
    odds, where it is integrated below 0 too (#957); after its last time
    the last value applies. Survival given an age (``given=``) under
    proportional hazards or odds, additive hazards or Cox depends on the
    path from that age on only, so it need only start by then (#962).

    The path must be *external* -- known in advance and not driven by the
    unit's own failure process (a planned load, a test profile, ambient
    conditions) -- for the survival along it to be a probability. A model
    is fitted to steps (``fit_tvc``): items whose
    ``time_varying_covariates`` are a ``CovariatePath`` are fitted on the
    path cut into steps (:meth:`to_steps`), halved until no estimate moves
    by more than 1% of its standard error; the model's ``path_steps`` says
    what that took.

    Examples
    --------
    A stress ramped from 0 to 1 over 50 hours, then stepped down to 0.6:

    >>> import numpy as np
    >>> from surpyval import CovariatePath
    >>> ramp = CovariatePath.from_points([0, 50, 50], [0.0, 1.0, 0.6])
    >>> ramp
    CovariatePath(points, 2 knot(s), p=1)
    >>> ramp([25, 50, 80]).ravel()
    array([0.5, 1. , 0.6])

    The survival of a fitted proportional hazards model along the ramp
    lies between those at the two ends of the stress range:

    >>> from surpyval import WeibullPH
    >>> rng = np.random.default_rng(0)
    >>> Z = rng.uniform(0, 1, (200, 1))
    >>> x = 100 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
    >>> model = WeibullPH.fit(x, Z)
    >>> model.sf_tvc([40, 80], ramp).round(4)
    array([0.771 , 0.3106])
    >>> model.sf(np.array([40, 80]), [0.0]).round(4)
    array([0.885, 0.613])
    >>> model.sf(np.array([40, 80]), [1.0]).round(4)
    array([0.622 , 0.1493])
    """

    def __init__(
        self,
        evaluate: Callable[[npt.NDArray, bool], npt.NDArray],
        p: int,
        knots: npt.NDArray,
        period: float | None,
        kind: str,
    ) -> None:
        # Private: build a path with from_points or from_callable.
        self._evaluate = evaluate
        self._p = int(p)
        self._knots = np.asarray(knots, dtype=float)
        self.period = period
        self._kind = kind
        # Whether a call along it looks for a brief change it missed
        # (``without_check``), and what it has read of the function, for
        # that check not to read it again
        self._checked = kind == "callable"
        self._read = _Read(evaluate) if self._checked else None
        # Where the path starts: the first point of a path through points
        # (it gives no value before it); a function, or a pattern that
        # repeats, has a value at every time.
        self._start = (
            float(self._knots[0])
            if kind == "points" and period is None
            else -np.inf
        )

    @property
    def start(self) -> float:
        """The time the path starts: its first point (for
        :meth:`from_points` without a period), else ``-inf``, as a
        function of time, or a pattern that repeats, has a value at every
        time. It gives no value before it."""
        return self._start

    @property
    def p(self) -> int:
        """Number of covariates (columns of the path's values)."""
        return self._p

    # -- constructors -------------------------------------------------------

    @classmethod
    def from_points(
        cls,
        times: npt.ArrayLike,
        values: npt.ArrayLike,
        period: float | None = None,
    ) -> CovariatePath:
        """
        A piecewise-linear path through ``(time, value)`` points.

        Between two points the covariate changes linearly; a time given
        twice is a jump from the first value to the second. Before the
        first point the path has no value (it starts there, :attr:`start`),
        and after the last point the last value applies. With ``period``
        the pattern repeats: the path at ``t`` is the pattern at
        ``t mod period``, so ``times`` must start at ``0`` and lie in
        ``[0, period]`` (a sawtooth or a thermal cycle).

        Parameters
        ----------
        times : array_like, shape (m,)
            The times of the points, non-decreasing; a time may appear at
            most twice (the two sides of a jump).
        values : array_like, shape (m,) or (m, p)
            The covariate row at each point.
        period : float, optional
            The repetition period, if the pattern repeats.

        Examples
        --------
        A load ramped up over 10 hours, held, then dropped at 30:

        >>> from surpyval import CovariatePath
        >>> path = CovariatePath.from_points([0, 10, 30, 30],
        ...                                  [0.0, 2.0, 2.0, 0.5])
        >>> path([5, 20, 30, 40]).ravel()
        array([1. , 2. , 2. , 0.5])

        A sawtooth, rising from 0 to 1 every 24 hours:

        >>> saw = CovariatePath.from_points([0, 24], [0.0, 1.0], period=24)
        >>> saw([6, 30, 54]).ravel()
        array([0.25, 0.25, 0.25])
        """
        t = np.atleast_1d(np.asarray(times, dtype=float))
        if t.ndim != 1:
            raise ValueError(
                f"'times' must be one-dimensional; got shape {t.shape}"
            )
        if t.size == 0:
            raise ValueError("'times' must hold at least one point")
        if not np.isfinite(t).all():
            raise ValueError(
                "'times' has a missing or infinite value; the covariate "
                "path of one unit must be complete"
            )
        v = _as_rows(values, "values")
        if v.shape[0] != t.shape[0]:
            raise ValueError(
                "'times' and 'values' must have the same length ({} vs "
                "{})".format(t.shape[0], v.shape[0])
            )
        step = np.diff(t)
        if np.any(step < 0):
            raise ValueError("'times' must be non-decreasing")
        if np.any((step[1:] == 0) & (step[:-1] == 0)):
            raise ValueError(
                "a time appears more than twice in 'times'; give a jump as "
                "the same time twice, once with the value before it and "
                "once with the value after"
            )
        period = _as_period(period)
        if period is not None and (t[0] != 0 or t[-1] > period):
            raise ValueError(
                "with a period, 'times' describe one repetition: they must "
                "start at 0 and lie in [0, period] = [0, {:g}]".format(period)
            )
        m = t.shape[0]

        def evaluate(u: npt.NDArray, left: bool) -> npt.NDArray:
            # Linear interpolation that returns the left (or right) value
            # at a jump: searchsorted on the chosen side finds the two
            # points around u, which are the two sides of the jump when u
            # is one.
            j = np.searchsorted(t, u, side="left" if left else "right")
            lo = np.clip(j - 1, 0, m - 1)
            hi = np.clip(j, 0, m - 1)
            tl, th = t[lo], t[hi]
            width = th - tl
            with np.errstate(invalid="ignore", divide="ignore"):
                w = np.where(
                    width > 0, (u - tl) / np.where(width > 0, width, 1.0), 0.0
                )
            w = np.clip(w, 0.0, 1.0)[:, None]
            vl, vh = v[lo], v[hi]
            # Exactly the point's value at a point, and exactly the flat
            # value on a flat stretch.
            return np.where(w == 1.0, vh, vl + w * (vh - vl))

        return cls(evaluate, v.shape[1], np.unique(t), period, "points")

    @classmethod
    def from_callable(
        cls,
        func: Callable[[npt.NDArray], Any],
        p: int = 1,
        breakpoints: npt.ArrayLike | None = None,
        period: float | None = None,
    ) -> CovariatePath:
        """
        A path given by a vectorised function of time.

        ``func`` takes a one-dimensional array of ``n`` times and returns
        the covariate at each, shape ``(n,)`` (for one covariate) or
        ``(n, p)``; a scalar is taken as constant. Its values must be
        finite. List the times of its kinks and jumps in ``breakpoints``:
        the quadrature's panels then line up with them, and only then is a
        path made of flat stretches integrated exactly (to rounding).
        A jump or kink that is not listed is looked for: a jump is reached
        to about ``1e-10`` of the cumulative hazard and a kink to a few
        ``1e-9``. A brief change, one that comes and goes between a few of
        the times sampled (a short pulse on an otherwise flat path), can be
        missed whole. Each call along the path looks for one, listed
        breakpoints or not: it computes the cumulative hazard at the last
        time asked again, at several thousand times spread evenly, and warns
        where that differs. (The path keeps the values ``func`` gave there,
        so that a further call to the same time, or along a path that
        repeats, does not ask for them again: where ``func`` itself
        changes, build a new path.) One briefer than about 1/2,500 of the
        time to there (of the period, for a path that repeats, and for a
        mean of the time by which 95% have failed) can still be missed with
        no warning, as can one that changes the answer by less than a
        millionth. With ``period`` the path at ``t`` is
        ``func(t mod period)``, so ``func`` need only describe one period,
        and ``breakpoints`` lie in ``[0, period]``.

        Parameters
        ----------
        func : callable
            ``func(t) -> values`` for an array ``t``.
        p : int, optional
            Number of covariates. Default 1.
        breakpoints : array_like, optional
            Times at which ``func`` has a kink or a jump. List all you
            know: the others are looked for, which takes longer.
        period : float, optional
            The repetition period, if the path repeats.

        Examples
        --------
        A daily thermal cycle between 0 and 1:

        >>> import numpy as np
        >>> from surpyval import CovariatePath
        >>> cycle = CovariatePath.from_callable(
        ...     lambda t: 0.5 - 0.5 * np.cos(2 * np.pi * t / 24), period=24)
        >>> cycle([0, 12, 36]).ravel().round(6)
        array([0., 1., 1.])

        A stress that climbs until 100 hours and is then held:

        >>> climb = CovariatePath.from_callable(
        ...     lambda t: np.sqrt(np.minimum(t, 100.0)) / 10,
        ...     breakpoints=[100.0])
        >>> climb([25, 100, 400]).ravel()
        array([0.5, 1. , 1. ])
        """
        if not callable(func):
            raise ValueError(
                "'func' must be a callable taking an array of times; got "
                "{!r}".format(type(func).__name__)
            )
        if isinstance(p, bool) or not isinstance(p, (int, np.integer)):
            raise ValueError(f"'p' must be a positive integer, got {p!r}")
        if p < 1:
            raise ValueError(f"'p' must be a positive integer, got {p!r}")
        p = int(p)
        period = _as_period(period)
        if breakpoints is None:
            knots = np.empty(0)
        else:
            knots = np.atleast_1d(np.asarray(breakpoints, dtype=float))
            if knots.ndim != 1 or not np.isfinite(knots).all():
                raise ValueError(
                    "'breakpoints' must be a one-dimensional list of finite "
                    "times"
                )
            if period is not None and (
                np.any(knots < 0) or np.any(knots > period)
            ):
                raise ValueError(
                    "with a period, 'breakpoints' lie within one period, in "
                    "[0, period] = [0, {:g}]".format(period)
                )
            knots = np.unique(knots)

        def evaluate(u: npt.NDArray, left: bool) -> npt.NDArray:
            with np.errstate(all="ignore"):
                out = np.asarray(func(u), dtype=float)
            n = u.shape[0]
            if out.ndim == 0:
                out = np.full((n, p), float(out))
            elif out.shape == (n,) and p == 1:
                out = out.reshape(n, 1)
            elif out.shape != (n, p):
                raise ValueError(
                    "'func' must return one value per time, shape ({n},) "
                    "or ({n}, {p}) for {n} times and p={p}; it returned "
                    "shape {shape}".format(n=n, p=p, shape=out.shape)
                )
            bad = ~np.isfinite(out).all(axis=1)
            if bad.any():
                raise ValueError(
                    "'func' returned a missing or infinite value at t = "
                    "{:g}; the covariate path must be finite wherever it "
                    "is evaluated".format(float(u[np.argmax(bad)]))
                )
            return out

        return cls(evaluate, p, knots, period, "callable")

    # -- evaluation ---------------------------------------------------------

    def _values(self, t: npt.ArrayLike, left: bool = True) -> npt.NDArray:
        """The path at the times ``t``, ``(n, p)``: the value before a jump
        at the jump time (``left``), or the value after it."""
        u = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
        if self.period is not None:
            r = np.mod(u, self.period)
            if left:
                # The end of one repetition, not the start of the next,
                # for the value before a jump at a multiple of the period.
                r = np.where(r == 0, self.period, r)
            u = r
        out = self._evaluate(u, left)
        if self._read is not None and self.period is None:
            # (the check of a path that repeats reads it on a grid)
            self._read.note(u, out)
        return out

    def __call__(self, t: npt.ArrayLike) -> npt.NDArray:
        """
        The covariate at the times ``t``: one row per time, shape
        ``(n, p)``. A missing (``NaN``) time gives a row of ``NaN``.

        Examples
        --------
        >>> from surpyval import CovariatePath
        >>> CovariatePath.from_points([0, 10], [[0.0, 1.0], [1.0, 3.0]])([5])
        array([[0.5, 2. ]])
        """
        u = np.atleast_1d(np.asarray(t, dtype=float)).ravel()
        out = np.full((u.shape[0], self.p), np.nan)
        known = ~np.isnan(u)
        if np.any(u[known] < self._start):
            raise ValueError(
                "The path starts at {:g}: it has no value before it (asked "
                "at {:g}).".format(self._start, float(np.min(u[known])))
            )
        if known.any():
            out[known] = self._values(u[known])
        return out

    @property
    def _unmarked(self) -> bool:
        """Whether the path is a function of time: its kinks and jumps, or
        those not among its breakpoints, are then for the quadrature to
        find (:func:`hidden_error`, #1918)."""
        return self._kind == "callable"

    def _n_breakpoints(self, t_max: float) -> int:
        """How many breakpoints :meth:`breakpoints` would return up to
        ``t_max``, without building them."""
        if self.period is None:
            return int(np.sum((self._knots > 0) & (self._knots < t_max)))
        per_period = np.unique(
            np.mod(np.concatenate([[0.0], self._knots]), self.period)
        ).size
        return math.ceil(t_max / self.period) * per_period

    def breakpoints(self, t_max: float) -> npt.NDArray:
        """
        The path's knots (for :meth:`from_points`) or declared breakpoints
        (for :meth:`from_callable`) in ``(0, t_max)``, repeated every period
        for a periodic path, with the period boundaries.

        Examples
        --------
        >>> from surpyval import CovariatePath
        >>> path = CovariatePath.from_points([0, 5], [0.0, 1.0], period=8)
        >>> path.breakpoints(20)
        array([ 5.,  8., 13., 16.])
        """
        t_max = float(t_max)
        if self.period is None:
            k = self._knots
        else:
            pattern = np.unique(np.concatenate([[0.0], self._knots]))
            starts = self.period * np.arange(
                math.ceil(t_max / self.period) + 1
            )
            k = np.add.outer(starts, pattern).ravel()
        return np.unique(k[(k > 0) & (k < t_max)])

    def to_steps(
        self, t_max: float, steps: int = 8, start: float | None = None
    ) -> Any:
        """
        The path up to ``t_max`` as a step schedule, for fitting a model
        on it: a model is fitted to steps (``fit_tvc``), so a continuous
        path is cut into steps fine enough that the fit no longer depends
        on them.

        Each stretch of the path between two of its breakpoints (the
        points of :meth:`from_points`, the declared ``breakpoints`` of
        :meth:`from_callable`, the ends of each period) is cut into
        ``steps`` steps of equal width, each holding the path's value at
        its midpoint. A stretch on which the path takes one value (at
        every midpoint, and near both ends) is one step, and neighbouring
        steps of one value are merged, so a path that is flat, or made of
        steps, comes back as exactly those steps whatever ``steps`` is.
        For a straight ramp the midpoint value is the step's average, and
        in general the error of a model's cumulative hazard along the
        steps falls with the square of their width.

        Parameters
        ----------
        t_max : float
            The age to step the path up to. The last step's value holds
            beyond it.
        steps : int, optional
            The steps in each stretch between breakpoints. Default 8.
        start : float, optional
            The age the schedule starts at. Default the path's own
            :attr:`start`, or 0 for a path with a value at every time (a
            function, a repeating pattern).

        Returns
        -------
        StepSchedule
            The steps, starting at ``start``.

        Examples
        --------
        A ramp from 0 to 1 over 10 hours, then held, as four steps and
        the hold:

        >>> from surpyval import CovariatePath
        >>> ramp = CovariatePath.from_points([0, 10], [0.0, 1.0])
        >>> stepped = ramp.to_steps(25, steps=4)
        >>> stepped.edges
        array([ 0. ,  2.5,  5. ,  7.5, 10. ,  inf])
        >>> stepped.Z.ravel()
        array([0.125, 0.375, 0.625, 0.875, 1.   ])
        """
        from .tvc_schedule import StepSchedule

        if (
            isinstance(steps, bool)
            or not isinstance(steps, (int, np.integer))
            or steps < 1
        ):
            raise ValueError(
                f"'steps' is the number of steps in each stretch of the "
                f"path, a whole number of 1 or more; got {steps!r}."
            )
        own = self.start
        if start is None:
            start = own if np.isfinite(own) else 0.0
        try:
            start, t_max = float(start), float(t_max)
        except (TypeError, ValueError):
            start = t_max = np.nan
        if not (np.isfinite(start) and np.isfinite(t_max)):
            raise ValueError(
                "'t_max' and 'start' are finite ages (a continuous path "
                "is stepped over a finite stretch)."
            )
        if start < own:
            raise ValueError(
                f"The path starts at {own:g}, after 'start' = {start:g}: "
                "it has no value there."
            )
        if t_max <= start:
            raise ValueError(
                f"'t_max' ({t_max:g}) must be after the schedule's start "
                f"({start:g})."
            )
        edges = self._edges_between(start, t_max)
        times: list = []
        values: list = []
        inner = (np.arange(steps) + 0.5) / steps
        probe = np.concatenate([[1e-6], inner, [1.0 - 1e-6]])
        for a, b in zip(edges[:-1], edges[1:]):
            width = b - a
            sampled = self._values(a + width * probe)
            if np.all(sampled == sampled[0]):
                times.append(np.array([a]))
                values.append(sampled[:1])
            else:
                times.append(a + width * np.arange(steps) / steps)
                values.append(sampled[1:-1])
        # the value after the last breakpoint holds from t_max on
        at = np.concatenate(times)
        Z = np.concatenate(values)
        keep = np.ones(at.size, dtype=bool)
        keep[1:] = np.any(Z[1:] != Z[:-1], axis=1)
        return StepSchedule.from_changepoints(at[keep], Z[keep])

    def _edges_between(self, start: float, t_max: float) -> npt.NDArray:
        """``start``, the path's breakpoints (repeated every period) in
        ``(start, t_max)``, and ``t_max``."""
        if self.period is None:
            k = self._knots
        else:
            pattern = np.unique(np.concatenate([[0.0], self._knots]))
            first = math.floor(start / self.period)
            last = math.ceil(t_max / self.period)
            if (last - first + 1) * pattern.size > _PANEL_CAP:
                raise ValueError(
                    "stepping this CovariatePath from {:g} to {:g} crosses "
                    "{:,} periods of {:g}, more stretches than the limit "
                    "of {:,}: describe a path that repeats this often by "
                    "its average over a period.".format(
                        start, t_max, last - first, self.period, _PANEL_CAP
                    )
                )
            offsets = self.period * np.arange(first, last + 1)
            k = np.add.outer(offsets, pattern).ravel()
        inside = k[(k > start) & (k < t_max)]
        return np.unique(np.concatenate([[start], inside, [t_max]]))

    def __repr__(self) -> str:
        count = "{} {}(s)".format(
            self._knots.size,
            "knot" if self._kind == "points" else "breakpoint",
        )
        period = f", period={self.period:g}" if self.period is not None else ""
        return "CovariatePath({}, {}, p={}{})".format(
            self._kind, count, self.p, period
        )


# -- the quadrature engine ---------------------------------------------------
#
# Families supply ``panel_terms(a, b)``: for panels [a_i, b_i] it returns the
# exact frozen-covariate increment on each, the correction integrand at the
# 15 Kronrod nodes of each, the |integrand| there (for the rounding floor)
# and an optional per-panel flag; along a path whose kinks and jumps are not
# known, also a fifth array, each panel's :func:`hidden_error`. The engine
# knows nothing about families.


def inside_ends(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """A time just inside each end of the panels ``[a, b]``, ``(m, 2)``: a
    few ulps in, so that a jump at the end itself (the end of a period)
    is not read from its other side."""
    ulps = 16 * np.finfo(float).eps * np.maximum(np.abs(a), np.abs(b))
    nudge = np.minimum(ulps, 0.25 * (1.0 + _NODES[0]) * (b - a))
    return np.column_stack([a + nudge, b - nudge])


def hidden_error(
    a: npt.NDArray, b: npt.NDArray, g: npt.NDArray, ends: npt.NDArray
) -> npt.NDArray:
    """
    The error on each panel ``[a, b]`` that its 15 nodes cannot show
    (#1918): a jump or a kink between the outermost node and the panel's
    end changes no value at a node, so the Kronrod and Gauss sums agree
    however large it is. (One jump between any other two nodes always
    sets them apart.) ``g`` holds the integrand at the nodes and ``ends``
    its values just inside the two ends (:func:`inside_ends`); the
    polynomial through the nodes, carried on to the end, is what the
    quadrature took the integrand to be there, and its distance from the
    value at the end, over the length between the node and the end, is the
    error. For an integrand smooth on the panel it is rounding.
    """
    outer = g[:, [0, -1]]
    with np.errstate(invalid="ignore", over="ignore"):
        carried = np.column_stack(
            [outer[:, k] + (g - outer[:, [k]]) @ _W_ENDS[k] for k in range(2)]
        )
        gap = 0.5 * (b - a) * (1.0 + _NODES[0])
        out = gap * np.abs(ends - carried).sum(axis=1)
    # An integrand infinite at an end (a hazard singular at 0) or that
    # overflows says nothing about the path.
    return np.where(np.isfinite(out), out, 0.0)


def searched_panels(
    func: Callable[[npt.NDArray], npt.NDArray],
) -> Callable[[npt.NDArray, npt.NDArray], tuple]:
    """The ``panel_terms`` (:func:`integrate_panels`) of the integral of a
    vectorised ``func`` whose kinks and jumps are to be looked for
    (:func:`hidden_error`)."""

    def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
        m = a.shape[0]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        nodes = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
        found = func(np.concatenate([nodes, inside_ends(a, b).ravel()]))
        g, ends = found[: nodes.size].reshape(m, -1), found[nodes.size :]
        hidden = hidden_error(a, b, g, ends.reshape(m, 2))
        return np.zeros(m), g, np.abs(g), np.zeros(m, dtype=bool), hidden

    return terms


def _evaluate_panels(
    panel_terms: Callable, a: npt.NDArray, b: npt.NDArray
) -> tuple[npt.NDArray, ...]:
    exact, g, scale, flag, *hidden = panel_terms(a, b)
    half = 0.5 * (b - a)
    with np.errstate(invalid="ignore", over="ignore"):
        kronrod = half * (g @ _W_KRONROD)
        gauss = half * (g @ _W_GAUSS)
        err = np.abs(kronrod - gauss)
        if hidden:
            err = np.maximum(err, hidden[0])
        noise = _ROUNDING * half * (scale @ _W_KRONROD)
        value = exact + kronrod
    # A hazard that overflows on a panel (one growing exponentially along
    # the path, far out) makes its integral +inf exactly; the correction,
    # inf - inf, would say nan.
    over = np.isposinf(exact) | np.isposinf(scale).any(axis=1)
    if over.any():
        value = np.where(over, np.inf, value)
        err = np.where(over, 0.0, err)
        noise = np.where(over, 0.0, noise)
    return value, err, noise, flag


def path_mesh(
    path: CovariatePath,
    points: npt.NDArray,
    scale: float | None = None,
) -> npt.NDArray:
    """
    The starting panel edges for integrating ``path`` up to the largest of
    the positive ``points``: 0, the path's breakpoints below it, the points
    themselves (query times, and the conditioning age), and geometric edges
    a factor of 2 apart from ``2^-_GRADING`` times the smaller of the first
    edge and the model's time ``scale`` up to the largest point.

    The geometric edges put panels at every scale between: the hazard
    along a path can sit near the model's time scale however far out the
    query is (a covariate that shuts it off), where one panel from there
    to a query at 1e21 would never sample it. Graded towards 0 they also
    resolve hazards singular there (a Weibull shape below 1, say).
    """
    t_max = float(np.max(points))
    # Counted before they are built: a periodic path's breakpoints up to a
    # far time can be more than memory holds (#1627).
    n_known = path._n_breakpoints(t_max) + points.size
    _check_panel_count(path, t_max, n_known)
    edges = np.unique(np.concatenate([[0.0], path.breakpoints(t_max), points]))
    low = edges[1]
    if scale is not None and np.isfinite(scale) and 0 < scale < low:
        low = scale
    # In logs: a query time near the smallest float would overflow t / low
    n_geometric = int(np.ceil(np.log2(t_max) - np.log2(low))) + _GRADING
    _check_panel_count(path, t_max, n_known + n_geometric)
    geometric = low * 2.0 ** (np.arange(n_geometric) - _GRADING)
    return np.unique(np.concatenate([edges, geometric[geometric < t_max]]))


def _check_panel_count(path: CovariatePath, t_max: float, count: int) -> None:
    """Refuse a path that needs more than ``_PANEL_CAP`` panels to
    ``t_max``."""
    if count > _PANEL_CAP:
        raise ValueError(
            "evaluating this CovariatePath up to t = {:g} needs about {:,} "
            "quadrature panels, more than the limit of {:,}{}. Ask for "
            "fewer or earlier times, or describe a path that changes this "
            "often by its average over a period.".format(
                t_max,
                count,
                _PANEL_CAP,
                (
                    f" (the path repeats every {path.period:g})"
                    if path.period is not None
                    else ""
                ),
            )
        )


def _missed(
    value: npt.NDArray,
    err: npt.NDArray,
    noise: npt.NDArray,
    rtol: float,
) -> npt.NDArray:
    """Per panel end: whether the error estimate accumulated from 0
    exceeds ``rtol`` of the integral of ``|h|`` from 0 (and the rounding
    floor accumulated with it)."""
    with np.errstate(invalid="ignore", over="ignore"):
        allowed = np.maximum(rtol * np.cumsum(np.abs(value)), np.cumsum(noise))
        return np.cumsum(err) > allowed


def integrate_panels(
    panel_terms: Callable,
    edges: npt.NDArray,
    rtol: float,
    max_rounds: int | None = None,
    cap: int | None = None,
    rounding: float = 0.0,
) -> dict[str, Any]:
    """
    Integrate over the panels between ``edges``, refining until the error
    estimate accumulated from 0 is within ``rtol`` of the integral at every
    panel end.

    Each round bisects every panel whose error estimate ``|K15 - G7|``
    exceeds ``rtol`` times the larger of its own increment and its share of
    the cumulative integral (and the rounding floor), among the panels
    before the last panel end where the accumulated target is missed; if
    none does, every panel there above the rounding floor. The share is
    ``cumulative * width / end``, so the panels graded towards 0 get
    their proportion. Refinement stops after ``max_rounds`` rounds
    (default ``_MAX_ROUNDS``) or before it would pass ``cap`` panels
    (default ``_PANEL_CAP``); ``limit`` then says which, for the warning.

    ``rounding`` is an error in the integrand that can be its own rounding:
    a panel whose error estimate is no larger, over its width, is halved
    ``_ROUNDING_HALVINGS`` times more at the most, and what is left then
    counts as its rounding floor. Without it an integrand that falls to the
    rounding of what it is computed from is halved to the limit (#2256).

    Returns the final ``edges`` and, per panel, the integral ``value``, the
    error estimate ``err``, the rounding floor ``noise`` and the ``flag``
    from ``panel_terms``.
    """
    rounds = _MAX_ROUNDS if max_rounds is None else max_rounds
    cap = _PANEL_CAP if cap is None else cap
    a, b = edges[:-1], edges[1:]
    value, err, noise, flag = _evaluate_panels(panel_terms, a, b)
    limit = "rounds"
    tries = np.zeros(a.size, dtype=int)
    for _ in range(rounds):
        missed = _missed(value, err, noise, rtol)
        if not missed.any():
            break
        # The panels up to the last end that misses the target.
        before = np.arange(a.size) <= np.flatnonzero(missed)[-1]
        with np.errstate(invalid="ignore", over="ignore"):
            share = np.cumsum(np.abs(value)) * (b - a) / b
            allowed = rtol * np.maximum(np.abs(value), share)
            bad = before & (err > np.maximum(allowed, noise))
            if not bad.any():
                bad = before & (err > noise)
        if not bad.any():
            break
        if a.size + int(bad.sum()) > cap:
            limit = "panels"
            break
        mid = 0.5 * (a[bad] + b[bad])
        new_a = np.concatenate([a[bad], mid])
        new_b = np.concatenate([mid, b[bad]])
        n_value, n_err, n_noise, n_flag = _evaluate_panels(
            panel_terms, new_a, new_b
        )
        small = n_err <= rounding * (new_b - new_a)
        n_tries = np.where(small, np.tile(tries[bad], 2) + 1, 0)
        done = small & (n_tries >= _ROUNDING_HALVINGS)
        n_noise = np.where(done, np.maximum(n_noise, n_err), n_noise)
        keep = ~bad
        order = np.argsort(np.concatenate([a[keep], new_a]), kind="stable")
        a = np.concatenate([a[keep], new_a])[order]
        b = np.concatenate([b[keep], new_b])[order]
        value = np.concatenate([value[keep], n_value])[order]
        err = np.concatenate([err[keep], n_err])[order]
        noise = np.concatenate([noise[keep], n_noise])[order]
        flag = np.concatenate([flag[keep], n_flag])[order]
        tries = np.concatenate([tries[keep], n_tries])[order]
    return {
        "edges": np.concatenate([a, b[-1:]]),
        "value": value,
        "err": err,
        "noise": noise,
        "flag": flag,
        "limit": limit,
    }


def sum_between(
    edges: npt.NDArray,
    per_panel: npt.NDArray,
    origin: float,
    x: npt.NDArray,
    signed: bool = True,
) -> npt.NDArray:
    """
    ``sum`` of ``per_panel`` over the panels between ``origin`` and each
    ``x`` (both must be edges), accumulated outward from ``origin`` so that
    nothing is subtracted: negative (when ``signed``) for ``x < origin``.
    """
    per_panel = np.asarray(per_panel, dtype=float)
    io = int(np.searchsorted(edges, origin))
    ix = np.searchsorted(edges, x)
    forward = np.concatenate([[0.0], np.cumsum(per_panel[io:])])
    backward = np.concatenate([[0.0], np.cumsum(per_panel[:io][::-1])])
    after = ix >= io
    out = np.where(
        after,
        forward[np.clip(ix - io, 0, forward.size - 1)],
        backward[np.clip(io - ix, 0, backward.size - 1)],
    )
    if signed:
        out = np.where(after, out, -out)
    return out


def missed_target(
    res: dict[str, Any],
    origin: float,
    reach: npt.NDArray,
    rtol: float,
    missing: npt.NDArray,
) -> tuple[int, int, float, str] | None:
    """
    ``(missed, total, worst, limit)``: how many of the (non-missing) query
    times, whose values sum the panels from ``origin`` to ``reach``, have
    an error estimate above ``rtol`` of the integral of ``|h|`` from 0
    (and the rounding floor), of how many, the worst estimated relative
    error, and which refinement limit was reached; ``None`` when none
    missed.
    """
    edges = res["edges"]
    est = sum_between(edges, res["err"], origin, reach, signed=False)
    floor = sum_between(edges, res["noise"], origin, reach, signed=False)
    size = sum_between(
        edges, np.abs(res["value"]), 0.0, np.maximum(reach, origin), False
    )
    with np.errstate(invalid="ignore", over="ignore"):
        missed = (est > np.maximum(rtol * size, floor)) & ~missing
    if not missed.any():
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = est[missed] / size[missed]
    worst = float(np.nanmax(rel)) if np.isfinite(rel).any() else np.inf
    return int(missed.sum()), int((~missing).sum()), worst, res["limit"]


def warn_missed_target(
    missed: int,
    total: int,
    worst: float,
    limit: str,
    rtol: float,
) -> None:
    """One warning for the query times whose quadrature missed ``rtol``."""
    import warnings

    from surpyval.utils.warnings import caller_stacklevel

    advice = (
        "If the path has kinks or jumps, pass their times as "
        "CovariatePath.from_callable(..., breakpoints=[...]) or build it "
        "with CovariatePath.from_points; a path that oscillates without "
        "limit cannot be integrated to the target."
    )
    if limit == "rounds":
        stopped = f"{_MAX_ROUNDS} rounds of refinement"
    elif limit == "panels":
        stopped = f"reaching the limit of {_PANEL_CAP:,} panels"
    else:
        # The part from -inf (``_tvc_tail_by_periods``)
        stopped = (
            "summing as many periods before 0 as the limit of "
            f"{_PANEL_CAP // 4:,} panels allows"
        )
        advice = (
            "Give the path a longer period, or ask at a later time, where "
            "the part from -inf is a smaller share of the cumulative hazard."
        )
    warnings.warn(
        "The quadrature along the CovariatePath missed its {:.0e} "
        "relative accuracy target on the cumulative hazard at {} of the "
        "{} query time(s) (worst estimated relative error {:.2g}) after "
        "{}. The values are returned as computed. {}".format(
            rtol, missed, total, worst, stopped, advice
        ),
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def mirrored(path: CovariatePath) -> CovariatePath:
    """
    ``path`` reflected about 0, for its breakpoints only: those of the
    reflection in ``(0, t)`` are the path's in ``(-t, 0)``, negated, so
    that :func:`path_mesh` lays the panels of an integral below 0 (in
    ``s = -u``) on them (#957). It is not evaluated: the panel terms of an
    integral below 0 evaluate the path itself on ``[-b, -a]``.
    """
    knots = -np.asarray(path._knots, dtype=float)
    if path.period is not None:
        knots = np.mod(knots, path.period)
    return CovariatePath(
        lambda u, left: np.empty((np.size(u), path.p)),
        path.p,
        np.sort(knots),
        path.period,
        "callable",
    )


#: The equal panels :func:`finely_cut` starts from, over the time asked
#: or over each period. The widest gap between the nodes of a panel is a
#: tenth of it, so a change longer than 1/2,460 of the time is read.
_CHECK_CUTS = 256
#: The most periods the check for a brief change goes over.
_CHECK_PERIODS = 8
#: The relative difference in the cumulative hazard it reports: well above
#: what the quadrature leaves at a kink or a jump that is not listed (a few
#: 1e-9).
_CHECK_RTOL = 1e-6


def finely_cut(
    path: CovariatePath, start: float, end: float, near: float = 0.0
) -> CovariatePath:
    """``path``, a function of time, with ``_CHECK_CUTS`` equal panels from
    ``start`` to ``end`` (or over each period), and as many to ``near`` where
    that is after ``start``, to begin the quadrature from:
    a brief change that the nodes of its usual, wider panels all miss is
    read on these. The function is asked only for the times it has not been
    read at (:class:`_Read`)."""
    if path.period is None:
        cuts = np.linspace(start, end, _CHECK_CUTS + 1)
        if start < near < end:
            more = np.linspace(start, near, _CHECK_CUTS + 1)
            cuts = np.union1d(cuts, more)
    else:
        cuts = np.linspace(0.0, path.period, _CHECK_CUTS + 1)
    knots = np.union1d(path._knots, cuts[1:-1])
    read = path._read
    assert read is not None
    read.settle()
    evaluate: Callable[[npt.NDArray, bool], npt.NDArray] = read
    if path.period is not None:
        evaluate = _on_one_grid(read, np.union1d(cuts, knots), path.period)
    return _unchecked(evaluate, path, knots)


def _unchecked(
    evaluate: Callable[[npt.NDArray, bool], npt.NDArray],
    path: CovariatePath,
    knots: npt.NDArray,
) -> CovariatePath:
    """``path`` with ``knots`` for its own, read by ``evaluate``, and no
    check of its own."""
    out = CovariatePath(evaluate, path.p, knots, path.period, path._kind)
    out._checked, out._read = False, None
    return out


def as_cut(path: CovariatePath, cut: CovariatePath) -> CovariatePath:
    """``path`` with its own breakpoints only, read as ``cut``
    (:func:`finely_cut`) reads it."""
    return _unchecked(cut._evaluate, path, path._knots)


def _on_one_grid(
    read: Callable[[npt.NDArray, bool], npt.NDArray],
    cuts: npt.NDArray,
    period: float,
) -> Callable[[npt.NDArray, bool], npt.NDArray]:
    """``read`` at times in ``[0, period]`` each moved to the next of a fine
    grid (1e-12 of the period) laid out from the nearest of ``cuts``, away
    from it: the same time in two periods agrees to rounding only, and is
    then read once. A time on one side of a cut stays there."""
    middle = 0.5 * (cuts[1:] + cuts[:-1])
    grid = period * 2.0**-40

    def evaluate(r: npt.NDArray, left: bool) -> npt.NDArray:
        cut = cuts[np.searchsorted(middle, r)]
        off = r - cut
        at = cut + np.sign(off) * np.ceil(np.abs(off) / grid) * grid
        return read(np.clip(at, 0.0, period), left)

    return evaluate


def without_check(path: Any) -> Any:
    """``path`` (a step schedule as it is), for a search or a simulation
    that evaluates it many times, with no look for a brief change at each."""
    if not isinstance(path, CovariatePath):
        return path
    out = copy.copy(path)
    out._checked, out._read = False, None
    return out


def warn_brief_change(what: str, found: float, read: float) -> None:
    """One warning for a brief change of the path that a call missed:
    ``what`` is ``found`` as computed, and ``read`` with the change."""
    import warnings

    from surpyval.utils.warnings import caller_stacklevel

    warnings.warn(
        "The covariate path seems to jump, or to change briefly, between the "
        "times it was read at, and this answer missed that change: {} is "
        "{:.6g} as this call computed it, and {:.6g} with the path read at "
        "more times. The answer is returned as computed. List the times at "
        "which the path jumps, in "
        "CovariatePath.from_callable(..., breakpoints=[...]), and the change "
        "is counted.".format(what, found, read),
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def step_path(schedule: Any) -> CovariatePath:
    """
    The :class:`CovariatePath` of a
    :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`: the
    same piecewise-constant path, each change-point a jump (the time given
    twice), and a cyclic schedule a periodic path. Along it the quadrature
    is exact on every flat piece, so it gives the schedule's step sum to
    rounding; ``mean_tvc`` uses it so that a schedule and a path share one
    integration to infinity.
    """
    starts = np.asarray(schedule.edges[:-1], dtype=float)
    Z = np.asarray(schedule.Z, dtype=float)
    if starts[0] < 0 and schedule.period is None:
        # From 0, where the integration starts: the segment in force at 0
        # starts there (one from -inf, say, #952).
        keep = np.append(starts[1:] > 0, True)
        starts, Z = starts[keep].copy(), Z[keep]
        starts[0] = 0.0
    times = np.repeat(starts, 2)[1:]
    values = np.repeat(Z, 2, axis=0)[:-1]
    period = schedule.period
    if period is None:
        return CovariatePath.from_points(times, values)
    if starts[0] != 0:
        raise ValueError(
            "a cyclic StepSchedule must start its pattern at 0 here; build "
            "it with StepSchedule.cyclic"
        )
    # The last value holds to the end of the period.
    return CovariatePath.from_points(
        np.append(times, period), np.vstack([values, Z[-1:]]), period=period
    )


#: The integral to infinity (``mean_tvc``) stops when the survival at the
#: horizon times the horizon is below ``rtol`` of the integral, and gives
#: up -- the survival levels off, so the mean is infinite -- at
#: ``2**_TAIL_DOUBLINGS`` times the starting scale.
_TAIL_DOUBLINGS = 64
#: Each extension of the horizon multiplies it by ``2**_TAIL_STEP``.
_TAIL_STEP = 4
#: Breakpoints of the path within a stretch of the outer integral are
#: panel edges there, up to this many (a fast cycle is left to refinement).
_TAIL_KNOTS = 10_000
#: The most panels of a stretch after one that needed more than
#: ``_PANEL_CAP``.
_TAIL_CAP = 2 * _TAIL_KNOTS
#: The first stretch of the integral to infinity ends at ``scale *
#: 2**_TAIL_FIRST``.
_TAIL_FIRST = 6
#: A survival still falling ever faster at the horizon is followed on, up to
#: the time ``2**_TAIL_LAST``.
_TAIL_LAST = 960
#: Gregory's end correction, from the left end of his formula: for a
#: smooth ``f`` that falls to 0, :math:`\sum_{j \ge 0} f(j) = \int_0^\infty f
#: + \sum_k G_k \Delta^k f(0)`, with these ``G_k`` and the forward
#: differences :math:`\Delta^k f(0)`.
_GREGORY = (0.5, -1 / 12, 1 / 24, -19 / 720, 3 / 160, -863 / 60480)


def gregory_sum(values: npt.ArrayLike, integral: float) -> tuple[float, float]:
    r"""
    :math:`\sum_{j \ge 0} f(j)` for a smooth ``f`` that falls to 0, from
    :math:`\int_0^\infty f` (``integral``) and its first values ``f(0)``,
    ..., ``f(5)`` (``values``), by Gregory's formula: the integral and the
    end corrections of :data:`_GREGORY`. Returns the sum and the size of
    the last correction, as an estimate of the error: each difference is
    smaller than the one before by about the ratio of the spacing to the
    scale on which ``f`` changes.

    Examples
    --------
    >>> import numpy as np
    >>> a = 0.01
    >>> total, err = gregory_sum(np.exp(-a * np.arange(6)), 1 / a)
    >>> bool(abs(total - 1 / -np.expm1(-a)) < 1e-13 * total)
    True
    >>> bool(err < 1e-13 * total)
    True
    """
    d = np.asarray(values, dtype=float)
    if d.shape != (len(_GREGORY),):
        raise ValueError(f"gregory_sum needs {len(_GREGORY)} values")
    total = float(integral)
    term = 0.0
    for coefficient in _GREGORY:
        term = coefficient * float(d[0])
        total += term
        d = np.diff(d)
    return total, abs(term)


def _rest_of_tail(adds: list[float], target: float) -> float | None:
    r"""
    What is left of the integral of a survival after stretches that added
    ``adds``, each ``2**_TAIL_STEP`` times as long as the one before (the
    first apart). Where the survival falls as :math:`t^{-b}`, a stretch
    adds :math:`r = 2^{4 (1 - b)}` times what the one before added, and
    what is left is a geometric series for :math:`b > 1`, and infinite for
    :math:`b \le 1` (``r`` is 16 for one that has levelled off). ``None``
    while ``r`` still falls, or changes by enough to move the series by
    more than ``target``.
    """
    before, r = adds[-2] / adds[-3], adds[-1] / adds[-2]
    if r >= 1 - 1e-9:
        return np.inf if r >= (1 - 1e-6) * before else None
    # (1e-14: the rounding error of the two ratios)
    change = max(abs(r - before) - 1e-14, 0.0)
    error = adds[-1] * change / (1 - r) ** 2
    return adds[-1] * r / (1 - r) if error <= target else None


def integrate_to_infinity(
    func: Callable[[npt.NDArray], npt.NDArray],
    origin: float,
    scale: float,
    rtol: float,
    knots: Callable[[float], npt.NDArray] | None = None,
    edges_out: list | None = None,
    unmarked: bool = False,
    settled: float | None = None,
    short: list | None = None,
) -> tuple[float, tuple[float, float] | None]:
    r"""
    :math:`\int_{\text{origin}}^\infty f(t)\,dt` for a vectorised ``func``
    that falls to 0 (a survival function), by
    :func:`integrate_panels` on panels graded geometrically from
    ``origin``: ``scale * 2**k`` for ``k`` from -30 to 6, then stretches
    of ``2**_TAIL_STEP`` times the last, until ``f(T) * (T - origin)`` is
    below ``rtol`` of the integral. ``knots(T)``, if given, lists times
    up to ``T`` that are panel edges (kinks of the integrand).

    The integrand is evaluated at all the nodes of a round in one call,
    so a survival along a path costs one pass of the path engine per
    round (the outer nodes are its query times).

    Returns the integral and ``None``, or, when ``f`` has not fallen
    away by ``scale * 2**_TAIL_DOUBLINGS`` past ``origin`` (it levels off:
    a fraction never fails), the integral so far and ``(T, f(T))``. The
    final panel edges (from ``origin``) are appended to ``edges_out``,
    when given, to integrate on again with no refinement
    (:func:`integrate_on`). ``unmarked`` says that ``f`` may jump at times
    ``knots`` does not list, which are looked for (:func:`hidden_error`).

    Where the refinement stops short of ``rtol`` over what was integrated,
    the estimated error and the limit that stopped it are appended to
    ``short``, when given. A stretch that needs more than ``_PANEL_CAP``
    panels (an oscillation with no end) is one the longer ones after it
    could not follow either: those stop at ``_TAIL_CAP``.

    ``settled`` is given for a survival function, whose integral can be
    finite though it falls no faster than a power of ``t`` (what is left of
    a log-logistic one of shape 1.2 past :math:`10^{50}` scales is still
    ``rtol`` of its mean): the time past ``origin`` from which nothing
    changes ``f`` but ``t`` itself (0 at a fixed covariate row; ``inf``
    along a path, whose tail is looked at from the horizon on only). What
    is left past a stretch is then added as a geometric series as soon as
    ``f`` falls as a power of ``t`` to the accuracy asked
    (:func:`_rest_of_tail`), and a survival that falls ever faster (a
    log-normal one of a large ``sigma``) is followed past the horizon.

    Examples
    --------
    The mean of a log-logistic life of scale 1 and shape ``b`` is
    :math:`(\pi / b) / \sin(\pi / b)` for ``b > 1``, and infinite for
    ``b <= 1``:

    >>> import numpy as np
    >>> def tail_of(b):
    ...     return integrate_to_infinity(
    ...         lambda t: 1 / (1 + t**b), 0.0, 1.0, 1e-10, settled=0.0
    ...     )
    >>> mean, tail = tail_of(1.2)
    >>> bool(np.isclose(mean, (np.pi / 1.2) / np.sin(np.pi / 1.2), 1e-9))
    True
    >>> tail is None, tail_of(0.9)[1] is None
    (True, False)
    """

    # The outer edges so far. They are passed with every call: an
    # integrand that is itself an integral from origin (a survival along a
    # path, whose query times are the quadrature's panel edges) is then
    # resolved near origin, not only around the nodes of a late stretch.
    seen = [np.empty(0)]

    def at(u: npt.NDArray) -> npt.NDArray:
        # f at origin + u, evaluated alongside the edges so far.
        lead = seen[0][seen[0] > 0]
        values = np.asarray(func(origin + np.concatenate([lead, u])))
        return values.astype(float).ravel()[lead.size :]

    def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
        m = a.shape[0]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        u = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
        if unmarked:
            u = np.concatenate([u, inside_ends(a, b).ravel()])
        found = at(u)
        values = found[: m * _NODES.size].reshape(m, -1)
        out = np.zeros(m), values, np.abs(values), np.zeros(m, dtype=bool)
        if not unmarked:
            return out
        ends = found[m * _NODES.size :].reshape(m, 2)
        return *out, hidden_error(a, b, values, ends)

    def stretch(lo: float, edges: npt.NDArray) -> npt.NDArray:
        # The panel edges of [lo, edges[-1]], with the knots inside it.
        if knots is not None:
            inside = np.asarray(knots(origin + edges[-1]), dtype=float)
            inside = inside - origin
            inside = inside[(inside > lo) & (inside < edges[-1])]
            if inside.size <= _TAIL_KNOTS:
                edges = np.concatenate([edges, inside])
        return np.unique(edges)

    edges = stretch(
        0.0,
        np.concatenate(
            [[0.0], scale * 2.0 ** np.arange(-30, _TAIL_FIRST + 1)]
        ),
    )
    seen[0] = edges
    total = 0.0
    adds: list[float] = []
    # The error estimate, the integral of |f| and its rounding floor so far
    error = size = noise = 0.0
    limit = "rounds"
    cap: int | None = None

    def shortfall() -> None:
        if short is not None and error > max(rtol * size, noise):
            short.append((error, limit))

    while True:
        with np.errstate(invalid="ignore", over="ignore"):
            # inf - inf where f has overflowed; caught below.
            res = integrate_panels(terms, edges, rtol, cap=cap)
            if short is not None:
                error += float(np.sum(res["err"]))
                size += float(np.sum(np.abs(res["value"])))
                noise += float(np.sum(res["noise"]))
        if res["limit"] == "panels":
            limit, cap = "panels", min(_TAIL_CAP, _PANEL_CAP)
        if edges_out is not None:
            edges_out.append(res["edges"])
        adds.append(float(np.sum(res["value"])))
        total += adds[-1]
        end = float(edges[-1])
        seen[0] = np.union1d(seen[0], edges[:-1])
        f_end = float(at(np.array([end]))[0])
        if not np.isfinite(total):
            # f grew without limit (a survival above 1 that keeps rising).
            return total, (origin + end, f_end)
        with np.errstate(invalid="ignore", over="ignore"):
            if f_end * end <= rtol * abs(total):
                shortfall()
                return total, None
        beyond = end >= scale * 2.0**_TAIL_DOUBLINGS
        if (
            settled is not None
            and (beyond or end >= settled)
            and len(adds) > 3
            and adds[-3] > 0
        ):
            rest = _rest_of_tail(adds, rtol * abs(total))
            if rest is None:
                beyond = end >= 2.0**_TAIL_LAST
            elif np.isfinite(rest):
                shortfall()
                return total + rest, None
        if beyond:
            shortfall()
            return total, (origin + end, f_end)
        edges = stretch(end, end * 2.0 ** np.arange(0, _TAIL_STEP + 1))


def integrate_life(
    func: Callable[[npt.NDArray], npt.NDArray],
    origin: float,
    hazard: Callable[[npt.NDArray], npt.NDArray],
) -> float:
    r"""
    :math:`\int_{\text{origin}}^\infty f(t)\,dt` for a vectorised ``func``
    that falls to 0 as a survival function does, or ``inf`` where it falls
    too slowly, in any unit of time (``nan`` where ``func`` has no value at
    some of the times).

    It is :func:`integrate_to_infinity` with panels scaled by how long the
    cumulative ``hazard`` takes to grow by 1 from ``origin`` (a power of
    2; 1 where it never does): the nodes of a rule over the whole
    half-line are at most a few hundred from ``origin`` in any unit, so
    lives of ten million cycles gave -1, and lives of 1e-5, 0.

    Examples
    --------
    A mean life of ten million cycles:

    >>> import numpy as np
    >>> mean = integrate_life(
    ...     lambda t: np.exp(-t / 1e7), 0.0, lambda t: t / 1e7
    ... )
    >>> bool(np.isclose(mean, 1e7, rtol=1e-9))
    True
    """
    steps = 2.0 ** np.arange(-100, 101)
    with np.errstate(all="ignore"):
        H = np.asarray(hazard(origin + np.append(steps, 0.0)), dtype=float)
        grown = H[:-1] - H[-1] >= 1.0

        def quiet(t: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                return np.asarray(func(t), dtype=float)

        value, tail = integrate_to_infinity(
            quiet,
            origin,
            float(steps[np.argmax(grown)]) if grown.any() else 1.0,
            1e-11,
            settled=0.0,
        )
    return value if tail is None or np.isnan(value) else np.inf


def integrate_to(
    func: Callable[[npt.NDArray], npt.NDArray], end: float
) -> float:
    r"""
    :math:`\int_0^{\text{end}} f(t)\,dt` for a vectorised survival function
    ``func``, on panels that halve towards 0 and are cut where it is not yet
    within 1e-11 of itself (``nan`` for a missing ``end``).

    Examples
    --------
    >>> import numpy as np
    >>> area = integrate_to(lambda t: np.exp(-t / 1e7), 1e7)
    >>> bool(np.isclose(area, 1e7 * (1 - np.exp(-1)), rtol=1e-10))
    True
    """
    if np.isnan(end) or end == 0:
        return float(end)

    def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        u = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
        with np.errstate(all="ignore"):
            values = np.asarray(func(u), dtype=float).reshape(a.size, -1)
        flag = np.zeros(a.size, dtype=bool)
        return np.zeros(a.size), values, np.abs(values), flag

    edges = np.append(0.0, end * 2.0 ** np.arange(-40, 1))
    return float(np.sum(integrate_panels(terms, edges, 1e-11)["value"]))


def integrate_on(
    func: Callable[[npt.NDArray], npt.NDArray],
    origin: float,
    edges: npt.NDArray,
) -> float:
    """``func`` integrated from ``origin`` on the panels between ``origin +
    edges``, with no refinement: an integral of
    :func:`integrate_to_infinity` again on the edges it reached, so that
    it is smooth in what ``func`` depends on (``cb_tvc``'s delta method,
    #957)."""

    def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
        m = a.shape[0]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        u = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
        values = np.asarray(func(origin + u), dtype=float).reshape(m, -1)
        return np.zeros(m), values, np.abs(values), np.zeros(m, dtype=bool)

    with np.errstate(invalid="ignore", over="ignore"):
        res = integrate_panels(terms, edges, 0.0, max_rounds=0)
    return float(np.sum(res["value"]))


#: Each stretch between a periodic path's breakpoints is cut into this many
#: Kronrod panels by :func:`period_average`.
_PERIOD_SPLIT = 4


def period_average(
    func: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    path: CovariatePath,
    t: npt.NDArray,
) -> npt.NDArray:
    r"""
    :math:`\frac{1}{P} \int_0^P f(t + s, s)\, ds` at each time ``t``, for
    the periodic ``path`` of period :math:`P`: ``func(u, v)`` is the
    integrand at the times ``u`` with the covariate read at ``v``. With the
    covariate read at its phase in the period, the average is as smooth in
    ``t`` as the model's baseline, and at a whole number of periods it is
    the average of the integrand along the path over the next period.

    Each stretch between the path's breakpoints in the period is cut into
    ``_PERIOD_SPLIT`` panels of 15 Kronrod nodes, so a path smooth between
    its breakpoints is integrated to rounding.
    """
    assert path.period is not None
    period = float(path.period)
    t = np.asarray(t, dtype=float).ravel()
    pattern = np.unique(
        np.concatenate([[0.0, period], np.mod(path._knots, period)])
    )
    frac = np.arange(_PERIOD_SPLIT + 1) / _PERIOD_SPLIT
    lo, hi = pattern[:-1], pattern[1:]
    a = (lo[:, None] + (hi - lo)[:, None] * frac[:-1]).ravel()
    b = (lo[:, None] + (hi - lo)[:, None] * frac[1:]).ravel()
    half = 0.5 * (b - a)
    s = ((0.5 * (a + b))[:, None] + half[:, None] * _NODES).ravel()
    weights = (half[:, None] * _W_KRONROD).ravel()
    u = (t[:, None] + s[None, :]).ravel()
    v = np.broadcast_to(s, (t.shape[0], s.shape[0])).ravel()
    values = np.asarray(func(u, v), dtype=float).reshape(t.shape[0], -1)
    return (values @ weights) / period


def integrate_rate_to_infinity(
    func: Callable[[npt.NDArray], npt.NDArray],
    origin: float,
    scale: float,
    rtol: float,
    knots: Callable[[float], npt.NDArray] | None = None,
    edges_out: list | None = None,
    unmarked: bool = False,
    short: list | None = None,
) -> tuple[float, tuple[float, float] | None]:
    r"""
    :math:`\int_{\text{origin}}^\infty f(t)\,dt` for a hazard, or a rate
    of ageing, along a path: the cumulative hazard (or accelerated age)
    gained after ``origin``, for a query at ``t = inf`` (#1652).

    It is :func:`integrate_to_infinity`, whose result is returned where
    the integral converges. Unlike a survival function, a hazard need not
    fall away, and where ``f`` has not by the horizon ``T`` the last two
    stretches, ``[T / 256, T / 16]`` and ``[T / 16, T]``, are compared:
    if the integral over the later one is at least that over the earlier
    (of the same sign), ``f`` falls no faster than ``1 / t`` there and
    the integral diverges, ``inf`` (``-inf`` for a negative one). An
    integral that is not finite already is returned as it is. Otherwise
    ``f`` is still falling, too slowly to tell whether its integral
    converges: the integral so far is returned with ``(T, f(T))``.
    ``edges_out``, ``unmarked`` and ``short`` are as for
    :func:`integrate_to_infinity`.
    """
    short = [] if short is None else short
    value, tail = integrate_to_infinity(
        func, origin, scale, rtol, knots, edges_out, unmarked, short=short
    )
    if tail is None:
        return value, None
    if not np.isfinite(value):
        return value, None
    end = tail[0] - origin
    edges = end * 2.0 ** np.arange(-2 * _TAIL_STEP, 1, dtype=float)
    split = end * 2.0**-_TAIL_STEP
    if knots is not None:
        inside = np.asarray(knots(origin + end), dtype=float) - origin
        inside = inside[(inside > edges[0]) & (inside < end)]
        if inside.size <= _TAIL_KNOTS:
            edges = np.unique(np.concatenate([edges, inside]))

    def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
        m = a.shape[0]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        u = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
        values = np.asarray(func(origin + u), dtype=float).reshape(m, -1)
        return np.zeros(m), values, np.abs(values), np.zeros(m, dtype=bool)

    # (as the last stretches were)
    cap = _TAIL_CAP if any(why == "panels" for _, why in short) else None
    with np.errstate(invalid="ignore", over="ignore"):
        res = integrate_panels(terms, edges, rtol, cap=cap)
    later = res["edges"][:-1] >= split
    before = float(np.sum(res["value"][~later]))
    after = float(np.sum(res["value"][later]))
    if before * after > 0 and abs(after) >= abs(before):
        return math.copysign(np.inf, after), None
    return value, tail
