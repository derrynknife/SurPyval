"""The likelihood and the search of a copula whose margins, or whose
dependence, follow covariates (``CopulaRegression``).

Everything here is the bivariate copula fit's with one thing changed: a
margin is evaluated at each row's own covariates. :class:`Series` holds a
margin's family and its covariate rows, and :class:`SeriesAt` that margin
at a parameter vector, which gives the copula likelihood the arrays
``Copula._prepare_dim`` gives it. :class:`Dependence` stands in for the
copula family: its entries are the family's parameter, or the
coefficients of a linear predictor that gives the parameter for each row.
With them the family's own ``_pair_loglik`` is the likelihood, and the
covariance, the likelihood-ratio region and the bounds are the bivariate
model's (``_inference.py``), read through :class:`RegressionLayout`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval.univariate.parametric.fitters import verify_or_polish
from surpyval.univariate.regression._likelihood import log_window
from surpyval.utils.linalg import numerical_gradient, numerical_hessian

from ._inference import ParameterLayout
from ._small_windows import dim_rows, from_the_start, with_small_windows
from .archimedean import (
    AMHCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    JoeCopula,
    RowTheta,
)
from .copula import _U_CLIP, Copula

#: The families whose formulas take a parameter for each row at once
#: (``RowTheta``); any other is evaluated once per distinct value.
_BY_ROW = (ClaytonCopula, GumbelCopula, FrankCopula, JoeCopula, AMHCopula)

#: A dependence stronger than this Kendall's tau (in size) has run off.
STRONGEST = 0.999
#: A dependence that follows covariates and comes this near to an end of
#: its family's range (in Kendall's tau) has run off to it.
NEAREST = 1e-3
#: An end of the family's range that is itself one of its copulas is
#: tried when the search stops this near to it.
_NEAR_AN_END = 0.3
#: The end is taken where its log-likelihood is within this of the
#: search's.
_AS_GOOD = 1e-7


# -- a margin at covariates ----------------------------------------------
class Series:
    """One series' margin family and its covariate rows ``Z`` (``None``
    for a margin that is a plain distribution)."""

    def __init__(self, fitter: Any, Z: npt.NDArray | None) -> None:
        self.fitter = fitter
        self.Z = Z
        dist = fitter if Z is None else fitter.dist
        self.lower = float(dist.support[0])

    def call(
        self,
        name: str,
        x: Any,
        params: npt.NDArray,
        Z: npt.NDArray | None = None,
        below: float = 0.0,
    ) -> npt.NDArray:
        """``fitter.<name>`` at the times ``x``, with the covariate rows
        ``Z`` (one per time); ``below`` before the family's support."""
        x = onp.asarray(x, dtype=float)
        if x.size == 0:
            return onp.empty(0)
        before = x < self.lower
        at = onp.where(before, self.lower + 1.0, x) if before.any() else x
        fn = getattr(self.fitter, name)
        with onp.errstate(all="ignore"):
            if self.Z is None:
                out = fn(at, *params)
            else:
                out = fn(at, Z, *params)
        out = onp.broadcast_to(onp.asarray(out, dtype=float), x.shape)
        return onp.where(before, below, out)

    def at(self, params: npt.NDArray) -> SeriesAt:
        return SeriesAt(self, onp.asarray(params, dtype=float))


class SeriesAt:
    """A :class:`Series` at the parameters ``params``: what the copula
    likelihood reads of a margin."""

    def __init__(self, series: Series, params: npt.NDArray) -> None:
        self.series = series
        self.params = params

    def _on(
        self, name: str, x: Any, rows: npt.NDArray, below: float = 0.0
    ) -> npt.NDArray:
        """``name`` at the rows ``rows`` (a mask) of the times ``x``."""
        x = onp.asarray(x, dtype=float)[rows]
        return self._at_rows(name, x, onp.flatnonzero(rows), below)

    def _at_rows(
        self, name: str, x: npt.NDArray, rows: npt.NDArray, below: float = 0.0
    ) -> npt.NDArray:
        """``name`` at the times ``x``, each at the covariates of the row
        that ``rows`` (an index, which may repeat one) has for it."""
        Z = self.series.Z
        return self.series.call(
            name, x, self.params, None if Z is None else Z[rows], below
        )

    def _ff_where_finite(self, t: Any, fill: float) -> npt.NDArray:
        finite = onp.isfinite(t)
        out = onp.full(onp.shape(t), fill, dtype=float)
        if finite.any():
            out[finite] = self._on("ff", t, finite)
        return out

    def prepare(
        self, x: Any, c: Any, xl: Any, xr: Any, tl: Any, tr: Any
    ) -> dict:
        """The arrays ``Copula._prepare_dim`` gives the likelihood, with
        each row's margin at its own covariates."""
        x, c = from_the_start(self.series.lower, x, c, xl, xr)
        interval, exact = c == 2, c == 0
        # (an interval row's point value is not read)
        point = onp.full(c.shape, 0.5)
        point[~interval] = self._on("ff", x, ~interval)
        ulo, uhi = point.copy(), point.copy()
        ulo[interval] = self._on("ff", xl, interval)
        uhi[interval] = self._on("ff", xr, interval)
        logf = onp.zeros(c.shape)
        logf[exact] = self._on("log_df", x, exact, below=-onp.inf)
        ul = self._ff_where_finite(tl, 0.0)
        ur = self._ff_where_finite(tr, 1.0)
        out = {
            "c": c,
            "u": onp.clip(point, _U_CLIP, 1 - _U_CLIP),
            "ulo": onp.clip(ulo, _U_CLIP, 1 - _U_CLIP),
            "uhi": onp.clip(uhi, _U_CLIP, 1 - _U_CLIP),
            "logf": logf,
            "ul": onp.clip(ul, 0.0, 1.0),
            "ur": onp.clip(ur, 0.0, 1.0),
            "has_trunc": bool(
                onp.isfinite(tl).any() or onp.isfinite(tr).any()
            ),
        }
        return with_small_windows(
            out,
            (x, xl, xr, tl, tr),
            self._at_rows,
            lambda name: hasattr(self.series.fitter, name),
            self.series.lower,
        )

    def row_log_likelihoods(self, dimension: tuple) -> npt.NDArray:
        """Each row's log-likelihood under this margin alone, as the
        univariate regression has it (``_inference.margin_rows`` asks for
        it): a window far out in either tail from the logs of its ends."""
        x, c, xl, xr, tl, tr = dimension
        c = onp.asarray(c, dtype=int)
        out = onp.zeros(c.shape)
        for code, name in ((0, "log_df"), (1, "log_sf"), (-1, "log_ff")):
            rows = c == code
            if rows.any():
                out[rows] = self._on(name, x, rows)
        rows = c == 2
        if rows.any():
            out[rows] = self._log_window(xl, xr, rows)
        starts, stops = onp.isfinite(tl), onp.isfinite(tr)
        for rows, name, at in (
            (starts & ~stops, "log_sf", tl),
            (stops & ~starts, "log_ff", tr),
        ):
            if rows.any():
                out[rows] -= self._on(name, at, rows)
        both = starts & stops
        if both.any():
            out[both] -= self._log_window(tl, tr, both)
        return out

    def _log_window(
        self, low: Any, high: Any, rows: npt.NDArray
    ) -> npt.NDArray:
        """The log probability of the windows ``(low, high]`` of ``rows``
        (a mask)."""
        at = onp.flatnonzero(rows)
        Z = self.series.Z

        def named(name: str) -> Any:
            return lambda x, some: self.series.call(
                name, x, self.params, None if Z is None else Z[at[some]]
            )

        low = onp.asarray(low, dtype=float)[rows]
        high = onp.asarray(high, dtype=float)[rows]
        with onp.errstate(all="ignore"):
            out = log_window(low, high, named, self.series.lower)
        return onp.asarray(out, dtype=float)


# -- the dependence ------------------------------------------------------
class Dependence:
    """The copula family with its parameter as a set of entries.

    Without covariates the one entry is the family's parameter. With a
    design matrix ``W`` (its first column 1), the entries are the
    coefficients ``g`` of ``eta = W g``, and each row's parameter is
    ``eta`` put back in the family's range: ``low + exp(eta)`` for a range
    with a lower end (Clayton, Gumbel, Joe), ``tanh(eta)`` for one between
    -1 and 1 (Gaussian, AMH), ``eta`` itself for the Frank's.
    """

    def __init__(
        self,
        family: Copula,
        W: npt.NDArray | None = None,
        names: list[str] | None = None,
    ) -> None:
        self.family = family
        self.W = W
        self.closed_bounds = family.closed_bounds
        if W is None:
            self.parameter_names = list(family.parameter_names)
            self.bounds: list = list(family.bounds)
        else:
            assert names is not None
            self.parameter_names = names
            self.bounds = [(None, None)] * W.shape[1]
        self._groups: list | None = None

    # -- the link ---------------------------------------------------------
    def eta(self, theta: Any) -> npt.NDArray:
        return to_search(theta, self.family.bounds[0])

    def from_eta(self, eta: Any) -> npt.NDArray:
        return from_search(eta, self.family.bounds[0])

    def theta(
        self, entries: npt.NDArray, W: npt.NDArray | None = None
    ) -> npt.NDArray:
        """The family's parameter: one value (or none), or one per row of
        the design ``W`` (by default the data's)."""
        entries = onp.asarray(entries, dtype=float)
        if self.W is None:
            return entries
        return self.from_eta((self.W if W is None else W) @ entries)

    def inside(self, theta: npt.NDArray) -> bool:
        """Whether every value is one the family's formulas take."""
        if theta.size == 0:
            return True
        low, high = self.family.bounds[0]
        with onp.errstate(invalid="ignore"):
            ok = onp.isfinite(theta)
            if low is not None:
                closed = self.closed_bounds or self.family.independence_at
                ok &= (theta >= low) if closed else (theta > low)
            if high is not None:
                ok &= (theta <= high) if self.closed_bounds else (theta < high)
        return bool(ok.all())

    # -- what the likelihood and the covariance read ----------------------
    def _prepare_dim(self, margin: SeriesAt, *dimension: Any) -> dict:
        return margin.prepare(*dimension)

    def _rows_loglik(
        self, entries: Any, dims: list, known: Any = None
    ) -> npt.NDArray:
        """Each row's log-likelihood: the family's, at the row's
        parameter. ``known`` as for ``Copula._pair_loglik``."""
        theta = self.theta(entries)
        if not self.inside(theta):
            return onp.full(len(dims[0]["c"]), -onp.inf)
        with onp.errstate(all="ignore"):
            if self.W is None:
                return onp.asarray(
                    self.family._pair_loglik(theta, dims[0], dims[1], known)
                )
            out = onp.empty(theta.size)
            for rows, value in self._parts(theta, dims):
                first, second = (dim_rows(d, rows) for d in dims)
                seen = None if known is None else known[rows]
                out[rows] = self.family._pair_loglik(
                    [value], first, second, seen
                )
                if known is not None:
                    known[rows] = seen
        return out

    def _parts(self, theta: npt.NDArray, dims: list) -> list:
        """``(rows, value)`` for the family's likelihood: the rows of one
        distinct parameter, or those of one pair of censoring codes, whose
        parameters the family takes together (``RowTheta``)."""
        if self._groups is None:
            assert self.W is not None
            where = onp.unique(self.W, axis=0, return_inverse=True)[1]
            self._groups = _by_value(onp.ravel(where))
            family = getattr(self.family, "base", self.family)
            truncated = dims[0]["has_trunc"] or dims[1]["has_trunc"]
            codes = _by_value(3 * dims[0]["c"] + 11 * dims[1]["c"])
            self._together = (
                isinstance(family, _BY_ROW)
                and not truncated
                and len(self._groups) > 2 * len(codes)
            )
            if self._together:
                self._groups = codes
        if not self._together:
            return [(rows, theta[rows[0]]) for rows in self._groups]
        out = []
        for rows in self._groups:
            for part in _by_value(onp.sign(theta[rows])):
                own = rows[part]
                out.append((own, RowTheta.of(theta[own])))
        return out

    def neg_ll(self, entries: Any, dims: list, weights: Any) -> float:
        ll = self._rows_loglik(entries, dims)
        total = -float(onp.sum(weights * ll))
        return total if onp.isfinite(total) else onp.inf

    def _run_off(self, entries: Any) -> npt.NDArray:
        """With covariates on the dependence, every coefficient where a
        row's parameter ran off to an end of the family's range: no
        finite coefficients give it."""
        out = onp.zeros(len(self.parameter_names), dtype=bool)
        if self.W is not None:
            out[:] = bool(self.run_off_rows(self.theta(entries)).any())
        return out

    def run_off_rows(self, theta: npt.NDArray) -> npt.NDArray:
        """Whether each parameter is at (or within ``NEAREST`` in
        Kendall's tau of) a finite end of the family's range, or a
        dependence past ``STRONGEST``."""
        values, back = onp.unique(theta, return_inverse=True)
        low, high = self.family.bounds[0]
        tau = self.family.kendall_tau
        out = []
        for v in values:
            t = tau(float(v))
            at = abs(t) > STRONGEST
            for end in (low, high):
                # (the Gaussian's ends are a tau of +-1)
                if end is not None and self._has_copula(end):
                    at = at or abs(t - tau(float(end))) < NEAREST
            out.append(at)
        return onp.asarray(out, dtype=bool)[onp.ravel(back)]

    def _has_copula(self, end: float) -> bool:
        family = self.family
        name = family.parameter_names[0]
        return name in family.closed_bounds or (
            family.independence_at.get(name) == end
        )

    def _at_an_end(self, entries: Any) -> npt.NDArray:
        if self.W is None:
            return self.family._at_an_end(entries)
        return onp.zeros(len(self.parameter_names), dtype=bool)

    def ends(self) -> list[float]:
        """The ends of the family's range that are themselves copulas."""
        if self.W is not None or not self.parameter_names:
            return []
        return [
            float(end)
            for end in self.family.bounds[0]
            if end is not None and self._has_copula(end)
        ]


def _by_value(codes: npt.NDArray) -> list[npt.NDArray]:
    """The rows of each distinct value of ``codes``."""
    return [onp.flatnonzero(codes == v) for v in onp.unique(codes)]


def to_search(value: Any, bound: tuple) -> npt.NDArray:
    """A parameter's value on the scale it is searched on: the log of its
    distance from a one-sided bound, ``artanh`` between two, or itself."""
    value = onp.asarray(value, dtype=float)
    low, high = bound
    with onp.errstate(all="ignore"):
        if low is not None and high is not None:
            return onp.arctanh(2.0 * (value - low) / (high - low) - 1.0)
        if low is not None:
            return onp.log(value - low)
        if high is not None:
            return onp.log(high - value)
    return value


def from_search(at: Any, bound: tuple) -> npt.NDArray:
    """The inverse of :func:`to_search`."""
    at = onp.asarray(at, dtype=float)
    low, high = bound
    with onp.errstate(all="ignore"):
        if low is not None and high is not None:
            if (low, high) == (-1, 1):
                return onp.tanh(at)
            return low + (high - low) * 0.5 * (1.0 + onp.tanh(at))
        if low is not None:
            return low + onp.exp(at)
        if high is not None:
            return high - onp.exp(at)
    return at


# -- the parameters ------------------------------------------------------
class RegressionLayout(ParameterLayout):
    """The parameter vector of a copula regression: the dependence's
    entries, then each margin's as its regression orders them (the
    baseline's, then the coefficients). An aliased coefficient is held at
    0."""

    def __init__(
        self,
        dependence: Dependence,
        series: list[Series],
        margins: list,
        entries: npt.ArrayLike,
        values: list[npt.NDArray],
    ) -> None:
        self.copula = dependence
        self.series = series
        self.margins = list(margins)
        self.n_cop = len(dependence.parameter_names)
        names = list(dependence.parameter_names)
        bounds = list(dependence.bounds)
        parts = [onp.asarray(entries, dtype=float)]
        self.slices = []
        for d, (margin, own) in enumerate(zip(margins, values)):
            start = sum(p.size for p in parts)
            parts.append(onp.asarray(own, dtype=float))
            self.slices.append(slice(start, start + parts[-1].size))
            names += [f"margin {d}: {n}" for n in margin_names(margin)]
            bounds += margin_bounds(margin)
        full = onp.concatenate(parts)
        self.aliased = onp.isnan(full)
        self.values = onp.where(self.aliased, 0.0, full)
        self.names = names
        self.bounds = bounds
        self.estimated = ~self.aliased
        self.run_off = onp.zeros(full.size, dtype=bool)
        self.run_off[: self.n_cop] = dependence._run_off(
            self.values[: self.n_cop]
        )
        self.to_bounded = None
        self.score_step = float(onp.finfo(float).eps ** (1.0 / 3.0))
        self.hessian_step = 3e-3

    def in_search_space(self) -> None:
        return None

    def build(self, vector: npt.NDArray) -> tuple[npt.NDArray, list] | None:
        vector = onp.asarray(vector, dtype=float)
        for v, (low, high) in zip(
            vector[self.n_cop :], self.bounds[self.n_cop :]
        ):
            if not onp.isfinite(v) or (
                (low is not None and v <= low)
                or (high is not None and v >= high)
            ):
                return None
        return vector[: self.n_cop], [
            s.at(vector[sl]) for s, sl in zip(self.series, self.slices)
        ]

    def split(self, vector: npt.NDArray) -> tuple[npt.NDArray, list]:
        """``vector`` as the dependence's entries and each margin's
        parameters, an aliased coefficient ``nan``."""
        full = onp.where(self.aliased, onp.nan, vector)
        return full[: self.n_cop], [full[sl] for sl in self.slices]


def margin_names(margin: Any) -> list[str]:
    """The names of a fitted margin's parameters, in its order."""
    if hasattr(margin, "reg_model"):
        return list(margin.parameter_names)
    return list(margin.dist.parameter_names)


def margin_bounds(margin: Any) -> list:
    """The ``(lower, upper)`` of each of a fitted margin's parameters."""
    if hasattr(margin, "reg_model"):
        k = len(margin.params) - margin.k_dist
        return list(margin.dist.bounds) + [(None, None)] * k
    return list(margin.dist.bounds)


# -- the gradient ---------------------------------------------------------
class _SeriesAtEach(SeriesAt):
    """A :class:`Series` at several parameter vectors at once, ``each`` (a
    row per vector): for the arrays of the ``n`` rows repeated per vector,
    ``prepare`` gives each copy's margin at its own vector. The rows are
    taken in one call, each with its own distribution parameters and
    ``Z beta``; a margin whose functions take no parameter for each row is
    called once for each distinct set of the distribution's."""

    def __init__(self, series: Series, each: npt.NDArray, n: int) -> None:
        self.series = series
        fitter, Z = series.fitter, series.Z
        k_dist = each.shape[1] if Z is None else fitter.k_dist
        self._n = n
        self._eta = None
        if Z is not None:
            # (a regression reads the covariates through ``Z beta`` alone,
            # given here as one covariate of coefficient 1)
            self._eta = (each[:, k_dist:] @ Z.T).reshape(-1, 1)
        self._each = each[:, :k_dist]
        self._by_row = True

    def _at_rows(
        self, name: str, x: npt.NDArray, rows: npt.NDArray, below: float = 0.0
    ) -> npt.NDArray:
        series = self.series
        if x.size == 0:
            return onp.empty(0)
        dist = self._each[rows // self._n]
        before = x < series.lower
        at = onp.where(before, series.lower + 1.0, x) if before.any() else x
        fn = getattr(series.fitter, name)
        eta = None if self._eta is None else self._eta[rows]

        def call(own: Any, params: list) -> Any:
            if eta is None:
                return fn(at[own], *params)
            return fn(at[own], eta[own], *params, 1.0)

        out = onp.empty(x.shape)
        with onp.errstate(all="ignore"):
            if self._by_row:
                try:
                    out[:] = call(slice(None), list(dist.T))
                except (TypeError, ValueError):
                    self._by_row = False
            if not self._by_row:
                values, which = onp.unique(dist, axis=0, return_inverse=True)
                which = onp.ravel(which)
                for k, params in enumerate(values):
                    own = which == k
                    out[own] = call(own, list(params))
        return onp.where(before, below, out)


def _repeated_data(dimension: tuple, copies: int) -> tuple:
    return tuple(onp.concatenate([v] * copies) for v in dimension)


def neg_ll_gradient_of(
    layout: RegressionLayout, data: Any, cov: npt.NDArray
) -> Callable[[npt.NDArray], npt.NDArray] | None:
    """The gradient of :func:`neg_ll_of`'s likelihood, by central
    differences of every parameter taken together: the data are repeated
    once for each of the two points of each difference and the likelihood
    evaluated once over all of them, which costs about as much as one or
    two evaluations. The steps are ``eps**(1/3)`` of each parameter's
    standard error (from ``cov``), shortened near a bound. An entry that
    cannot be taken is ``nan`` (the searches then take their own
    differences).

    ``None`` for a family it does not cover, or for margins whose batched
    likelihood is not ``neg_ll_of``'s: a margin that reads its covariates
    other than through ``Z beta``, or takes no parameter for each row."""
    family = layout.copula.family
    family = getattr(family, "base", family)
    if not isinstance(family, _BY_ROW):
        return None
    weights = onp.asarray(data.n, dtype=float)
    n = weights.size
    dimensions = [data.dimension(d) for d in range(2)]
    free = onp.flatnonzero(layout.estimated)
    copies = 2 * free.size
    if copies == 0:
        return None
    tiled = [_repeated_data(d, copies) for d in dimensions]
    dependence = layout.copula
    with onp.errstate(invalid="ignore"):
        scale = onp.sqrt(onp.diag(cov))
    unit = float(onp.finfo(float).eps ** (1.0 / 3.0))

    def neg_ll_each(points: npt.NDArray) -> npt.NDArray:
        """The negative log-likelihood at each row of ``points``."""
        dims = [
            _SeriesAtEach(s, points[:, sl], n).prepare(*tiled[d])
            for d, (s, sl) in enumerate(zip(layout.series, layout.slices))
        ]
        ll = _rows_loglik_each(dependence, points[:, : layout.n_cop], dims, n)
        return -(ll.reshape(copies, n) @ weights)

    def gradient(vector: npt.NDArray) -> npt.NDArray:
        vector = onp.asarray(vector, dtype=float)
        out = onp.zeros(vector.size)
        if layout.build(vector) is None:
            return onp.full(vector.size, onp.nan)
        usable = onp.isfinite(scale) & (scale > 0)
        step = unit * onp.where(
            usable, scale, onp.maximum(onp.abs(vector), 1e-2)
        )
        for i, (low, high) in enumerate(layout.bounds):
            gap = min(
                vector[i] - low if low is not None else onp.inf,
                high - vector[i] if high is not None else onp.inf,
            )
            if 0 < gap < 10 * step[i]:
                step[i] = unit * gap
        points = onp.tile(vector, (copies, 1))
        for j, i in enumerate(free.tolist()):
            points[2 * j, i] += step[i]
            points[2 * j + 1, i] -= step[i]
        with onp.errstate(all="ignore"):
            try:
                value = neg_ll_each(points)
            except ValueError:
                # (a formula that takes no parameter for each row there:
                # the searches take their own differences)
                return onp.full(vector.size, onp.nan)
            width = points[0::2, free] - points[1::2, free]
            out[free] = (value[0::2] - value[1::2]) / onp.diag(width)
        out[free] = onp.where(onp.isfinite(out[free]), out[free], onp.nan)
        return out

    # The batched likelihood must be the likelihood, at points that move
    # every parameter
    near = onp.tile(layout.values, (copies, 1))
    away = 1e-3 * (1.0 + onp.arange(copies))[:, None] / copies
    move = away * onp.abs(layout.values[free]) + 1e-4
    # (inwards, for a parameter at its upper bound)
    top = onp.array(
        [onp.inf if high is None else high for _, high in layout.bounds]
    )[free]
    near[:, free] += onp.where(layout.values[free] + move < top, move, -move)
    f = neg_ll_of(layout, data)
    try:
        with onp.errstate(all="ignore"):
            together = neg_ll_each(near)
        alone = onp.array([f(v) for v in near])
    except Exception:
        return None
    finite = onp.isfinite(alone)
    if not (
        finite.any()
        and onp.array_equal(finite, onp.isfinite(together))
        and onp.allclose(
            together[finite], alone[finite], rtol=1e-10, atol=1e-10
        )
    ):
        return None
    return gradient


def _rows_loglik_each(
    dependence: Dependence, entries: npt.NDArray, dims: list, n: int
) -> npt.NDArray:
    """Each row's log-likelihood in each copy of the ``n`` rows, copy
    ``k`` at the dependence's entries ``entries[k]``."""
    each = [
        onp.broadcast_to(dependence.theta(e), (n,))
        for e in onp.asarray(entries, dtype=float)
    ]
    theta = onp.concatenate(each)
    # (a copy with a parameter the family does not take has no value)
    lost = onp.repeat([not dependence.inside(t) for t in each], n)
    out = onp.full(theta.size, onp.nan)
    truncated = dims[0]["has_trunc"] or dims[1]["has_trunc"]
    codes = _by_value(3 * dims[0]["c"] + 11 * dims[1]["c"])
    # One value at a time where the rows of a copy share it, as
    # ``_rows_loglik`` takes it (near independence only that is taken), and
    # for truncated rows, which take no parameter for each row
    one = truncated or dependence.W is None
    for rows in codes:
        rows = rows[~lost[rows]]
        # (no family takes two signs together)
        keys = theta[rows] if one else onp.sign(theta[rows])
        for part in _by_value(keys):
            own = rows[part]
            first, second = (dim_rows(d, own) for d in dims)
            value = [theta[own[0]] if one else RowTheta.of(theta[own])]
            out[own] = dependence.family._pair_loglik(value, first, second)
    return out


# -- the search ----------------------------------------------------------
class Found(NamedTuple):
    """What a search reached: the parameter vector, the negative
    log-likelihood there, and whether it is a verified maximum."""

    values: npt.NDArray
    neg_ll: float
    verified: bool


def neg_ll_of(
    layout: RegressionLayout, data: Any
) -> Callable[[npt.NDArray], float]:
    """The joint negative log-likelihood as a function of every
    parameter: ``inf`` outside their space. Each margin's arrays are kept
    for its last few parameters: a difference in one entry moves one
    margin, or none, and the margins are most of the work."""
    weights = onp.asarray(data.n, dtype=float)
    dimensions = [data.dimension(d) for d in range(2)]
    kept: list[dict] = [{}, {}]

    def prepared(d: int, margin: SeriesAt) -> dict:
        key = margin.params.tobytes()
        found = kept[d].get(key)
        if found is None:
            if len(kept[d]) >= 3:
                kept[d].pop(next(iter(kept[d])))
            found = margin.prepare(*dimensions[d])
        else:
            del kept[d][key]
        # (the last used is the last to go)
        kept[d][key] = found
        return found

    def f(vector: npt.NDArray) -> float:
        parts = layout.build(vector)
        if parts is None:
            return onp.inf
        entries, margins = parts
        dims = [prepared(d, m) for d, m in enumerate(margins)]
        return layout.copula.neg_ll(entries, dims, weights)

    return f


def search(
    layout: RegressionLayout,
    data: Any,
    start: npt.NDArray,
    cov: npt.NDArray,
    held: npt.NDArray,
) -> Found:
    """The maximum of the joint likelihood in every parameter not in
    ``held`` (a mask), from ``start``.

    The search is over each parameter on its own scale
    (:func:`to_search`), rotated and scaled by ``cov``, a rough covariance
    of the parameters (the separate regressions', for a first fit): in
    those units the likelihood is nearly a unit bowl whatever the units
    and the origin of the covariates, so BFGS takes few steps and one
    difference step serves every parameter. Newton steps finish it, and
    ``verify_or_polish`` says whether it is a maximum (principle 13)."""
    neg = neg_ll_of(layout, data)
    free = onp.flatnonzero(~held & layout.estimated)
    start = onp.array(start, dtype=float)
    if free.size == 0:
        return Found(start, neg(start), True)
    bounds = [layout.bounds[i] for i in free]
    at0 = onp.array([to_search(start[i], b) for i, b in zip(free, bounds)])
    root = _root(cov[onp.ix_(free, free)], start[free], at0, bounds)

    def vector_at(at: npt.NDArray) -> npt.NDArray:
        out = start.copy()
        out[free] = [float(from_search(a, b)) for a, b in zip(at, bounds)]
        return out

    def vector(z: npt.NDArray) -> npt.NDArray:
        return vector_at(at0 + root @ z)

    def f(z: npt.NDArray) -> float:
        return neg(vector(z))

    # Differences in one parameter at a time, which moves one margin at
    # most (``neg_ll_of``), by a thousandth of its standard error were the
    # others known
    h = 1e-3 / onp.linalg.norm(onp.linalg.inv(root), axis=0)

    def gradient(z: npt.NDArray) -> npt.NDArray:
        g = numerical_gradient(
            lambda at: neg(vector_at(at)), at0 + root @ z, h
        )
        return root.T @ onp.where(onp.isfinite(g), g, 0.0)

    with onp.errstate(all="ignore"):
        res = minimize(
            f,
            onp.zeros(free.size),
            jac=gradient,
            method="BFGS",
            options={"gtol": 1e-4, "maxiter": 500},
        )
        z = _newton(f, gradient, onp.asarray(res.x, dtype=float))
        # The package's check measures a step by the parameter's size and
        # the slope by the number of rows: coordinates in which a standard
        # error is ``1 / sqrt(n)`` are the ones it is meant for.
        n_obs = float(onp.sum(data.n))
        unit = onp.sqrt(n_obs)
        res.x, res.fun = z / unit, f(z)
        if not onp.isfinite(res.fun):
            return Found(start, neg(start), False)
        res, verified = verify_or_polish(
            lambda w: f(unit * onp.asarray(w, dtype=float)),
            res,
            n_obs,
            numerical=True,
        )
    out = vector(unit * onp.asarray(res.x, dtype=float))
    return Found(out, neg(out), bool(verified))


def _root(
    cov: npt.NDArray, values: npt.NDArray, at0: npt.NDArray, bounds: list
) -> npt.NDArray:
    """A square root of the covariance ``cov`` of the ``values`` on the
    search's scale; a tenth of each value's size where it has none."""
    slope = onp.ones(values.size)
    for i, (v, (low, high)) in enumerate(zip(values, bounds)):
        if low is not None and high is not None:
            slope[i] = 0.5 * (high - low) / ((v - low) * (high - v))
        elif low is not None:
            slope[i] = 1.0 / (v - low)
        elif high is not None:
            slope[i] = -1.0 / (high - v)
    with onp.errstate(all="ignore"):
        scaled = cov * onp.outer(slope, slope)
        size = onp.sqrt(onp.diag(scaled))
        good = onp.isfinite(size) & (size > 0)
        size = onp.where(good, size, 0.1 * onp.maximum(onp.abs(at0), 1.0))
        corr = scaled / onp.outer(size, size)
    corr[~good, :] = 0.0
    corr[:, ~good] = 0.0
    corr[onp.diag_indices(size.size)] = 1.0
    try:
        return size[:, None] * onp.linalg.cholesky(corr)
    except onp.linalg.LinAlgError:
        return onp.diag(size)


def _newton(
    f: Callable[[npt.NDArray], float],
    gradient: Callable[[npt.NDArray], npt.NDArray],
    z: npt.NDArray,
) -> npt.NDArray:
    """A few Newton steps from BFGS's answer, each kept only where it does
    not raise ``f``, on one Hessian: they converge fast, the steps being
    small against a standard error."""
    H = numerical_hessian(f, z, onp.full(z.size, 1e-2))
    if not onp.all(onp.isfinite(H)) or onp.min(onp.linalg.eigvalsh(H)) <= 0:
        return z
    here = f(z)
    for _ in range(6):
        step = onp.linalg.solve(H, gradient(z))
        there = f(z - step)
        if not there <= here + 1e-10 * max(1.0, abs(here)):
            break
        z, here = z - step, there
        if onp.max(onp.abs(step)) < 1e-8:
            break
    return z
