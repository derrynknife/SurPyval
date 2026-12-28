r"""The joint survival of two lifetimes of which either may be exact, or
left, right or interval censored, with no copula chosen: the
non-parametric maximum likelihood estimate, the two-dimensional analogue
of Turnbull's. The support, the masses and what the data leave
undetermined are worked out in
``surpyval.multivariate.nonparametric._bivariate_npmle``.
"""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    check_n_boot,
    percentile_interval,
)
from surpyval.multivariate.nonparametric._bivariate_npmle import (
    GAP_TOL,
    MAX_ITER,
    Face,
    certificate,
    coverage,
    from_slots,
    maximal_intersections,
    most_below,
    solve_masses,
    to_slots,
)
from surpyval.multivariate.nonparametric.dabrowska import (
    _check_on,
    _points,
    plot_surface,
)
from surpyval.serialisation import SerialisableMixin
from surpyval.utils.certain import asks_a_bound
from surpyval.utils.dataframe import fit_from_columns, float_columns
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
    warn_unverified,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_alpha_ci, check_bound_method
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
)

__all__ = ["BivariateTurnbull", "BivariateTurnbullModel"]

#: Why ``cb`` has no Wald or likelihood-ratio bound.
_NO_WALD = (
    "the estimate has no standard error to build one from: with "
    "interval-censored data a non-parametric maximum likelihood estimate "
    "is not known to be approximately normal (one lifetime's can converge "
    "at the cube root of the sample size, to a limit that is not)"
)
_NO_LR = (
    "the distribution of its likelihood ratio, and so the critical value, "
    "is not known for a joint survival"
)
_TRUNCATED = (
    "The data are truncated ({}); the bivariate Turnbull estimate takes no "
    "truncation. A copula with parametric margins does: "
    "surpyval.multivariate.Clayton.fit(x, c=c, t=t, xl=xl, xr=xr, "
    "margins=[surpyval.Weibull, surpyval.Weibull]), or another family."
)


class _Fit(NamedTuple):
    """What the estimate needs of the data: the maximal intersections as
    times, which rows hold them, and the masses with their certificate."""

    rectangles: npt.NDArray
    A: npt.NDArray
    mass: npt.NDArray
    D: npt.NDArray
    gap: float
    iters: int
    maximum: str
    maximum_gap: float | None


def _fit(
    lower: npt.NDArray,
    upper: npt.NDArray,
    n: npt.NDArray,
    max_iter: int,
) -> _Fit:
    slots = to_slots(lower, upper)
    lo, hi = maximal_intersections(slots.lo, slots.hi)
    A = coverage(slots.lo, slots.hi, lo, hi)
    s = solve_masses(A, n / n.sum(), max_iter)
    most = most_below(A, n, s.p)
    proven = most <= PROVEN_WITHIN
    return _Fit(
        from_slots(lo, hi, slots.v),
        A,
        s.p,
        s.D,
        s.gap,
        s.iters,
        reached(s.gap <= GAP_TOL, proven=proven),
        most if proven else None,
    )


def _beyond(
    rectangles: npt.NDArray, x: npt.NDArray, wholly: bool
) -> npt.NDArray:
    """Whether each rectangle (last axis) lies past each point in both
    series: ``wholly``, or in part."""
    a = rectangles[None, :, :, 0]
    b = rectangles[None, :, :, 1]
    at = x[:, None, :]
    if wholly:
        # (a, b] starts just after a; an exact time is at a
        past = np.where(a == b, a > at, a >= at)
    else:
        past = b > at
    return past.all(axis=2)


def _costs(
    rectangles: npt.NDArray, x: npt.NDArray, on: str, least: bool
) -> npt.NDArray:
    """The rectangles whose mass counts towards the least, or the greatest,
    joint survival (or distribution function) at each point, over where in
    its rectangle each mass may lie."""
    if on == "sf":
        return _beyond(rectangles, x, wholly=least)
    # T <= x in both: a rectangle in part at or before x in a series is not
    # wholly past it, and wholly at or before x is not in part past it
    a, b = rectangles[None, :, :, 0], rectangles[None, :, :, 1]
    at = x[:, None, :]
    if least:
        return (b <= at).all(axis=2)
    return np.where(a == b, a <= at, a < at).all(axis=2)


def _value(
    rectangles: npt.NDArray,
    mass: npt.NDArray,
    x: npt.NDArray,
    on: str,
    least: bool,
) -> npt.NDArray:
    held = mass > 0
    out = _costs(rectangles[held], x, on, least) @ mass[held]
    # (a sum of all the masses is 1, not 1 less a rounding)
    out = np.clip(np.where(np.abs(out - 1.0) < 1e-12, 1.0, out), 0.0, 1.0)
    return np.where(np.isnan(x).any(axis=1), np.nan, out)


@names_its_missing_bounds
class BivariateTurnbullModel(SerialisableMixin):
    r"""
    The non-parametric maximum likelihood estimate of the joint
    distribution of two lifetimes, from :meth:`BivariateTurnbull.fit`.

    The estimate is a set of rectangles, each with a probability. The data
    do not say where in its rectangle a probability lies, and they can
    leave the probabilities themselves undetermined (``unique`` is then
    ``False``). ``sf`` and ``ff`` give one curve through this set, and
    :meth:`sf_range` the least and greatest values that fit the data
    equally well: read the two together.

    Attributes
    ----------
    lower, upper : numpy.ndarray
        The data, of shape ``(N, 2)``: each lifetime is in ``(lower,
        upper]``, or known exactly where the two are equal.
    n : numpy.ndarray
        The count of each row.
    rectangles : numpy.ndarray
        The places that can hold probability, the maximal intersections
        of the rows, of shape ``(K, 2, 2)``: ``rectangles[k, d]`` is the
        interval ``(lower, upper]`` of series ``d``, or an exact time
        where the two are equal.
    mass : numpy.ndarray
        The probability of each rectangle. Where the data do not determine
        them all, the centre of the set of maxima: the one of them with
        the largest product of masses, which does not depend on the order
        of the rows or on a starting point.
    identified : numpy.ndarray of bool
        Whether the data determine each rectangle's probability.
    unique : bool
        Whether they determine all of them. (Where in its rectangle a
        probability lies is never determined.)
    maximum : str
        ``"verified"`` where no distribution at all has a log-likelihood
        more than ``maximum_gap`` above this one's: the likelihood is
        concave in the probabilities, so its slope at the estimate bounds
        it everywhere. ``"not proven"`` where ``gap`` is at most ``1e-9``
        a unit and that is not shown to within 0.000001 (a very large
        number of units), ``"unverified"`` (with a warning) otherwise.
    maximum_gap : float or None
        The most by which the log-likelihood can be below its maximum, at
        most 0.000001, with the rounding of its own calculation in it;
        ``None`` where it is not proven.
    gap : float
        How far below its maximum the log-likelihood can be, as calculated
        (``maximum_gap`` allows for the rounding too).
    log_likelihood : float
        The log-likelihood reached.
    iters : int
        The steps the search took (0 for a restored model).
    names : tuple of str or None
        The names of the two series, if the data had them.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate import BivariateTurnbull
    >>> xl = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    >>> xr = np.array([[2.0, 2.0], [3.0, 3.0], [4.0, 1.0]])
    >>> model = BivariateTurnbull.fit(xl, c=2, xl=xl, xr=xr)
    >>> model.rectangles.tolist()
    [[[1.0, 2.0], [1.0, 2.0]], [[2.0, 4.0], [0.0, 1.0]]]
    >>> model.mass.round(4)
    array([0.6667, 0.3333])
    >>> model.sf([1.5, 0.0]), model.sf_range([1.5, 0.0]).round(4)
    (np.float64(1.0), array([0.3333, 1.    ]))
    """

    estimator = "Bivariate Turnbull"

    def __init__(
        self,
        lower: npt.NDArray,
        upper: npt.NDArray,
        n: npt.NDArray,
        fit: _Fit,
        names: Any = None,
        max_iter: int = MAX_ITER,
    ) -> None:
        self.lower, self.upper, self.n = lower, upper, n
        self.names = names
        self.max_iter = max_iter
        self.rectangles = fit.rectangles
        self.mass = fit.mass
        self.maximum = fit.maximum
        self.maximum_gap = fit.maximum_gap
        self.iters = fit.iters
        self.gap = float(fit.gap * n.sum())
        with np.errstate(divide="ignore"):
            self.log_likelihood = float(n @ np.log(fit.A @ fit.mass))
        self._face = Face(fit.A, fit.mass, fit.D)
        self.identified = self._face.identified
        self.unique = self._face.unique

    @property
    def c(self) -> npt.NDArray:
        """The censoring flag of each lifetime: 0 exact, 1 right, -1 left
        and 2 interval censored."""
        out = np.full(self.lower.shape, 2)
        out[np.isneginf(self.lower)] = -1
        out[np.isposinf(self.upper)] = 1
        out[self.lower == self.upper] = 0
        return out

    # ------------------------------------------------------------------
    # The estimate

    @keeps_query_shape(point_ndim=1)
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The joint survival :math:`P(T_1 > x_1, T_2 > x_2)` at the points
        ``x``: a pair, or one pair per row. A coordinate of ``-inf``
        leaves the other series' own survival.

        Each probability is counted as lying at the upper end of its
        rectangle, as ``Turnbull`` counts it for one lifetime: of the
        curves the masses allow, this is the highest. :meth:`sf_range`
        gives the lowest too, over every maximum of the likelihood.
        """
        return _value(self.rectangles, self.mass, _points(x), "sf", False)

    @keeps_query_shape(point_ndim=1)
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The joint distribution function :math:`P(T_1 \le x_1, T_2 \le
        x_2)` at the points ``x``, with each probability at the upper end
        of its rectangle as for :meth:`sf`. (Not the complement of
        :meth:`sf`.)
        """
        return _value(self.rectangles, self.mass, _points(x), "ff", True)

    @keeps_query_shape(point_ndim=1)
    def cdf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Alias of :meth:`ff`, the name the copula models use."""
        return self.ff(x)

    @property
    def margins(self) -> list[TurnbullMargin]:
        """
        The two lifetimes' own distributions under the estimate, each with
        ``sf`` and ``ff`` at times and ``sf_range``: the joint survival
        with the other time at ``-inf``.

        They use the pairs, so each can differ from ``Turnbull`` fitted to
        its series alone.
        """
        return [TurnbullMargin(self, d) for d in range(2)]

    def sf_range(self, x: npt.ArrayLike, on: str = "sf") -> npt.NDArray:
        r"""
        The least and the greatest joint survival at the points ``x`` of
        all the distributions that maximise the likelihood.

        Two things the data do not determine are counted: where in its
        rectangle each probability lies, and the probabilities themselves
        where ``unique`` is ``False`` (by linear programming over every
        set of masses that gives each row the probability it has here).
        This is not a confidence bound: it says what the estimate itself
        leaves open, and it does not shrink to a point as the number of
        units grows if the lifetimes are only ever seen in wide intervals.
        :meth:`cb` is the confidence bound.

        Parameters
        ----------
        x : array like
            The points ``(x_1, x_2)``: a pair, or one pair per row.
        on : {'sf', 'ff'}, optional
            The joint survival (default) or the joint distribution
            function.

        Returns
        -------
        numpy array
            ``[least, greatest]``, one row per point.
        """
        on = _check_on(on)
        pts = _points(x)
        flat = pts.reshape(-1, 2)
        ends = [
            np.clip(
                self._face.extremes(
                    _costs(self.rectangles, flat, on, least), not least
                ),
                0.0,
                1.0,
            )
            for least in (True, False)
        ]
        out = np.column_stack(ends)
        out[np.isnan(flat).any(axis=1)] = np.nan
        return out[0] if np.ndim(x) == 1 else out.reshape(pts.shape)

    def mass_range(self) -> npt.NDArray:
        """
        The least and the greatest probability each rectangle can have at
        a maximum of the likelihood, of shape ``(K, 2)``: equal where
        ``identified``.
        """
        out = np.column_stack([self.mass, self.mass])
        at = np.flatnonzero(~self.identified)
        one = np.zeros((len(at), len(self.mass)))
        one[np.arange(len(at)), at] = 1.0
        for j, greatest in enumerate((False, True)):
            out[at, j] = self._face.extremes(one, greatest)
        return np.clip(out, 0.0, 1.0)

    def sf_grid(self, t1: npt.ArrayLike, t2: npt.ArrayLike) -> npt.NDArray:
        """
        The joint survival on a grid: ``out[i, j]`` is
        :math:`P(T_1 > t_1[i], T_2 > t_2[j])`.
        """
        a = np.atleast_1d(np.asarray(t1, dtype=float)).ravel()
        b = np.atleast_1d(np.asarray(t2, dtype=float)).ravel()
        A, B = np.meshgrid(a, b, indexing="ij")
        pts = np.column_stack([A.ravel(), B.ravel()])
        return self.sf(pts).reshape(len(a), len(b))

    # ------------------------------------------------------------------
    # Uncertainty

    @asks_a_bound
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Bootstrap confidence bounds on the joint survival ``sf`` or the
        joint distribution function ``ff`` at the points ``x``.

        The units are resampled, each with both its lifetimes, and the
        estimate refitted to each of ``n_boot`` resamples. Where in its
        rectangle a probability lies is not sampling error, and more units
        do not settle it, so the lower end is a percentile of the refits'
        lowest curves (each probability at the lower end of its rectangle)
        and the upper end of their highest. Where the masses are not
        unique each refit gives those it would report.

        A guide, not an interval known to hold its level: for one lifetime
        seen at one inspection the bootstrap of the non-parametric estimate
        is known to be inconsistent (Sen and Xu 2015), and nothing is known
        for two.

        Parameters
        ----------
        x : array like
            The points ``(x_1, x_2)``: a pair, or one pair per row.
        on : {'sf', 'ff'}, optional
            The joint survival (default) or the joint distribution
            function.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : {'two-sided', 'upper', 'lower'}, optional
            Defaults to two-sided.
        method : {'bootstrap'}, optional
            The kind of bound. ``'wald'`` and ``'lr'`` are refused, saying
            why.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000. A refit takes
            as long as the fit: about 0.05 s at 100 units and 0.3 s at 300.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array
            One row per point holding ``[lower, upper]`` for a two-sided
            bound, else the one bound per point.
        """
        check_alpha_ci(alpha_ci)
        on = _check_on(on)
        if bound not in ("two-sided", "upper", "lower"):
            raise ValueError(
                "'bound' must be 'two-sided', 'upper' or 'lower', not "
                f"{bound!r}."
            )
        check_bound_method(
            self, "cb", method, ("bootstrap",), wald=_NO_WALD, lr=_NO_LR
        )
        n_boot = check_n_boot(n_boot)
        single = np.ndim(x) == 1
        pts = _points(x)
        shape = np.shape(pts)[:-1]
        flat = pts.reshape(-1, 2)
        ends = {
            "two-sided": (True, False),
            "lower": (True,),
            "upper": (False,),
        }[bound]

        def curves(fit: Any) -> npt.NDArray:
            return np.concatenate(
                [
                    _value(fit.rectangles, fit.mass, flat, on, least)
                    for least in ends
                ]
            )

        def refit(resample: Resample) -> _Fit:
            drawn = resample.counts > 0
            return _fit(
                self.lower[drawn],
                self.upper[drawn],
                resample.counts[drawn],
                self.max_iter,
            )

        rs = Resampling(self.n, refit, multinomial=True)
        fits = bootstrap_draws(rs, curves, n_boot, random_state)
        fits.warn(advice="treat the bounds as rough")
        out = percentile_interval(fits.values, alpha_ci, bound, curves(self))
        if bound != "two-sided":
            return out[0] if single else out.reshape(shape)
        Q = len(flat)
        both = np.column_stack([out[:Q, 0], out[Q:, 1]])
        return both[0] if single else both.reshape(shape + (2,))

    # ------------------------------------------------------------------
    # Plotting and saving

    def plot(
        self,
        ax: Any = None,
        t1: npt.ArrayLike | None = None,
        t2: npt.ArrayLike | None = None,
        levels: Any = 10,
        filled: bool = True,
    ) -> Any:
        """
        A contour plot of the joint survival over the two lifetimes.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Draw on this; a new figure by default.
        t1, t2 : array_like, optional
            The grid of each series' times; by default from 0 to its
            largest finite time.
        levels : int or array_like, optional
            The contour levels (matplotlib's ``levels``). Default 10.
        filled : bool, optional
            Filled contours (default) or lines.

        Returns
        -------
        matplotlib Axes
        """
        grid = []
        for d, given in enumerate((t1, t2)):
            if given is None:
                ends = np.concatenate([self.lower[:, d], self.upper[:, d]])
                ends = ends[np.isfinite(ends)]
                last = float(ends.max()) if len(ends) else 1.0
                given = np.linspace(min(0.0, last), max(0.0, last), 101)
            grid.append(given)
        return plot_surface(self, ax, grid[0], grid[1], levels, filled)

    def to_dict(self) -> dict:
        """
        Serialise to a plain dictionary: the data (``lower``, ``upper``,
        ``n``) and the ``rectangles`` with their ``mass``.
        ``surpyval.from_dict`` reads it.
        """
        from surpyval.serialisation import stamp_schema

        out = {
            "parameterization": "bivariate-turnbull",
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "n": self.n.tolist(),
            "rectangles": self.rectangles.tolist(),
            "mass": self.mass.tolist(),
            "max_iter": self.max_iter,
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self.names is not None:
            out["names"] = list(self.names)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> BivariateTurnbullModel:
        """Rebuild the estimate from a :meth:`to_dict` dictionary."""
        from surpyval.serialisation import decode_non_finite

        data = decode_non_finite(dict(model_dict))
        lower = np.asarray(data["lower"], dtype=float)
        upper = np.asarray(data["upper"], dtype=float)
        n = np.asarray(data["n"], dtype=int)
        rectangles = np.asarray(data["rectangles"], dtype=float)
        mass = np.asarray(data["mass"], dtype=float)
        # Which rows hold each rectangle: the rows' slots and the
        # rectangles', over the same times
        slots = to_slots(
            np.concatenate([lower, rectangles[:, :, 0]]),
            np.concatenate([upper, rectangles[:, :, 1]]),
        )
        N = len(lower)
        A = coverage(slots.lo[:N], slots.hi[:N], slots.lo[N:], slots.hi[N:])
        D, gap = certificate(A, n / n.sum(), mass)
        names = data.get("names")
        return cls(
            lower,
            upper,
            n,
            _Fit(
                rectangles,
                A,
                mass,
                D,
                gap,
                0,
                restored_maximum(data),
                restored_gap(data),
            ),
            names=tuple(names) if names is not None else None,
            max_iter=int(data.get("max_iter", MAX_ITER)),
        )

    def __repr__(self) -> str:
        names = self.names or ("series 0", "series 1")
        c = self.c
        kinds = []
        for d in range(2):
            counts = [int(self.n[c[:, d] == k].sum()) for k in (0, -1, 2, 1)]
            kinds.append(
                "{} exact, {} left, {} interval, {} right".format(*counts)
            )
        held = int(np.sum(self.mass > 0))
        free = int(np.sum(~self.identified))
        masses = (
            "determined by the data"
            if self.unique
            else f"{free} not determined by the data (see sf_range)"
        )
        width = max(18, *(len(str(name)) for name in names))
        rows = [
            ("Estimator", self.estimator),
            ("Units", str(int(self.n.sum()))),
            (str(names[0]), kinds[0]),
            (str(names[1]), kinds[1]),
            ("Rectangles", f"{len(self.mass)}, {held} with probability"),
            ("Masses", masses),
            ("Maximum", self.maximum),
        ]
        return "\n".join(
            ["Non-parametric joint survival of two lifetimes"]
            + [f"{key:<{width}} : {value}" for key, value in rows]
        )


class TurnbullMargin:
    """One lifetime's distribution under a :class:`BivariateTurnbullModel`,
    from its ``margins``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate import BivariateTurnbull
    >>> x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    >>> first, second = BivariateTurnbull.fit(x).margins
    >>> first.sf([1.0, 3.5]).round(4)
    array([0.75, 0.25])
    """

    def __init__(self, model: BivariateTurnbullModel, series: int) -> None:
        self._model, self._series = model, series

    def _at(self, x: npt.NDArray) -> npt.NDArray:
        pts = np.full((len(x), 2), -np.inf)
        pts[:, self._series] = x
        return pts

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The survival at the times ``x``, as the joint ``sf`` counts it."""
        return self._model.sf(self._at(np.asarray(x, dtype=float)))

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """The distribution function at the times ``x``."""
        return 1.0 - self._model.sf(self._at(np.asarray(x, dtype=float)))

    def sf_range(self, x: npt.ArrayLike) -> npt.NDArray:
        """``[least, greatest]`` survival at each of the times ``x``, as
        the joint ``sf_range``."""
        times = np.asarray(x, dtype=float)
        out = self._model.sf_range(self._at(times.ravel()))
        return out.reshape(times.shape + (2,))

    def __repr__(self) -> str:
        names = self._model.names or ("series 0", "series 1")
        return f"Survival of {names[self._series]} under the joint estimate"


def _boxes(data: Any) -> tuple[npt.NDArray, npt.NDArray]:
    """The interval ``(lower, upper]`` of every lifetime of a
    ``MultivariateSurpyvalData``, exact where the two are equal."""
    c, x = data.c, data.x
    lower = np.select([c == -1, c == 2], [-np.inf, data.xl], x)
    upper = np.select([c == 1, c == 2], [np.inf, data.xr], x)
    for d in range(2):
        exact = (c[:, d] == 0) & ~np.isfinite(x[:, d])
        if exact.any():
            raise ValueError(
                f"{data._label(d)}: exactly observed values (c=0) must be "
                "finite in 'x'; a lifetime that had not ended by the end of "
                "observation is right censored (c=1)."
            )
        never = np.isposinf(lower[:, d]) | np.isneginf(upper[:, d])
        if never.any():
            raise ValueError(
                f"{data._label(d)} has {int(never.sum())} rows no lifetime "
                "can satisfy (right censored at inf in 'x', or left censored "
                "at -inf). A lifetime nothing is known of is right censored "
                "(c=1) at -inf, or at 0."
            )
    return lower + 0.0, upper + 0.0


def _warn_lines(lower: npt.NDArray, upper: npt.NDArray, n: Any) -> None:
    """Warn of the rows whose box is a line: exact in one series, censored
    in the other. In continuous data each exact time is one row's own, so
    no other row bears on where along its line the probability lies."""
    exact = lower == upper
    line = exact[:, 0] != exact[:, 1]
    if not line.any():
        return
    units = int(n.sum())
    right_only = bool((exact | np.isposinf(upper)).all())
    problem = (
        "for continuous lifetimes the estimate is then inconsistent (it does "
        "not approach the true joint survival as units are added; van der "
        "Laan 1996)"
    )
    if right_only:
        warnings.warn(
            f"{int(n[line].sum())} of the {units} units are exact in one "
            "series and right censored in the other, and nothing is left or "
            f"interval censored: {problem}. Use "
            "surpyval.multivariate.Dabrowska.fit(x, c=c), which is made for "
            "right censoring.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
    alone = np.zeros(len(line), dtype=bool)
    for d in range(2):
        times, which = np.unique(lower[:, d], return_inverse=True)
        shared = np.bincount(which, n * exact[:, d], len(times))
        alone |= line & exact[:, d] & (shared[which] <= n)
    if alone.any():
        warnings.warn(
            f"{int(n[alone].sum())} of the {units} units are exact in one "
            "series, at a time no other unit shares, and censored in the "
            f"other: {problem}. Give those exact times as short intervals "
            "(c=2, with xl and xr), or fit a copula "
            "(surpyval.multivariate.Clayton and the other families).",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


@refuses_fit_bayes(
    "BivariateTurnbull",
    STEP_FUNCTION,
    "Use fit and its bounds; each life alone has a Bayesian fit "
    "(Weibull.fit_bayes, say).",
)
class BivariateTurnbull(ToldApart):
    r"""
    The non-parametric estimate of the joint survival of two lifetimes
    when either may be exact, or left, right or interval censored.

    Two lifetimes of one unit (two components of a machine, a patient's
    two eyes) seen only at inspections are each known to lie between two
    of them. This estimates their joint distribution with no family
    chosen, for the lifetimes or for their dependence: the maximum
    likelihood estimate over every distribution, as ``Turnbull`` is for
    one lifetime.

    Each unit says its pair lies in a rectangle. The estimate puts
    probability on the *maximal intersections*, the places where as many
    of the rectangles as possible overlap, and chooses the probabilities
    that make the data most likely (Betensky and Finkelstein 1999;
    Gentleman and Vandal 2002).

    Notes
    -----
    What the data do not determine is reported, in two parts. *Where* in
    its rectangle a probability lies is never known, as for ``Turnbull``.
    And, unlike one lifetime, the probabilities themselves can be free:
    several sets of them can give every unit the same likelihood. The
    model then has ``unique`` ``False``, a warning says so, ``mass`` is
    the centre of the set, and ``sf_range`` and ``mass_range`` give the
    whole of it.

    With right censoring alone use
    :class:`~surpyval.multivariate.Dabrowska`. This estimate is then
    inconsistent for continuous lifetimes: a unit exact in one series and
    censored in the other is a line, not a rectangle, and no other unit
    says where along it the probability lies (van der Laan 1996). The fit
    warns of such units, with left or interval censoring too, where giving
    the exact times as short intervals is a remedy.

    Truncation is refused. No Kendall's tau is offered: the order of two
    units whose rectangles overlap is not known, nor of any past the last
    inspection, so the estimate does not determine one; a copula's
    ``kendall_tau()`` does by assuming a family.

    References
    ----------
    Betensky, R. A. and Finkelstein, D. M. (1999). A non-parametric maximum
    likelihood estimator for bivariate interval censored data. *Statistics
    in Medicine*, 18, 3089-3100.

    Gentleman, R. and Vandal, A. C. (2002). Nonparametric estimation of the
    bivariate CDF for arbitrarily censored data. *The Canadian Journal of
    Statistics*, 30(4), 557-571.

    van der Laan, M. J. (1996). Efficient estimation in the bivariate
    censoring model and repairing NPMLE. *The Annals of Statistics*, 24(2),
    596-627.

    Sen, B. and Xu, G. (2015). Model based bootstrap methods for interval
    censored data. *Computational Statistics & Data Analysis*, 81.

    Examples
    --------
    Four units, each lifetime seen between two inspections or not yet
    ended at the last (``c`` of 1):

    >>> import numpy as np
    >>> from surpyval.multivariate import BivariateTurnbull
    >>> xl = np.array([[0.0, 2.0], [1.0, 0.0], [2.0, 3.0], [1.0, 1.0]])
    >>> xr = np.array([[2.0, 4.0], [3.0, 2.0], [4.0, 5.0], [2.0, 3.0]])
    >>> c = np.array([[2, 2], [2, 2], [1, 1], [2, 2]])
    >>> model = BivariateTurnbull.fit(xl, c=c, xl=xl, xr=xr)
    >>> model
    Non-parametric joint survival of two lifetimes
    Estimator          : Bivariate Turnbull
    Units              : 4
    series 0           : 0 exact, 0 left, 3 interval, 1 right
    series 1           : 0 exact, 0 left, 3 interval, 1 right
    Rectangles         : 3, 3 with probability
    Masses             : determined by the data
    Maximum            : verified
    >>> model.sf([[1.0, 2.0], [2.0, 2.0]]).round(4)
    array([0.625, 0.25 ])
    """

    _data_kind = "copula"

    @classmethod
    @refuses_other_letters()
    def fit_from_df(
        cls,
        df: Any,
        x_cols: list[str],
        c_cols: list[str] | None = None,
        n_col: str | None = None,
        xl_cols: list[str] | None = None,
        xr_cols: list[str] | None = None,
        tl_cols: list[str] | None = None,
        tr_cols: list[str] | None = None,
        max_iter: int = MAX_ITER,
    ) -> BivariateTurnbullModel:
        """
        Estimate the joint survival from the columns of a
        :class:`pandas.DataFrame`, one row per unit: ``x_cols`` names the
        column of each series' times, ``c_cols`` of each series' censoring
        flags (all exact by default), ``xl_cols`` and ``xr_cols`` of the
        ends of its intervals (read where the flag is 2) and ``n_col`` the
        counts, as the copulas' ``fit_from_df`` does. ``tl_cols`` and
        ``tr_cols``, which name truncation there, are refused.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.multivariate import BivariateTurnbull
        >>> df = pd.DataFrame({"a0": [0.0, 1.0], "a1": [2.0, 3.0],
        ...                    "b0": [0.0, 1.0], "b1": [2.0, 3.0],
        ...                    "ca": [2, 2], "cb": [2, 2]})
        >>> BivariateTurnbull.fit_from_df(
        ...     df, x_cols=["a0", "b0"], c_cols=["ca", "cb"],
        ...     xl_cols=["a0", "b0"], xr_cols=["a1", "b1"],
        ... ).rectangles.tolist()
        [[[1.0, 2.0], [1.0, 2.0]]]
        """
        if tl_cols is not None or tr_cols is not None:
            raise ValueError(_TRUNCATED.format("tl_cols, tr_cols"))
        return fit_from_columns(
            cls,
            locals(),
            read=dict.fromkeys(
                ("x_cols", "xl_cols", "xr_cols"), float_columns
            ),
        )

    @classmethod
    @refuses_other_letters()
    def fit(
        cls,
        x: Any = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        max_iter: int = MAX_ITER,
    ) -> BivariateTurnbullModel:
        r"""
        Estimate the joint survival of two lifetimes with any censoring.

        Parameters
        ----------
        x : array_like, shape (N, 2), or MultivariateSurpyvalData
            The two lifetimes of each unit: an array with a row per unit
            and a column per series, or a list of the two series (as the
            copulas take them), or a
            :class:`~surpyval.multivariate.MultivariateSurpyvalData` with
            two series, when the other data arguments are left out. Not
            read where ``c`` is 2.
        c : array_like, shape (N, 2) or (2,), or int, optional
            The censoring flag of each lifetime: 0 exact, 1 right, -1 left
            and 2 interval censored. One pair, or one flag, applies to
            every row. All exact by default.
        n : array_like, shape (N,), optional
            The count of each row (1 each by default).
        t : array_like, optional
            Truncation, which is refused: see Raises.
        xl, xr : array_like, shape (N, 2), optional
            The ends of the interval :math:`(x_l, x_r]` each lifetime is
            in, where ``c`` is 2.
        max_iter : int, optional
            The most steps the search takes. Default 200; it usually needs
            20 to 30.

        Returns
        -------
        BivariateTurnbullModel
            The estimate, with ``sf``, ``ff``, ``margins``,
            ``sf_range``, ``cb`` and ``plot``.

        Warns
        -----
        UserWarning
            If the data do not determine the probabilities; if units are
            exact in one series and censored in the other, where the
            estimate is inconsistent for continuous lifetimes (naming
            :class:`~surpyval.multivariate.Dabrowska` where all the
            censoring is right censoring); or if the search stopped before
            its certificate was met.

        Raises
        ------
        ValueError
            If the data do not have exactly two series, or are truncated,
            or the data's own checks fail (see
            ``MultivariateSurpyvalData``).
        """
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        if isinstance(x, MultivariateSurpyvalData):
            if any(v is not None for v in (c, n, t, xl, xr)):
                raise ValueError(
                    "Give either a MultivariateSurpyvalData as 'x' or the "
                    "arrays (x, c, n, xl, xr), not both."
                )
            data = x
        else:
            if c is not None and np.ndim(c) == 0:
                c = np.array([c, c])
            data = MultivariateSurpyvalData(x, c=c, n=n, t=t, xl=xl, xr=xr)
        if data.D != 2:
            raise ValueError(
                f"The bivariate Turnbull estimate is of two lifetimes; the "
                f"data have {data.D} series. Fit it to two at a time, or a "
                "Gaussian or Student-t copula or a vine to all of them "
                "(surpyval.multivariate.Gaussian, Vine)."
            )
        if np.isfinite(data.t).any():
            raise ValueError(_TRUNCATED.format("t"))
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1
        ):
            raise ValueError(
                "'max_iter' must be a whole number of at least 1; got "
                f"{max_iter!r}."
            )
        lower, upper = _boxes(data)
        counts = np.asarray(data.n).astype(int)
        fit = _fit(lower, upper, counts, int(max_iter))
        model = BivariateTurnbullModel(
            lower,
            upper,
            counts,
            fit,
            names=data.names,
            max_iter=int(max_iter),
        )
        _warn_lines(lower, upper, counts)
        if model.maximum == "unverified":
            warn_unverified(
                "The bivariate Turnbull fit",
                f"the log-likelihood could be {model.gap:.3g} higher after "
                f"{model.iters} steps",
                advice="raise max_iter",
            )
        elif not model.unique:
            free = int(np.sum(~model.identified))
            warnings.warn(
                f"The data do not determine {free} of the {len(model.mass)} "
                "rectangles' probabilities: other values of them fit equally "
                "well, and 'mass', sf and ff are those at the centre of the "
                "set. Read sf_range(x) (and mass_range()) beside them, which "
                "give the least and greatest values over the whole set.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return model
