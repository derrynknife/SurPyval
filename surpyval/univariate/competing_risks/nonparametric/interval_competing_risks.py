"""The non-parametric estimate of the cumulative incidence functions of
interval-censored competing-risks data (Hudgens, Satten and Longini 2001):
what ``CompetingRisks.fit`` returns when a row is left or interval censored
(or a failure's cause was not recorded, with ``masked="include"``).

The class here is private: it is reached only through ``CompetingRisks``,
whose single public surface it keeps, refusing in plain words what the
estimate cannot give.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval import plotting
from surpyval.serialisation import (
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.labels import label_from_native
from surpyval.univariate.competing_risks.nonparametric import _ic_npmle
from surpyval.univariate.competing_risks.nonparametric.competing_risks import (
    CompetingRisks,
)
from surpyval.utils.certain import asks_a_bound
from surpyval.utils.deprecation import positional_option
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    maximum_entry,
    reached,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import axis_label
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
)
from surpyval.utils.warnings import caller_stacklevel

_CB_ON = ("cif", "sf", "ff", "R", "F")

#: The ``estimator`` of a model fitted by this route.
NPMLE = "NPMLE"


class _IntervalCompetingRisks(CompetingRisks):
    r"""
    Non-parametric competing-risks estimate for interval-censored data: the
    non-parametric maximum-likelihood estimate (NPMLE) of each cause's
    cumulative incidence function (CIF).

    When failures are found at inspections, each unit is known to have
    failed from its cause somewhere between its last good inspection and
    the one that found it failed. The Aalen-Johansen estimate needs each
    failure's time; this estimate takes any mix of exact, right, left and
    interval-censored rows, and failures whose cause was not recorded
    (``masked="include"``). ``CompetingRisks.fit`` uses it when a row is
    left or interval censored (or a failure's cause is masked) and says
    so in ``estimator`` (``"NPMLE"``). For exact and right censored data it
    is the Aalen-Johansen estimate; for one cause it is Turnbull's
    estimate.

    The cumulative incidence of cause :math:`k` is the probability of
    failing from that cause by time :math:`t` while the others still act.
    The estimate puts each cause's probability mass on a set of intervals
    (the innermost intervals of the rows that can hold that cause) and
    chooses the masses that make the data most likely:

    .. math::
        L = \prod_i \Big(\sum_{(k, j) \subseteq \text{row } i}
        p_{kj}\Big)^{n_i},

    a row that failed from cause :math:`k` in :math:`(x_l, x_r]` covering
    cause :math:`k`'s intervals inside it, a row with no recorded cause
    every cause's, and a right-censored row every cause's after
    :math:`x_l` plus the mass of the units still working at the end of
    follow-up (``beyond``). Where in its interval a cause's mass lies is
    not known: the CIF is held at its value at the interval's start and
    rises at its end, as ``Turnbull``'s curve does. See Notes.

    Reached through ``CompetingRisks.fit`` (or ``fit_from_df``); it is a
    ``CompetingRisks``.

    Notes
    -----
    The method is Hudgens, Satten and Longini's (2001) NPMLE of the
    sub-distribution functions, the competing-risks form of Turnbull's
    (1976) estimate; Groeneboom, Maathuis and Wellner (2008) study the
    same maximum likelihood estimate for current-status data. Cause
    :math:`k`'s mass lies on the innermost intervals (Turnbull's maximal
    intersections) of the windows of the rows that can hold it: those that
    failed from cause :math:`k`, those whose cause was not recorded, and the
    right-censored rows. An innermost interval that reaches to infinity is
    covered only by right-censored rows, so its mass, the units not failed
    by the end of follow-up, is not given to any cause (``beyond``); each
    CIF then stops below its limit, as the Aalen-Johansen CIFs stop at
    :math:`1 - S` at the last time.

    The log-likelihood is concave in the masses, so its maximum is unique,
    but the masses at it need not be: with causes not recorded, how the
    mass of an interval two causes share splits between them may not be
    determined by the data. The masses are found by the EM
    (self-consistency) algorithm, accelerated by SQUAREM (Varadhan and
    Roland 2008), and the search stops when the Karush-Kuhn-Tucker
    conditions hold to ``tol``: then the log-likelihood is within
    ``N log(1 + tol)`` of its maximum (``gap`` is the final value).

    The bounds (:meth:`cb`) are by the case bootstrap: the units are
    resampled and the estimate refitted. The NPMLE at a point converges
    more slowly than :math:`\sqrt{n}`, and for current-status data the
    plain bootstrap of it is known not to be consistent (Sen, Banerjee
    and Woodroofe 2010), so the bounds are approximate there.

    References
    ----------
    Hudgens, M. G., Satten, G. A. and Longini, I. M. (2001),
    "Nonparametric maximum likelihood estimation for competing risks
    survival data subject to interval censoring and truncation",
    Biometrics 57, 74-80.

    Groeneboom, P., Maathuis, M. H. and Wellner, J. A. (2008), "Current
    status data with competing risks: consistency and rates of
    convergence of the MLE", Annals of Statistics 36, 1031-1063.

    Turnbull, B. W. (1976), "The empirical distribution function with
    arbitrarily grouped, censored and truncated data", Journal of the
    Royal Statistical Society B 38, 290-295.

    Varadhan, R. and Roland, C. (2008), "Simple and globally convergent
    methods for accelerating the convergence of any EM algorithm",
    Scandinavian Journal of Statistics 35, 335-353.

    Sen, B., Banerjee, M. and Woodroofe, M. (2010), "Inconsistency of
    bootstrap: the Grenander estimator", Annals of Statistics 38,
    1953-1977.
    """

    # The name a refusal of a bound gives this model: the fitter's.
    _bound_label = "CompetingRisks"

    estimator = NPMLE
    #: Each atom's cause index, lower and upper time and mass: cause
    #: ``k``'s CIF rises by ``mass`` at ``upper``. The data say only that
    #: the mass is somewhere in ``(lower, upper]`` (at ``upper`` for an
    #: exact time, ``lower == upper``).
    atom_cause: np.ndarray
    atom_lower: np.ndarray
    atom_upper: np.ndarray
    atom_mass: np.ndarray
    #: The mass of the units not failed by the end of follow-up, not
    #: given to any cause: ``1 - sum_k CIF_k`` after the last interval.
    beyond: float
    #: The maximised log-likelihood, whether the search met ``tol``, the
    #: final Karush-Kuhn-Tucker gap and the iterations taken.
    log_likelihood: float
    converged: bool
    gap: float
    iterations: int
    #: The rows the estimate was fitted to (windows, cause indices with -1
    #: for none recorded, counts), kept for the bootstrap bounds.
    data_xl: np.ndarray
    data_xr: np.ndarray
    data_cause: np.ndarray
    data_n: np.ndarray
    tol: float = 1e-9
    max_iter: int = 10000
    _structure: Any = None

    _ARRAYS = (
        "atom_cause",
        "atom_lower",
        "atom_upper",
        "atom_mass",
        "data_xl",
        "data_xr",
        "data_cause",
        "data_n",
    )

    def __init__(self) -> None:
        self._boot: dict = {}

    # -- fitting -----------------------------------------------------------

    @classmethod
    def _from_rows(
        cls,
        xl: npt.NDArray,
        xr: npt.NDArray,
        cause: npt.NDArray,
        n: npt.NDArray,
        causes: list,
        tol: float,
        max_iter: int,
    ) -> _IntervalCompetingRisks:
        s = _ic_npmle.structure(xl, xr, cause, n, len(causes))
        res = _ic_npmle.fit_masses(s, tol=tol, max_iter=max_iter)
        res, short = _ic_npmle.to_the_maximum(s, res)
        model = cls()
        proven = short <= PROVEN_WITHIN
        model.maximum = reached(bool(res.converged), proven)
        model.maximum_gap = short if proven else None
        model.event_idx_map = {k: i for i, k in enumerate(causes)}
        model.n_event_types = len(causes)
        finite = s.cause >= 0
        order = np.lexsort((s.upper[finite], s.cause[finite]))
        model.atom_cause = s.cause[finite][order].astype(float)
        model.atom_lower = s.lower[finite][order]
        model.atom_upper = s.upper[finite][order]
        model.atom_mass = res.p[finite][order]
        model.beyond = float(res.p[~finite].sum())
        model.log_likelihood = res.loglik
        model.converged = bool(res.converged)
        model.gap = float(res.gap)
        model.iterations = int(res.iterations)
        model.data_xl = np.asarray(xl, dtype=float)
        model.data_xr = np.asarray(xr, dtype=float)
        model.data_cause = np.asarray(cause, dtype=float)
        model.data_n = np.asarray(n, dtype=float)
        model.tol = float(tol)
        model.max_iter = int(max_iter)
        model._structure = s
        return model

    @classmethod
    def _fit_rows(cls, rows: Any, tol: float, max_iter: int) -> Any:
        """The estimate of the rows read by ``read_rows``, warning if the
        search did not converge."""
        model = cls._from_rows(
            rows.xl,
            rows.xr,
            rows.cause,
            rows.n,
            rows.causes,
            tol,
            max_iter,
        )
        if not model.converged:
            warnings.warn(
                "CompetingRisks: the estimate of the interval-censored "
                f"data did not converge to tol={tol} in max_iter="
                f"{max_iter} iterations (the Karush-Kuhn-Tucker gap is "
                f"{model.gap:.3g}) and did not reach a verified maximum of "
                "the likelihood; raise max_iter.",
                stacklevel=caller_stacklevel(),
            )
        return model

    # -- the estimate --------------------------------------------------------

    def _cause_index(self, event: Any) -> int:
        from surpyval.utils import validate_event

        validate_event(self.event_idx_map, event)
        if event is None:
            raise ValueError(
                "Name the cause: cif(x, event) with event one of "
                f"{list(self.event_idx_map)}."
            )
        return self.event_idx_map[event]

    def _cif_from(
        self, mass: npt.NDArray, k: int, x: npt.NDArray
    ) -> npt.NDArray:
        sel = self.atom_cause == k
        up, m = self.atom_upper[sel], mass[sel]
        order = np.argsort(up, kind="stable")
        up, cum = up[order], np.cumsum(m[order])
        idx = np.searchsorted(up, x, side="right")
        out = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0)
        return np.where(np.isnan(x), np.nan, out)

    @keeps_query_shape
    def cif(self, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        """
        The cumulative incidence of cause ``event``: the probability of
        failing from it by ``x``. It rises by each of the cause's masses at
        the upper end of its interval (see ``atom_lower`` /
        ``atom_upper``).
        """
        k = self._cause_index(event)
        q = np.atleast_1d(np.asarray(x, dtype=float))
        return self._cif_from(self.atom_mass, k, q)

    def _ff_from(self, mass: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
        out = np.sum(
            [self._cif_from(mass, k, x) for k in range(self.n_event_types)],
            axis=0,
        )
        # (all the mass, but for the rounding of its sum)
        return np.where(np.abs(out - 1.0) < 1e-13, 1.0, out)

    def _all_causes(self, event: Any) -> None:
        if event is not None:
            raise ValueError(
                "This CompetingRisks was fitted to left- or "
                "interval-censored rows (estimator 'NPMLE'), so it has the "
                "all-cause sf, ff and Hf only (event=None): a cause's net "
                "survival needs the cause-specific hazard, which "
                "interval-censored data do not give without a model. Use "
                "cif(x, event) for a cause's incidence, or "
                "ParametricCompetingRisks."
            )

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """The all-cause failure probability, the sum of the causes'
        cumulative incidences."""
        self._all_causes(event)
        q = np.atleast_1d(np.asarray(x, dtype=float))
        return self._ff_from(self.atom_mass, q)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """The all-cause survival, ``1 - ff``."""
        return 1.0 - self.ff(x, event)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """The all-cause cumulative hazard, ``-log(sf)``."""
        with np.errstate(divide="ignore"):
            return 0.0 - np.log(self.sf(x, event))

    def _not_built(self, what: str, why: str, instead: str) -> ValueError:
        return ValueError(
            f"{what} is not available for a CompetingRisks fitted to left- "
            f"or interval-censored rows (estimator 'NPMLE'): {why}. "
            f"{instead}"
        )

    def hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """Refused: the estimate puts masses on intervals, not a hazard at
        each time."""
        raise self._not_built(
            "hf",
            "the estimate puts each cause's probability on intervals, and "
            "where in an interval it lies is not known, so there is no "
            "hazard at a time",
            "Use cif(x, event) or the all-cause sf / ff / Hf, or "
            "ParametricCompetingRisks for a hazard.",
        )

    def df(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """Refused, as :meth:`hf`."""
        raise self._not_built(
            "df",
            "the estimate puts each cause's probability on intervals, and "
            "where in an interval it lies is not known, so there is no "
            "density at a time",
            "Use innermost_intervals(event) for the masses and where they "
            "lie, or ParametricCompetingRisks for a density.",
        )

    def iif(self, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        """Refused, as :meth:`df`."""
        raise self._not_built(
            "iif",
            "the incidence increments lie somewhere in their intervals, "
            "not at a time",
            "Use innermost_intervals(event) for each cause's masses and "
            "intervals.",
        )

    def set_support(self, lower: float, upper: float) -> Any:
        """Refused: the estimate's intervals already say where it is
        defined."""
        raise self._not_built(
            "set_support",
            "the estimate is held between its intervals' ends, which "
            "say where it is defined",
            "Query cif, sf and ff within the data's windows.",
        )

    def _rmtl_estimate(
        self, event: Any, tau: float, who: str = "the model"
    ) -> tuple[float, float]:
        raise self._not_built(
            f"The restricted mean time lost of {who}",
            "it is the area under the cumulative incidence, which depends "
            "on where in each interval the mass lies, and the data do not "
            "say",
            "Use ParametricCompetingRisks(...).rmtl, or "
            "cif(tau, event) for the probability by tau.",
        )

    def rmtl(
        self,
        event: Any,
        tau: float | None = None,
        alpha_ci: float = 0.05,
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> dict:
        """Refused, whatever the ``method``: the time lost depends on
        where in each interval the mass lies, which the data do not
        say."""
        check_alpha_ci(alpha_ci)
        self._rmtl_estimate(event, 0.0)
        return {}  # pragma: no cover (refused above)

    def innermost_intervals(self, event: Any) -> dict:
        """
        The intervals cause ``event``'s mass lies on, and their masses:
        ``{"lower": ..., "upper": ..., "mass": ...}``, in time order. The
        data say only that each mass is somewhere in ``(lower, upper]``
        (at the time, for an exact time); masses of 0 are intervals the
        estimate could have used but did not.
        """
        k = self._cause_index(event)
        sel = self.atom_cause == k
        return {
            "lower": self.atom_lower[sel].copy(),
            "upper": self.atom_upper[sel].copy(),
            "mass": self.atom_mass[sel].copy(),
        }

    # -- bounds --------------------------------------------------------------

    def _bootstrap(self, n_boot: int, random_state: Any) -> npt.NDArray:
        """``n_boot`` case-bootstrap refits' masses, one row each (cached
        for an integer seed)."""
        from surpyval._bootstrap import (
            Resample,
            Resampling,
            bootstrap_draws,
        )

        key = (
            (int(n_boot), int(random_state))
            if isinstance(random_state, (int, np.integer))
            and not isinstance(random_state, bool)
            else None
        )
        if key is not None and key in self._boot:
            return self._boot[key]
        s = self._structure
        if s is None:
            s = _ic_npmle.structure(
                self.data_xl,
                self.data_xr,
                self.data_cause.astype(np.int64),
                self.data_n,
                self.n_event_types,
            )
            self._structure = s
        finite = s.cause >= 0
        order = np.lexsort((s.upper[finite], s.cause[finite]))

        def refit(resample: Resample) -> Any:
            n = resample.counts.astype(float)
            return _ic_npmle.fit_masses(
                s, n=n, tol=self.tol, max_iter=self.max_iter
            )

        rs = Resampling(s.n, refit, multinomial=True)
        fits = bootstrap_draws(
            rs, lambda res: res.p[finite][order], n_boot, random_state
        )
        fits.warn(likelihood=False, advice="treat the bounds as rough")
        out = fits.values
        if key is not None:
            self._boot[key] = out
        return out

    @asks_a_bound
    def cb(
        self,
        x: npt.ArrayLike,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        n_boot: int | None = None,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Pointwise bootstrap confidence bounds on the cumulative incidence
        of cause ``event`` (``on="cif"``, the default), or on the
        all-cause survival or failure probability (``on="sf"``/``"ff"``,
        ``event=None``).

        The units are resampled with replacement ``n_boot`` times, the
        estimate is refitted to each sample and the bounds are the
        percentiles of the refitted values (the case bootstrap, as
        ``IntervalCoxPH`` offers). The NPMLE at a point converges more
        slowly than root-n, and for current-status data the plain
        bootstrap of it is not consistent, so treat the bounds as
        approximate there (see the class Notes).

        Parameters
        ----------
        x : array_like
            The times.
        event : scalar, optional
            The cause, for ``on="cif"``; ``None`` for ``"sf"``/``"ff"``.
        on : str, optional
            ``"cif"`` (default), ``"sf"`` or ``"ff"`` (``"R"``/``"F"``
            alias them).
        alpha_ci : float, optional
            One minus the confidence level. Defaults to 0.05.
        bound : str, optional
            ``"two-sided"`` (default, ``(n, 2)``), ``"lower"`` or
            ``"upper"`` (one-sided at ``1 - alpha_ci``, ``(n,)``).
        bound_type : str, optional
            Only ``"log-log"`` (the default) is taken: the percentile bounds
            have no scale to choose.
        n_boot : int, optional
            The bootstrap samples. Defaults to 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the resampling. With an int the refits are kept,
            so later calls with the same ``n_boot`` and seed reuse them.
        method : ('bootstrap',), str, optional
            The kind of bound. ``'bootstrap'`` (the default, and the one
            offered) is the percentile bootstrap described above. ``'wald'``
            (with continuously distributed inspection times the NPMLE is not
            root-n normal: Groeneboom, Maathuis and Wellner 2008) and
            ``'lr'`` (no likelihood-ratio limit is known for it) are
            refused, with a ``ValueError`` that says what to use instead.

        Returns
        -------
        ndarray
            The bounds.

        Examples
        --------
        >>> from surpyval import CompetingRisks
        >>> import numpy as np
        >>> x = [[0, 2], [0, 2], [2, 4], [2, 4], [4, 6],
        ...      [4, 6], [6, 8], [8, 10], [10, np.inf], [10, np.inf]]
        >>> e = ["a", "b", "a", "a", "b", "a", "b", "a", None, None]
        >>> model = CompetingRisks.fit(x, e)
        >>> model.cb(4, "a", n_boot=200, random_state=1).round(2)
        array([0. , 0.6])
        """
        check_bound_method(
            self,
            "cb",
            method,
            ("bootstrap",),
            wald=(
                "with continuously distributed inspection times the NPMLE "
                "of a cumulative incidence converges at n^(1/3) to a "
                "non-normal limit (Groeneboom, Maathuis and Wellner 2008), "
                "so no variance gives a Wald interval; with inspections on "
                "a fixed grid it is root-n at the grid points, but no "
                "variance estimator of it is built"
            ),
            lr=(
                "no likelihood-ratio limit is known for the NPMLE of a "
                "cumulative incidence; the one known is for a single "
                "distribution from current-status data with continuously "
                "distributed inspection times (Banerjee and Wellner 2001)"
            ),
        )
        check_option("on", on, _CB_ON)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        bound_type = self._scale_name("cb", bound_type)
        if bound_type != "log-log":
            raise ValueError(
                f"bound_type={bound_type!r} is not taken by a CompetingRisks "
                "fitted to left- or interval-censored rows (estimator "
                "'NPMLE'): its bounds are the bootstrap's percentiles, "
                "which have no scale to choose. Leave bound_type out."
            )
        if n_boot is None:
            n_boot = 1000
        if (
            isinstance(n_boot, bool)
            or not float(n_boot).is_integer()
            or n_boot < 2
        ):
            raise ValueError(
                f"n_boot must be a whole number of at least 2; got {n_boot!r}"
            )
        on = {"R": "sf", "F": "ff"}.get(on, on)
        q = np.atleast_1d(np.asarray(x, dtype=float))
        if on == "cif":
            k = self._cause_index(event)
        else:
            self._all_causes(event)
        from surpyval._bootstrap import percentile_interval

        masses = self._bootstrap(int(n_boot), random_state)
        if on == "cif":
            draws = np.array([self._cif_from(m, k, q) for m in masses])
            point = self._cif_from(self.atom_mass, k, q)
        else:
            draws = np.array([self._ff_from(m, q) for m in masses])
            point = self._ff_from(self.atom_mass, q)
        if on == "sf":
            draws, point = 1.0 - draws, 1.0 - point
        out = percentile_interval(
            draws.reshape(len(masses), q.size),
            alpha_ci,
            bound,
            point.reshape(q.size),
        )
        if bound == "two-sided":
            return out.reshape(np.shape(x) + (2,))
        return out.reshape(np.shape(x))[()]

    # -- plotting ------------------------------------------------------------

    @positional_option(
        "stacked",
        "whether to stack the curves of the causes",
        "the axes 'ax' of a non-parametric model's plot(ax)",
        "stacked=..., or ax=... for the axes",
    )
    def plot(
        self,
        stacked: bool = False,
        ax: Any = None,
        plot_bounds: bool = True,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> Any:
        """
        Plot each cause's cumulative incidence as a step curve, with its
        bootstrap bounds (:meth:`cb`) as a pale band of its colour unless
        ``plot_bounds=False``, as ``CompetingRisks.plot`` draws them.

        Parameters
        ----------
        stacked : bool, optional
            Not taken (``False``): the causes' masses lie in intervals, so
            a stack of them would draw a sum whose steps the data do not
            place.
        ax : matplotlib.axes.Axes, optional
            The axes to draw on; the current axes by default.
        plot_bounds : bool, optional
            Whether to draw the bounds. Defaults to True.
        alpha_ci, n_boot, random_state : optional
            Passed to :meth:`cb` (the seed defaults to 0, so the plot is
            reproducible).
        bound, bound_type : optional
            Only the defaults, ``"two-sided"`` and ``"log-log"``, are taken.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from surpyval import CompetingRisks
        >>> model = CompetingRisks.fit(
        ...     [[0, 2], [1, 3], [2, 4], [3, 5], [4, 6]],
        ...     ["a", "b", "a", "b", "a"],
        ... )
        >>> fig, ax = plt.subplots()
        >>> model.plot(ax=ax, n_boot=50).get_ylabel()
        'Cumulative incidence'
        >>> plt.close(fig)
        """
        check_alpha_ci(alpha_ci)
        if stacked:
            raise self._not_built(
                "plot(stacked=True)",
                "each cause's mass lies somewhere in its intervals, so the "
                "stacked sum's steps are not placed by the data",
                "Plot the causes unstacked (the default), or the all-cause "
                "ff(x) for the total.",
            )
        bound_type = self._scale_name("plot", bound_type)
        if bound != "two-sided" or bound_type != "log-log":
            raise ValueError(
                "plot draws the two-sided bootstrap bounds only for a "
                "CompetingRisks fitted to left- or interval-censored rows; "
                "leave bound and bound_type out, or draw cb(x, event, "
                "bound='lower') yourself."
            )
        if random_state is None:
            random_state = 0
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        ends = self.atom_upper[np.isfinite(self.atom_upper)]
        starts = self.atom_lower[np.isfinite(self.atom_lower)]
        first = min(
            [0.0]
            + ([float(starts.min())] if starts.size else [])
            + ([float(ends.min())] if ends.size else [])
        )
        grid = np.unique(np.concatenate([[first], ends]))
        from surpyval._bootstrap import one_end_warning

        themed = plotting.theme_enabled()
        with one_end_warning():
            for cause in sorted(
                self.event_idx_map, key=lambda k: self.event_idx_map[k]
            ):
                (line,) = ax.step(
                    grid,
                    self.cif(grid, cause),
                    where="post",
                    label=str(cause),
                    color=plotting.next_color(ax),
                    linewidth=plotting.LINE_WIDTH if themed else None,
                )
                if plot_bounds:
                    cb = self.cb(
                        grid,
                        cause,
                        alpha_ci=alpha_ci,
                        n_boot=n_boot,
                        random_state=random_state,
                    )
                    ax.fill_between(
                        grid,
                        cb[:, 0],
                        cb[:, 1],
                        step="post",
                        alpha=plotting.BAND_ALPHA if themed else 0.3,
                        color=line.get_color(),
                        linewidth=0,
                    )
        ax.set_ylim(0, 1)
        if not ax.get_xlabel():
            ax.set_xlabel(axis_label(getattr(self, "unit", None)))
        ax.set_ylabel("Cumulative incidence")
        ax.set_title("Cumulative incidence by cause (interval-censored)")
        plotting.style_axes(ax)
        plotting.style_legend(ax, title="Cause")
        return ax

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the fitted estimate to a plain, JSON-serialisable dict,
        tagged ``"model": "CompetingRisks"`` with ``"estimator": "NPMLE"``:
        the causes, the intervals and masses, the fit's summary and the
        rows (so the reloaded estimate has the bootstrap bounds too). The
        reloaded model reproduces every prediction exactly.
        """

        out: dict = {
            "model": "CompetingRisks",
            "estimator": NPMLE,
            "event_idx_map": [
                [to_native(k), int(v)] for k, v in self.event_idx_map.items()
            ],
            "n_event_types": int(self.n_event_types),
            "beyond": float(self.beyond),
            "_neg_ll": -float(self.log_likelihood),
            "converged": bool(self.converged),
            "gap": float(self.gap),
            "iterations": int(self.iterations),
            "tol": float(self.tol),
            "max_iter": int(self.max_iter),
        }
        for name in self._ARRAYS:
            out[name] = np.asarray(getattr(self, name), dtype=float).tolist()
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        return stamp_schema(out)

    @classmethod
    def _from_npmle_dict(cls, model_dict: dict) -> _IntervalCompetingRisks:
        """Rebuild the estimate from :meth:`to_dict`'s dict (called by
        ``CompetingRisks.from_dict``, which applies the reader's
        checks)."""
        require_model_tag(
            model_dict,
            "CompetingRisks",
            "a competing-risks model",
        )

        out = cls()
        out.event_idx_map = {
            label_from_native(k): int(v)
            for k, v in model_dict["event_idx_map"]
        }
        out.n_event_types = int(model_dict["n_event_types"])
        out.beyond = float(model_dict["beyond"])
        out.log_likelihood = -float(model_dict["_neg_ll"])
        out.converged = bool(model_dict["converged"])
        out.gap = float(model_dict["gap"])
        out.iterations = int(model_dict["iterations"])
        out.tol = float(model_dict["tol"])
        out.max_iter = int(model_dict["max_iter"])
        for name in cls._ARRAYS:
            setattr(out, name, np.array(model_dict[name], dtype=float))
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        return out

    def __repr__(self) -> str:
        causes = list(self.event_idx_map)
        shares = {
            k: float(self.atom_mass[self.atom_cause == i].sum())
            for k, i in self.event_idx_map.items()
        }
        lines = [
            "Competing risks model, interval-censored data (estimator: NPMLE)",
            f"Causes: {causes}",
            "Incidence by the end of follow-up: "
            + ", ".join(f"{k}: {v:.4g}" for k, v in shares.items()),
            f"Not failed by the end of follow-up: {self.beyond:.4g}",
            f"Log-likelihood: {self.log_likelihood:.6g}"
            + ("" if self.converged else " (not converged)"),
        ]
        return "\n".join(lines) + "\n"
