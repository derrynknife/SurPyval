"""The proportional means model of each cause from counts at inspections:
panel counts with covariates
(:class:`~surpyval.recurrent.PanelCountRegression`) split by failure mode,
as :class:`~surpyval.recurrent.CauseSpecificAndersenGill` splits the events
of known times."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from surpyval._bootstrap import bootstrap_draws, one_end_warning
from surpyval.recurrent.competing_risks._panel_causes import (
    CausePanels,
    cause_panels,
    refuses_data,
)
from surpyval.recurrent.competing_risks.parametric.cause_specific_nhpp import (
    event_labels,
)
from surpyval.recurrent.panel_count import (
    DEGENERATE_RESAMPLE,
    HOW,
    Panel,
    PanelCountConvergenceWarning,
    PanelCountRegression,
    boot_bounds,
    check_boot_args,
    check_curve_bound,
    curve_bounds,
    restore_what_it_reached,
    seed_key,
    step_lookup,
)
from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.regression._aliasing import (
    aliased_columns,
    collect_aliased,
    constant_columns,
    covariate_columns,
    describe_columns,
    warn_collected,
)
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    combined_gap,
    combined_maximum,
    maximum_entry,
    no_maximum_refusal,
    quiet_maximum_warnings,
)
from surpyval.utils.no_maximum_proof import Model, raising_direction, rows_of
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_alpha_ci,
    check_option,
    unknown_cause_error,
)
from surpyval.utils.wald_maximum import wald_by_name_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

_NAME = "CauseSpecificPanelCountRegression"


def _refuse_separated(panel: Panel, cause: Any) -> None:
    """Refuse the counts of ``cause`` where a covariate, or a combination of
    them, separates the units that counted an event from units that counted
    none.

    Take coefficients ``d`` and a constant ``a`` with ``a + d'Z`` equal to 0
    for every unit with an event and nowhere above 0. Along them, the
    baseline scaled by ``exp(a)``, a unit's likelihood (or
    pseudo-likelihood) moves through its mean function alone: that of a unit
    with an event stays as it is, and that of a unit with none, which is
    ``exp`` of minus it, or of minus its values at the inspections, rises.
    So no coefficients are the best. (Units whose counts separate only by
    the times of their inspections are left to the fit, which warns.)"""
    if not refusal_wanted() or run_offs_are_kept():
        return
    assert panel.Z is not None
    centred = panel.Z - panel.Z.mean(axis=0)
    aliased = aliased_columns(
        centred.T @ centred, panel.Z, constant_columns(panel.Z)
    )
    columns = np.setdiff1d(np.arange(panel.Z.shape[1]), aliased)
    seen = np.unique(
        np.column_stack([panel.total > 0, panel.Z[:, columns]]), axis=0
    )
    until = np.where(seen[:, 0] == 1, 1.0, np.inf)
    moved = raising_direction(
        Model(True, False),
        rows_of(np.ones(len(seen)), until, seen[:, 1:]),
        False,
    )
    if moved is None:
        return
    off = columns[np.flatnonzero(moved)]
    raise NoFiniteMaximumError(
        no_maximum_refusal(
            _NAME,
            f"it keeps rising as the coefficient{'s' if off.size > 1 else ''} "
            f"of covariate column(s) {describe_columns(off)} of Z for cause "
            f"{cause!r} run{'' if off.size > 1 else 's'} off (a covariate "
            "separates the units that counted an event of that cause from "
            "those that counted none, as a group of units with none does)",
            "Merge the group with another, leave the covariate out, or fit "
            "CauseSpecificPanelCountMCF to each group",
        )
    )


@refuses_fit_bayes(
    "CauseSpecificPanelCountRegression",
    NO_FINITE_BASELINE,
    "Use ProportionalIntensityNHPP.fit_bayes on one cause's counts, which "
    "has a parametric baseline and takes counts between inspections.",
)
@names_its_missing_bounds
class CauseSpecificPanelCountRegression(SerialisableMixin):
    r"""
    The proportional means model of each cause (failure mode) from panel
    counts: events seen only as counts at each unit's own inspections,
    each count split by cause, and covariates that scale each cause's
    mean number of events by its own factor,

    .. math::
        E[N_k(t) \mid Z] = \Lambda_{0k}(t)\, e^{\beta_k' Z},

    with every cause's baseline :math:`\Lambda_{0k}` left unspecified.

    Each cause is fitted by :class:`~surpyval.recurrent.PanelCountRegression`
    to its own counts, at the same inspections. The working likelihood and
    pseudo-likelihood of all the counts are a term for each cause and none
    for two of them, so those are the fits of all the causes together, and
    they do not assume that the causes are independent. The fitted
    per-cause models are in ``models[event]`` (their ``param_cb`` bounds a
    cause's coefficient); the methods here take the cause as ``event``
    after the covariates ``Z``, and ``total_`` in front sums over the
    causes. The counts added over the causes do not follow a proportional
    means model unless every cause has the same coefficients, so
    :meth:`total_cif` is not ``PanelCountRegression`` of them.

    What the causes share is the units: a unit's counts of different
    causes are correlated, by whatever makes one unit worse than another.
    So the bounds on the total (:meth:`total_cif_cb`) are from resampling
    whole units, each with its counts of every cause, and so must be those
    of any contrast between causes: :meth:`bootstrap` gives every cause's
    refit to each resample.

    Call ``CauseSpecificPanelCountRegression.fit`` (or ``fit_from_df``);
    it returns a fitted instance.

    Attributes
    ----------
    event_types : list
        The causes, in a fixed order.
    models : dict
        Each cause's fitted ``PanelCountRegression``.
    how : str
        The estimator, ``"pseudo"`` or ``"MLE"``.

    Examples
    --------
    Six pumps, three of them in harsh service, with the seal and motor
    failures found at each inspection counted apart:

    >>> from surpyval.recurrent import CauseSpecificPanelCountRegression
    >>> i = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] * 2
    >>> x = [4, 9, 3, 9, 5, 9, 4, 9, 2, 9, 6, 9] * 2
    >>> harsh = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 2
    >>> e = ["seal"] * 12 + ["motor"] * 12
    >>> n = [1, 0, 0, 1, 1, 1, 2, 1, 0, 3, 2, 2,
    ...      0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 2]
    >>> model = CauseSpecificPanelCountRegression.fit(x, harsh, n, i=i, e=e)
    >>> model
    Cause-specific panel-count regression with causes: ['motor', 'seal']
    Estimator: maximum pseudo-likelihood (Wellner-Zhang)
    Data: 6 units, 12 inspections; events counted: 'motor' 7, 'seal' 14
    >>> model.cif(9, [1], "seal").round(3), model.cif(9, [1], "motor").round(3)
    (np.float64(3.267), np.float64(1.349))
    >>> model.total_cif(9, [1]).round(3)
    np.float64(4.615)
    """

    how: str
    event_types: list
    models: dict
    _data: CausePanels
    _Z_rows: npt.NDArray
    _boot: dict

    @classmethod
    @takes_unit
    @refuses_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        how: str = "pseudo",
        init: npt.ArrayLike | None = None,
        unlisted: str = "refuse",
    ) -> CauseSpecificPanelCountRegression:
        """
        Fit each cause's proportional means model to panel counts.

        Parameters
        ----------
        x : array_like
            The inspection times, one row per inspection and cause (all
            positive, from the start of the unit's observation: there is
            no delayed entry, as for ``PanelCountRegression``).
        Z : array_like
            The covariates: one row per row of ``x`` (the same on every
            row of a unit), one column per covariate.
        n : array_like
            The number of events of the row's cause found at the
            inspection since the unit's previous one (or since time 0),
            whole numbers; 0 where none were found.
        i : array_like, optional
            The unit each row belongs to. Defaults to a single unit (which
            cannot estimate a covariate effect: give ``i``).
        e : array_like
            The cause of each row's events, any hashable label. Required.
            A missing cause (``None``, ``NaN``) with ``n = 0`` is an
            inspection that found nothing of any cause; with ``n > 0`` it
            is refused. A cause never found cannot have its covariate
            effects estimated and is refused, and so is one that no unit of
            some group counted (the group's coefficient has no finite
            estimate).
        how : str, optional
            ``"pseudo"`` (the default) or ``"MLE"``.
        init : array_like, optional
            A start for the coefficients, used for every cause. Defaults
            to 0.
        unlisted : str, optional
            What it means that an inspection has no row for a cause:
            ``"refuse"`` (the default) raises an error, ``"zero"`` reads
            the count as 0. See ``CauseSpecificPanelCountMCF.fit``.

        Returns
        -------
        CauseSpecificPanelCountRegression
            The fitted model.

        Examples
        --------
        Each cause's fit is ``PanelCountRegression`` of its own counts:

        >>> from surpyval.recurrent import (
        ...     CauseSpecificPanelCountRegression, PanelCountRegression,
        ... )
        >>> i = [1, 1, 2, 2, 3, 3, 4, 4]
        >>> x = [4, 9, 3, 9, 5, 9, 4, 9]
        >>> z = [0, 0, 0, 0, 1, 1, 1, 1]
        >>> a = [1, 0, 0, 1, 1, 1, 2, 1]
        >>> b = [0, 1, 1, 0, 0, 1, 0, 1]
        >>> model = CauseSpecificPanelCountRegression.fit(
        ...     x + x, z + z, a + b, i=i + i, e=["a"] * 8 + ["b"] * 8
        ... )
        >>> alone = PanelCountRegression.fit(x, z, a, i=i)
        >>> model.models["a"].params == alone.params
        array([ True])
        """
        check_option("how", how, HOW)
        if Z is None:
            raise ValueError(
                "Z is required: the covariates of each row. Without "
                "covariates use CauseSpecificPanelCountMCF."
            )
        data = cause_panels(x, i, n, e, unlisted, Z)
        return cls._from_data(data, how, [init] * len(data.event_types))

    @classmethod
    def _from_data(
        cls, data: CausePanels, how: str, inits: list
    ) -> CauseSpecificPanelCountRegression:
        never = [
            cause
            for cause, panel in zip(data.event_types, data.panels)
            if panel.total.sum() == 0
        ]
        if never:
            raise ValueError(
                "No events of cause(s) {} were counted at any inspection "
                "(n is 0 on every row), so the covariate effects on them "
                "cannot be estimated. Leave the rows of those causes out, "
                "or use CauseSpecificPanelCountMCF, which takes them.".format(
                    ", ".join(repr(cause) for cause in never)
                )
            )
        out = cls()
        out.how = how
        out.event_types = list(data.event_types)
        out.models = {}
        out._data = data
        out._boot = {}
        # (before an aliased column is taken out of the panels)
        raws = [data.raw(k) for k in range(len(data.panels))]
        out._Z_rows = raws[0]["Z"]
        # One aliasing warning for every cause's fit (principle 22): the
        # causes share the units, and so their covariates
        with collect_aliased() as aliased:
            for k, cause in enumerate(out.event_types):
                _refuse_separated(data.panels[k], cause)
                model = PanelCountRegression._fit_checked(
                    data.panels[k], how, inits[k], f" of cause {cause!r}"
                )
                model._raw = raws[k]
                out.models[cause] = model
        warn_collected(aliased, "in the fit of each cause")
        return out

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: str | list[str],
        n_col: str,
        i_col: str | None = None,
        e_col: str | None = None,
        how: str = "pseudo",
        init: npt.ArrayLike | None = None,
        unlisted: str = "refuse",
    ) -> CauseSpecificPanelCountRegression:
        """
        Fit to panel counts held in the columns of a DataFrame, one row
        per inspection and cause: the columns are the arguments of
        :meth:`fit`, ``Z_cols`` one column name or a list of them, which
        then name the coefficients.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import CauseSpecificPanelCountRegression
        >>> wide = pd.DataFrame({
        ...     "pump": [1, 1, 2, 2, 3, 3, 4, 4],
        ...     "month": [4, 9, 3, 9, 5, 9, 4, 9],
        ...     "harsh": [0, 0, 0, 0, 1, 1, 1, 1],
        ...     "seal": [1, 0, 0, 1, 1, 1, 2, 1],
        ...     "motor": [0, 1, 1, 0, 0, 1, 0, 1],
        ... })
        >>> df = wide.melt(
        ...     ["pump", "month", "harsh"], var_name="mode",
        ...     value_name="found",
        ... )
        >>> model = CauseSpecificPanelCountRegression.fit_from_df(
        ...     df, "month", "harsh", "found", i_col="pump", e_col="mode"
        ... )
        >>> model.models["seal"].parameter_names
        ['harsh']
        """
        return fit_from_columns(cls, locals())

    # -- the fit as a whole ------------------------------------------------

    @property
    def _first(self) -> PanelCountRegression:
        return self.models[self.event_types[0]]

    @property
    def x(self) -> npt.NDArray:
        """The distinct inspection times (the same for every cause)."""
        return self._first.x

    @property
    def converged(self) -> bool:
        """Whether every cause's search converged (``False`` too where a
        cause's likelihood has no finite maximum, which the fit warns
        of)."""
        return all(self.models[k].converged for k in self.event_types)

    @property
    def maximum(self) -> str:
        """Whether every cause's fit is the maximum of its working
        likelihood (``surpyval.utils.no_maximum``): the worst of the causes'
        ``maximum``. The likelihood of all the counts is their sum."""
        return combined_maximum(
            self.models[k].maximum for k in self.event_types
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the working log-likelihood of all the counts can be below
        its maximum, where that is proven of every cause's fit;
        otherwise ``None``."""
        return combined_gap(self.models[k] for k in self.event_types)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` that cannot be estimated (the same for
        every cause; their coefficients are ``nan``)."""
        return self._first.aliased

    @property
    def n_covariates(self) -> int:
        """The number of covariates."""
        return self._first.n_covariates

    @property
    def feature_names(self) -> list[str] | None:
        """The covariates' names, as the causes' models have them."""
        return self._first.feature_names

    @feature_names.setter
    def feature_names(self, names: list[str] | None) -> None:
        for cause in self.event_types:
            self.models[cause].feature_names = names

    def _check_cause(self, event: Any) -> None:
        if event not in self.models:
            raise unknown_cause_error(event, self.event_types)

    def coefficients(
        self,
        alpha_ci: float = 0.05,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> pd.DataFrame:
        """
        The coefficient table: one row per cause and covariate.
        ``exp(coef)`` is the ratio of the expected counts of that cause's
        events for one more unit of the covariate; ``se(coef)`` the
        bootstrap standard error and the interval the percentile bootstrap
        one, both from refits to ``n_boot`` resamples of the units (the
        cause's ``models[event].standard_errors`` and ``param_cb``). An
        aliased coefficient is ``nan`` throughout.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        n_boot, random_state : optional
            The number of resamples (1000) and their seed.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, covariate)``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificPanelCountRegression
        >>> i = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] * 2
        >>> x = [4, 9, 3, 9, 5, 9, 4, 9, 2, 9, 6, 9] * 2
        >>> harsh = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 2
        >>> e = ["seal"] * 12 + ["motor"] * 12
        >>> n = [1, 0, 1, 1, 1, 1, 2, 1, 0, 3, 2, 2,
        ...      1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 2]
        >>> model = CauseSpecificPanelCountRegression.fit(
        ...     x, harsh, n, i=i, e=e
        ... )
        >>> table = model.coefficients(n_boot=200, random_state=1)
        >>> table["exp(coef)"].round(2)
        event  covariate
        motor  coef_0       1.0
        seal   coef_0       2.0
        Name: exp(coef), dtype: float64
        """
        check_alpha_ci(alpha_ci)
        check_boot_args(n_boot)
        level = f"{100 * (1 - alpha_ci):g}%"
        tables, events = [], []
        with one_end_warning():
            for cause in self.event_types:
                model = self.models[cause]
                # (one draw of the resamples for the errors and intervals,
                # whatever the seed)
                betas, _ = model.bootstrap(n_boot, random_state)
                bounds = boot_bounds(
                    betas, alpha_ci, "two-sided", ~np.isnan(model.params)
                )
                tables.append(
                    pd.DataFrame(
                        {
                            "coef": model.params,
                            "exp(coef)": np.exp(model.params),
                            "se(coef)": model._spread(betas),
                            "coef lower " + level: bounds[:, 0],
                            "coef upper " + level: bounds[:, 1],
                            "exp(coef) lower " + level: np.exp(bounds[:, 0]),
                            "exp(coef) upper " + level: np.exp(bounds[:, 1]),
                        },
                        index=model.parameter_names,
                    )
                )
                events += [cause] * len(tables[-1])
        stacked = pd.concat(tables)
        stacked.index = pd.MultiIndex.from_arrays(
            [event_labels(events), list(stacked.index)],
            names=["event", "covariate"],
        )
        return stacked

    # -- prediction --------------------------------------------------------

    def cif(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        The expected number of events of cause ``event`` by ``x`` of a
        unit with covariates ``Z``: :math:`\\Lambda_{0k}(x) e^{\\beta_k'
        Z}`, that cause's ``models[event].mcf(x, Z)``.

        Parameters
        ----------
        x : array_like
            The times. NaN before 0 and after the last inspection.
        Z : array_like
            One value per covariate.
        event : hashable
            The cause; one of ``event_types``.
        interp : str, optional
            ``"step"`` (the default) or ``"linear"``, as for
            ``PanelCountMCF.mcf``.
        """
        self._check_cause(event)
        return self.models[event].mcf(x, Z, interp)

    @keeps_query_shape
    def total_cif(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, interp: str = "step"
    ) -> npt.NDArray:
        """
        The expected number of events of any cause by ``x`` of a unit with
        covariates ``Z``: the sum of the causes' :meth:`cif`.
        """
        return np.sum(
            [self.models[k].mcf(x, Z, interp) for k in self.event_types],
            axis=0,
        )

    # -- uncertainty -------------------------------------------------------

    def bootstrap(
        self, n_boot: int = 1000, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Every cause's refit to ``n_boot`` resamples of the units (drawn
        with replacement, each with its counts of every cause): the
        coefficients, an array indexed by resample, cause (in the order of
        ``event_types``) and covariate, and the baseline mean functions,
        indexed by resample, cause and inspection time ``x`` (NaN beyond a
        resample's last inspection).

        One resample gives every cause's refit, so the refits of a
        contrast between causes keep their dependence. In a resample with
        no event of a cause that cause's mean is 0 and its coefficients
        are NaN. A seed (``random_state``) caches the refits.

        Examples
        --------
        A 90% interval on the ratio of the effect of harsh service on
        seal failures to its effect on motor failures:

        >>> import numpy as np
        >>> from surpyval.recurrent import CauseSpecificPanelCountRegression
        >>> i = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] * 2
        >>> x = [4, 9, 3, 9, 5, 9, 4, 9, 2, 9, 6, 9] * 2
        >>> harsh = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 2
        >>> e = ["seal"] * 12 + ["motor"] * 12
        >>> n = [1, 0, 1, 1, 1, 1, 2, 1, 0, 3, 2, 2,
        ...      1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 2]
        >>> model = CauseSpecificPanelCountRegression.fit(
        ...     x, harsh, n, i=i, e=e
        ... )
        >>> betas, _ = model.bootstrap(200, random_state=1)
        >>> ratio = np.exp(betas[:, 1, 0] - betas[:, 0, 0])
        >>> np.nanquantile(ratio, [0.05, 0.95]).round(2)
        array([1.25, 3.4 ])
        """
        check_boot_args(n_boot)
        key = (int(n_boot), seed_key(random_state))
        if key[1] is not None and key in self._boot:
            return self._boot[key]
        models = [self.models[k] for k in self.event_types]
        kept = models[0]._kept

        def refit(panels: list) -> tuple[npt.NDArray, npt.NDArray]:
            if not any(panel.total.sum() for panel in panels):
                raise ValueError(DEGENERATE_RESAMPLE)
            beta = np.full((len(models), kept.size), np.nan)
            base = np.empty((len(models), self.x.size))
            for k, (model, panel) in enumerate(zip(models, panels)):
                if panel.total.sum() == 0:
                    zeros = np.zeros(panel.grid.size)
                    base[k] = step_lookup(panel.grid, zeros, self.x, "step")
                else:
                    beta[k], base[k] = model._refit(panel)
            return beta, base

        fits = bootstrap_draws(
            self._data.resampling(refit), None, n_boot, random_state
        )
        betas = np.full((n_boot, len(models), self.n_covariates), np.nan)
        bases = np.full((n_boot, len(models), self.x.size), np.nan)
        for b, (beta, base) in zip(fits.index, fits.fits):
            betas[b][:, kept] = beta
            bases[b] = base
        fits.warn(
            likelihood=False,
            advice="a covariate took one value, or no events were counted, "
            "in a resample; with so few units the bounds are rough",
        )
        if key[1] is not None:
            self._boot[key] = (betas, bases)
        return betas, bases

    @wald_by_name_needs_a_maximum
    def cif_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any,
        bound: str = "two-sided",
        interp: str = "step",
        *,
        alpha_ci: float = 0.05,
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Percentile bootstrap bounds on the expected number of events of
        cause ``event`` by ``x`` of a unit with covariates ``Z``
        (:meth:`cif`), from refits to resamples of the units:
        ``PanelCountRegression.mcf_cb`` of that cause's counts.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            One value per covariate.
        event : hashable
            The cause; one of ``event_types``.
        bound : str, optional
            ``"two-sided"`` (the default; columns ``[lower, upper]``),
            ``"lower"`` or ``"upper"``.
        interp : str, optional
            ``"step"`` or ``"linear"``, as for :meth:`cif`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Defaults to 0.05.
        n_boot, random_state : optional
            The number of resamples (1000) and their seed.
        method : ('bootstrap',), str, optional
            The kind of bound, the percentile bootstrap. ``'wald'`` and
            ``'lr'`` are refused, for the reasons
            ``PanelCountRegression.mcf_cb`` gives, with a ``ValueError``
            that says what to use instead.

        Returns
        -------
        numpy array
            The bound(s) at each ``x``.
        """
        check_alpha_ci(alpha_ci)
        self._check_cause(event)
        check_curve_bound(self, "cif_cb", method, bound, interp, alpha_ci)
        return self.models[event].mcf_cb(
            x,
            Z,
            bound,
            interp,
            alpha_ci=alpha_ci,
            n_boot=n_boot,
            random_state=random_state,
        )

    @keeps_query_shape
    @wald_by_name_needs_a_maximum
    def total_cif_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        bound: str = "two-sided",
        interp: str = "step",
        *,
        alpha_ci: float = 0.05,
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Percentile bootstrap bounds on the expected number of events of
        any cause (:meth:`total_cif`). The units are resampled with their
        counts of every cause, and the causes' refits to each resample
        added, so the bounds hold whatever the dependence between the
        causes within a unit; adding the causes' own bounds, or their
        variances, would not. The arguments are those of :meth:`cif_cb`,
        without ``event``. With one cause they are its own bounds.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificPanelCountRegression
        >>> i = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] * 2
        >>> x = [4, 9, 3, 9, 5, 9, 4, 9, 2, 9, 6, 9] * 2
        >>> harsh = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] * 2
        >>> e = ["seal"] * 12 + ["motor"] * 12
        >>> n = [1, 0, 1, 1, 1, 1, 2, 1, 0, 3, 2, 2,
        ...      1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 2]
        >>> model = CauseSpecificPanelCountRegression.fit(
        ...     x, harsh, n, i=i, e=e
        ... )
        >>> model.total_cif(9, [1]).round(1)
        np.float64(5.0)
        >>> model.total_cif_cb(9, [1], n_boot=200, random_state=1).round(1)
        array([4. , 6.7])
        """
        check_alpha_ci(alpha_ci)
        check_curve_bound(
            self, "total_cif_cb", method, bound, interp, alpha_ci
        )
        z = self._first._Z(Z)
        betas, bases = self.bootstrap(n_boot, random_state)
        # An aliased coefficient is taken as 0, and so is that of a cause
        # with no event in the resample, whose baseline is 0
        ratio = np.exp(np.nan_to_num(betas) @ z)
        draws = np.sum(bases * ratio[:, :, None], axis=1)
        return curve_bounds(self.x, draws, x, alpha_ci, bound, interp)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict. The data
        are stored (with the fitted coefficients), so the reloaded model
        gives every estimate and bootstrap bound as the original.
        """
        out = {"model": _NAME, "how": self.how, **self._data.to_dict()}
        out["Z"] = self._Z_rows.tolist()
        # An aliased coefficient (nan) is stored as null
        out["params"] = [
            [float(b) if np.isfinite(b) else None for b in m.params]
            for m in (self.models[k] for k in self.event_types)
        ]
        if self.feature_names is not None:
            out["feature_names"] = [str(v) for v in self.feature_names]
        out["cause_maximum"] = [
            maximum_entry(m.maximum, m.maximum_gap)
            for m in (self.models[k] for k in self.event_types)
        ]
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificPanelCountRegression:
        """Rebuild the model from :meth:`to_dict`, refitting from the
        stored coefficients."""
        require_model_tag(
            model_dict, _NAME, "a cause-specific panel-count regression"
        )
        check_option("how", model_dict["how"], HOW)
        inits = [
            [np.nan if b is None else b for b in row]
            for row in model_dict["params"]
        ]
        with (
            ignoring_warnings(PanelCountConvergenceWarning),
            quiet_maximum_warnings(),
            covariate_columns(model_dict.get("feature_names")),
        ):
            out = cls._from_data(
                CausePanels.from_dict(model_dict, model_dict["Z"]),
                model_dict["how"],
                inits,
            )
        for k, saved in zip(
            out.event_types, model_dict.get("cause_maximum", [])
        ):
            restore_what_it_reached(out.models[k], saved)
        return out

    def __repr__(self) -> str:
        what = {
            "MLE": "maximum likelihood",
            "pseudo": "maximum pseudo-likelihood",
        }[self.how]
        return (
            "Cause-specific panel-count regression with causes: "
            f"{self.event_types}\n"
            f"Estimator: {what} (Wellner-Zhang)\n" + self._data.describe()
        )
