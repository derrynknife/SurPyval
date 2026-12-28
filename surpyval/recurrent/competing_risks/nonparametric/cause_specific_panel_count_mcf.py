"""The mean cumulative function of each cause from counts at inspections:
panel counts (:class:`~surpyval.recurrent.PanelCountMCF`) split by failure
mode, as :class:`~surpyval.recurrent.CauseSpecificMCF` splits the events of
known times."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import bootstrap_draws
from surpyval.recurrent.competing_risks._panel_causes import (
    CausePanels,
    cause_panels,
    refuses_data,
)
from surpyval.recurrent.competing_risks.nonparametric.cause_specific_mcf import (  # noqa: E501
    finish_cause_plot,
    plot_cause,
    plotting_axes,
)
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.panel_count import (
    HOW,
    INTERP,
    PanelCountMCF,
    check_boot_args,
    check_curve_bound,
    curve_bounds,
    restore_what_it_reached,
    seed_key,
    step_lookup,
    warn_unconverged,
)
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.utils.certain import asks_a_bound
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    combined_gap,
    combined_maximum,
    maximum_entry,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option, unknown_cause_error
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

_NAME = "CauseSpecificPanelCountMCF"


@refuses_fit_bayes(
    "CauseSpecificPanelCountMCF",
    STEP_FUNCTION,
    "Use the fit_bayes of an intensity model on one cause's counts: "
    "CrowAMSAA.fit_bayes, say.",
)
@names_its_missing_bounds
class CauseSpecificPanelCountMCF(SerialisableMixin):
    r"""
    The non-parametric mean cumulative function (MCF) of each cause
    (failure mode) from panel counts: events seen only as counts at each
    unit's own inspections, each count split by cause.

    The mean number of events of cause :math:`k` by time :math:`t`,
    :math:`\Lambda_k(t) = E[N_k(t)]`, is estimated by
    :class:`~surpyval.recurrent.PanelCountMCF` from the counts of that
    cause alone, for every cause at the same inspections. Nothing is lost
    by that: with :math:`n_{ijk}` the count of cause :math:`k` at unit
    :math:`i`'s :math:`j`-th inspection, the Poisson working likelihood
    (``how="MLE"``) of all the counts is

    .. math::
        \sum_k \Big[ \sum_{i,j} n_{ijk} \log\big(\Lambda_k(t_{ij}) -
        \Lambda_k(t_{i,j-1})\big) - \sum_i \Lambda_k(t_{iJ_i}) \Big],

    a term for each cause and none for two of them, and so is the
    pseudo-likelihood (``how="pseudo"``). The estimates do not assume that
    the causes are independent: each is consistent for its cause's mean
    whatever the dependence, as long as the inspection times do not
    depend on the counts.

    What the causes share is the units. A unit that has many events of
    one cause may have many (or few) of another, so the bounds on the
    total (:meth:`total_mcf_cb`) are from resampling whole units, each
    with its counts of every cause, and so must be those of any contrast
    between causes: :meth:`bootstrap` gives every cause's refit to each
    resample.

    The total, :meth:`total_mcf`, is the sum of the causes' MCFs. Where
    every unit is inspected at the same times it is ``PanelCountMCF`` of
    the counts added over the causes. Otherwise it can differ from it
    (both estimate the same mean): each fit makes its own estimate
    non-decreasing, and the sum of the causes' is not that of their sum.

    Call ``CauseSpecificPanelCountMCF.fit`` (or ``fit_from_df``); it
    returns a fitted instance.

    Attributes
    ----------
    event_types : list
        The causes, in a fixed order.
    models : dict
        Each cause's fitted ``PanelCountMCF``.
    how : str
        The estimator, ``"MLE"`` or ``"pseudo"``.

    Examples
    --------
    Three pumps, each inspected at its own times, with the seal and motor
    failures found since the inspection before counted apart. The second
    inspection of pump 1 found nothing: one row, with no cause.

    >>> from surpyval.recurrent import CauseSpecificPanelCountMCF
    >>> i = [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    >>> x = [2, 2, 5, 9, 9, 3, 3, 8, 8, 4, 4, 9, 9]
    >>> e = ["seal", "motor", None, "seal", "motor", "seal", "motor",
    ...      "seal", "motor", "seal", "motor", "seal", "motor"]
    >>> n = [1, 0, 0, 1, 1, 1, 0, 2, 0, 0, 1, 2, 0]
    >>> model = CauseSpecificPanelCountMCF.fit(x, n, i=i, e=e, how="pseudo")
    >>> model
    Cause-specific panel-count MCF with causes: ['motor', 'seal']
    Estimator: maximum pseudo-likelihood (isotonic regression)
    Data: 3 units, 7 inspections; events counted: 'motor' 2, 'seal' 7
    >>> model.mcf([5, 9], "seal").round(4)
    array([1.    , 2.3333])
    >>> model.total_mcf([5, 9]).round(4)
    array([1.3333, 3.3333])
    """

    how: str
    event_types: list
    models: dict
    _data: CausePanels
    _boot: dict

    @classmethod
    @takes_unit
    @refuses_data
    def fit(
        cls,
        x: npt.ArrayLike,
        n: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        how: str = "MLE",
        unlisted: str = "refuse",
    ) -> CauseSpecificPanelCountMCF:
        """
        Estimate each cause's mean cumulative function from panel counts.

        Parameters
        ----------
        x : array_like
            The inspection times, one row per inspection and cause,
            measured from the start of the unit's observation (all
            positive). Every unit's counts start at time 0, as for
            ``PanelCountMCF``: there is no delayed entry. A unit never
            inspected has no rows and says nothing.
        n : array_like
            The number of events of the row's cause found at the
            inspection, whole numbers: those since the unit's previous
            inspection, or since time 0 at its first. 0 where none were
            found.
        i : array_like, optional
            The unit each row belongs to. Defaults to a single unit.
        e : array_like
            The cause of each row's events, any hashable label. Required.
            A missing cause (``None``, ``NaN``) with ``n = 0`` is an
            inspection that found nothing of any cause, which needs no
            other row; with ``n > 0`` the events' cause is unknown, and
            the row is refused.
        how : str, optional
            ``"MLE"`` (the default) for the maximum likelihood
            estimator, or ``"pseudo"`` for the maximum pseudo-likelihood
            (isotonic regression) estimator.
        unlisted : str, optional
            What it means that an inspection has no row for a cause.
            ``"refuse"`` (the default) raises an error, as a forgotten
            row would otherwise become a count of 0; ``"zero"`` reads it
            as 0 (a log that lists only what was found, every cause having
            been looked for at every inspection in it). An inspection
            that found nothing at all still needs its row.

        Returns
        -------
        CauseSpecificPanelCountMCF
            The fitted estimates. A cause that was looked for and never
            found (every ``n`` 0) has an MCF of 0.

        Examples
        --------
        A log that lists only what was found, with a row for the
        inspection that found nothing (unit 2 at 6):

        >>> from surpyval.recurrent import CauseSpecificPanelCountMCF
        >>> model = CauseSpecificPanelCountMCF.fit(
        ...     x=[6, 12, 12, 6, 12],
        ...     n=[1, 2, 1, 0, 1],
        ...     i=[1, 1, 1, 2, 2],
        ...     e=["wear", "wear", "crack", None, "wear"],
        ...     unlisted="zero",
        ... )
        >>> model.mcf([6, 12], "wear"), model.mcf([6, 12], "crack")
        (array([0.5, 2. ]), array([0. , 0.5]))
        """
        check_option("how", how, HOW)
        return cls._from_data(cause_panels(x, i, n, e, unlisted), how)

    @classmethod
    def _from_data(
        cls, data: CausePanels, how: str
    ) -> CauseSpecificPanelCountMCF:
        out = cls()
        out.how = how
        out.event_types = list(data.event_types)
        out.models = {}
        out._data = data
        out._boot = {}
        for k, cause in enumerate(out.event_types):
            model = PanelCountMCF._from_panel(data.panels[k], how)
            model._raw = data.raw(k)
            if not model.converged:
                warn_unconverged(
                    f"The likelihood estimate of the MCF of cause {cause!r}"
                )
            out.models[cause] = model
        return out

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        n_col: str,
        i_col: str | None = None,
        e_col: str | None = None,
        how: str = "MLE",
        unlisted: str = "refuse",
    ) -> CauseSpecificPanelCountMCF:
        """
        Fit to panel counts held in the columns of a DataFrame, one row
        per inspection and cause: the columns are the arguments of
        :meth:`fit`. (A table with a column of counts for each cause is
        put in this form by ``DataFrame.melt``.)

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import CauseSpecificPanelCountMCF
        >>> wide = pd.DataFrame({
        ...     "pump": ["A", "A", "B", "B"],
        ...     "hours": [500, 1000, 700, 1000],
        ...     "seal": [0, 2, 1, 1],
        ...     "motor": [1, 0, 0, 0],
        ... })
        >>> df = wide.melt(
        ...     ["pump", "hours"], var_name="mode", value_name="found"
        ... )
        >>> model = CauseSpecificPanelCountMCF.fit_from_df(
        ...     df, "hours", "found", i_col="pump", e_col="mode"
        ... )
        >>> model.mcf(1000, "seal"), model.mcf(1000, "motor")
        (np.float64(2.0), np.float64(0.5))
        """
        return fit_from_columns(cls, locals())

    @property
    def x(self) -> npt.NDArray:
        """The distinct inspection times (the same for every cause)."""
        return self.models[self.event_types[0]].x

    @property
    def converged(self) -> bool:
        """Whether every cause's estimate converged."""
        return all(self.models[k].converged for k in self.event_types)

    @property
    def maximum(self) -> str:
        """Whether every cause's estimate is the maximum of its working
        likelihood (``surpyval.utils.no_maximum``): the worst of the causes'
        ``maximum``. The likelihood of all the counts is their sum."""
        return combined_maximum(
            self.models[k].maximum for k in self.event_types
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the working log-likelihood of all the counts can be below
        its maximum, where that is proven of every cause's estimate;
        otherwise ``None``."""
        return combined_gap(self.models[k] for k in self.event_types)

    def _check_cause(self, event: Any) -> None:
        if event not in self.models:
            raise unknown_cause_error(event, self.event_types)

    # -- the estimates -----------------------------------------------------

    def mcf(
        self, x: npt.ArrayLike, event: Any, interp: str = "step"
    ) -> npt.NDArray:
        """
        The estimated mean cumulative number of events of cause ``event``
        by ``x``.

        Parameters
        ----------
        x : array_like
            The times.
        event : hashable
            The cause; one of ``event_types``.
        interp : str, optional
            ``"step"`` (the default) or ``"linear"``, as for
            ``PanelCountMCF.mcf``.

        Returns
        -------
        numpy array
            The mean at each ``x``; NaN before 0 and after the last
            inspection, where the data say nothing.
        """
        self._check_cause(event)
        return self.models[event].mcf(x, interp)

    @keeps_query_shape
    def total_mcf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        """
        The estimated mean cumulative number of events of any cause by
        ``x``: the sum of the causes' :meth:`mcf`. (It can differ from
        ``PanelCountMCF`` of the counts added over the causes: see the
        class.)
        """
        check_option("interp", interp, INTERP)
        q = np.atleast_1d(np.asarray(x, dtype=float))
        total = np.sum(
            [self.models[k].mcf_hat for k in self.event_types], axis=0
        )
        return step_lookup(self.x, total, q, interp)

    # -- bounds ------------------------------------------------------------

    def bootstrap(
        self, n_boot: int = 1000, random_state: Any = None
    ) -> npt.NDArray:
        """
        Every cause's estimate refitted to ``n_boot`` resamples of the
        units (drawn with replacement, each with its counts of every
        cause): an array indexed by resample, cause (in the order of
        ``event_types``) and inspection time ``x``. A time beyond a
        resample's last inspection is NaN.

        One resample gives every cause's refit, so the refits of a
        contrast between causes keep their dependence. A seed
        (``random_state``) caches the resamples.

        Examples
        --------
        A 90% interval on how many more seal than motor failures a pump
        has by time 9:

        >>> import numpy as np
        >>> from surpyval.recurrent import CauseSpecificPanelCountMCF
        >>> model = CauseSpecificPanelCountMCF.fit(
        ...     x=[4, 4, 9, 9, 3, 3, 9, 9, 5, 5, 9, 9],
        ...     n=[1, 0, 2, 1, 1, 1, 0, 0, 2, 0, 1, 1],
        ...     i=[1] * 4 + [2] * 4 + [3] * 4,
        ...     e=["seal", "motor"] * 6,
        ... )
        >>> draws = model.bootstrap(500, random_state=1)
        >>> more = draws[:, 1, -1] - draws[:, 0, -1]
        >>> np.nanquantile(more, [0.05, 0.95]).round(2)
        array([0.67, 2.  ])
        """
        check_boot_args(n_boot)
        key = (int(n_boot), seed_key(random_state))
        if key[1] is not None and key in self._boot:
            return self._boot[key]
        models = [self.models[k] for k in self.event_types]

        def refit(panels: list) -> npt.NDArray:
            return np.stack([m._refit(p) for m, p in zip(models, panels)])

        fits = bootstrap_draws(
            self._data.resampling(refit), None, n_boot, random_state
        )
        fits.warn(likelihood=False, advice="treat the bounds as rough")
        draws = np.full((n_boot, len(models), self.x.size), np.nan)
        if fits.fits:
            draws[fits.index] = fits.fits
        if key[1] is not None:
            self._boot[key] = draws
        return draws

    def _warn_never_seen(self, causes: list, what: str) -> None:
        """A cause with no event has no event in any resample either: its
        bounds are both 0, which is not a statement of how rare it is."""
        if any(self.models[k].mcf_hat[-1] > 0 for k in causes):
            return
        warnings.warn(
            f"No event of {what} was counted at any inspection, so every "
            "resample's estimate is 0 and the bounds on its mean are "
            "[0, 0]: they do not say how large the mean could be. For an "
            "upper bound, give a constant rate a prior with HPP.fit_bayes "
            "(the counts as intervals, c=2).",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @asks_a_bound
    def mcf_cb(
        self,
        x: npt.ArrayLike,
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
        Percentile bootstrap bounds on the MCF of cause ``event``, from
        refits to resamples of the units: ``PanelCountMCF.mcf_cb`` of that
        cause's counts.

        Parameters
        ----------
        x : array_like
            The times.
        event : hashable
            The cause; one of ``event_types``. The bounds of a cause never
            found are [0, 0], with a warning.
        bound : str, optional
            ``"two-sided"`` (the default; columns ``[lower, upper]``),
            ``"lower"`` or ``"upper"``.
        interp : str, optional
            ``"step"`` or ``"linear"``, as for :meth:`mcf`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Defaults to 0.05.
        n_boot : int, optional
            The number of resamples. Defaults to 1000.
        random_state : optional
            The seed of the resampling.
        method : ('bootstrap',), str, optional
            The kind of bound, the percentile bootstrap. ``'wald'`` and
            ``'lr'`` are refused, for the reasons ``PanelCountMCF.mcf_cb``
            gives, with a ``ValueError`` that says what to use instead.

        Returns
        -------
        numpy array
            The bound(s) at each ``x``.
        """
        check_alpha_ci(alpha_ci)
        self._check_cause(event)
        check_curve_bound(self, "mcf_cb", method, bound, interp, alpha_ci)
        self._warn_never_seen([event], f"cause {event!r}")
        return self.models[event].mcf_cb(
            x,
            bound,
            interp,
            alpha_ci=alpha_ci,
            n_boot=n_boot,
            random_state=random_state,
        )

    @keeps_query_shape
    def total_mcf_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        interp: str = "step",
        *,
        alpha_ci: float = 0.05,
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Percentile bootstrap bounds on the mean number of events of any
        cause (:meth:`total_mcf`). The units are resampled with their
        counts of every cause, and the causes' refits to each resample
        added, so the bounds hold whatever the dependence between the
        causes within a unit; adding the causes' own bounds, or their
        variances, would not. The arguments are those of :meth:`mcf_cb`,
        without ``event``. With one cause they are its own bounds.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificPanelCountMCF
        >>> model = CauseSpecificPanelCountMCF.fit(
        ...     x=[4, 4, 9, 9, 3, 3, 9, 9, 5, 5, 9, 9],
        ...     n=[1, 0, 2, 1, 1, 1, 0, 0, 2, 0, 1, 1],
        ...     i=[1] * 4 + [2] * 4 + [3] * 4,
        ...     e=["seal", "motor"] * 6,
        ... )
        >>> model.total_mcf(9).round(2)
        np.float64(3.33)
        >>> model.total_mcf_cb(9, n_boot=500, random_state=1).round(2)
        array([2., 4.])
        """
        check_alpha_ci(alpha_ci)
        check_curve_bound(
            self, "total_mcf_cb", method, bound, interp, alpha_ci
        )
        self._warn_never_seen(self.event_types, "any cause")
        draws = np.sum(self.bootstrap(n_boot, random_state), axis=1)
        return curve_bounds(self.x, draws, x, alpha_ci, bound, interp)

    def plot(
        self,
        *,
        alpha_ci: float = 0.05,
        plot_bounds: bool = True,
        n_boot: int = 1000,
        random_state: Any = None,
        ax: Any = None,
    ) -> Any:
        """Overlay the MCF of every cause on a single axis, from 0 at time
        0, as ``CauseSpecificMCF.plot`` does.

        With ``plot_bounds`` each cause's pointwise two-sided ``1 -
        alpha_ci`` bounds (:meth:`mcf_cb`, from ``n_boot`` resamples seeded
        by ``random_state``) are drawn in the colour of its MCF. The
        arguments are keyword only.
        """
        check_alpha_ci(alpha_ci)
        ax = plotting_axes(ax)
        x = np.r_[0.0, self.x]
        for cause in self.event_types:
            cb = None
            if plot_bounds:
                cb = self.mcf_cb(
                    x,
                    cause,
                    alpha_ci=alpha_ci,
                    n_boot=n_boot,
                    random_state=random_state,
                )
            plot_cause(ax, x, self.mcf(x, cause), cb, cause)
        return finish_cause_plot(ax, self)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the estimates to a plain, JSON-serialisable dict. The
        data are stored, so the reloaded model gives the estimates and
        their bootstrap bounds exactly as the original.
        """
        out = {"model": _NAME, "how": self.how, **self._data.to_dict()}
        out["cause_maximum"] = [
            maximum_entry(m.maximum, m.maximum_gap)
            for m in (self.models[k] for k in self.event_types)
        ]
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificPanelCountMCF:
        """Rebuild the estimates from :meth:`to_dict`."""
        require_model_tag(model_dict, _NAME, "a cause-specific panel MCF")
        check_option("how", model_dict["how"], HOW)
        out = cls._from_data(
            CausePanels.from_dict(model_dict), model_dict["how"]
        )
        for k, saved in zip(
            out.event_types, model_dict.get("cause_maximum", [])
        ):
            restore_what_it_reached(out.models[k], saved)
        return out

    def __repr__(self) -> str:
        what = {
            "MLE": "maximum likelihood (Wellner-Zhang)",
            "pseudo": "maximum pseudo-likelihood (isotonic regression)",
        }[self.how]
        return (
            f"Cause-specific panel-count MCF with causes: {self.event_types}\n"
            f"Estimator: {what}\n" + self._data.describe()
        )
