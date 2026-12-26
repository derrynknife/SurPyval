"""
Cause-specific Mean Cumulative Function (MCF) for recurrent events with
competing failure modes.

This is the recurrent-process analogue of the univariate competing-risks
CIF: a single repairable item can experience events of several mutually
exclusive types over time, and we want a separate MCF per type. The
at-risk set is shared across causes (an item is at risk for every cause
until it leaves observation); only the event counts are split by cause.

See ``surpyval.univariate.competing_risks`` for the univariate
(time-to-first-event) competing-risks models.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval import plotting
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.nonparametric.mcf import (
    _MCF_RANGE,
    NonParametricCounting,
    _lawless_nadeau_var,
    _observation_origin,
    count_items,
)
from surpyval.serialisation import (
    Codec,
    Field,
    SerialisableMixin,
    to_native,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
)
from surpyval.univariate.nonparametric._support import (
    SUPPORT,
    check_support,
)
from surpyval.utils.dataframe import as_pandas, fit_from_columns
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.model_data import RecurrentData
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    reject_unsupported_nonparametric,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.units import label_axes, takes_unit
from surpyval.utils.validation import (
    NO_LIKELIHOOD,
    check_bound_method,
    unknown_cause_error,
)
from surpyval.utils.ways_out import names_its_missing_bounds


def _cause_model(data: Any, cause: Any) -> Any:
    """Single-cause ``NonParametricCounting`` for ``cause``: the shared
    Nelson-Aalen estimator on the cause's counts over the shared risk set,
    with the Lawless-Nadeau robust variance of those counts (the per-step
    variance ``from_xrd`` computes ignores each item's covariance across
    steps, so it understates the variance when items differ in their
    rates)."""
    x, r, d = data.to_cause_specific_xrd(cause)
    # ``from_xrd`` is a classmethod, so calling it through the
    # singleton instance binds the class exactly as ``type(...)`` did.
    model = NonParametricCounting.from_xrd(x, r, d)
    # Only this cause's events count; the other causes' events are
    # non-events for it, while each item stays in the (shared) risk set.
    model.var = _lawless_nadeau_var(
        data, x, r, d, counted=label_mask(data.e, cause)
    )
    model.var_jackknife = _lawless_nadeau_var(
        data, x, r, d, counted=label_mask(data.e, cause), jackknife=True
    )
    model.n_items = count_items(data)
    model.origin = _observation_origin(data)
    # Its bootstrap resamples the items of the whole data, and refits
    # this cause's curve to each resample.
    model._bootstrap_source = (data, functools.partial(_cause_curve, cause))
    return model


def _cause_curve(cause: Any, data: Any) -> NonParametricCounting:
    """The MCF of the events of ``cause`` in ``data``, a resample of the
    items, without its variance: 0 throughout where the resample has no
    event of that cause."""
    if data.e is not None and cause in data.event_types:
        x, r, d = data.to_cause_specific_xrd(cause)
    else:
        x, r, d = data.to_xrd()
        d = np.zeros_like(d)
    model = NonParametricCounting.from_xrd(x, r, d)
    model.origin = _observation_origin(data)
    return model


def _native_list(labels: Any) -> list:
    return to_native(list(labels))


def _labels(labels: list) -> list:
    return [label_from_native(v) for v in labels]


def plotting_axes(ax: Any) -> Any:
    """``ax``, or the current axes where it is ``None``."""
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.gcf().gca()
    return ax


def plot_cause(
    ax: Any, x: np.ndarray, mcf: np.ndarray, cb: Any, cause: Any
) -> None:
    """One cause's MCF as a step line on ``ax``, with its two-sided bounds
    ``cb`` (or ``None``) in its colour."""
    (line,) = ax.step(
        x,
        mcf,
        where="post",
        label=str(cause),
        color=plotting.next_color(ax),
        linewidth=plotting.LINE_WIDTH if plotting.theme_enabled() else None,
    )
    if cb is None:
        return
    if plotting.theme_enabled():
        ax.fill_between(
            x,
            cb[:, 0],
            cb[:, 1],
            step="post",
            color=line.get_color(),
            alpha=plotting.BAND_ALPHA,
            linewidth=0,
        )
    else:
        ax.step(
            x,
            cb,
            where="post",
            color=line.get_color(),
            linestyle="--",
            linewidth=0.8,
        )


def finish_cause_plot(ax: Any, model: Any) -> Any:
    """The legend and labels of a plot of ``model``'s causes' MCFs."""
    plotting.style_axes(ax)
    plotting.style_legend(ax, title="Cause")
    label_axes(ax, getattr(model, "unit", None), "Mean cumulative function")
    return ax


@refuses_fit_bayes(
    "CauseSpecificMCF",
    STEP_FUNCTION,
    "Use CauseSpecificNHPP.fit_bayes.",
)
@names_its_missing_bounds
class CauseSpecificMCF(SerialisableMixin):
    """
    Cause-specific Mean Cumulative Function for a recurrent process with
    competing event types.

    The model fits one ``NonParametricCounting`` MCF per event type, sharing
    the at-risk set across causes. Each cause's MCF carries the
    Lawless-Nadeau robust variance of that cause's events (the other
    causes' events count as non-events for it), as the overall MCF does.
    Access the per-cause models through ``self.models[cause]`` or use the
    convenience methods below.

    Examples
    --------
    Two pumps, each repaired for seal or motor failures and observed to
    times 10 and 12 (the ``c=1`` rows, which have no event type):

    >>> from surpyval.recurrent import CauseSpecificMCF
    >>> x = [2, 5, 7, 10, 3, 4, 8, 12]
    >>> i = [1, 1, 1, 1, 2, 2, 2, 2]
    >>> c = [0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["seal", "motor", "seal", None, "seal", "seal", "motor", None]
    >>> model = CauseSpecificMCF.fit(x, i=i, c=c, e=e)
    >>> model
    Cause-specific MCF with causes: ['motor', 'seal']

    The mean number of seal repairs per pump by times 4 and 10:

    >>> model.mcf([4, 10], "seal")
    array([1.5, 2. ])
    """

    #: ``tr`` is an argument of the fits only to be refused where finite
    _refuses_right_truncation = True

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    # Populated by the fit classmethods; declared for the type checker.
    df: Any
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    event_types: list
    models: dict
    x: np.ndarray
    r: np.ndarray
    #: The ``(lower, upper)`` interval the MCFs are defined on, set by
    #: :meth:`set_support`; ``None`` (the default) when it has not been set.
    support: tuple[float, float] | None = None

    def __repr__(self) -> str:
        return (
            f"Cause-specific MCF with causes: {self.event_types}"
            + notes_text(self)
        )

    # -- serialisation -----------------------------------------------------

    _model_tag = "CauseSpecificMCF"
    _model_kind = "a cause-specific MCF"
    _dict_notes = """
        The list of event types and each cause's per-cause MCF estimate.
    """
    _fields = (
        # JSON writes a tuple label as a list; it is read back as a tuple.
        Field("event_types", Codec(_native_list, _labels)),
        Field(
            "models",
            get=lambda model: [
                model.models[cause].to_dict() for cause in model.event_types
            ],
            restore=lambda model, d: setattr(
                model,
                "models",
                {
                    cause: NonParametricCounting.from_dict(sub)
                    for cause, sub in zip(model.event_types, d["models"])
                },
            ),
        ),
        SUPPORT,
    )

    def set_support(self, lower: float, upper: float) -> CauseSpecificMCF:
        """
        Give every cause's MCF the explicit support ``[lower, upper]``.

        Each cause's :meth:`mcf` and :meth:`mcf_cb` are then 0 from
        ``lower`` to the origin (where observation begins), the value at
        the last observed time from there to ``upper``, and NaN outside
        them, instead of NaN before the origin and after the last observed
        time; see ``NonParametricCounting.set_support``. The bounds are
        kept by ``to_dict``.

        Parameters
        ----------
        lower : float
            The lower end of the support; at most the origin.
        upper : float
            The upper end; at least the last observed time, and above
            ``lower``.

        Returns
        -------
        CauseSpecificMCF
            The model itself, so the call can be chained.

        Raises
        ------
        ValueError
            If a bound is NaN or not a number, ``lower`` is not below
            ``upper``, or the bounds do not contain ``[origin, last]``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificMCF
        >>> x = [2, 5, 7, 10, 3, 4, 8, 12]
        >>> i = [1, 1, 1, 1, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["seal", "motor", "seal", None, "seal", "seal", "motor", None]
        >>> model = CauseSpecificMCF.fit(x, i=i, c=c, e=e)
        >>> model.mcf([-1, 4, 15], "seal")
        array([nan, 1.5, nan])
        >>> model.set_support(-5, 20).mcf([-10, -1, 4, 15, 25], "seal")
        array([nan, 0. , 1.5, 2. , nan])
        """
        # The causes share the risk set, so their grids and origins agree;
        # checked against their union all the same.
        models = [self.models[cause] for cause in self.event_types]
        support = check_support(
            lower,
            upper,
            min(m._origin() for m in models),
            max(float(m.x.max()) for m in models),
            _MCF_RANGE,
        )
        for model in models:
            model.support = support
        self.support = support
        return self

    def mcf(
        self, x: ArrayLike, event: Any, interp: str = "step"
    ) -> np.ndarray:
        """Cause-specific MCF evaluated at ``x`` for the event type
        ``event`` (see ``NonParametricCounting.mcf``, and
        :meth:`set_support` for its values outside the data)."""
        return self._model(event).mcf(x, interp=interp)

    def mcf_cb(
        self, x: ArrayLike, event: Any, *, method: str = "wald", **kwargs: Any
    ) -> Any:
        """Confidence bounds on the cause-specific MCF for the event type
        ``event``; ``kwargs`` are those of
        ``NonParametricCounting.mcf_cb``, and so is ``method``:
        ``'wald'`` (the default) is its Wald interval, by default with the
        cause's jackknife variance and Student's t on the items less one
        (``variance='robust'``: the Lawless-Nadeau variance with the
        normal quantile); ``'bootstrap'``
        the case bootstrap's percentile interval, the items (with all
        their rows, of every cause) drawn with replacement and the
        cause's MCF refitted to each resample (Cook and Lawless 2007,
        section 3.7), which a model restored without its data refuses,
        naming ``'wald'``; ``'lr'`` (the estimate is non-parametric,
        with no likelihood to profile) is refused, with a
        ``ValueError`` that says what to use instead."""
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        model = self._model(event)
        bootstrap = (
            None
            if model._bootstrap_source is not None
            else (
                "the bootstrap refits the data the model was fitted to, "
                "which this model does not carry (from_dict)",
                "method='wald' (the default)",
            )
        )
        method = check_bound_method(
            self,
            "mcf_cb",
            method,
            ("wald",) if bootstrap else ("wald", "bootstrap"),
            lr=NO_LIKELIHOOD,
            bootstrap=bootstrap,
        )
        return model.mcf_cb(x, method=method, **kwargs)

    def _model(self, event: Any) -> Any:
        # An unknown cause used to escape as a bare KeyError.
        if event not in self.models:
            raise unknown_cause_error(event, self.event_types)
        return self.models[event]

    def plot(
        self,
        *,
        alpha_ci: float = 0.05,
        plot_bounds: bool = True,
        ax: Any = None,
    ) -> Any:
        """Overlay the MCF of every cause on a single axis.

        With ``plot_bounds`` each cause's pointwise two-sided
        ``1 - alpha_ci`` bounds are drawn as dashed steps in the colour of
        its MCF, where they are known (see
        :meth:`NonParametricCounting.mcf_cb`). The arguments are keyword
        only.
        """
        check_alpha_ci(alpha_ci)
        ax = plotting_axes(ax)
        for cause in self.event_types:
            model = self.models[cause]
            cb = model._drawn_bounds(alpha_ci) if plot_bounds else None
            plot_cause(ax, model.x, model.mcf_hat, cb, cause)
        return finish_cause_plot(ax, self)

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @classmethod
    @refuses_unmodelled_data
    def _fit_from_recurrent_data(cls, data: Any) -> CauseSpecificMCF:
        if data.e is None:
            raise ValueError(
                "EventHistoryData has no event-type marks; pass `e` to "
                "fit a cause-specific MCF."
            )
        reject_unsupported_nonparametric(data, "CauseSpecificMCF")
        out = cls()
        out.data = data
        out.event_types = data.event_types
        out.x, out.r, _ = data.to_xrd()
        out.models = {}
        for cause in out.event_types:
            out.models[cause] = _cause_model(data, cause)
        return out

    @classmethod
    @ambiguous_item_ids("fit(x, c, n, t)")
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        cls,
        x: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        tr: ArrayLike | None = None,
    ) -> CauseSpecificMCF:
        """
        Fit a cause-specific MCF.

        Parameters
        ----------
        x : array like
            Event (and censoring) times.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        i : array like, optional
            Item / subject id for each row. Defaults to a single item.
        c : array like, optional
            Censoring flag for each row (0 observed, 1 right censored).
        n : array like, optional
            The number of events each row stands for. This model takes exact
            events (``c=0``) and end-of-observation rows (``c=1``), each of
            which stands for one, so every ``n`` is 1 (``n > 1`` is refused:
            repeat the row for simultaneous events). Defaults to 1.
        e : array like
            Event type (mark) for each row. ``None`` for censored rows.
            A mark may be any hashable label: an integer, a string, a
            tuple, or a mix of these.
        tl : array like or scalar, optional
            Left-truncation (delayed-entry) time of each item: a scalar for
            every item, one value per row (the same on every row of an
            item), or one value per item, in the sorted order of the item
            ids (``np.unique(i)``; read per row when there are as many rows
            as items). The at-risk set
            is shared across causes, so a delayed entry shrinks the risk set
            for every cause until the item enters at ``tl``.
        tr : array like or scalar, optional
            Right-truncation time of each item, given like ``tl``: the end of
            its observation
            window. The item stays in the (shared) at-risk set up to ``tr``,
            exactly as if it had an end-of-observation (``c=1``) row there.

        Returns
        -------
        CauseSpecificMCF
        """
        if e is None:
            raise ValueError(
                "`e` (event types) is required for a cause-specific MCF."
            )
        # Route through the shared recurrent handler so the marked data gets
        # the same validation, sorting and (scalar or per-row) truncation
        # handling as every other recurrent fit.
        data = handle_xicn(x, i, c, n, tl=tl, tr=tr, e=e)
        return cls._fit_from_recurrent_data(data)

    @classmethod
    @ambiguous_item_ids(
        "CompetingRisks.fit_from_df(df, x_col, e_col, c_col)", column=True
    )
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        e_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
    ) -> CauseSpecificMCF:
        """
        Fit a cause-specific MCF from a :class:`pandas.DataFrame`, naming the
        columns to read.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col : str
            Column of event (and censoring) times.
        e_col : str
            Column of event-type marks. Use ``None`` (or ``NaN``) marks for
            censored rows.
        i_col : str, optional
            Column of item / subject ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 observed, 1 right censored).
        n_col : str, optional
            Column of event counts per row.
        tl_col, tr_col : str, optional
            Columns of per-row left / right truncation bounds.

        Returns
        -------
        CauseSpecificMCF
        """
        model = fit_from_columns(cls, locals())
        model.df = as_pandas(df)
        return model
