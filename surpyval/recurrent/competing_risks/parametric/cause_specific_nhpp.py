"""
Parametric cause-specific intensity model for recurrent events with competing
failure modes.

This is the parametric counterpart of :class:`CauseSpecificMCF`. A single
repairable item experiences events of several mutually exclusive types (marks
``e``) over time, and we fit a separate intensity model per type.

For a marked Poisson (NHPP) process the cause-specific processes are
**independent thinned Poisson processes**: an event of one cause neither
advances nor interrupts another cause's intensity. The joint likelihood
therefore factorises over causes, and each cause's intensity is the maximum-
likelihood NHPP fit to that cause's events over the *full* observation window
of every item -- other-cause events are simply ignored, exactly as a censored
period would be. Concretely, for each cause we keep that cause's events
(``c=0``) and add one right-censored window-close (``c=1``) per item at the
item's observation end, then hand the result to the ordinary NHPP fitter. This
reuses the whole intensity-fitting, inference and diagnostic machinery
unchanged.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval import plotting
from surpyval.forecasting import FIT_BY_DEFAULT
from surpyval.recurrent.inference import check_alpha_ci, require_data
from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.recurrent.parametric.counting_process import exact_bounds_of
from surpyval.recurrent.parametric.crow_amsaa import CrowAMSAA
from surpyval.recurrent.parametric.parametric_recurrence import (
    OPPOSITE_BOUND,
    ParametricRecurrenceModel,
    refuse_crow,
)
from surpyval.recurrent.parametric.spline_nhpp import refuse_spline
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
)
from surpyval.univariate.information_criteria import SummedCriteriaMixin
from surpyval.utils.aliases import own_name
from surpyval.utils.dataframe import as_pandas, fit_from_columns
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.linalg import (
    delta_method_se,
    log_transformed_cb,
    wald_bound_on_support,
)
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    combined_gap,
    combined_maximum,
)
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.recurrent_utils import handle_xicn, validate_nhpp_data
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import label_axes, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    unknown_cause_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import (
    stays_in_every_part,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

# The parameter of each intensity model that carries its trend, and the
# value at which the intensity is constant. Above that value the intensity
# rises with time in every one of them.
_TREND_PARAMETER = {
    "Crow-AMSAA": ("beta", 1.0),
    "Duane": ("alpha", 1.0),
    "Cox-Lewis": ("beta", 0.0),
}


def event_labels(causes: Any) -> np.ndarray:
    """The cause labels as an object array, one entry per label (a tuple
    label stays one entry)."""
    out = np.empty(len(causes), dtype=object)
    for k, cause in enumerate(causes):
        out[k] = cause
    return out


def parameter_interval(
    value: float,
    var: float,
    lower: float | None,
    upper: float | None,
    alpha_ci: float,
) -> tuple[float, float, float]:
    """``(se, lower, upper)`` of a parameter as the single-process
    ``summary`` reports it: the ``param_cb`` interval, or ``nan`` where
    the variance is not positive (an estimate on a boundary)."""
    if not (np.isfinite(value) and var > 0):
        return np.nan, np.nan, np.nan
    if (lower is not None and value <= lower) or (
        upper is not None and value >= upper
    ):
        return float(np.sqrt(var)), np.nan, np.nan
    cb = wald_bound_on_support(
        float(value), float(var), lower, upper, alpha_ci, "two-sided"
    )
    return float(np.sqrt(var)), float(cb[0]), float(cb[1])


def cause_rows(data: Any, cause: Any, windows: dict) -> tuple:
    """One cause's rows of marked recurrent ``data``, as the ``(x, i, c,
    tl)`` of an ordinary recurrent fit: that cause's events (``c=0``),
    then one right-censored window-close (``c=1``) per item at the end of
    its window (for every item, also one with no events of this cause, so
    the compensator is integrated over the whole window). ``windows`` maps
    each item to its ``(entry, end)``. The other causes' events are left
    out, exactly as a censored period would be."""
    cx, ci, cc, ctl = [], [], [], []
    is_cause = label_mask(data.e, cause)
    for k, item in enumerate(data.i):
        if data.c[k] == 0 and is_cause[k]:
            entry, _ = windows[item]
            cx.append(float(data.x[k]))
            ci.append(item)
            cc.append(0)
            ctl.append(entry)
    for item in data.ids:
        entry, end = windows[item]
        cx.append(end)
        ci.append(item)
        cc.append(1)
        ctl.append(entry)
    return cx, ci, cc, ctl


def refuse_no_cause(data: Any, dist: Any) -> None:
    """Refuse marked recurrent ``data`` with no event of any cause: with
    no event at all as the intensity model ``dist`` refuses them, and
    events with no mark saying so. (A bootstrap's resample of quiet items
    is kept: an intensity of 0 from every cause.)"""
    if data.event_types or run_offs_are_kept():
        return
    validate_nhpp_data(data, dist)
    raise ValueError(
        "No event has a type (e is missing on every c=0 row), so no "
        "cause's intensity can be estimated. Give the type of each event, "
        "or fit the {} model itself to the events of any type.".format(
            dist.name
        )
    )


@contextlib.contextmanager
def naming_the_cause(cause: Any) -> Iterator[None]:
    """Name the ``cause`` whose fit is refused, in the refusal: its data
    are its own events, not those the user gave.

    Examples
    --------
    >>> from surpyval.recurrent.competing_risks.parametric import (
    ...     cause_specific_nhpp,
    ... )
    >>> try:
    ...     with cause_specific_nhpp.naming_the_cause("seal"):
    ...         raise ValueError("No fit.")
    ... except ValueError as error:
    ...     print(error)
    Cause 'seal': No fit.
    """
    try:
        yield
    except NoFiniteMaximumError as error:
        raise NoFiniteMaximumError(f"Cause {cause!r}: {error}") from error
    except ValueError as error:
        if type(error) is not ValueError:
            raise
        raise ValueError(f"Cause {cause!r}: {error}") from error


class _AllCauses:
    """The superposition of a cause-specific model's processes, as
    :func:`surpyval.forecast` reads a Poisson process: its cumulative
    intensity, and the fitted items (their ids and observation windows)."""

    def __init__(self, model: CauseSpecificNHPP) -> None:
        self.cif = model.total_cif
        first = model.models[model.event_types[0]]
        self.data = event_data(first)


@names_its_missing_bounds
class CauseSpecificNHPP(SummedCriteriaMixin, SerialisableMixin):
    """
    Parametric cause-specific intensity model for a recurrent process with
    competing event types.

    One NHPP intensity model (``CrowAMSAA`` by default, or any counting-process
    fitter) is fitted per event type, sharing each item's observation window
    across causes. Access the per-cause fitted models through
    ``self.models[cause]`` -- each is an ordinary
    :class:`ParametricRecurrenceModel` with its full ``cif``/``iif``/inference/
    diagnostic behaviour -- or use the convenience methods below.

    Examples
    --------
    Two pumps, each repaired for seal or motor failures and observed to
    times 10 and 12 (the ``c=1`` rows, which have no event type):

    >>> from surpyval.recurrent import CauseSpecificNHPP
    >>> x = [2, 5, 7, 10, 3, 4, 8, 12]
    >>> i = [1, 1, 1, 1, 2, 2, 2, 2]
    >>> c = [0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["seal", "motor", "seal", None, "seal", "seal", "motor", None]
    >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
    >>> model
    Cause-specific Crow-AMSAA with causes: ['motor', 'seal']

    The expected number of seal repairs per pump by time 10, and of
    repairs of either kind:

    >>> model.cif([10], "seal").round(4)
    array([1.8376])
    >>> model.total_cif([10]).round(4)
    array([2.6773])

    The likelihood is the causes' (each cause's events are a Poisson
    process of their own), and the information criteria count the
    parameters of every cause and the events of any cause:

    >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
    >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
    >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
    >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
    >>> round(model.neg_ll(), 4)
    37.9917

    Two Crow-AMSAA parameters per cause, and nine events:

    >>> round(model.aic(), 4), round(2 * 4 + 2 * model.neg_ll(), 4)
    (83.9833, 83.9833)
    >>> round(model.bic(), 4)
    84.7722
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
    dist: Any
    how: str
    # A restored model's saved inference: each cause's parameter
    # covariance (None where its fit had none) and the end of observation.
    _covariances: dict
    _end: float | None

    @property
    def maximum(self) -> str:
        """What the causes' fits reached, one of ``MAXIMUM_STATES``
        (``surpyval.utils.no_maximum``): the worst of the per-cause
        models' ``maximum`` (principles 12 and 13).

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> CauseSpecificNHPP.fit(x, i=i, c=c, e=e).maximum
        'verified'
        """
        return combined_maximum(
            getattr(self.models[k], "maximum", "unknown")
            for k in self.event_types
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the log-likelihood can be below its maximum, where
        that is proven of every cause's fit (:attr:`maximum`
        ``"verified"``); otherwise ``None``."""
        return combined_gap(self._parts())

    # -- information criteria (#711): the likelihood factorises over causes

    def _parts(self) -> list:
        return [self.models[k] for k in self.event_types]

    def _ic_terms(self) -> tuple[int, float]:
        # The parameters estimated over every cause, and the number of
        # events of any cause (the sum of the causes' own counts).
        k_total, n_total = 0, 0.0
        for cause in self.event_types:
            model = self.models[cause]
            model._check_fitted()
            k_total += int(model._estimated().sum())
            n_total += float(model._n_obs)
        return k_total, n_total

    def __repr__(self) -> str:
        return "Cause-specific {} with causes: {}".format(
            self.dist.name, self.event_types
        ) + notes_text(self)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted cause-specific NHPP to a plain,
        JSON-serialisable dict: the shared intensity model's name, the list of
        event types, each cause's fitted intensity model, each cause's
        parameter covariance (``null`` for a fit without a likelihood) and
        the end of observation.

        The covariances and the end of observation are what the restored
        model's Wald bounds, :meth:`growth` and :meth:`summary` are
        computed from, so they are the fitted model's. The data are not
        kept: what needs them (a forecast of the fitted items,
        ``method="exact"``, ``plot``, the likelihood) is refused on the
        restored model.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> restored = CauseSpecificNHPP.from_dict(model.to_dict())
        >>> restored.total_cif_cb(60.0).round(3)
        array([2.341, 8.649])
        >>> model.total_cif_cb(60.0).round(3)
        array([2.341, 8.649])

        See Also
        --------
        from_dict, to_json, from_json
        """
        return stamp_schema(
            {
                "model": "CauseSpecificNHPP",
                "dist": saved_dist(self.dist),
                "event_types": to_native(list(self.event_types)),
                "models": [
                    self.models[cause].to_dict() for cause in self.event_types
                ],
                "covariances": [
                    self._saved_covariance(cause) for cause in self.event_types
                ],
                "end": self._end_of_observation(),
            }
        )

    def _saved_covariance(self, cause: Any) -> list | None:
        """A cause's parameter covariance as ``to_dict`` writes it: the
        fit's, a restored model's saved one, or ``None`` without either."""
        model = self.models[cause]
        if hasattr(model, "_neg_ll"):
            return model._covariance_matrix()[0].tolist()
        saved = getattr(self, "_covariances", {}).get(cause)
        return None if saved is None else np.asarray(saved).tolist()

    def _end_of_observation(self) -> float | None:
        """The latest time any fitted item was observed to; a restored
        model's saved one; ``None`` without either."""
        data = event_data(self)
        if data is not None:
            return float(np.max(data.x))
        return getattr(self, "_end", None)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificNHPP:
        """
        Rebuild a cause-specific NHPP from a :meth:`to_dict` dictionary.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict, "CauseSpecificNHPP", "a cause-specific NHPP"
        )
        out = cls()
        out.dist = intensity_dist_by_name(model_dict["dist"])
        # JSON writes a tuple label as a list; turn it back into a tuple.
        out.event_types = [
            label_from_native(v) for v in model_dict["event_types"]
        ]
        out.models = {
            cause: ParametricRecurrenceModel.from_dict(sub)
            for cause, sub in zip(out.event_types, model_dict["models"])
        }
        # Written since the bounds through this model were added; a dict
        # saved before then has neither, and its bounds refuse.
        saved = model_dict.get("covariances") or [None] * len(out.event_types)
        out._covariances = {
            cause: (
                None
                if cov is None
                else np.array(
                    [[np.nan if v is None else v for v in row] for row in cov],
                    dtype=float,
                )
            )
            for cause, cov in zip(out.event_types, saved)
        }
        end = model_dict.get("end")
        out._end = None if end is None else float(end)
        return out

    # --- per-item observation windows ------------------------------------

    @staticmethod
    def _item_window(data: Any, item: Any) -> tuple:
        """The ``(entry, end)`` observation window of a single item.

        Entry is the item's left-truncation bound (delayed entry). The end is
        where the item leaves observation: its right-censoring (``c=1``) row
        when it has one, otherwise its finite right-truncation ``tr``,
        otherwise its last recorded event (failure-terminated).
        """
        mask = data.i == item
        entry = float(data.tl[mask][0])
        x_upper = data.x[mask] if data.x.ndim == 1 else data.x[mask][:, 1]
        c_item = data.c[mask]
        if (c_item == 1).any():
            end = float(x_upper[c_item == 1][0])
        else:
            end = float(x_upper.max())
        return entry, end

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @classmethod
    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        cls,
        data: Any,
        dist: Any = CrowAMSAA,
        how: str = "MLE",
        init: ArrayLike | None = None,
    ) -> CauseSpecificNHPP:
        """
        Fit the cause-specific intensity model from prepared
        :class:`EventHistoryData` carrying event-type marks ``e``.

        Parameters
        ----------
        data : EventHistoryData
            Recurrent data with event-type marks (``data.e`` not ``None``).
        dist : counting-process fitter, optional
            The intensity model fitted per cause (``CrowAMSAA`` by default;
            ``HPP``, ``Duane``, ``CoxLewis`` are also valid).
        how : str, optional
            ``"MLE"`` or ``"MSE"``; passed through to the per-cause fit,
            which says what each takes (``"MSE"`` refuses right
            truncation).
        init : array_like, optional
            Initial parameters for each per-cause optimisation.

        Returns
        -------
        CauseSpecificNHPP
        """
        if data.e is None:
            raise ValueError(
                "EventHistoryData has no event-type marks; pass `e` to "
                "fit a cause-specific intensity model."
            )
        if data.x.ndim != 1:
            raise ValueError(
                "Cause-specific intensity models require exact (1D) event "
                "times, not counts in an interval (c=2). "
                + who_takes("inspected", "recurrent-causes")
            )
        from surpyval.utils.recurrent_utils import refuse_right_truncation

        # Selection on the first failure of any type, which a model of each
        # type apart cannot account for (#924)
        refuse_right_truncation(data, "CauseSpecificNHPP")
        unsupported = sorted(set(data.c.tolist()) - {0, 1})
        if unsupported:
            raise ValueError(
                "Cause-specific intensity models support only exact (c=0) "
                "and right-censored (c=1) rows; got censoring code(s) "
                "{}. {}".format(
                    unsupported, who_takes("inspected", "recurrent-causes")
                )
            )

        out = cls()
        out.data = data
        out.dist = dist
        out.event_types = data.event_types
        out.models = {}
        for cause, own in cls._data_by_cause(data, dist).items():
            with naming_the_cause(cause):
                out.models[cause] = dist._fit_from_recurrent_data(
                    own, how=how, init=init
                )
        return out

    @classmethod
    def _data_by_cause(cls, data: Any, dist: Any) -> dict:
        """Each cause's own recurrent data: its events, over the whole of
        every item's observation window (``cause_rows``). Data with no
        event of any cause are refused, as ``dist`` refuses them."""
        refuse_spline(dist, "CauseSpecificNHPP")
        refuse_no_cause(data, dist)
        # Each item's shared observation window [entry, end].
        windows = {item: cls._item_window(data, item) for item in data.ids}
        out = {}
        for cause in data.event_types:
            cx, ci, cc, ctl = cause_rows(data, cause, windows)
            out[cause] = handle_xicn(cx, ci, cc, tl=ctl)
        return out

    @classmethod
    def _parts_by_cause(cls, data: Any, dist: Any = CrowAMSAA) -> dict:
        """``(dist, data, fit)`` of each cause, its fit ``None`` where its
        likelihood has no maximum: what ``fit_bayes`` starts from where
        :meth:`fit` refuses some cause for that."""
        out = {}
        for cause, own in cls._data_by_cause(data, dist).items():
            try:
                fit = dist._fit_from_recurrent_data(own)
            except NoFiniteMaximumError:
                fit = None
            out[cause] = (dist, own, fit)
        return out

    @classmethod
    @takes_unit
    def fit_bayes(
        cls,
        x: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        tr: ArrayLike | None = None,
        *,
        dist: Any = CrowAMSAA,
        priors: Any = None,
        method: str = "auto",
        importance: bool = False,
        points: int | None = None,
    ) -> Any:
        """
        Fit each cause's intensity by Bayes' rule: priors on its
        parameters times the likelihood ``fit`` uses.

        The causes' likelihoods are separate, so each cause has its own
        posterior, computed as the process's ``fit_bayes`` computes it
        (the grid for a Crow-AMSAA intensity: exact).

        Parameters
        ----------
        x, i, c, n, e, tl, tr, dist
            The data and the intensity model, as for ``fit``.
        priors : optional
            One set of priors for every cause (as the process's
            ``fit_bayes`` takes: ``{"beta": ...}``), or a set a cause,
            ``{cause: {"beta": ...}}`` (a cause left out has none).
        method, importance, points
            As for the process's ``fit_bayes``.

        Returns
        -------
        surpyval.recurrent.bayes.BayesianCauseSpecific
            ``models`` (each cause's fit), and ``cif``, ``iif``,
            ``mtbf``, ``cri(x, event, on=...)``, ``count(event, ...)``
            and ``mtbf_probability(requirement, event)`` for a cause or,
            with ``event=None``, for all causes together.

        Examples
        --------
        >>> import surpyval as sp
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
        >>> e = ["seal", "pump", "seal", "pump", "seal", "seal", "pump",
        ...      "seal", "pump", "seal", "seal", None]
        >>> model = CauseSpecificNHPP.fit_bayes(
        ...     x, c=[0] * 11 + [1], e=e,
        ...     priors={"beta": sp.prior.around(0.8, between=(0.4, 1.6))})
        >>> sorted(model.models)
        ['pump', 'seal']
        >>> model.param_cri("seal", "beta").shape
        (2,)
        """
        from surpyval.recurrent.bayes import fit_cause_specific

        return fit_cause_specific(
            cls,
            x,
            i,
            c,
            n,
            e,
            tl,
            tr,
            dist=dist,
            priors=priors,
            method=method,
            importance=importance,
            points=points,
        )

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
        dist: Any = CrowAMSAA,
        how: str = "MLE",
        init: ArrayLike | None = None,
    ) -> CauseSpecificNHPP:
        """
        Fit a cause-specific intensity model.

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
            Event type (mark) for each row. ``None``/``NaN`` for censored rows.
            A mark may be any hashable label: an integer, a string, a
            tuple, or a mix of these.
        tl : array like or scalar, optional
            Left-truncation (delayed-entry) time of each item: a scalar for
            every item, one value per row (the same on every row of an
            item), or one value per item, in the sorted order of the item
            ids (``np.unique(i)``; read per row when there are as many rows
            as items).
        tr : array like or scalar, optional
            Right-truncation time of each item, given like ``tl``. It closes
            the item's window, as a ``c=1`` row does; an item with both
            must have them at the same time (a ``c=1`` row before ``tr``
            raises a ``ValueError``).
        dist : counting-process fitter, optional
            The intensity model fitted per cause (``CrowAMSAA`` by default).
        how : str, optional
            ``"MLE"`` or ``"MSE"``, as for :meth:`fit`.
        init : array_like, optional
            Initial parameters for each per-cause optimisation.

        Returns
        -------
        CauseSpecificNHPP
        """
        if e is None:
            raise ValueError(
                "`e` (event types) is required for a cause-specific "
                "intensity model."
            )
        data = handle_xicn(x, i, c, n, tl=tl, tr=tr, e=e)
        return cls._fit_from_recurrent_data(
            data, dist=dist, how=how, init=init
        )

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
        dist: Any = CrowAMSAA,
        how: str = "MLE",
        init: ArrayLike | None = None,
    ) -> CauseSpecificNHPP:
        """
        Fit a cause-specific intensity model from a :class:`pandas.DataFrame`,
        naming the columns to read. See :meth:`fit` for the meaning of each.
        """
        model = fit_from_columns(cls, locals())
        model.df = as_pandas(df)
        return model

    @classmethod
    @ambiguous_item_ids(
        "CompetingRisks.fit_from_df(df, x_col, e_col, c_col)", column=True
    )
    @takes_unit
    @takes_terminal_column
    def fit_bayes_from_df(
        cls,
        df: Any,
        x_col: str,
        e_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        *,
        dist: Any = CrowAMSAA,
        priors: Any = None,
        method: str = "auto",
        importance: bool = False,
        points: int | None = None,
    ) -> Any:
        """
        :meth:`fit_bayes` on a :class:`pandas.DataFrame`, naming the
        columns to read as :meth:`fit_from_df` names them. ``dist``,
        ``priors``, ``method``, ``importance`` and ``points`` are
        :meth:`fit_bayes`'s, passed to it unchanged.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> log = pd.DataFrame({
        ...     "hours": [15, 42, 60, 98, 130, 171, 205, 260, 310, 345,
        ...               390, 400],
        ...     "cause": ["seal", "pump", "seal", "pump", "seal", "seal",
        ...               "pump", "seal", "pump", "seal", "seal", None],
        ...     "c": [0] * 11 + [1],
        ... })
        >>> model = CauseSpecificNHPP.fit_bayes_from_df(
        ...     log, x_col="hours", e_col="cause", c_col="c",
        ...     priors={"beta": sp.prior.around(0.8, between=(0.4, 1.6))})
        >>> sorted(model.models)
        ['pump', 'seal']
        """
        return fit_from_columns(cls, locals(), "fit_bayes")

    # --- evaluation ------------------------------------------------------

    def _check_cause(self, cause: Any) -> None:
        if cause not in self.models:
            raise unknown_cause_error(cause, self.event_types)

    def cif(self, x: ArrayLike, event: Any) -> np.ndarray:
        """Cause-specific cumulative intensity: the expected count of
        events of type ``event``."""
        self._check_cause(event)
        return self.models[event].cif(x)

    def iif(self, x: ArrayLike, event: Any) -> np.ndarray:
        """Cause-specific instantaneous intensity of events of type
        ``event``."""
        self._check_cause(event)
        return self.models[event].iif(x)

    def mcf(self, x: ArrayLike, event: Any) -> np.ndarray:
        """Cause-specific mean cumulative function (alias of :meth:`cif`)."""
        return self.cif(x, event)

    def total_cif(self, x: ArrayLike) -> np.ndarray:
        """
        Total cumulative intensity across all causes -- the expected number of
        events of any type, which (the causes being independent thinnings of
        the overall process) is the sum of the cause-specific intensities.
        """
        total: np.ndarray | None = None
        for cause in self.event_types:
            contribution = self.models[cause].cif(x)
            total = contribution if total is None else total + contribution
        assert total is not None  # event_types is never empty on a fit model
        return total

    @keeps_query_shape
    def total_iif(self, x: ArrayLike) -> np.ndarray:
        """
        Total instantaneous intensity across all causes: the rate of events
        of any type, the sum of the causes' intensities.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.total_iif([30.0, 60.0]).round(4)
        array([0.0665, 0.0559])
        >>> each = [model.iif([30.0, 60.0], k) for k in model.event_types]
        >>> (each[0] + each[1]).round(4)
        array([0.0665, 0.0559])
        """
        return self._total("iif", np.asarray(x, dtype=float))

    @keeps_query_shape
    def total_mtbf(self, x: ArrayLike) -> np.ndarray:
        """
        The instantaneous mean time between events of any type at ``x``,
        ``1 / total_iif(x)``: the MTBF of one item, whatever the cause, if
        it stayed as it is at ``x``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> round(float(model.total_mtbf(60.0)), 2)
        17.88
        """
        with np.errstate(divide="ignore"):
            return 1.0 / self._total("iif", np.asarray(x, dtype=float))

    def _total(self, fname: str, x: np.ndarray) -> np.ndarray:
        """The sum over causes of the intensity function ``fname``."""
        total = np.zeros(np.shape(x))
        for cause in self.event_types:
            model = self.models[cause]
            total = total + getattr(model.dist, fname)(x, *model.params)
        return total

    # --- inference -------------------------------------------------------

    def _inference(
        self, cause: Any, warn: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(estimates, covariance)`` of a cause's parameters: its fit's,
        or the covariance a restored model saved. Without either (a
        ``how="MSE"`` fit, a model saved before the covariances were) it
        raises the cause's model's own refusal. ``warn=False`` leaves a
        covariance that could not be found as ``nan`` without the
        warning."""
        model = self.models[cause]
        if hasattr(model, "_neg_ll"):
            cov, found = model._covariance_matrix()
            estimates = np.asarray(model._mle, dtype=float)
        else:
            saved = getattr(self, "_covariances", {}).get(cause)
            if saved is None:
                model._check_fitted()
            cov = np.asarray(saved, dtype=float)
            found = bool(np.all(np.isfinite(cov)))
            estimates = np.asarray(model.params, dtype=float)
        if warn and not found:
            warn_no_covariance()
        return estimates, cov

    def _wald_cb(
        self,
        fname: str,
        x: np.ndarray,
        causes: Any,
        alpha_ci: float,
        bound: str,
        inference: dict | None = None,
    ) -> np.ndarray:
        """Log-scale Wald bounds on the sum over ``causes`` of the
        intensity function ``fname`` at the flat ``x``: the causes'
        delta-method variances added (their estimates are independent),
        then the single-process construction, so one cause's are its own
        model's."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        estimate = np.zeros(x.shape)
        variance = np.zeros(x.shape)
        for cause in causes:
            dist = self.models[cause].dist
            if inference is None:
                estimates, cov = self._inference(cause)
            else:
                estimates, cov = inference[cause]

            def curve(params: np.ndarray, dist: Any = dist) -> np.ndarray:
                return getattr(dist, fname)(x, *params)

            estimate = estimate + curve(estimates)
            variance = (
                variance
                + delta_method_se(curve, estimates, cov, scale_free=True) ** 2
            )
        return log_transformed_cb(estimate, np.sqrt(variance), alpha_ci, bound)

    def _has_likelihood(self, cause: Any) -> bool:
        return hasattr(self.models[cause], "_neg_ll")

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``): those of one cause whose
        own fit has one, as each cause is fitted alone."""
        event = given.get("event")
        parts = self.event_types if event is None else [event]
        return stays_in_every_part(
            [self.models[k] for k in parts if k in self.models], name, given
        )

    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the cumulative intensity of events of type
        ``event``: that cause's model's
        :meth:`~surpyval.recurrent.parametric.parametric_recurrence.ParametricRecurrenceModel.cif_cb`
        (the delta method on the log scale).

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        event : hashable
            The event type; one of ``event_types``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` or ``'exact'``.
            The kind of bound. ``'wald'`` (the default) is the
            delta-method (normal-approximation) interval described above.
            ``'exact'``, for an ``HPP`` cause, is ``x`` times the exact
            (Garwood or chi-square) interval of its rate, as the cause's
            own model's ``cif_cb``; it needs the data. ``'lr'``: the extreme
            over the likelihood-ratio region of the parameters (Cox and Hinkley
            1974, section 9.3). ``'bootstrap'`` and ``'bca'``: the percentile
            and BCa intervals over refits to resamples of the systems (Efron
            and Tibshirani 1993, sections 13.3 and 14.3), set by ``n_boot`` and
            ``random_state``; refused for one system.
            ``'parametric_bootstrap'``: the percentile interval over refits
            to data simulated from the fit, each cause from its own
            intensity over the data's windows (Efron and Tibshirani 1993,
            section 6.5); conditional on the model, so one system has it;
            an item observed to its last failure (no ``c=1`` row) refuses
            it.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the cause's cumulative intensity.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.cif_cb(60.0, "a").round(3)
        array([1.041, 6.006])
        >>> model.models["a"].cif_cb(60.0).round(3)
        array([1.041, 6.006])
        """
        self._check_cause(event)
        hpp = exact_bounds_of(self.models[event].dist) == "HPP"
        method = self._kind(
            "cif_cb",
            method,
            ("wald", "exact") if hpp else ("wald",),
            event,
            exact="an exact cif_cb is built for an HPP cause (its rate's "
            "interval times x)",
        )
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "exact":
            return self.models[event].cif_cb(x, alpha_ci, bound, "exact")
        if method != "wald":
            return self.models[event].cif_cb(
                x, alpha_ci, bound, method, n_boot, random_state
            )
        if self._has_likelihood(event):
            return self.models[event].cif_cb(x, alpha_ci, bound)
        check_option("bound", bound, BOUNDS)
        return self._saved_cb(x, "cif", event, alpha_ci, bound)

    @keeps_query_shape
    def _saved_cb(
        self, x: ArrayLike, fname: str, event: Any, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """A cause's Wald bounds on a restored model, from its saved
        covariance (or its model's refusal without one)."""
        return self._wald_cb(
            fname, np.asarray(x, dtype=float), (event,), alpha_ci, bound
        )

    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous intensity of events of type
        ``event``: that cause's model's
        :meth:`~surpyval.recurrent.parametric.parametric_recurrence.ParametricRecurrenceModel.iif_cb`.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        event : hashable
            The event type; one of ``event_types``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` or ``'exact'``.
            ``"wald"`` (default): the delta method on the log of the
            intensity. ``"lr"``, ``"bootstrap"``, ``"bca"`` and
            ``"parametric_bootstrap"``: the cause's own model's (see
            :meth:`cif_cb`); ``n_boot`` and ``random_state`` set the
            bootstrap. ``"exact"``: Crow's exact
            bounds, for a ``CrowAMSAA`` cause at the end of a test of the
            designs the single-process method takes, or an ``HPP`` cause's
            exact
            (Garwood or chi-square) bounds at any ``x``; it needs the
            data, so a restored model refuses it.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the cause's intensity.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.iif_cb(60.0, "a").round(4)
        array([0.0098, 0.1166])
        """
        self._check_cause(event)
        method = self._rate_method("iif_cb", method, event)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method not in ("wald", "exact"):
            return self.models[event].iif_cb(
                x, alpha_ci, bound, method, n_boot, random_state
            )
        if method == "exact" or self._has_likelihood(event):
            return self.models[event].iif_cb(x, alpha_ci, bound, method)
        check_option("bound", bound, BOUNDS)
        return self._saved_cb(x, "iif", event, alpha_ci, bound)

    def _rate_method(self, name: str, method: Any, event: Any) -> str:
        """The ``method`` of ``iif_cb`` or ``mtbf_cb`` (``name``) for the
        cause ``event``, checked: ``"wald"``, or ``"exact"`` where that
        cause's model is a ``CrowAMSAA`` or an ``HPP``."""
        offered: tuple[str, ...] = ("wald",)
        exact = exact_bounds_of(self.models[event].dist)
        if exact == "CrowAMSAA":
            offered = ("wald", "exact")
            refuse_crow(f"CauseSpecificNHPP.{name}", method)
        elif exact == "HPP":
            offered = ("wald", "exact")
        return self._kind(
            name,
            method,
            offered,
            event,
            exact="exact bounds are built for a CrowAMSAA cause (Crow's) "
            "and an HPP cause (chi-square)",
        )

    def _kind(
        self,
        name: str,
        method: Any,
        base: tuple[str, ...],
        event: Any = None,
        exact: str | None = None,
    ) -> str:
        """The ``method`` of the bound method ``name`` (of the cause
        ``event``, or of the total), checked: the kinds of ``base``, the
        likelihood ratio, the case bootstrap over the systems, which one
        system refuses (D2), and the parametric bootstrap."""
        from surpyval.recurrent.parametric._bounds import (
            ONE_SYSTEM,
            ONE_SYSTEM_BCA,
            ONE_SYSTEM_FIX,
            causes_refusal,
            one_system,
        )

        model = self.models[
            event if event is not None else self.event_types[0]
        ]
        one = event_data(model) is not None and one_system(model)
        causes = self.event_types if event is None else [event]
        simulated = next(
            (
                why
                for why in (
                    causes_refusal(getattr(self, "data", None)),
                    *(
                        self.models[k]._parametric_bootstrap_refusal()
                        for k in causes
                    ),
                )
                if why is not None
            ),
            None,
        )
        offered = base + ("lr",) + (() if one else ("bootstrap", "bca"))
        offered += ("parametric_bootstrap",) if simulated is None else ()
        refusals: dict[str, Any] = {} if exact is None else {"exact": exact}
        if one:
            fix = ONE_SYSTEM_FIX if simulated is None else ONE_SYSTEM[1]
            refusals.update(bootstrap=(ONE_SYSTEM[0], fix), bca=ONE_SYSTEM_BCA)
        if simulated is not None:
            refusals["parametric_bootstrap"] = simulated
        method = check_bound_method(self, name, method, offered, **refusals)
        if method in ("lr", "bootstrap", "bca", "parametric_bootstrap"):
            # The likelihood and the data, which a model restored from a
            # dict does not keep: refused, saying to refit
            for cause in self.event_types:
                self.models[cause]._check_fitted()
        return method

    def _total_other_cb(
        self,
        fname: str,
        x: ArrayLike,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """The ``"lr"``, ``"bootstrap"`` or ``"bca"`` bound(s) on the sum
        over the causes of ``fname`` (``"cif"`` or ``"iif"``) at the flat
        ``x``. The likelihood ratio: the extreme of the sum's log over the
        region of every cause's parameters together (the causes'
        likelihoods are separate, so it is their sum). The bootstrap: the
        whole model refitted to resamples of the systems."""
        from surpyval.recurrent.parametric._bounds import (
            bootstrap_cb,
            interval,
            lr_function_cb,
        )

        x = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
        if method == "lr":
            region, split = self._joint_region()

            def total(t: np.ndarray, theta: np.ndarray) -> np.ndarray:
                return sum(
                    getattr(self.models[k].dist, fname)(t, *part)
                    for k, part in zip(self.event_types, split(theta))
                )

            return lr_function_cb(
                self,
                total,
                x,
                alpha_ci,
                bound,
                zero=(
                    (lambda at: at == 0)
                    if fname == "cif"
                    else (lambda at: False)
                ),
                region=region,
            )
        if method == "parametric_bootstrap":
            return interval(
                self._simulation(),
                lambda fit: self._summed(fit, fname, x),
                self,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                False,
            )
        dist = self.dist
        cls = type(self)
        return bootstrap_cb(
            self,
            lambda model: model._total(fname, x),
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
            refit=lambda data: cls._fit_from_recurrent_data(data, dist=dist),
        )

    def _simulation(self) -> Any:
        """The parametric bootstrap of the whole model: every cause's
        events simulated again from its own intensity over the data's
        windows (the causes are independent processes, so each cause's
        simulation is its own model's), and each cause's model refitted
        to its own; a cause with no simulated event has the estimate its
        likelihood is maximised at, an intensity of 0 (``None``), as the
        case bootstrap of a model of several causes has it."""
        from surpyval._bootstrap import Simulation
        from surpyval.recurrent.parametric._bounds import simulation

        sims = {k: simulation(self.models[k]) for k in self.event_types}

        def simulate(rng: np.random.Generator) -> dict:
            return {k: sims[k].draw(rng) for k in self.event_types}

        def refit(drawn: dict) -> dict:
            return {
                k: (
                    sims[k].refit(drawn[k])
                    if np.any(np.asarray(drawn[k].c) == 0)
                    else None
                )
                for k in self.event_types
            }

        return Simulation(simulate, refit)

    def _summed(self, fit: Any, fname: str, x: np.ndarray) -> np.ndarray:
        """The sum over the causes of ``fname`` at ``x``: of this model,
        or of a parametric bootstrap refit (a dict of the causes' refits,
        ``None`` for an intensity of 0)."""
        if fit is self:
            return self._total(fname, x)
        total = np.zeros(np.shape(x))
        for model in fit.values():
            if model is not None:
                total = total + getattr(model.dist, fname)(x, *model.params)
        return total

    def _joint_region(self) -> tuple[Any, Any]:
        """The likelihood-ratio searches over every cause's parameters
        together, ``[cause a's..., cause b's..., ...]``, whose negative
        log-likelihood is the sum of the causes' (kept); and the function
        that splits a vector into the causes' parts."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        sizes = [len(self.models[k]._mle) for k in self.event_types]
        edges = np.cumsum([0, *sizes])

        def split(theta: np.ndarray) -> list[np.ndarray]:
            return [
                np.asarray(theta[a:b], dtype=float)
                for a, b in zip(edges[:-1], edges[1:])
            ]

        kept = self.__dict__.get("_lr_joint_kept")
        if kept is None:
            models = [self.models[k] for k in self.event_types]

            def neg_ll(theta: np.ndarray) -> float:
                return float(
                    sum(m._neg_ll(p) for m, p in zip(models, split(theta)))
                )

            params = np.concatenate([np.asarray(m._mle) for m in models])
            names = [
                f"{k}:{name}"
                for k, m in zip(self.event_types, models)
                for name in m.parameter_names
            ]
            bounds = [b for m in models for b in m._parameter_bounds()]
            cov = np.full((params.size, params.size), 0.0)
            for m, a, b in zip(models, edges[:-1], edges[1:]):
                with ignoring_warnings():
                    try:
                        cov[a:b, a:b] = m.covariance()
                    except ValueError:
                        cov[a:b, a:b] = np.nan
            kept = LikelihoodRegion(neg_ll, params, names, bounds, set(), cov)
            self.__dict__["_lr_joint_kept"] = kept
        return kept, split

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_joint_kept", None)
        return state

    def mtbf(self, x: ArrayLike, event: Any) -> np.ndarray:
        """
        The instantaneous mean time between events of type ``event`` at
        ``x``, ``1 / iif(x, event)``: that cause's model's
        :meth:`~surpyval.recurrent.parametric.parametric_recurrence.ParametricRecurrenceModel.mtbf`.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> round(float(model.mtbf(60.0, "a")), 2)
        29.62
        """
        self._check_cause(event)
        return self.models[event].mtbf(x)

    @wald_needs_a_maximum
    def mtbf_cb(
        self,
        x: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous MTBF of events of type
        ``event`` (:meth:`mtbf`): that cause's model's
        :meth:`~surpyval.recurrent.parametric.parametric_recurrence.ParametricRecurrenceModel.mtbf_cb`,
        the reciprocals of the bounds on its intensity, so
        ``bound="lower"`` is a lower bound on the MTBF.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        event : hashable
            The event type; one of ``event_types``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` or ``'exact'``.
            As :meth:`iif_cb`.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the cause's MTBF.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.mtbf_cb(60.0, "a").round(2)
        array([  8.57, 102.3 ])
        """
        self._check_cause(event)
        method = self._rate_method("mtbf_cb", method, event)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method not in ("wald", "exact"):
            return self.models[event].mtbf_cb(
                x, alpha_ci, bound, method, n_boot, random_state
            )
        if method == "exact" or self._has_likelihood(event):
            return self.models[event].mtbf_cb(x, alpha_ci, bound, method)
        check_option("bound", bound, BOUNDS)
        return ParametricRecurrenceModel._reciprocal_cb(
            self._saved_cb(x, "iif", event, alpha_ci, OPPOSITE_BOUND[bound]),
            bound,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_cif_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the total cumulative intensity
        (:meth:`total_cif`): the expected number of events of any type.

        The causes are independent Poisson processes, each fitted to its
        own events, so their estimates are independent and the variance of
        the total is the sum of the causes' delta-method variances. The
        bounds are then formed on the log scale, as each cause's are
        (:meth:`cif_cb`), so they cannot go negative, and a model with one
        cause has the total's bounds equal to that cause's.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'`` (the whole model simulated from
            the fit, each cause from its own intensity, and refitted).
            The kind of bound. ``'wald'`` (the default) is
            the delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme over the likelihood-ratio region of the
            parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
            ``'bca'``: the percentile and BCa intervals over refits to
            resamples of the systems (Efron and Tibshirani 1993, sections 13.3
            and 14.3), set by ``n_boot`` and ``random_state``; refused for one
            system.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the total cumulative intensity.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> round(float(model.total_cif(60.0)), 3)
        4.5
        >>> model.total_cif_cb(60.0).round(3)
        array([2.341, 8.649])
        >>> lower = model.total_cif_cb(60.0, bound="lower", alpha_ci=0.1)
        >>> round(float(lower), 3)
        2.936
        """
        method = self._kind("total_cif_cb", method, ("wald",))
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method != "wald":
            return self._total_other_cb(
                "cif", x, alpha_ci, bound, method, n_boot, random_state
            )
        return self._wald_cb(
            "cif",
            np.asarray(x, dtype=float),
            self.event_types,
            alpha_ci,
            bound,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_iif_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the total instantaneous intensity
        (:meth:`total_iif`): the causes' delta-method variances added, and
        the bounds formed on the log scale, as :meth:`total_cif_cb`.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'`` (the whole model simulated from
            the fit, each cause from its own intensity, and refitted).
            The kind of bound. ``'wald'`` (the default) is
            the delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme over the likelihood-ratio region of the
            parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
            ``'bca'``: the percentile and BCa intervals over refits to
            resamples of the systems (Efron and Tibshirani 1993, sections 13.3
            and 14.3), set by ``n_boot`` and ``random_state``; refused for one
            system.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the total intensity.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.total_iif_cb(60.0).round(4)
        array([0.0221, 0.1415])
        """
        method = self._kind("total_iif_cb", method, ("wald",))
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method != "wald":
            return self._total_other_cb(
                "iif", x, alpha_ci, bound, method, n_boot, random_state
            )
        return self._wald_cb(
            "iif",
            np.asarray(x, dtype=float),
            self.event_types,
            alpha_ci,
            bound,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_mtbf_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous MTBF of events of any type
        (:meth:`total_mtbf`): the reciprocals of the bounds on the total
        intensity (:meth:`total_iif_cb`), so ``bound="lower"`` is a lower
        bound on the MTBF.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'`` (the whole model simulated from
            the fit, each cause from its own intensity, and refitted).
            The kind of bound. ``'wald'`` (the default) is
            the delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme over the likelihood-ratio region of the
            parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
            ``'bca'``: the percentile and BCa intervals over refits to
            resamples of the systems (Efron and Tibshirani 1993, sections 13.3
            and 14.3), set by ``n_boot`` and ``random_state``; refused for one
            system.

        Returns
        -------
        numpy.ndarray
            The confidence bounds on the MTBF of events of any type.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.total_mtbf_cb(60.0).round(2)
        array([ 7.07, 45.25])
        """
        method = self._kind("total_mtbf_cb", method, ("wald",))
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if method != "wald":
            from surpyval._likelihood_ratio.check import bound_as_asked

            with bound_as_asked(bound):
                cb = self._total_other_cb(
                    "iif",
                    x,
                    alpha_ci,
                    OPPOSITE_BOUND[bound],
                    method,
                    n_boot,
                    random_state,
                )
            return ParametricRecurrenceModel._reciprocal_cb(cb, bound)
        cb = self._wald_cb(
            "iif",
            np.asarray(x, dtype=float),
            self.event_types,
            alpha_ci,
            OPPOSITE_BOUND[bound],
        )
        return ParametricRecurrenceModel._reciprocal_cb(cb, bound)

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """
        The fitted parameters of every cause with their standard errors
        and Wald intervals: the single-process ``summary`` of each cause's
        model, stacked, one row per cause and parameter.

        The intervals are those of ``param_cb`` (on the log scale for a
        positive parameter). A parameter whose variance is not positive
        (an estimate on a boundary) has ``nan`` for its standard error and
        interval.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, parameter)``, with columns ``estimate``,
            ``se``, ``lower <level>`` and ``upper <level>``.

        Examples
        --------
        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> model.summary().round(3)  # doctest: +NORMALIZE_WHITESPACE
                         estimate      se  lower 95%  upper 95%
        event parameter
        a     alpha        19.369  14.497      4.467     83.987
              beta          0.810   0.362      0.337      1.947
        b     alpha        21.141  19.356      3.514    127.186
              beta          0.664   0.332      0.249      1.770
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        level = f"{100 * (1 - alpha_ci):g}%"
        rows, events, names = [], [], []
        for cause in self.event_types:
            model = self.models[cause]
            estimates, cov = self._inference(cause, warn=False)
            for k, (value, (lo, hi)) in enumerate(
                zip(estimates, model.dist.bounds)
            ):
                events.append(cause)
                names.append(model.dist.parameter_names[k])
                rows.append(
                    [
                        value,
                        *parameter_interval(
                            value, cov[k, k], lo, hi, alpha_ci
                        ),
                    ]
                )
        return pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_arrays(
                [event_labels(events), names], names=["event", "parameter"]
            ),
            columns=["estimate", "se", f"lower {level}", f"upper {level}"],
            dtype=float,
        )

    def growth(self, x: float | None = None, alpha_ci: float = 0.05) -> Any:
        """
        Whether each cause is getting better, staying level or getting
        worse: one row per cause with its trend parameter, the test of no
        trend, and where the cause stands at ``x``.

        The trend of an intensity model is carried by one parameter:
        ``beta`` of ``CrowAMSAA`` and ``alpha`` of ``Duane`` (the intensity
        falls with time below 1, is constant at 1 and rises above it) and
        ``beta`` of ``CoxLewis`` (falls below 0, constant at 0, rises
        above). Each cause's row has that parameter's estimate and
        interval (``param_cb``), the Wald test that it equals its no-trend
        value, on the scale of the interval (the log of a positive
        parameter), and the conclusion at ``alpha_ci``; then the cause's
        intensity and MTBF at ``x`` with their bounds, and its share of
        the total intensity there.

        Parameters
        ----------
        x : float, optional
            The time at which the intensities, MTBFs and shares are read.
            By default the end of observation: the latest time any fitted
            item was observed to (kept by ``to_dict``).
        alpha_ci : float, optional
            The total tail probability of the intervals, and the level at
            which ``trend`` is judged. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``event``, with the columns

            - ``parameter``: the name of the trend parameter;
            - ``estimate``, ``lower <level>``, ``upper <level>``: its
              estimate and confidence interval;
            - ``no trend``: its value under a constant intensity;
            - ``p_value``: the two-sided p-value of the test that the
              parameter is at ``no trend``;
            - ``trend``: ``"increasing"`` (the intensity is rising: events
              of this type are becoming more frequent) or ``"decreasing"``
              when ``p_value < alpha_ci``, ``"none"`` otherwise, and
              ``"undetermined"`` where the parameter has no variance (an
              estimate on a boundary);
            - ``iif``, ``iif lower <level>``, ``iif upper <level>``: the
              cause's intensity at ``x`` and its bounds;
            - ``mtbf``, ``mtbf lower <level>``, ``mtbf upper <level>``:
              its MTBF at ``x`` and its bounds;
            - ``share``: the cause's share of the total intensity at ``x``.

        Raises
        ------
        ValueError
            If the model was fitted with ``dist=HPP``, whose intensity is
            constant by construction; if ``x`` is left out on a model with
            neither data nor a saved end of observation; and the refusal
            of a cause's model without a likelihood (``how="MSE"``).

        Notes
        -----
        ``trend="none"`` says the data do not show a trend, not that there
        is none: with few events of a cause the interval is wide.
        ``trend`` is ``"none"`` exactly when the interval contains the
        ``no trend`` value.

        Examples
        --------
        Two systems with events of types ``"a"`` and ``"b"``; with so few
        events neither shows a trend:

        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> table = model.growth()
        >>> columns = ["parameter", "estimate", "no trend", "p_value", "trend"]
        >>> table[columns].round(3)  # doctest: +NORMALIZE_WHITESPACE
              parameter  estimate  no trend  p_value trend
        event
        a          beta     0.810       1.0    0.638  none
        b          beta     0.664       1.0    0.414  none
        >>> table[["iif", "mtbf", "share"]].round(3)
        ... # doctest: +NORMALIZE_WHITESPACE
                 iif    mtbf  share
        event
        a      0.034  29.616  0.604
        b      0.022  45.147  0.396
        """
        import pandas as pd
        from scipy.stats import norm

        check_alpha_ci(alpha_ci)
        if own_name(self.dist) not in _TREND_PARAMETER:
            raise ValueError(
                "growth() needs an intensity model with a trend parameter, "
                "and this model was fitted with dist={}, whose intensity is "
                "constant by construction. Refit with dist=CrowAMSAA (the "
                "default), Duane or CoxLewis to estimate each cause's "
                "trend; the causes' constant rates are in summary().".format(
                    type(self.dist).__name__
                )
            )
        if x is None:
            x = self._end_of_observation()
            if x is None:
                raise ValueError(
                    "x is required: this model carries neither data nor a "
                    "saved end of observation, so give x, the time at which "
                    "to read each cause's intensity."
                )
        at = np.asarray(x, dtype=float)
        if at.ndim != 0 or not np.isfinite(at):
            raise ValueError(
                f"x must be one finite time; got {x!r}. Call growth() once "
                "for each time."
            )
        when = np.atleast_1d(at)
        name, null = _TREND_PARAMETER[own_name(self.dist)]
        level = f"{100 * (1 - alpha_ci):g}%"
        total = float(self._total("iif", when)[0])
        inference = {
            cause: self._inference(cause, warn=False)
            for cause in self.event_types
        }
        rows = []
        for cause in self.event_types:
            dist = self.models[cause].dist
            k = list(dist.parameter_names).index(name)
            estimates, cov = inference[cause]
            value, var = float(estimates[k]), float(cov[k, k])
            lo, hi = dist.bounds[k]
            _, lower, upper = parameter_interval(value, var, lo, hi, alpha_ci)
            p_value, trend = np.nan, "undetermined"
            if np.isfinite(lower):
                if lo is None:
                    z = (value - null) / np.sqrt(var)
                else:
                    z = (
                        np.log((value - lo) / (null - lo))
                        * (value - lo)
                        / np.sqrt(var)
                    )
                p_value = float(2.0 * norm.sf(abs(z)))
                trend = "none"
                if p_value < alpha_ci:
                    trend = "increasing" if value > null else "decreasing"
            rate = float(dist.iif(when, *self.models[cause].params)[0])
            cb = self._wald_cb(
                "iif", when, (cause,), alpha_ci, "two-sided", inference
            )[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                rows.append(
                    [
                        name,
                        value,
                        lower,
                        upper,
                        null,
                        p_value,
                        trend,
                        rate,
                        cb[0],
                        cb[1],
                        1.0 / rate,
                        1.0 / cb[1],
                        1.0 / cb[0],
                        rate / total,
                    ]
                )
        return pd.DataFrame(
            rows,
            index=pd.Index(
                event_labels(self.event_types),
                name="event",
                tupleize_cols=False,
            ),
            columns=[
                "parameter",
                "estimate",
                f"lower {level}",
                f"upper {level}",
                "no trend",
                "p_value",
                "trend",
                "iif",
                f"iif lower {level}",
                f"iif upper {level}",
                "mtbf",
                f"mtbf lower {level}",
                f"mtbf upper {level}",
                "share",
            ],
        )

    # --- forecasting -----------------------------------------------------

    def _superposed(self) -> _AllCauses:
        return _AllCauses(self)

    def forecast(
        self,
        age: ArrayLike | None = None,
        horizon: ArrayLike | None = None,
        n: ArrayLike | None = None,
        limit: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        event: Any = None,
        *,
        uncertainty: str | None = FIT_BY_DEFAULT,
    ) -> Any:
        """
        Forecast the events of units in service over a time ahead:
        :func:`surpyval.forecast` for this model, of events of type
        ``event`` or, without one, of events of any type.

        A unit at age :math:`a` has a Poisson number of events of a cause
        over the next :math:`h`, with mean :math:`\\Lambda_k(a + h) -
        \\Lambda_k(a)`. The causes are independent, so its number of
        events of any type is Poisson too, with the sum of the causes'
        means, and so is the count over all the units. The forecast gives
        the expected count and the prediction interval of the count, for
        each horizon and each period between horizons.

        A forecast is for a fleet over calendar periods; ``count``, on the
        models that have it, gives the distribution of the number of
        events in a period.

        Parameters
        ----------
        age : array_like, optional
            The current age of each unit (its time since new), at least 0.
            For a model fitted to data it may be left out: the units are
            then the fitted items, each at the end of its observation.
        horizon : scalar or array_like
            The time ahead to forecast over, or several increasing times
            ahead. Required.
        n : array_like, optional
            The number of units at each age; 1 each by default.
        limit : scalar or array_like, optional
            An age past which a unit's events are not counted.
        alpha_ci : float, optional
            The significance level of the prediction intervals (default
            0.05, a 95% interval).
        event : hashable, optional
            The event type to forecast; one of ``event_types``. By default
            events of every type are counted.
        uncertainty : {'fit', None}, optional
            ``'fit'`` (the default): the intervals carry the fitted
            intensities' uncertainty as well as the count's; ``None``:
            the intensities are taken as known (see
            :func:`surpyval.forecast`). Keyword only.

        Returns
        -------
        surpyval.Forecast
            As :func:`surpyval.forecast` returns for a Poisson process:
            ``expected``, ``lower`` and ``upper`` for each horizon, the
            same for each period, and each unit's expected count
            (``per_unit``).

        Raises
        ------
        ValueError
            As :func:`surpyval.forecast`; if ``age`` is left out on a model
            that carries no data (one restored with ``from_dict``); and
            for an ``event`` the model does not have.

        Notes
        -----
        By default the interval carries the uncertainty of the fit (each
        cause's, the causes being fitted apart), which
        :meth:`total_cif_cb` and :meth:`cif_cb` show; with
        ``uncertainty=None`` it is that of the count given the fitted
        intensities, too narrow with little data. The causes' expected
        counts add up to the forecast of every type; their interval ends
        do not.

        Examples
        --------
        The next 20 time units of the two fitted systems, each from the
        end of its observation at 60. Nine failures carry little
        information, so the interval with the fit's uncertainty (the
        default) is wider than that of the intensities taken as known:

        >>> from surpyval.recurrent import CauseSpecificNHPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
        >>> model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        >>> every = model.forecast(horizon=20)
        >>> every.expected.round(3), every.lower, every.upper
        (array([2.155]), array([0.]), array([7.]))
        >>> known = model.forecast(horizon=20, uncertainty=None)
        >>> known.lower, known.upper
        (array([0.]), array([5.]))
        >>> a = model.forecast(horizon=20, event="a")
        >>> b = model.forecast(horizon=20, event="b")
        >>> (a.expected + b.expected).round(3)
        array([2.155])

        A new unit's first 20 time units:

        >>> model.forecast(age=0.0, horizon=20).expected.round(3)
        array([1.99])
        """
        check_alpha_ci(alpha_ci)
        from surpyval.forecasting import forecast

        if event is None:
            return forecast(
                self,
                age,
                horizon,
                n=n,
                limit=limit,
                alpha_ci=alpha_ci,
                uncertainty=uncertainty,
            )
        self._check_cause(event)
        return forecast(
            self.models[event],
            age,
            horizon,
            n=n,
            limit=limit,
            alpha_ci=alpha_ci,
            uncertainty=uncertainty,
        )

    def plot(self, ax: Any = None) -> Any:
        """Overlay the fitted cause-specific CIFs on a single axis, over
        the observed time range of the data they were fitted to."""
        require_data(self, "plot")
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        x_plot = np.linspace(0, float(event_data(self).x.max()), 200)
        for cause in self.event_types:
            ax.plot(
                x_plot,
                self.cif(x_plot, cause),
                label=str(cause),
                color=plotting.next_color(ax),
                linewidth=(
                    plotting.LINE_WIDTH if plotting.theme_enabled() else None
                ),
            )
        plotting.style_axes(ax)
        plotting.style_legend(ax, title="Cause")
        label_axes(ax, getattr(self, "unit", None), "Mean cumulative function")
        return ax
