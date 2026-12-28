"""
This code was created for and sponsored by Cartiga (www.cartiga.com).
Cartiga makes no representations or warranties in connection with the code
and waives any and all liability in connection therewith. Your use of the
code constitutes acceptance of these terms.

Copyright 2022 Cartiga LLC
"""

from __future__ import annotations

import textwrap
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval import plotting
from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    check_n_boot,
    past_half,
    percentile_interval,
    warn_past_half,
)
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.aalen_johansen import (
    aalen_johansen_iif,
    aalen_johansen_variance,
    weighted_aalen_johansen,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    ordered_labels,
)
from surpyval.univariate.competing_risks.rmtl import (
    aalen_johansen_rmtl,
    rmtl_result,
)
from surpyval.univariate.nonparametric._npmle_proof import (
    warn_ends_before_an_entry,
)
from surpyval.univariate.nonparametric._scales import survival_bound
from surpyval.univariate.nonparametric._support import (
    check_support,
    on_support,
    support_from_dict,
)
from surpyval.univariate.nonparametric.kaplan_meier import kaplan_meier as km
from surpyval.univariate.nonparametric.nelson_aalen import nelson_aalen as na
from surpyval.univariate.nonparametric.nonparametric import (
    POINTWISE_BOUND_TYPES,
    warn_bounds_past_data,
)
from surpyval.univariate.regression.regression_data import (
    check_finite_event_times,
)
from surpyval.utils import (
    validate_cif_event,
    validate_cr_df_inputs,
    validate_cr_inputs,
    validate_event,
)
from surpyval.utils.data_formats import _get_idx, xcnt_handler, xcnt_to_xrd
from surpyval.utils.dataframe import frame_column
from surpyval.utils.deprecation import positional_option
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.surpyval_data import accepts_surpyval_data, needs_data
from surpyval.utils.units import axis_label, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    FG_BASELINE_OPTIONS,
    NO_LIKELIHOOD,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
)
from surpyval.utils.ways_out import names_its_missing_bounds, refuses_arguments

# The functions ``cb`` can bound ('R' and 'F' are aliases of 'sf' and 'ff',
# as for the single-event estimates).
_CB_ON = ("cif", "sf", "ff", "Hf", "R", "F")


def _refuse_bootstrap_options(n_boot: Any, random_state: Any) -> None:
    """The Aalen-Johansen plot's bands are not resampled: refuse the
    bootstrap's options rather than ignore them."""
    given = [
        name
        for name, value in (("n_boot", n_boot), ("random_state", random_state))
        if value is not None
    ]
    if given:
        raise ValueError(
            f"{' and '.join(given)} {'is' if len(given) == 1 else 'are'} "
            "for the bootstrap bounds of a CompetingRisks fitted to left- "
            "or interval-censored rows (estimator 'NPMLE'). This model is "
            "the Aalen-Johansen estimate, whose plotted bounds are from its "
            "variance (Aalen's, or Greenwood's for sf): leave them out "
            "(cb(method='bootstrap') gives its bootstrap bounds)."
        )


def _settled(r: npt.NDArray, d: npt.NDArray) -> bool:
    """Whether an estimate on the events ``d`` (numbers at risk ``r``)
    is settled past its last time: its product-limit survival reaches 0,
    so no unit is left to move it there."""
    return float(np.prod(1.0 - d / r)) <= 1e-12


def _aj_table(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    cause: npt.NDArray,
    t: npt.NDArray | None,
    k: int,
) -> tuple:
    """The Aalen-Johansen table of rows ``(x, c, n)`` (``t`` their
    ``(N, 2)`` truncation bounds, or None), each event row's cause an
    index in ``cause``: the distinct times, the numbers at risk, the
    events, and the events of each of the ``k`` causes (one row each)."""
    unique_x, r, d = xcnt_to_xrd(x, c, n, t)
    # Every x is one of unique_x, so its column is found with searchsorted;
    # np.add.at sums the counts in row order (#515).
    d_e = np.zeros((k, len(unique_x)))
    events = c != 1
    np.add.at(
        d_e,
        (cause[events], np.searchsorted(unique_x, x[events])),
        n[events],
    )
    return unique_x, r, d, d_e


def _table_value(
    table: tuple, on: str, k: int | None, how: str, q: npt.NDArray
) -> npt.NDArray:
    """What ``cb`` bounds, of the Aalen-Johansen ``table``
    (:func:`_aj_table`), at the times ``q``: cause ``k``'s cumulative
    incidence (``on="cif"``), or the all-cause (``k=None``) or cause
    ``k``'s net ``sf``, ``ff`` or ``Hf`` by ``how``. Before the first
    time it is the start (0, or 1 on ``sf``). Past the last time it is
    held where the estimate is settled there (no unit left event-free,
    :func:`_settled`), and is NaN otherwise: it is not estimated."""
    ux, r, d, d_e = table
    if on == "cif":
        assert k is not None
        values = np.cumsum(aalen_johansen_iif(km(r, d), d_e / r)[k])
        start, dd = 0.0, d
    else:
        dd = d if k is None else d_e[k]
        S = km(r, dd) if how == "Kaplan-Meier" else na(r, dd)
        with np.errstate(divide="ignore"):
            values = {"sf": S, "ff": 1.0 - S, "Hf": -np.log(S)}[on]
        start = 1.0 if on == "sf" else 0.0
    idx = np.searchsorted(ux, q, side="right") - 1
    out = np.where(idx < 0, start, values[np.clip(idx, 0, len(ux) - 1)])
    if _settled(r, dd):
        return out
    return np.where(q > ux[-1], np.nan, out)


#: What a bootstrap resample of ``rmtl`` that stops short of ``tau``
#: raises (left out and counted apart from the refits that fail).
_PAST_DATA = "tau is past the resample's data"


@refuses_fit_bayes(
    "CompetingRisks",
    STEP_FUNCTION,
    "Use ParametricCompetingRisks.fit_bayes.",
)
@names_its_missing_bounds
class CompetingRisks(SerialisableMixin):
    """
    Non-parametric competing-risks estimate: the Aalen-Johansen cumulative
    incidence function (CIF) of each cause, and the all-cause and
    cause-specific (net) hazards and survival.

    Each unit fails from one of several causes ``e`` (or is right-censored,
    with no cause). The cumulative incidence of cause :math:`j` is the
    probability of failing *from that cause* by time :math:`t` while the
    others still act,

    .. math::
        F_j(t) = \\sum_{t_i \\le t} S(t_{i-1}) \\frac{d_{ij}}{r_i},

    with :math:`S` the all-cause Kaplan-Meier survival, :math:`d_{ij}` the
    failures from cause :math:`j` at :math:`t_i` and :math:`r_i` the number
    at risk. The CIFs of all causes add up to the all-cause failure
    probability.

    With delayed entry (left truncation, ``tl``) a unit is at risk only
    between its entry and its exit, :math:`tl < t \\le x`, so :math:`r_i`
    counts the units that have entered before :math:`t_i` and not yet
    left. The estimates are then conditional on surviving to the earliest
    entry, as those of ``KaplanMeier`` with ``tl`` are.

    Failures found at inspections (left-censored, ``c = -1``, or
    interval-censored, ``c = 2`` or a window ``[xl, xr]``) have no exact
    time, so for data with any such row ``fit`` gives instead the
    non-parametric maximum-likelihood estimate (NPMLE) of the cumulative
    incidences (Hudgens, Satten and Longini 2001), the competing-risks
    form of Turnbull's estimate; it also takes failures whose cause was
    not recorded (``masked="include"``). Data with only exact and
    right-censored rows keep the Aalen-Johansen estimate. ``estimator``
    says which was used (``"Aalen-Johansen"`` or ``"NPMLE"``); see
    :meth:`fit` for what each offers.

    Call the class method ``CompetingRisks.fit`` (or ``fit_from_df``); it
    returns a fitted instance.

    References
    ----------
    Hudgens, M. G., Satten, G. A. and Longini, I. M. (2001),
    "Nonparametric maximum likelihood estimation for competing risks
    survival data subject to interval censoring and truncation",
    Biometrics 57, 74-80.
    """

    #: The source DataFrame when fitted via ``fit_from_df`` (named so it
    #: does not shadow the density method ``df``, #253).
    source_df: Any
    # Attributes populated by ``fit`` / ``from_dict``; declared for the type
    # checker.
    event_idx_map: dict
    n_event_types: int
    x: np.ndarray
    d: np.ndarray
    r: np.ndarray
    h0: np.ndarray
    H0: np.ndarray
    S: np.ndarray
    d_e: np.ndarray
    h0_e: np.ndarray
    H0_e: np.ndarray
    IIF: np.ndarray
    CIF: np.ndarray
    #: The estimate: ``"Aalen-Johansen"`` (exact and right-censored data)
    #: or ``"NPMLE"`` (data with left- or interval-censored rows, or
    #: masked causes); see :meth:`fit`.
    estimator: str = "Aalen-Johansen"
    #: The survival estimator ``sf``/``ff``/``Hf`` report:
    #: ``"Kaplan-Meier"`` (product limit) or ``"Nelson-Aalen"`` (``exp(-H)``).
    how: str = "Kaplan-Meier"
    #: The ``(lower, upper)`` interval the estimate is defined on, set by
    #: :meth:`set_support`; ``None`` (the default) when it has not been set.
    support: tuple[float, float] | None = None
    #: Whether the model was fitted with weights ``w``: its variances are
    #: then the robust (infinitesimal jackknife) ones.
    weighted: bool = False
    #: The effective sample size of the weights, ``(sum n w)^2 / sum n
    #: w^2``, of a weighted fit; None otherwise.
    effective_n: float | None = None
    #: A weighted fit's robust variances: of each cause's cumulative
    #: incidence (``cif_var``, one row per cause), of the log of the
    #: survival by the fitted ``how`` (``log_sf_var``: all causes, then each
    #: cause's net survival) and of the log of the all-cause Kaplan-Meier
    #: survival (``log_sf_var_km``, for the stacked plot's bounds).
    cif_var: np.ndarray
    log_sf_var: np.ndarray
    log_sf_var_km: np.ndarray
    #: What the cumulative incidences are among all distributions of the
    #: time and the cause, one of ``utils.no_maximum.MAXIMUM_STATES``.
    #: ``"verified"``: none gives the data a higher probability. With exact
    #: and right-censored rows that is so of the Aalen-Johansen estimate by
    #: its formula, but for ``"no finite maximum"``, where every unit at risk
    #: failed before others entered. (``sf`` is one less their sum with
    #: ``how="Kaplan-Meier"``, the default; with ``how="Nelson-Aalen"`` it is
    #: another estimate.)
    maximum: str = "unknown"
    #: The most that any distribution's log-likelihood can be above theirs,
    #: where ``maximum`` is ``"verified"``.
    maximum_gap: float | None = None
    #: The rows an unweighted Aalen-Johansen estimate was fitted to
    #: (``x``, ``c``, ``n``, each event's cause index or -1, and the
    #: ``(N, 2)`` truncation bounds or None), which the bootstrap
    #: resamples; None for a model without them (``from_dict``).
    _rows: tuple | None = None

    # -- serialisation -----------------------------------------------------

    _SERIALISED_ARRAYS = (
        "x",
        "d",
        "r",
        "h0",
        "H0",
        "S",
        "d_e",
        "h0_e",
        "H0_e",
        "IIF",
        "CIF",
    )

    _WEIGHTED_ARRAYS = ("cif_var", "log_sf_var", "log_sf_var_km")

    def to_dict(self) -> dict:
        """
        Serialise this fitted nonparametric competing-risks model to a plain,
        JSON-serialisable dict: the event index map and the fitted step arrays
        (the shared baseline plus the per-event incidence and cumulative-
        incidence functions). The reloaded model reproduces every prediction
        exactly. A model fitted with weights ``w`` also keeps its robust
        variances and is stamped schema 4, which older readers refuse.
        """
        out: dict = {
            "model": "CompetingRisks",
            # list of [event, index] pairs to preserve the event key types
            "event_idx_map": [
                [to_native(k), int(v)] for k, v in self.event_idx_map.items()
            ],
            "n_event_types": int(self.n_event_types),
            # Stored under "method", the argument's old name, so files
            # written before the rename still load.
            "method": self.how,
        }
        for name in self._SERIALISED_ARRAYS:
            out[name] = np.asarray(getattr(self, name), dtype=float).tolist()
        # Only when set: without it the dictionary is readable by v0.20.
        if self.support is not None:
            out["support"] = [float(v) for v in self.support]
        if self.weighted:
            # Schema 4: a reader without weights would bound the estimate
            # with the classical variances.
            out["weighted"] = True
            out["effective_n"] = float(self.effective_n)  # type: ignore
            for name in self._WEIGHTED_ARRAYS:
                out[name] = np.asarray(
                    getattr(self, name), dtype=float
                ).tolist()
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CompetingRisks:
        """Rebuild a nonparametric competing-risks model from a dict (of
        either estimator)."""
        require_model_tag(
            model_dict, "CompetingRisks", "a competing-risks model"
        )
        if model_dict.get("estimator", "Aalen-Johansen") != "Aalen-Johansen":
            from surpyval.univariate.competing_risks.nonparametric import (
                interval_competing_risks as icr,
            )

            if model_dict["estimator"] != icr.NPMLE:
                raise ValueError(
                    "Unknown CompetingRisks estimator "
                    f"{model_dict['estimator']!r} in the dict: this "
                    "SurPyval reads 'Aalen-Johansen' and 'NPMLE'. Upgrade "
                    "surpyval to load it."
                )
            return icr._IntervalCompetingRisks._from_npmle_dict(model_dict)
        out = cls()
        out.event_idx_map = {
            label_from_native(k): int(v)
            for k, v in model_dict["event_idx_map"]
        }
        out.n_event_types = int(model_dict["n_event_types"])
        # dicts written before the method was stored reported exp(-H),
        # whatever the default of ``fit`` is now (#2512)
        out.how = model_dict.get("method", "Nelson-Aalen")
        for name in cls._SERIALISED_ARRAYS:
            setattr(out, name, np.array(model_dict[name], dtype=float))
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = float(model_dict["effective_n"])
            for name in cls._WEIGHTED_ARRAYS:
                setattr(out, name, np.array(model_dict[name], dtype=float))
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        support = support_from_dict(model_dict)
        if support is not None:
            out.set_support(*support)
        return out

    def __repr__(self) -> str:
        out = """\
        Competing Risk model with events:
        {events}
        """.format(events=list(self.event_idx_map.keys()))
        out = textwrap.dedent(out)
        if self.weighted:
            out += (
                f"Weights: effective sample size {self.effective_n:.4g}; "
                "robust variance\n"
            )
        return out

    def set_support(self, lower: float, upper: float) -> CompetingRisks:
        """
        Give the estimate an explicit support, ``[lower, upper]``.

        Without one, every function starts at its initial value before the
        first time and holds its last value after the last, however far
        from the data. With a support set, they do so only within them:

        - in ``[lower, x[0])``: ``sf`` 1, and ``ff``, ``Hf``, ``hf``,
          ``df``, ``iif`` and ``cif`` 0;
        - in ``(x[-1], upper]``: the value at the last time, carried
          (for ``hf``, ``df`` and ``iif``, as without bounds, that of the
          step containing the last time);
        - outside ``[lower, upper]``: NaN.

        ``x[0]`` and ``x[-1]`` are the first and last observed times,
        failures or censorings. The variable need not be time: ``lower``
        may be negative, and either bound infinite. The bounds are kept
        by ``to_dict``.

        Parameters
        ----------
        lower : float
            The lower end of the support; at most the first time, ``x[0]``.
        upper : float
            The upper end; at least the last time, ``x[-1]``, and above
            ``lower``.

        Returns
        -------
        CompetingRisks
            The model itself, so the call can be chained.

        Raises
        ------
        ValueError
            If a bound is NaN or not a number, ``lower`` is not below
            ``upper``, or the bounds do not contain the observed times.

        Examples
        --------
        >>> from surpyval.univariate.competing_risks import CompetingRisks
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = CompetingRisks.fit(x, e).set_support(0, 20)
        >>> model.cif([-1, 0.5, 5, 15, 25], 'a').round(4)
        array([   nan, 0.    , 0.3167, 0.6083,    nan])
        """
        self.support = check_support(
            lower,
            upper,
            float(self.x[0]),
            float(self.x[-1]),
            ("the first time", "the last time"),
        )
        return self

    def _within_support(
        self, x: npt.ArrayLike, f: Any, start: float
    ) -> npt.NDArray:
        """``f(x)``, restricted to the support when one is set (see
        :meth:`set_support`)."""
        if self.support is None:
            return f(x)
        return on_support(
            self.support, float(self.x[0]), float(self.x[-1]), x, f, start
        )

    def _f(self, f: str, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        validate_event(self.event_idx_map, event)
        # Look up a flat copy of the query and give the result its shape
        # back: the sort-based index of a 2-D query spread it over 4-D.
        shape = np.shape(np.atleast_1d(x))
        idx, rev = _get_idx(self.x, np.ravel(x))

        if f == "h":
            arr = self.h0_e
        elif f == "H":
            arr = self.H0_e
        elif f == "IIF":
            arr = self.IIF
        elif f == "CIF":
            arr = self.CIF

        if f == "df":
            out = self._masses(event)[idx][rev]
        elif event is None:
            out = arr.sum(axis=0)[idx][rev]
        else:
            e = self.event_idx_map[event]
            out = arr[e, idx][rev]
        # Query times before the first observed time have index -1, which
        # would otherwise wrap to the *last* step value; every step function
        # here (hazard, cumulative hazard, IIF, CIF) is zero before the
        # first event time.
        out = np.where(idx[rev] < 0, 0.0, out)
        # A missing time sorts past the last step; it has no value.
        out = np.where(np.isnan(np.ravel(x).astype(float)), np.nan, out)
        return out.reshape(shape)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Hazard (the Nelson-Aalen increment ``d / r`` at the last observed
        time at or before ``x``: a jump, not a rate), all causes
        (``event=None``) or one cause.
        """
        return self._within_support(x, lambda q: self._f("h", q, event), 0.0)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Cumulative hazard, all causes (``event=None``) or one cause, by the
        estimator the model was fitted with (``how``). With Kaplan-Meier (the
        default) it is ``-log`` of the product-limit survival, infinite where
        that is 0; with Nelson-Aalen it is the sum of the hazard increments
        ``d / r``. So ``sf == exp(-Hf)`` either way.
        """

        def H(q: npt.ArrayLike) -> npt.NDArray:
            if self.how == "Kaplan-Meier":
                # 0.0 - log, not -log: where the survival is 1 (before
                # the first time, or the cause's) -log(1) is -0.0 (#728).
                with np.errstate(divide="ignore"):
                    return 0.0 - np.log(self._product_limit(q, event))
            return self._f("H", q, event)

        return self._within_support(x, H, 0.0)

    def _product_limit(self, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        """The product-limit survival, all causes or one cause's (net)."""
        validate_event(self.event_idx_map, event)
        if event is None:
            increments = self.h0
        else:
            increments = self.h0_e[self.event_idx_map[event]]
        S = np.cumprod(1.0 - increments)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        idx = np.searchsorted(self.x, x, side="right") - 1
        out = np.where(idx >= 0, S[np.maximum(idx, 0)], 1.0)
        return np.where(np.isnan(x), np.nan, out)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Survival, all causes (``event=None``) or the net survival from one
        cause, by the estimator the model was fitted with (``how``): the
        product limit (Kaplan-Meier, the default) or ``exp(-H)``
        (Nelson-Aalen). By the product limit the all-cause survival and the
        causes' cumulative incidences add up to 1 at every time, and it is 0
        from the last time on if every unit still watched failed there.
        The one-cause survival treats the other causes as censoring, so it
        is *not* the probability of escaping that cause in the presence of
        the others -- use :meth:`cif` for that.
        """
        if self.how == "Kaplan-Meier":
            return self._within_support(
                x, lambda q: self._product_limit(q, event), 1.0
            )
        return np.exp(-self.Hf(x, event=event))

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        ``1 - sf``: all causes, or the net failure probability from one
        cause with the others removed (treated as censoring). For the
        probability of failing *from* a cause while the others still act,
        use :meth:`cif`.

        The all-cause ``ff`` is by the estimator the model was fitted with
        (``how``). The cumulative incidences always use the Kaplan-Meier
        survival, so with ``how="Kaplan-Meier"`` (the default) they add up to
        ``ff`` at every time; with ``how="Nelson-Aalen"``,
        ``ff = 1 - exp(-H)`` is below their sum from the first event on.

        .. versionchanged:: 0.37
           By Kaplan-Meier unless ``how`` says otherwise (it was by
           Nelson-Aalen), as are ``sf`` and ``Hf``.

        Examples
        --------
        >>> from surpyval import CompetingRisks
        >>> x, e = [5, 5, 8], ["A", "B", None]
        >>> model = CompetingRisks.fit(x, e)
        >>> float(model.ff(5).round(4))
        0.6667
        >>> float((model.cif(5, "A") + model.cif(5, "B")).round(4))
        0.6667
        >>> na = CompetingRisks.fit(x, e, how="Nelson-Aalen")
        >>> float(na.ff(5).round(4))
        0.4866
        """
        return 1 - self.sf(x, event=event)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        The probability mass at each event time: the drop of the model's own
        ``sf`` there, all causes (``event=None``) or one cause's net
        survival, by the estimator the model was fitted with (``how``). Like
        :meth:`hf` and :meth:`iif` it is a jump, not a density per unit of
        time, and between two observed times it is that of the earlier one.

        By Kaplan-Meier (the default) it is ``hf`` times the survival just
        before, and that of all causes is the sum of the causes'
        :meth:`iif`. The masses up to a time add up to ``ff`` there.

        .. versionchanged:: 0.37
           It was ``hf * sf``, with the survival after the failures: too
           small, and 0 where every unit at risk failed.

        Examples
        --------
        >>> from surpyval import CompetingRisks
        >>> x = [10, 10, 10, 20, 30]
        >>> model = CompetingRisks.fit(x, ["a", "a", "b", "b", "a"])
        >>> model.df([10, 20, 30]).round(4)
        array([0.6, 0.2, 0.2])
        >>> model.iif([10, 20, 30], "a").round(4)
        array([0.4, 0. , 0.2])
        """
        return self._within_support(x, lambda q: self._f("df", q, event), 0.0)

    def _masses(self, event: Any) -> npt.NDArray:
        """The drop of the survival at each of the model's times, all causes
        or one cause's (net): from the shares that failed, so that a small
        one keeps its digits, and one from 1 to 0 is 1."""
        h = self.h0 if event is None else self.h0_e[self.event_idx_map[event]]
        if self.how == "Kaplan-Meier":
            after, share = np.cumprod(1.0 - h), h
        else:
            after, share = np.exp(-np.cumsum(h)), -np.expm1(-h)
        return np.concatenate([[1.0], after[:-1]]) * share

    @keeps_query_shape
    def iif(self, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        """
        Instantaneous incidence of cause ``event``: the step of the
        cumulative incidence at each event time,
        :math:`S(t_{i-1}) d_{ij} / r_i`, of the last observed time at or
        before ``x``.
        """
        validate_cif_event(event)
        return self._within_support(x, lambda q: self._f("IIF", q, event), 0.0)

    @keeps_query_shape
    def cif(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Cumulative incidence of cause ``event`` at ``x``: the probability of
        having failed from that cause by ``x``, with the other causes still
        acting. ``event`` is required.
        """
        validate_cif_event(event)
        return self._within_support(x, lambda q: self._f("CIF", q, event), 0.0)

    def innermost_intervals(self, event: Any) -> dict:
        """
        Where cause ``event``'s probability mass lies, and how much:
        ``{"lower": ..., "upper": ..., "mass": ...}``, in time order.

        For the Aalen-Johansen estimate (exact times) each mass is at a
        failure time of the cause, ``lower == upper``, and is the step of
        its cumulative incidence there (:meth:`iif`). For the NPMLE
        (``estimator == "NPMLE"``) the data say only that each mass is
        somewhere in ``(lower, upper]``; masses of 0 are intervals the
        estimate could have used but did not.

        Examples
        --------
        >>> from surpyval import CompetingRisks
        >>> model = CompetingRisks.fit([1, 2, 3, 4], ["a", "b", "a", None])
        >>> model.innermost_intervals("a")["upper"]
        array([1., 3.])
        """
        validate_event(self.event_idx_map, event)
        validate_cif_event(event)
        k = self.event_idx_map[event]
        at = self.d_e[k] > 0
        return {
            "lower": np.asarray(self.x, dtype=float)[at],
            "upper": np.asarray(self.x, dtype=float)[at],
            "mass": np.asarray(self.IIF[k], dtype=float)[at],
        }

    def _scale_name(self, method: str, bound_type: Any) -> Any:
        """``bound_type`` by its name since v0.30 (see ``scale_name``)."""
        from surpyval.univariate.nonparametric._scales import scale_name

        return scale_name(f"CompetingRisks.{method}", bound_type)

    @keeps_query_shape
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
        method: str = "wald",
    ) -> npt.NDArray:
        r"""
        Pointwise confidence bounds on the cumulative incidence of cause
        ``event`` (``on="cif"``, the default), or on the survival, failure
        probability or cumulative hazard (``on="sf"``, ``"ff"``, ``"Hf"``)
        of all causes (``event=None``) or one cause's net ones.

        The cumulative incidence's variance is Aalen's (1978) estimate,
        the one R's ``cmprsk::cuminc`` reports as ``var`` (see
        :func:`~surpyval.univariate.competing_risks.aalen_johansen.aalen_johansen_variance`).
        It is the same whichever ``how`` the model was fitted with, as the
        cumulative incidence is. The bounds on ``sf``, ``ff`` and ``Hf``
        are those of the single-event estimate of the same data (the
        all-cause failures, or the cause's with the other causes
        censored), by the fitted ``how``: ``KaplanMeier``'s ``cb``
        (Greenwood's variance) or ``NelsonAalen``'s (Aalen's).

        For a model fitted with weights ``w`` every variance is the robust
        (infinitesimal jackknife) one instead: the cumulative incidence's
        is that of R's ``survfit(Surv(x, factor(e)) ~ 1, weights =
        w)$std.err`` (see
        :func:`~surpyval.univariate.competing_risks.aalen_johansen.weighted_aalen_johansen`)
        up to the first failure of a unit with more than half of the weight
        at risk, and mostly larger from there on, where R's is too small;
        and the bounds on ``sf``, ``ff`` and ``Hf`` are those of the
        weighted ``KaplanMeier`` or ``NelsonAalen`` fit of the same data.

        The bounds hold at each ``x`` separately.

        Parameters
        ----------
        x : array_like
            The times at which to bound the function.
        event : optional
            The cause; required for ``on="cif"``. For ``sf``, ``ff`` and
            ``Hf``, ``None`` (the default) is all causes and a cause its
            net function (the other causes treated as censoring).
        on : ('cif', 'sf', 'ff', 'Hf'), str, optional
            The function to bound ('R' and 'F' are accepted for 'sf' and
            'ff'). Defaults to 'cif'.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95%
            interval.
        bound : ('two-sided', 'lower', 'upper'), str, optional
            The two-sided interval (the default), with one row per ``x``
            and the columns ``[lower, upper]``, or one side. A one-sided
            bound puts all of ``alpha_ci`` on one side, so it equals that
            end of the two-sided interval at ``2 * alpha_ci``.
        bound_type : ('log-log', 'plain'), str, optional
            'log-log' (the default) forms the interval on the log(-log)
            scale,
            :math:`\hat{F}^{\exp(\pm z\,\hat{\sigma} / (\hat{F}\log
            \hat{F}))}` for the cumulative incidence (Choudhury, 2002),
            which keeps it within [0, 1]; 'plain' is
            :math:`\hat{F} \pm z\,\hat{\sigma}`, which can leave it. For
            ``sf``, ``ff`` and ``Hf`` it is the single-event ``cb``'s
            ``bound_type``, which also takes 'log', 'logit', 'arcsine',
            'peto' and 'rothman' (see ``KaplanMeier.cb``). (The names
            'exp' and 'normal' were removed in v0.31.)
        n_boot, random_state : optional
            The number of bootstrap resamples (default 1000) and their seed
            (``None``, the default, seeds from numpy's global RNG), with
            ``method='bootstrap'``; the Wald bounds refuse them.
        method : ('wald', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            normal-approximation interval on the scale ``bound_type`` gives
            (``method`` is the kind of bound, ``bound_type`` the scale of
            this one).

            ``'bootstrap'`` is the case bootstrap's percentile interval
            (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
            Hinkley 1997, sections 3.5 and 5.2.2): the units (a row of
            count ``n`` is ``n`` units), each with its time, cause and
            entry, are drawn with replacement ``n_boot`` times, the
            Aalen-Johansen estimate is refitted to each resample, and the
            bounds at each ``x`` are the ``alpha_ci / 2`` and ``1 -
            alpha_ci / 2`` levels of the refits' ``on`` there (for
            ``'sf'``, ``'ff'`` and ``'Hf'``, the single-event estimate by
            the fitted ``how``), each the ``(n_boot + 1) p``-th smallest.
            A refit past its own last time has no value there (it is not
            estimated) unless no unit was left event-free, which settles
            it, and is left out of that ``x``'s interval. ``bound_type``
            does not apply to it. A model fitted with weights ``w``
            refuses it (a weighted bootstrap is not built), naming
            ``'wald'``, as does a model restored by ``from_dict``, which
            does not carry its rows.

            ``'lr'`` is refused (the estimate is non-parametric, with no
            likelihood to profile), with a ``ValueError`` that says what
            to use instead.

        Returns
        -------
        numpy array
            The bounds at each ``x``: ``[lower, upper]`` rows for a
            two-sided bound, one value per ``x`` for one side.

        Raises
        ------
        ValueError
            If ``on``, ``bound`` or ``bound_type`` is not one of the values
            above, ``alpha_ci`` is not between 0 and 1, ``event`` is not a
            cause of the model, or ``on="cif"`` without an ``event``.

        Notes
        -----
        Where the variance is zero the bounds are the estimate: before the
        cause's first event the cumulative incidence is exactly 0, and so
        are both bounds; before the first observed time they are the
        estimate's initial value (0, or 1 on ``sf``). Above the last
        observed time they are NaN, with a warning naming the times (the
        estimate only holds its last value there), unless the model has a
        support (see :meth:`set_support`): then the bounds at the last time
        are carried to ``upper``, and they are NaN outside ``[lower,
        upper]``. If a cause's cumulative incidence reaches 1 (every
        failure from that cause and no one left at risk) the 'exp' upper
        bound there is 1 and the lower bound the largest one before it.

        There are no bounds on ``hf``, ``df`` or ``iif``, by design and as
        for the single-event estimates (``KaplanMeier.cb`` refuses 'hf'
        and 'df' too): they are the jumps of the step estimate, point
        masses at the event times and 0 between them, so a pointwise
        interval would be one about a single time's increment and nothing
        anywhere else. Bound the cumulative functions instead.

        References
        ----------
        Aalen, O. (1978), "Nonparametric estimation of partial transition
        probabilities in multiple decrement models", *The Annals of
        Statistics*, 6(3), 534-545.

        Choudhury, J. B. (2002), "Non-parametric confidence interval
        estimation for competing risks analysis: application to
        contraceptive data", *Statistics in Medicine*, 21(8), 1129-1144.

        Examples
        --------
        >>> from surpyval.univariate.competing_risks import CompetingRisks
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = CompetingRisks.fit(x, e)
        >>> model.cif([0.5, 5, 9], 'a').round(4)
        array([0.    , 0.3167, 0.4333])
        >>> model.cb([0.5, 5, 9], 'a').round(4)
        array([[0.    , 0.    ],
               [0.0616, 0.6222],
               [0.106 , 0.7323]])
        >>> model.cb(5, 'a', bound='upper').round(4)
        np.float64(0.5787)

        The all-cause survival, by the fitted ``how`` (here Kaplan-Meier, the
        default):

        >>> model.cb(5, on='sf').round(4)
        array([0.2298, 0.8207])
        """
        method = self._check_aj_method("cb", method)
        if method != "bootstrap":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_alpha_ci(alpha_ci)
        check_option(
            "on",
            on,
            _CB_ON,
            "Bounds on the hazard, the density or the incidence increments "
            "('hf', 'df', 'iif') are not available: they are the jumps of "
            "the step estimate at the event times, which the single-event "
            "estimates do not bound either. Bound the cumulative functions "
            "('cif', 'sf', 'ff', 'Hf') instead.",
        )
        check_option("bound", bound, BOUNDS)
        bound_type = self._scale_name("cb", bound_type)
        if on == "cif":
            check_option(
                "bound_type",
                bound_type,
                ("log-log", "plain"),
                "The cumulative incidence is bounded on the log(-log) "
                "scale ('log-log') or plainly ('plain'); the other types "
                "are for the survival ('sf', 'ff', 'Hf').",
            )
        else:
            check_option("bound_type", bound_type, POINTWISE_BOUND_TYPES)
        validate_event(self.event_idx_map, event)
        if on == "cif":
            validate_cif_event(event)
        if method == "bootstrap":
            return self._bootstrap_cb(
                x, event, on, alpha_ci, bound, n_boot, random_state
            )
        if on != "cif":
            return self._single_event(event).cb(
                x,
                on=on,
                alpha_ci=alpha_ci,
                bound=bound,
                bound_type=bound_type,
            )
        ends = self._cif_bounds(
            self.event_idx_map[event], alpha_ci, bound, bound_type
        )

        def step(q: npt.ArrayLike) -> npt.NDArray:
            idx = np.searchsorted(self.x, q, side="right") - 1
            out = np.column_stack([v[np.maximum(idx, 0)] for v in ends])
            # Exactly 0 before the first time, as the estimate.
            out = np.where((idx < 0)[:, None], 0.0, out)
            return out if bound == "two-sided" else out[:, 0]

        first, last = float(self.x[0]), float(self.x[-1])
        if self.support is not None:
            support = self.support
        else:
            # As the single-event step estimates' bounds (#665): NaN, with
            # a warning, past the last time.
            support = (-np.inf, last)
            xf = np.atleast_1d(np.asarray(x, dtype=float))
            past = np.unique(xf[xf > last])
            if past.size:
                warn_bounds_past_data("cb", last, past, "cif")
        return on_support(support, first, last, x, step, 0.0)

    def _check_aj_method(self, name: str, method: Any) -> str:
        """The ``method`` check of ``cb`` and ``rmtl``: ``'wald'``, or
        ``'bootstrap'`` where the model can be resampled (it holds its
        rows, and has no weights)."""
        from surpyval.utils.validation import canonical_bound_method

        if self.weighted and (
            canonical_bound_method(method, ("wald", "bootstrap"))
            == "bootstrap"
        ):
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                f"{name}(method='bootstrap')",
                "a weighted bootstrap of the Aalen-Johansen estimate is "
                "not built",
                "Use method='wald' (the default), whose variance is the "
                "robust one.",
            )
        bootstrap: Any = None
        if self._rows is None:
            bootstrap = (
                "the bootstrap refits the rows the model was fitted to, "
                "which a model restored by from_dict does not carry",
                "method='wald' (the default), or refit the model",
            )
        offered = ("wald",) if bootstrap else ("wald", "bootstrap")
        return check_bound_method(
            self, name, method, offered, lr=NO_LIKELIHOOD, bootstrap=bootstrap
        )

    def _resampling(self) -> Resampling:
        """The case bootstrap of the estimate (:mod:`surpyval._bootstrap`):
        the units (a row of count ``n`` is ``n`` units) drawn with
        replacement, each with its time, cause and entry, and the
        Aalen-Johansen table refitted to each resample
        (:func:`_aj_table`), with the model's causes."""
        assert self._rows is not None
        x, c, n, cause, t = self._rows
        k = self.n_event_types

        def refit(resample: Resample) -> tuple:
            keep = resample.counts > 0
            return _aj_table(
                x[keep],
                c[keep],
                resample.counts[keep].astype(float),
                cause[keep],
                None if t is None else t[keep],
                k,
            )

        return Resampling(n, refit)

    def _bootstrap_cb(
        self,
        x: npt.ArrayLike,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cb(method='bootstrap')``: the percentile interval of the
        refits' ``on`` at each time (Efron 1981; Efron and Tibshirani
        1993, ch. 13; Davison and Hinkley 1997, section 5.2.2), within the
        support as the Wald bounds are. A refit past its own last time
        has no value there (it is not estimated, as the model's own bounds
        say), and is left out of that time's interval."""
        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        k = None if event is None else self.event_idx_map[event]
        own = (self.x, self.r, self.d, self.d_e)

        def step(q: npt.ArrayLike) -> npt.NDArray:
            q = np.atleast_1d(np.asarray(q, dtype=float))
            fits = bootstrap_draws(
                self._resampling(),
                lambda table: _table_value(table, on, k, self.how, q),
                n_boot,
                random_state,
            )
            fits.warn(likelihood=False, advice="treat the bounds as rough")
            return percentile_interval(
                fits.values.reshape(-1, q.size),
                alpha_ci,
                bound,
                _table_value(own, on, k, self.how, q),
                nan_skip=True,
                instead="method='wald'",
                alternative="method='wald'",
            )

        first, last = float(self.x[0]), float(self.x[-1])
        if self.support is not None:
            support = self.support
        else:
            support = (-np.inf, last)
            xf = np.atleast_1d(np.asarray(x, dtype=float))
            past = np.unique(xf[xf > last])
            if past.size:
                warn_bounds_past_data("cb", last, past, on)
        start = 1.0 if on == "sf" else 0.0
        return on_support(support, first, last, x, step, start)

    def _cif_bounds(
        self, k: int, alpha_ci: float, bound: str, bound_type: str
    ) -> list[npt.NDArray]:
        """The bounds of cause ``k``'s cumulative incidence at each
        distinct time: ``[lower, upper]``, or the one side asked for."""
        from scipy.stats import norm

        F = self.CIF[k]
        if self.weighted:
            var = self.cif_var[k]
        else:
            var = aalen_johansen_variance(self.r, self.d, self.d_e[k])
        z = norm.ppf(1.0 - alpha_ci / (2.0 if bound == "two-sided" else 1.0))
        se = np.sqrt(var)
        if bound_type == "plain":
            lower, upper = F - z * se, F + z * se
        else:
            # The incidence is 1 only where one cause had every failure
            # and no one is left (up to the round-off of its running sum).
            one = F >= 1.0 - 1e-12
            inside = (var > 0) & ~one
            with np.errstate(divide="ignore", invalid="ignore"):
                # On the log(-log F) scale, the survival bounds' 'log-log'
                # scale with F for the survival, z se / F the deviate
                # times the standard error of log F.
                F_in = np.where(inside, F, 0.5)
                d = z * se / F_in
                lower = np.where(
                    inside, survival_bound("log-log", F_in, -d), F
                )
                upper = np.where(inside, survival_bound("log-log", F_in, d), F)
            if np.any(one & (var > 0)):
                below = lower[~one]
                top = below.max() if below.size else 0.0
                lower = np.where(one, top, lower)
                upper = np.where(one, 1.0, upper)
        if bound == "lower":
            return [lower]
        if bound == "upper":
            return [upper]
        return [lower, upper]

    def _rmtl_default_tau(self, what: str) -> float:
        """The default horizon of the time lost: the largest time."""
        return float(self.x[-1])

    def _refuse_weighted_rmtl(self) -> None:
        """The refusal of the time lost for a weighted fit, by any
        method."""
        if self.weighted:
            from surpyval.utils.weights import WeightedRefusal

            raise WeightedRefusal(
                "The restricted mean time lost of a model fitted with "
                "weights w has no standard error here: its variance would "
                "be the robust (infinitesimal jackknife) one, which needs "
                "each unit's influence and is not built. Nor is a weighted "
                "bootstrap. Fit without weights, or use pseudo-observations "
                "(surpyval's pseudo_cif) for weighted inference."
            )

    def _rmtl_estimate(
        self, event: Any, tau: float, who: str = "the model"
    ) -> tuple[float, float]:
        """The restricted mean time lost to ``event`` up to ``tau`` and
        its variance, or the refusal (naming the model as ``who``)."""
        validate_event(self.event_idx_map, event)
        validate_cif_event(event)
        tau = float(tau)
        if not np.isfinite(tau) or tau < 0:
            raise ValueError(
                f"tau must be a finite number at least 0; got {tau!r}."
            )
        self._refuse_weighted_rmtl()
        last = float(self.x[-1])
        s_last = float(np.prod(1.0 - self.d / self.r))
        if tau > last and not _settled(self.r, self.d):
            raise ValueError(
                "tau = {:g} is past {}'s largest observed time, {:g}, "
                "where {:.3g} of the units are still event-free: the "
                "cumulative incidence beyond it is not estimated, so the "
                "time lost would be whatever tau made it. Use a tau at or "
                "below {:g}, or leave tau out for it.".format(
                    tau, who, last, s_last, last
                )
            )
        return aalen_johansen_rmtl(
            self.x, self.r, self.d, self.d_e[self.event_idx_map[event]], tau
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
        r"""
        Restricted mean time lost to cause ``event`` up to ``tau``, with
        inference.

        It is the expected time, within the first ``tau``, that a unit
        loses to the cause: the area under the cause's cumulative
        incidence,

        .. math::
            \text{RMTL}_k(\tau) = \int_0^\tau F_k(t)\,dt
                = E[\tau - \min(T, \tau);\ \text{cause } k],

        exact for the step estimate (Andersen, 2013). The times lost to
        all the causes add up to ``tau`` less the restricted mean survival
        time; with one cause the time lost is ``tau - rmst``.

        The standard error is the delta method's on the hazard increments
        (see
        :func:`~surpyval.univariate.competing_risks.rmtl.aalen_johansen_rmtl`):
        with one cause it is the Greenwood-based standard error of the
        restricted mean survival time, as ``KaplanMeier.rmst`` gives it.
        The interval is the normal one, ``rmtl +- z se``, as for
        ``rmst``.

        Parameters
        ----------
        event : hashable
            The cause.
        tau : scalar, optional
            The horizon; defaults to the largest observed time. A ``tau``
            beyond it is refused while some units are still event-free
            there (the incidence beyond it is not estimated), as ``rmst``
            refuses it.
        alpha_ci : scalar, optional
            Significance level for the interval (default 0.05).
        method : ('wald', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the delta-method
            (normal-approximation) interval described above.
            ``'bootstrap'`` is the case bootstrap's percentile interval of
            the time lost (as for :meth:`cb`): ``lower`` and ``upper`` are
            the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
            refits' ``rmtl`` (``se`` is still the delta method's). It
            needs a ``tau`` strictly inside the data, below the largest
            time (as R's survRM2 asks): at or past it, the default
            included, it is refused, naming ``'wald'``. A resample whose
            data still stop short of ``tau`` with units event-free is one
            ``rmtl`` refuses (the time lost to ``tau`` is not estimated
            there), so it is left out and counted in one warning, which
            names a smaller ``tau``. ``'lr'`` is refused (the
            estimate is non-parametric, with no likelihood to profile),
            with a ``ValueError`` that says what to use instead.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out); refused with the Wald bound.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``;
            refused with the Wald bound.

        Returns
        -------
        dict
            ``{"rmtl", "se", "lower", "upper", "tau"}``.

        Raises
        ------
        ValueError
            If ``event`` is not a cause of the model, ``tau`` is negative
            or past the data (above), or the model was fitted with
            weights (no standard error is built for those).

        References
        ----------
        Andersen, P. K. (2013), "Decomposition of number of life years
        lost according to causes of death", *Statistics in Medicine*,
        32(30), 5278-5285.

        Zhao, L., Tian, L., Claggett, B., Pfeffer, M., Kim, D. H., Solomon,
        S. and Wei, L. J. (2018), "Estimating treatment effect with
        clinical interpretation from a comparative clinical trial with an
        end point subject to competing risks", *JAMA Cardiology*, 3(4),
        357-358.

        Examples
        --------
        >>> from surpyval import CompetingRisks
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = CompetingRisks.fit(x, e)
        >>> res = model.rmtl('a', tau=8)
        >>> print(round(res["rmtl"], 4), round(res["se"], 4))
        1.6667 0.7702

        See Also
        --------
        surpyval.rmtl_diff : compare the time lost to a cause between two
            groups.
        """
        self._refuse_weighted_rmtl()
        method = self._check_aj_method("rmtl", method)
        if method != "bootstrap":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
        check_alpha_ci(alpha_ci)
        if tau is None:
            tau = self._rmtl_default_tau("rmtl")
        validate_event(self.event_idx_map, event)
        validate_cif_event(event)
        if method == "bootstrap" and float(tau) >= self.x[-1]:
            raise ValueError(
                f"tau = {float(tau):g} is at or past the largest observed "
                f"time, {self.x[-1]:g}, so the time lost to it is not "
                "defined in every resample that leaves the last units out: "
                "the bootstrap (method='bootstrap') needs a tau strictly "
                f"inside the data, below {self.x[-1]:g} (as survRM2 asks). "
                "Pass such a tau, or use method='wald', which takes a tau "
                "up to the largest time."
            )
        mu, var = self._rmtl_estimate(event, float(tau))
        out = rmtl_result(mu, var, float(tau), alpha_ci, "plain")
        if method == "bootstrap":
            out["lower"], out["upper"] = self._bootstrap_rmtl(
                self.event_idx_map[event],
                float(tau),
                mu,
                alpha_ci,
                n_boot,
                random_state,
            )
        return out

    def _bootstrap_rmtl(
        self,
        k: int,
        tau: float,
        mu: float,
        alpha_ci: float,
        n_boot: Any,
        random_state: Any,
    ) -> tuple[float, float]:
        """The percentile interval of the refits' time lost to cause
        ``k`` up to ``tau``. A resample whose estimate stops short of
        ``tau`` with units still event-free is one ``rmtl`` refuses (the
        time lost there is not estimated), so it is left out and
        counted."""
        from surpyval.utils.no_maximum import (
            BootstrapRefitWarning,
            describe_causes,
            refit_cause,
        )
        from surpyval.utils.warnings import caller_stacklevel

        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        short = 0

        def lost(table: tuple) -> float:
            nonlocal short
            ux, r, d, d_e = table
            # As _rmtl_estimate refuses the full data
            if tau > ux[-1] and not _settled(r, d):
                short += 1
                raise ValueError(_PAST_DATA)
            return aalen_johansen_rmtl(ux, r, d, d_e[k], tau)[0]

        fits = bootstrap_draws(self._resampling(), lost, n_boot, random_state)
        kept = (fits.of_one or len(fits.fits)) + short
        if past_half([short], kept)[0]:
            # Past half the kept refits (those that stop short are kept
            # for this rule: what they lack is the value at tau), the bound
            # is refused: the engine's rule (#1752), with the residual
            # rule below it.
            warn_past_half(
                [short],
                kept,
                1,
                "a smaller tau, or method='wald'",
                f"the time lost to tau = {tau:g}",
            )
            return np.nan, np.nan
        if fits.say_of_one("use a smaller tau, or method='wald'"):
            return np.nan, np.nan
        if short:
            # (the short resamples raised too: the others' causes alone)
            others = dict(fits.causes)
            others.pop(refit_cause(ValueError(_PAST_DATA)), None)
            kept = n_boot - fits.failed
            warnings.warn(
                BootstrapRefitWarning(
                    f"{short} of the {n_boot} resamples stop short of tau "
                    f"= {tau:g} with units still event-free, where rmtl is "
                    "refused (the time lost to tau is not estimated), so "
                    f"they were left out"
                    + (
                        f", with {fits.failed - short} refits that failed "
                        f"({describe_causes(others)}),"
                        if fits.failed > short
                        else ","
                    )
                    + f" and the bounds are from the other {kept}. Use a "
                    "smaller tau, or method='wald'.",
                    n_boot=n_boot,
                    failed=fits.failed,
                ),
                stacklevel=caller_stacklevel(),
            )
        else:
            fits.warn(likelihood=False, advice="treat the bounds as rough")
        lower, upper = percentile_interval(
            fits.values.reshape(-1),
            alpha_ci,
            "two-sided",
            mu,
            alternative="method='wald'",
        )
        return float(lower), float(upper)

    def _single_event(self, event: Any) -> Any:
        """The single-event estimate of the all-cause failures
        (``event=None``) or of one cause's (the other causes censored), by
        the fitted ``how``, with the model's support."""
        from surpyval import KaplanMeier, NelsonAalen
        from surpyval.utils.no_maximum import quiet_maximum_warnings

        fitter = KaplanMeier if self.how == "Kaplan-Meier" else NelsonAalen
        if event is None:
            d, row = self.d, 0
        else:
            d, row = (
                self.d_e[self.event_idx_map[event]],
                1 + self.event_idx_map[event],
            )
        if self.weighted:
            model = self._robust_single_event(
                d, self.how, self.log_sf_var[row]
            )
        else:
            # (that the curve reaches 0 before others enter was said by the
            # fit, once for all its curves)
            with quiet_maximum_warnings():
                model = fitter.from_xrd(self.x, self.r, d)
        if self.support is not None:
            model.set_support(*self.support)
        return model

    def _robust_single_event(self, d: npt.NDArray, how: str, var: Any) -> Any:
        """The weighted single-event estimate of the weighted events
        ``d`` (on the model's times and numbers at risk), by ``how``, with
        the robust variance of its log survival ``var``: what
        ``KaplanMeier.fit`` or ``NelsonAalen.fit`` with ``w`` gives for the
        same data."""
        from surpyval.univariate import nonparametric as nonp

        model = nonp.NonParametric()
        model.x, model.r, model.d = self.x, self.r, d
        model.R = nonp._FIT_FUNCS[how](self.r, d)
        model.model = how
        model.F = 1 - model.R
        with np.errstate(all="ignore"):
            model.H = 0.0 - np.log(model.R)
        model.greenwood = np.asarray(var, dtype=float)
        model.weighted = True
        model.effective_n = self.effective_n
        return model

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
        Plot the cumulative incidence of every cause (#485), with its
        confidence bounds.

        By default each cause's cumulative incidence is its own step curve
        in the theme's next colour (:mod:`surpyval.plotting`), with its
        two-sided bounds, its :meth:`cb` (``on="cif"``), as a pale band of
        that colour (a one-sided bound as a dashed step line), unless
        ``plot_bounds=False``. ``stacked=True`` stacks them instead, the
        causes' layers separated by a thin white edge, so that the top of
        the stack is the all-cause failure probability :math:`1 - S`. A
        cause's bounds do not bound its layer (which sits on the causes
        below it), so stacked, the bounds drawn are the top's: the
        Kaplan-Meier (Greenwood, or robust with weights) bounds of the
        all-cause failures, as
        ``KaplanMeier``'s plot of the same data draws them (``cb(x,
        on="ff")`` of a model fitted with ``how="Kaplan-Meier"``, the
        default), as two thin grey step lines.

        .. versionchanged:: 0.25
           Unstacked by default (it stacked), in the package's theme.

        Parameters
        ----------
        stacked : bool, optional
            Stack the causes' cumulative incidences, so the top of the
            stack is the all-cause failure probability :math:`1 - S`;
            ``False`` (the default) draws each as its own step curve.
        ax : matplotlib.axes.Axes, optional
            The axes to draw on; the current axes by default.
        plot_bounds : bool, optional
            Whether to draw the confidence bounds. Defaults to True.
        alpha_ci, bound, bound_type : optional
            Passed to the confidence bound calculation; see :meth:`cb`.
        n_boot, random_state : optional
            For a model fitted to left- or interval-censored rows only (its
            bootstrap bounds; see :meth:`cb`).

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from surpyval.univariate.competing_risks import CompetingRisks
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8]
        >>> e = ["a", "b", "a", "b", "a", None, "a", "b"]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0]
        >>> model = CompetingRisks.fit(x, e, c=c)
        >>> fig, ax = plt.subplots()
        >>> model.plot(ax=ax).get_ylabel()
        'Cumulative incidence'
        >>> plt.close(fig)
        """
        from surpyval import KaplanMeier
        from surpyval.utils.no_maximum import quiet_maximum_warnings

        _refuse_bootstrap_options(n_boot, random_state)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        bound_type = self._scale_name("plot", bound_type)
        check_option("bound_type", bound_type, ("log-log", "plain"))
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        causes = sorted(
            self.event_idx_map, key=lambda e: self.event_idx_map[e]
        )
        # Each CIF is a right-continuous step function from 0 at time 0.
        x = np.concatenate([[min(0.0, float(self.x[0]))], self.x])
        cifs = [
            np.concatenate([[0.0], self.CIF[self.event_idx_map[e]]])
            for e in causes
        ]
        labels = [str(e) for e in causes]

        themed = plotting.theme_enabled()

        def draw_bounds(cb: npt.NDArray, color: Any) -> None:
            # At 0 (before the first time) the bounds are the estimate, 0.
            if bound == "two-sided":
                cb = np.vstack([[0.0, 0.0], cb])
                ax.fill_between(
                    x,
                    cb[:, 0],
                    cb[:, 1],
                    step="post",
                    alpha=plotting.BAND_ALPHA if themed else 0.3,
                    color=color,
                    linewidth=0,
                )
            else:
                cb = np.concatenate([[0.0], cb])
                ax.step(x, cb, where="post", color=color, linestyle="--")

        if stacked:
            colors = [plotting.next_color(ax) for _ in causes]
            ax.stackplot(
                x,
                *cifs,
                labels=labels,
                step="post",
                colors=colors if themed else None,
                alpha=0.85 if themed else 0.7,
                edgecolor=plotting.INK["surface"] if themed else None,
                linewidth=0.8 if themed else None,
            )
            if plot_bounds:
                # (the fit has said it where the curve ends before an entry)
                with quiet_maximum_warnings():
                    all_cause = (
                        self._robust_single_event(
                            self.d, "Kaplan-Meier", self.log_sf_var_km
                        )
                        if self.weighted
                        else KaplanMeier.from_xrd(self.x, self.r, self.d)
                    )
                cb = all_cause.cb(
                    self.x,
                    on="ff",
                    alpha_ci=alpha_ci,
                    bound=bound,
                    bound_type=bound_type,
                )
                cb = (
                    np.vstack([[0.0, 0.0], cb])
                    if np.ndim(cb) == 2
                    else (np.concatenate([[0.0], cb]))
                )
                ax.step(
                    x,
                    cb,
                    where="post",
                    color=plotting.INK["secondary"] if themed else "k",
                    linewidth=0.8,
                    linestyle="-" if bound == "two-sided" else "--",
                    label=[f"{(1 - alpha_ci) * 100:g}% bounds, all causes"]
                    + (["_"] if np.ndim(cb) == 2 else []),
                )
        else:
            for cause, cif, label in zip(causes, cifs, labels):
                (line,) = ax.step(
                    x,
                    cif,
                    where="post",
                    label=label,
                    color=plotting.next_color(ax),
                    linewidth=plotting.LINE_WIDTH if themed else None,
                )
                if plot_bounds:
                    cb = self.cb(
                        self.x,
                        cause,
                        alpha_ci=alpha_ci,
                        bound=bound,
                        bound_type=bound_type,
                    )
                    draw_bounds(cb, line.get_color())
        ax.set_ylim(0, 1)
        if not ax.get_xlabel():
            # "Time", as the other estimates' plots (#514), with the
            # model's unit (#845)
            ax.set_xlabel(axis_label(self.unit))
        ax.set_ylabel("Cumulative incidence")
        ax.set_title(
            "Cumulative incidence by cause" + (" (stacked)" if stacked else "")
        )
        plotting.style_axes(ax)
        plotting.style_legend(ax, title="Cause")
        return ax

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str | None,
        e_col: str,
        c_col: str | None = None,
        n_col: str | None = None,
        how: str = "Kaplan-Meier",
        w_col: str | None = None,
        tl_col: str | float | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        masked: str = "refuse",
        tol: float = 1e-9,
        max_iter: int = 10000,
    ) -> CompetingRisks:
        """
        Fit from the columns of a :class:`pandas.DataFrame`.

        Parameters
        ----------
        df : DataFrame
            The data.
        x_col : str or None
            The column of failure / censoring times; ``None`` where they
            are given as windows by ``xl_col`` and ``xr_col``.
        e_col : str
            The column of causes (missing for a censored row).
        c_col : str, optional
            The column of censoring flags; derived from ``e_col`` if not
            given.
        n_col : str, optional
            The column of counts.
        how : str, optional
            As for :meth:`fit`.
        w_col : str, optional
            The column of weights ``w`` (sampling or inverse-probability
            weights); see :meth:`fit`.
        tl_col : str or scalar, optional
            The column of each unit's entry (left truncation) time, or one
            number for every unit; the ``tl`` of :meth:`fit`.
        xl_col, xr_col : str, optional
            In place of ``x_col``: each row's lower and upper time (a
            blank lower end is a row left censored at the upper one, a
            blank upper end one right censored at the lower one).
        masked, tol, max_iter : optional
            As for :meth:`fit`.

        Returns
        -------
        CompetingRisks
            The fitted model; the frame is kept as ``source_df``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import CompetingRisks
        >>> df = pd.DataFrame({
        ...     "age_out": [62, 65, 70, 71, 74, 78],
        ...     "age_in": [50, 60, 55, 68, 66, 70],
        ...     "cause": ["a", "b", "a", None, "a", "b"],
        ... })
        >>> model = CompetingRisks.fit_from_df(
        ...     df, x_col="age_out", e_col="cause", tl_col="age_in"
        ... )
        >>> model.r
        array([3, 2, 3, 3, 2, 1])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        if xl_col is not None or xr_col is not None:
            if x_col is not None or xl_col is None or xr_col is None:
                raise ValueError(
                    "Give the times as x_col, or as xl_col and xr_col "
                    "(with x_col=None), not both."
                )
            lower = np.asarray(
                frame_column(df, xl_col, "xl_col", time=True), dtype=float
            )
            upper = np.asarray(
                frame_column(df, xr_col, "xr_col", time=True), dtype=float
            )
            x: Any = np.column_stack(
                [
                    np.where(np.isnan(lower), -np.inf, lower),
                    np.where(np.isnan(upper), np.inf, upper),
                ]
            )
            e = df[e_col].to_numpy(dtype=object)
            c = None if c_col is None else df[c_col].to_numpy()
            n = None if n_col is None else df[n_col].to_numpy()
        elif x_col is None:
            raise ValueError(
                "Give the times: x_col, or xl_col and xr_col for windows."
            )
        else:
            x, c, n, e = validate_cr_df_inputs(df, x_col, e_col, c_col, n_col)
        w = None if w_col is None else df[w_col].values
        tl = (
            frame_column(df, tl_col, "tl_col", time=True)
            if isinstance(tl_col, str)
            else tl_col
        )
        model = cls.fit(
            x,
            e,
            c,
            n,
            how,
            w=w,
            tl=tl,
            masked=masked,
            tol=tol,
            max_iter=max_iter,
        )
        # Keep the source frame without shadowing the ``df`` (density)
        # method (#253).
        model.source_df = df
        return model

    @classmethod
    @refuses_arguments(
        method="The estimate of the hazards is chosen by how "
        "('Nelson-Aalen' or 'Kaplan-Meier')."
    )
    @takes_unit
    @accepts_surpyval_data
    @needs_data("e")
    def fit(
        cls,
        x: npt.ArrayLike | None = None,
        e: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        how: str = "Kaplan-Meier",
        w: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        masked: str = "refuse",
        tol: float = 1e-9,
        max_iter: int = 10000,
    ) -> CompetingRisks:
        """
        Fit the non-parametric competing-risks model.

        Data with only exact and right-censored rows get the Aalen-Johansen
        estimate. Data with any left-censored (``c = -1``) or
        interval-censored (``c = 2``, a window ``[xl, xr]``) row, or a
        failure whose cause was not recorded taken with
        ``masked="include"``, get the non-parametric maximum-likelihood
        estimate (NPMLE) of Hudgens, Satten and Longini (2001), the
        competing-risks form of Turnbull's estimate; on exact data the two
        agree (with ``how="Kaplan-Meier"``, the default). The model's
        ``estimator`` says which was used.

        The NPMLE puts each cause's probability mass on the innermost
        intervals of the windows that can hold it and chooses the masses
        that make the data most likely (the EM algorithm, accelerated by
        SQUAREM, stopped when the Karush-Kuhn-Tucker conditions hold to
        ``tol``; ``log_likelihood``, ``converged``, ``gap`` and
        ``iterations`` report the search). Inside an interval the
        cumulative incidence is held and rises at the interval's end, as
        ``Turnbull``'s curve does; ``innermost_intervals(event)`` gives the
        intervals and masses, and ``beyond`` the mass of the units not
        failed by the end of follow-up. It offers ``cif``, the all-cause
        ``sf`` / ``ff`` / ``Hf``, ``cb`` (the case bootstrap: ``n_boot``,
        ``random_state``), ``plot`` and ``to_dict``; what needs each
        failure's time is refused, saying what to use instead: a cause's
        net survival (``sf(x, event)``), ``hf``, ``df``, ``iif``,
        ``rmtl``, ``set_support``, the stacked plot and the analytic
        bounds' ``bound_type``. Weights and delayed entry are not taken
        with such rows.

        Parameters
        ----------
        x : array_like
            Failure or censoring times: one column, with the flags ``c``,
            or two columns, each row the window ``[xl, xr]`` the failure
            lies in (as every SurPyval fit takes it). Leave it out to give
            ``xl`` and ``xr``.
        e : array_like
            The cause of each failure: any hashable labels (integers,
            strings, tuples, or a mix); they are sorted to fix their order
            in ``event_idx_map`` (labels of different types by type name,
            then text). A missing value (``None``, ``NaN``) marks a
            right-censored row.
        c : array_like, optional
            Censoring flags: 0 a failure (with a cause in ``e``), 1
            right-censored (with ``e`` missing), -1 left censored (found
            failed at ``x``, some time before), 2 interval censored
            (failed in ``(xl, xr]``). If omitted, a row with no cause and
            one time is right censored and every other row's flag comes
            from its times.
        n : array_like, optional
            Counts. Defaults to 1.
        how : str, optional
            The survival estimator that ``sf``, ``ff`` and ``Hf`` report, of
            all causes and of one: ``"Kaplan-Meier"`` (the default) or
            ``"Nelson-Aalen"`` (``exp(-H)``). The cumulative incidence always
            uses the Kaplan-Meier survival, so the CIFs add up to the
            Kaplan-Meier failure probability either way: to the model's
            ``ff`` with the default, but not with ``"Nelson-Aalen"`` (see
            :meth:`ff`). Not used with left- or interval-censored rows.

            .. versionchanged:: 0.37
               The default was ``"Nelson-Aalen"``.
        w : array_like, optional
            Sampling or inverse-probability weights, one positive number
            per row (or one for every row): each unit stands for ``w``
            units of the population. The numbers at risk and of events
            count ``n * w``, and every variance is the robust
            (infinitesimal jackknife) one, as R's ``survfit(Surv(x,
            factor(e)) ~ 1, weights = w)`` computes it up to the first
            failure of a unit with more than half of the weight at risk
            (from there on it is mostly larger; see :meth:`cb`); ``w = 1``
            gives the unweighted estimates with that robust variance, not
            Aalen's.
            See :doc:`Weighted Data </Weighted Data>`.
        tl : array_like or scalar, optional
            Delayed entry (left truncation): each unit's entry time, or one
            number for every unit. A unit is at risk only in ``(tl, x]``,
            so each ``tl`` must be below its ``x``; a unit that failed
            before it would have entered is never seen. As R's
            ``survfit(Surv(tl, x, factor(e)) ~ 1)`` the estimates are then
            conditional on surviving to the earliest entry. Right
            truncation is not supported (``fit(data)`` refuses data that
            has it). Not taken with left- or interval-censored rows.
        xl, xr : array_like, optional
            In place of ``x``: each row's lower and upper time (equal for
            an exact time, ``xr`` infinite for a right-censored row).
        masked : str, optional
            A failure with no cause in ``e``: ``"refuse"`` (the default)
            refuses it, as every competing-risks fit does; ``"include"``
            counts it as a failure from some cause in its window (its
            likelihood is the sum over the causes), which needs the NPMLE.
            This assumes that whether a cause was recorded does not depend
            on which cause it was.
        tol : float, optional
            The NPMLE's convergence tolerance: the largest relative gap in
            the Karush-Kuhn-Tucker conditions. Defaults to 1e-9.
        max_iter : int, optional
            The NPMLE's most accelerated EM iterations. Defaults to 10000.

        Returns
        -------
        CompetingRisks
            The fitted model.

        Examples
        --------
        >>> from surpyval.univariate.competing_risks import CompetingRisks
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = CompetingRisks.fit(x, e)
        >>> model.cif([5, 10], 'a').round(4)
        array([0.3167, 0.6083])
        >>> model.cif([5, 10], 'b').round(4)
        array([0.1   , 0.3917])

        With weights, the weighted estimate and its robust bounds (ten
        units are too few for a robust variance, and the fit warns so):

        >>> import warnings
        >>> w = [1.5, 0.5, 1, 2, 1, 1, 0.5, 1.5, 1, 1]
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     weighted = CompetingRisks.fit(x, e, w=w)
        >>> weighted.cif([5, 10], 'a').round(4)
        array([0.3485, 0.6212])
        >>> weighted.cb(5, 'a').round(4)
        array([0.0784, 0.6463])

        With delayed entry, a unit counts in the risk set only from its
        entry time on:

        >>> tl = [0, 0, 0, 0, 2, 2, 4, 4, 6, 6]
        >>> late = CompetingRisks.fit(x, e, tl=tl)
        >>> late.r
        array([4, 3, 4, 3, 4, 3, 4, 3, 2, 1])
        >>> late.cif([5, 10], 'a').round(4)
        array([0.4688, 0.5859])

        Ten units inspected every 2 time units, each failure found at an
        inspection with its cause (windows, so the NPMLE):

        >>> import numpy as np
        >>> x = [[0, 2], [0, 2], [2, 4], [2, 4], [4, 6],
        ...      [4, 6], [6, 8], [8, 10], [10, np.inf], [10, np.inf]]
        >>> e = ["a", "b", "a", "a", "b", "a", "b", "a", None, None]
        >>> inspected = CompetingRisks.fit(x, e)
        >>> inspected.estimator
        'NPMLE'
        >>> inspected.cif([2, 4, 10], "a").round(4)
        array([0.1, 0.3, 0.5])
        >>> inspected.ff([10]).round(4)
        array([0.8])
        """
        from surpyval.univariate.competing_risks.nonparametric import _ic_data

        if e is None:
            raise ValueError(
                "e, the cause of each failure, is needed (a missing cause "
                "marks a right-censored row)."
            )
        check_option("masked", masked, _ic_data.MASKED)
        # Checked whichever estimate the data take: the NPMLE of windowed
        # rows, which has no baseline option, ignored an unknown value.
        check_option("how", how, FG_BASELINE_OPTIONS)
        if _ic_data.windowed_input(x, c, xl, xr, masked):
            rows = _ic_data.read_rows(
                x, e, c, n, xl, xr, masked, "CompetingRisks"
            )
            exact = rows.xl == rows.xr
            right = np.isposinf(rows.xr) & np.isfinite(rows.xl)
            known = rows.cause >= 0
            if not np.all((exact & known) | right):
                return cls._fit_npmle(rows, w, tl, tol, max_iter)
            # Only exact and right-censored rows: the Aalen-Johansen
            # estimate, from the times and flags.
            x = np.where(right, rows.xl, rows.xr)
            c = np.where(right, 1, 0)
            n = rows.n
            labels = np.empty(rows.cause.size, dtype=object)
            for i in np.flatnonzero(known):
                labels[i] = rows.causes[rows.cause[i]]
            e = labels
        if x is None:
            raise ValueError("Give the times: x, or xl and xr for windows.")
        x, c, n, e = validate_cr_inputs(x, c, n, e, how)
        check_finite_event_times(x, c)
        # Delayed entry: the (N, 2) truncation bounds, checked as every
        # fitter checks them (each time above its entry), in row order.
        t = (
            None
            if tl is None
            else xcnt_handler(x, c, n, tl=tl, group_and_sort=False)[3]
        )
        if w is not None:
            from surpyval.utils.weights import check_weights

            w = check_weights(w, len(x))

        # The causes in a fixed order (censored rows have no cause), the
        # same for every competing-risks class; labels of different types
        # (1 and "b") are ordered too.
        causes = ordered_labels(e)
        n_event_types = len(causes)
        event_idx_map = {state: i for i, state in enumerate(causes)}

        if w is not None:
            return cls._fit_weighted(x, c, n, e, w, how, event_idx_map, t)

        # The x, r, d format agnostic of event (with entry times, r counts
        # only the units that have entered before each time), and the
        # count of events of each cause at each time.
        events = c != 1
        cause = np.full(len(x), -1, dtype=np.intp)
        cause[events] = np.fromiter(
            (event_idx_map[label] for label in e[events]),
            dtype=np.intp,
            count=int(events.sum()),
        )
        unique_x, r, d, d_e = _aj_table(x, c, n, cause, t, n_event_types)

        if how == "Nelson-Aalen":
            S = na(r, d)
        elif how == "Kaplan-Meier":
            S = km(r, d)

        # Useful object to return to user
        model = cls()
        model.how = how
        model.n_event_types = n_event_types
        model.event_idx_map = event_idx_map

        # Store relevant data to object
        model.x = unique_x
        model.d = d
        model.r = r
        model.h0 = d / r
        model.H0 = model.h0.cumsum()
        model.S = S
        model.d_e = d_e
        model.h0_e = d_e / r
        model.H0_e = model.h0_e.cumsum(axis=1)
        # The incidence weight must be the *product-limit* (KM) survival
        # regardless of the estimator reported as sf: only KM satisfies
        # the telescoping identity sum_j S(t-)·d_j/r = 1 - S(t), so
        # pairing the discrete hazard increment with exp(-H) inflates
        # the CIF and can push the total incidence past 1 (#278).
        S_km = S if how == "Kaplan-Meier" else km(r, d)
        model.IIF = aalen_johansen_iif(S_km, model.h0_e)
        model.CIF = model.IIF.cumsum(axis=1)
        # The rows, for the bootstrap (cb and rmtl, method='bootstrap').
        model._rows = (x, c, n, cause, t)
        model._say_what_it_reached()
        return model

    def _say_what_it_reached(self) -> None:
        """The Aalen-Johansen incidences are the most likely ones, but where
        the survival is 0 before a later unit enters (the argument is in
        ``univariate.nonparametric._npmle_proof``)."""
        name = "estimate of surviving every cause"
        if warn_ends_before_an_entry(self.r, self.d, self.x, name):
            self.maximum = "no finite maximum"
        else:
            self.maximum, self.maximum_gap = "verified", 0.0

    @classmethod
    def _fit_npmle(
        cls,
        rows: Any,
        w: Any,
        tl: Any,
        tol: float,
        max_iter: int,
    ) -> CompetingRisks:
        """The NPMLE of rows with a left- or interval-censored row (or a
        masked cause), refusing what it does not take."""
        from surpyval.univariate.competing_risks.nonparametric import (
            interval_competing_risks as icr,
        )

        if w is not None:
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                "CompetingRisks with left- or interval-censored rows",
                "the non-parametric maximum-likelihood estimate of such "
                "rows has no weighted (design-based) version built",
                "Fit the weighted Aalen-Johansen estimate to exact times, "
                "or ParametricCompetingRisks to the windows.",
            )
        if tl is not None and np.any(np.isfinite(np.asarray(tl, dtype=float))):
            raise ValueError(
                "Delayed entry (tl) is not taken with left- or "
                "interval-censored rows: the non-parametric maximum-"
                "likelihood estimate of such rows is built without "
                "truncation. Fit ParametricCompetingRisks, which takes "
                "both, or leave tl out."
            )
        return icr._IntervalCompetingRisks._fit_rows(rows, tol, max_iter)

    @classmethod
    def _fit_weighted(
        cls,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        e: npt.NDArray,
        w: npt.NDArray,
        how: str,
        event_idx_map: dict,
        t: npt.NDArray | None = None,
    ) -> CompetingRisks:
        """``fit`` with weights ``w``: the Aalen-Johansen estimate on the
        weighted numbers at risk and of events, with the robust
        (infinitesimal jackknife) variances of the cumulative incidences
        and of the survival estimates."""
        from surpyval.univariate.nonparametric._weighted import (
            WeightedLadder,
        )
        from surpyval.utils.weights import (
            effective_sample_size,
            warn_if_few_effective,
        )

        warn_if_few_effective(n, w)
        n_event_types = len(event_idx_map)
        events = c != 1
        cause = np.zeros(len(x), dtype=np.intp)
        cause[events] = [event_idx_map[label] for label in e[events]]
        if t is None:
            t = np.column_stack(
                [np.full(len(x), -np.inf), np.full(len(x), np.inf)]
            )
        unique_x, r, d, d_e, cif_var = weighted_aalen_johansen(
            x, c, n, w, cause, n_event_types, t
        )
        S = na(r, d) if how == "Nelson-Aalen" else km(r, d)

        model = cls()
        model.how = how
        model.n_event_types = n_event_types
        model.event_idx_map = event_idx_map
        model.x = unique_x
        model.d = d
        model.r = r
        model.h0 = d / r
        model.H0 = model.h0.cumsum()
        model.S = S
        model.d_e = d_e
        model.h0_e = d_e / r
        model.H0_e = model.h0_e.cumsum(axis=1)
        S_km = S if how == "Kaplan-Meier" else km(r, d)
        model.IIF = aalen_johansen_iif(S_km, model.h0_e)
        model.CIF = model.IIF.cumsum(axis=1)

        # The robust variances of the log survival: all causes, then each
        # cause's net survival (the other causes censored), as the weighted
        # single-event fit of the same rows gives them.
        flags = [c] + [
            np.where(events & (cause == k), 0, 1) for k in range(n_event_types)
        ]
        model.log_sf_var = np.vstack(
            [
                WeightedLadder(x, flag, n, t, w).log_sf_variance(how)
                for flag in flags
            ]
        )
        model.log_sf_var_km = (
            model.log_sf_var[0]
            if how == "Kaplan-Meier"
            else WeightedLadder(x, c, n, t, w).log_sf_variance("Kaplan-Meier")
        )
        model.cif_var = cif_var
        model.weighted = True
        model.effective_n = effective_sample_size(n, w)
        model._say_what_it_reached()
        return model
