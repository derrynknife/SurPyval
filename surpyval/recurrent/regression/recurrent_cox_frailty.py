"""Semi-parametric recurrent-event regression with a frailty.

:data:`RecurrentCoxFrailty` is the Andersen-Gill model with an unobserved
factor per item (or per cluster of items) on its intensity,

.. math::
    \\lambda_j(t \\mid u_g) = u_g \\, \\lambda_0(t) \\, e^{\\beta' Z_j(t)},

the baseline left unspecified. It is to :data:`AndersenGill` what
``CoxFrailty`` is to ``CoxPH``, and to the ``frailty=`` option of
``ProportionalIntensityNHPP`` what ``CoxPH`` is to ``WeibullPH``.

The likelihood is ``CoxFrailty``'s with an item's start-stop rows as its
cluster, each row adding ``H_0(stop) - H_0(start)`` in place of
``H_0(x)``. That is all of the difference, delayed entry included: see
``_cox_frailty_engine``, which holds the likelihood and its maximum.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from surpyval.serialisation import (
    ARRAY,
    BOOL,
    FLOAT,
    INT,
    LIST,
    NATIVE,
    RAW,
    STR,
    Codec,
    Constant,
    Field,
    SerialisableMixin,
    declared_from_dict,
    declared_to_dict,
)
from surpyval.univariate.information_criteria import TermsCriteriaMixin
from surpyval.univariate.regression._aliasing import (
    aliased_bound,
    covariate_columns,
    dataframe_covariates,
)
from surpyval.univariate.regression._fit_skeleton import covariate_center
from surpyval.univariate.regression._summary import (
    coefficient_repr,
    coefficient_table,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import coefficient_names, numeric_columns
from surpyval.utils.dataframe import (
    as_pandas,
    check_columns,
    frame_column,
    require_frame,
)
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import no_wald_at_an_end, wald_bound_on_support
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    MAXIMUM_STATES,
    PASSED_CHECKS,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.units import label_axes, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

from ._cox_frailty_engine import FAMILIES, THETA_MAX, CoxFrailtyEngine, State
from ._cox_frailty_proof import prove_cox_frailty
from ._cox_runoff import refusing_runoffs
from .recurrent_cox import (
    ANDERSEN_GILL,
    checked_rows,
    fit_layout,
    numeric_column,
    rows_from_event_times,
)

_TIE_METHODS = ("efron", "breslow")
_HOW = (
    " Give cluster as a mapping {item: cluster} where the data is a "
    "SurpyvalData."
)


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------
def _entered_rows(
    x: Any, Z: Any, i: Any, c: Any, n: Any, tl: Any
) -> dict[str, npt.NDArray]:
    """:func:`rows_from_event_times`, each item observed from its entry
    ``tl`` (one value per row, the same on every row of an item; ``-inf``
    for an item observed from 0) in place of 0."""
    rows = rows_from_event_times(x, Z, i, c, n)
    if tl is None:
        return rows
    nrow = np.size(np.asarray(x))
    entry = np.asarray(tl, dtype=float)
    if entry.ndim == 0:
        entry = np.full(nrow, float(entry))
    entry = numeric_column(np.where(entry == -np.inf, 0.0, entry), "tl", nrow)
    if (entry < 0).any():
        raise ValueError(
            "`tl` has {} negative entry time(s); an item's clock starts at "
            "0. Shift the times so that it does, or leave tl out for items "
            "observed from the start.".format(int((entry < 0).sum()))
        )
    items = np.zeros(nrow, dtype=int) if i is None else np.asarray(i)
    codes, labels = pd.factorize(items, sort=False)
    first = np.full(len(labels), np.nan)
    first[codes[::-1]] = entry[::-1]
    if (entry != first[codes]).any():
        raise ValueError(
            "`tl` changes within {} item(s); it is the time the item's "
            "observation began, the same on each of its rows. For a break "
            "in an item's observation give start-stop rows to "
            "fit_tvc.".format(len(set(codes[entry != first[codes]].tolist())))
        )
    late = np.asarray(x, dtype=float) < entry
    if late.any():
        raise ValueError(
            "{} row(s) have a time `x` before their item's entry `tl`; an "
            "item has no events before its observation begins. Leave those "
            "rows out, or correct tl.".format(int(late.sum()))
        )
    own = pd.factorize(rows["i"], sort=False)[0]
    begins = np.r_[True, own[1:] != own[:-1]]
    where = pd.Index(labels).get_indexer(pd.Index(rows["i"]))
    rows["xl"] = np.where(begins, first[where], rows["xl"])
    empty = rows["xl"] == rows["xr"]
    if (empty & (rows["c"] == 0)).any():
        raise ValueError(
            "{} event(s) fall at their item's entry `tl`; an item is at "
            "risk only after it. Give those items an earlier "
            "entry.".format(int((empty & (rows["c"] == 0)).sum()))
        )
    # An item whose observation ends at its entry has no time at risk
    return {name: values[~empty] for name, values in rows.items()}


def _clusters(
    rows: dict[str, npt.NDArray], cluster: Any, items: Any, nrow: int
) -> tuple[list, npt.NDArray]:
    """The clusters' labels and each row's position among them."""
    # (this module's package is imported by shared_frailty's)
    from surpyval.recurrent.shared_frailty import cluster_of_items
    from surpyval.utils.recurrent_utils import item_label

    of_item = cluster_of_items(cluster, items, nrow, _HOW)
    own = rows["i"].tolist()
    present = list(dict.fromkeys(own))
    if of_item is None:
        of_item = {item: item for item in present}
    missing = [item for item in present if item not in of_item]
    if missing:
        raise ValueError(
            "'cluster' names no cluster for {} of the {} items ({}{}): give "
            "every item's cluster.".format(
                len(missing),
                len(present),
                ", ".join(item_label(m) for m in missing[:5]),
                ", ..." if len(missing) > 5 else "",
            )
        )
    labels = list(dict.fromkeys(of_item[item] for item in present))
    try:
        labels = sorted(labels)
    except TypeError:
        pass
    if len(labels) < 2:
        raise ValueError(
            "RecurrentCoxFrailty needs at least 2 clusters to estimate how "
            f"much they differ; the data has {len(labels)} (by default "
            "each item is a cluster). Give several items (i), name their "
            "clusters with 'cluster', or fit AndersenGill, which has no "
            "frailty."
        )
    position = {label: k for k, label in enumerate(labels)}
    code = np.array([position[of_item[item]] for item in own], dtype=int)
    return labels, code


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def _scaled(
    Z: npt.NDArray, kept: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The kept columns centred and scaled, their centre and scale."""
    Zk = Z[:, kept]
    mean = covariate_center(Zk, np.ones(Zk.shape[0]))
    sd = (Zk - mean).std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Zk - mean) / sd, mean, sd


def _check_theta(theta: Any) -> "float | None":
    if theta is None:
        return None
    value = np.asarray(theta, dtype=float)
    if value.ndim or not np.isfinite(value) or value < 0:
        raise ValueError(
            "theta must be a finite, non-negative frailty variance, or None "
            "to estimate it; got {!r}.".format(theta)
        )
    return float(value)


def _search(
    engine: CoxFrailtyEngine,
    beta0: npt.NDArray,
    theta: "float | None",
    maximum: str,
) -> tuple[State, State, str]:
    """The maximum, that of the model without frailty, and what the
    search reached (``maximum``), warning of a problem."""
    if maximum == "no finite maximum":
        # The coefficients run off whatever theta is (AndersenGill's fit
        # has said so): they are held where that fit left them.
        null = engine.newton(engine.start(beta0), free_beta=False)
        at = 0.0 if theta is None else theta
        held = State(null.eta, null.beta, at)
        return engine.newton(held, free_beta=False), null, maximum
    null = engine.newton(engine.start(beta0))
    runs_off = False
    if theta is None:
        found, runs_off = engine.maximise(null)
    else:
        found = engine.at_theta(null, theta) if theta > 0 else null
    if runs_off:
        warn_no_maximum(
            "the frailty variance theta runs to the edge of its search, "
            f"{THETA_MAX:g}, with the marginal likelihood still increasing "
            "(clusters that differ more than any finite variance explains)",
            "The reported theta, its standard error and its bounds are "
            "meaningless",
            "check for clusters that have nearly all of the events, or fix "
            "theta with theta=",
        )
        return found, null, "no finite maximum"
    if not (found.converged and null.converged):
        warn_unverified("The recurrent-event Cox frailty fit")
        return found, null, "unverified"
    # The Andersen-Gill partial likelihood is concave and its maximum can be
    # proven; the marginal likelihood is not known to be.
    return found, null, reached(maximum in PASSED_CHECKS)


def _fit_frailty(
    rows: dict[str, npt.NDArray],
    labels: list,
    code: npt.NDArray,
    family: str,
    tie_method: str,
    theta: "float | None",
    center: bool,
) -> RecurrentCoxFrailtyModel:
    """The fit to start-stop ``rows``, ``code`` each row's cluster."""
    from surpyval.univariate.regression._aliasing import expand, fit_columns
    from surpyval.univariate.regression.proportional_hazards import (
        cox_likelihood,
    )

    # The Andersen-Gill fit: the start, the model at theta = 0, and its
    # aliasing and refusals, with its warnings.
    ag = refusing_runoffs(
        "RecurrentCoxFrailty",
        lambda: fit_layout(
            ANDERSEN_GILL, rows, None, tie_method, 1e-10, True, None
        ),
        lambda: (rows["xl"], rows["xr"], rows["c"], rows["Z"]),
    )
    Z, c = rows["Z"], rows["c"]
    p = Z.shape[1]
    kept = np.setdiff1d(np.arange(p), ag.aliased)
    Zs, mean, sd = _scaled(Z, kept)
    engine = CoxFrailtyEngine(
        rows["xl"], rows["xr"], c, Zs, code, len(labels), family, tie_method
    )
    found, null, maximum = _search(
        engine, ag.params[kept] * sd, theta, ag.maximum
    )
    estimated = theta is None and found.theta > 0
    if theta is None and not estimated and maximum in PASSED_CHECKS:
        warnings.warn(
            "The frailty variance theta is estimated at its boundary 0: the "
            f"{len(labels)} clusters' counts of events differ no more than "
            "the Andersen-Gill model without frailty allows, so the fit is "
            "that model (theta = 0, its standard error and Wald bounds nan, "
            "every frailty 1). Nothing needs to be done; AndersenGill gives "
            "the same coefficients.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    gap = None
    if theta is not None and maximum == "not proven":
        # (concave at a given theta; over every theta the proof takes longer
        # than the fit: _cox_frailty_proof.check_recurrent_cox_frailty)
        gap = prove_cox_frailty(engine, found, given=True).gap
        maximum = reached(True, proven=gap is not None)
    beta = found.beta / sd
    # The baseline at each event time (Efron's jumps there together), at
    # the covariates' means, then at Z = 0
    h0 = np.bincount(
        engine.step_time, np.exp(found.eta), minlength=engine.times.size
    )
    if not center and kept.size:
        _, h0 = cox_likelihood.baseline_at_origin(
            beta, mean, Z[:, kept], np.ones(h0.size), h0
        )

    model = RecurrentCoxFrailtyModel()
    model.family = family
    model.tie_method = tie_method
    model.beta = expand(beta, kept, p)
    model.theta = found.theta
    model.theta_given = theta is not None
    model.center = (
        covariate_center(Z, np.ones(Z.shape[0])) if center else np.zeros(p)
    )
    model.feature_names = fit_columns()
    model.x = engine.times
    model.h0 = h0
    model._neg_ll = -found.loglik
    model.log_likelihood_no_frailty = null.loglik
    model.maximum = maximum
    model.maximum_gap = gap
    model.n_items = len(set(rows["i"].tolist()))
    model.n_events = int((c == 0).sum())
    model.cluster_ids = list(labels)
    model.cluster_events = engine.D.copy()
    model.cluster_exposure = engine.exposure(found)
    model._covariance = np.full((p + 1, p + 1), np.nan)
    if maximum != "no finite maximum":
        parts = engine.information(found, estimated)
        if parts is not None:
            unit = np.r_[1 / sd, [found.theta] if estimated else []]
            at = np.r_[kept, [p] if estimated else []].astype(int)
            model._covariance[np.ix_(at, at)] = parts[2] * np.outer(unit, unit)
    model._rows = {**rows, "cluster": code}
    model._last = float(rows["xr"].max())
    model._solution = (found.eta, found.beta)
    return model


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------
def _ids_from_json(ids: list) -> list:
    return [tuple(v) if isinstance(v, list) else v for v in ids]


@names_its_missing_bounds
class RecurrentCoxFrailtyModel(SerialisableMixin, TermsCriteriaMixin):
    """
    A fitted Andersen-Gill model with a frailty: the result of
    :data:`RecurrentCoxFrailty`.

    ``params`` are the coefficients ``beta`` (log rate ratios given the
    frailty; ``nan`` where aliased) and then ``theta``, the variance of
    the gamma frailty ``u`` (mean 1), or of ``log u`` for the log-normal
    (``u``'s median is 1), named by ``parameter_names``. ``theta = 0`` is
    the Andersen-Gill model. ``x`` and ``h0`` are the baseline's event
    times and its jumps there, at ``Z = center`` and frailty 1.

    :meth:`cif` is the mean number of events by an age: for the
    population (the marginal mean) or, with ``frailty=u``, for a cluster
    of frailty ``u`` (the conditional mean). :meth:`frailties` gives each
    fitted cluster's predicted frailty and :meth:`frailty_test` the test
    of ``theta = 0``.

    ``log_likelihood`` is the marginal likelihood, the frailties
    integrated out and the baseline at its maximum, on the scale on which
    it is the Cox partial likelihood at ``theta = 0``
    (``log_likelihood_no_frailty``, ``AndersenGill``'s): the two models'
    ``aic()`` compare.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import RecurrentCoxFrailty
    >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
    >>> x = np.concatenate(
    ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
    ... )
    >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
    >>> c = (x == 60).astype(int)
    >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
    >>> model.parameter_names
    ['coef_0', 'theta']
    >>> [float(v) for v in model.params.round(4)]
    [0.5063, 0.3431]
    """

    #: What the fit made of the data's terminal flags (from a
    #: SurpyvalData); empty from arrays.
    notes: tuple = ()

    family: str
    tie_method: str
    beta: npt.NDArray
    theta: float
    #: Whether ``theta`` was given to the fit rather than estimated.
    theta_given: bool
    #: The covariates the baseline is kept at: 0, or their means with
    #: ``center=True``.
    center: npt.NDArray
    feature_names: "list[str] | None" = None
    x: npt.NDArray
    h0: npt.NDArray
    _neg_ll: float
    log_likelihood_no_frailty: float
    maximum: str = "unknown"
    #: The most by which the log-likelihood can be higher anywhere, where
    #: that is proven: at a ``theta`` that was given.
    maximum_gap: "float | None" = None
    n_items: int
    n_events: int
    #: The clusters, in the order of :meth:`frailties`, with their events
    #: and their cumulative intensity at frailty 1.
    cluster_ids: list
    cluster_events: npt.NDArray
    cluster_exposure: npt.NDArray
    _covariance: npt.NDArray
    # What the likelihood needs: the rows, and the fit's log jumps and
    # scaled coefficients (not saved)
    _rows: "dict[str, npt.NDArray] | None" = None
    _solution: "tuple | None" = None
    _last: float = np.inf

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        for name in ("_lr_search", "_refit_bounds", "_curve_kept"):
            state.pop(name, None)
        return state

    # -- the parameters -----------------------------------------------------
    @property
    def params(self) -> npt.NDArray:
        """The coefficients, then ``theta``."""
        return np.r_[self.beta, self.theta]

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``: the covariates' column names, else
        ``coef_0``, ``coef_1``, ..., then ``theta``."""
        names = coefficient_names(
            self.beta.size, self.feature_names, ["theta"]
        )
        return [*names, "theta"]

    @property
    def aliased(self) -> npt.NDArray:
        """The positions of the coefficients the data cannot determine."""
        return np.flatnonzero(np.isnan(self.beta))

    @property
    def log_likelihood(self) -> float:
        """The marginal log-likelihood at the fit (see the class)."""
        return -self._neg_ll

    @property
    def H0(self) -> npt.NDArray:
        """The cumulative baseline at the times ``x``."""
        return np.cumsum(self.h0)

    @property
    def n_clusters(self) -> int:
        """The number of clusters (items, unless ``cluster`` was given)."""
        return len(self.cluster_ids)

    def _param_vector(self) -> npt.NDArray:
        return self.params

    def _parameter_bounds(self) -> list:
        """The range of each of ``params``."""
        return [(None, None)] * self.beta.size + [(0, None)]

    def neg_ll(self) -> float:
        """
        The negative marginal log-likelihood at the fit (see the class).

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> model.neg_ll() == -model.log_likelihood
        True
        """
        return float(self._neg_ll)

    def _ic_terms(self) -> tuple[float, float]:
        k = int(np.isfinite(self.beta).sum()) + (not self.theta_given)
        return k, self.n_events

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of ``params``: the inverse of the observed
        information of the marginal likelihood with every jump of the
        baseline a parameter, profiled out. An aliased coefficient's row
        and column are ``nan``, and ``theta``'s where it is estimated at
        0 or was given.

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> model.covariance().shape
        (2, 2)
        """
        return self._covariance.copy()

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The square roots of the diagonal of :meth:`covariance`.

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> bool(model.standard_errors()[0] > 0)
        True
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self._covariance))

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The parameters with their standard errors and Wald intervals
        (:meth:`param_cb`'s: ``theta`` on the log scale).

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Columns ``estimate``, ``se``, ``lower <level>`` and ``upper
            <level>``.

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> list(model.summary().index)
        ['coef_0', 'theta']
        """
        check_alpha_ci(alpha_ci)
        level = f"{100 * (1 - alpha_ci):g}%"
        ends = np.array(
            [self._wald(k, alpha_ci, "two-sided") for k in range(self._size)]
        )
        return pd.DataFrame(
            {
                "estimate": self.params,
                "se": self.standard_errors(),
                f"lower {level}": ends[:, 0],
                f"upper {level}": ends[:, 1],
            },
            index=self.parameter_names,
        )

    @property
    def _size(self) -> int:
        return self.beta.size + 1

    def _wald(self, k: int, alpha_ci: float, bound: str) -> npt.NDArray:
        var = float(self._covariance[k, k])
        if not var > 0:
            return np.full(2 if bound == "two-sided" else 1, np.nan)
        lower = 0 if k == self.beta.size else None
        return np.atleast_1d(
            wald_bound_on_support(
                float(self.params[k]), var, lower, None, alpha_ci, bound
            )
        )

    # -- the engine again, for the bounds that search or refit --------------
    def _data(self, method: str) -> dict[str, npt.NDArray]:
        """The rows the model was fitted to, or a refusal."""
        if self._rows is None:
            raise ValueError(
                f"method={method!r} needs the data the model was fitted to "
                "(each item's rows), which a model restored with from_dict "
                "/ from_json does not keep. Refit it with "
                "RecurrentCoxFrailty.fit"
                + (
                    ", or use param_cb's method='wald'."
                    if method != "wald"
                    else "."
                )
            )
        if self.maximum == "no finite maximum":
            raise ValueError(
                "The bound needs a finite maximum of the likelihood, and "
                "this fit has none (as it warned): act on the fit's "
                "warning and refit."
            )
        return self._rows

    def _engine(self, method: str) -> tuple:
        rows = self._data(method)
        kept = np.flatnonzero(np.isfinite(self.beta))
        Zs, mean, sd = _scaled(rows["Z"], kept)
        engine = CoxFrailtyEngine(
            rows["xl"],
            rows["xr"],
            rows["c"],
            Zs,
            rows["cluster"],
            self.n_clusters,
            self.family,
            self.tie_method,
        )
        assert self._solution is not None
        eta, beta = self._solution
        state = State(eta, beta, self.theta)
        return engine, state, kept, mean, sd

    # -- bounds on the parameters -------------------------------------------
    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: "str | None" = "wald",
        n_boot: "int | None" = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a named parameter.

        - ``"wald"`` (the default): from :meth:`covariance`, ``theta`` on
          the log scale. ``nan`` for a ``theta`` estimated at 0 or given.
        - ``"lr"``: the profile-likelihood interval, every other
          parameter and the baseline refitted at each value. The interval
          for ``theta`` starts at 0 where the likelihood-ratio test does
          not reject it. A ``theta`` given to the fit is known: its
          interval is its value.
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of refits to clusters drawn with replacement, each with every
          row of its items; a cluster drawn twice is two clusters, each
          with a frailty of its own (Davison and Hinkley 1997, section
          3.8).

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (1000 if left out) and seed.

        Returns
        -------
        numpy.ndarray
            The bound(s).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
        >>> model.param_cb("theta").round(3)
        array([0.065, 1.8  ])
        >>> model.param_cb("theta", method="lr").round(3)
        array([0.012, 1.486])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        method = check_bound_method(
            self, "param_cb", method, ("wald", "lr", "bootstrap", "bca")
        )
        warn_past_tested(alpha_ci, method)
        if method in ("wald", "lr"):
            refuse_unused_bootstrap_options(n_boot, random_state, method)

        def check() -> None:
            if method == "lr":
                self._data("lr")
            elif method != "wald":
                self._bootstrap(method).check(
                    1000 if n_boot is None else n_boot, random_state
                )

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        k = names.index(name)
        if method == "wald":
            if name == "theta" and self.theta == 0 and not self.theta_given:
                return no_wald_at_an_end(name, bound)
            return self._wald(k, alpha_ci, bound)
        if method == "lr":
            from surpyval.univariate.regression._likelihood_ratio import (
                profile_bounds,
            )

            fixed = ("theta",) if self.theta_given else ()
            return profile_bounds(
                self._region(), name, alpha_ci, bound, fixed=fixed
            )
        from surpyval.univariate.regression.frailty._frailty_bounds import (
            boot_param_cb,
        )

        return boot_param_cb(
            self,
            self._bootstrap(method),
            name,
            method,
            alpha_ci,
            bound,
            1000 if n_boot is None else n_boot,
            random_state,
        )

    def _region(self) -> Any:
        """The likelihood-ratio searches over the coefficients and
        ``theta``, the baseline profiled out at each point."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        point = np.nan_to_num(self.params, nan=0.0)
        kept_region = self.__dict__.get("_lr_search")
        if kept_region is not None and kept_region.point == point.tobytes():
            return kept_region
        engine, state, kept, _, sd = self._engine("lr")
        solved: dict[bytes, State] = {}

        def at(v: npt.NDArray) -> State:
            v = np.asarray(v, dtype=float)
            key = v.tobytes()
            if key not in solved:
                if len(solved) >= 64:
                    solved.clear()
                start = State(state.eta, v[kept] * sd, max(float(v[-1]), 0.0))
                with np.errstate(all="ignore"):
                    eta = engine.em_jumps(start)
                    if np.all(np.isfinite(eta)):
                        start.eta = eta
                solved[key] = engine.newton(start, free_beta=False)
            return solved[key]

        def gradient(v: npt.NDArray) -> npt.NDArray:
            d_beta, d_theta = engine.gradient(at(v))
            out = np.zeros(np.size(v))
            out[kept] = -d_beta * sd
            out[-1] = -d_theta
            return out

        held = set(self.aliased.tolist())
        if self.theta_given:
            held.add(self.beta.size)
        region = LikelihoodRegion(
            lambda v: -at(v).loglik,
            point,
            self.parameter_names,
            self._parameter_bounds(),
            held,
            self._covariance,
            point.tobytes(),
            neg_ll_grad=gradient,
        )
        self.__dict__["_lr_search"] = region
        return region

    def _bootstrap(self, method: str) -> Any:
        """The bootstrap over the clusters, its refits kept."""
        from surpyval.univariate.regression.frailty._frailty_bounds import (
            refit_bounds,
        )

        rows = self._data(method)
        p = self.beta.size

        def refit(drawn: npt.NDArray, copies: npt.NDArray) -> Any:
            names = ("i", "xl", "xr", "c", "Z")
            return _fit_frailty(
                {name: rows[name][drawn] for name in names},
                list(range(int(copies.max()) + 1)),
                copies,
                self.family,
                self.tie_method,
                self.theta if self.theta_given else None,
                bool(np.any(self.center)),
            )

        def zero(drawn: npt.NDArray) -> npt.NDArray:
            return np.r_[np.all(rows["Z"][drawn] == 0, axis=0), False]

        assert p == rows["Z"].shape[1]
        return refit_bounds(
            self,
            np.ones(rows["xr"].size, dtype=int),
            rows["cluster"],
            refit,
            zero,
        )

    # -- the mean number of events ------------------------------------------
    def _query(
        self, x: Any, Z: Any, frailty: Any
    ) -> tuple[npt.NDArray, npt.NDArray, "npt.NDArray | None"]:
        """The times, their covariate rows and frailties, paired."""
        p = self.beta.size
        if type(Z).__name__ == "DataFrame":
            if self.feature_names is not None:
                check_columns(Z, Z=list(self.feature_names))
                Z = Z[self.feature_names]
            Z = Z.to_numpy(dtype=float)
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = covariate_rows(Z, p)
        if rows.ndim != 2 or rows.shape[1] != p:
            raise ValueError(
                f"'Z' must have {p} column(s), one per covariate; got an "
                f"array of shape {np.shape(Z)}."
            )
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = rows.shape[0] if t.size == 1 else t.size
        t = np.broadcast_to(t, (size,))
        rows = np.broadcast_to(rows, (size, p))
        if frailty is None:
            return t, rows, None
        u = np.asarray(frailty, dtype=float).reshape(-1)
        if u.size not in (1, size):
            raise ValueError(
                f"'frailty' must be one value, or one per time ({size}); "
                f"got {u.size}."
            )
        if not np.all(np.isfinite(u)) or np.any(u < 0):
            raise ValueError("'frailty' must be finite and at least 0.")
        return t, rows, np.broadcast_to(u, (size,))

    @property
    def mean_frailty(self) -> float:
        """The frailty's mean: 1 for the gamma, ``exp(theta / 2)`` for
        the log-normal."""
        if self.family == "lognormal":
            return float(np.exp(self.theta / 2))
        return 1.0

    def _mean_count(
        self, t: npt.NDArray, rows: npt.NDArray, u: "npt.NDArray | None"
    ) -> npt.NDArray:
        at = np.searchsorted(self.x, t, side="right")
        H = np.r_[0.0, self.H0][at]
        lin = (rows - self.center) @ np.nan_to_num(self.beta, nan=0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            out = H * np.exp(lin) * (self.mean_frailty if u is None else u)
        return np.where(np.isnan(t), np.nan, out)

    @keeps_query_shape
    def cif(self, x: Any, Z: Any, frailty: Any = None) -> Any:
        """
        The mean cumulative number of events by age ``x`` at the
        covariates ``Z``.

        With ``frailty=None`` it is the marginal mean, that of the
        population: ``E[u] Lambda_0(x) exp(beta'Z)``, with ``E[u]`` 1 for
        the gamma frailty and ``exp(theta / 2)`` for the log-normal. With
        ``frailty=u`` it is the conditional mean, that of a cluster of
        frailty ``u`` (:meth:`frailties` has the fitted clusters'): ``u
        Lambda_0(x) exp(beta'Z)``. It is 0 before the first event time
        and holds its last value after the last, as
        ``AndersenGill``'s.

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like
            One covariate row (used for every age) or one per age.
        frailty : float or array_like, optional
            A cluster's frailty, one value or one per age. Default: the
            population mean.

        Returns
        -------
        numpy.ndarray
            The mean number of events, of the shape of ``x``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
        >>> model.cif([30, 60], [1]).round(3)
        array([3.2  , 5.601])
        >>> model.cif([30, 60], [1], frailty=2.0).round(3)
        array([ 6.4  , 11.203])
        """
        return self._mean_count(*self._query(x, Z, frailty))

    def _curve_parts(self) -> tuple:
        """What the Wald bounds on :meth:`cif` are computed from: the
        jumps' solver, the cross block's solve and the covariance of the
        rest, at the fit."""
        engine, state, kept, mean, sd = self._engine("wald")
        point = self.params.tobytes()
        parts = self.__dict__.get("_curve_kept")
        if parts is None or parts[0] != point:
            estimated = self.theta > 0 and not self.theta_given
            parts = (point, engine.information(state, estimated), estimated)
            self.__dict__["_curve_kept"] = parts
        return engine, state, kept, mean, sd, parts[1], parts[2]

    def _log_mean_se(
        self, t: npt.NDArray, rows: npt.NDArray, marginal: bool
    ) -> npt.NDArray:
        """The delta-method standard error of the log of :meth:`cif`,
        ``log sum h_k + beta'(Z - center)`` and, for the marginal mean of
        a log-normal frailty, ``theta / 2``."""
        engine, state, kept, mean, sd, parts, estimated = self._curve_parts()
        if parts is None:
            return np.full(t.size, np.nan)
        solve, J, cov = parts
        h = np.exp(state.eta)
        reached = np.searchsorted(engine.times, t, side="right")
        unique, which = np.unique(reached, return_inverse=True)
        # The share of each jump in the cumulative baseline
        a = np.where(
            engine.step_time[:, None] < unique[None, :], h[:, None], 0
        )
        total = a.sum(axis=0)
        a = a / np.where(total > 0, total, 1.0)
        own = np.sum(a * solve(a), axis=0)[which]
        b = (rows[:, kept] - mean) / sd
        if estimated:
            tail = marginal and self.family == "lognormal"
            b = np.column_stack(
                [b, np.full(t.size, self.theta / 2 if tail else 0.0)]
            )
        b = b - (J.T @ a).T[which]
        var = own + np.einsum("ij,jk,ik->i", b, cov, b)
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.where(var >= 0, var, np.nan))

    @keeps_query_shape
    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: Any,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: "str | None" = "wald",
        n_boot: "int | None" = None,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`cif`.

        ``method="wald"`` (the default) is the delta method on the log of
        the mean, from the information of the baseline's jumps, the
        coefficients and ``theta`` together. ``"bootstrap"`` and
        ``"bca"`` are the percentile and BCa intervals of the curves
        refitted to clusters drawn with replacement (:meth:`param_cb`);
        a refit's curve is left out past its own last observed time. A
        ``frailty`` given is taken as known. All need the fitted rows,
        which a model restored from a dictionary does not keep.

        There is no likelihood-ratio bound: it would refit the baseline's
        jumps with their weighted sum held, a constrained maximum that is
        not built.

        Parameters
        ----------
        x, Z, frailty
            As for :meth:`cif`.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (1000 if left out) and seed.

        Returns
        -------
        numpy.ndarray
            The bound(s); 0 where the curve is.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
        >>> model.cif_cb(60, [1]).round(2)
        array([ 2.73, 11.49])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(
            self,
            "cif_cb",
            method,
            ("wald", "bootstrap", "bca"),
            lr="refitting the baseline's jumps with the mean held at a "
            "value is not built",
        )
        t, rows, u = self._query(x, Z, frailty)
        self._data(method)
        value = self._mean_count(t, rows, u)
        if method == "wald":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
            return self._curve_wald(t, rows, u, value, alpha_ci, bound)
        # Past the last observed time the curve holds its value there
        q = np.minimum(t, self._last)
        lost = rows != 0

        def curve(fit: Any) -> npt.NDArray:
            absent = np.isnan(fit.beta) & ~np.isnan(self.beta)
            out = fit._mean_count(q, rows, u)
            known = (q <= fit._last) & ~np.any(lost & absent, axis=1)
            return np.where(known, out, np.nan)

        kept = self._bootstrap(method)
        fits = kept.refits(1000 if n_boot is None else n_boot, random_state)
        fits.warn(advice="treat the bounds as rough, or use method='wald'")
        return kept.interval(
            method,
            curve,
            value,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            fits,
            names=[f"time {v:g}" for v in t],
            alternative="method='wald'",
        )

    def _curve_wald(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        u: "npt.NDArray | None",
        value: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        from scipy.stats import norm

        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        half = z * self._log_mean_se(t, rows, u is None)
        with np.errstate(over="ignore", invalid="ignore"):
            lo = np.where(value == 0, 0.0, value * np.exp(-half))
            hi = np.where(value == 0, 0.0, value * np.exp(half))
        if bound == "two-sided":
            return np.stack([lo, hi], axis=-1)
        return lo if bound == "lower" else hi

    # -- the frailty --------------------------------------------------------
    def frailty_test(self) -> pd.DataFrame:
        """
        The likelihood-ratio test of no frailty, ``theta = 0`` (the
        Andersen-Gill model): do the clusters differ by more than their
        covariates explain?

        The statistic is twice the gain in log-likelihood. ``theta = 0``
        is on the edge of its space, so under it the statistic is taken as
        0 half the time and :math:`\\chi^2_1` the other half (Self and
        Liang 1987): the p-value is half the :math:`\\chi^2_1` tail, and 1
        where the estimate is 0.

        Returns
        -------
        pandas.DataFrame
            One row, ``theta = 0``: ``statistic``, ``p`` and
            ``reference`` (the null distribution).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
        >>> round(float(model.frailty_test()["p"].iloc[0]), 4)
        0.018
        """
        from scipy.stats import chi2

        if self.theta_given:
            raise ValueError(
                "The test of theta = 0 needs theta estimated, and it was "
                "given to this fit: refit without theta=."
            )
        gain = self.log_likelihood - self.log_likelihood_no_frailty
        statistic = 2.0 * gain if self.theta > 0 else 0.0
        p = float(0.5 * chi2.sf(statistic, 1)) if statistic > 0 else 1.0
        return pd.DataFrame(
            {
                "statistic": [statistic],
                "p": [p],
                "reference": ["50:50 mixture of 0 and chi2(1)"],
            },
            index=["theta = 0"],
        )

    def frailties(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        Each fitted cluster's predicted frailty: its mean given the
        cluster's history (empirical Bayes), with an equal-tailed interval
        of that distribution at the fitted parameters (which does not
        carry their uncertainty).

        For the gamma frailty the mean is ``(events + 1/theta) /
        (expected + 1/theta)``: the observed over the expected count,
        shrunk towards 1.

        Parameters
        ----------
        alpha_ci : float, optional
            The interval's total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            One row per cluster: ``events``, ``expected`` (its cumulative
            intensity over its time at risk, at frailty 1), ``frailty``,
            ``lower <level>`` and ``upper <level>``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
        >>> [float(v) for v in model.frailties()["frailty"].round(2)]
        [0.64, 0.48, 0.81, 0.72, 1.73, 1.7, 0.81, 1.1]
        """
        from surpyval.recurrent.shared_frailty import (
            frailty_moments,
            frailty_quantiles,
        )

        check_alpha_ci(alpha_ci)
        n, A = self.cluster_events, self.cluster_exposure
        mean, _ = frailty_moments(n, A, self.theta, self.family)
        ends = frailty_quantiles(
            n, A, self.theta, self.family, (alpha_ci / 2, 1 - alpha_ci / 2)
        )
        level = f"{100 * (1 - alpha_ci):g}%"
        return pd.DataFrame(
            {
                "events": n,
                "expected": A,
                "frailty": mean,
                f"lower {level}": ends[:, 0],
                f"upper {level}": ends[:, 1],
            },
            index=pd.Index(self.cluster_ids, name="cluster"),
        )

    # -- showing and saving -------------------------------------------------
    def plot(self, ax: Any = None) -> Any:
        """
        Plot the cumulative baseline: the mean number of events at ``Z =
        0`` (or the covariate means with ``center=True``) for a cluster of
        frailty 1.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes to draw on. Default: the current axes.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> ax = model.plot()
        """
        from surpyval import plotting

        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        ax.step(
            np.r_[0.0, self.x],
            np.r_[0.0, self.H0],
            where="post",
            label="Baseline (frailty 1)",
        )
        label_axes(ax, self.unit, "Expected number of events")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax

    def __repr__(self) -> str:
        of = "u" if self.family == "gamma" else "log u"
        table = self.summary()
        theta = table.loc["theta"].tolist()
        how = (
            "given"
            if self.theta_given
            else "se {:.4g}, Wald 95% interval {:.4g} to {:.4g}".format(
                *theta[1:]
            )
        )
        lines = [
            "Recurrent-Event Frailty Regression SurPyval Model",
            "=================================================",
            "Kind                : Andersen-Gill with a frailty",
            "Parameterization    : Semi-Parametric",
            "Data                : {} items, {} events".format(
                self.n_items, self.n_events
            ),
            f"Frailty             : {self.family}, {self.n_clusters} clusters",
            f"Variance of {of:<8}: theta = {theta[0]:.4g} ({how})",
            f"Tie method          : {self.tie_method}",
            "Coefficients        : exp(coef) is the rate ratio given the "
            "frailty; Wald 95% intervals",
            coefficient_repr(
                coefficient_table(
                    self.parameter_names[:-1],
                    self.beta,
                    self.standard_errors()[:-1],
                )
            ),
        ]
        return "\n".join(lines) + notes_text(self)

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, strict-JSON dictionary: its
        parameters and their covariance, the baseline, and each cluster's
        events and exposure. The restored model has the same predictions,
        frailties, test and Wald bounds on the parameters; the bounds
        that need the data need a refit.

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> from surpyval.recurrent.regression import (
        ...     RecurrentCoxFrailtyModel,
        ... )
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> again = RecurrentCoxFrailtyModel.from_dict(model.to_dict())
        >>> bool(again.cif(6, [1]) == model.cif(6, [1]))
        True
        """
        return declared_to_dict(self)

    @classmethod
    def from_dict(cls, model_dict: dict) -> RecurrentCoxFrailtyModel:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> from surpyval.recurrent.regression import (
        ...     RecurrentCoxFrailtyModel,
        ... )
        >>> x = [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> c = [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=0.5)
        >>> RecurrentCoxFrailtyModel.from_dict(model.to_dict()).theta
        0.5
        """
        return declared_from_dict(cls, model_dict)

    _model_tag = "RecurrentCoxFrailtyModel"
    _model_kind = "a semi-parametric recurrent-event frailty regression"
    _fields = (
        Constant("parameterization", "Semi-Parametric"),
        Field("family", STR),
        Field("tie_method", STR),
        Field("beta", ARRAY.numbers()),
        Field("theta", FLOAT),
        Field("theta_given", BOOL),
        Field("center", ARRAY.numbers()),
        Field("feature_names", LIST, default=None),
        Field("x", ARRAY.numbers()),
        Field("h0", ARRAY.numbers()),
        Field("covariance", ARRAY.numbers(matrix=True), attr="_covariance"),
        Field("_neg_ll", FLOAT),
        Field("log_likelihood_no_frailty", FLOAT),
        Field("maximum", RAW),
        Field("maximum_gap", FLOAT, optional=True),
        Field("n_items", INT),
        Field("n_events", INT),
        Field("cluster_ids", Codec(NATIVE.dump, _ids_from_json)),
        Field("cluster_events", ARRAY.numbers()),
        Field("cluster_exposure", ARRAY.numbers()),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> RecurrentCoxFrailtyModel:
        for name, offered in (
            ("family", FAMILIES),
            ("tie_method", _TIE_METHODS),
            ("maximum", MAXIMUM_STATES),
        ):
            check_option(name, values[name], offered)
        size = values["beta"].size + 1
        if values["_covariance"].shape != (size, size):
            raise ValueError(
                "The serialised 'covariance' must have one row and column "
                f"per parameter ({size}); got a matrix of shape "
                f"{values['_covariance'].shape}."
            )
        return cls()


# ---------------------------------------------------------------------------
# The fitter
# ---------------------------------------------------------------------------
@singleton_fitter
@refuses_fit_bayes(
    "RecurrentCoxFrailty",
    NO_FINITE_BASELINE,
    "Use ProportionalIntensityNHPP.fit_bayes, the proportional "
    "intensity model with a parametric baseline intensity (without "
    "a frailty).",
)
class RecurrentCoxFrailty(FitterRepr):
    """
    The Andersen-Gill model with a frailty: a proportional-intensity model
    for repeated events with the baseline left unspecified and an
    unobserved factor ``u`` on each item's intensity,

    .. math::
        \\lambda(t \\mid Z, u) = u \\, \\lambda_0(t)\\, e^{\\beta' Z},

    ``u`` drawn from a gamma distribution of mean 1 and variance
    ``theta``, or a log-normal one (``log u ~ N(0, theta)``). Items of one
    ``cluster`` share theirs.

    :data:`AndersenGill` allows for items that differ only through its
    standard errors. This model says how much they differ (``theta``, with
    a test), predicts each item's own rate, and weights the items
    accordingly. ``ProportionalIntensityNHPP.fit(..., frailty="gamma")``
    is the same model with a parametric baseline.

    The likelihood is that of :data:`~surpyval.CoxFrailty` with an item's
    start-stop rows as its group: nothing is new in it but the rows'
    delayed entry, which ``CoxFrailty`` does not take. An item that enters
    late adds the baseline over the time it was watched and no more. It
    needs no correction for having "survived" to its entry, because an
    event does not remove it; that holds as long as entry does not depend
    on the item's events or frailty. Where items were kept, or let in,
    because of how few events they had, it does not.

    ``RecurrentCoxFrailty`` is an instance of this class; its fits return
    a ``RecurrentCoxFrailtyModel``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import RecurrentCoxFrailty
    >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
    >>> x = np.concatenate(
    ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
    ... )
    >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
    >>> c = (x == 60).astype(int)
    >>> model = RecurrentCoxFrailty.fit(x, i % 2, i=i, c=c)
    >>> round(model.theta, 4)
    0.3431
    """

    fitter_kind = "semi-parametric recurrent-event frailty regression fitter"

    def _fit(
        self,
        rows: dict[str, npt.NDArray],
        cluster: Any,
        items: Any,
        nrow: int,
        family: str,
        tie_method: str,
        theta: Any,
        center: bool,
    ) -> RecurrentCoxFrailtyModel:
        check_option(
            "family",
            family,
            FAMILIES,
            "The inverse Gaussian and positive stable frailties of "
            "ProportionalIntensityNHPP and CoxFrailty are not built here.",
        )
        check_option(
            "tie_method",
            tie_method,
            _TIE_METHODS,
            "The frailty fit has no exact or Kalbfleisch-Prentice "
            "likelihood.",
        )
        theta = _check_theta(theta)
        labels, code = _clusters(rows, cluster, items, nrow)
        return _fit_frailty(
            rows, labels, code, family, tie_method, theta, center
        )

    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        i: "npt.ArrayLike | None" = None,
        c: "npt.ArrayLike | None" = None,
        n: "npt.ArrayLike | None" = None,
        tl: "npt.ArrayLike | None" = None,
        cluster: Any = None,
        family: str = "gamma",
        tie_method: str = "efron",
        theta: "float | None" = None,
        center: bool = False,
    ) -> RecurrentCoxFrailtyModel:
        """
        Fit the model to an event log.

        Parameters
        ----------
        x : array-like
            Each item's event times and, flagged ``c = 1``, the end of its
            observation, as :data:`AndersenGill`'s ``fit`` takes them; or
            a ``SurpyvalData`` with each row's unit ``i``, which holds the
            data.
        Z : array-like
            The covariates, one row per row of ``x``: those in force over
            the interval that ends at the row's time.
        i : array-like
            The item each row belongs to; at least two.
        c : array-like, optional
            0 for an event, 1 for the end of an item's observation.
            Default: every row an event.
        n : array-like, optional
            Must be 1 on every row.
        tl : array-like, optional
            The time each item's observation began, the same on each of
            its rows. Default: 0. For a break in an item's observation
            use :meth:`fit_tvc`.
        cluster : mapping or array-like, optional
            Each item's cluster, whose items share one frailty: ``{item:
            cluster}``, or one label per row (the same on every row of an
            item). Default: each item its own.
        family : {'gamma', 'lognormal'}, optional
            The frailty distribution.
        tie_method : {'efron', 'breslow'}, optional
            How tied event times are handled, as ``CoxFrailty``.
        theta : float, optional
            A fixed frailty variance in place of its estimate; 0 is the
            Andersen-Gill model.
        center : bool, optional
            ``False`` (default) reports the baseline at ``Z = 0``;
            ``True`` at the covariate means.

        Returns
        -------
        RecurrentCoxFrailtyModel

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> counts = [1, 1, 2, 3, 8, 11, 2, 6]
        >>> x = np.concatenate(
        ...     [np.r_[60 * (np.arange(n) + 0.5) / n, 60] for n in counts]
        ... )
        >>> i = np.repeat(np.arange(8), np.array(counts) + 1)
        >>> c = (x == 60).astype(int)
        >>> model = RecurrentCoxFrailty.fit(
        ...     x, i % 2, i=i, c=c, family="lognormal"
        ... )
        >>> [float(v) for v in model.params.round(4)]
        [0.508, 0.3574]
        """
        rows = _entered_rows(x, Z, i, c, n, tl)
        nrow = np.size(np.asarray(x))
        items = np.zeros(nrow, dtype=int) if i is None else i
        return self._fit(
            rows, cluster, items, nrow, family, tie_method, theta, center
        )

    @dataframe_covariates
    @takes_unit
    def fit_tvc(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        cluster: Any = None,
        family: str = "gamma",
        tie_method: str = "efron",
        theta: "float | None" = None,
        center: bool = False,
    ) -> RecurrentCoxFrailtyModel:
        """
        Fit the model to start-stop rows: each row an interval ``(xl,
        xr]`` of item ``i``'s history with the covariates ``Z`` in force
        over it, ending in an event (``c = 0``) or not (``c = 1``). An
        item's rows must not overlap; it is not at risk before its first
        row (a delayed entry) or in a gap between rows, and its frailty is
        the same in all of them.

        Parameters
        ----------
        i, xl, xr, c, Z : array-like
            One value (one row of ``Z``) per interval.
        cluster, family, tie_method, theta, center : optional
            As for :meth:`fit`.

        Returns
        -------
        RecurrentCoxFrailtyModel

        Examples
        --------
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> i = [1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
        >>> xl = [0, 2, 4, 6, 1, 3, 0, 7, 0, 2]
        >>> xr = [2, 4, 6, 12, 3, 12, 7, 12, 2, 12]
        >>> c = [0, 0, 0, 1, 0, 1, 0, 1, 0, 1]
        >>> Z = [0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
        >>> model = RecurrentCoxFrailty.fit_tvc(i, xl, xr, c, Z, theta=0.5)
        >>> model.n_items, model.n_events
        (4, 6)
        """
        rows = checked_rows(i, xl, xr, c, Z)
        nrow = np.size(np.asarray(xr))
        return self._fit(
            rows, cluster, i, nrow, family, tie_method, theta, center
        )

    def _frame(
        self,
        fit: Any,
        df: Any,
        columns: "dict[str, str | None]",
        Z_cols: "str | list[str]",
        options: dict[str, Any],
    ) -> RecurrentCoxFrailtyModel:
        df = require_frame(as_pandas(df))
        for name in (*columns, "Z"):
            if name in options and not (
                name == "cluster" and columns[name] is None
            ):
                suffix = "_cols" if name == "Z" else "_col"
                raise TypeError(
                    f"{fit.__name__}_from_df() got an unexpected keyword "
                    f"argument '{name}'; name the column with "
                    f"'{name}{suffix}'"
                )
        arrays: dict[str, Any] = {
            name: frame_column(
                df, column, f"{name}_col", time=name in ("x", "xl", "xr", "tl")
            )
            for name, column in columns.items()
            if column is not None
        }
        names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        check_columns(df, Z_cols=names)
        arrays["Z"] = numeric_columns(df, names)
        with covariate_columns(names):
            return fit(**arrays, **options)

    @ambiguous_item_ids(
        "a regression's fit_from_df(df, x_col, Z_cols, c_col)", column=True
    )
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: "str | list[str]",
        i_col: "str | None" = None,
        c_col: "str | None" = None,
        n_col: "str | None" = None,
        tl_col: "str | None" = None,
        cluster_col: "str | None" = None,
        **fit_options: Any,
    ) -> RecurrentCoxFrailtyModel:
        """
        :meth:`fit` from the columns of a DataFrame: the column names in
        place of the arrays, every other option passed on unchanged.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> log = pd.DataFrame({
        ...     "hours": [2, 4, 5, 9, 12, 3, 12, 7, 12, 2, 12],
        ...     "truck": [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4],
        ...     "c": [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
        ...     "load": [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
        ... })
        >>> model = RecurrentCoxFrailty.fit_from_df(
        ...     log, x_col="hours", Z_cols="load", i_col="truck",
        ...     c_col="c", theta=0.5,
        ... )
        >>> model.parameter_names
        ['load', 'theta']
        """
        columns = {
            "x": x_col,
            "i": i_col,
            "c": c_col,
            "n": n_col,
            "tl": tl_col,
            "cluster": cluster_col,
        }
        return self._frame(self.fit, df, columns, Z_cols, fit_options)

    @takes_unit
    def fit_tvc_from_df(
        self,
        df: pd.DataFrame,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: "str | list[str]",
        cluster_col: "str | None" = None,
        **fit_options: Any,
    ) -> RecurrentCoxFrailtyModel:
        """
        :meth:`fit_tvc` from the columns of a DataFrame: the column names
        in place of the arrays, every other option passed on unchanged.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import RecurrentCoxFrailty
        >>> rows = pd.DataFrame({
        ...     "id": [1, 1, 1, 1, 2, 2, 3, 3, 4, 4],
        ...     "start": [0, 2, 4, 6, 1, 3, 0, 7, 0, 2],
        ...     "stop": [2, 4, 6, 12, 3, 12, 7, 12, 2, 12],
        ...     "c": [0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
        ...     "rx": [0, 0, 1, 1, 1, 1, 0, 0, 1, 1],
        ... })
        >>> model = RecurrentCoxFrailty.fit_tvc_from_df(
        ...     rows, i_col="id", xl_col="start", xr_col="stop",
        ...     c_col="c", Z_cols="rx", theta=0.5,
        ... )
        >>> model.parameter_names
        ['rx', 'theta']
        """
        columns: "dict[str, str | None]" = {
            "i": i_col,
            "xl": xl_col,
            "xr": xr_col,
            "c": c_col,
            "cluster": cluster_col,
        }
        return self._frame(self.fit_tvc, df, columns, Z_cols, fit_options)
